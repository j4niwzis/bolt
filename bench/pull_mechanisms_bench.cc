// SPDX-License-Identifier: AGPL-3.0-only
// Comprehensive pull-generator benchmark:
//   Mechanisms: C++26 stackless <coroutine> vs Boost.Context-equivalent fcontext vs constexpr iterative cursor
//   Tasks:
//     Task 1: Simple data stream (2,000,000 uint64_t = 16 MB):
//             per-item, 16KB chunks, 16KB chunks | std::views::join
//     Task 2: bolt pull-encode -> immediate bolt::try_read<TelemetryBatch> (40,000 items = 1.33 MB):
//             per-byte -> input_range, 16KB chunks -> chunk_source, 16KB chunks | std::views::join -> input_range
#include <coroutine>
#include <cstdio>
#include <cstring>

import std;
import bolt;

extern "C" {
using fcontext_t = void *;
struct transfer_t {
  fcontext_t fctx;
  void *data;
};
transfer_t bolt_jump_fcontext(fcontext_t to, void *vp) noexcept;
void bolt_fcontext_trampoline() noexcept;
}

namespace {

inline fcontext_t make_fcontext(void *sp_top, void (*fn)(transfer_t)) noexcept {
  auto addr = reinterpret_cast<std::uintptr_t>(sp_top) & ~std::uintptr_t{15};
  // Put trampoline return address at [addr - 8], 64-byte save frame at [addr - 8 - 64].
  auto *ret_slot = reinterpret_cast<std::uintptr_t *>(addr - 8u);
  *ret_slot = reinterpret_cast<std::uintptr_t>(&bolt_fcontext_trampoline);
  auto *frame = reinterpret_cast<unsigned char *>(addr - 8u - 0x40u);
  std::memset(frame, 0, 0x40u);
  const std::uint32_t mxcsr = 0x1F80u;
  const std::uint16_t fcw = 0x037Fu;
  const auto fn_addr = reinterpret_cast<std::uintptr_t>(fn);
  std::memcpy(frame + 0x00, &mxcsr, 4u);
  std::memcpy(frame + 0x04, &fcw, 2u);
  std::memcpy(frame + 0x08, &fn_addr, 8u); // r12 = fn
  return static_cast<fcontext_t>(frame);
}

void require(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "CHECK FAILED: %s\n", msg);
    std::exit(1);
  }
}

template <class T>
void require_eq(const std::expected<T, bolt::error> &got, const T &orig, const char *tag) {
  if (!got) {
    std::fprintf(stderr, "%s FAILED: bolt error kind=%u bit=%zu\n",
                 tag, static_cast<unsigned>(got.error().kind.index()), got.error().bit_offset);
    std::exit(1);
  }
  if (!(*got == orig)) {
    std::fprintf(stderr, "%s FAILED: decoded != orig\n", tag);
    std::exit(1);
  }
}

template <class T>
void do_not_optimize(const T &x) {
  asm volatile("" : : "r,m"(x) : "memory");
}

// ---- Generic C++26 stackless coroutine generator (view-compatible) --------

template <class T>
struct CoroGen : std::ranges::view_interface<CoroGen<T>> {
  struct promise_type {
    T value{};
    CoroGen get_return_object() noexcept {
      return CoroGen{std::coroutine_handle<promise_type>::from_promise(*this)};
    }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    std::suspend_always yield_value(T v) noexcept {
      value = std::move(v);
      return {};
    }
    void return_void() noexcept {}
    void unhandled_exception() { std::terminate(); }
  };

  using handle_t = std::coroutine_handle<promise_type>;
  handle_t h{};

  explicit CoroGen(handle_t hd = {}) noexcept : h(hd) {}
  CoroGen(CoroGen &&o) noexcept : h(std::exchange(o.h, {})) {}
  CoroGen &operator=(CoroGen &&o) noexcept {
    if (this != &o) {
      if (h) h.destroy();
      h = std::exchange(o.h, {});
    }
    return *this;
  }
  ~CoroGen() {
    if (h) h.destroy();
  }
  CoroGen(const CoroGen &) = delete;
  CoroGen &operator=(const CoroGen &) = delete;

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = T;
    handle_t h{};
    inline const T &operator*() const noexcept { return h.promise().value; }
    inline iterator &operator++() {
      h.resume();
      return *this;
    }
    inline void operator++(int) { h.resume(); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return !h || h.done(); }
  };

  iterator begin() {
    if (h) h.resume();
    return iterator{h};
  }
  std::default_sentinel_t end() const noexcept { return {}; }
};

// ---- Generic stackful fcontext fiber generator (view-compatible) ----------

template <class T>
struct FiberGen : std::ranges::view_interface<FiberGen<T>> {
  struct Context {
    fcontext_t caller = nullptr;
    T current{};
    bool done = false;
    void *user = nullptr;
    void (*body)(Context &) = nullptr;

    inline void yield(T v) noexcept {
      current = std::move(v);
      transfer_t t = bolt_jump_fcontext(caller, nullptr);
      caller = t.fctx;
    }
  };

  static void entry(transfer_t t) noexcept {
    auto *ctx = static_cast<Context *>(t.data);
    ctx->caller = t.fctx;
    ctx->body(*ctx);
    ctx->done = true;
    bolt_jump_fcontext(ctx->caller, nullptr);
  }

  std::unique_ptr<std::byte[]> stack;
  fcontext_t fiber = nullptr;
  std::unique_ptr<Context> ctx;

  FiberGen(std::size_t stack_bytes, void *user, void (*body)(Context &))
      : stack(std::make_unique<std::byte[]>(stack_bytes)), ctx(std::make_unique<Context>()) {
    ctx->user = user;
    ctx->body = body;
    fiber = make_fcontext(stack.get() + stack_bytes, &entry);
  }
  FiberGen(FiberGen &&) noexcept = default;
  FiberGen &operator=(FiberGen &&) noexcept = default;
  FiberGen(const FiberGen &) = delete;
  FiberGen &operator=(const FiberGen &) = delete;

  inline void step() noexcept {
    transfer_t t = bolt_jump_fcontext(fiber, ctx.get());
    fiber = t.fctx;
  }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = T;
    FiberGen *g = nullptr;
    inline const T &operator*() const noexcept { return g->ctx->current; }
    inline iterator &operator++() noexcept {
      g->step();
      return *this;
    }
    inline void operator++(int) noexcept { g->step(); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return !g || g->ctx->done; }
  };

  iterator begin() noexcept {
    step();
    return iterator{this};
  }
  std::default_sentinel_t end() const noexcept { return {}; }
};

// Non-owning chunk producer adapter for bolt::try_read(chunk_source)
template <class Gen>
struct GenChunkAdapter {
  Gen *gen;
  decltype(std::declval<Gen &>().begin()) it;
  bool started = false;
  std::span<const std::byte> next_chunk() {
    if (!started) {
      started = true;
      it = gen->begin();
    } else if (it != gen->end()) {
      ++it;
    }
    if (it == gen->end()) return {};
    return *it;
  }
};

// ===========================================================================
// TASK 1: Simple data stream (2,000,000 uint64_t = 16 MB)
// ===========================================================================

inline constexpr std::size_t kTask1N = 2'000'000;
inline constexpr std::size_t kTask1ChunkElems = 2048; // 16 KB

inline constexpr std::uint64_t gen_val(std::size_t i) noexcept {
  return (static_cast<std::uint64_t>(i) * 6364136223846793005ull) ^ 0x9E3779B97F4A7C15ull;
}

CoroGen<std::uint64_t> task1_coro_item(std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) co_yield gen_val(i);
}

CoroGen<std::span<const std::uint64_t>> task1_coro_chunks(std::size_t n) {
  std::array<std::uint64_t, kTask1ChunkElems> buf{};
  std::size_t i = 0;
  while (i < n) {
    const std::size_t take = std::min(kTask1ChunkElems, n - i);
    for (std::size_t k = 0; k < take; ++k) buf[k] = gen_val(i + k);
    i += take;
    co_yield std::span<const std::uint64_t>(buf.data(), take);
  }
}

struct Task1CursorItem : std::ranges::view_interface<Task1CursorItem> {
  std::size_t n = 0;
  std::size_t i = 0;
  constexpr explicit Task1CursorItem(std::size_t cnt) noexcept : n(cnt), i(0) {}
  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::uint64_t;
    Task1CursorItem *c = nullptr;
    inline std::uint64_t operator*() const noexcept { return gen_val(c->i); }
    inline iterator &operator++() noexcept { ++c->i; return *this; }
    inline void operator++(int) noexcept { ++c->i; }
    inline bool operator==(std::default_sentinel_t) const noexcept { return c->i >= c->n; }
  };
  iterator begin() noexcept { return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

struct Task1CursorChunks : std::ranges::view_interface<Task1CursorChunks> {
  std::size_t n = 0;
  std::size_t i = 0;
  std::array<std::uint64_t, kTask1ChunkElems> buf{};
  std::span<const std::uint64_t> cur{};
  constexpr explicit Task1CursorChunks(std::size_t cnt) noexcept : n(cnt) {}

  inline void refill() noexcept {
    if (i >= n) { cur = {}; return; }
    const std::size_t take = std::min(kTask1ChunkElems, n - i);
    for (std::size_t k = 0; k < take; ++k) buf[k] = gen_val(i + k);
    i += take;
    cur = std::span<const std::uint64_t>(buf.data(), take);
  }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::span<const std::uint64_t>;
    Task1CursorChunks *c = nullptr;
    inline std::span<const std::uint64_t> operator*() const noexcept { return c->cur; }
    inline iterator &operator++() noexcept { c->refill(); return *this; }
    inline void operator++(int) noexcept { c->refill(); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return c->cur.empty(); }
  };
  iterator begin() noexcept {
    i = 0;
    refill();
    return iterator{this};
  }
  std::default_sentinel_t end() const noexcept { return {}; }
};

// ===========================================================================
// TASK 2: bolt pull-encode -> immediate bolt::try_read<TelemetryBatch>
// ===========================================================================

struct TelemetryItem {
  bool ok;
  bolt::bits<3, std::uint8_t> kind;
  bolt::ranged<0, 14, std::uint8_t> qos;
  std::uint32_t id;
  std::uint32_t latency_us;
  std::pmr::string topic;

  friend bool operator==(const TelemetryItem &, const TelemetryItem &) = default;
};

struct TelemetryBatch {
  std::uint32_t seq;
  std::pmr::vector<TelemetryItem> items;

  friend bool operator==(const TelemetryBatch &, const TelemetryBatch &) = default;
};

// Constexpr-capable small version for compile-time verification of iterative cursor!
struct ConstexprItem {
  bool ok;
  bolt::bits<3, std::uint8_t> kind;
  bolt::ranged<0, 14, std::uint8_t> qos;
  std::uint32_t id;
  std::string topic;
  friend constexpr bool operator==(const ConstexprItem &, const ConstexprItem &) = default;
};
struct ConstexprBatch {
  std::uint32_t seq;
  std::vector<ConstexprItem> items;
  friend constexpr bool operator==(const ConstexprBatch &, const ConstexprBatch &) = default;
};

// --- 2A/2B/2C: 100% constexpr iterative pull encoder (chunked + byte view!) ---
template <class BatchT, std::size_t BufSize = 16 * 1024>
struct BoltBatchPullCursor : std::ranges::view_interface<BoltBatchPullCursor<BatchT, BufSize>> {
  const BatchT *batch = nullptr;
  std::array<std::byte, BufSize> buf{};
  std::size_t pos = 0;
  std::size_t idx = 0;
  std::uint64_t acc = 0;
  unsigned nbits = 0;
  bool header_done = false;
  bool finished = false;
  std::span<const std::byte> cur{};

  constexpr explicit BoltBatchPullCursor(const BatchT &b) noexcept : batch(&b) {}

  constexpr std::span<const std::byte> next_chunk() {
    if (finished) return {};
    bolt::bit_writer<bolt::span_sink<std::byte>> w{bolt::span_sink<std::byte>{std::span<std::byte>(buf), 0u}};
    w.acc = acc;
    w.nbits = nbits;

    if (!header_done) {
      w.write_uleb128(batch->seq);
      w.write_uleb128(batch->items.size());
      header_done = true;
    }

    constexpr auto item_rule = bolt::schema_rule_of<typename decltype(batch->items)::value_type>();
    while (idx < batch->items.size()) {
      // Conservative headroom check for one TelemetryItem (bits+varints+topic <= 128 bytes)
      const std::size_t needed = 32u + batch->items[idx].topic.size();
      if (w.sink.pos + needed + 16u > BufSize) {
        if (w.sink.pos > 0u) break;
      }
      bolt::detail::write_one(w, batch->items[idx], item_rule);
      ++idx;
    }

    if (idx == batch->items.size()) {
      w.finish();
      finished = true;
      acc = 0;
      nbits = 0;
    } else {
      w.flush_whole_bytes();
      acc = w.acc;
      nbits = w.nbits;
    }
    return std::span<const std::byte>(buf.data(), w.sink.pos);
  }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::span<const std::byte>;
    BoltBatchPullCursor *c = nullptr;
    constexpr std::span<const std::byte> operator*() const noexcept { return c->cur; }
    constexpr iterator &operator++() { c->cur = c->next_chunk(); return *this; }
    constexpr void operator++(int) { c->cur = c->next_chunk(); }
    constexpr bool operator==(std::default_sentinel_t) const noexcept { return c->cur.empty(); }
  };

  constexpr iterator begin() {
    idx = 0;
    acc = 0;
    nbits = 0;
    header_done = false;
    finished = false;
    cur = next_chunk();
    return iterator{this};
  }
  constexpr std::default_sentinel_t end() const noexcept { return {}; }
};

// Direct per-byte iterative cursor (no views::join overhead — single tight cursor)
template <class BatchT, std::size_t BufSize = 16 * 1024>
struct BoltBatchByteCursor : std::ranges::view_interface<BoltBatchByteCursor<BatchT, BufSize>> {
  BoltBatchPullCursor<BatchT, BufSize> inner;
  std::span<const std::byte> cur{};
  std::size_t bi = 0;

  constexpr explicit BoltBatchByteCursor(const BatchT &b) noexcept : inner(b) {}

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    BoltBatchByteCursor *c = nullptr;
    constexpr std::byte operator*() const noexcept { return c->cur[c->bi]; }
    constexpr iterator &operator++() {
      if (++c->bi >= c->cur.size()) [[unlikely]] {
        c->cur = c->inner.next_chunk();
        c->bi = 0;
      }
      return *this;
    }
    constexpr void operator++(int) { ++(*this); }
    constexpr bool operator==(std::default_sentinel_t) const noexcept { return c->cur.empty(); }
  };
  constexpr iterator begin() {
    cur = inner.next_chunk();
    bi = 0;
    return iterator{this};
  }
  constexpr std::default_sentinel_t end() const noexcept { return {}; }
};

// Verify 100% constexpr pull-encode -> try_read at compile time!
consteval bool verify_constexpr_pull_roundtrip() {
  ConstexprBatch orig{99u, {
      {true, 5, 11, 300, "caplet/seL4"},
      {false, 2, 0, 7, "caplet/guix"},
      {true, 7, 14, 12345, "caplet/bolt"},
  }};
  BoltBatchByteCursor<ConstexprBatch, 64> cur(orig);
  auto got = bolt::try_read<ConstexprBatch>(cur);
  if (!got || *got != orig) return false;
  BoltBatchPullCursor<ConstexprBatch, 64> chunk_cur(orig);
  auto joined = chunk_cur | std::views::join;
  auto got2 = bolt::try_read<ConstexprBatch>(joined);
  return got2.has_value() && *got2 == orig;
}
static_assert(verify_constexpr_pull_roundtrip());

// --- Stackless coroutine pull encoders for TelemetryBatch ---

// Per-byte coroutine (yields 1 byte per resume!)
CoroGen<std::byte> bolt_coro_bytes(const TelemetryBatch &batch) {
  std::array<std::byte, 128> tmp{};
  constexpr auto item_rule = bolt::schema_rule_of<TelemetryItem>();
  bolt::bit_writer<bolt::span_sink<std::byte>> w{bolt::span_sink<std::byte>{std::span<std::byte>(tmp), 0u}};
  w.write_uleb128(batch.seq);
  w.write_uleb128(batch.items.size());
  w.flush_whole_bytes();
  for (std::size_t k = 0; k < w.sink.pos; ++k) co_yield tmp[k];
  w.sink.pos = 0;

  for (const auto &it : batch.items) {
    bolt::detail::write_one(w, it, item_rule);
    w.flush_whole_bytes();
    for (std::size_t k = 0; k < w.sink.pos; ++k) co_yield tmp[k];
    w.sink.pos = 0;
  }
  w.finish();
  for (std::size_t k = 0; k < w.sink.pos; ++k) co_yield tmp[k];
}

// 16KB chunk coroutine (yields 16KB spans!)
CoroGen<std::span<const std::byte>> bolt_coro_chunks(const TelemetryBatch &batch) {
  constexpr std::size_t kBuf = 16 * 1024;
  std::array<std::byte, kBuf> buf{};
  constexpr auto item_rule = bolt::schema_rule_of<TelemetryItem>();
  bolt::bit_writer<bolt::span_sink<std::byte>> w{bolt::span_sink<std::byte>{std::span<std::byte>(buf), 0u}};
  w.write_uleb128(batch.seq);
  w.write_uleb128(batch.items.size());

  for (const auto &it : batch.items) {
    if (w.sink.pos + 48u + it.topic.size() > kBuf) {
      w.flush_whole_bytes();
      co_yield std::span<const std::byte>(buf.data(), w.sink.pos);
      w.sink.pos = 0;
    }
    bolt::detail::write_one(w, it, item_rule);
  }
  w.finish();
  if (w.sink.pos > 0u) co_yield std::span<const std::byte>(buf.data(), w.sink.pos);
}

// --- Stackful fcontext pull encoders (uses UNMODIFIED bolt::write_to / bolt::detail::write_one!) ---

struct FiberByteOutIt {
  using iterator_category = std::output_iterator_tag;
  using value_type = void;
  using difference_type = std::ptrdiff_t;
  using pointer = void;
  using reference = void;
  FiberGen<std::byte>::Context *ctx;
  inline FiberByteOutIt &operator*() noexcept { return *this; }
  inline FiberByteOutIt &operator++() noexcept { return *this; }
  inline FiberByteOutIt operator++(int) noexcept { return *this; }
  inline FiberByteOutIt &operator=(std::byte b) noexcept {
    ctx->yield(b);
    return *this;
  }
};

struct FiberChunkSink {
  static constexpr bool supports_bulk = true;
  static constexpr bool supports_direct_u64 = true;
  static constexpr std::size_t kBuf = 16 * 1024;

  FiberGen<std::span<const std::byte>>::Context *ctx;
  std::array<std::byte, kBuf> buf{};
  std::size_t pos = 0;

  inline void flush() noexcept {
    if (pos > 0u) {
      ctx->yield(std::span<const std::byte>(buf.data(), pos));
      pos = 0;
    }
  }
  inline bool put(std::uint8_t b) noexcept {
    if (pos == kBuf) [[unlikely]] flush();
    buf[pos++] = static_cast<std::byte>(b);
    return true;
  }
  inline bool put_bulk(const void *src, std::size_t n) noexcept {
    const auto *p = static_cast<const unsigned char *>(src);
    while (n > 0u) {
      if (pos == kBuf) flush();
      const std::size_t take = std::min(n, kBuf - pos);
      std::memcpy(buf.data() + pos, p, take);
      pos += take;
      p += take;
      n -= take;
    }
    return true;
  }
  inline bool try_put_u64_prefix(std::uint64_t word, std::size_t nbytes) noexcept {
    if (kBuf - pos >= 8u) {
      std::memcpy(buf.data() + pos, &word, 8u);
      pos += nbytes;
      return true;
    }
    return false;
  }
};

template <class Fn>
void bench(std::string_view name, std::size_t bytes, int iters, Fn &&fn) {
  fn(); // warmup + verify
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const double ms = (sec * 1e3) / iters;
  const double gbps = (static_cast<double>(bytes) * iters) / (sec * 1e9);
  std::printf("%-48.*s  %6.2f ms   %7.2f GB/s\n",
              static_cast<int>(name.size()), name.data(), ms, gbps);
}

} // namespace

int main() {
  // =========================================================================
  // TASK 1: Simple data stream (2,000,000 uint64_t = 16 MB)
  // =========================================================================
  std::uint64_t expected_sum = 0;
  for (std::size_t i = 0; i < kTask1N; ++i) expected_sum += gen_val(i);
  const std::size_t t1_bytes = kTask1N * sizeof(std::uint64_t);

  std::printf("=== TASK 1: Simple stream (2,000,000 x uint64_t = 16 MB) ===\n");

  bench("1.0 Baseline plain for-loop", t1_bytes, 40, [&] {
    std::uint64_t s = 0;
    for (std::size_t i = 0; i < kTask1N; ++i) s += gen_val(i);
    require(s == expected_sum, "1.0");
    do_not_optimize(s);
  });

  // 1a. Per-item pull
  bench("1a. Per-item:  <coroutine>", t1_bytes, 15, [&] {
    std::uint64_t s = 0;
    for (std::uint64_t x : task1_coro_item(kTask1N)) s += x;
    require(s == expected_sum, "1a coro");
    do_not_optimize(s);
  });
  bench("1a. Per-item:  fcontext (Boost.Context ABI)", t1_bytes, 10, [&] {
    std::size_t n = kTask1N;
    FiberGen<std::uint64_t> fg(64 * 1024, &n, [](FiberGen<std::uint64_t>::Context &c) {
      const std::size_t cnt = *static_cast<std::size_t *>(c.user);
      for (std::size_t i = 0; i < cnt; ++i) c.yield(gen_val(i));
    });
    std::uint64_t s = 0;
    for (std::uint64_t x : fg) s += x;
    require(s == expected_sum, "1a fiber");
    do_not_optimize(s);
  });
  bench("1a. Per-item:  iterative cursor (constexpr)", t1_bytes, 40, [&] {
    std::uint64_t s = 0;
    for (std::uint64_t x : Task1CursorItem(kTask1N)) s += x;
    require(s == expected_sum, "1a cursor");
    do_not_optimize(s);
  });

  // 1b. 16KB chunks direct
  bench("1b. 16KB chunks: <coroutine>", t1_bytes, 40, [&] {
    std::uint64_t s = 0;
    for (auto ch : task1_coro_chunks(kTask1N))
      for (std::uint64_t x : ch) s += x;
    require(s == expected_sum, "1b coro");
    do_not_optimize(s);
  });
  bench("1b. 16KB chunks: fcontext (Boost.Context ABI)", t1_bytes, 40, [&] {
    std::size_t n = kTask1N;
    FiberGen<std::span<const std::uint64_t>> fg(64 * 1024, &n, [](auto &c) {
      const std::size_t cnt = *static_cast<std::size_t *>(c.user);
      std::array<std::uint64_t, kTask1ChunkElems> buf{};
      std::size_t i = 0;
      while (i < cnt) {
        const std::size_t take = std::min(kTask1ChunkElems, cnt - i);
        for (std::size_t k = 0; k < take; ++k) buf[k] = gen_val(i + k);
        i += take;
        c.yield(std::span<const std::uint64_t>(buf.data(), take));
      }
    });
    std::uint64_t s = 0;
    for (auto ch : fg)
      for (std::uint64_t x : ch) s += x;
    require(s == expected_sum, "1b fiber");
    do_not_optimize(s);
  });
  bench("1b. 16KB chunks: iterative cursor (constexpr)", t1_bytes, 40, [&] {
    std::uint64_t s = 0;
    for (auto ch : Task1CursorChunks(kTask1N))
      for (std::uint64_t x : ch) s += x;
    require(s == expected_sum, "1b cursor");
    do_not_optimize(s);
  });

  // 1c. 16KB chunks | std::views::join
  bench("1c. 16KB + views::join: <coroutine>", t1_bytes, 40, [&] {
    std::uint64_t s = 0;
    auto g = task1_coro_chunks(kTask1N);
    for (std::uint64_t x : std::move(g) | std::views::join) s += x;
    require(s == expected_sum, "1c coro");
    do_not_optimize(s);
  });
  bench("1c. 16KB + views::join: fcontext", t1_bytes, 40, [&] {
    std::size_t n = kTask1N;
    FiberGen<std::span<const std::uint64_t>> fg(64 * 1024, &n, [](auto &c) {
      const std::size_t cnt = *static_cast<std::size_t *>(c.user);
      std::array<std::uint64_t, kTask1ChunkElems> buf{};
      std::size_t i = 0;
      while (i < cnt) {
        const std::size_t take = std::min(kTask1ChunkElems, cnt - i);
        for (std::size_t k = 0; k < take; ++k) buf[k] = gen_val(i + k);
        i += take;
        c.yield(std::span<const std::uint64_t>(buf.data(), take));
      }
    });
    std::uint64_t s = 0;
    for (std::uint64_t x : std::move(fg) | std::views::join) s += x;
    require(s == expected_sum, "1c fiber");
    do_not_optimize(s);
  });
  bench("1c. 16KB + views::join: iterative cursor", t1_bytes, 40, [&] {
    std::uint64_t s = 0;
    Task1CursorChunks cc(kTask1N);
    for (std::uint64_t x : cc | std::views::join) s += x;
    require(s == expected_sum, "1c cursor");
    do_not_optimize(s);
  });

  // =========================================================================
  // TASK 2: bolt pull-encode -> immediate bolt::try_read<TelemetryBatch>
  // =========================================================================
  constexpr std::size_t kItems = 40000;
  constexpr bolt::limits kLim{.max_bytes = 32u << 20, .max_elements = 100000u, .max_depth = 16u};
  std::vector<std::byte> orig_arena_buf(16u << 20);
  std::pmr::monotonic_buffer_resource orig_arena(orig_arena_buf.data(), orig_arena_buf.size());
  TelemetryBatch orig{777u, std::pmr::vector<TelemetryItem>(&orig_arena)};
  orig.items.reserve(kItems);

  static constexpr std::array<std::string_view, 6> kTopics = {
      "caplet/radio/lora868", "caplet/vault/stm32u5", "caplet/mesh/reticulum",
      "caplet/net/yggdrasil", "caplet/ui/skiff.wire", "caplet/node/monerod0",
  };
  for (std::size_t i = 0; i < kItems; ++i) {
    std::pmr::string topic(kTopics[i % kTopics.size()], &orig_arena);
    topic.push_back('/');
    topic.push_back(static_cast<char>('0' + (i % 10u)));
    orig.items.push_back(TelemetryItem{
        (i & 1u) != 0,
        static_cast<std::uint8_t>(i & 7u),
        static_cast<std::uint8_t>(i % 14u),
        static_cast<std::uint32_t>(i * 3u),
        static_cast<std::uint32_t>(i % 250u),
        std::move(topic),
    });
  }
  const std::size_t wire_sz = bolt::encoded_size(orig).value();
  std::vector<std::byte> flat_buf(wire_sz + 64u);
  std::vector<std::byte> pmr_buf(16u << 20);

  std::printf("\n=== TASK 2: bolt pull-encode -> bolt::try_read (40,000 items = %.1f KB) ===\n",
              wire_sz / 1024.0);

  bench("2.0 Baseline flat buf (write_into -> try_read)", wire_sz, 40, [&] {
    auto n = bolt::write_into(std::span<std::byte>(flat_buf), orig);
    require(n.has_value(), "2.0 write");
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(std::span<const std::byte>(flat_buf.data(), *n), &arena, kLim);
    require_eq(got, orig, "2.0");
    do_not_optimize(got);
  });

  // 2a. Per-byte pull -> input_range -> bolt::try_read
  bench("2a. Per-byte -> input_range: <coroutine>", wire_sz, 15, [&] {
    auto g = bolt_coro_bytes(orig);
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(g, &arena, kLim);
    require_eq(got, orig, "2a coro");
    do_not_optimize(got);
  });
  bench("2a. Per-byte -> input_range: fcontext", wire_sz, 10, [&] {
    FiberGen<std::byte> fg(64 * 1024, &orig, [](FiberGen<std::byte>::Context &c) {
      const auto &b = *static_cast<const TelemetryBatch *>(c.user);
      auto res = bolt::write_to(FiberByteOutIt{&c}, b);
      require(res.has_value(), "2a fiber write");
    });
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(fg, &arena, kLim);
    require_eq(got, orig, "2a fiber");
    do_not_optimize(got);
  });
  bench("2a. Per-byte -> input_range: cursor (constexpr)", wire_sz, 25, [&] {
    BoltBatchByteCursor<TelemetryBatch, 16 * 1024> cur(orig);
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(cur, &arena, kLim);
    require_eq(got, orig, "2a cursor");
    do_not_optimize(got);
  });

  // 2b. 16KB chunks -> bolt::chunk_source
  bench("2b. 16KB chunks -> chunk_source: <coroutine>", wire_sz, 30, [&] {
    auto g = bolt_coro_chunks(orig);
    GenChunkAdapter<decltype(g)> prod{&g, {}, false};
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(prod, &arena, kLim);
    require_eq(got, orig, "2b coro");
    do_not_optimize(got);
  });
  bench("2b. 16KB chunks -> chunk_source: fcontext", wire_sz, 30, [&] {
    FiberGen<std::span<const std::byte>> fg(64 * 1024, &orig, [](auto &c) {
      const auto &b = *static_cast<const TelemetryBatch *>(c.user);
      bolt::bit_writer<FiberChunkSink> w{FiberChunkSink{&c}};
      constexpr auto rule = bolt::schema_rule_of<TelemetryBatch>();
      bolt::detail::write_one(w, b, rule);
      w.finish();
      w.sink.flush();
    });
    GenChunkAdapter<decltype(fg)> prod{&fg, {}, false};
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(prod, &arena, kLim);
    require_eq(got, orig, "2b fiber");
    do_not_optimize(got);
  });
  bench("2b. 16KB chunks -> chunk_source: cursor", wire_sz, 30, [&] {
    BoltBatchPullCursor<TelemetryBatch, 16 * 1024> cur(orig);
    struct Ref {
      BoltBatchPullCursor<TelemetryBatch, 16 * 1024> *c;
      std::span<const std::byte> next_chunk() { return c->next_chunk(); }
    } prod{&cur};
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(prod, &arena, kLim);
    require_eq(got, orig, "2b cursor");
    do_not_optimize(got);
  });

  // 2c. 16KB chunks | std::views::join -> input_range -> bolt::try_read
  bench("2c. 16KB + views::join -> input: <coroutine>", wire_sz, 25, [&] {
    auto g = bolt_coro_chunks(orig);
    auto joined = std::move(g) | std::views::join;
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(joined, &arena, kLim);
    require_eq(got, orig, "2c coro");
    do_not_optimize(got);
  });
  bench("2c. 16KB + views::join -> input: fcontext", wire_sz, 25, [&] {
    FiberGen<std::span<const std::byte>> fg(64 * 1024, &orig, [](auto &c) {
      const auto &b = *static_cast<const TelemetryBatch *>(c.user);
      bolt::bit_writer<FiberChunkSink> w{FiberChunkSink{&c}};
      constexpr auto rule = bolt::schema_rule_of<TelemetryBatch>();
      bolt::detail::write_one(w, b, rule);
      w.finish();
      w.sink.flush();
    });
    auto joined = std::move(fg) | std::views::join;
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(joined, &arena, kLim);
    require_eq(got, orig, "2c fiber");
    do_not_optimize(got);
  });
  bench("2c. 16KB + views::join -> input: cursor", wire_sz, 25, [&] {
    BoltBatchPullCursor<TelemetryBatch, 16 * 1024> cur(orig);
    auto joined = cur | std::views::join;
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(joined, &arena, kLim);
    require_eq(got, orig, "2c cursor");
    do_not_optimize(got);
  });

  return 0;
}
