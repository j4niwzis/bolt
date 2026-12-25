// SPDX-License-Identifier: AGPL-3.0-only
// Zero-allocation pull-encode -> pull-decode benchmark:
//   ZERO heap allocs, ZERO PMR, ZERO std::string, ZERO simd.cc calls!
//   Part A: Single flat struct write_into(stack_buf) -> try_read (checks if Clang folds to ~0!)
//   Part B: 200,000 flat structs streamed pull-encode -> zero-alloc decode & checksum:
//           <coroutine>, fcontext (Boost.Context ABI), constexpr iterative cursor
//           across per-byte, 16KB chunks -> chunk_source, 16KB chunks | views::join.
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
  auto *ret_slot = reinterpret_cast<std::uintptr_t *>(addr - 8u);
  *ret_slot = reinterpret_cast<std::uintptr_t>(&bolt_fcontext_trampoline);
  auto *frame = reinterpret_cast<unsigned char *>(addr - 8u - 0x40u);
  std::memset(frame, 0, 0x40u);
  const std::uint32_t mxcsr = 0x1F80u;
  const std::uint16_t fcw = 0x037Fu;
  const auto fn_addr = reinterpret_cast<std::uintptr_t>(fn);
  std::memcpy(frame + 0x00, &mxcsr, 4u);
  std::memcpy(frame + 0x04, &fcw, 2u);
  std::memcpy(frame + 0x08, &fn_addr, 8u);
  return static_cast<fcontext_t>(frame);
}

void require(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "CHECK FAILED: %s\n", msg);
    std::exit(1);
  }
}

template <class T>
void do_not_optimize(const T &x) {
  asm volatile("" : : "r,m"(x) : "memory");
}

struct FlatFixed {
  bolt::fixed<std::uint32_t> a;
  bolt::fixed<std::uint32_t> b;
  bolt::fixed<std::uint64_t> c;
  friend constexpr bool operator==(const FlatFixed &, const FlatFixed &) = default;
};

struct FlatPacked {
  bool ok;
  bolt::bits<3, std::uint8_t> kind;
  bolt::ranged<0, 14, std::uint8_t> qos;
  std::uint32_t id;
  std::uint32_t lat;
  friend constexpr bool operator==(const FlatPacked &, const FlatPacked &) = default;
};

// No-inline probes so we can inspect/measure pure single-struct round-trip folding!
[[gnu::noinline]] std::uint64_t roundtrip_flat_fixed(FlatFixed x) {
  std::array<std::byte, 32> buf{};
  auto n = bolt::write_into(std::span<std::byte>(buf), x);
  auto r = bolt::try_read<FlatFixed>(std::span<const std::byte>(buf.data(), *n));
  return r->a.value + r->b.value + r->c.value;
}

[[gnu::noinline]] std::uint64_t roundtrip_flat_packed(FlatPacked x) {
  std::array<std::byte, 32> buf{};
  auto n = bolt::write_into(std::span<std::byte>(buf), x);
  auto r = bolt::try_read<FlatPacked>(std::span<const std::byte>(buf.data(), *n));
  return static_cast<std::uint64_t>(r->ok) + r->kind.value + r->qos.value + r->id + r->lat;
}

inline constexpr std::uint64_t item_checksum(const FlatPacked &x) noexcept {
  return static_cast<std::uint64_t>(x.ok) + x.kind.value + x.qos.value + x.id + x.lat;
}

// Generic zero-alloc decoder over ANY bolt::bit_reader (span, range, chunk)!
template <class Reader>
std::uint64_t decode_stream_sum(Reader &r, std::size_t expected_n) {
  constexpr auto rule = bolt::schema_rule_of<FlatPacked>();
  auto cnt = r.template read_uleb128<std::uint64_t>();
  require(cnt && *cnt == expected_n, "count mismatch");
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < *cnt; ++i) {
    auto v = bolt::detail::read_one<FlatPacked>(r, rule, bolt::default_alloc, bolt::default_alloc);
    require(v.has_value(), "decode item failed");
    sum += item_checksum(*v);
  }
  require(r.finish_exact().has_value(), "finish_exact failed");
  return sum;
}

template <std::ranges::input_range R>
std::uint64_t decode_range_sum(R &&rng, std::size_t expected_n) {
  auto b = std::ranges::begin(rng);
  auto e = std::ranges::end(rng);
  bolt::bit_reader<bolt::range_source<decltype(b), decltype(e)>> r{
      bolt::range_source<decltype(b), decltype(e)>{std::move(b), std::move(e)}};
  return decode_stream_sum(r, expected_n);
}

template <class Producer>
std::uint64_t decode_chunks_sum(Producer &&prod, std::size_t expected_n) {
  bolt::bit_reader<bolt::chunk_source<std::remove_cvref_t<Producer>>> r{
      bolt::chunk_source<std::remove_cvref_t<Producer>>{std::forward<Producer>(prod)}};
  return decode_stream_sum(r, expected_n);
}

// ---- Coroutine & Fiber generators (same as before, zero alloc in hot loop) -

template <class T>
struct CoroGen : std::ranges::view_interface<CoroGen<T>> {
  struct promise_type {
    T value{};
    CoroGen get_return_object() noexcept {
      return CoroGen{std::coroutine_handle<promise_type>::from_promise(*this)};
    }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    std::suspend_always yield_value(T v) noexcept { value = std::move(v); return {}; }
    void return_void() noexcept {}
    void unhandled_exception() { std::terminate(); }
  };
  using handle_t = std::coroutine_handle<promise_type>;
  handle_t h{};
  explicit CoroGen(handle_t hd = {}) noexcept : h(hd) {}
  CoroGen(CoroGen &&o) noexcept : h(std::exchange(o.h, {})) {}
  CoroGen &operator=(CoroGen &&o) noexcept {
    if (this != &o) { if (h) h.destroy(); h = std::exchange(o.h, {}); }
    return *this;
  }
  ~CoroGen() { if (h) h.destroy(); }
  CoroGen(const CoroGen &) = delete;
  CoroGen &operator=(const CoroGen &) = delete;

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = T;
    handle_t h{};
    inline const T &operator*() const noexcept { return h.promise().value; }
    inline iterator &operator++() { h.resume(); return *this; }
    inline void operator++(int) { h.resume(); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return !h || h.done(); }
  };
  iterator begin() { if (h) h.resume(); return iterator{h}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

template <class T>
struct FiberGen : std::ranges::view_interface<FiberGen<T>> {
  struct Context {
    fcontext_t caller = nullptr;
    T current{};
    bool done = false;
    const void *user = nullptr;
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
  std::byte *stack_base;
  std::size_t stack_bytes;
  fcontext_t fiber = nullptr;
  Context ctx{};

  FiberGen(std::span<std::byte> stack_mem, const void *user, void (*body)(Context &))
      : stack_base(stack_mem.data()), stack_bytes(stack_mem.size()) {
    ctx.user = user;
    ctx.body = body;
    fiber = make_fcontext(stack_base + stack_bytes, &entry);
  }
  FiberGen(FiberGen &&) = delete;
  FiberGen(const FiberGen &) = delete;

  inline void step() noexcept {
    transfer_t t = bolt_jump_fcontext(fiber, &ctx);
    fiber = t.fctx;
  }
  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = T;
    FiberGen *g = nullptr;
    inline const T &operator*() const noexcept { return g->ctx.current; }
    inline iterator &operator++() noexcept { g->step(); return *this; }
    inline void operator++(int) noexcept { g->step(); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return !g || g->ctx.done; }
  };
  iterator begin() noexcept { step(); return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

// Reusable non-owning view wrapper for FiberGen (since FiberGen holds ctx by value -> zero heap alloc!)
template <class T>
struct FiberView : std::ranges::view_interface<FiberView<T>> {
  FiberGen<T> *fg;
  explicit FiberView(FiberGen<T> *p) noexcept : fg(p) {}
  auto begin() noexcept { return fg->begin(); }
  auto end() const noexcept { return fg->end(); }
};

// Encoders over std::span<const FlatPacked>
CoroGen<std::byte> encode_coro_bytes(std::span<const FlatPacked> items) {
  std::array<std::byte, 64> tmp{};
  constexpr auto rule = bolt::schema_rule_of<FlatPacked>();
  bolt::bit_writer<bolt::span_sink<std::byte>> w{bolt::span_sink<std::byte>{std::span<std::byte>(tmp), 0u}};
  w.write_uleb128(items.size());
  w.flush_whole_bytes();
  for (std::size_t k = 0; k < w.sink.pos; ++k) co_yield tmp[k];
  w.sink.pos = 0;
  for (const auto &it : items) {
    bolt::detail::write_one(w, it, rule);
    w.flush_whole_bytes();
    for (std::size_t k = 0; k < w.sink.pos; ++k) co_yield tmp[k];
    w.sink.pos = 0;
  }
  w.finish();
  for (std::size_t k = 0; k < w.sink.pos; ++k) co_yield tmp[k];
}

CoroGen<std::span<const std::byte>> encode_coro_chunks(std::span<const FlatPacked> items) {
  constexpr std::size_t kBuf = 16 * 1024;
  std::array<std::byte, kBuf> buf{};
  constexpr auto rule = bolt::schema_rule_of<FlatPacked>();
  bolt::bit_writer<bolt::span_sink<std::byte>> w{bolt::span_sink<std::byte>{std::span<std::byte>(buf), 0u}};
  w.write_uleb128(items.size());
  for (const auto &it : items) {
    if (w.sink.pos + 32u > kBuf) {
      w.flush_whole_bytes();
      co_yield std::span<const std::byte>(buf.data(), w.sink.pos);
      w.sink.pos = 0;
    }
    bolt::detail::write_one(w, it, rule);
  }
  w.finish();
  if (w.sink.pos > 0u) co_yield std::span<const std::byte>(buf.data(), w.sink.pos);
}

struct FiberByteSink {
  static constexpr bool supports_bulk = false;
  static constexpr bool supports_direct_u64 = false;
  FiberGen<std::byte>::Context *ctx;
  inline bool put(std::uint8_t b) noexcept {
    ctx->yield(static_cast<std::byte>(b));
    return true;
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
    if (pos > 0u) { ctx->yield(std::span<const std::byte>(buf.data(), pos)); pos = 0; }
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
      pos += take; p += take; n -= take;
    }
    return true;
  }
  inline bool try_put_u64_prefix(std::uint64_t word, std::size_t nbytes) noexcept {
    if (kBuf - pos >= 8u) { std::memcpy(buf.data() + pos, &word, 8u); pos += nbytes; return true; }
    return false;
  }
};

template <std::size_t BufSize = 16 * 1024>
struct FlatCursorChunks : std::ranges::view_interface<FlatCursorChunks<BufSize>> {
  std::span<const FlatPacked> items;
  std::array<std::byte, BufSize> buf{};
  std::size_t idx = 0;
  std::uint64_t acc = 0;
  unsigned nbits = 0;
  bool hdr = false;
  bool done = false;
  std::span<const std::byte> cur{};

  constexpr explicit FlatCursorChunks(std::span<const FlatPacked> s) noexcept : items(s) {}

  constexpr std::span<const std::byte> next_chunk() {
    if (done) return {};
    bolt::bit_writer<bolt::span_sink<std::byte>> w{bolt::span_sink<std::byte>{std::span<std::byte>(buf), 0u}};
    w.acc = acc;
    w.nbits = nbits;
    if (!hdr) { w.write_uleb128(items.size()); hdr = true; }
    constexpr auto rule = bolt::schema_rule_of<FlatPacked>();
    while (idx < items.size() && w.sink.pos + 32u <= BufSize) {
      bolt::detail::write_one(w, items[idx++], rule);
    }
    if (idx == items.size()) {
      w.finish();
      done = true;
      acc = 0; nbits = 0;
    } else {
      w.flush_whole_bytes();
      acc = w.acc; nbits = w.nbits;
    }
    return std::span<const std::byte>(buf.data(), w.sink.pos);
  }
  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::span<const std::byte>;
    FlatCursorChunks *c;
    constexpr std::span<const std::byte> operator*() const noexcept { return c->cur; }
    constexpr iterator &operator++() { c->cur = c->next_chunk(); return *this; }
    constexpr void operator++(int) { c->cur = c->next_chunk(); }
    constexpr bool operator==(std::default_sentinel_t) const noexcept { return c->cur.empty(); }
  };
  constexpr iterator begin() { idx = 0; acc = 0; nbits = 0; hdr = false; done = false; cur = next_chunk(); return iterator{this}; }
  constexpr std::default_sentinel_t end() const noexcept { return {}; }
};

template <std::size_t BufSize = 16 * 1024>
struct FlatCursorBytes : std::ranges::view_interface<FlatCursorBytes<BufSize>> {
  FlatCursorChunks<BufSize> inner;
  std::span<const std::byte> cur{};
  std::size_t bi = 0;
  constexpr explicit FlatCursorBytes(std::span<const FlatPacked> s) noexcept : inner(s) {}
  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    FlatCursorBytes *c;
    constexpr std::byte operator*() const noexcept { return c->cur[c->bi]; }
    constexpr iterator &operator++() {
      if (++c->bi >= c->cur.size()) [[unlikely]] { c->cur = c->inner.next_chunk(); c->bi = 0; }
      return *this;
    }
    constexpr void operator++(int) { ++(*this); }
    constexpr bool operator==(std::default_sentinel_t) const noexcept { return c->cur.empty(); }
  };
  constexpr iterator begin() { cur = inner.next_chunk(); bi = 0; return iterator{this}; }
  constexpr std::default_sentinel_t end() const noexcept { return {}; }
};

template <class Gen>
struct GenChunkRef {
  Gen *gen;
  decltype(std::declval<Gen &>().begin()) it;
  bool started = false;
  std::span<const std::byte> next_chunk() {
    if (!started) { started = true; it = gen->begin(); }
    else if (it != gen->end()) { ++it; }
    if (it == gen->end()) return {};
    return *it;
  }
};

template <class Fn>
void bench(std::string_view name, std::size_t bytes, int iters, Fn &&fn) {
  fn();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const double ms = (sec * 1e3) / iters;
  const double mbps = (static_cast<double>(bytes) * iters) / (sec * 1e6);
  std::printf("%-48.*s  %6.3f ms   %8.1f MB/s\n",
              static_cast<int>(name.size()), name.data(), ms, mbps);
}

} // namespace

int main() {
  // Part A: Single flat struct round-trip (200,000 calls) — did Clang fold Fixed / Packed?
  constexpr std::size_t kN = 200'000;
  std::vector<FlatFixed> fixed_items(kN);
  std::vector<FlatPacked> packed_items(kN);
  std::uint64_t exp_fixed = 0, exp_packed = 0;
  for (std::size_t i = 0; i < kN; ++i) {
    fixed_items[i] = {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i * 3u), i * 7ull};
    exp_fixed += fixed_items[i].a.value + fixed_items[i].b.value + fixed_items[i].c.value;
    packed_items[i] = {
        (i & 1u) != 0,
        static_cast<std::uint8_t>(i & 7u),
        static_cast<std::uint8_t>(i % 14u),
        static_cast<std::uint32_t>(i * 3u),
        static_cast<std::uint32_t>(i % 250u),
    };
    exp_packed += item_checksum(packed_items[i]);
  }

  std::printf("=== PART A: Single-struct stack round-trip (200,000 structs, ZERO allocs) ===\n");
  bench("A0. Direct sum (no bolt, FlatFixed)", kN * 16u, 50, [&] {
    std::uint64_t s = 0;
    for (const auto &x : fixed_items) s += x.a.value + x.b.value + x.c.value;
    require(s == exp_fixed, "A0");
    do_not_optimize(s);
  });
  bench("A1. write_into+try_read (FlatFixed, inline)", kN * 16u, 50, [&] {
    std::uint64_t s = 0;
    for (const auto &x : fixed_items) {
      std::array<std::byte, 32> buf{};
      auto n = bolt::write_into(std::span<std::byte>(buf), x);
      auto r = bolt::try_read<FlatFixed>(std::span<const std::byte>(buf.data(), *n));
      s += r->a.value + r->b.value + r->c.value;
    }
    require(s == exp_fixed, "A1");
    do_not_optimize(s);
  });
  bench("A2. write_into+try_read (FlatFixed, noinline)", kN * 16u, 50, [&] {
    std::uint64_t s = 0;
    for (const auto &x : fixed_items) s += roundtrip_flat_fixed(x);
    require(s == exp_fixed, "A2");
    do_not_optimize(s);
  });
  bench("A3. Direct sum (no bolt, FlatPacked)", kN * 5u, 50, [&] {
    std::uint64_t s = 0;
    for (const auto &x : packed_items) s += item_checksum(x);
    require(s == exp_packed, "A3");
    do_not_optimize(s);
  });
  bench("A4. write_into+try_read (FlatPacked, inline)", kN * 5u, 50, [&] {
    std::uint64_t s = 0;
    for (const auto &x : packed_items) {
      std::array<std::byte, 32> buf{};
      auto n = bolt::write_into(std::span<std::byte>(buf), x);
      auto r = bolt::try_read<FlatPacked>(std::span<const std::byte>(buf.data(), *n));
      s += item_checksum(*r);
    }
    require(s == exp_packed, "A4");
    do_not_optimize(s);
  });
  bench("A5. write_into+try_read (FlatPacked, noinline)", kN * 5u, 50, [&] {
    std::uint64_t s = 0;
    for (const auto &x : packed_items) s += roundtrip_flat_packed(x);
    require(s == exp_packed, "A5");
    do_not_optimize(s);
  });

  // Part B: 200,000 FlatPacked streamed pull-encode -> zero-alloc decode!
  const std::size_t wire_sz = bolt::encoded_size(packed_items).value();
  std::vector<std::byte> flat_buf(wire_sz + 64u);
  std::vector<std::byte> fiber_stack(64 * 1024);

  std::printf("\n=== PART B: Zero-alloc stream pull-encode -> decode (200,000 structs = %.1f KB) ===\n",
              wire_sz / 1024.0);

  bench("B0. Flat buf (write_into -> span decode)", wire_sz, 40, [&] {
    auto n = bolt::write_into(std::span<std::byte>(flat_buf), packed_items);
    require(n.has_value(), "B0 write");
    bolt::bit_reader<bolt::span_source<std::byte>> r{
        bolt::span_source<std::byte>{std::span<const std::byte>(flat_buf.data(), *n), 0u}};
    std::uint64_t s = decode_stream_sum(r, kN);
    require(s == exp_packed, "B0 sum");
    do_not_optimize(s);
  });

  // Per-byte -> input_range
  bench("Ba. Per-byte -> input_range: <coroutine>", wire_sz, 20, [&] {
    auto g = encode_coro_bytes(packed_items);
    std::uint64_t s = decode_range_sum(g, kN);
    require(s == exp_packed, "Ba coro");
    do_not_optimize(s);
  });
  bench("Ba. Per-byte -> input_range: fcontext", wire_sz, 10, [&] {
    std::span<const FlatPacked> sp = packed_items;
    FiberGen<std::byte> fg(fiber_stack, &sp, [](FiberGen<std::byte>::Context &c) {
      auto items = *static_cast<const std::span<const FlatPacked> *>(c.user);
      bolt::bit_writer<FiberByteSink> w{FiberByteSink{&c}};
      w.write_uleb128(items.size());
      constexpr auto rule = bolt::schema_rule_of<FlatPacked>();
      for (const auto &it : items) bolt::detail::write_one(w, it, rule);
      w.finish();
    });
    std::uint64_t s = decode_range_sum(FiberView<std::byte>{&fg}, kN);
    require(s == exp_packed, "Ba fiber");
    do_not_optimize(s);
  });
  bench("Ba. Per-byte -> input_range: cursor (constexpr)", wire_sz, 25, [&] {
    FlatCursorBytes<16 * 1024> cur(packed_items);
    std::uint64_t s = decode_range_sum(cur, kN);
    require(s == exp_packed, "Ba cursor");
    do_not_optimize(s);
  });

  // 16KB chunks -> chunk_source
  bench("Bb. 16KB chunks -> chunk_source: <coroutine>", wire_sz, 40, [&] {
    auto g = encode_coro_chunks(packed_items);
    GenChunkRef<decltype(g)> prod{&g, {}, false};
    std::uint64_t s = decode_chunks_sum(prod, kN);
    require(s == exp_packed, "Bb coro");
    do_not_optimize(s);
  });
  bench("Bb. 16KB chunks -> chunk_source: fcontext", wire_sz, 40, [&] {
    std::span<const FlatPacked> sp = packed_items;
    FiberGen<std::span<const std::byte>> fg(fiber_stack, &sp, [](auto &c) {
      auto items = *static_cast<const std::span<const FlatPacked> *>(c.user);
      bolt::bit_writer<FiberChunkSink> w{FiberChunkSink{&c}};
      w.write_uleb128(items.size());
      constexpr auto rule = bolt::schema_rule_of<FlatPacked>();
      for (const auto &it : items) bolt::detail::write_one(w, it, rule);
      w.finish();
      w.sink.flush();
    });
    auto fv = FiberView<std::span<const std::byte>>{&fg};
    GenChunkRef<decltype(fv)> prod{&fv, {}, false};
    std::uint64_t s = decode_chunks_sum(prod, kN);
    require(s == exp_packed, "Bb fiber");
    do_not_optimize(s);
  });
  bench("Bb. 16KB chunks -> chunk_source: cursor", wire_sz, 40, [&] {
    FlatCursorChunks<16 * 1024> cur(packed_items);
    struct Ref {
      FlatCursorChunks<16 * 1024> *c;
      std::span<const std::byte> next_chunk() { return c->next_chunk(); }
    } prod{&cur};
    std::uint64_t s = decode_chunks_sum(prod, kN);
    require(s == exp_packed, "Bb cursor");
    do_not_optimize(s);
  });

  // 16KB chunks | views::join -> input_range
  bench("Bc. 16KB + views::join -> input: <coroutine>", wire_sz, 25, [&] {
    auto g = encode_coro_chunks(packed_items);
    std::uint64_t s = decode_range_sum(std::move(g) | std::views::join, kN);
    require(s == exp_packed, "Bc coro");
    do_not_optimize(s);
  });
  bench("Bc. 16KB + views::join -> input: fcontext", wire_sz, 25, [&] {
    std::span<const FlatPacked> sp = packed_items;
    FiberGen<std::span<const std::byte>> fg(fiber_stack, &sp, [](auto &c) {
      auto items = *static_cast<const std::span<const FlatPacked> *>(c.user);
      bolt::bit_writer<FiberChunkSink> w{FiberChunkSink{&c}};
      w.write_uleb128(items.size());
      constexpr auto rule = bolt::schema_rule_of<FlatPacked>();
      for (const auto &it : items) bolt::detail::write_one(w, it, rule);
      w.finish();
      w.sink.flush();
    });
    auto joined = FiberView<std::span<const std::byte>>{&fg} | std::views::join;
    std::uint64_t s = decode_range_sum(joined, kN);
    require(s == exp_packed, "Bc fiber");
    do_not_optimize(s);
  });
  bench("Bc. 16KB + views::join -> input: cursor", wire_sz, 25, [&] {
    FlatCursorChunks<16 * 1024> cur(packed_items);
    std::uint64_t s = decode_range_sum(cur | std::views::join, kN);
    require(s == exp_packed, "Bc cursor");
    do_not_optimize(s);
  });

  return 0;
}
