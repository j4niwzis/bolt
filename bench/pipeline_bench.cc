// SPDX-License-Identifier: AGPL-3.0-only
// Benchmark: File -> Base64 decode -> Vernam OTP XOR -> ZSTD streaming decompress
//            -> Byte filter (drop 0xFE / 0xFF) -> bolt::try_read<TelemetryBatch>
// Compares 5 pipeline architectures:
//   V1: Naive stage-by-stage std::vector buffers (O(N) RAM, fresh allocs)
//   V2: Reused scratch buffers + fused Base64/XOR + in-place filter (O(N) RAM, 0 allocs)
//   V3: Pure lazy byte-by-byte C++26 views + std::views::filter -> bolt::try_read (O(1) RAM)
//   V4: Chunked 16KB buffered views -> input_range -> bolt::try_read (O(1) RAM)
//   V5: Chunked 16KB buffered views -> chunk_source -> bolt::try_read (O(1) RAM + 64-bit/memcpy fast-path)
#include <cstdio>
#include <cstring>
#include <cassert>

import std;
import bolt;

// Minimal stable C ABI declarations for system libzstd.so.1
extern "C" {
struct ZSTD_DStream_s;
using ZSTD_DStream = ZSTD_DStream_s;
struct ZSTD_inBuffer {
  const void *src;
  std::size_t size;
  std::size_t pos;
};
struct ZSTD_outBuffer {
  void *dst;
  std::size_t size;
  std::size_t pos;
};
std::size_t ZSTD_compressBound(std::size_t srcSize);
std::size_t ZSTD_compress(void *dst, std::size_t dstCapacity, const void *src, std::size_t srcSize, int compressionLevel);
ZSTD_DStream *ZSTD_createDStream();
std::size_t ZSTD_freeDStream(ZSTD_DStream *zds);
std::size_t ZSTD_initDStream(ZSTD_DStream *zds);
std::size_t ZSTD_decompressStream(ZSTD_DStream *zds, ZSTD_outBuffer *output, ZSTD_inBuffer *input);
unsigned ZSTD_isError(std::size_t code);
}

namespace {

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

// ---- Base64 encode/decode tables ------------------------------------------

inline constexpr char kB64Enc[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

constexpr std::array<std::uint8_t, 256> make_b64_dec() {
  std::array<std::uint8_t, 256> t{};
  for (auto &x : t) x = 0xFFu;
  for (std::uint8_t i = 0; i < 26; ++i) t['A' + i] = i;
  for (std::uint8_t i = 0; i < 26; ++i) t['a' + i] = static_cast<std::uint8_t>(26 + i);
  for (std::uint8_t i = 0; i < 10; ++i) t['0' + i] = static_cast<std::uint8_t>(52 + i);
  t['+'] = 62;
  t['/'] = 63;
  return t;
}
inline constexpr auto kB64Dec = make_b64_dec();

std::string b64_encode(std::span<const std::byte> in) {
  std::string out;
  out.reserve(((in.size() + 2u) / 3u) * 4u);
  std::size_t i = 0;
  while (i + 3u <= in.size()) {
    const std::uint32_t v = (std::to_integer<std::uint32_t>(in[i]) << 16u) |
                            (std::to_integer<std::uint32_t>(in[i + 1u]) << 8u) |
                            std::to_integer<std::uint32_t>(in[i + 2u]);
    out.push_back(kB64Enc[(v >> 18u) & 63u]);
    out.push_back(kB64Enc[(v >> 12u) & 63u]);
    out.push_back(kB64Enc[(v >> 6u) & 63u]);
    out.push_back(kB64Enc[v & 63u]);
    i += 3u;
  }
  const std::size_t rem = in.size() - i;
  if (rem == 1u) {
    const std::uint32_t v = std::to_integer<std::uint32_t>(in[i]) << 16u;
    out.push_back(kB64Enc[(v >> 18u) & 63u]);
    out.push_back(kB64Enc[(v >> 12u) & 63u]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2u) {
    const std::uint32_t v = (std::to_integer<std::uint32_t>(in[i]) << 16u) |
                            (std::to_integer<std::uint32_t>(in[i + 1u]) << 8u);
    out.push_back(kB64Enc[(v >> 18u) & 63u]);
    out.push_back(kB64Enc[(v >> 12u) & 63u]);
    out.push_back(kB64Enc[(v >> 6u) & 63u]);
    out.push_back('=');
  }
  return out;
}

std::size_t b64_decode_block(const char *src, std::size_t len, std::byte *dst) noexcept {
  std::size_t out = 0;
  std::size_t i = 0;
  while (i + 4u <= len) {
    const unsigned char c0 = static_cast<unsigned char>(src[i]);
    const unsigned char c1 = static_cast<unsigned char>(src[i + 1u]);
    const unsigned char c2 = static_cast<unsigned char>(src[i + 2u]);
    const unsigned char c3 = static_cast<unsigned char>(src[i + 3u]);
    const std::uint32_t v0 = kB64Dec[c0];
    const std::uint32_t v1 = kB64Dec[c1];
    dst[out++] = static_cast<std::byte>((v0 << 2u) | (v1 >> 4u));
    if (c2 != '=') {
      const std::uint32_t v2 = kB64Dec[c2];
      dst[out++] = static_cast<std::byte>(((v1 & 0xFu) << 4u) | (v2 >> 2u));
      if (c3 != '=') {
        const std::uint32_t v3 = kB64Dec[c3];
        dst[out++] = static_cast<std::byte>(((v2 & 0x3u) << 6u) | v3);
      }
    }
    i += 4u;
  }
  return out;
}

std::size_t b64_decode_vernam_block(
    const char *src, std::size_t len, std::byte *dst, const std::byte *key, std::size_t key_offset) noexcept {
  std::size_t out = 0;
  std::size_t i = 0;
  while (i + 4u <= len) {
    const unsigned char c0 = static_cast<unsigned char>(src[i]);
    const unsigned char c1 = static_cast<unsigned char>(src[i + 1u]);
    const unsigned char c2 = static_cast<unsigned char>(src[i + 2u]);
    const unsigned char c3 = static_cast<unsigned char>(src[i + 3u]);
    const std::uint32_t v0 = kB64Dec[c0];
    const std::uint32_t v1 = kB64Dec[c1];
    dst[out] = static_cast<std::byte>((v0 << 2u) | (v1 >> 4u)) ^ key[key_offset + out];
    ++out;
    if (c2 != '=') {
      const std::uint32_t v2 = kB64Dec[c2];
      dst[out] = static_cast<std::byte>(((v1 & 0xFu) << 4u) | (v2 >> 2u)) ^ key[key_offset + out];
      ++out;
      if (c3 != '=') {
        const std::uint32_t v3 = kB64Dec[c3];
        dst[out] = static_cast<std::byte>(((v2 & 0x3u) << 6u) | v3) ^ key[key_offset + out];
        ++out;
      }
    }
    i += 4u;
  }
  return out;
}

inline constexpr bool is_kept_byte(std::byte b) noexcept {
  return b != std::byte{0xFE} && b != std::byte{0xFF};
}

// ---- V3: Pure lazy byte-by-byte C++26 views (pull pipeline) ---------------

struct FileCharView : std::ranges::view_interface<FileCharView> {
  struct state_t {
    std::FILE *fp = nullptr;
    int cur = EOF;
    explicit state_t(const char *path) : fp(std::fopen(path, "rb")) {
      if (fp) cur = std::fgetc(fp);
    }
    ~state_t() {
      if (fp) std::fclose(fp);
    }
    state_t(const state_t &) = delete;
    state_t &operator=(const state_t &) = delete;
  };
  std::shared_ptr<state_t> st;
  explicit FileCharView(const char *path) : st(std::make_shared<state_t>(path)) {}

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = char;
    state_t *s = nullptr;
    char operator*() const noexcept { return static_cast<char>(s->cur); }
    iterator &operator++() {
      s->cur = std::fgetc(s->fp);
      return *this;
    }
    void operator++(int) { ++(*this); }
    bool operator==(std::default_sentinel_t) const noexcept { return !s || s->cur == EOF; }
  };
  iterator begin() { return iterator{st.get()}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

template <std::ranges::input_range Upstream>
struct LazyBase64View : std::ranges::view_interface<LazyBase64View<Upstream>> {
  struct state_t {
    Upstream up;
    std::ranges::iterator_t<Upstream> it;
    std::ranges::sentinel_t<Upstream> end;
    std::array<std::byte, 3> out{};
    std::uint8_t idx = 0;
    std::uint8_t len = 0;

    explicit state_t(Upstream u) : up(std::move(u)), it(std::ranges::begin(up)), end(std::ranges::end(up)) {
      refill();
    }
    void refill() {
      idx = 0;
      len = 0;
      if (it == end) return;
      char q[4]{'=', '=', '=', '='};
      for (int k = 0; k < 4 && it != end; ++k) {
        q[k] = *it;
        ++it;
      }
      len = static_cast<std::uint8_t>(b64_decode_block(q, 4u, out.data()));
    }
  };
  std::shared_ptr<state_t> st;
  explicit LazyBase64View(Upstream u) : st(std::make_shared<state_t>(std::move(u))) {}

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    state_t *s = nullptr;
    std::byte operator*() const noexcept { return s->out[s->idx]; }
    iterator &operator++() {
      if (++s->idx >= s->len) s->refill();
      return *this;
    }
    void operator++(int) { ++(*this); }
    bool operator==(std::default_sentinel_t) const noexcept { return !s || s->len == 0u; }
  };
  iterator begin() { return iterator{st.get()}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

template <std::ranges::input_range Upstream>
struct LazyVernamView : std::ranges::view_interface<LazyVernamView<Upstream>> {
  struct state_t {
    Upstream up;
    std::ranges::iterator_t<Upstream> it;
    std::ranges::sentinel_t<Upstream> end;
    std::span<const std::byte> key;
    std::size_t pos = 0;
    state_t(Upstream u, std::span<const std::byte> k)
        : up(std::move(u)), it(std::ranges::begin(up)), end(std::ranges::end(up)), key(k) {}
  };
  std::shared_ptr<state_t> st;
  LazyVernamView(Upstream u, std::span<const std::byte> k) : st(std::make_shared<state_t>(std::move(u), k)) {}

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    state_t *s = nullptr;
    std::byte operator*() const noexcept { return (*s->it) ^ s->key[s->pos]; }
    iterator &operator++() {
      ++s->it;
      ++s->pos;
      return *this;
    }
    void operator++(int) { ++(*this); }
    bool operator==(std::default_sentinel_t) const noexcept { return !s || s->it == s->end; }
  };
  iterator begin() { return iterator{st.get()}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

template <std::ranges::input_range Upstream>
struct LazyZstdByteView : std::ranges::view_interface<LazyZstdByteView<Upstream>> {
  struct state_t {
    Upstream up;
    std::ranges::iterator_t<Upstream> it;
    std::ranges::sentinel_t<Upstream> end;
    ZSTD_DStream *dstream;
    std::byte in_byte{};
    ZSTD_inBuffer in_buf{&in_byte, 0, 0};
    std::byte out_byte{};
    bool has_byte = false;

    state_t(Upstream u, ZSTD_DStream *ds)
        : up(std::move(u)), it(std::ranges::begin(up)), end(std::ranges::end(up)), dstream(ds) {
      ZSTD_initDStream(dstream);
      pull_one();
    }
    void pull_one() {
      has_byte = false;
      for (;;) {
        ZSTD_outBuffer ob{&out_byte, 1u, 0u};
        const std::size_t rc = ZSTD_decompressStream(dstream, &ob, &in_buf);
        if (ZSTD_isError(rc)) return;
        if (ob.pos == 1u) {
          has_byte = true;
          return;
        }
        if (in_buf.pos == in_buf.size) {
          if (it == end) return;
          in_byte = *it;
          ++it;
          in_buf = {&in_byte, 1u, 0u};
        }
      }
    }
  };
  std::shared_ptr<state_t> st;
  LazyZstdByteView(Upstream u, ZSTD_DStream *ds) : st(std::make_shared<state_t>(std::move(u), ds)) {}

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    state_t *s = nullptr;
    std::byte operator*() const noexcept { return s->out_byte; }
    iterator &operator++() {
      s->pull_one();
      return *this;
    }
    void operator++(int) { ++(*this); }
    bool operator==(std::default_sentinel_t) const noexcept { return !s || !s->has_byte; }
  };
  iterator begin() { return iterator{st.get()}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

// ---- V4 & V5: Chunked 16KB buffered streaming producer (O(1) RAM: ~44KB) --

template <std::size_t B64Chunk = 16 * 1024, std::size_t OutChunk = 16 * 1024>
struct ChunkedPipelineProducer {
  static constexpr std::size_t kB64Chunk = B64Chunk;
  static constexpr std::size_t kCompChunk = (kB64Chunk / 4) * 3;
  static constexpr std::size_t kOutChunk = OutChunk;

  std::FILE *fp = nullptr;
  std::span<const std::byte> key;
  std::size_t key_pos = 0;
  ZSTD_DStream *dstream = nullptr;
  std::array<char, kB64Chunk> b64_buf{};
  std::array<std::byte, kCompChunk> comp_buf{};
  std::array<std::byte, kOutChunk> out_buf{};
  ZSTD_inBuffer zin{comp_buf.data(), 0, 0};
  bool eof_file = false;

  ChunkedPipelineProducer(const char *path, std::span<const std::byte> k, ZSTD_DStream *ds)
      : fp(std::fopen(path, "rb")), key(k), dstream(ds) {
    ZSTD_initDStream(dstream);
  }
  ~ChunkedPipelineProducer() {
    if (fp) std::fclose(fp);
  }
  ChunkedPipelineProducer(const ChunkedPipelineProducer &) = delete;
  ChunkedPipelineProducer &operator=(const ChunkedPipelineProducer &) = delete;

  std::span<const std::byte> next_chunk() {
    for (;;) {
      if (zin.pos == zin.size && !eof_file) {
        const std::size_t n = std::fread(b64_buf.data(), 1u, kB64Chunk, fp);
        if (n == 0u) {
          eof_file = true;
        } else {
          const std::size_t dec = b64_decode_vernam_block(b64_buf.data(), n, comp_buf.data(), key.data(), key_pos);
          key_pos += dec;
          zin = {comp_buf.data(), dec, 0u};
        }
      }
      ZSTD_outBuffer zout{out_buf.data(), kOutChunk, 0u};
      const std::size_t rc = ZSTD_decompressStream(dstream, &zout, &zin);
      if (ZSTD_isError(rc)) return {};
      if (zout.pos == 0u) {
        if (eof_file && zin.pos == zin.size) return {};
        continue;
      }
      // In-place byte filter inside L1/L2-hot chunk!
      std::size_t w = 0;
      for (std::size_t r = 0; r < zout.pos; ++r) {
        const std::byte b = out_buf[r];
        if (is_kept_byte(b)) out_buf[w++] = b;
      }
      if (w > 0u) return std::span<const std::byte>(out_buf.data(), w);
    }
  }
};

// Adapts ChunkedPipelineProducer into a standard C++ input_range (for V4).
template <class Prod>
struct ChunkedInputRange : std::ranges::view_interface<ChunkedInputRange<Prod>> {
  Prod *prod = nullptr;
  std::span<const std::byte> cur{};
  std::size_t idx = 0;

  explicit ChunkedInputRange(Prod *p) : prod(p) {
    cur = prod->next_chunk();
    idx = 0;
  }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    ChunkedInputRange *r = nullptr;
    std::byte operator*() const noexcept { return r->cur[r->idx]; }
    iterator &operator++() {
      if (++r->idx >= r->cur.size()) {
        r->cur = r->prod->next_chunk();
        r->idx = 0;
      }
      return *this;
    }
    void operator++(int) { ++(*this); }
    bool operator==(std::default_sentinel_t) const noexcept { return !r || r->cur.empty(); }
  };
  iterator begin() { return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

// Non-owning wrapper so ChunkedPipelineProducer can be passed by value to bolt::try_read (V5).
template <class Prod>
struct ChunkProducerRef {
  Prod *p;
  std::span<const std::byte> next_chunk() { return p->next_chunk(); }
};

void require(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "CHECK FAILED: %s\n", msg);
    std::exit(1);
  }
}

template <class T>
void require_eq(const std::expected<T, bolt::error> &got, const T &orig, const char *tag) {
  if (!got) {
    std::fprintf(stderr, "%s FAILED with bolt::error kind=%u bit_offset=%zu\n",
                 tag, static_cast<unsigned>(got.error().kind.index()), got.error().bit_offset);
    std::exit(1);
  }
  if (!(*got == orig)) {
    std::fprintf(stderr, "%s FAILED: decoded != orig (got %zu items vs %zu)\n",
                 tag, got->items.size(), orig.items.size());
    std::exit(1);
  }
}

template <class T>
void do_not_optimize(const T &x) {
  asm volatile("" : : "r,m"(x) : "memory");
}

template <class Fn>
void run_bench(std::string_view label, std::size_t bolt_bytes, std::size_t tmp_kb, int iters, Fn &&fn) {
  fn(); // warmup + correctness check
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const double ms = (sec * 1e3) / iters;
  const double mbps = (static_cast<double>(bolt_bytes) * iters) / (sec * 1e6);
  std::printf("%-44.*s  %6.2f ms   %7.1f MB/s   (~%4zu KB tmp)\n",
              static_cast<int>(label.size()), label.data(), ms, mbps, tmp_kb);
}

} // namespace

int main() {
  constexpr const char *kFilePath = "/tmp/bolt_pipeline_bench.b64";
  constexpr std::size_t kItems = 40000;
  constexpr bolt::limits kLim{.max_bytes = 32u << 20, .max_elements = 100000u, .max_depth = 16u};

  // Build deterministic TelemetryBatch whose bolt stream contains NO 0xFE or 0xFF bytes.
  std::vector<std::byte> orig_arena_buf(16u << 20);
  std::pmr::monotonic_buffer_resource orig_arena(orig_arena_buf.data(), orig_arena_buf.size());
  TelemetryBatch orig{777u, std::pmr::vector<TelemetryItem>(&orig_arena)};
  orig.items.reserve(kItems);

  static constexpr std::array<std::string_view, 6> kTopics = {
      "caplet/radio/lora868",
      "caplet/vault/stm32u5",
      "caplet/mesh/reticulum",
      "caplet/net/yggdrasil",
      "caplet/ui/skiff.wire",
      "caplet/node/monerod0",
  };
  std::uint64_t trng = 0x123456789ABCDEF0ull;
  auto next_u64 = [&]() noexcept {
    trng ^= trng >> 12u;
    trng ^= trng << 25u;
    trng ^= trng >> 27u;
    return trng * 0x2545F4914F6CDD1Dull;
  };
  for (std::size_t i = 0; i < kItems; ++i) {
    const std::uint64_t r = next_u64();
    // Keep low 7 bits != 0x7E/0x7F and high byte != 0xFE/0xFF so LEB128 never emits 0xFE or 0xFF.
    std::uint32_t id = static_cast<std::uint32_t>(((r >> 8u) % 60u) * 128u + (r % 120u));
    std::uint32_t lat = static_cast<std::uint32_t>((r >> 16u) % 120u);
    std::pmr::string topic(kTopics[r % kTopics.size()], &orig_arena);
    topic.push_back('/');
    // Add 8 pseudo-random base36 chars so zstd compression ratio is realistic (~2.5-3x)
    static constexpr char kAlpha[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    std::uint64_t x = next_u64();
    for (int k = 0; k < 8; ++k) {
      topic.push_back(kAlpha[x % 36u]);
      x /= 36u;
    }
    orig.items.push_back(TelemetryItem{
        (r & 1u) != 0,
        static_cast<std::uint8_t>((r >> 1u) & 7u),
        static_cast<std::uint8_t>((r >> 4u) % 14u),
        id,
        lat,
        std::move(topic),
    });
  }

  auto clean_bolt = bolt::write(orig);
  for (std::byte b : clean_bolt) {
    require(is_kept_byte(b), "test data must not contain sentinel bytes 0xFE/0xFF");
  }

  // Inject ~15% sentinel bytes (0xFE / 0xFF) before compression.
  std::vector<std::byte> noisy;
  noisy.reserve(clean_bolt.size() + clean_bolt.size() / 6u);
  for (std::size_t i = 0; i < clean_bolt.size(); ++i) {
    noisy.push_back(clean_bolt[i]);
    if ((i % 7u) == 3u) noisy.push_back((i & 1u) ? std::byte{0xFE} : std::byte{0xFF});
  }

  // Compress with real libzstd (level 3)
  std::vector<std::byte> compressed(ZSTD_compressBound(noisy.size()));
  const std::size_t comp_sz = ZSTD_compress(compressed.data(), compressed.size(), noisy.data(), noisy.size(), 3);
  require(!ZSTD_isError(comp_sz), "ZSTD_compress failed");
  compressed.resize(comp_sz);

  // Vernam OTP key + XOR encrypt
  std::vector<std::byte> vernam_key(comp_sz);
  std::uint64_t rng = 0x9E3779B97F4A7C15ull;
  for (std::size_t i = 0; i < comp_sz; ++i) {
    rng ^= rng >> 12u;
    rng ^= rng << 25u;
    rng ^= rng >> 27u;
    vernam_key[i] = static_cast<std::byte>((rng * 0x2545F4914F6CDD1Dull) >> 56u);
  }
  std::vector<std::byte> encrypted(comp_sz);
  for (std::size_t i = 0; i < comp_sz; ++i) encrypted[i] = compressed[i] ^ vernam_key[i];

  // Base64 encode and write to file on disk
  std::string b64_file = b64_encode(encrypted);
  {
    std::FILE *fp = std::fopen(kFilePath, "wb");
    require(fp != nullptr, "fopen wb failed");
    const std::size_t nw = std::fwrite(b64_file.data(), 1u, b64_file.size(), fp);
    require(nw == b64_file.size(), "fwrite failed");
    std::fclose(fp);
  }

  std::printf("Dataset: %zu items | bolt=%.1f KB | +noise=%.1f KB | zstd=%.1f KB | b64 file=%.1f KB\n\n",
              kItems, clean_bolt.size() / 1024.0, noisy.size() / 1024.0, comp_sz / 1024.0, b64_file.size() / 1024.0);

  ZSTD_DStream *dstream = ZSTD_createDStream();
  std::vector<std::byte> pmr_buf(16u << 20);

  // ---- V1: Naive stage-by-stage std::vector buffers -------------------------
  const std::size_t v1_kb = (b64_file.size() + comp_sz * 2u + noisy.size() + clean_bolt.size()) / 1024u;
  run_bench("V1. Naive buffers (5x vector alloc/copy)", clean_bolt.size(), v1_kb, 30, [&] {
    std::ifstream ifs(kFilePath, std::ios::binary | std::ios::ate);
    const std::size_t fsz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0);
    std::string b64(fsz, '\0');
    ifs.read(b64.data(), static_cast<std::streamsize>(fsz));

    std::vector<std::byte> enc((fsz / 4u) * 3u);
    enc.resize(b64_decode_block(b64.data(), b64.size(), enc.data()));

    std::vector<std::byte> comp(enc.size());
    for (std::size_t i = 0; i < enc.size(); ++i) comp[i] = enc[i] ^ vernam_key[i];

    ZSTD_initDStream(dstream);
    ZSTD_inBuffer zin{comp.data(), comp.size(), 0u};
    std::vector<std::byte> raw;
    raw.reserve(noisy.size());
    std::array<std::byte, 64 * 1024> tmp{};
    while (zin.pos < zin.size) {
      ZSTD_outBuffer zout{tmp.data(), tmp.size(), 0u};
      const std::size_t rc = ZSTD_decompressStream(dstream, &zout, &zin);
      require(!ZSTD_isError(rc), "V1 zstd error");
      raw.insert(raw.end(), tmp.data(), tmp.data() + zout.pos);
    }

    std::vector<std::byte> clean;
    clean.reserve(raw.size());
    for (std::byte b : raw) {
      if (is_kept_byte(b)) clean.push_back(b);
    }

    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(clean, &arena, kLim);
    require_eq(got, orig, "V1");
    do_not_optimize(got);
  });

  // ---- V2: Reused scratch buffers + fused Base64/XOR + in-place filter ------
  std::string v2_b64(b64_file.size(), '\0');
  std::vector<std::byte> v2_comp((b64_file.size() / 4u) * 3u);
  std::vector<std::byte> v2_raw(noisy.size() + 64u);
  const std::size_t v2_kb = (v2_b64.capacity() + v2_comp.capacity() + v2_raw.capacity()) / 1024u;

  run_bench("V2. Reused buffers (fused b64+XOR, in-place)", clean_bolt.size(), v2_kb, 30, [&] {
    std::FILE *fp = std::fopen(kFilePath, "rb");
    const std::size_t n = std::fread(v2_b64.data(), 1u, v2_b64.size(), fp);
    std::fclose(fp);

    const std::size_t dec = b64_decode_vernam_block(v2_b64.data(), n, v2_comp.data(), vernam_key.data(), 0u);

    ZSTD_initDStream(dstream);
    ZSTD_inBuffer zin{v2_comp.data(), dec, 0u};
    ZSTD_outBuffer zout{v2_raw.data(), v2_raw.size(), 0u};
    while (zin.pos < zin.size) {
      const std::size_t rc = ZSTD_decompressStream(dstream, &zout, &zin);
      require(!ZSTD_isError(rc), "V2 zstd error");
    }

    std::size_t w = 0;
    for (std::size_t r = 0; r < zout.pos; ++r) {
      const std::byte b = v2_raw[r];
      if (is_kept_byte(b)) v2_raw[w++] = b;
    }

    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(std::span<const std::byte>(v2_raw.data(), w), &arena, kLim);
    require_eq(got, orig, "V2");
    do_not_optimize(got);
  });

  // ---- V3: Pure lazy byte-by-byte views + std::views::filter ----------------
  run_bench("V3. Pure lazy byte views + views::filter", clean_bolt.size(), 4u, 5, [&] {
    auto fview = FileCharView(kFilePath);
    auto b64v = LazyBase64View(std::move(fview));
    auto xorv = LazyVernamView(std::move(b64v), vernam_key);
    auto zstdv = LazyZstdByteView(std::move(xorv), dstream);
    auto filtered = std::move(zstdv) | std::views::filter(is_kept_byte);

    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(filtered, &arena, kLim);
    require_eq(got, orig, "V3");
    do_not_optimize(got);
  });

  // ---- V4: Chunked 16KB buffered views -> input_range -> bolt ---------------
  using Prod16 = ChunkedPipelineProducer<16 * 1024, 16 * 1024>;
  using Prod128 = ChunkedPipelineProducer<32 * 1024, 128 * 1024>;
  const std::size_t chunk16_kb = (Prod16::kB64Chunk + Prod16::kCompChunk + Prod16::kOutChunk) / 1024u;
  const std::size_t chunk128_kb = (Prod128::kB64Chunk + Prod128::kCompChunk + Prod128::kOutChunk) / 1024u;

  run_bench("V4. Chunked 16KB views -> input_range", clean_bolt.size(), chunk16_kb, 30, [&] {
    Prod16 prod(kFilePath, vernam_key, dstream);
    ChunkedInputRange<Prod16> rng(&prod);
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(rng, &arena, kLim);
    require_eq(got, orig, "V4");
    do_not_optimize(got);
  });

  // ---- V5a: Chunked 16KB buffered views -> bolt chunk_source ----------------
  run_bench("V5a. Chunked 16KB views -> bolt chunk_source", clean_bolt.size(), chunk16_kb, 30, [&] {
    Prod16 prod(kFilePath, vernam_key, dstream);
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(ChunkProducerRef<Prod16>{&prod}, &arena, kLim);
    require_eq(got, orig, "V5a");
    do_not_optimize(got);
  });

  // ---- V5b: Chunked 128KB (zstd native window) -> bolt chunk_source ---------
  run_bench("V5b. Chunked 128KB views -> bolt chunk_source", clean_bolt.size(), chunk128_kb, 30, [&] {
    auto prod = std::make_unique<Prod128>(kFilePath, vernam_key, dstream);
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(ChunkProducerRef<Prod128>{prod.get()}, &arena, kLim);
    require_eq(got, orig, "V5b");
    do_not_optimize(got);
  });

  // Breakdown of V2 stages so we see exact cost of each step!
  {
    constexpr int N = 30;
    double t_io_b64 = 0, t_zstd = 0, t_flt = 0, t_bolt = 0, t_prod16 = 0;
    for (int i = 0; i < N; ++i) {
      auto a0 = std::chrono::steady_clock::now();
      std::FILE *fp = std::fopen(kFilePath, "rb");
      const std::size_t n = std::fread(v2_b64.data(), 1u, v2_b64.size(), fp);
      std::fclose(fp);
      const std::size_t dec = b64_decode_vernam_block(v2_b64.data(), n, v2_comp.data(), vernam_key.data(), 0u);
      auto a1 = std::chrono::steady_clock::now();
      ZSTD_initDStream(dstream);
      ZSTD_inBuffer zin{v2_comp.data(), dec, 0u};
      ZSTD_outBuffer zout{v2_raw.data(), v2_raw.size(), 0u};
      while (zin.pos < zin.size) ZSTD_decompressStream(dstream, &zout, &zin);
      auto a2 = std::chrono::steady_clock::now();
      std::size_t w = 0;
      for (std::size_t r = 0; r < zout.pos; ++r) {
        const std::byte b = v2_raw[r];
        if (is_kept_byte(b)) v2_raw[w++] = b;
      }
      auto a3 = std::chrono::steady_clock::now();
      std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
      auto got = bolt::try_read<TelemetryBatch>(std::span<const std::byte>(v2_raw.data(), w), &arena, kLim);
      do_not_optimize(got);
      auto a4 = std::chrono::steady_clock::now();
      t_io_b64 += std::chrono::duration<double, std::milli>(a1 - a0).count();
      t_zstd += std::chrono::duration<double, std::milli>(a2 - a1).count();
      t_flt += std::chrono::duration<double, std::milli>(a3 - a2).count();
      t_bolt += std::chrono::duration<double, std::milli>(a4 - a3).count();

      auto p0 = std::chrono::steady_clock::now();
      Prod16 prod(kFilePath, vernam_key, dstream);
      std::size_t total = 0;
      for (auto ch = prod.next_chunk(); !ch.empty(); ch = prod.next_chunk()) total += ch.size();
      do_not_optimize(total);
      auto p1 = std::chrono::steady_clock::now();
      t_prod16 += std::chrono::duration<double, std::milli>(p1 - p0).count();
    }
    std::printf("\nStage breakdown (V2): file+b64+XOR=%.2f ms | zstd=%.2f ms | filter=%.2f ms | bolt=%.2f ms\n",
                t_io_b64 / N, t_zstd / N, t_flt / N, t_bolt / N);
    std::printf("Prod16 (file+b64+XOR+zstd+filter in 16KB chunks, no bolt): %.2f ms\n", t_prod16 / N);
  }

  ZSTD_freeDStream(dstream);
  std::remove(kFilePath);
  return 0;
}
