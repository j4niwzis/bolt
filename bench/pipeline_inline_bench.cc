// SPDX-License-Identifier: AGPL-3.0-only
// Honest full-visibility benchmark (ZERO .so calls in the hot loop!):
// File -> Base64 decode -> Vernam OTP XOR -> Inline streaming LZ77 (LZ4-style) decompress
//      -> Byte filter (drop 0xFE / 0xFF) -> bolt::try_read<TelemetryBatch>
// Compiler sees 100% of every stage (file buffer, base64, vernam, LZ77, filter, bolt).
#include <cstdio>
#include <cstring>

import std;
import bolt;

namespace {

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
    std::fprintf(stderr, "%s FAILED: decoded != orig\n", tag);
    std::exit(1);
  }
}

template <class T>
void do_not_optimize(const T &x) {
  asm volatile("" : : "r,m"(x) : "memory");
}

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

// ---- Base64 ---------------------------------------------------------------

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

inline std::size_t b64_decode_block(const char *src, std::size_t len, std::byte *dst) noexcept {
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

inline std::size_t b64_decode_vernam_block(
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

// ---- Fully inline, streaming LZ4-format compressor & decompressor ----------
// Token byte: high nibble = lit_len (15 -> +extra bytes), low nibble = match_len - 4 (15 -> +extra bytes).
// Matches use 16-bit LE offset (1..65535) in a 64KB sliding ring window -> works in O(1) RAM!

std::vector<std::byte> lz4_compress(std::span<const std::byte> in) {
  std::vector<std::byte> out;
  out.reserve(in.size());
  std::array<std::uint32_t, 4096> htab{};
  htab.fill(0xFFFFFFFFu);

  auto hash4 = [&](std::size_t p) noexcept -> std::size_t {
    std::uint32_t v = 0;
    std::memcpy(&v, in.data() + p, 4u);
    return ((v * 2654435761u) >> 20u) & 4095u;
  };
  auto emit_len = [&](std::size_t len) {
    while (len >= 255u) {
      out.push_back(std::byte{255});
      len -= 255u;
    }
    out.push_back(static_cast<std::byte>(len));
  };

  std::size_t anchor = 0;
  std::size_t i = 0;
  const std::size_t limit = in.size() >= 12u ? in.size() - 8u : 0u;
  while (i < limit) {
    const std::size_t h = hash4(i);
    const std::uint32_t ref = htab[h];
    htab[h] = static_cast<std::uint32_t>(i);
    if (ref != 0xFFFFFFFFu && i - ref <= 65535u && i > ref &&
        std::memcmp(in.data() + ref, in.data() + i, 4u) == 0) {
      std::size_t mlen = 4u;
      while (i + mlen < limit && in[ref + mlen] == in[i + mlen]) ++mlen;
      const std::size_t llen = i - anchor;
      const std::uint8_t tok_l = static_cast<std::uint8_t>(std::min<std::size_t>(llen, 15u));
      const std::uint8_t tok_m = static_cast<std::uint8_t>(std::min<std::size_t>(mlen - 4u, 15u));
      out.push_back(static_cast<std::byte>((tok_l << 4u) | tok_m));
      if (llen >= 15u) emit_len(llen - 15u);
      for (std::size_t k = 0; k < llen; ++k) out.push_back(in[anchor + k]);
      const std::uint16_t off = static_cast<std::uint16_t>(i - ref);
      out.push_back(static_cast<std::byte>(off & 0xFFu));
      out.push_back(static_cast<std::byte>(off >> 8u));
      if (mlen - 4u >= 15u) emit_len((mlen - 4u) - 15u);
      i += mlen;
      anchor = i;
    } else {
      ++i;
    }
  }
  // Trailing literals (last sequence has no match!)
  const std::size_t llen = in.size() - anchor;
  const std::uint8_t tok_l = static_cast<std::uint8_t>(std::min<std::size_t>(llen, 15u));
  out.push_back(static_cast<std::byte>(tok_l << 4u));
  if (llen >= 15u) emit_len(llen - 15u);
  for (std::size_t k = 0; k < llen; ++k) out.push_back(in[anchor + k]);
  return out;
}

// Fast block LZ4 decompressor (for V1/V2 bare-buffer pipelines — 100% inline!)
inline std::size_t lz4_decompress_block(std::span<const std::byte> in, std::byte *dst) noexcept {
  std::size_t ip = 0;
  std::size_t op = 0;
  const std::size_t n = in.size();
  while (ip < n) {
    const std::uint8_t tok = std::to_integer<std::uint8_t>(in[ip++]);
    std::size_t llen = tok >> 4u;
    if (llen == 15u) {
      std::uint8_t b;
      do {
        b = std::to_integer<std::uint8_t>(in[ip++]);
        llen += b;
      } while (b == 255u);
    }
    if (llen > 0u) {
      std::memcpy(dst + op, in.data() + ip, llen);
      ip += llen;
      op += llen;
    }
    if (ip >= n) break;
    const std::uint16_t off = static_cast<std::uint16_t>(
        std::to_integer<std::uint16_t>(in[ip]) | (std::to_integer<std::uint16_t>(in[ip + 1u]) << 8u));
    ip += 2u;
    std::size_t mlen = (tok & 0xFu) + 4u;
    if ((tok & 0xFu) == 15u) {
      std::uint8_t b;
      do {
        b = std::to_integer<std::uint8_t>(in[ip++]);
        mlen += b;
      } while (b == 255u);
    }
    std::size_t ref = op - off;
    if (off >= mlen) {
      std::memcpy(dst + op, dst + ref, mlen);
      op += mlen;
    } else {
      for (std::size_t k = 0; k < mlen; ++k) dst[op++] = dst[ref++];
    }
  }
  return op;
}

// Streaming LZ4 decompressor state machine with 64KB ring window (100% inline!).
struct Lz4StreamDecoder {
  static constexpr std::size_t kWinMask = 65535u;
  enum class State : std::uint8_t { Token, LitLenExt, Literals, OffLo, OffHi, MatchLenExt, MatchCopy, Done };

  std::array<std::byte, 65536> win{};
  std::size_t wpos = 0;
  State st = State::Token;
  std::uint8_t tok = 0;
  std::size_t rem = 0;
  std::uint16_t off = 0;
  std::size_t match_rem = 0;

  void reset() noexcept {
    wpos = 0;
    st = State::Token;
    tok = 0;
    rem = 0;
    off = 0;
    match_rem = 0;
  }

  // Pull-one-byte API for pure lazy C++26 views (100% inline, compiler sees the whole loop!)
  template <class PullInByte>
  inline bool next_byte(PullInByte &&pull_in, std::byte &out_b) noexcept {
    for (;;) {
      switch (st) {
        case State::Literals: {
          std::byte b{};
          if (!pull_in(b)) { st = State::Done; return false; }
          win[wpos++ & kWinMask] = b;
          out_b = b;
          if (--rem == 0u) st = State::OffLo;
          return true;
        }
        case State::MatchCopy: {
          const std::byte b = win[(wpos - off) & kWinMask];
          win[wpos++ & kWinMask] = b;
          out_b = b;
          if (--match_rem == 0u) st = State::Token;
          return true;
        }
        case State::Token: {
          std::byte tb{};
          if (!pull_in(tb)) { st = State::Done; return false; }
          tok = std::to_integer<std::uint8_t>(tb);
          rem = tok >> 4u;
          if (rem == 15u) st = State::LitLenExt;
          else if (rem > 0u) st = State::Literals;
          else st = State::OffLo;
          break;
        }
        case State::LitLenExt: {
          std::byte eb{};
          if (!pull_in(eb)) { st = State::Done; return false; }
          const std::uint8_t v = std::to_integer<std::uint8_t>(eb);
          rem += v;
          if (v != 255u) st = State::Literals;
          break;
        }
        case State::OffLo: {
          std::byte ob{};
          if (!pull_in(ob)) { st = State::Done; return false; }
          off = std::to_integer<std::uint16_t>(ob);
          st = State::OffHi;
          break;
        }
        case State::OffHi: {
          std::byte ob{};
          if (!pull_in(ob)) { st = State::Done; return false; }
          off |= static_cast<std::uint16_t>(std::to_integer<std::uint16_t>(ob) << 8u);
          match_rem = (tok & 0xFu) + 4u;
          st = ((tok & 0xFu) == 15u) ? State::MatchLenExt : State::MatchCopy;
          break;
        }
        case State::MatchLenExt: {
          std::byte eb{};
          if (!pull_in(eb)) { st = State::Done; return false; }
          const std::uint8_t v = std::to_integer<std::uint8_t>(eb);
          match_rem += v;
          if (v != 255u) st = State::MatchCopy;
          break;
        }
        case State::Done:
          return false;
      }
    }
  }

  // Chunked streaming decompress into dst[0..cap) (100% inline, O(1) RAM!)
  std::size_t decompress_chunk(
      const std::byte *in, std::size_t in_size, std::size_t &in_pos, std::byte *dst, std::size_t cap) noexcept {
    std::size_t op = 0;
    while (op < cap) {
      switch (st) {
        case State::Literals: {
          const std::size_t avail = in_size - in_pos;
          if (avail == 0u) return op;
          const std::size_t take = std::min({rem, avail, cap - op});
          std::memcpy(dst + op, in + in_pos, take);
          // Mirror into 64KB ring window
          const std::size_t wi = wpos & kWinMask;
          const std::size_t first = std::min(take, 65536u - wi);
          std::memcpy(win.data() + wi, in + in_pos, first);
          if (take > first) std::memcpy(win.data(), in + in_pos + first, take - first);
          wpos += take;
          in_pos += take;
          op += take;
          rem -= take;
          if (rem == 0u) st = State::OffLo;
          break;
        }
        case State::MatchCopy: {
          const std::size_t take = std::min(match_rem, cap - op);
          for (std::size_t k = 0; k < take; ++k) {
            const std::byte b = win[(wpos - off) & kWinMask];
            win[wpos++ & kWinMask] = b;
            dst[op++] = b;
          }
          match_rem -= take;
          if (match_rem == 0u) st = State::Token;
          break;
        }
        case State::Token: {
          if (in_pos >= in_size) return op;
          tok = std::to_integer<std::uint8_t>(in[in_pos++]);
          rem = tok >> 4u;
          if (rem == 15u) st = State::LitLenExt;
          else if (rem > 0u) st = State::Literals;
          else st = State::OffLo;
          break;
        }
        case State::LitLenExt: {
          if (in_pos >= in_size) return op;
          const std::uint8_t v = std::to_integer<std::uint8_t>(in[in_pos++]);
          rem += v;
          if (v != 255u) st = State::Literals;
          break;
        }
        case State::OffLo: {
          if (in_pos >= in_size) return op;
          off = std::to_integer<std::uint16_t>(in[in_pos++]);
          st = State::OffHi;
          break;
        }
        case State::OffHi: {
          if (in_pos >= in_size) return op;
          off |= static_cast<std::uint16_t>(std::to_integer<std::uint16_t>(in[in_pos++]) << 8u);
          match_rem = (tok & 0xFu) + 4u;
          st = ((tok & 0xFu) == 15u) ? State::MatchLenExt : State::MatchCopy;
          break;
        }
        case State::MatchLenExt: {
          if (in_pos >= in_size) return op;
          const std::uint8_t v = std::to_integer<std::uint8_t>(in[in_pos++]);
          match_rem += v;
          if (v != 255u) st = State::MatchCopy;
          break;
        }
        case State::Done:
          return op;
      }
    }
    return op;
  }
};

// ---- V3: Pure zero-shared_ptr, 100%-visible C++26 lazy byte views ---------

struct BufferedFileState {
  static constexpr std::size_t kBuf = 16 * 1024;
  std::FILE *fp = nullptr;
  std::array<char, kBuf> buf{};
  std::size_t pos = 0;
  std::size_t len = 0;

  explicit BufferedFileState(const char *path) : fp(std::fopen(path, "rb")) {}
  ~BufferedFileState() {
    if (fp) std::fclose(fp);
  }
  BufferedFileState(const BufferedFileState &) = delete;
  BufferedFileState &operator=(const BufferedFileState &) = delete;

  inline bool get(char &c) noexcept {
    if (pos == len) [[unlikely]] {
      len = std::fread(buf.data(), 1u, kBuf, fp);
      pos = 0;
      if (len == 0u) return false;
    }
    c = buf[pos++];
    return true;
  }
};

struct FileCharView : std::ranges::view_interface<FileCharView> {
  BufferedFileState *st;
  char cur{};
  bool ok = false;

  explicit FileCharView(BufferedFileState *s) : st(s) { ok = st->get(cur); }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = char;
    FileCharView *v;
    inline char operator*() const noexcept { return v->cur; }
    inline iterator &operator++() noexcept {
      v->ok = v->st->get(v->cur);
      return *this;
    }
    inline void operator++(int) noexcept { ++(*this); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return !v->ok; }
  };
  iterator begin() noexcept { return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

template <std::ranges::input_range Upstream>
struct InlineBase64View : std::ranges::view_interface<InlineBase64View<Upstream>> {
  Upstream up;
  std::ranges::iterator_t<Upstream> it;
  std::ranges::sentinel_t<Upstream> end_;
  std::array<std::byte, 3> out{};
  std::uint8_t idx = 0;
  std::uint8_t len = 0;

  explicit InlineBase64View(Upstream u) : up(std::move(u)), it(std::ranges::begin(up)), end_(std::ranges::end(up)) {
    refill();
  }
  inline void refill() noexcept {
    idx = 0;
    len = 0;
    if (it == end_) return;
    char q[4]{'=', '=', '=', '='};
    for (int k = 0; k < 4 && it != end_; ++k) {
      q[k] = *it;
      ++it;
    }
    len = static_cast<std::uint8_t>(b64_decode_block(q, 4u, out.data()));
  }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    InlineBase64View *v;
    inline std::byte operator*() const noexcept { return v->out[v->idx]; }
    inline iterator &operator++() noexcept {
      if (++v->idx >= v->len) v->refill();
      return *this;
    }
    inline void operator++(int) noexcept { ++(*this); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return v->len == 0u; }
  };
  iterator begin() noexcept { return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

template <std::ranges::input_range Upstream>
struct InlineVernamView : std::ranges::view_interface<InlineVernamView<Upstream>> {
  Upstream up;
  std::ranges::iterator_t<Upstream> it;
  std::ranges::sentinel_t<Upstream> end_;
  const std::byte *key;
  std::size_t pos = 0;

  InlineVernamView(Upstream u, std::span<const std::byte> k)
      : up(std::move(u)), it(std::ranges::begin(up)), end_(std::ranges::end(up)), key(k.data()) {}

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    InlineVernamView *v;
    inline std::byte operator*() const noexcept { return (*v->it) ^ v->key[v->pos]; }
    inline iterator &operator++() noexcept {
      ++v->it;
      ++v->pos;
      return *this;
    }
    inline void operator++(int) noexcept { ++(*this); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return v->it == v->end_; }
  };
  iterator begin() noexcept { return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

template <std::ranges::input_range Upstream>
struct InlineLz4View : std::ranges::view_interface<InlineLz4View<Upstream>> {
  Upstream up;
  std::ranges::iterator_t<Upstream> it;
  std::ranges::sentinel_t<Upstream> end_;
  Lz4StreamDecoder *dec;
  std::byte cur{};
  bool has = false;

  InlineLz4View(Upstream u, Lz4StreamDecoder *d)
      : up(std::move(u)), it(std::ranges::begin(up)), end_(std::ranges::end(up)), dec(d) {
    dec->reset();
    advance();
  }

  inline void advance() noexcept {
    has = dec->next_byte([this](std::byte &b) noexcept -> bool {
      if (it == end_) return false;
      b = *it;
      ++it;
      return true;
    }, cur);
  }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    InlineLz4View *v;
    inline std::byte operator*() const noexcept { return v->cur; }
    inline iterator &operator++() noexcept {
      v->advance();
      return *this;
    }
    inline void operator++(int) noexcept { ++(*this); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return !v->has; }
  };
  iterator begin() noexcept { return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

// ---- V4 & V5: Chunked 16KB buffered views (100% inline!) ------------------

struct ChunkedLz4Producer {
  static constexpr std::size_t kB64Chunk = 16 * 1024;
  static constexpr std::size_t kCompChunk = (kB64Chunk / 4) * 3;
  static constexpr std::size_t kOutChunk = 16 * 1024;

  std::FILE *fp = nullptr;
  const std::byte *key;
  std::size_t key_pos = 0;
  Lz4StreamDecoder *dec;
  std::array<char, kB64Chunk> b64_buf{};
  std::array<std::byte, kCompChunk> comp_buf{};
  std::array<std::byte, kOutChunk> out_buf{};
  std::size_t comp_size = 0;
  std::size_t comp_pos = 0;
  bool eof_file = false;

  ChunkedLz4Producer(const char *path, std::span<const std::byte> k, Lz4StreamDecoder *d)
      : fp(std::fopen(path, "rb")), key(k.data()), dec(d) {
    dec->reset();
  }
  ~ChunkedLz4Producer() {
    if (fp) std::fclose(fp);
  }
  ChunkedLz4Producer(const ChunkedLz4Producer &) = delete;
  ChunkedLz4Producer &operator=(const ChunkedLz4Producer &) = delete;

  inline std::span<const std::byte> next_chunk() noexcept {
    for (;;) {
      if (comp_pos == comp_size && !eof_file) {
        const std::size_t n = std::fread(b64_buf.data(), 1u, kB64Chunk, fp);
        if (n == 0u) {
          eof_file = true;
        } else {
          comp_size = b64_decode_vernam_block(b64_buf.data(), n, comp_buf.data(), key, key_pos);
          key_pos += comp_size;
          comp_pos = 0;
        }
      }
      const std::size_t n_out = dec->decompress_chunk(comp_buf.data(), comp_size, comp_pos, out_buf.data(), kOutChunk);
      if (n_out == 0u) {
        if (eof_file && comp_pos == comp_size) return {};
        continue;
      }
      std::size_t w = 0;
      for (std::size_t r = 0; r < n_out; ++r) {
        const std::byte b = out_buf[r];
        if (is_kept_byte(b)) out_buf[w++] = b;
      }
      if (w > 0u) return std::span<const std::byte>(out_buf.data(), w);
    }
  }
};

struct ChunkedInputRange : std::ranges::view_interface<ChunkedInputRange> {
  ChunkedLz4Producer *prod;
  std::span<const std::byte> cur{};
  std::size_t idx = 0;

  explicit ChunkedInputRange(ChunkedLz4Producer *p) : prod(p) { cur = prod->next_chunk(); }

  struct iterator {
    using difference_type = std::ptrdiff_t;
    using value_type = std::byte;
    ChunkedInputRange *r;
    inline std::byte operator*() const noexcept { return r->cur[r->idx]; }
    inline iterator &operator++() noexcept {
      if (++r->idx >= r->cur.size()) [[unlikely]] {
        r->cur = r->prod->next_chunk();
        r->idx = 0;
      }
      return *this;
    }
    inline void operator++(int) noexcept { ++(*this); }
    inline bool operator==(std::default_sentinel_t) const noexcept { return r->cur.empty(); }
  };
  iterator begin() noexcept { return iterator{this}; }
  std::default_sentinel_t end() const noexcept { return {}; }
};

struct ChunkProdRef {
  ChunkedLz4Producer *p;
  inline std::span<const std::byte> next_chunk() noexcept { return p->next_chunk(); }
};

template <class Fn>
void run_bench(std::string_view label, std::size_t bolt_bytes, std::size_t tmp_kb, int iters, Fn &&fn) {
  fn(); // warmup + verify
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const double ms = (sec * 1e3) / iters;
  const double mbps = (static_cast<double>(bolt_bytes) * iters) / (sec * 1e6);
  std::printf("%-46.*s  %6.2f ms   %7.1f MB/s   (~%4zu KB tmp)\n",
              static_cast<int>(label.size()), label.data(), ms, mbps, tmp_kb);
}

} // namespace

int main() {
  constexpr const char *kFilePath = "/tmp/bolt_inline_pipeline.b64";
  constexpr std::size_t kItems = 40000;
  constexpr bolt::limits kLim{.max_bytes = 32u << 20, .max_elements = 100000u, .max_depth = 16u};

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
  static constexpr char kAlpha[] = "0123456789abcdefghijklmnopqrstuvwxyz";
  for (std::size_t i = 0; i < kItems; ++i) {
    const std::uint64_t r = next_u64();
    std::uint32_t id = static_cast<std::uint32_t>(((r >> 8u) % 60u) * 128u + (r % 120u));
    std::uint32_t lat = static_cast<std::uint32_t>((r >> 16u) % 120u);
    std::pmr::string topic(kTopics[r % kTopics.size()], &orig_arena);
    topic.push_back('/');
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
  for (std::byte b : clean_bolt) require(is_kept_byte(b), "sentinel in clean_bolt");

  std::vector<std::byte> noisy;
  noisy.reserve(clean_bolt.size() + clean_bolt.size() / 6u);
  for (std::size_t i = 0; i < clean_bolt.size(); ++i) {
    noisy.push_back(clean_bolt[i]);
    if ((i % 7u) == 3u) noisy.push_back((i & 1u) ? std::byte{0xFE} : std::byte{0xFF});
  }

  auto compressed = lz4_compress(noisy);
  const std::size_t comp_sz = compressed.size();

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

  std::string b64_file = b64_encode(encrypted);
  {
    std::FILE *fp = std::fopen(kFilePath, "wb");
    require(fp != nullptr, "fopen wb");
    require(std::fwrite(b64_file.data(), 1u, b64_file.size(), fp) == b64_file.size(), "fwrite");
    std::fclose(fp);
  }

  std::printf("Dataset: %zu items | bolt=%.1f KB | +noise=%.1f KB | LZ4=%.1f KB | b64 file=%.1f KB\n\n",
              kItems, clean_bolt.size() / 1024.0, noisy.size() / 1024.0, comp_sz / 1024.0, b64_file.size() / 1024.0);

  auto lz4_dec = std::make_unique<Lz4StreamDecoder>();
  std::vector<std::byte> pmr_buf(16u << 20);

  // V1: Naive vectors
  const std::size_t v1_kb = (b64_file.size() + comp_sz * 2u + noisy.size() + clean_bolt.size()) / 1024u;
  run_bench("V1. Naive buffers (5x vector alloc/copy)", clean_bolt.size(), v1_kb, 40, [&] {
    std::ifstream ifs(kFilePath, std::ios::binary | std::ios::ate);
    const std::size_t fsz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0);
    std::string b64(fsz, '\0');
    ifs.read(b64.data(), static_cast<std::streamsize>(fsz));

    std::vector<std::byte> enc((fsz / 4u) * 3u);
    enc.resize(b64_decode_block(b64.data(), b64.size(), enc.data()));

    std::vector<std::byte> comp(enc.size());
    for (std::size_t i = 0; i < enc.size(); ++i) comp[i] = enc[i] ^ vernam_key[i];

    std::vector<std::byte> raw(noisy.size() + 64u);
    raw.resize(lz4_decompress_block(comp, raw.data()));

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

  // V2: Reused buffers (fused b64+XOR, in-place filter)
  std::string v2_b64(b64_file.size(), '\0');
  std::vector<std::byte> v2_comp((b64_file.size() / 4u) * 3u);
  std::vector<std::byte> v2_raw(noisy.size() + 64u);
  const std::size_t v2_kb = (v2_b64.capacity() + v2_comp.capacity() + v2_raw.capacity()) / 1024u;

  run_bench("V2. Reused buffers (fused b64+XOR, in-place)", clean_bolt.size(), v2_kb, 40, [&] {
    std::FILE *fp = std::fopen(kFilePath, "rb");
    const std::size_t n = std::fread(v2_b64.data(), 1u, v2_b64.size(), fp);
    std::fclose(fp);

    const std::size_t dec = b64_decode_vernam_block(v2_b64.data(), n, v2_comp.data(), vernam_key.data(), 0u);
    const std::size_t raw_n = lz4_decompress_block(std::span<const std::byte>(v2_comp.data(), dec), v2_raw.data());

    std::size_t w = 0;
    for (std::size_t r = 0; r < raw_n; ++r) {
      const std::byte b = v2_raw[r];
      if (is_kept_byte(b)) v2_raw[w++] = b;
    }

    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(std::span<const std::byte>(v2_raw.data(), w), &arena, kLim);
    require_eq(got, orig, "V2");
    do_not_optimize(got);
  });

  // V3: Pure lazy byte views — 100% inline, ZERO .so calls, ZERO shared_ptr!
  run_bench("V3. Pure lazy byte views (100% inline + filter)", clean_bolt.size(), 80u, 20, [&] {
    BufferedFileState fst(kFilePath);
    auto fview = FileCharView(&fst);
    auto b64v = InlineBase64View(std::move(fview));
    auto xorv = InlineVernamView(std::move(b64v), vernam_key);
    auto lzv = InlineLz4View(std::move(xorv), lz4_dec.get());
    auto filtered = std::move(lzv) | std::views::filter(is_kept_byte);

    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(filtered, &arena, kLim);
    require_eq(got, orig, "V3");
    do_not_optimize(got);
  });

  // V4: Chunked 16KB buffered views -> input_range
  const std::size_t chunk_kb = (ChunkedLz4Producer::kB64Chunk + ChunkedLz4Producer::kCompChunk +
                                ChunkedLz4Producer::kOutChunk + 65536u) / 1024u;
  run_bench("V4. Chunked 16KB views -> input_range", clean_bolt.size(), chunk_kb, 40, [&] {
    ChunkedLz4Producer prod(kFilePath, vernam_key, lz4_dec.get());
    ChunkedInputRange rng(&prod);
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(rng, &arena, kLim);
    require_eq(got, orig, "V4");
    do_not_optimize(got);
  });

  // V5: Chunked 16KB buffered views -> bolt chunk_source
  run_bench("V5. Chunked 16KB views -> bolt chunk_source", clean_bolt.size(), chunk_kb, 40, [&] {
    ChunkedLz4Producer prod(kFilePath, vernam_key, lz4_dec.get());
    std::pmr::monotonic_buffer_resource arena(pmr_buf.data(), pmr_buf.size(), std::pmr::null_memory_resource());
    auto got = bolt::try_read<TelemetryBatch>(ChunkProdRef{&prod}, &arena, kLim);
    require_eq(got, orig, "V5");
    do_not_optimize(got);
  });

  std::remove(kFilePath);
  return 0;
}
