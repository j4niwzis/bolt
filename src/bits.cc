// SPDX-License-Identifier: AGPL-3.0-only
// bolt.bits: single-pass canonical bit/byte writer & bounds-checked reader
// supporting contiguous spans (std::byte / char / uint8_t), input_iterator/input_range,
// zero-alloc streaming byte_iterator, AVX2/SSE2/NEON/SWAR SIMD kernels,
// and strict UB-free object model (zero reinterpret_cast).
module;
#include <cstring>
#include <version>
export module bolt.bits;

import std;
import splice;

export namespace bolt {

#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
inline constexpr bool has_start_lifetime_as = true;
#else
inline constexpr bool has_start_lifetime_as = false;
#endif

struct empty_error_base {
  friend constexpr bool operator==(const empty_error_base &, const empty_error_base &) = default;
};

struct bolt_error : std::runtime_error {
  std::size_t bit_offset = 0;

  explicit bolt_error(std::size_t pos, const char *msg = "bolt error")
      : std::runtime_error(msg), bit_offset(pos) {}

  [[nodiscard]] std::size_t byte_offset() const noexcept { return bit_offset / 8u; }
};

namespace err_base {

template <class Base>
struct unexpected_eof : Base {
  static constexpr const char *message = "bolt: unexpected eof";
  constexpr unexpected_eof() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit unexpected_eof(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const unexpected_eof &, const unexpected_eof &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct buffer_too_small : Base {
  static constexpr const char *message = "bolt: output buffer too small";
  constexpr buffer_too_small() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit buffer_too_small(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const buffer_too_small &, const buffer_too_small &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct trailing_data : Base {
  static constexpr const char *message = "bolt: trailing data after decoded value";
  constexpr trailing_data() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit trailing_data(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const trailing_data &, const trailing_data &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct non_canonical_padding : Base {
  static constexpr const char *message = "bolt: non-zero canonical padding bits";
  constexpr non_canonical_padding() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit non_canonical_padding(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const non_canonical_padding &, const non_canonical_padding &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct non_canonical_varint : Base {
  static constexpr const char *message = "bolt: non-canonical overlong varint";
  constexpr non_canonical_varint() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit non_canonical_varint(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const non_canonical_varint &, const non_canonical_varint &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct varint_overflow : Base {
  static constexpr const char *message = "bolt: varint overflow";
  constexpr varint_overflow() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit varint_overflow(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const varint_overflow &, const varint_overflow &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct invalid_variant_index : Base {
  static constexpr const char *message = "bolt: invalid variant index";
  std::size_t index = 0;
  std::size_t max_alternatives = 0;
  constexpr invalid_variant_index(std::size_t idx = 0, std::size_t max_alt = 0) noexcept
    requires std::same_as<Base, empty_error_base>
      : index(idx), max_alternatives(max_alt) {}
  explicit invalid_variant_index(std::size_t pos, std::size_t idx = 0, std::size_t max_alt = 0)
    requires std::derived_from<Base, bolt_error>
      : Base(pos, message), index(idx), max_alternatives(max_alt) {}
  friend constexpr bool operator==(const invalid_variant_index &, const invalid_variant_index &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct out_of_range : Base {
  static constexpr const char *message = "bolt: value out of range";
  constexpr out_of_range() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit out_of_range(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const out_of_range &, const out_of_range &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct non_finite_float : Base {
  static constexpr const char *message = "bolt: non-finite floating-point value";
  constexpr non_finite_float() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit non_finite_float(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const non_finite_float &, const non_finite_float &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct invalid_utf8 : Base {
  static constexpr const char *message = "bolt: invalid UTF-8 sequence";
  constexpr invalid_utf8() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit invalid_utf8(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const invalid_utf8 &, const invalid_utf8 &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct length_limit_exceeded : Base {
  static constexpr const char *message = "bolt: length limit exceeded";
  std::size_t actual = 0;
  std::size_t limit = 0;
  constexpr length_limit_exceeded(std::size_t a = 0, std::size_t l = 0) noexcept
    requires std::same_as<Base, empty_error_base>
      : actual(a), limit(l) {}
  explicit length_limit_exceeded(std::size_t pos, std::size_t a = 0, std::size_t l = 0)
    requires std::derived_from<Base, bolt_error>
      : Base(pos, message), actual(a), limit(l) {}
  friend constexpr bool operator==(const length_limit_exceeded &, const length_limit_exceeded &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct element_limit_exceeded : Base {
  static constexpr const char *message = "bolt: element limit exceeded";
  std::size_t actual = 0;
  std::size_t limit = 0;
  constexpr element_limit_exceeded(std::size_t a = 0, std::size_t l = 0) noexcept
    requires std::same_as<Base, empty_error_base>
      : actual(a), limit(l) {}
  explicit element_limit_exceeded(std::size_t pos, std::size_t a = 0, std::size_t l = 0)
    requires std::derived_from<Base, bolt_error>
      : Base(pos, message), actual(a), limit(l) {}
  friend constexpr bool operator==(const element_limit_exceeded &, const element_limit_exceeded &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct depth_limit_exceeded : Base {
  static constexpr const char *message = "bolt: nesting depth limit exceeded";
  std::size_t limit = 0;
  constexpr depth_limit_exceeded(std::size_t l = 0) noexcept
    requires std::same_as<Base, empty_error_base>
      : limit(l) {}
  explicit depth_limit_exceeded(std::size_t pos, std::size_t l = 0)
    requires std::derived_from<Base, bolt_error>
      : Base(pos, message), limit(l) {}
  friend constexpr bool operator==(const depth_limit_exceeded &, const depth_limit_exceeded &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct allocation_limit_exceeded : Base {
  static constexpr const char *message = "bolt: allocation byte limit exceeded";
  std::size_t requested = 0;
  std::size_t limit = 0;
  constexpr allocation_limit_exceeded(std::size_t req = 0, std::size_t l = 0) noexcept
    requires std::same_as<Base, empty_error_base>
      : requested(req), limit(l) {}
  explicit allocation_limit_exceeded(std::size_t pos, std::size_t req = 0, std::size_t l = 0)
    requires std::derived_from<Base, bolt_error>
      : Base(pos, message), requested(req), limit(l) {}
  friend constexpr bool operator==(const allocation_limit_exceeded &, const allocation_limit_exceeded &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct duplicate_or_unsorted_key : Base {
  static constexpr const char *message = "bolt: duplicate or unsorted map key";
  constexpr duplicate_or_unsorted_key() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit duplicate_or_unsorted_key(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const duplicate_or_unsorted_key &, const duplicate_or_unsorted_key &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct missing_terminator : Base {
  static constexpr const char *message = "bolt: missing terminator byte";
  constexpr missing_terminator() noexcept requires std::same_as<Base, empty_error_base> = default;
  explicit missing_terminator(std::size_t pos) requires std::derived_from<Base, bolt_error> : Base(pos, message) {}
  friend constexpr bool operator==(const missing_terminator &, const missing_terminator &)
    requires std::same_as<Base, empty_error_base> = default;
};

template <class Base>
struct custom : Base {
  static constexpr const char *message = "bolt: custom codec error";
  std::uint32_t code = 0;
  constexpr custom(std::uint32_t c = 0) noexcept
    requires std::same_as<Base, empty_error_base>
      : code(c) {}
  explicit custom(std::size_t pos, std::uint32_t c = 0)
    requires std::derived_from<Base, bolt_error>
      : Base(pos, message), code(c) {}
  friend constexpr bool operator==(const custom &, const custom &)
    requires std::same_as<Base, empty_error_base> = default;
};

} // namespace err_base

// Value-based error alternatives (empty base, constexpr-friendly, used in bolt::error_kind).
namespace err {
using unexpected_eof = err_base::unexpected_eof<empty_error_base>;
using buffer_too_small = err_base::buffer_too_small<empty_error_base>;
using trailing_data = err_base::trailing_data<empty_error_base>;
using non_canonical_padding = err_base::non_canonical_padding<empty_error_base>;
using non_canonical_varint = err_base::non_canonical_varint<empty_error_base>;
using varint_overflow = err_base::varint_overflow<empty_error_base>;
using invalid_variant_index = err_base::invalid_variant_index<empty_error_base>;
using out_of_range = err_base::out_of_range<empty_error_base>;
using non_finite_float = err_base::non_finite_float<empty_error_base>;
using invalid_utf8 = err_base::invalid_utf8<empty_error_base>;
using length_limit_exceeded = err_base::length_limit_exceeded<empty_error_base>;
using element_limit_exceeded = err_base::element_limit_exceeded<empty_error_base>;
using depth_limit_exceeded = err_base::depth_limit_exceeded<empty_error_base>;
using allocation_limit_exceeded = err_base::allocation_limit_exceeded<empty_error_base>;
using duplicate_or_unsorted_key = err_base::duplicate_or_unsorted_key<empty_error_base>;
using missing_terminator = err_base::missing_terminator<empty_error_base>;
using custom = err_base::custom<empty_error_base>;
} // namespace err

// Dedicated exception hierarchy (each derives from bolt::bolt_error : std::runtime_error).
namespace ex {
using unexpected_eof = err_base::unexpected_eof<bolt_error>;
using buffer_too_small = err_base::buffer_too_small<bolt_error>;
using trailing_data = err_base::trailing_data<bolt_error>;
using non_canonical_padding = err_base::non_canonical_padding<bolt_error>;
using non_canonical_varint = err_base::non_canonical_varint<bolt_error>;
using varint_overflow = err_base::varint_overflow<bolt_error>;
using invalid_variant_index = err_base::invalid_variant_index<bolt_error>;
using out_of_range = err_base::out_of_range<bolt_error>;
using non_finite_float = err_base::non_finite_float<bolt_error>;
using invalid_utf8 = err_base::invalid_utf8<bolt_error>;
using length_limit_exceeded = err_base::length_limit_exceeded<bolt_error>;
using element_limit_exceeded = err_base::element_limit_exceeded<bolt_error>;
using depth_limit_exceeded = err_base::depth_limit_exceeded<bolt_error>;
using allocation_limit_exceeded = err_base::allocation_limit_exceeded<bolt_error>;
using duplicate_or_unsorted_key = err_base::duplicate_or_unsorted_key<bolt_error>;
using missing_terminator = err_base::missing_terminator<bolt_error>;
using custom = err_base::custom<bolt_error>;
} // namespace ex

using error_kind = spl::variant<
    err::unexpected_eof,
    err::buffer_too_small,
    err::trailing_data,
    err::non_canonical_padding,
    err::non_canonical_varint,
    err::varint_overflow,
    err::invalid_variant_index,
    err::out_of_range,
    err::non_finite_float,
    err::invalid_utf8,
    err::length_limit_exceeded,
    err::element_limit_exceeded,
    err::depth_limit_exceeded,
    err::allocation_limit_exceeded,
    err::duplicate_or_unsorted_key,
    err::missing_terminator,
    err::custom>;

struct error {
  error_kind kind{err::unexpected_eof{}};
  std::size_t bit_offset = 0;

  [[nodiscard]] constexpr std::size_t byte_offset() const noexcept { return bit_offset / 8u; }

  template <class E>
  [[nodiscard]] constexpr bool is() const noexcept {
    return spl::holds_alternative<E>(kind);
  }

  template <class E>
  [[nodiscard]] constexpr const E *as() const noexcept {
    return spl::get_if<E>(&kind);
  }

  friend constexpr bool operator==(const error &, const error &) = default;
};

template <bool Throw, class R>
using result_t = std::conditional_t<Throw, R, std::expected<R, error>>;

struct no_error_slot {};

namespace detail {

#if defined(__clang__) || defined(__GNUC__)
[[gnu::cold, gnu::noinline, noreturn]]
#else
[[noreturn]]
#endif
void throw_bolt_error_rt(error e);

[[noreturn]] constexpr void raise_error(error e) {
  if consteval {
    throw bolt_error(e.bit_offset);
  } else {
    throw_bolt_error_rt(std::move(e));
  }
}

} // namespace detail

struct limits {
  std::size_t max_bytes = 1u << 20;     // 1 MiB default total decoded byte cap
  std::size_t max_elements = 65536u;    // Max elements per container
  std::size_t max_depth = 32u;          // Max recursion/nesting depth
  bool allow_non_finite = false;        // Reject NaN / +-Inf by default
  bool check_utf8 = true;               // Strict UTF-8 validation by default
  bool verify_map_view = true;          // Verify strict key order / entry validity on map_view decode
};

// Runtime SIMD kernels (implemented in src/simd.cc with automatic x86-64 AVX2/SSE2 dispatch,
// ARM NEON, and portable SWAR — keeps SIMD intrinsics completely out of the module interface!).
namespace simd {

struct varint_batch_res {
  std::size_t bytes_consumed = 0;
  std::optional<error_kind> err{};
};

[[nodiscard]] std::size_t find_non_ascii(const char *p, std::size_t n) noexcept;
[[nodiscard]] bool all_finite_f32_rt(const float *p, std::size_t n) noexcept;
[[nodiscard]] bool all_finite_f64_rt(const double *p, std::size_t n) noexcept;
[[nodiscard]] varint_batch_res decode_uleb128_u32_batch(
    const void *src_raw, std::size_t avail, std::uint32_t *dst, std::size_t count) noexcept;
[[nodiscard]] std::size_t encode_uleb128_u32_batch(
    const std::uint32_t *src, std::size_t count, void *dst_raw, std::size_t cap, bool &ok) noexcept;

} // namespace simd

// Strictly UB-free & constexpr UTF-8 validator with AVX2 / SSE2 / NEON / SWAR ASCII fast-path.
[[nodiscard]] constexpr bool is_valid_utf8(std::string_view s) noexcept {
  const std::size_t n = s.size();
  const char *p = s.data();
  std::size_t i = 0;
  auto at = [&](std::size_t k) noexcept -> unsigned char { return static_cast<unsigned char>(p[k]); };

  while (i < n) {
    if !consteval {
      i += simd::find_non_ascii(p + i, n - i);
      if (i >= n) break;
    }
    const unsigned char c = at(i);
    if (c <= 0x7Fu) {
      ++i;
    } else if (c >= 0xC2u && c <= 0xDFu) {
      if (i + 1u >= n || (at(i + 1u) & 0xC0u) != 0x80u) return false;
      i += 2u;
    } else if (c >= 0xE0u && c <= 0xEFu) {
      if (i + 2u >= n) return false;
      const unsigned char c1 = at(i + 1u), c2 = at(i + 2u);
      if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
      if (c == 0xE0u && c1 < 0xA0u) return false;
      if (c == 0xEDu && c1 >= 0xA0u) return false;
      i += 3u;
    } else if (c >= 0xF0u && c <= 0xF4u) {
      if (i + 3u >= n) return false;
      const unsigned char c1 = at(i + 1u), c2 = at(i + 2u), c3 = at(i + 3u);
      if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
      if (c == 0xF0u && c1 < 0x90u) return false;
      if (c == 0xF4u && c1 > 0x8Fu) return false;
      i += 4u;
    } else {
      return false;
    }
  }
  return true;
}

[[nodiscard]] constexpr bool all_finite_f32(std::span<const float> xs) noexcept {
  if !consteval {
    return simd::all_finite_f32_rt(xs.data(), xs.size());
  }
  for (float x : xs) {
    if ((std::bit_cast<std::uint32_t>(x) & 0x7F800000u) == 0x7F800000u) return false;
  }
  return true;
}

[[nodiscard]] constexpr bool all_finite_f64(std::span<const double> xs) noexcept {
  if !consteval {
    return simd::all_finite_f64_rt(xs.data(), xs.size());
  }
  for (double x : xs) {
    if ((std::bit_cast<std::uint64_t>(x) & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) return false;
  }
  return true;
}

// ---- Byte sinks for bit_writer --------------------------------------------

template <class Alloc = std::allocator<std::byte>>
struct vector_sink {
  static constexpr bool supports_bulk = true;
  static constexpr bool supports_direct_u64 = false;
  std::vector<std::byte, Alloc> bytes;
  constexpr vector_sink() requires std::default_initializable<Alloc> = default;
  constexpr explicit vector_sink(const Alloc &a) : bytes(a) {}
  constexpr bool put(std::uint8_t b) {
    bytes.push_back(static_cast<std::byte>(b));
    return true;
  }
  bool put_bulk(const void *src, std::size_t n) {
    if (n == 0u) return true;
    const std::size_t old = bytes.size();
    bytes.resize(old + n);
    std::memcpy(bytes.data() + old, src, n);
    return true;
  }
  // Reserve contiguous writable scratch space for direct SIMD encoders, then commit actual length.
  void *prepare_bulk(std::size_t max_n) {
    const std::size_t old = bytes.size();
    bytes.resize(old + max_n);
    return bytes.data() + old;
  }
  void commit_bulk(std::size_t old_plus_reserved, std::size_t actual_n) {
    bytes.resize(old_plus_reserved + actual_n);
  }
  std::size_t current_size() const noexcept { return bytes.size(); }
};

template <class Alloc = std::allocator<char>>
struct string_sink {
  static constexpr bool supports_bulk = true;
  static constexpr bool supports_direct_u64 = false;
  std::basic_string<char, std::char_traits<char>, Alloc> bytes;
  constexpr string_sink() requires std::default_initializable<Alloc> = default;
  constexpr explicit string_sink(const Alloc &a) : bytes(a) {}
  constexpr bool put(std::uint8_t b) {
    bytes.push_back(static_cast<char>(b));
    return true;
  }
  bool put_bulk(const void *src, std::size_t n) {
    if (n == 0u) return true;
    const std::size_t old = bytes.size();
    bytes.resize_and_overwrite(old + n, [&](char *buf, std::size_t total) noexcept {
      std::memcpy(buf + old, src, n);
      return total;
    });
    return true;
  }
};

template <class ByteT>
  requires(std::same_as<ByteT, std::byte> || std::same_as<ByteT, char>)
struct span_sink {
  static constexpr bool supports_bulk = true;
  static constexpr bool supports_direct_u64 = true;
  std::span<ByteT> out;
  std::size_t pos = 0;
  constexpr bool put(std::uint8_t b) noexcept {
    if (pos >= out.size()) return false;
    out[pos++] = static_cast<ByteT>(b);
    return true;
  }
  bool put_bulk(const void *src, std::size_t n) noexcept {
    if (n > out.size() - pos) return false;
    if (n > 0u) std::memcpy(out.data() + pos, src, n);
    pos += n;
    return true;
  }
  // Single-instruction 8-byte store when >= 8 bytes remain (zstd-style bitbuffer flush!)
  bool try_put_u64_prefix(std::uint64_t word, std::size_t nbytes) noexcept {
    if (out.size() - pos >= 8u) {
      std::memcpy(out.data() + pos, &word, 8u);
      pos += nbytes;
      return true;
    }
    return false;
  }
};

struct counting_sink {
  static constexpr bool supports_bulk = true;
  static constexpr bool supports_direct_u64 = false;
  std::size_t bytes = 0;
  constexpr bool put(std::uint8_t) noexcept {
    ++bytes;
    return true;
  }
  constexpr bool put_bulk(const void *, std::size_t n) noexcept {
    bytes += n;
    return true;
  }
};

template <class OutIt>
struct iterator_sink {
  static constexpr bool supports_bulk = false;
  static constexpr bool supports_direct_u64 = false;
  OutIt it;
  constexpr bool put(std::uint8_t b) {
    if constexpr (requires { *it = std::byte{}; }) {
      *it++ = static_cast<std::byte>(b);
    } else {
      *it++ = static_cast<char>(b);
    }
    return true;
  }
};

// ---- Single-pass LSB-first canonical bit writer ---------------------------

template <class Sink, bool Throw = false>
class bit_writer {
public:
  static constexpr bool throws = Throw;
  Sink sink;
  std::uint64_t acc = 0;
  unsigned nbits = 0;
  std::size_t total_bits = 0;
  [[no_unique_address]] std::conditional_t<Throw, no_error_slot, std::optional<error>> err{};

  constexpr bit_writer() requires std::default_initializable<Sink> : sink() {}
  constexpr explicit bit_writer(Sink s) : sink(std::move(s)) {}

  [[nodiscard]] constexpr bool ok() const noexcept {
    if constexpr (Throw) return true;
    else return !err.has_value();
  }
  [[nodiscard]] constexpr bool is_byte_aligned() const noexcept { return (nbits & 7u) == 0u; }

  constexpr void fail(error_kind k) {
    if constexpr (Throw) {
      detail::raise_error(error{std::move(k), total_bits});
    } else {
      if (!err) err = error{std::move(k), total_bits};
    }
  }

  // Flush accumulated whole bytes: single 8-byte mov on span_sink, or deferred until >= 32 bits!
  constexpr void flush_whole_bytes() {
    const unsigned nbytes = nbits >> 3u;
    if (nbytes == 0u) return;
    if !consteval {
      if constexpr (Sink::supports_direct_u64 && std::endian::native == std::endian::little) {
        if (sink.try_put_u64_prefix(acc, nbytes)) {
          const unsigned shift = nbytes << 3u;
          acc = (shift == 64u) ? 0u : (acc >> shift);
          nbits -= shift;
          return;
        }
      }
    }
    while (nbits >= 8u) {
      if (!sink.put(static_cast<std::uint8_t>(acc & 0xFFu))) {
        fail(error_kind{err::buffer_too_small{}});
        return;
      }
      acc >>= 8u;
      nbits -= 8u;
    }
  }

  constexpr void write_bits(std::uint64_t value, unsigned count) {
    if (!ok() || count == 0u) return;
    if (count > 64u) {
      fail(error_kind{err::out_of_range{}});
      return;
    }
    const std::uint64_t mask = (count == 64u) ? ~std::uint64_t{0} : ((std::uint64_t{1} << count) - 1u);
    value &= mask;
    // Fast path: accumulate in 64-bit register; only flush when >= 32 bits buffered!
    if (count <= 64u - nbits) {
      acc |= value << nbits;
      nbits += count;
      total_bits += count;
      if (nbits >= 32u) flush_whole_bytes();
      return;
    }
    // Flush buffered whole bytes first so room opens up
    flush_whole_bytes();
    if (!ok()) return;
    if (count <= 64u - nbits) {
      acc |= value << nbits;
      nbits += count;
      total_bits += count;
      if (nbits >= 32u) flush_whole_bytes();
      return;
    }
    // Split across 64-bit boundary (nbits is 1..7, count is 58..64)
    const unsigned first = 64u - nbits;
    acc |= (value & ((std::uint64_t{1} << first) - 1u)) << nbits;
    nbits = 64u;
    total_bits += first;
    flush_whole_bytes();
    if (!ok()) return;
    const unsigned second = count - first;
    acc = value >> first;
    nbits = second;
    total_bits += second;
  }

  constexpr void write_bool(bool b) { write_bits(b ? 1u : 0u, 1u); }
  constexpr void write_u8(std::uint8_t v) { write_bits(v, 8u); }

  constexpr void align_to_byte() {
    if (!ok()) return;
    if (nbits >= 8u) flush_whole_bytes();
    if (!ok()) return;
    if (nbits > 0u) {
      total_bits += (8u - nbits);
      if (!sink.put(static_cast<std::uint8_t>(acc & 0xFFu))) {
        fail(error_kind{err::buffer_too_small{}});
        return;
      }
      acc = 0;
      nbits = 0;
    }
  }

  // Raw little-endian aligned bulk write (used by strings, byte vectors, and aligned fixed/float arrays).
  void write_aligned_raw(const void *src, std::size_t n) {
    align_to_byte();
    if (!ok() || n == 0u) return;
    if constexpr (Sink::supports_bulk) {
      if (!sink.put_bulk(src, n)) {
        fail(error_kind{err::buffer_too_small{}});
        return;
      }
      total_bits += n * 8u;
    } else {
      const auto *p = static_cast<const unsigned char *>(src);
      for (std::size_t i = 0; i < n; ++i) {
        if (!sink.put(static_cast<std::uint8_t>(p[i]))) {
          fail(error_kind{err::buffer_too_small{}});
          return;
        }
        total_bits += 8u;
      }
    }
  }

  // SIMD batch encode for aligned vector<uint32_t> on span_sink / vector_sink.
  bool try_write_aligned_u32_varints(const std::uint32_t *src, std::size_t count) {
    if (!is_byte_aligned()) return false;
    if constexpr (Sink::supports_direct_u64) {
      align_to_byte();
      if (!ok()) return true;
      bool batch_ok = true;
      const std::size_t written =
          simd::encode_uleb128_u32_batch(src, count, sink.out.data() + sink.pos, sink.out.size() - sink.pos, batch_ok);
      if (!batch_ok) {
        fail(error_kind{err::buffer_too_small{}});
        return true;
      }
      sink.pos += written;
      total_bits += written * 8u;
      return true;
    } else if constexpr (requires(Sink &s) { s.prepare_bulk(0u); }) {
      align_to_byte();
      if (!ok()) return true;
      const std::size_t old = sink.current_size();
      const std::size_t max_bytes = count * 5u;
      void *buf = sink.prepare_bulk(max_bytes);
      bool batch_ok = true;
      const std::size_t written = simd::encode_uleb128_u32_batch(src, count, buf, max_bytes, batch_ok);
      sink.commit_bulk(old, written);
      total_bits += written * 8u;
      return true;
    }
    return false;
  }

  constexpr void write_aligned_bytes(std::span<const std::byte> data) {
    align_to_byte();
    if (!ok()) return;
    if !consteval {
      if constexpr (Sink::supports_bulk) {
        if (!sink.put_bulk(data.data(), data.size())) {
          fail(error_kind{err::buffer_too_small{}});
          return;
        }
        total_bits += data.size() * 8u;
        return;
      }
    }
    for (std::byte b : data) {
      if (!sink.put(std::to_integer<std::uint8_t>(b))) {
        fail(error_kind{err::buffer_too_small{}});
        return;
      }
      total_bits += 8u;
    }
  }

  constexpr void write_aligned_chars(std::string_view data) {
    align_to_byte();
    if (!ok()) return;
    if !consteval {
      if constexpr (Sink::supports_bulk) {
        if (!sink.put_bulk(data.data(), data.size())) {
          fail(error_kind{err::buffer_too_small{}});
          return;
        }
        total_bits += data.size() * 8u;
        return;
      }
    }
    for (char c : data) {
      if (!sink.put(static_cast<std::uint8_t>(static_cast<unsigned char>(c)))) {
        fail(error_kind{err::buffer_too_small{}});
        return;
      }
      total_bits += 8u;
    }
  }

  // Output iterator streaming aligned bytes directly into sink (for zero-alloc knot/chevron adapters!).
  struct byte_out_iterator {
    using iterator_category = std::output_iterator_tag;
    using value_type = void;
    using difference_type = std::ptrdiff_t;
    using pointer = void;
    using reference = void;

    bit_writer *w = nullptr;

    constexpr byte_out_iterator &operator*() noexcept { return *this; }
    constexpr byte_out_iterator &operator++() noexcept { return *this; }
    constexpr byte_out_iterator operator++(int) noexcept { return *this; }

    constexpr byte_out_iterator &operator=(char c) {
      if (w && w->ok()) {
        if (!w->sink.put(static_cast<std::uint8_t>(static_cast<unsigned char>(c)))) {
          w->fail(error_kind{err::buffer_too_small{}});
        } else {
          w->total_bits += 8u;
        }
      }
      return *this;
    }
    constexpr byte_out_iterator &operator=(std::byte b) {
      return (*this = static_cast<char>(std::to_integer<unsigned char>(b)));
    }
    constexpr byte_out_iterator &operator=(std::uint8_t u) {
      return (*this = static_cast<char>(u));
    }
  };

  constexpr byte_out_iterator byte_iterator() {
    align_to_byte();
    return byte_out_iterator{this};
  }

  constexpr void write_uleb128(std::uint64_t v) {
    if (!ok()) return;
    if (v < 0x80u) {
      write_bits(v, 8u);
      return;
    }
    if (v < 0x4000u) {
      const std::uint64_t packed = ((v & 0x7Fu) | 0x80u) | ((v >> 7u) << 8u);
      write_bits(packed, 16u);
      return;
    }
    do {
      std::uint8_t byte = static_cast<std::uint8_t>(v & 0x7Fu);
      v >>= 7u;
      if (v != 0u) byte |= 0x80u;
      write_bits(byte, 8u);
    } while (v != 0u && ok());
  }

  constexpr void write_sleb128(std::int64_t v) {
    const auto uv = static_cast<std::uint64_t>(v);
    const std::uint64_t zz = (uv << 1u) ^ static_cast<std::uint64_t>(v >> 63);
    write_uleb128(zz);
  }

  constexpr void finish() { align_to_byte(); }
};

// ---- Input sources for bit_reader -----------------------------------------

template <class ByteT>
  requires(std::same_as<ByteT, std::byte> || std::same_as<ByteT, char> || std::same_as<ByteT, std::uint8_t>)
struct span_source {
  using element_type = ByteT;
  static constexpr bool is_contiguous = true;
  static constexpr bool is_chunked = false;
  static constexpr bool has_char_objects = std::same_as<ByteT, char>;
  static constexpr bool has_byte_objects = std::same_as<ByteT, std::byte>;

  std::span<const ByteT> data;
  std::size_t pos = 0;

  [[nodiscard]] constexpr bool eof() const noexcept { return pos >= data.size(); }
  [[nodiscard]] constexpr std::size_t remaining_bytes() const noexcept { return data.size() - pos; }
  [[nodiscard]] constexpr std::optional<std::uint8_t> get_byte() noexcept {
    if (pos >= data.size()) return std::nullopt;
    if constexpr (std::same_as<ByteT, std::byte>) {
      return std::to_integer<std::uint8_t>(data[pos++]);
    } else {
      return static_cast<std::uint8_t>(static_cast<unsigned char>(data[pos++]));
    }
  }
  constexpr void unread(std::size_t n) noexcept { pos -= n; }
  [[nodiscard]] constexpr std::optional<std::span<const ByteT>> take_span(std::size_t n) noexcept {
    if (n > data.size() - pos) return std::nullopt;
    auto out = data.subspan(pos, n);
    pos += n;
    return out;
  }
  [[nodiscard]] constexpr std::span<const ByteT> rest() const noexcept { return data.subspan(pos); }
  [[nodiscard]] std::uint64_t peek_u64_unchecked() const noexcept {
    std::uint64_t w = 0;
    std::memcpy(&w, data.data() + pos, 8u);
    return w;
  }
  void copy_unchecked(void *dst, std::size_t n) noexcept {
    if (n > 0u) std::memcpy(dst, data.data() + pos, n);
    pos += n;
  }
};

template <std::input_iterator It, std::sentinel_for<It> Sent>
struct range_source {
  using raw_val = std::remove_cvref_t<std::iter_value_t<It>>;
  static_assert(std::same_as<raw_val, std::byte> || std::same_as<raw_val, char> || std::same_as<raw_val, std::uint8_t>,
                "bolt: input_iterator value type must be std::byte, char, or uint8_t");
  static constexpr bool is_contiguous = false;
  static constexpr bool is_chunked = false;
  static constexpr bool has_char_objects = false;
  static constexpr bool has_byte_objects = false;

  It cur;
  Sent end;
  std::array<std::uint8_t, 8> pushback{};
  std::size_t pb_len = 0;

  [[nodiscard]] constexpr bool eof() { return pb_len == 0u && cur == end; }
  [[nodiscard]] constexpr std::optional<std::uint8_t> get_byte() {
    if (pb_len > 0u) return pushback[--pb_len];
    if (cur == end) return std::nullopt;
    const auto v = *cur;
    ++cur;
    if constexpr (std::same_as<raw_val, std::byte>) return std::to_integer<std::uint8_t>(v);
    else return static_cast<std::uint8_t>(static_cast<unsigned char>(v));
  }
  constexpr void push_byte(std::uint8_t b) noexcept { pushback[pb_len++] = b; }
};

// Producer yielding non-empty contiguous byte chunks until an empty span signals EOF.
template <class P>
concept byte_chunk_producer =
    !std::ranges::input_range<std::remove_cvref_t<P>> &&
    requires(std::remove_reference_t<P> &p) {
      { p.next_chunk() } -> std::convertible_to<std::span<const std::byte>>;
    };

template <class Producer>
struct chunk_source {
  using element_type = std::byte;
  static constexpr bool is_contiguous = false;
  static constexpr bool is_chunked = true;
  static constexpr bool has_char_objects = false;
  static constexpr bool has_byte_objects = false;

  Producer prod;
  std::span<const std::byte> cur{};
  std::size_t pos = 0;
  std::array<std::uint8_t, 8> pushback{};
  std::size_t pb_len = 0;
  bool done = false;

  bool ensure_chunk() {
    while (pos >= cur.size() && !done) {
      cur = prod.next_chunk();
      pos = 0;
      if (cur.empty()) done = true;
    }
    return pos < cur.size();
  }

  [[nodiscard]] bool eof() {
    if (pb_len > 0u) return false;
    return !ensure_chunk();
  }

  [[nodiscard]] std::size_t chunk_remaining() const noexcept {
    return (pb_len == 0u && pos <= cur.size()) ? (cur.size() - pos) : 0u;
  }

  [[nodiscard]] std::uint64_t peek_u64_unchecked() const noexcept {
    std::uint64_t w = 0;
    std::memcpy(&w, cur.data() + pos, 8u);
    return w;
  }

  [[nodiscard]] std::optional<std::uint8_t> get_byte() {
    if (pb_len > 0u) return pushback[--pb_len];
    if (!ensure_chunk()) return std::nullopt;
    return std::to_integer<std::uint8_t>(cur[pos++]);
  }

  void push_byte(std::uint8_t b) noexcept { pushback[pb_len++] = b; }

  // Bulk copy across chunk boundaries via memcpy.
  bool copy_exact(void *dst_raw, std::size_t n) {
    auto *dst = static_cast<unsigned char *>(dst_raw);
    while (n > 0u && pb_len > 0u) {
      *dst++ = pushback[--pb_len];
      --n;
    }
    while (n > 0u) {
      if (!ensure_chunk()) return false;
      const std::size_t take = std::min(n, cur.size() - pos);
      std::memcpy(dst, cur.data() + pos, take);
      pos += take;
      dst += take;
      n -= take;
    }
    return true;
  }
};

// Default allocator tag (zero overhead when caller does not supply a custom allocator / PMR resource).
struct default_alloc_t {};
inline constexpr default_alloc_t default_alloc{};

// Marker base for structured per-field / per-container allocator plans.
struct alloc_plan_base {};

template <class A>
concept alloc_plan_like = std::derived_from<std::remove_cvref_t<A>, alloc_plan_base>;

template <class A>
concept single_allocator_arg =
    !std::same_as<std::remove_cvref_t<A>, limits> &&
    !std::same_as<std::remove_cvref_t<A>, default_alloc_t> &&
    !alloc_plan_like<A> &&
    (std::convertible_to<std::remove_cvref_t<A>, std::pmr::memory_resource *> ||
     requires { typename std::allocator_traits<std::remove_cvref_t<A>>::value_type; });

template <class A>
concept allocator_arg_like = single_allocator_arg<A> || alloc_plan_like<A>;

template <class Elem, class Alloc>
[[nodiscard]] constexpr auto rebind_for(const Alloc &alloc) {
  if constexpr (std::convertible_to<Alloc, std::pmr::memory_resource *>) {
    return std::pmr::polymorphic_allocator<Elem>(static_cast<std::pmr::memory_resource *>(alloc));
  } else {
    using Rebound = typename std::allocator_traits<Alloc>::template rebind_alloc<Elem>;
    return Rebound(alloc);
  }
}

template <class Container, class Alloc>
[[nodiscard]] constexpr Container make_with_alloc(const Alloc &alloc) {
  if constexpr (std::same_as<Alloc, default_alloc_t>) {
    return Container{};
  } else if constexpr (std::convertible_to<Alloc, std::pmr::memory_resource *>) {
    if constexpr (std::uses_allocator_v<Container, std::pmr::polymorphic_allocator<std::byte>>) {
      return Container(std::pmr::polymorphic_allocator<std::byte>(static_cast<std::pmr::memory_resource *>(alloc)));
    } else {
      return Container{};
    }
  } else if constexpr (std::uses_allocator_v<Container, Alloc>) {
    return Container(alloc);
  } else if constexpr (requires {
                         typename Container::allocator_type;
                         typename Container::value_type;
                         typename std::allocator_traits<Alloc>::template rebind_alloc<typename Container::value_type>;
                       }) {
    using Rebound = typename std::allocator_traits<Alloc>::template rebind_alloc<typename Container::value_type>;
    if constexpr (std::constructible_from<Container, Rebound>) {
      return Container(Rebound(alloc));
    } else {
      return Container{};
    }
  } else {
    return Container{};
  }
}

// ---- Single-pass LSB-first bounds-checked bit reader ----------------------

#define BOLT_TRY_VOID(expr)                                                                        \
  do {                                                                                             \
    if constexpr (Throw) {                                                                         \
      (expr);                                                                                      \
    } else {                                                                                       \
      if (auto _bolt_v = (expr); !_bolt_v) return std::unexpected(std::move(_bolt_v.error()));     \
    }                                                                                              \
  } while (false)

template <class Source = span_source<std::byte>, class Alloc = default_alloc_t, bool Throw = false>
class bit_reader {
public:
  using source_type = Source;
  using allocator_type = Alloc;
  static constexpr bool throws = Throw;
  template <class R> using res_t = result_t<Throw, R>;

  Source src;
  [[no_unique_address]] Alloc alloc;
  std::uint64_t acc = 0;
  unsigned nbits = 0;
  std::size_t bit_pos = 0;
  limits lim{};
  std::size_t alloc_bytes = 0;
  std::size_t depth = 0;

  constexpr explicit bit_reader(Source s, limits l = {})
    requires std::default_initializable<Alloc>
      : src(std::move(s)), alloc(), lim(l) {}

  constexpr explicit bit_reader(Source s, limits l, Alloc a)
      : src(std::move(s)), alloc(std::move(a)), lim(l) {}

  template <class R>
  [[nodiscard]] constexpr res_t<R> fail(error e) const {
    if constexpr (Throw) {
      detail::raise_error(std::move(e));
    } else {
      return std::unexpected(std::move(e));
    }
  }

  template <class R>
  [[nodiscard]] constexpr res_t<R> fail(error_kind k, std::size_t pos) const {
    return fail<R>(error{std::move(k), pos});
  }

  template <class R>
  [[nodiscard]] constexpr res_t<R> fail(error_kind k) const {
    return fail<R>(error{std::move(k), bit_pos});
  }

  [[nodiscard]] constexpr bool is_byte_aligned() const noexcept { return (nbits & 7u) == 0u; }

  [[nodiscard]] constexpr std::optional<std::size_t> remaining_bits_hint() const noexcept {
    if constexpr (Source::is_contiguous) {
      return src.remaining_bytes() * 8u + nbits;
    } else {
      return std::nullopt;
    }
  }

  // Branchless 64-bit refill for contiguous or chunked little-endian buffers (ensures >= 56 bits buffered when available).
  constexpr void refill_fast() noexcept {
    if !consteval {
      if constexpr (Source::is_contiguous && std::endian::native == std::endian::little) {
        if (src.remaining_bytes() >= 8u) {
          const std::uint64_t w = src.peek_u64_unchecked();
          const unsigned shift = nbits;
          const unsigned consume_bytes = (63u - shift) >> 3u;
          acc |= (w << shift);
          src.pos += consume_bytes;
          nbits = shift + (consume_bytes << 3u);
          return;
        }
      } else if constexpr (Source::is_chunked && std::endian::native == std::endian::little) {
        if (src.chunk_remaining() >= 8u) {
          const std::uint64_t w = src.peek_u64_unchecked();
          const unsigned shift = nbits;
          const unsigned consume_bytes = (63u - shift) >> 3u;
          acc |= (w << shift);
          src.pos += consume_bytes;
          nbits = shift + (consume_bytes << 3u);
          return;
        }
      }
    }
    while (nbits <= 56u) {
      auto b = src.get_byte();
      if (!b) break;
      acc |= static_cast<std::uint64_t>(*b) << nbits;
      nbits += 8u;
    }
  }

  constexpr res_t<std::uint64_t> read_bits(unsigned count) {
    if (count == 0u) return std::uint64_t{0};
    if (count > 64u) return fail<std::uint64_t>(err::out_of_range{});

    if (count <= 56u) {
      if (nbits < count) {
        refill_fast();
        if (nbits < count) return fail<std::uint64_t>(err::unexpected_eof{});
      }
      const std::uint64_t mask = (std::uint64_t{1} << count) - 1u;
      const std::uint64_t out = acc & mask;
      acc >>= count;
      nbits -= count;
      bit_pos += count;
      return out;
    }

    if constexpr (Throw) {
      const auto lo = read_bits(32u);
      const auto hi = read_bits(count - 32u);
      return lo | (hi << 32u);
    } else {
      auto lo = read_bits(32u);
      if (!lo) return std::unexpected(lo.error());
      auto hi = read_bits(count - 32u);
      if (!hi) return std::unexpected(hi.error());
      return *lo | (*hi << 32u);
    }
  }

  constexpr res_t<bool> read_bool() {
    if (nbits == 0u) {
      refill_fast();
      if (nbits == 0u) return fail<bool>(err::unexpected_eof{});
    }
    const bool out = (acc & 1u) != 0u;
    acc >>= 1u;
    --nbits;
    ++bit_pos;
    return out;
  }

  constexpr res_t<void> align_to_byte() {
    if (nbits == 0u) return res_t<void>();
    const unsigned pad = nbits & 7u;
    if (pad != 0u) {
      const std::uint64_t mask = (std::uint64_t{1} << pad) - 1u;
      if ((acc & mask) != 0u) {
        return fail<void>(err::non_canonical_padding{});
      }
      acc >>= pad;
      nbits -= pad;
      bit_pos += pad;
    }
    const std::size_t whole = nbits >> 3u;
    if constexpr (Source::is_contiguous) {
      src.unread(whole);
    } else if constexpr (Source::is_chunked) {
      if (src.pb_len == 0u && whole <= src.pos) {
        src.pos -= whole;
      } else {
        for (std::size_t i = whole; i > 0u; --i) {
          src.push_byte(static_cast<std::uint8_t>((acc >> ((i - 1u) * 8u)) & 0xFFu));
        }
      }
    } else {
      for (std::size_t i = whole; i > 0u; --i) {
        src.push_byte(static_cast<std::uint8_t>((acc >> ((i - 1u) * 8u)) & 0xFFu));
      }
    }
    acc = 0;
    nbits = 0;
    return res_t<void>();
  }

  // Raw aligned bulk read into contiguous memory (used by aligned fixed/float array fast-path).
  res_t<void> read_aligned_raw(void *dst, std::size_t nbytes)
    requires(Source::is_contiguous)
  {
    BOLT_TRY_VOID(align_to_byte());
    if (nbytes > src.remaining_bytes()) return fail<void>(err::unexpected_eof{});
    src.copy_unchecked(dst, nbytes);
    bit_pos += nbytes * 8u;
    return res_t<void>();
  }

  // SIMD batch decode for aligned vector<uint32_t> on contiguous source.
  res_t<void> read_aligned_u32_varints(std::uint32_t *dst, std::size_t count)
    requires(Source::is_contiguous)
  {
    BOLT_TRY_VOID(align_to_byte());
    const std::size_t start_pos = bit_pos;
    auto res = simd::decode_uleb128_u32_batch(src.data.data() + src.pos, src.remaining_bytes(), dst, count);
    if (res.err) {
      return fail<void>(*res.err, start_pos + res.bytes_consumed * 8u);
    }
    src.pos += res.bytes_consumed;
    bit_pos += res.bytes_consumed * 8u;
    return res_t<void>();
  }

  // Strictly UB-free aligned span view (only enabled for contiguous sources of matching object type,
  // or std::byte -> char when std::start_lifetime_as_array is available).
  template <class ElemT>
    requires(Source::is_contiguous && (std::same_as<ElemT, typename Source::element_type> ||
                                       (std::same_as<ElemT, char> && has_start_lifetime_as)))
  constexpr res_t<std::span<const ElemT>> read_aligned_view(std::size_t len) {
    BOLT_TRY_VOID(align_to_byte());
    auto s = src.take_span(len);
    if (!s) return fail<std::span<const ElemT>>(err::unexpected_eof{});
    bit_pos += len * 8u;
    if constexpr (std::same_as<ElemT, typename Source::element_type>) {
      return *s;
    } else {
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
      const char *p = std::start_lifetime_as_array<const char>(s->data(), s->size());
      return std::span<const char>(p, s->size());
#endif
    }
  }

  // Copy aligned bytes into StringT (std::string, std::pmr::string, or custom-allocator basic_string).
  template <class StringT = std::string, class LocalAlloc>
  constexpr res_t<StringT> read_aligned_string(std::size_t len, const LocalAlloc &local_alloc) {
    BOLT_TRY_VOID(align_to_byte());
    if constexpr (Source::is_contiguous) {
      if (len > src.remaining_bytes()) return fail<StringT>(err::unexpected_eof{});
    }
    BOLT_TRY_VOID(charge_alloc(len));
    StringT s = make_with_alloc<StringT>(local_alloc);
    if !consteval {
      if constexpr (Source::is_contiguous) {
        s.resize_and_overwrite(len, [&](char *buf, std::size_t n) noexcept {
          src.copy_unchecked(buf, n);
          return n;
        });
        bit_pos += len * 8u;
        return s;
      } else if constexpr (Source::is_chunked) {
        bool ok_copy = false;
        s.resize_and_overwrite(len, [&](char *buf, std::size_t n) noexcept {
          ok_copy = src.copy_exact(buf, n);
          return ok_copy ? n : 0u;
        });
        if (!ok_copy) return fail<StringT>(err::unexpected_eof{});
        bit_pos += len * 8u;
        return s;
      }
    }
    s.reserve(len);
    for (std::size_t i = 0; i < len; ++i) {
      auto b = src.get_byte();
      if (!b) return fail<StringT>(err::unexpected_eof{});
      s.push_back(static_cast<char>(*b));
      bit_pos += 8u;
    }
    return s;
  }

  template <class StringT = std::string>
  constexpr res_t<StringT> read_aligned_string(std::size_t len) {
    return read_aligned_string<StringT>(len, alloc);
  }

  template <class VecT = std::vector<std::byte>, class LocalAlloc>
  constexpr res_t<VecT> read_aligned_byte_vec(std::size_t len, const LocalAlloc &local_alloc) {
    BOLT_TRY_VOID(align_to_byte());
    if constexpr (Source::is_contiguous) {
      if (len > src.remaining_bytes()) return fail<VecT>(err::unexpected_eof{});
    }
    BOLT_TRY_VOID(charge_alloc(len));
    VecT out = make_with_alloc<VecT>(local_alloc);
    if !consteval {
      if constexpr (Source::is_contiguous) {
        out.resize(len);
        src.copy_unchecked(out.data(), len);
        bit_pos += len * 8u;
        return out;
      } else if constexpr (Source::is_chunked) {
        out.resize(len);
        if (!src.copy_exact(out.data(), len)) {
          return fail<VecT>(err::unexpected_eof{});
        }
        bit_pos += len * 8u;
        return out;
      }
    }
    out.reserve(len);
    for (std::size_t i = 0; i < len; ++i) {
      auto b = src.get_byte();
      if (!b) return fail<VecT>(err::unexpected_eof{});
      out.push_back(static_cast<std::byte>(*b));
      bit_pos += 8u;
    }
    return out;
  }

  template <class VecT = std::vector<std::byte>>
  constexpr res_t<VecT> read_aligned_byte_vec(std::size_t len) {
    return read_aligned_byte_vec<VecT>(len, alloc);
  }

  // Single-pass NUL-terminated aligned byte stream (propagates allocator too!).
  template <class StringT = std::string, class LocalAlloc>
  constexpr res_t<StringT> read_until_nul(std::size_t max_len, const LocalAlloc &local_alloc) {
    BOLT_TRY_VOID(align_to_byte());
    const std::size_t cap = std::min(max_len, lim.max_bytes);
    if !consteval {
      if constexpr (Source::is_contiguous) {
        const std::size_t avail = src.remaining_bytes();
        const std::size_t search = std::min(cap + 1u, avail);
        const void *found = std::memchr(src.data.data() + src.pos, 0, search);
        if (!found) {
          return fail<StringT>(avail <= cap ? error_kind{err::missing_terminator{}} : error_kind{err::length_limit_exceeded{cap, cap}});
        }
        const std::size_t len = static_cast<std::size_t>(
            static_cast<const unsigned char *>(found) - static_cast<const unsigned char *>(static_cast<const void *>(src.data.data() + src.pos)));
        BOLT_TRY_VOID(charge_alloc(len));
        StringT out = make_with_alloc<StringT>(local_alloc);
        out.resize_and_overwrite(len, [&](char *buf, std::size_t n) noexcept {
          if (n > 0u) std::memcpy(buf, src.data.data() + src.pos, n);
          return n;
        });
        src.pos += len + 1u;
        bit_pos += (len + 1u) * 8u;
        return out;
      }
    }
    StringT out = make_with_alloc<StringT>(local_alloc);
    for (std::size_t i = 0; i <= cap; ++i) {
      auto b = src.get_byte();
      if (!b) return fail<StringT>(err::missing_terminator{});
      bit_pos += 8u;
      if (*b == 0u) return out;
      if (i == cap) return fail<StringT>(err::length_limit_exceeded{cap, cap});
      BOLT_TRY_VOID(charge_alloc(1u));
      out.push_back(static_cast<char>(*b));
    }
    return fail<StringT>(err::length_limit_exceeded{cap, cap});
  }

  template <class StringT = std::string>
  constexpr res_t<StringT> read_until_nul(std::size_t max_len) {
    return read_until_nul<StringT>(max_len, alloc);
  }

  // Zero-copy NUL-terminated view when reading from contiguous char buffer
  // (or contiguous std::byte buffer when std::start_lifetime_as_array is available!).
  constexpr res_t<std::string_view> read_until_nul_view(std::size_t max_len)
    requires(Source::has_char_objects || (Source::is_contiguous && has_start_lifetime_as))
  {
    BOLT_TRY_VOID(align_to_byte());
    const std::size_t cap = std::min(max_len, lim.max_bytes);
    const std::size_t avail = src.remaining_bytes();
    auto make_sv = [&](std::size_t len) noexcept -> std::string_view {
      const auto *ptr = src.data.data() + src.pos;
      src.pos += len + 1u;
      bit_pos += (len + 1u) * 8u;
      if constexpr (Source::has_char_objects) {
        return std::string_view(ptr, len);
      } else {
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
        return std::string_view(std::start_lifetime_as_array<const char>(ptr, len), len);
#else
        return {};
#endif
      }
    };
    if !consteval {
      const std::size_t search = std::min(cap + 1u, avail);
      const void *found = std::memchr(src.data.data() + src.pos, 0, search);
      if (!found) {
        return fail<std::string_view>(avail <= cap ? error_kind{err::missing_terminator{}} : error_kind{err::length_limit_exceeded{cap, cap}});
      }
      const std::size_t len = static_cast<std::size_t>(
          static_cast<const unsigned char *>(found) - static_cast<const unsigned char *>(static_cast<const void *>(src.data.data() + src.pos)));
      return make_sv(len);
    }
    const std::size_t lim_n = std::min(cap, avail);
    auto is_nul = [&](std::size_t i) noexcept -> bool {
      if constexpr (Source::has_char_objects) return src.data[src.pos + i] == '\0';
      else return src.data[src.pos + i] == std::byte{0};
    };
    for (std::size_t i = 0; i < lim_n; ++i) {
      if (is_nul(i)) return make_sv(i);
    }
    if (avail > cap && is_nul(cap)) return make_sv(cap);
    return fail<std::string_view>(avail <= cap ? error_kind{err::missing_terminator{}} : error_kind{err::length_limit_exceeded{cap, cap}});
  }

  template <std::unsigned_integral U>
  constexpr res_t<U> read_uleb128() {
    constexpr unsigned max_bits = sizeof(U) * 8u;
    const std::size_t start_pos = bit_pos;

    if (nbits < 16u) refill_fast();
    if (nbits >= 8u) {
      const std::uint64_t b0 = acc & 0xFFu;
      if ((b0 & 0x80u) == 0u) {
        acc >>= 8u;
        nbits -= 8u;
        bit_pos += 8u;
        return static_cast<U>(b0);
      }
      if constexpr (max_bits >= 16u) {
        if (nbits >= 16u) {
          const std::uint64_t b1 = (acc >> 8u) & 0xFFu;
          if ((b1 & 0x80u) == 0u) {
            if (b1 == 0u) return fail<U>(err::non_canonical_varint{}, start_pos);
            acc >>= 16u;
            nbits -= 16u;
            bit_pos += 16u;
            return static_cast<U>((b0 & 0x7Fu) | (b1 << 7u));
          }
        }
      }
    }

    std::uint64_t result = 0;
    unsigned shift = 0;
    for (unsigned step = 0;; ++step) {
      std::uint8_t b = 0;
      if constexpr (Throw) {
        b = static_cast<std::uint8_t>(read_bits(8u));
      } else {
        auto byte_exp = read_bits(8u);
        if (!byte_exp) return std::unexpected(byte_exp.error());
        b = static_cast<std::uint8_t>(*byte_exp);
      }
      const std::uint64_t low = b & 0x7Fu;
      const bool cont = (b & 0x80u) != 0u;
      if (!cont && step > 0u && low == 0u) {
        return fail<U>(err::non_canonical_varint{}, start_pos);
      }
      if (shift >= max_bits) {
        return fail<U>(err::varint_overflow{}, start_pos);
      }
      const unsigned avail = max_bits - shift;
      if (avail < 7u && (low >> avail) != 0u) {
        return fail<U>(err::varint_overflow{}, start_pos);
      }
      result |= low << shift;
      if (!cont) return static_cast<U>(result);
      shift += 7u;
    }
  }

  template <std::signed_integral S>
  constexpr res_t<S> read_sleb128() {
    using U = std::make_unsigned_t<S>;
    U v{};
    if constexpr (Throw) {
      v = read_uleb128<U>();
    } else {
      auto zz = read_uleb128<U>();
      if (!zz) return std::unexpected(zz.error());
      v = *zz;
    }
    return static_cast<S>((v >> 1u) ^ (~(v & 1u) + 1u));
  }

  constexpr res_t<void> charge_alloc(std::size_t bytes) {
    if (bytes > lim.max_bytes || alloc_bytes > lim.max_bytes - bytes) {
      return fail<void>(err::allocation_limit_exceeded{bytes, lim.max_bytes});
    }
    alloc_bytes += bytes;
    return res_t<void>();
  }

  constexpr res_t<void> enter_depth(std::size_t local_max) {
    const std::size_t cap = std::min(local_max, lim.max_depth);
    if (depth >= cap) {
      return fail<void>(err::depth_limit_exceeded{cap});
    }
    ++depth;
    return res_t<void>();
  }

  constexpr void leave_depth() noexcept {
    if (depth > 0u) --depth;
  }

  constexpr res_t<void> finish_exact() {
    BOLT_TRY_VOID(align_to_byte());
    if (!src.eof()) {
      return fail<void>(err::trailing_data{});
    }
    return res_t<void>();
  }

  // O(1) bit skip on contiguous buffers (used by fixed-stride map_view).
  constexpr res_t<void> skip_bits(std::size_t total)
    requires(Source::is_contiguous)
  {
    if (total == 0u) return res_t<void>();
    if (total <= nbits) {
      acc = (total == 64u) ? 0u : (acc >> total);
      nbits -= static_cast<unsigned>(total);
      bit_pos += total;
      return res_t<void>();
    }
    total -= nbits;
    bit_pos += nbits;
    acc = 0;
    nbits = 0;
    const std::size_t full_bytes = total >> 3u;
    const unsigned rem_bits = static_cast<unsigned>(total & 7u);
    const std::size_t need_bytes = full_bytes + (rem_bits != 0u ? 1u : 0u);
    if (need_bytes > src.remaining_bytes()) {
      return fail<void>(err::unexpected_eof{});
    }
    src.pos += full_bytes;
    bit_pos += full_bytes * 8u;
    if (rem_bits != 0u) {
      if constexpr (Throw) {
        (void)read_bits(rem_bits);
      } else {
        auto dummy = read_bits(rem_bits);
        if (!dummy) return std::unexpected(dummy.error());
      }
    }
    return res_t<void>();
  }

  // Position a fresh contiguous reader at an exact bit offset from buffer start.
  constexpr res_t<void> seek_bit_offset(std::size_t offset)
    requires(Source::is_contiguous)
  {
    acc = 0;
    nbits = 0;
    bit_pos = 0;
    src.pos = 0;
    return skip_bits(offset);
  }
};

#undef BOLT_TRY_VOID

} // namespace bolt
