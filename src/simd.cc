// SPDX-License-Identifier: AGPL-3.0-only
// bolt.bits SIMD implementation unit: runtime AVX2 dispatch on x86-64 (with SSE2 fallback),
// NEON on ARM/AArch64, and portable 64-bit SWAR elsewhere. Zero reinterpret_cast.
module;
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif
module bolt.bits;

import std;

namespace bolt::simd {

namespace {

#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
[[nodiscard]] bool cpu_has_avx2() noexcept {
  static const bool supported = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return supported;
}

__attribute__((target("avx2")))
std::size_t find_non_ascii_avx2(const char *p, std::size_t n) noexcept {
  std::size_t i = 0;
  while (i + 32u <= n) {
    __m256i v;
    std::memcpy(&v, p + i, 32u);
    if (_mm256_movemask_epi8(v) != 0) break;
    i += 32u;
  }
  while (i + 8u <= n) {
    std::uint64_t w = 0;
    std::memcpy(&w, p + i, 8u);
    if ((w & 0x8080808080808080ull) != 0ull) break;
    i += 8u;
  }
  return i;
}

__attribute__((target("avx2")))
bool all_finite_f32_avx2(const float *p, std::size_t n) noexcept {
  std::size_t i = 0;
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  while (i + 8u <= n) {
    __m256i v;
    std::memcpy(&v, p + i, 32u);
    __m256i bad = _mm256_cmpeq_epi32(_mm256_and_si256(v, exp_mask), exp_mask);
    if (_mm256_movemask_epi8(bad) != 0) return false;
    i += 8u;
  }
  for (; i < n; ++i) {
    if ((std::bit_cast<std::uint32_t>(p[i]) & 0x7F800000u) == 0x7F800000u) return false;
  }
  return true;
}

__attribute__((target("avx2")))
bool all_finite_f64_avx2(const double *p, std::size_t n) noexcept {
  std::size_t i = 0;
  const __m256i exp_mask = _mm256_set1_epi64x(0x7FF0000000000000ll);
  while (i + 4u <= n) {
    __m256i v;
    std::memcpy(&v, p + i, 32u);
    __m256i bad = _mm256_cmpeq_epi64(_mm256_and_si256(v, exp_mask), exp_mask);
    if (_mm256_movemask_epi8(bad) != 0) return false;
    i += 4u;
  }
  for (; i < n; ++i) {
    if ((std::bit_cast<std::uint64_t>(p[i]) & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) return false;
  }
  return true;
}

__attribute__((target("avx2")))
varint_batch_res decode_uleb128_u32_avx2(
    const unsigned char *p, std::size_t avail, std::uint32_t *dst, std::size_t count) noexcept {
  std::size_t pos = 0;
  std::size_t i = 0;
  while (i < count) {
    if (i + 16u <= count && pos + 16u <= avail) {
      __m128i b;
      std::memcpy(&b, p + pos, 16u);
      if (_mm_movemask_epi8(b) == 0) {
        __m256i lo = _mm256_cvtepu8_epi32(b);
        __m256i hi = _mm256_cvtepu8_epi32(_mm_srli_si128(b, 8));
        std::memcpy(dst + i, &lo, 32u);
        std::memcpy(dst + i + 8u, &hi, 32u);
        pos += 16u;
        i += 16u;
        continue;
      }
    }
    if (pos >= avail) return {pos, err::unexpected_eof{}};
    const unsigned b0 = p[pos++];
    if (b0 < 0x80u) {
      dst[i++] = b0;
      continue;
    }
    if (pos >= avail) return {pos - 1u, err::unexpected_eof{}};
    const unsigned b1 = p[pos++];
    if (b1 < 0x80u) {
      if (b1 == 0u) return {pos - 2u, err::non_canonical_varint{}};
      dst[i++] = (b0 & 0x7Fu) | (b1 << 7u);
      continue;
    }
    std::uint32_t res = (b0 & 0x7Fu) | ((b1 & 0x7Fu) << 7u);
    unsigned shift = 14u;
    for (;;) {
      if (pos >= avail) return {pos, err::unexpected_eof{}};
      const unsigned b = p[pos++];
      const unsigned low = b & 0x7Fu;
      const bool cont = (b & 0x80u) != 0u;
      if (!cont && low == 0u) return {pos, err::non_canonical_varint{}};
      if (shift >= 32u) return {pos, err::varint_overflow{}};
      const unsigned rem_bits = 32u - shift;
      if (rem_bits < 7u && (low >> rem_bits) != 0u) return {pos, err::varint_overflow{}};
      res |= low << shift;
      if (!cont) break;
      shift += 7u;
    }
    dst[i++] = res;
  }
  return {pos, std::nullopt};
}

__attribute__((target("avx2")))
std::size_t encode_uleb128_u32_avx2(
    const std::uint32_t *src, std::size_t count, unsigned char *out, std::size_t cap, bool &ok) noexcept {
  std::size_t pos = 0;
  std::size_t i = 0;
  const __m256i hi_mask = _mm256_set1_epi32(~0x7F);
  while (i < count) {
    if (i + 8u <= count && pos + 8u <= cap) {
      __m256i v;
      std::memcpy(&v, src + i, 32u);
      if (_mm256_testz_si256(v, hi_mask)) {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i p16 = _mm_packus_epi32(lo, hi);
        __m128i p8 = _mm_packus_epi16(p16, p16);
        std::memcpy(out + pos, &p8, 8u);
        pos += 8u;
        i += 8u;
        continue;
      }
    }
    std::uint32_t v = src[i++];
    if (v < 0x80u) {
      if (pos + 1u > cap) { ok = false; return pos; }
      out[pos++] = static_cast<unsigned char>(v);
    } else if (v < 0x4000u) {
      if (pos + 2u > cap) { ok = false; return pos; }
      out[pos++] = static_cast<unsigned char>((v & 0x7Fu) | 0x80u);
      out[pos++] = static_cast<unsigned char>(v >> 7u);
    } else {
      do {
        if (pos >= cap) { ok = false; return pos; }
        unsigned char b = static_cast<unsigned char>(v & 0x7Fu);
        v >>= 7u;
        if (v != 0u) b |= 0x80u;
        out[pos++] = b;
      } while (v != 0u);
    }
  }
  ok = true;
  return pos;
}
#endif

} // namespace

std::size_t find_non_ascii(const char *p, std::size_t n) noexcept {
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
  if (cpu_has_avx2()) return find_non_ascii_avx2(p, n);
#endif
  std::size_t i = 0;
#if defined(__SSE2__)
  while (i + 16u <= n) {
    __m128i v;
    std::memcpy(&v, p + i, 16u);
    if (_mm_movemask_epi8(v) != 0) break;
    i += 16u;
  }
#elif defined(__ARM_NEON)
  while (i + 16u <= n) {
    uint8x16_t v;
    std::memcpy(&v, p + i, 16u);
#if defined(__aarch64__)
    if (vmaxvq_u8(v) >= 0x80u) break;
#else
    uint8x8_t hi = vorr_u8(vget_low_u8(v), vget_high_u8(v));
    std::uint64_t lane = 0;
    std::memcpy(&lane, &hi, 8u);
    if ((lane & 0x8080808080808080ull) != 0ull) break;
#endif
    i += 16u;
  }
#endif
  while (i + 8u <= n) {
    std::uint64_t w = 0;
    std::memcpy(&w, p + i, 8u);
    if ((w & 0x8080808080808080ull) != 0ull) break;
    i += 8u;
  }
  return i;
}

bool all_finite_f32_rt(const float *p, std::size_t n) noexcept {
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
  if (cpu_has_avx2()) return all_finite_f32_avx2(p, n);
#endif
  std::size_t i = 0;
#if defined(__SSE2__)
  const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
  while (i + 4u <= n) {
    __m128i v;
    std::memcpy(&v, p + i, 16u);
    __m128i bad = _mm_cmpeq_epi32(_mm_and_si128(v, exp_mask), exp_mask);
    if (_mm_movemask_epi8(bad) != 0) return false;
    i += 4u;
  }
#elif defined(__ARM_NEON)
  const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
  while (i + 4u <= n) {
    uint32x4_t v;
    std::memcpy(&v, p + i, 16u);
    uint32x4_t bad = vceqq_u32(vandq_u32(v, exp_mask), exp_mask);
#if defined(__aarch64__)
    if (vmaxvq_u32(bad) != 0u) return false;
#else
    uint32x2_t hi = vorr_u32(vget_low_u32(bad), vget_high_u32(bad));
    if ((vget_lane_u32(hi, 0) | vget_lane_u32(hi, 1)) != 0u) return false;
#endif
    i += 4u;
  }
#endif
  for (; i < n; ++i) {
    if ((std::bit_cast<std::uint32_t>(p[i]) & 0x7F800000u) == 0x7F800000u) return false;
  }
  return true;
}

bool all_finite_f64_rt(const double *p, std::size_t n) noexcept {
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
  if (cpu_has_avx2()) return all_finite_f64_avx2(p, n);
#endif
  for (std::size_t i = 0; i < n; ++i) {
    if ((std::bit_cast<std::uint64_t>(p[i]) & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) return false;
  }
  return true;
}

varint_batch_res decode_uleb128_u32_batch(
    const void *src_raw, std::size_t avail, std::uint32_t *dst, std::size_t count) noexcept {
  const auto *p = static_cast<const unsigned char *>(src_raw);
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
  if (cpu_has_avx2()) return decode_uleb128_u32_avx2(p, avail, dst, count);
#endif
  std::size_t pos = 0;
  std::size_t i = 0;
  while (i < count) {
#if defined(__SSE2__)
    if (i + 16u <= count && pos + 16u <= avail) {
      __m128i b;
      std::memcpy(&b, p + pos, 16u);
      if (_mm_movemask_epi8(b) == 0) {
        const __m128i z = _mm_setzero_si128();
        __m128i w0 = _mm_unpacklo_epi8(b, z);
        __m128i w1 = _mm_unpackhi_epi8(b, z);
        __m128i d0 = _mm_unpacklo_epi16(w0, z);
        __m128i d1 = _mm_unpackhi_epi16(w0, z);
        __m128i d2 = _mm_unpacklo_epi16(w1, z);
        __m128i d3 = _mm_unpackhi_epi16(w1, z);
        std::memcpy(dst + i, &d0, 16u);
        std::memcpy(dst + i + 4u, &d1, 16u);
        std::memcpy(dst + i + 8u, &d2, 16u);
        std::memcpy(dst + i + 12u, &d3, 16u);
        pos += 16u;
        i += 16u;
        continue;
      }
    }
#elif defined(__ARM_NEON)
    if (i + 8u <= count && pos + 8u <= avail) {
      uint8x8_t b;
      std::memcpy(&b, p + pos, 8u);
      std::uint64_t lane = 0;
      std::memcpy(&lane, &b, 8u);
      if ((lane & 0x8080808080808080ull) == 0ull) {
        uint16x8_t w = vmovl_u8(b);
        uint32x4_t d0 = vmovl_u16(vget_low_u16(w));
        uint32x4_t d1 = vmovl_u16(vget_high_u16(w));
        std::memcpy(dst + i, &d0, 16u);
        std::memcpy(dst + i + 4u, &d1, 16u);
        pos += 8u;
        i += 8u;
        continue;
      }
    }
#endif
    if (pos >= avail) return {pos, err::unexpected_eof{}};
    const unsigned b0 = p[pos++];
    if (b0 < 0x80u) {
      dst[i++] = b0;
      continue;
    }
    if (pos >= avail) return {pos - 1u, err::unexpected_eof{}};
    const unsigned b1 = p[pos++];
    if (b1 < 0x80u) {
      if (b1 == 0u) return {pos - 2u, err::non_canonical_varint{}};
      dst[i++] = (b0 & 0x7Fu) | (b1 << 7u);
      continue;
    }
    std::uint32_t res = (b0 & 0x7Fu) | ((b1 & 0x7Fu) << 7u);
    unsigned shift = 14u;
    for (;;) {
      if (pos >= avail) return {pos, err::unexpected_eof{}};
      const unsigned b = p[pos++];
      const unsigned low = b & 0x7Fu;
      const bool cont = (b & 0x80u) != 0u;
      if (!cont && low == 0u) return {pos, err::non_canonical_varint{}};
      if (shift >= 32u) return {pos, err::varint_overflow{}};
      const unsigned rem_bits = 32u - shift;
      if (rem_bits < 7u && (low >> rem_bits) != 0u) return {pos, err::varint_overflow{}};
      res |= low << shift;
      if (!cont) break;
      shift += 7u;
    }
    dst[i++] = res;
  }
  return {pos, std::nullopt};
}

std::size_t encode_uleb128_u32_batch(
    const std::uint32_t *src, std::size_t count, void *dst_raw, std::size_t cap, bool &ok) noexcept {
  auto *out = static_cast<unsigned char *>(dst_raw);
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
  if (cpu_has_avx2()) return encode_uleb128_u32_avx2(src, count, out, cap, ok);
#endif
  std::size_t pos = 0;
  std::size_t i = 0;
  while (i < count) {
#if defined(__SSE2__)
    if (i + 4u <= count && pos + 4u <= cap) {
      __m128i v;
      std::memcpy(&v, src + i, 16u);
      __m128i hi = _mm_and_si128(v, _mm_set1_epi32(~0x7F));
      if (_mm_movemask_epi8(_mm_cmpeq_epi32(hi, _mm_setzero_si128())) == 0xFFFF) {
        std::uint32_t packed = (src[i] & 0x7Fu) | ((src[i + 1u] & 0x7Fu) << 8u) |
                               ((src[i + 2u] & 0x7Fu) << 16u) | ((src[i + 3u] & 0x7Fu) << 24u);
        std::memcpy(out + pos, &packed, 4u);
        pos += 4u;
        i += 4u;
        continue;
      }
    }
#endif
    std::uint32_t v = src[i++];
    if (v < 0x80u) {
      if (pos + 1u > cap) { ok = false; return pos; }
      out[pos++] = static_cast<unsigned char>(v);
    } else if (v < 0x4000u) {
      if (pos + 2u > cap) { ok = false; return pos; }
      out[pos++] = static_cast<unsigned char>((v & 0x7Fu) | 0x80u);
      out[pos++] = static_cast<unsigned char>(v >> 7u);
    } else {
      do {
        if (pos >= cap) { ok = false; return pos; }
        unsigned char b = static_cast<unsigned char>(v & 0x7Fu);
        v >>= 7u;
        if (v != 0u) b |= 0x80u;
        out[pos++] = b;
      } while (v != 0u);
    }
  }
  ok = true;
  return pos;
}

} // namespace bolt::simd

namespace bolt::detail {

#if defined(__clang__) || defined(__GNUC__)
[[gnu::cold, gnu::noinline, noreturn]]
#else
[[noreturn]]
#endif
void throw_bolt_error_rt(error e) {
  const std::size_t pos = e.bit_offset;
  spl::visit(
      spl::overloaded{
          [&](const err::unexpected_eof &) { throw ex::unexpected_eof(pos); },
          [&](const err::buffer_too_small &) { throw ex::buffer_too_small(pos); },
          [&](const err::trailing_data &) { throw ex::trailing_data(pos); },
          [&](const err::non_canonical_padding &) { throw ex::non_canonical_padding(pos); },
          [&](const err::non_canonical_varint &) { throw ex::non_canonical_varint(pos); },
          [&](const err::varint_overflow &) { throw ex::varint_overflow(pos); },
          [&](const err::invalid_variant_index &v) { throw ex::invalid_variant_index(pos, v.index, v.max_alternatives); },
          [&](const err::out_of_range &) { throw ex::out_of_range(pos); },
          [&](const err::non_finite_float &) { throw ex::non_finite_float(pos); },
          [&](const err::invalid_utf8 &) { throw ex::invalid_utf8(pos); },
          [&](const err::length_limit_exceeded &v) { throw ex::length_limit_exceeded(pos, v.actual, v.limit); },
          [&](const err::element_limit_exceeded &v) { throw ex::element_limit_exceeded(pos, v.actual, v.limit); },
          [&](const err::depth_limit_exceeded &v) { throw ex::depth_limit_exceeded(pos, v.limit); },
          [&](const err::allocation_limit_exceeded &v) { throw ex::allocation_limit_exceeded(pos, v.requested, v.limit); },
          [&](const err::duplicate_or_unsorted_key &) { throw ex::duplicate_or_unsorted_key(pos); },
          [&](const err::missing_terminator &) { throw ex::missing_terminator(pos); },
          [&](const err::custom &v) { throw ex::custom(pos, v.code); },
      },
      e.kind);
  std::unreachable();
}

} // namespace bolt::detail
