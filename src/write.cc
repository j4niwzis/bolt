// SPDX-License-Identifier: AGPL-3.0-only
// bolt.write: single-pass zero-alloc/constexpr binary encoder over bolt.bits + bolt.schema.
export module bolt.write;

import std;
import splice;
export import bolt.bits;
export import bolt.schema;

export namespace bolt {

namespace detail {

template <class Sink, bool Throw, class RawT, class Rule>
constexpr void write_one(bit_writer<Sink, Throw> &w, const RawT &val, const Rule &rule) {
  using T = std::remove_cvref_t<RawT>;
  if (!w.ok()) return;

  if constexpr (std::same_as<Rule, recursive_rule>) {
    constexpr auto top_rule = schema_rule_of<T>();
    write_one(w, val, top_rule);
  } else if constexpr (has_codec_trait<T>) {
    if constexpr (requires { codec<T>::write(w, val, rule); }) {
      codec<T>::write(w, val, rule);
    } else {
      codec<T>::write(w, val);
    }
  } else if constexpr (has_adl_proxy<T>) {
    constexpr auto p = bolt_as(type<T>{});
    write_one(w, p.to_wire(val), rule);
  } else if constexpr (has_adl_codec<T>) {
    if constexpr (requires { bolt_write(w, val); }) {
      bolt_write(w, val);
    } else if constexpr (Throw) {
      bit_writer<Sink, false> tmp{std::move(w.sink)};
      tmp.acc = w.acc;
      tmp.nbits = w.nbits;
      tmp.total_bits = w.total_bits;
      bolt_write(tmp, val);
      w.sink = std::move(tmp.sink);
      w.acc = tmp.acc;
      w.nbits = tmp.nbits;
      w.total_bits = tmp.total_bits;
      if (!tmp.ok()) detail::raise_error(std::move(*tmp.err));
    }
  } else if constexpr (std::same_as<T, bool>) {
    w.write_bool(val);
  } else if constexpr (std::same_as<T, std::byte>) {
    w.write_u8(std::to_integer<std::uint8_t>(val));
  } else if constexpr (is_bits_v<T>) {
    using V = typename T::value_type;
    if constexpr (std::is_enum_v<V>) {
      w.write_bits(static_cast<std::uint64_t>(static_cast<std::underlying_type_t<V>>(val.value)), T::width);
    } else {
      w.write_bits(static_cast<std::uint64_t>(val.value), T::width);
    }
  } else if constexpr (is_ranged_v<T>) {
    using V = typename T::value_type;
    std::uint64_t offset = 0;
    if constexpr (std::is_enum_v<V>) {
      using U = std::underlying_type_t<V>;
      if (static_cast<U>(val.value) < static_cast<U>(T::min_value) ||
          static_cast<U>(val.value) > static_cast<U>(T::max_value)) {
        w.fail(err::out_of_range{});
        return;
      }
      offset = static_cast<std::uint64_t>(static_cast<U>(val.value) - static_cast<U>(T::min_value));
    } else {
      if (val.value < T::min_value || val.value > T::max_value) {
        w.fail(err::out_of_range{});
        return;
      }
      offset = static_cast<std::uint64_t>(val.value - T::min_value);
    }
    w.write_bits(offset, T::width);
  } else if constexpr (is_bounded_v<T>) {
    if (val.value.size() > T::max_len) {
      w.fail(err::length_limit_exceeded{w.total_bits, val.value.size(), T::max_len});
      return;
    }
    write_one(w, val.value, rule);
  } else if constexpr (std::is_enum_v<T>) {
    using U = std::underlying_type_t<T>;
    write_one(w, static_cast<U>(val), rule);
  } else if constexpr (std::signed_integral<T>) {
    if (rule.min && static_cast<std::int64_t>(val) < *rule.min) { w.fail(err::out_of_range{}); return; }
    if (rule.max && static_cast<std::int64_t>(val) > *rule.max) { w.fail(err::out_of_range{}); return; }
    if (rule.bits) {
      w.write_bits(static_cast<std::uint64_t>(val), *rule.bits);
    } else if constexpr (sizeof(T) == 1u) {
      w.write_u8(static_cast<std::uint8_t>(val));
    } else {
      w.write_sleb128(static_cast<std::int64_t>(val));
    }
  } else if constexpr (std::unsigned_integral<T>) {
    if (rule.min && static_cast<std::uint64_t>(val) < *rule.min) { w.fail(err::out_of_range{}); return; }
    if (rule.max && static_cast<std::uint64_t>(val) > *rule.max) { w.fail(err::out_of_range{}); return; }
    if (rule.bits) {
      w.write_bits(static_cast<std::uint64_t>(val), *rule.bits);
    } else if constexpr (sizeof(T) == 1u) {
      w.write_u8(static_cast<std::uint8_t>(val));
    } else {
      w.write_uleb128(static_cast<std::uint64_t>(val));
    }
  } else if constexpr (std::floating_point<T>) {
    if (rule.finite.value_or(true) && (std::isnan(val) || std::isinf(val))) {
      w.fail(err::non_finite_float{});
      return;
    }
    if (rule.min && static_cast<double>(val) < *rule.min) { w.fail(err::out_of_range{}); return; }
    if (rule.max && static_cast<double>(val) > *rule.max) { w.fail(err::out_of_range{}); return; }
    if constexpr (sizeof(T) == 4u) {
      w.write_bits(std::bit_cast<std::uint32_t>(val), 32u);
    } else {
      w.write_bits(std::bit_cast<std::uint64_t>(val), 64u);
    }
  } else if constexpr (string_like<T>) {
    if (rule.max_len && val.size() > *rule.max_len) { w.fail(err::length_limit_exceeded{w.total_bits, val.size(), *rule.max_len}); return; }
    if (rule.utf8.value_or(true) && !is_valid_utf8(val)) { w.fail(err::invalid_utf8{}); return; }
    w.write_uleb128(val.size());
    w.write_aligned_chars(val);
  } else if constexpr (raw_bytes_like<T>) {
    if (rule.max_len && val.size() > *rule.max_len) { w.fail(err::length_limit_exceeded{w.total_bits, val.size(), *rule.max_len}); return; }
    w.write_uleb128(val.size());
    w.write_aligned_bytes(std::span<const std::byte>(val.data(), val.size()));
  } else if constexpr (is_vector_v<T>) {
    using Elem = typename T::value_type;
    if (rule.max_len && val.size() > *rule.max_len) { w.fail(err::element_limit_exceeded{w.total_bits, val.size(), *rule.max_len}); return; }
    w.write_uleb128(val.size());
    if !consteval {
      if constexpr (std::endian::native == std::endian::little && Sink::supports_bulk) {
        if (w.ok() && w.is_byte_aligned() && !val.empty()) {
          if constexpr (is_bits_v<Elem>) {
            if constexpr (Elem::width == sizeof(typename Elem::value_type) * 8u &&
                          sizeof(Elem) == sizeof(typename Elem::value_type) &&
                          std::is_trivially_copyable_v<Elem>) {
              w.write_aligned_raw(val.data(), val.size() * sizeof(Elem));
              return;
            }
          } else if constexpr (std::same_as<Elem, std::uint8_t> || std::same_as<Elem, std::int8_t> || std::same_as<Elem, std::byte>) {
            if constexpr (std::same_as<Elem, std::byte>) {
              w.write_aligned_raw(val.data(), val.size());
              return;
            } else if (!rule.each.bits && !rule.each.min && !rule.each.max) {
              w.write_aligned_raw(val.data(), val.size());
              return;
            }
          } else if constexpr (std::same_as<Elem, std::uint32_t>) {
            if (!rule.each.bits && !rule.each.min && !rule.each.max) {
              if (w.try_write_aligned_u32_varints(val.data(), val.size())) return;
            }
          } else if constexpr (std::same_as<Elem, float> || std::same_as<Elem, double>) {
            if (!rule.each.min && !rule.each.max) {
              const bool must_finite = rule.each.finite.value_or(true);
              if (must_finite) {
                bool ok_f = false;
                if constexpr (std::same_as<Elem, float>) ok_f = all_finite_f32(std::span<const float>(val));
                else ok_f = all_finite_f64(std::span<const double>(val));
                if (!ok_f) { w.fail(err::non_finite_float{}); return; }
              }
              w.write_aligned_raw(val.data(), val.size() * sizeof(Elem));
              return;
            }
          }
        }
      }
    }
    for (const auto &elem : val) {
      write_one(w, elem, rule.each);
      if (!w.ok()) return;
    }
  } else if constexpr (is_std_array_v<T>) {
    for (const auto &elem : val) {
      write_one(w, elem, rule.each);
      if (!w.ok()) return;
    }
  } else if constexpr (is_optional_v<T>) {
    w.write_bool(val.has_value());
    if (val.has_value()) write_one(w, *val, rule.each);
  } else if constexpr (is_unique_ptr_v<T>) {
    w.write_bool(val != nullptr);
    if (val != nullptr) write_one(w, *val, rule.each);
  } else if constexpr (is_box_v<T>) {
    if (!val.ptr) { w.fail(err::out_of_range{}); return; }
    write_one(w, *val.ptr, rule.each);
  } else if constexpr (is_map_v<T>) {
    if (rule.max_len && val.size() > *rule.max_len) { w.fail(err::element_limit_exceeded{w.total_bits, val.size(), *rule.max_len}); return; }
    w.write_uleb128(val.size());
    for (const auto &[k, v] : val) {
      write_one(w, k, rule.key);
      write_one(w, v, rule.value);
      if (!w.ok()) return;
    }
  } else if constexpr (is_indexed_map_ref_v<T> || is_indexed_map_v<T>) {
    const auto &m = [&]() -> const auto & {
      if constexpr (is_indexed_map_ref_v<T>) return val.map;
      else return val.value;
    }();
    if (rule.max_len && m.size() > *rule.max_len) {
      w.fail(err::element_limit_exceeded{w.total_bits, m.size(), *rule.max_len});
      return;
    }
    w.write_uleb128(m.size());
    if (m.empty()) return;
    std::vector<std::size_t> offsets;
    offsets.reserve(m.size());
    bit_writer<vector_sink<>, Throw> payload;
    for (const auto &[k, v] : m) {
      offsets.push_back(payload.sink.bytes.size());
      write_one(payload, k, rule.key);
      if (!payload.ok()) {
        if constexpr (!Throw) w.fail(payload.err->kind);
        return;
      }
      write_one(payload, v, rule.value);
      if (!payload.ok()) {
        if constexpr (!Throw) w.fail(payload.err->kind);
        return;
      }
      payload.finish();
    }
    const std::size_t payload_size = payload.sink.bytes.size();
    w.write_uleb128(payload_size);
    const unsigned off_bytes = payload_size <= 0xFFu ? 1u
                             : payload_size <= 0xFFFFu ? 2u
                             : payload_size <= 0xFFFFFFFFull ? 4u : 8u;
    w.align_to_byte();
    for (std::size_t off : offsets) {
      w.write_bits(static_cast<std::uint64_t>(off), off_bytes * 8u);
      if (!w.ok()) return;
    }
    w.write_aligned_bytes(std::span<const std::byte>(payload.sink.bytes));
  } else if constexpr (is_variant_v<T>) {
    using VT = variant_traits<T>;
    const std::size_t idx = val.index();
    if (idx >= VT::size) { w.fail(err::invalid_variant_index{w.total_bits, idx, VT::size}); return; }
    w.write_bits(idx, VT::tag_bits);
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      ((idx == Is ? (write_one(w, VT::template get<Is>(val), rule.template get<Is>()), void()) : void()), ...);
    }(std::make_index_sequence<VT::size>{});
  } else if constexpr (plain_aggregate<T>) {
    constexpr std::size_t n = aggregate_arity<T>();
    if constexpr (n > 0u) {
      const auto &[...fs] = val;
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        (write_one(w, fs...[Is], rule.template get<Is>()), ...);
      }(std::make_index_sequence<n>{});
    }
  } else {
    static_assert(false, "bolt: unsupported type for writing");
  }
}

} // namespace detail

template <class T>
[[nodiscard]] constexpr std::expected<std::size_t, error> encoded_bits(const T &v) {
  bit_writer<counting_sink> w;
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  if (!w.ok()) return std::unexpected(*w.err);
  return w.total_bits;
}

template <class T>
[[nodiscard]] constexpr std::expected<std::size_t, error> encoded_size(const T &v) {
  bit_writer<counting_sink> w;
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  if (!w.ok()) return std::unexpected(*w.err);
  return w.sink.bytes;
}

template <class ByteT, class T>
  requires(std::same_as<ByteT, std::byte> || std::same_as<ByteT, char>)
[[nodiscard]] constexpr std::expected<std::size_t, error> write_into(std::span<ByteT> out, const T &v) {
  bit_writer<span_sink<ByteT>> w{span_sink<ByteT>{out, 0}};
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  if (!w.ok()) return std::unexpected(*w.err);
  return w.sink.pos;
}

template <class T>
[[nodiscard]] constexpr std::expected<std::string, error> try_write_string(const T &v) {
  bit_writer<string_sink<>> w;
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  if (!w.ok()) return std::unexpected(*w.err);
  return std::move(w.sink.bytes);
}

template <class T, single_allocator_arg Alloc>
[[nodiscard]] constexpr auto try_write_string(const T &v, const Alloc &alloc) {
  auto ca = rebind_for<char>(alloc);
  using CharAlloc = decltype(ca);
  using StrT = std::basic_string<char, std::char_traits<char>, CharAlloc>;
  bit_writer<string_sink<CharAlloc>> w{string_sink<CharAlloc>{ca}};
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  if (!w.ok()) return std::expected<StrT, error>(std::unexpected(*w.err));
  return std::expected<StrT, error>(std::move(w.sink.bytes));
}

template <class OutIt, class T>
constexpr std::expected<OutIt, error> write_to(OutIt out, const T &v) {
  bit_writer<iterator_sink<OutIt>> w{iterator_sink<OutIt>{std::move(out)}};
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  if (!w.ok()) return std::unexpected(*w.err);
  return std::move(w.sink.it);
}

template <class T>
[[nodiscard]] constexpr std::expected<std::vector<std::byte>, error> try_write(const T &v) {
  bit_writer<vector_sink<>> w;
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  if (!w.ok()) return std::unexpected(*w.err);
  return std::move(w.sink.bytes);
}

template <class T, single_allocator_arg Alloc>
[[nodiscard]] constexpr auto try_write(const T &v, const Alloc &alloc) {
  auto ba = rebind_for<std::byte>(alloc);
  using ByteAlloc = decltype(ba);
  using VecT = std::vector<std::byte, ByteAlloc>;
  bit_writer<vector_sink<ByteAlloc>> w{vector_sink<ByteAlloc>{ba}};
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  if (!w.ok()) return std::expected<VecT, error>(std::unexpected(*w.err));
  return std::expected<VecT, error>(std::move(w.sink.bytes));
}

template <class T>
[[nodiscard]] constexpr std::vector<std::byte> write(const T &v) {
  bit_writer<vector_sink<>, true> w;
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  return std::move(w.sink.bytes);
}

template <class T, single_allocator_arg Alloc>
[[nodiscard]] constexpr auto write(const T &v, const Alloc &alloc) {
  auto ba = rebind_for<std::byte>(alloc);
  using ByteAlloc = decltype(ba);
  bit_writer<vector_sink<ByteAlloc>, true> w{vector_sink<ByteAlloc>{ba}};
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  return std::move(w.sink.bytes);
}

template <class T>
[[nodiscard]] constexpr std::string write_string(const T &v) {
  bit_writer<string_sink<>, true> w;
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  return std::move(w.sink.bytes);
}

template <class T, single_allocator_arg Alloc>
[[nodiscard]] constexpr auto write_string(const T &v, const Alloc &alloc) {
  auto ca = rebind_for<char>(alloc);
  using CharAlloc = decltype(ca);
  bit_writer<string_sink<CharAlloc>, true> w{string_sink<CharAlloc>{ca}};
  constexpr auto rule = schema_rule_of<T>();
  detail::write_one(w, v, rule);
  w.finish();
  return std::move(w.sink.bytes);
}

} // namespace bolt
