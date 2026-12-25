// SPDX-License-Identifier: AGPL-3.0-only
// bolt.read: bounds-checked, canonical, zero-UB, streaming & constexpr binary decoder
// with uniform or per-field / per-container / per-variant allocator & PMR propagation.
export module bolt.read;

import std;
import splice;
export import bolt.bits;
export import bolt.schema;

export namespace bolt {

template <class T, class ByteT = std::byte>
struct prefix_result {
  T value;
  std::span<const ByteT> rest;
};

namespace detail {

template <class A>
constexpr decltype(auto) select_self_alloc(const A &ctx) noexcept {
  using U = std::remove_cvref_t<A>;
  if constexpr (is_field_alloc_plan_v<U>) {
    return select_self_alloc(ctx.fallback);
  } else if constexpr (is_seq_alloc_plan_v<U>) {
    return select_self_alloc(ctx.outer);
  } else if constexpr (is_map_alloc_plan_v<U>) {
    return select_self_alloc(ctx.outer);
  } else if constexpr (is_variant_alloc_plan_v<U>) {
    return select_self_alloc(ctx.fallback);
  } else if constexpr (std::same_as<U, self_alloc_t> || std::same_as<U, unset_alloc_t>) {
    return (default_alloc);
  } else {
    return (ctx);
  }
}

template <class A, class Active>
constexpr decltype(auto) resolve_self(const A &ctx, const Active &active) noexcept {
  if constexpr (std::same_as<std::remove_cvref_t<A>, self_alloc_t>) {
    return (active);
  } else {
    return (ctx);
  }
}

template <class Reader, class LocalAlloc, class Fn>
constexpr decltype(auto) with_reader_alloc(Reader &r, const LocalAlloc &sa, Fn &&fn) {
  if constexpr (std::assignable_from<decltype(r.alloc) &, const LocalAlloc &> &&
                std::copy_constructible<std::remove_cvref_t<decltype(r.alloc)>>) {
    auto saved = r.alloc;
    r.alloc = sa;
    struct guard_t {
      Reader &rd;
      decltype(saved) old;
      constexpr ~guard_t() { rd.alloc = std::move(old); }
    } guard{r, std::move(saved)};
    return std::forward<Fn>(fn)();
  } else {
    return std::forward<Fn>(fn)();
  }
}

template <class RawT, class Source, class ReaderAlloc, class Rule, class AllocCtx, class ActivePlan>
constexpr std::expected<std::remove_cvref_t<RawT>, error> read_one(
    bit_reader<Source, ReaderAlloc> &r, const Rule &rule, const AllocCtx &alloc_ctx, const ActivePlan &active_plan) {
  using T = std::remove_cvref_t<RawT>;
  const auto &ctx = resolve_self(alloc_ctx, active_plan);
  using Ctx = std::remove_cvref_t<decltype(ctx)>;

  if constexpr (std::same_as<Rule, recursive_rule>) {
    if (auto d = r.enter_depth(rule.max_depth.value_or(r.lim.max_depth)); !d) return std::unexpected(d.error());
    constexpr auto top_rule = schema_rule_of<T>();
    auto res = read_one<T>(r, top_rule, ctx, active_plan);
    r.leave_depth();
    return res;
  } else if constexpr (has_codec_trait<T>) {
    const auto &sa = select_self_alloc(ctx);
    if constexpr (requires { codec<T>::read(r, rule, ctx); }) {
      return codec<T>::read(r, rule, ctx);
    } else if constexpr (requires { codec<T>::read(r, rule, sa); }) {
      return codec<T>::read(r, rule, sa);
    } else if constexpr (requires { codec<T>::read(r, rule); }) {
      return with_reader_alloc(r, sa, [&] { return codec<T>::read(r, rule); });
    } else if constexpr (requires { codec<T>::read(r, sa); }) {
      return codec<T>::read(r, sa);
    } else {
      return with_reader_alloc(r, sa, [&] { return codec<T>::read(r); });
    }
  } else if constexpr (has_adl_proxy<T>) {
    constexpr auto p = bolt_as(type<T>{});
    using WireT = std::remove_cvref_t<decltype(p.to_wire(std::declval<const T &>()))>;
    auto wv = read_one<WireT>(r, rule, ctx, active_plan);
    if (!wv) return std::unexpected(wv.error());
    auto res = p.from_wire(std::move(*wv));
    if constexpr (std::same_as<std::remove_cvref_t<decltype(res)>, T>) {
      return res;
    } else {
      return res; // std::expected<T, error>
    }
  } else if constexpr (has_adl_codec<T>) {
    const auto &sa = select_self_alloc(ctx);
    return with_reader_alloc(r, sa, [&] { return bolt_read(r, type<T>{}); });
  } else if constexpr (std::same_as<T, bool>) {
    return r.read_bool();
  } else if constexpr (std::same_as<T, std::byte>) {
    auto b = r.read_bits(8u);
    if (!b) return std::unexpected(b.error());
    return static_cast<std::byte>(*b);
  } else if constexpr (is_bits_v<T>) {
    auto raw = r.read_bits(T::width);
    if (!raw) return std::unexpected(raw.error());
    using V = typename T::value_type;
    if constexpr (std::is_enum_v<V>) {
      return T{static_cast<V>(static_cast<std::underlying_type_t<V>>(*raw))};
    } else if constexpr (std::signed_integral<V>) {
      std::uint64_t u = *raw;
      if constexpr (T::width < 64u) {
        const std::uint64_t sign_bit = std::uint64_t{1} << (T::width - 1u);
        if (u & sign_bit) u |= (~std::uint64_t{0} << T::width);
      }
      return T{static_cast<V>(static_cast<std::int64_t>(u))};
    } else {
      return T{static_cast<V>(*raw)};
    }
  } else if constexpr (is_ranged_v<T>) {
    const std::size_t start = r.bit_pos;
    auto off = r.read_bits(T::width);
    if (!off) return std::unexpected(off.error());
    if (*off > T::span) return std::unexpected(error{error_kind::out_of_range, start});
    using V = typename T::value_type;
    if constexpr (std::is_enum_v<V>) {
      using U = std::underlying_type_t<V>;
      return T{static_cast<V>(static_cast<U>(static_cast<std::uint64_t>(static_cast<U>(T::min_value)) + *off))};
    } else {
      return T{static_cast<V>(T::min_value + static_cast<V>(*off))};
    }
  } else if constexpr (is_bounded_v<T>) {
    using Inner = typename T::value_type;
    auto inner_rule = rule;
    if constexpr (requires { inner_rule.max_len; }) {
      inner_rule.max_len = inner_rule.max_len ? std::min(*inner_rule.max_len, T::max_len) : T::max_len;
    }
    auto res = read_one<Inner>(r, inner_rule, ctx, active_plan);
    if (!res) return std::unexpected(res.error());
    return T{std::move(*res)};
  } else if constexpr (std::is_enum_v<T>) {
    using U = std::underlying_type_t<T>;
    auto res = read_one<U>(r, rule, ctx, active_plan);
    if (!res) return std::unexpected(res.error());
    return static_cast<T>(*res);
  } else if constexpr (std::signed_integral<T>) {
    const std::size_t start = r.bit_pos;
    T out{};
    if (rule.bits) {
      const unsigned bw = *rule.bits;
      auto raw = r.read_bits(bw);
      if (!raw) return std::unexpected(raw.error());
      std::uint64_t u = *raw;
      if (bw < 64u) {
        const std::uint64_t sign_bit = std::uint64_t{1} << (bw - 1u);
        if (u & sign_bit) u |= (~std::uint64_t{0} << bw);
      }
      out = static_cast<T>(static_cast<std::int64_t>(u));
    } else if constexpr (sizeof(T) == 1u) {
      auto raw = r.read_bits(8u);
      if (!raw) return std::unexpected(raw.error());
      out = static_cast<T>(static_cast<std::uint8_t>(*raw));
    } else {
      auto v = r.template read_sleb128<T>();
      if (!v) return std::unexpected(v.error());
      out = *v;
    }
    if (rule.min && static_cast<std::int64_t>(out) < *rule.min) return std::unexpected(error{error_kind::out_of_range, start});
    if (rule.max && static_cast<std::int64_t>(out) > *rule.max) return std::unexpected(error{error_kind::out_of_range, start});
    return out;
  } else if constexpr (std::unsigned_integral<T>) {
    const std::size_t start = r.bit_pos;
    T out{};
    if (rule.bits) {
      auto raw = r.read_bits(*rule.bits);
      if (!raw) return std::unexpected(raw.error());
      out = static_cast<T>(*raw);
    } else if constexpr (sizeof(T) == 1u) {
      auto raw = r.read_bits(8u);
      if (!raw) return std::unexpected(raw.error());
      out = static_cast<T>(*raw);
    } else {
      auto v = r.template read_uleb128<T>();
      if (!v) return std::unexpected(v.error());
      out = *v;
    }
    if (rule.min && static_cast<std::uint64_t>(out) < *rule.min) return std::unexpected(error{error_kind::out_of_range, start});
    if (rule.max && static_cast<std::uint64_t>(out) > *rule.max) return std::unexpected(error{error_kind::out_of_range, start});
    return out;
  } else if constexpr (std::floating_point<T>) {
    const std::size_t start = r.bit_pos;
    T out{};
    if constexpr (sizeof(T) == 4u) {
      auto raw = r.read_bits(32u);
      if (!raw) return std::unexpected(raw.error());
      out = std::bit_cast<float>(static_cast<std::uint32_t>(*raw));
    } else {
      auto raw = r.read_bits(64u);
      if (!raw) return std::unexpected(raw.error());
      out = std::bit_cast<double>(*raw);
    }
    const bool must_finite = rule.finite.value_or(!r.lim.allow_non_finite);
    if (must_finite && (std::isnan(out) || std::isinf(out))) {
      return std::unexpected(error{error_kind::non_finite_float, start});
    }
    if (rule.min && static_cast<double>(out) < *rule.min) return std::unexpected(error{error_kind::out_of_range, start});
    if (rule.max && static_cast<double>(out) > *rule.max) return std::unexpected(error{error_kind::out_of_range, start});
    return out;
  } else if constexpr (string_like<T>) {
    const std::size_t start = r.bit_pos;
    auto len_exp = r.template read_uleb128<std::uint64_t>();
    if (!len_exp) return std::unexpected(len_exp.error());
    const std::size_t len = static_cast<std::size_t>(*len_exp);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_bytes) : r.lim.max_bytes;
    if (len > cap) return std::unexpected(error{error_kind::length_limit_exceeded, start});
    if constexpr (std::same_as<T, std::string_view>) {
      static_assert(Source::has_char_objects || (Source::is_contiguous && has_start_lifetime_as),
                    "bolt: decoding into std::string_view requires a contiguous char buffer "
                    "(std::span<const char>) or std::start_lifetime_as_array support in the stdlib; "
                    "decode into std::string instead.");
      auto view = r.template read_aligned_view<char>(len);
      if (!view) return std::unexpected(view.error());
      std::string_view sv(view->data(), view->size());
      if (rule.utf8.value_or(r.lim.check_utf8) && !is_valid_utf8(sv)) {
        return std::unexpected(error{error_kind::invalid_utf8, start});
      }
      return sv;
    } else {
      auto s = r.template read_aligned_string<T>(len, select_self_alloc(ctx));
      if (!s) return std::unexpected(s.error());
      if (rule.utf8.value_or(r.lim.check_utf8) && !is_valid_utf8(*s)) {
        return std::unexpected(error{error_kind::invalid_utf8, start});
      }
      return s;
    }
  } else if constexpr (raw_bytes_like<T>) {
    const std::size_t start = r.bit_pos;
    auto len_exp = r.template read_uleb128<std::uint64_t>();
    if (!len_exp) return std::unexpected(len_exp.error());
    const std::size_t len = static_cast<std::size_t>(*len_exp);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_bytes) : r.lim.max_bytes;
    if (len > cap) return std::unexpected(error{error_kind::length_limit_exceeded, start});
    if constexpr (std::same_as<T, std::span<const std::byte>>) {
      static_assert(Source::has_byte_objects,
                    "bolt: decoding into std::span<const std::byte> requires a contiguous std::span<const std::byte> input.");
      return r.template read_aligned_view<std::byte>(len);
    } else {
      return r.template read_aligned_byte_vec<T>(len, select_self_alloc(ctx));
    }
  } else if constexpr (is_vector_v<T>) {
    using Elem = typename T::value_type;
    const std::size_t start = r.bit_pos;
    auto count_exp = r.template read_uleb128<std::uint64_t>();
    if (!count_exp) return std::unexpected(count_exp.error());
    const std::size_t count = static_cast<std::size_t>(*count_exp);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_elements) : r.lim.max_elements;
    if (count > cap) return std::unexpected(error{error_kind::element_limit_exceeded, start});
    if constexpr (!std::is_empty_v<Elem>) {
      if (auto hint = r.remaining_bits_hint(); hint && count > *hint) {
        return std::unexpected(error{error_kind::unexpected_eof, start});
      }
    }
    if (auto c = r.charge_alloc(count * sizeof(Elem)); !c) return std::unexpected(c.error());
    T vec = make_with_alloc<T>(select_self_alloc(ctx));
    if !consteval {
      if constexpr (Source::is_contiguous && std::endian::native == std::endian::little) {
        if (r.is_byte_aligned() && count > 0u) {
          if constexpr (is_bits_v<Elem>) {
            if constexpr (Elem::width == sizeof(typename Elem::value_type) * 8u &&
                          sizeof(Elem) == sizeof(typename Elem::value_type) &&
                          std::is_trivially_copyable_v<Elem>) {
              vec.resize(count);
              if (auto rr = r.read_aligned_raw(vec.data(), count * sizeof(Elem)); !rr) return std::unexpected(rr.error());
              return vec;
            }
          } else if constexpr (std::same_as<Elem, std::uint8_t> || std::same_as<Elem, std::int8_t> || std::same_as<Elem, std::byte>) {
            if constexpr (std::same_as<Elem, std::byte>) {
              vec.resize(count);
              if (auto rr = r.read_aligned_raw(vec.data(), count); !rr) return std::unexpected(rr.error());
              return vec;
            } else if (!rule.each.bits && !rule.each.min && !rule.each.max) {
              vec.resize(count);
              if (auto rr = r.read_aligned_raw(vec.data(), count); !rr) return std::unexpected(rr.error());
              return vec;
            }
          } else if constexpr (std::same_as<Elem, std::uint32_t>) {
            if (!rule.each.bits && !rule.each.min && !rule.each.max) {
              vec.resize(count);
              if (auto rr = r.read_aligned_u32_varints(vec.data(), count); !rr) return std::unexpected(rr.error());
              return vec;
            }
          } else if constexpr (std::same_as<Elem, float> || std::same_as<Elem, double>) {
            if (!rule.each.min && !rule.each.max) {
              const std::size_t arr_start = r.bit_pos;
              vec.resize(count);
              if (auto rr = r.read_aligned_raw(vec.data(), count * sizeof(Elem)); !rr) return std::unexpected(rr.error());
              const bool must_finite = rule.each.finite.value_or(!r.lim.allow_non_finite);
              if (must_finite) {
                bool ok_f = false;
                if constexpr (std::same_as<Elem, float>) ok_f = all_finite_f32(std::span<const float>(vec));
                else ok_f = all_finite_f64(std::span<const double>(vec));
                if (!ok_f) return std::unexpected(error{error_kind::non_finite_float, arr_start});
              }
              return vec;
            }
          }
        }
      }
    }
    if constexpr (Source::is_contiguous) vec.reserve(count);
    auto read_elem = [&]() {
      if constexpr (is_seq_alloc_plan_v<Ctx>) {
        return read_one<Elem>(r, rule.each, resolve_self(ctx.elem, active_plan), active_plan);
      } else {
        return read_one<Elem>(r, rule.each, ctx, active_plan);
      }
    };
    for (std::size_t i = 0; i < count; ++i) {
      auto elem = read_elem();
      if (!elem) return std::unexpected(elem.error());
      vec.push_back(std::move(*elem));
    }
    return vec;
  } else if constexpr (is_std_array_v<T>) {
    using Elem = typename T::value_type;
    auto read_elem = [&]() {
      if constexpr (is_seq_alloc_plan_v<Ctx>) {
        return read_one<Elem>(r, rule.each, resolve_self(ctx.elem, active_plan), active_plan);
      } else {
        return read_one<Elem>(r, rule.each, ctx, active_plan);
      }
    };
    T arr{};
    for (std::size_t i = 0; i < arr.size(); ++i) {
      auto elem = read_elem();
      if (!elem) return std::unexpected(elem.error());
      arr[i] = std::move(*elem);
    }
    return arr;
  } else if constexpr (is_optional_v<T>) {
    using Inner = typename T::value_type;
    auto has = r.read_bool();
    if (!has) return std::unexpected(has.error());
    if (!*has) return T{std::nullopt};
    auto v = read_one<Inner>(r, rule.each, ctx, active_plan);
    if (!v) return std::unexpected(v.error());
    return T{std::move(*v)};
  } else if constexpr (is_unique_ptr_v<T>) {
    using Inner = typename T::element_type;
    auto has = r.read_bool();
    if (!has) return std::unexpected(has.error());
    if (!*has) return T{nullptr};
    if (auto c = r.charge_alloc(sizeof(Inner)); !c) return std::unexpected(c.error());
    auto v = read_one<Inner>(r, rule.each, ctx, active_plan);
    if (!v) return std::unexpected(v.error());
    return std::make_unique<Inner>(std::move(*v));
  } else if constexpr (is_box_v<T>) {
    using Inner = typename T::value_type;
    if (auto c = r.charge_alloc(sizeof(Inner)); !c) return std::unexpected(c.error());
    auto v = read_one<Inner>(r, rule.each, ctx, active_plan);
    if (!v) return std::unexpected(v.error());
    return box<Inner>{std::move(*v)};
  } else if constexpr (is_map_v<T>) {
    using K = typename T::key_type;
    using V = typename T::mapped_type;
    const std::size_t start = r.bit_pos;
    auto count_exp = r.template read_uleb128<std::uint64_t>();
    if (!count_exp) return std::unexpected(count_exp.error());
    const std::size_t count = static_cast<std::size_t>(*count_exp);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_elements) : r.lim.max_elements;
    if (count > cap) return std::unexpected(error{error_kind::element_limit_exceeded, start});
    if (auto hint = r.remaining_bits_hint(); hint && count > *hint) {
      return std::unexpected(error{error_kind::unexpected_eof, start});
    }
    T out = make_with_alloc<T>(select_self_alloc(ctx));
    auto read_key = [&]() {
      if constexpr (is_map_alloc_plan_v<Ctx>) {
        return read_one<K>(r, rule.key, resolve_self(ctx.key, active_plan), active_plan);
      } else {
        return read_one<K>(r, rule.key, select_self_alloc(ctx), active_plan);
      }
    };
    auto read_val = [&]() {
      if constexpr (is_map_alloc_plan_v<Ctx>) {
        return read_one<V>(r, rule.value, resolve_self(ctx.val, active_plan), active_plan);
      } else {
        return read_one<V>(r, rule.value, select_self_alloc(ctx), active_plan);
      }
    };
    auto comp = out.key_comp();
    auto last_it = out.end();
    for (std::size_t i = 0; i < count; ++i) {
      auto k = read_key();
      if (!k) return std::unexpected(k.error());
      if (last_it != out.end() && !comp(last_it->first, *k)) {
        return std::unexpected(error{error_kind::duplicate_or_unsorted_key, start});
      }
      auto v = read_val();
      if (!v) return std::unexpected(v.error());
      if (auto c = r.charge_alloc(sizeof(K) + sizeof(V)); !c) return std::unexpected(c.error());
      last_it = out.emplace_hint(out.end(), std::move(*k), std::move(*v));
    }
    return out;
  } else if constexpr (is_variant_v<T>) {
    using VT = variant_traits<T>;
    const std::size_t start = r.bit_pos;
    auto tag = r.read_bits(VT::tag_bits);
    if (!tag) return std::unexpected(tag.error());
    if (*tag >= VT::size) return std::unexpected(error{error_kind::invalid_variant_index, start});
    std::expected<T, error> out = std::unexpected(error{error_kind::invalid_variant_index, start});
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      (([&] {
        if (*tag == Is) {
          using Alt = typename VT::template alt_t<Is>;
          auto read_alt = [&]() {
            if constexpr (is_variant_alloc_plan_v<Ctx>) {
              if constexpr (std::same_as<typename Ctx::target_type, T>) {
                const auto &slot = std::get<Is>(ctx.slots);
                if constexpr (std::same_as<std::remove_cvref_t<decltype(slot)>, unset_alloc_t>) {
                  return read_one<Alt>(r, rule.template get<Is>(), ctx.fallback, active_plan);
                } else {
                  return read_one<Alt>(r, rule.template get<Is>(), resolve_self(slot, active_plan), active_plan);
                }
              } else {
                return read_one<Alt>(r, rule.template get<Is>(), select_self_alloc(ctx), active_plan);
              }
            } else {
              return read_one<Alt>(r, rule.template get<Is>(), ctx, active_plan);
            }
          };
          auto alt = read_alt();
          if (!alt) {
            out = std::unexpected(alt.error());
          } else {
            out = T(std::in_place_index<Is>, std::move(*alt));
          }
        }
      }()), ...);
    }(std::make_index_sequence<VT::size>{});
    return out;
  } else if constexpr (plain_aggregate<T>) {
    constexpr std::size_t n = aggregate_arity<T>();
    if constexpr (n == 0u) {
      return T{};
    } else {
      return [&]<std::size_t... Is>(std::index_sequence<Is...>) -> std::expected<T, error> {
        std::tuple<std::optional<field_value_t<Is, T>>...> vals{};
        std::optional<error> err;
        (([&] {
          if (err) return;
          using F = field_value_t<Is, T>;
          auto read_field = [&]() {
            if constexpr (is_field_alloc_plan_v<Ctx>) {
              if constexpr (std::same_as<typename Ctx::target_type, T>) {
                const auto &slot = std::get<Is>(ctx.slots);
                using SlotT = std::remove_cvref_t<decltype(slot)>;
                if constexpr (std::same_as<SlotT, unset_alloc_t>) {
                  return read_one<F>(r, rule.template get<Is>(), ctx.fallback, ctx);
                } else if constexpr (std::same_as<SlotT, self_alloc_t>) {
                  return read_one<F>(r, rule.template get<Is>(), ctx, ctx);
                } else {
                  return read_one<F>(r, rule.template get<Is>(), slot, ctx);
                }
              } else {
                return read_one<F>(r, rule.template get<Is>(), select_self_alloc(ctx), active_plan);
              }
            } else {
              return read_one<F>(r, rule.template get<Is>(), select_self_alloc(ctx), active_plan);
            }
          };
          auto val = read_field();
          if (!val) err = val.error();
          else std::get<Is>(vals).emplace(std::move(*val));
        }()), ...);
        if (err) return std::unexpected(*err);
        return T{std::move(*std::get<Is>(vals))...};
      }(std::make_index_sequence<n>{});
    }
  } else {
    static_assert(false, "bolt: unsupported type for reading");
  }
}

} // namespace detail

// Single-pass input_iterator + sentinel (optional uniform allocator, PMR resource, or per-field plan)
template <class T, std::input_iterator It, std::sentinel_for<It> Sent>
[[nodiscard]] constexpr std::expected<T, error> try_read(It first, Sent last, limits l = {}) {
  bit_reader<range_source<It, Sent>> r{range_source<It, Sent>{std::move(first), std::move(last)}, l};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, default_alloc, default_alloc);
  if (!val) return std::unexpected(val.error());
  if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
  return val;
}

template <class T, std::input_iterator It, std::sentinel_for<It> Sent, allocator_arg_like Alloc>
[[nodiscard]] constexpr std::expected<T, error> try_read(It first, Sent last, const Alloc &alloc, limits l = {}) {
  const auto &root_sa = detail::select_self_alloc(alloc);
  using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
  bit_reader<range_source<It, Sent>, RootAlloc> r{range_source<It, Sent>{std::move(first), std::move(last)}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, alloc, alloc);
  if (!val) return std::unexpected(val.error());
  if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
  return val;
}

// Unified range entry point (default allocator)
template <class T, std::ranges::input_range R>
[[nodiscard]] constexpr std::expected<T, error> try_read(R &&rng, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::try_read range element type must be std::byte, char, or std::uint8_t");
  if constexpr (std::ranges::contiguous_range<R> && std::ranges::sized_range<R>) {
    const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
    bit_reader<span_source<Elem>> r{span_source<Elem>{sp, 0}, l};
    constexpr auto rule = schema_rule_of<T>();
    auto val = detail::read_one<T>(r, rule, default_alloc, default_alloc);
    if (!val) return std::unexpected(val.error());
    if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
    return val;
  } else {
    return try_read<T>(std::ranges::begin(rng), std::ranges::end(rng), l);
  }
}

// Unified range entry point with uniform allocator, PMR memory_resource*, or per-field allocator plan!
template <class T, std::ranges::input_range R, allocator_arg_like Alloc>
[[nodiscard]] constexpr std::expected<T, error> try_read(R &&rng, const Alloc &alloc, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::try_read range element type must be std::byte, char, or std::uint8_t");
  if constexpr (std::ranges::contiguous_range<R> && std::ranges::sized_range<R>) {
    const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
    const auto &root_sa = detail::select_self_alloc(alloc);
    using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
    bit_reader<span_source<Elem>, RootAlloc> r{span_source<Elem>{sp, 0}, l, root_sa};
    constexpr auto rule = schema_rule_of<T>();
    auto val = detail::read_one<T>(r, rule, alloc, alloc);
    if (!val) return std::unexpected(val.error());
    if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
    return val;
  } else {
    return try_read<T>(std::ranges::begin(rng), std::ranges::end(rng), alloc, l);
  }
}

template <class T, std::ranges::input_range R>
[[nodiscard]] constexpr std::expected<T, error> try_read_range(R &&rng, limits l = {}) {
  return try_read<T>(std::forward<R>(rng), l);
}

template <class T, std::ranges::contiguous_range R>
  requires std::ranges::sized_range<R>
[[nodiscard]] constexpr auto try_read_prefix(R &&rng, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::try_read_prefix range element type must be std::byte, char, or std::uint8_t");
  const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
  bit_reader<span_source<Elem>> r{span_source<Elem>{sp, 0}, l};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, default_alloc, default_alloc);
  if (!val) return std::expected<prefix_result<T, Elem>, error>(std::unexpected(val.error()));
  if (auto a = r.align_to_byte(); !a) return std::expected<prefix_result<T, Elem>, error>(std::unexpected(a.error()));
  return std::expected<prefix_result<T, Elem>, error>(prefix_result<T, Elem>{std::move(*val), r.src.rest()});
}

template <class T, std::ranges::contiguous_range R, allocator_arg_like Alloc>
  requires std::ranges::sized_range<R>
[[nodiscard]] constexpr auto try_read_prefix(R &&rng, const Alloc &alloc, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::try_read_prefix range element type must be std::byte, char, or std::uint8_t");
  const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
  const auto &root_sa = detail::select_self_alloc(alloc);
  using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
  bit_reader<span_source<Elem>, RootAlloc> r{span_source<Elem>{sp, 0}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, alloc, alloc);
  if (!val) return std::expected<prefix_result<T, Elem>, error>(std::unexpected(val.error()));
  if (auto a = r.align_to_byte(); !a) return std::expected<prefix_result<T, Elem>, error>(std::unexpected(a.error()));
  return std::expected<prefix_result<T, Elem>, error>(prefix_result<T, Elem>{std::move(*val), r.src.rest()});
}

template <class T, std::ranges::input_range R>
[[nodiscard]] constexpr T read(R &&rng, limits l = {}) {
  auto res = try_read<T>(std::forward<R>(rng), l);
  if (!res) throw std::runtime_error("bolt::read failed");
  return std::move(*res);
}

template <class T, std::ranges::input_range R, allocator_arg_like Alloc>
[[nodiscard]] constexpr T read(R &&rng, const Alloc &alloc, limits l = {}) {
  auto res = try_read<T>(std::forward<R>(rng), alloc, l);
  if (!res) throw std::runtime_error("bolt::read failed");
  return std::move(*res);
}

// Chunk-buffered single-pass streaming entry point (O(1) RAM + 64-bit refill + memcpy strings!)
template <class T, byte_chunk_producer Producer>
[[nodiscard]] std::expected<T, error> try_read(Producer &&prod, limits l = {}) {
  bit_reader<chunk_source<std::remove_cvref_t<Producer>>> r{
      chunk_source<std::remove_cvref_t<Producer>>{std::forward<Producer>(prod)}, l};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, default_alloc, default_alloc);
  if (!val) return std::unexpected(val.error());
  if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
  return val;
}

template <class T, byte_chunk_producer Producer, allocator_arg_like Alloc>
[[nodiscard]] std::expected<T, error> try_read(Producer &&prod, const Alloc &alloc, limits l = {}) {
  const auto &root_sa = detail::select_self_alloc(alloc);
  using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
  bit_reader<chunk_source<std::remove_cvref_t<Producer>>, RootAlloc> r{
      chunk_source<std::remove_cvref_t<Producer>>{std::forward<Producer>(prod)}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, alloc, alloc);
  if (!val) return std::unexpected(val.error());
  if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
  return val;
}

} // namespace bolt
