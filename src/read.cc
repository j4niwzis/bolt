// SPDX-License-Identifier: AGPL-3.0-only
// bolt.read: bounds-checked, canonical, zero-UB, streaming & constexpr binary decoder
// with uniform or per-field / per-container / per-variant allocator & PMR propagation,
// and dedicated zero-expected direct-throwing path for bolt::read.
export module bolt.read;

import std;
import splice;
export import bolt.bits;
export import bolt.schema;

#define BOLT_READ_VOID(expr)                                                                       \
  do {                                                                                             \
    if constexpr (Throw) {                                                                         \
      (expr);                                                                                      \
    } else {                                                                                       \
      if (auto _bolt_v = (expr); !_bolt_v) return std::unexpected(std::move(_bolt_v.error()));     \
    }                                                                                              \
  } while (false)

#define BOLT_READ_VAL(var, expr)                                                                   \
  auto var##_raw_ = (expr);                                                                        \
  if constexpr (!Throw) {                                                                          \
    if (!var##_raw_) return std::unexpected(std::move(var##_raw_.error()));                        \
  }                                                                                                \
  auto &&var = [&]() -> decltype(auto) {                                                           \
    if constexpr (Throw) return (var##_raw_);                                                      \
    else return (*var##_raw_);                                                                     \
  }()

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

template <class Source, class Alloc, class Fn>
constexpr auto run_with_expected_reader(bit_reader<Source, Alloc, true> &r, Fn &&fn) {
  bit_reader<Source, Alloc, false> er{std::move(r.src), r.lim, r.alloc};
  er.acc = r.acc;
  er.nbits = r.nbits;
  er.bit_pos = r.bit_pos;
  er.alloc_bytes = r.alloc_bytes;
  er.depth = r.depth;
  auto res = std::forward<Fn>(fn)(er);
  r.src = std::move(er.src);
  r.acc = er.acc;
  r.nbits = er.nbits;
  r.bit_pos = er.bit_pos;
  r.alloc_bytes = er.alloc_bytes;
  r.depth = er.depth;
  if (!res) detail::raise_error(std::move(res.error()));
  return std::move(*res);
}

template <class T, class Reader, class Rule, class AllocCtx>
constexpr auto call_codec_read_expected(Reader &r, const Rule &rule, const AllocCtx &ctx) {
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
}

template <class RawT, class Source, class ReaderAlloc, bool Throw, class Rule, class AllocCtx, class ActivePlan>
constexpr result_t<Throw, std::remove_cvref_t<RawT>> read_one(
    bit_reader<Source, ReaderAlloc, Throw> &r, const Rule &rule, const AllocCtx &alloc_ctx, const ActivePlan &active_plan);

} // namespace detail

// ---- Zero-copy O(log N) binary-search view over standard fixed-width map --

template <class K, class V, class ByteT = std::byte, class Compare = std::less<>>
  requires(std::same_as<ByteT, std::byte> || std::same_as<ByteT, char> || std::same_as<ByteT, std::uint8_t>)
class map_view : public map_view_base {
public:
  using key_type = K;
  using mapped_type = V;
  using byte_type = ByteT;
  using compare_type = Compare;

  std::span<const ByteT> buf{};
  std::size_t base_bit = 0;
  std::size_t count = 0;
  std::size_t key_bits = 0;
  std::size_t entry_bits = 0;
  limits lim{};

  [[nodiscard]] constexpr std::size_t size() const noexcept { return count; }
  [[nodiscard]] constexpr bool empty() const noexcept { return count == 0u; }

  template <bool Throw>
  [[nodiscard]] constexpr result_t<Throw, std::pair<K, V>> at_impl(std::size_t idx) const {
    if (idx >= count) {
      if constexpr (Throw) detail::raise_error(error{err::out_of_range{}, base_bit});
      else return std::unexpected(error{err::out_of_range{}, base_bit});
    }
    bit_reader<span_source<ByteT>, default_alloc_t, Throw> r{span_source<ByteT>{buf, 0}, lim};
    BOLT_READ_VOID(r.seek_bit_offset(base_bit + idx * entry_bits));
    constexpr auto krule = schema_rule_of<K>();
    constexpr auto vrule = schema_rule_of<V>();
    BOLT_READ_VAL(k, detail::read_one<K>(r, krule, default_alloc, default_alloc));
    BOLT_READ_VAL(v, detail::read_one<V>(r, vrule, default_alloc, default_alloc));
    return std::pair<K, V>{std::move(k), std::move(v)};
  }

  [[nodiscard]] constexpr std::expected<std::pair<K, V>, error> try_at(std::size_t idx) const {
    return at_impl<false>(idx);
  }
  [[nodiscard]] constexpr std::pair<K, V> at(std::size_t idx) const {
    return at_impl<true>(idx);
  }

  template <bool Throw, class KeyLookup>
  [[nodiscard]] constexpr result_t<Throw, std::optional<V>> find_impl(const KeyLookup &needle) const {
    constexpr auto krule = schema_rule_of<K>();
    constexpr auto vrule = schema_rule_of<V>();
    Compare comp{};
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
      const std::size_t mid = lo + ((hi - lo) >> 1u);
      bit_reader<span_source<ByteT>, default_alloc_t, Throw> r{span_source<ByteT>{buf, 0}, lim};
      BOLT_READ_VOID(r.seek_bit_offset(base_bit + mid * entry_bits));
      BOLT_READ_VAL(k, detail::read_one<K>(r, krule, default_alloc, default_alloc));
      if (comp(k, needle)) {
        lo = mid + 1u;
      } else if (comp(needle, k)) {
        hi = mid;
      } else {
        BOLT_READ_VAL(v, detail::read_one<V>(r, vrule, default_alloc, default_alloc));
        return std::optional<V>{std::move(v)};
      }
    }
    return std::optional<V>{std::nullopt};
  }

  template <class KeyLookup = K>
  [[nodiscard]] constexpr std::expected<std::optional<V>, error> try_find(const KeyLookup &needle) const {
    return find_impl<false>(needle);
  }

  template <class KeyLookup = K>
  [[nodiscard]] constexpr std::optional<V> find(const KeyLookup &needle) const {
    return find_impl<true>(needle);
  }

  template <class KeyLookup = K>
  [[nodiscard]] constexpr bool contains(const KeyLookup &needle) const {
    constexpr auto krule = schema_rule_of<K>();
    Compare comp{};
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
      const std::size_t mid = lo + ((hi - lo) >> 1u);
      bit_reader<span_source<ByteT>, default_alloc_t, false> r{span_source<ByteT>{buf, 0}, lim};
      if (!r.seek_bit_offset(base_bit + mid * entry_bits)) return false;
      auto k = detail::read_one<K>(r, krule, default_alloc, default_alloc);
      if (!k) return false;
      if (comp(*k, needle)) lo = mid + 1u;
      else if (comp(needle, *k)) hi = mid;
      else return true;
    }
    return false;
  }

  class iterator {
    const map_view *view_ = nullptr;
    std::size_t idx_ = 0;
  public:
    using difference_type = std::ptrdiff_t;
    using value_type = std::pair<K, V>;
    constexpr iterator() = default;
    constexpr iterator(const map_view *v, std::size_t i) noexcept : view_(v), idx_(i) {}
    constexpr std::pair<K, V> operator*() const { return view_->at(idx_); }
    constexpr iterator &operator++() noexcept { ++idx_; return *this; }
    constexpr iterator operator++(int) noexcept { auto tmp = *this; ++idx_; return tmp; }
    friend constexpr bool operator==(const iterator &, const iterator &) = default;
  };

  [[nodiscard]] constexpr iterator begin() const noexcept { return {this, 0u}; }
  [[nodiscard]] constexpr iterator end() const noexcept { return {this, count}; }
};

// ---- Zero-copy O(log N) binary-search view over variable-length indexed map

template <class K, class V, class ByteT = std::byte, class Compare = std::less<>>
  requires(std::same_as<ByteT, std::byte> || std::same_as<ByteT, char> || std::same_as<ByteT, std::uint8_t>)
class indexed_map_view : public indexed_map_view_base {
public:
  using key_type = K;
  using mapped_type = V;
  using byte_type = ByteT;
  using compare_type = Compare;

  std::span<const ByteT> offsets_raw{};
  std::span<const ByteT> payload{};
  std::size_t count = 0;
  unsigned off_bytes = 0;
  limits lim{};

  [[nodiscard]] constexpr std::size_t size() const noexcept { return count; }
  [[nodiscard]] constexpr bool empty() const noexcept { return count == 0u; }

  [[nodiscard]] constexpr std::size_t offset_at(std::size_t i) const noexcept {
    std::uint64_t v = 0;
    const std::size_t base = i * off_bytes;
    for (unsigned b = 0; b < off_bytes; ++b) {
      std::uint8_t byte = 0;
      if constexpr (std::same_as<ByteT, std::byte>) {
        byte = std::to_integer<std::uint8_t>(offsets_raw[base + b]);
      } else {
        byte = static_cast<std::uint8_t>(static_cast<unsigned char>(offsets_raw[base + b]));
      }
      v |= static_cast<std::uint64_t>(byte) << (b * 8u);
    }
    return static_cast<std::size_t>(v);
  }

  [[nodiscard]] constexpr std::span<const ByteT> entry_slice(std::size_t i) const noexcept {
    const std::size_t start = offset_at(i);
    const std::size_t stop = (i + 1u < count) ? offset_at(i + 1u) : payload.size();
    return payload.subspan(start, stop - start);
  }

  template <bool Throw, class Alloc>
  [[nodiscard]] constexpr result_t<Throw, std::pair<K, V>> at_impl(std::size_t idx, const Alloc &alloc) const {
    if (idx >= count) {
      if constexpr (Throw) detail::raise_error(error{err::out_of_range{}, 0u});
      else return std::unexpected(error{err::out_of_range{}, 0u});
    }
    const auto &root_sa = detail::select_self_alloc(alloc);
    using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
    bit_reader<span_source<ByteT>, RootAlloc, Throw> r{span_source<ByteT>{entry_slice(idx), 0}, lim, root_sa};
    constexpr auto krule = schema_rule_of<K>();
    constexpr auto vrule = schema_rule_of<V>();
    BOLT_READ_VAL(k, detail::read_one<K>(r, krule, alloc, alloc));
    BOLT_READ_VAL(v, detail::read_one<V>(r, vrule, alloc, alloc));
    BOLT_READ_VOID(r.finish_exact());
    return std::pair<K, V>{std::move(k), std::move(v)};
  }

  [[nodiscard]] constexpr std::expected<std::pair<K, V>, error> try_at(std::size_t idx) const {
    return at_impl<false>(idx, default_alloc);
  }
  template <allocator_arg_like Alloc>
  [[nodiscard]] constexpr std::expected<std::pair<K, V>, error> try_at(std::size_t idx, const Alloc &alloc) const {
    return at_impl<false>(idx, alloc);
  }
  [[nodiscard]] constexpr std::pair<K, V> at(std::size_t idx) const {
    return at_impl<true>(idx, default_alloc);
  }
  template <allocator_arg_like Alloc>
  [[nodiscard]] constexpr std::pair<K, V> at(std::size_t idx, const Alloc &alloc) const {
    return at_impl<true>(idx, alloc);
  }

  template <bool Throw, class KeyLookup, class Alloc>
  [[nodiscard]] constexpr result_t<Throw, std::optional<V>> find_impl(const KeyLookup &needle, const Alloc &alloc) const {
    constexpr auto krule = schema_rule_of<K>();
    constexpr auto vrule = schema_rule_of<V>();
    const auto &root_sa = detail::select_self_alloc(alloc);
    using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
    Compare comp{};
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
      const std::size_t mid = lo + ((hi - lo) >> 1u);
      bit_reader<span_source<ByteT>, RootAlloc, Throw> r{span_source<ByteT>{entry_slice(mid), 0}, lim, root_sa};
      BOLT_READ_VAL(k, detail::read_one<K>(r, krule, alloc, alloc));
      if (comp(k, needle)) {
        lo = mid + 1u;
      } else if (comp(needle, k)) {
        hi = mid;
      } else {
        BOLT_READ_VAL(v, detail::read_one<V>(r, vrule, alloc, alloc));
        BOLT_READ_VOID(r.finish_exact());
        return std::optional<V>{std::move(v)};
      }
    }
    return std::optional<V>{std::nullopt};
  }

  template <class KeyLookup = K>
  [[nodiscard]] constexpr std::expected<std::optional<V>, error> try_find(const KeyLookup &needle) const {
    return find_impl<false>(needle, default_alloc);
  }
  template <class KeyLookup, allocator_arg_like Alloc>
  [[nodiscard]] constexpr std::expected<std::optional<V>, error> try_find(const KeyLookup &needle, const Alloc &alloc) const {
    return find_impl<false>(needle, alloc);
  }
  template <class KeyLookup = K>
  [[nodiscard]] constexpr std::optional<V> find(const KeyLookup &needle) const {
    return find_impl<true>(needle, default_alloc);
  }
  template <class KeyLookup, allocator_arg_like Alloc>
  [[nodiscard]] constexpr std::optional<V> find(const KeyLookup &needle, const Alloc &alloc) const {
    return find_impl<true>(needle, alloc);
  }

  template <class KeyLookup = K>
  [[nodiscard]] constexpr bool contains(const KeyLookup &needle) const {
    constexpr auto krule = schema_rule_of<K>();
    Compare comp{};
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
      const std::size_t mid = lo + ((hi - lo) >> 1u);
      bit_reader<span_source<ByteT>, default_alloc_t, false> r{span_source<ByteT>{entry_slice(mid), 0}, lim};
      auto k = detail::read_one<K>(r, krule, default_alloc, default_alloc);
      if (!k) return false;
      if (comp(*k, needle)) lo = mid + 1u;
      else if (comp(needle, *k)) hi = mid;
      else return true;
    }
    return false;
  }

  class iterator {
    const indexed_map_view *view_ = nullptr;
    std::size_t idx_ = 0;
  public:
    using difference_type = std::ptrdiff_t;
    using value_type = std::pair<K, V>;
    constexpr iterator() = default;
    constexpr iterator(const indexed_map_view *v, std::size_t i) noexcept : view_(v), idx_(i) {}
    constexpr std::pair<K, V> operator*() const { return view_->at(idx_); }
    constexpr iterator &operator++() noexcept { ++idx_; return *this; }
    constexpr iterator operator++(int) noexcept { auto tmp = *this; ++idx_; return tmp; }
    friend constexpr bool operator==(const iterator &, const iterator &) = default;
  };

  [[nodiscard]] constexpr iterator begin() const noexcept { return {this, 0u}; }
  [[nodiscard]] constexpr iterator end() const noexcept { return {this, count}; }
};

namespace detail {

template <class Reader>
struct finish_guard {
  Reader &r;
  int uncaught;
  constexpr explicit finish_guard(Reader &rd) noexcept
      : r(rd), uncaught([]() noexcept { if consteval { return 0; } else { return std::uncaught_exceptions(); } }()) {}
  constexpr ~finish_guard() noexcept(false) {
    if consteval {
      r.finish_exact();
    } else {
      if (std::uncaught_exceptions() == uncaught) r.finish_exact();
    }
  }
};

template <class Reader>
struct depth_guard {
  Reader &r;
  constexpr ~depth_guard() noexcept { r.leave_depth(); }
};

template <class Fn>
struct lazy_prvalue {
  Fn fn;
  constexpr operator decltype(auto)() && { return std::move(fn)(); }
};

template <class RawT, class Source, class ReaderAlloc, bool Throw, class Rule, class AllocCtx, class ActivePlan>
constexpr result_t<Throw, std::remove_cvref_t<RawT>> read_one(
    bit_reader<Source, ReaderAlloc, Throw> &r, const Rule &rule, const AllocCtx &alloc_ctx, const ActivePlan &active_plan) {
  using T = std::remove_cvref_t<RawT>;
  const auto &ctx = resolve_self(alloc_ctx, active_plan);
  using Ctx = std::remove_cvref_t<decltype(ctx)>;

  if constexpr (std::same_as<Rule, recursive_rule>) {
    BOLT_READ_VOID(r.enter_depth(rule.max_depth.value_or(r.lim.max_depth)));
    constexpr auto top_rule = schema_rule_of<T>();
    if constexpr (Throw) {
      depth_guard dg{r};
      return read_one<T>(r, top_rule, ctx, active_plan);
    } else {
      auto res = read_one<T>(r, top_rule, ctx, active_plan);
      r.leave_depth();
      return res;
    }
  } else if constexpr (has_codec_trait<T>) {
    const auto &sa = select_self_alloc(ctx);
    if constexpr (Throw) {
      if constexpr (requires { { codec<T>::read(r, rule, ctx) } -> std::same_as<T>; }) {
        return codec<T>::read(r, rule, ctx);
      } else if constexpr (requires { { codec<T>::read(r, rule, sa) } -> std::same_as<T>; }) {
        return codec<T>::read(r, rule, sa);
      } else if constexpr (requires { { codec<T>::read(r, rule) } -> std::same_as<T>; }) {
        return with_reader_alloc(r, sa, [&] { return codec<T>::read(r, rule); });
      } else if constexpr (requires { { codec<T>::read(r, sa) } -> std::same_as<T>; }) {
        return codec<T>::read(r, sa);
      } else if constexpr (requires { { codec<T>::read(r) } -> std::same_as<T>; }) {
        return with_reader_alloc(r, sa, [&] { return codec<T>::read(r); });
      } else {
        return run_with_expected_reader(r, [&](auto &er) { return call_codec_read_expected<T>(er, rule, ctx); });
      }
    } else {
      return call_codec_read_expected<T>(r, rule, ctx);
    }
  } else if constexpr (has_adl_proxy<T>) {
    constexpr auto p = bolt_as(type<T>{});
    using WireT = std::remove_cvref_t<decltype(p.to_wire(std::declval<const T &>()))>;
    BOLT_READ_VAL(wv, read_one<WireT>(r, rule, ctx, active_plan));
    auto res = p.from_wire(std::move(wv));
    if constexpr (std::same_as<std::remove_cvref_t<decltype(res)>, T>) {
      return res;
    } else if constexpr (Throw) {
      if (!res) detail::raise_error(std::move(res.error()));
      return std::move(*res);
    } else {
      return res; // std::expected<T, error>
    }
  } else if constexpr (has_adl_codec<T>) {
    const auto &sa = select_self_alloc(ctx);
    if constexpr (Throw) {
      if constexpr (requires { { bolt_read(r, type<T>{}) } -> std::same_as<T>; }) {
        return with_reader_alloc(r, sa, [&] { return bolt_read(r, type<T>{}); });
      } else {
        return run_with_expected_reader(r, [&](auto &er) {
          return with_reader_alloc(er, sa, [&] { return bolt_read(er, type<T>{}); });
        });
      }
    } else {
      return with_reader_alloc(r, sa, [&] { return bolt_read(r, type<T>{}); });
    }
  } else if constexpr (std::same_as<T, bool>) {
    return r.read_bool();
  } else if constexpr (std::same_as<T, std::byte>) {
    BOLT_READ_VAL(b, r.read_bits(8u));
    return static_cast<std::byte>(b);
  } else if constexpr (is_bits_v<T>) {
    BOLT_READ_VAL(raw, r.read_bits(T::width));
    using V = typename T::value_type;
    if constexpr (std::is_enum_v<V>) {
      return T{static_cast<V>(static_cast<std::underlying_type_t<V>>(raw))};
    } else if constexpr (std::signed_integral<V>) {
      std::uint64_t u = raw;
      if constexpr (T::width < 64u) {
        const std::uint64_t sign_bit = std::uint64_t{1} << (T::width - 1u);
        if (u & sign_bit) u |= (~std::uint64_t{0} << T::width);
      }
      return T{static_cast<V>(static_cast<std::int64_t>(u))};
    } else {
      return T{static_cast<V>(raw)};
    }
  } else if constexpr (is_ranged_v<T>) {
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(off, r.read_bits(T::width));
    if (off > T::span) return r.template fail<T>(err::out_of_range{}, start);
    using V = typename T::value_type;
    if constexpr (std::is_enum_v<V>) {
      using U = std::underlying_type_t<V>;
      return T{static_cast<V>(static_cast<U>(static_cast<std::uint64_t>(static_cast<U>(T::min_value)) + off))};
    } else {
      return T{static_cast<V>(T::min_value + static_cast<V>(off))};
    }
  } else if constexpr (is_bounded_v<T>) {
    using Inner = typename T::value_type;
    auto inner_rule = rule;
    if constexpr (requires { inner_rule.max_len; }) {
      inner_rule.max_len = inner_rule.max_len ? std::min(*inner_rule.max_len, T::max_len) : T::max_len;
    }
    BOLT_READ_VAL(res, read_one<Inner>(r, inner_rule, ctx, active_plan));
    return T{std::move(res)};
  } else if constexpr (std::is_enum_v<T>) {
    using U = std::underlying_type_t<T>;
    BOLT_READ_VAL(res, read_one<U>(r, rule, ctx, active_plan));
    return static_cast<T>(res);
  } else if constexpr (std::signed_integral<T>) {
    const std::size_t start = r.bit_pos;
    T out{};
    if (rule.bits) {
      const unsigned bw = *rule.bits;
      BOLT_READ_VAL(raw, r.read_bits(bw));
      std::uint64_t u = raw;
      if (bw < 64u) {
        const std::uint64_t sign_bit = std::uint64_t{1} << (bw - 1u);
        if (u & sign_bit) u |= (~std::uint64_t{0} << bw);
      }
      out = static_cast<T>(static_cast<std::int64_t>(u));
    } else if constexpr (sizeof(T) == 1u) {
      BOLT_READ_VAL(raw, r.read_bits(8u));
      out = static_cast<T>(static_cast<std::uint8_t>(raw));
    } else {
      BOLT_READ_VAL(v, r.template read_sleb128<T>());
      out = v;
    }
    if (rule.min && static_cast<std::int64_t>(out) < *rule.min) return r.template fail<T>(err::out_of_range{}, start);
    if (rule.max && static_cast<std::int64_t>(out) > *rule.max) return r.template fail<T>(err::out_of_range{}, start);
    return out;
  } else if constexpr (std::unsigned_integral<T>) {
    const std::size_t start = r.bit_pos;
    T out{};
    if (rule.bits) {
      BOLT_READ_VAL(raw, r.read_bits(*rule.bits));
      out = static_cast<T>(raw);
    } else if constexpr (sizeof(T) == 1u) {
      BOLT_READ_VAL(raw, r.read_bits(8u));
      out = static_cast<T>(raw);
    } else {
      BOLT_READ_VAL(v, r.template read_uleb128<T>());
      out = v;
    }
    if (rule.min && static_cast<std::uint64_t>(out) < *rule.min) return r.template fail<T>(err::out_of_range{}, start);
    if (rule.max && static_cast<std::uint64_t>(out) > *rule.max) return r.template fail<T>(err::out_of_range{}, start);
    return out;
  } else if constexpr (std::floating_point<T>) {
    const std::size_t start = r.bit_pos;
    T out{};
    if constexpr (sizeof(T) == 4u) {
      BOLT_READ_VAL(raw, r.read_bits(32u));
      out = std::bit_cast<float>(static_cast<std::uint32_t>(raw));
    } else {
      BOLT_READ_VAL(raw, r.read_bits(64u));
      out = std::bit_cast<double>(raw);
    }
    const bool must_finite = rule.finite.value_or(!r.lim.allow_non_finite);
    if (must_finite && (std::isnan(out) || std::isinf(out))) {
      return r.template fail<T>(err::non_finite_float{}, start);
    }
    if (rule.min && static_cast<double>(out) < *rule.min) return r.template fail<T>(err::out_of_range{}, start);
    if (rule.max && static_cast<double>(out) > *rule.max) return r.template fail<T>(err::out_of_range{}, start);
    return out;
  } else if constexpr (string_like<T>) {
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(len_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t len = static_cast<std::size_t>(len_u64);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_bytes) : r.lim.max_bytes;
    if (len > cap) return r.template fail<T>(err::length_limit_exceeded{start, len, cap}, start);
    if constexpr (std::same_as<T, std::string_view>) {
      static_assert(Source::has_char_objects || (Source::is_contiguous && has_start_lifetime_as),
                    "bolt: decoding into std::string_view requires a contiguous char buffer "
                    "(std::span<const char>) or std::start_lifetime_as_array support in the stdlib; "
                    "decode into std::string instead.");
      BOLT_READ_VAL(view, r.template read_aligned_view<char>(len));
      std::string_view sv(view.data(), view.size());
      if (rule.utf8.value_or(r.lim.check_utf8) && !is_valid_utf8(sv)) {
        return r.template fail<T>(err::invalid_utf8{}, start);
      }
      return sv;
    } else {
      BOLT_READ_VAL(s, r.template read_aligned_string<T>(len, select_self_alloc(ctx)));
      if (rule.utf8.value_or(r.lim.check_utf8) && !is_valid_utf8(s)) {
        return r.template fail<T>(err::invalid_utf8{}, start);
      }
      return std::move(s);
    }
  } else if constexpr (raw_bytes_like<T>) {
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(len_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t len = static_cast<std::size_t>(len_u64);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_bytes) : r.lim.max_bytes;
    if (len > cap) return r.template fail<T>(err::length_limit_exceeded{start, len, cap}, start);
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
    BOLT_READ_VAL(count_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t count = static_cast<std::size_t>(count_u64);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_elements) : r.lim.max_elements;
    if (count > cap) return r.template fail<T>(err::element_limit_exceeded{start, count, cap}, start);
    if constexpr (!std::is_empty_v<Elem>) {
      if (auto hint = r.remaining_bits_hint(); hint && count > *hint) {
        return r.template fail<T>(err::unexpected_eof{}, start);
      }
    }
    BOLT_READ_VOID(r.charge_alloc(count * sizeof(Elem)));
    T vec = make_with_alloc<T>(select_self_alloc(ctx));
    if !consteval {
      if constexpr (Source::is_contiguous && std::endian::native == std::endian::little) {
        if (r.is_byte_aligned() && count > 0u) {
          if constexpr (is_bits_v<Elem>) {
            if constexpr (Elem::width == sizeof(typename Elem::value_type) * 8u &&
                          sizeof(Elem) == sizeof(typename Elem::value_type) &&
                          std::is_trivially_copyable_v<Elem>) {
              vec.resize(count);
              BOLT_READ_VOID(r.read_aligned_raw(vec.data(), count * sizeof(Elem)));
              return vec;
            }
          } else if constexpr (std::same_as<Elem, std::uint8_t> || std::same_as<Elem, std::int8_t> || std::same_as<Elem, std::byte>) {
            if constexpr (std::same_as<Elem, std::byte>) {
              vec.resize(count);
              BOLT_READ_VOID(r.read_aligned_raw(vec.data(), count));
              return vec;
            } else if (!rule.each.bits && !rule.each.min && !rule.each.max) {
              vec.resize(count);
              BOLT_READ_VOID(r.read_aligned_raw(vec.data(), count));
              return vec;
            }
          } else if constexpr (std::same_as<Elem, std::uint32_t>) {
            if (!rule.each.bits && !rule.each.min && !rule.each.max) {
              vec.resize(count);
              BOLT_READ_VOID(r.read_aligned_u32_varints(vec.data(), count));
              return vec;
            }
          } else if constexpr (std::same_as<Elem, float> || std::same_as<Elem, double>) {
            if (!rule.each.min && !rule.each.max) {
              const std::size_t arr_start = r.bit_pos;
              vec.resize(count);
              BOLT_READ_VOID(r.read_aligned_raw(vec.data(), count * sizeof(Elem)));
              const bool must_finite = rule.each.finite.value_or(!r.lim.allow_non_finite);
              if (must_finite) {
                bool ok_f = false;
                if constexpr (std::same_as<Elem, float>) ok_f = all_finite_f32(std::span<const float>(vec));
                else ok_f = all_finite_f64(std::span<const double>(vec));
                if (!ok_f) return r.template fail<T>(err::non_finite_float{}, arr_start);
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
      if constexpr (Throw) {
        vec.push_back(read_elem());
      } else {
        auto elem = read_elem();
        if (!elem) return std::unexpected(elem.error());
        vec.push_back(std::move(*elem));
      }
    }
    return vec;
  } else if constexpr (is_std_array_v<T>) {
    using Elem = typename T::value_type;
    auto read_elem = [&]() -> result_t<Throw, Elem> {
      if constexpr (is_seq_alloc_plan_v<Ctx>) {
        return read_one<Elem>(r, rule.each, resolve_self(ctx.elem, active_plan), active_plan);
      } else {
        return read_one<Elem>(r, rule.each, ctx, active_plan);
      }
    };
    if constexpr (Throw) {
      return [&]<std::size_t... Is>(std::index_sequence<Is...>) -> T {
        return T{((void)Is, read_elem())...};
      }(std::make_index_sequence<std::tuple_size_v<T>>{});
    } else {
      T arr{};
      for (std::size_t i = 0; i < arr.size(); ++i) {
        auto elem = read_elem();
        if (!elem) return std::unexpected(elem.error());
        arr[i] = std::move(*elem);
      }
      return arr;
    }
  } else if constexpr (is_optional_v<T>) {
    using Inner = typename T::value_type;
    BOLT_READ_VAL(has, r.read_bool());
    if (!has) return T{std::nullopt};
    if constexpr (Throw) {
      if constexpr (std::move_constructible<Inner>) {
        return T{read_one<Inner>(r, rule.each, ctx, active_plan)};
      } else {
        return T{std::in_place, lazy_prvalue{[&]() -> Inner {
                   return read_one<Inner>(r, rule.each, ctx, active_plan);
                 }}};
      }
    } else {
      auto v = read_one<Inner>(r, rule.each, ctx, active_plan);
      if (!v) return std::unexpected(v.error());
      return T{std::move(*v)};
    }
  } else if constexpr (is_unique_ptr_v<T>) {
    using Inner = typename T::element_type;
    BOLT_READ_VAL(has, r.read_bool());
    if (!has) return T{nullptr};
    BOLT_READ_VOID(r.charge_alloc(sizeof(Inner)));
    if constexpr (Throw) {
      return std::unique_ptr<Inner>(new Inner(read_one<Inner>(r, rule.each, ctx, active_plan)));
    } else {
      auto v = read_one<Inner>(r, rule.each, ctx, active_plan);
      if (!v) return std::unexpected(v.error());
      return std::make_unique<Inner>(std::move(*v));
    }
  } else if constexpr (is_box_v<T>) {
    using Inner = typename T::value_type;
    BOLT_READ_VOID(r.charge_alloc(sizeof(Inner)));
    if constexpr (Throw) {
      return box<Inner>{std::unique_ptr<Inner>(new Inner(read_one<Inner>(r, rule.each, ctx, active_plan)))};
    } else {
      auto v = read_one<Inner>(r, rule.each, ctx, active_plan);
      if (!v) return std::unexpected(v.error());
      return box<Inner>{std::move(*v)};
    }
  } else if constexpr (is_map_v<T>) {
    using K = typename T::key_type;
    using V = typename T::mapped_type;
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(count_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t count = static_cast<std::size_t>(count_u64);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_elements) : r.lim.max_elements;
    if (count > cap) return r.template fail<T>(err::element_limit_exceeded{start, count, cap}, start);
    if (auto hint = r.remaining_bits_hint(); hint && count > *hint) {
      return r.template fail<T>(err::unexpected_eof{}, start);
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
      BOLT_READ_VAL(k, read_key());
      if (last_it != out.end() && !comp(last_it->first, k)) {
        return r.template fail<T>(err::duplicate_or_unsorted_key{}, start);
      }
      BOLT_READ_VAL(v, read_val());
      BOLT_READ_VOID(r.charge_alloc(sizeof(K) + sizeof(V)));
      last_it = out.emplace_hint(out.end(), std::move(k), std::move(v));
    }
    return out;
  } else if constexpr (is_map_view_v<T>) {
    using K = typename T::key_type;
    using V = typename T::mapped_type;
    using ByteT = typename T::byte_type;
    using Comp = typename T::compare_type;
    static_assert(Source::is_contiguous && std::same_as<ByteT, typename Source::element_type>,
                  "bolt::map_view requires a contiguous buffer of matching element type (std::byte / char / uint8_t).");
    constexpr auto kw = fixed_bit_width<K>();
    constexpr auto vw = fixed_bit_width<V>();
    static_assert(kw.has_value() && vw.has_value(),
                  "bolt::map_view requires fixed-width key and value types; use bolt::indexed_map_view for variable-length entries.");
    const auto eff_kw = fixed_bit_width<K>(rule.key);
    const auto eff_vw = fixed_bit_width<V>(rule.value);
    const std::size_t key_bits = eff_kw.value_or(*kw);
    const std::size_t entry_bits = key_bits + eff_vw.value_or(*vw);
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(count_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t count = static_cast<std::size_t>(count_u64);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_elements) : r.lim.max_elements;
    if (count > cap) return r.template fail<T>(err::element_limit_exceeded{start, count, cap}, start);
    if (entry_bits > 0u && count > (std::numeric_limits<std::size_t>::max() / entry_bits)) {
      return r.template fail<T>(err::unexpected_eof{}, start);
    }
    const std::size_t total_bits = count * entry_bits;
    const std::size_t base_bit = r.bit_pos;
    if (auto hint = r.remaining_bits_hint(); hint && total_bits > *hint) {
      return r.template fail<T>(err::unexpected_eof{}, start);
    }
    if (r.lim.verify_map_view) {
      Comp comp{};
      std::optional<K> prev_k;
      for (std::size_t i = 0; i < count; ++i) {
        BOLT_READ_VAL(k, read_one<K>(r, rule.key, default_alloc, default_alloc));
        if (prev_k && !comp(*prev_k, k)) {
          return r.template fail<T>(err::duplicate_or_unsorted_key{}, start);
        }
        prev_k.emplace(std::move(k));
        BOLT_READ_VAL(v, read_one<V>(r, rule.value, default_alloc, default_alloc));
        (void)v;
      }
    } else {
      BOLT_READ_VOID(r.skip_bits(total_bits));
    }
    T view;
    view.buf = r.src.data;
    view.base_bit = base_bit;
    view.count = count;
    view.key_bits = key_bits;
    view.entry_bits = entry_bits;
    view.lim = r.lim;
    return view;
  } else if constexpr (is_indexed_map_view_v<T>) {
    using K = typename T::key_type;
    using V = typename T::mapped_type;
    using ByteT = typename T::byte_type;
    using Comp = typename T::compare_type;
    static_assert(Source::is_contiguous && std::same_as<ByteT, typename Source::element_type>,
                  "bolt::indexed_map_view requires a contiguous buffer of matching element type (std::byte / char / uint8_t).");
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(count_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t count = static_cast<std::size_t>(count_u64);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_elements) : r.lim.max_elements;
    if (count > cap) return r.template fail<T>(err::element_limit_exceeded{start, count, cap}, start);
    T view;
    view.lim = r.lim;
    if (count == 0u) return view;
    BOLT_READ_VAL(payload_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t payload_size = static_cast<std::size_t>(payload_u64);
    if (payload_size > r.lim.max_bytes) {
      return r.template fail<T>(err::length_limit_exceeded{start, payload_size, r.lim.max_bytes}, start);
    }
    const unsigned off_bytes = payload_size <= 0xFFu ? 1u
                             : payload_size <= 0xFFFFu ? 2u
                             : payload_size <= 0xFFFFFFFFull ? 4u : 8u;
    if (count > std::numeric_limits<std::size_t>::max() / off_bytes) {
      return r.template fail<T>(err::unexpected_eof{}, start);
    }
    BOLT_READ_VAL(offsets_raw, r.template read_aligned_view<ByteT>(count * off_bytes));
    BOLT_READ_VAL(payload, r.template read_aligned_view<ByteT>(payload_size));
    view.offsets_raw = offsets_raw;
    view.payload = payload;
    view.count = count;
    view.off_bytes = off_bytes;
    if (r.lim.verify_map_view) {
      std::size_t prev_off = 0;
      Comp comp{};
      std::optional<K> prev_k;
      for (std::size_t i = 0; i < count; ++i) {
        const std::size_t off = view.offset_at(i);
        if (i == 0u ? (off != 0u || off >= payload_size) : (off <= prev_off || off >= payload_size)) {
          return r.template fail<T>(err::out_of_range{}, start);
        }
        prev_off = off;
        const std::size_t stop = (i + 1u < count) ? view.offset_at(i + 1u) : payload_size;
        if (stop <= off || stop > payload_size) {
          return r.template fail<T>(err::out_of_range{}, start);
        }
        bit_reader<span_source<ByteT>, default_alloc_t, Throw> er{
            span_source<ByteT>{payload.subspan(off, stop - off), 0}, r.lim};
        BOLT_READ_VAL(k, read_one<K>(er, rule.key, default_alloc, default_alloc));
        if (prev_k && !comp(*prev_k, k)) {
          return r.template fail<T>(err::duplicate_or_unsorted_key{}, start);
        }
        prev_k.emplace(std::move(k));
        BOLT_READ_VAL(v, read_one<V>(er, rule.value, default_alloc, default_alloc));
        (void)v;
        BOLT_READ_VOID(er.finish_exact());
      }
    }
    return view;
  } else if constexpr (is_indexed_map_v<T>) {
    using MapT = typename T::map_type;
    using K = typename T::key_type;
    using V = typename T::mapped_type;
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(count_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t count = static_cast<std::size_t>(count_u64);
    const std::size_t cap = rule.max_len ? std::min(*rule.max_len, r.lim.max_elements) : r.lim.max_elements;
    if (count > cap) return r.template fail<T>(err::element_limit_exceeded{start, count, cap}, start);
    T out{make_with_alloc<MapT>(select_self_alloc(ctx))};
    if (count == 0u) return out;
    BOLT_READ_VAL(payload_u64, r.template read_uleb128<std::uint64_t>());
    const std::size_t payload_size = static_cast<std::size_t>(payload_u64);
    if (payload_size > r.lim.max_bytes) {
      return r.template fail<T>(err::length_limit_exceeded{start, payload_size, r.lim.max_bytes}, start);
    }
    const unsigned off_bytes = payload_size <= 0xFFu ? 1u
                             : payload_size <= 0xFFFFu ? 2u
                             : payload_size <= 0xFFFFFFFFull ? 4u : 8u;
    BOLT_READ_VOID(r.align_to_byte());
    std::vector<std::size_t> offsets;
    offsets.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      BOLT_READ_VAL(off_u64, r.read_bits(off_bytes * 8u));
      const std::size_t off = static_cast<std::size_t>(off_u64);
      if (i == 0u ? (off != 0u || off >= payload_size) : (off <= offsets.back() || off >= payload_size)) {
        return r.template fail<T>(err::out_of_range{}, start);
      }
      offsets.push_back(off);
    }
    auto comp = out.value.key_comp();
    auto last_it = out.value.end();
    const std::size_t payload_start_bits = r.bit_pos;
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t expected_start = payload_start_bits + offsets[i] * 8u;
      if (r.bit_pos != expected_start) return r.template fail<T>(err::out_of_range{}, start);
      BOLT_READ_VAL(k, read_one<K>(r, rule.key, select_self_alloc(ctx), active_plan));
      if (last_it != out.value.end() && !comp(last_it->first, k)) {
        return r.template fail<T>(err::duplicate_or_unsorted_key{}, start);
      }
      BOLT_READ_VAL(v, read_one<V>(r, rule.value, select_self_alloc(ctx), active_plan));
      BOLT_READ_VOID(r.align_to_byte());
      BOLT_READ_VOID(r.charge_alloc(sizeof(K) + sizeof(V)));
      last_it = out.value.emplace_hint(out.value.end(), std::move(k), std::move(v));
    }
    if (r.bit_pos != payload_start_bits + payload_size * 8u) {
      return r.template fail<T>(err::out_of_range{}, start);
    }
    return out;
  } else if constexpr (is_variant_v<T>) {
    using VT = variant_traits<T>;
    const std::size_t start = r.bit_pos;
    BOLT_READ_VAL(tag, r.read_bits(VT::tag_bits));
    if (tag >= VT::size) {
      return r.template fail<T>(err::invalid_variant_index{start, static_cast<std::size_t>(tag), VT::size}, start);
    }
    auto dispatch_alt = [&]<std::size_t Is>() {
      using Alt = typename VT::template alt_t<Is>;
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
    if constexpr (Throw) {
      auto dispatch_prvalue = [&]<std::size_t I>(auto &self) -> T {
        if (tag == I) {
          using Alt = typename VT::template alt_t<I>;
          if constexpr (std::move_constructible<Alt>) {
            return T(std::in_place_index<I>, dispatch_alt.template operator()<I>());
          } else {
            return T(std::in_place_index<I>, lazy_prvalue{[&]() -> Alt {
                       return dispatch_alt.template operator()<I>();
                     }});
          }
        }
        if constexpr (I + 1u < VT::size) {
          return self.template operator()<I + 1u>(self);
        } else {
          detail::raise_error(error{err::invalid_variant_index{start, static_cast<std::size_t>(tag), VT::size}, start});
        }
      };
      return dispatch_prvalue.template operator()<0>(dispatch_prvalue);
    } else {
      std::expected<T, error> out =
          std::unexpected(error{err::invalid_variant_index{start, static_cast<std::size_t>(tag), VT::size}, start});
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        (([&] {
          if (tag == Is) {
            auto alt = dispatch_alt.template operator()<Is>();
            if (!alt) out = std::unexpected(alt.error());
            else out = T(std::in_place_index<Is>, std::move(*alt));
          }
        }()), ...);
      }(std::make_index_sequence<VT::size>{});
      return out;
    }
  } else if constexpr (plain_aggregate<T>) {
    constexpr std::size_t n = aggregate_arity<T>();
    if constexpr (n == 0u) {
      return T{};
    } else {
      auto read_field = [&]<std::size_t Is>() {
        using F = field_value_t<Is, T>;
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
      if constexpr (Throw) {
        // Guaranteed left-to-right brace-init evaluation: constructs T in-place without tuple<optional<...>>.
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) -> T {
          return T{read_field.template operator()<Is>()...};
        }(std::make_index_sequence<n>{});
      } else {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) -> std::expected<T, error> {
          std::tuple<std::optional<field_value_t<Is, T>>...> vals{};
          std::optional<error> err;
          (([&] {
            if (err) return;
            auto val = read_field.template operator()<Is>();
            if (!val) err = val.error();
            else std::get<Is>(vals).emplace(std::move(*val));
          }()), ...);
          if (err) return std::unexpected(*err);
          return T{std::move(*std::get<Is>(vals))...};
        }(std::make_index_sequence<n>{});
      }
    }
  } else {
    static_assert(false, "bolt: unsupported type for reading");
  }
}

} // namespace detail

// ---- Non-throwing (std::expected) entry points ----------------------------

template <class T, std::input_iterator It, std::sentinel_for<It> Sent>
[[nodiscard]] constexpr std::expected<T, error> try_read(It first, Sent last, limits l = {}) {
  bit_reader<range_source<It, Sent>, default_alloc_t, false> r{range_source<It, Sent>{std::move(first), std::move(last)}, l};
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
  bit_reader<range_source<It, Sent>, RootAlloc, false> r{range_source<It, Sent>{std::move(first), std::move(last)}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, alloc, alloc);
  if (!val) return std::unexpected(val.error());
  if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
  return val;
}

template <class T, std::ranges::input_range R>
[[nodiscard]] constexpr std::expected<T, error> try_read(R &&rng, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::try_read range element type must be std::byte, char, or std::uint8_t");
  if constexpr (std::ranges::contiguous_range<R> && std::ranges::sized_range<R>) {
    const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
    bit_reader<span_source<Elem>, default_alloc_t, false> r{span_source<Elem>{sp, 0}, l};
    constexpr auto rule = schema_rule_of<T>();
    auto val = detail::read_one<T>(r, rule, default_alloc, default_alloc);
    if (!val) return std::unexpected(val.error());
    if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
    return val;
  } else {
    return try_read<T>(std::ranges::begin(rng), std::ranges::end(rng), l);
  }
}

template <class T, std::ranges::input_range R, allocator_arg_like Alloc>
[[nodiscard]] constexpr std::expected<T, error> try_read(R &&rng, const Alloc &alloc, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::try_read range element type must be std::byte, char, or std::uint8_t");
  if constexpr (std::ranges::contiguous_range<R> && std::ranges::sized_range<R>) {
    const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
    const auto &root_sa = detail::select_self_alloc(alloc);
    using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
    bit_reader<span_source<Elem>, RootAlloc, false> r{span_source<Elem>{sp, 0}, l, root_sa};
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
  bit_reader<span_source<Elem>, default_alloc_t, false> r{span_source<Elem>{sp, 0}, l};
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
  bit_reader<span_source<Elem>, RootAlloc, false> r{span_source<Elem>{sp, 0}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, alloc, alloc);
  if (!val) return std::expected<prefix_result<T, Elem>, error>(std::unexpected(val.error()));
  if (auto a = r.align_to_byte(); !a) return std::expected<prefix_result<T, Elem>, error>(std::unexpected(a.error()));
  return std::expected<prefix_result<T, Elem>, error>(prefix_result<T, Elem>{std::move(*val), r.src.rest()});
}

template <class T, byte_chunk_producer Producer>
[[nodiscard]] std::expected<T, error> try_read(Producer &&prod, limits l = {}) {
  bit_reader<chunk_source<std::remove_cvref_t<Producer>>, default_alloc_t, false> r{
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
  bit_reader<chunk_source<std::remove_cvref_t<Producer>>, RootAlloc, false> r{
      chunk_source<std::remove_cvref_t<Producer>>{std::forward<Producer>(prod)}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  auto val = detail::read_one<T>(r, rule, alloc, alloc);
  if (!val) return std::unexpected(val.error());
  if (auto fin = r.finish_exact(); !fin) return std::unexpected(fin.error());
  return val;
}

// ---- Direct-throwing entry points (zero std::expected + guaranteed copy elision!) ---

template <class T, std::input_iterator It, std::sentinel_for<It> Sent>
[[nodiscard]] constexpr T read(It first, Sent last, limits l = {}) {
  bit_reader<range_source<It, Sent>, default_alloc_t, true> r{range_source<It, Sent>{std::move(first), std::move(last)}, l};
  constexpr auto rule = schema_rule_of<T>();
  detail::finish_guard guard{r};
  return detail::read_one<T>(r, rule, default_alloc, default_alloc);
}

template <class T, std::input_iterator It, std::sentinel_for<It> Sent, allocator_arg_like Alloc>
[[nodiscard]] constexpr T read(It first, Sent last, const Alloc &alloc, limits l = {}) {
  const auto &root_sa = detail::select_self_alloc(alloc);
  using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
  bit_reader<range_source<It, Sent>, RootAlloc, true> r{range_source<It, Sent>{std::move(first), std::move(last)}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  detail::finish_guard guard{r};
  return detail::read_one<T>(r, rule, alloc, alloc);
}

template <class T, std::ranges::input_range R>
[[nodiscard]] constexpr T read(R &&rng, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::read range element type must be std::byte, char, or std::uint8_t");
  if constexpr (std::ranges::contiguous_range<R> && std::ranges::sized_range<R>) {
    const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
    bit_reader<span_source<Elem>, default_alloc_t, true> r{span_source<Elem>{sp, 0}, l};
    constexpr auto rule = schema_rule_of<T>();
    detail::finish_guard guard{r};
    return detail::read_one<T>(r, rule, default_alloc, default_alloc);
  } else {
    return read<T>(std::ranges::begin(rng), std::ranges::end(rng), l);
  }
}

template <class T, std::ranges::input_range R, allocator_arg_like Alloc>
[[nodiscard]] constexpr T read(R &&rng, const Alloc &alloc, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::read range element type must be std::byte, char, or std::uint8_t");
  if constexpr (std::ranges::contiguous_range<R> && std::ranges::sized_range<R>) {
    const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
    const auto &root_sa = detail::select_self_alloc(alloc);
    using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
    bit_reader<span_source<Elem>, RootAlloc, true> r{span_source<Elem>{sp, 0}, l, root_sa};
    constexpr auto rule = schema_rule_of<T>();
    detail::finish_guard guard{r};
    return detail::read_one<T>(r, rule, alloc, alloc);
  } else {
    return read<T>(std::ranges::begin(rng), std::ranges::end(rng), alloc, l);
  }
}

template <class T, std::ranges::contiguous_range R>
  requires std::ranges::sized_range<R>
[[nodiscard]] constexpr auto read_prefix(R &&rng, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::read_prefix range element type must be std::byte, char, or std::uint8_t");
  const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
  bit_reader<span_source<Elem>, default_alloc_t, true> r{span_source<Elem>{sp, 0}, l};
  constexpr auto rule = schema_rule_of<T>();
  return prefix_result<T, Elem>{
      detail::read_one<T>(r, rule, default_alloc, default_alloc),
      (r.align_to_byte(), r.src.rest()),
  };
}

template <class T, std::ranges::contiguous_range R, allocator_arg_like Alloc>
  requires std::ranges::sized_range<R>
[[nodiscard]] constexpr auto read_prefix(R &&rng, const Alloc &alloc, limits l = {}) {
  using Elem = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  static_assert(std::same_as<Elem, std::byte> || std::same_as<Elem, char> || std::same_as<Elem, std::uint8_t>,
                "bolt::read_prefix range element type must be std::byte, char, or std::uint8_t");
  const std::span<const Elem> sp(std::ranges::data(rng), std::ranges::size(rng));
  const auto &root_sa = detail::select_self_alloc(alloc);
  using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
  bit_reader<span_source<Elem>, RootAlloc, true> r{span_source<Elem>{sp, 0}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  return prefix_result<T, Elem>{
      detail::read_one<T>(r, rule, alloc, alloc),
      (r.align_to_byte(), r.src.rest()),
  };
}

template <class T, byte_chunk_producer Producer>
[[nodiscard]] T read(Producer &&prod, limits l = {}) {
  bit_reader<chunk_source<std::remove_cvref_t<Producer>>, default_alloc_t, true> r{
      chunk_source<std::remove_cvref_t<Producer>>{std::forward<Producer>(prod)}, l};
  constexpr auto rule = schema_rule_of<T>();
  detail::finish_guard guard{r};
  return detail::read_one<T>(r, rule, default_alloc, default_alloc);
}

template <class T, byte_chunk_producer Producer, allocator_arg_like Alloc>
[[nodiscard]] T read(Producer &&prod, const Alloc &alloc, limits l = {}) {
  const auto &root_sa = detail::select_self_alloc(alloc);
  using RootAlloc = std::remove_cvref_t<decltype(root_sa)>;
  bit_reader<chunk_source<std::remove_cvref_t<Producer>>, RootAlloc, true> r{
      chunk_source<std::remove_cvref_t<Producer>>{std::forward<Producer>(prod)}, l, root_sa};
  constexpr auto rule = schema_rule_of<T>();
  detail::finish_guard guard{r};
  return detail::read_one<T>(r, rule, alloc, alloc);
}

} // namespace bolt

#undef BOLT_READ_VAL
#undef BOLT_READ_VOID
