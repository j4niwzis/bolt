// SPDX-License-Identifier: AGPL-3.0-only
// bolt.schema: declarative compile-time schema, bit-width/range/length wrappers,
// Option-C nested aggregate rules, recursive Seen<...> cycle breaking, and consteval schema_hash.
export module bolt.schema;

import std;
import splice;
import boost.pfr;
export import bolt.bits;

export namespace bolt {

// Empty type tag for ADL discovery: bolt_schema(bolt::type<T>), bolt_read(r, bolt::type<T>), bolt_hash(bolt::type<T>).
template <class T> struct type {};

template <std::size_t N>
struct fixed_string {
  char value[N]{};
  constexpr fixed_string(const char (&s)[N]) noexcept {
    for (std::size_t i = 0; i < N; ++i) value[i] = s[i];
  }
  [[nodiscard]] constexpr std::string_view view() const noexcept { return {value, N - 1u}; }
  [[nodiscard]] constexpr std::size_t size() const noexcept { return N - 1u; }
  constexpr char operator[](std::size_t i) const noexcept { return value[i]; }
};

// ---- Inline field wrappers ------------------------------------------------

template <unsigned Bits, class T = std::uint64_t>
  requires(Bits >= 1u && Bits <= 64u && (std::integral<T> || std::is_enum_v<T>))
struct bits {
  static constexpr unsigned width = Bits;
  using value_type = T;
  T value{};

  constexpr bits() = default;
  constexpr bits(T v) noexcept : value(v) {}
  constexpr operator T() const noexcept { return value; }
  friend constexpr bool operator==(const bits &, const bits &) = default;
};

template <class T>
using fixed = bits<sizeof(T) * 8u, T>;

template <auto Min, auto Max, class T = decltype(Min)>
  requires(Min <= Max && (std::integral<T> || std::is_enum_v<T>))
struct ranged {
  static constexpr T min_value = static_cast<T>(Min);
  static constexpr T max_value = static_cast<T>(Max);
  static constexpr std::uint64_t span = []() consteval {
    if constexpr (std::is_enum_v<T>) {
      using U = std::underlying_type_t<T>;
      return static_cast<std::uint64_t>(static_cast<U>(max_value)) -
             static_cast<std::uint64_t>(static_cast<U>(min_value));
    } else if constexpr (std::signed_integral<T>) {
      return static_cast<std::uint64_t>(static_cast<std::int64_t>(max_value) -
                                        static_cast<std::int64_t>(min_value));
    } else {
      return static_cast<std::uint64_t>(max_value - min_value);
    }
  }();
  static constexpr unsigned width = span == 0u ? 0u : static_cast<unsigned>(std::bit_width(span));
  using value_type = T;
  T value = min_value;

  constexpr ranged() = default;
  constexpr ranged(T v) noexcept : value(v) {}
  constexpr operator T() const noexcept { return value; }
  friend constexpr bool operator==(const ranged &, const ranged &) = default;
};

template <std::size_t MaxLen, class T>
struct bounded {
  static constexpr std::size_t max_len = MaxLen;
  using value_type = T;
  T value{};

  constexpr bounded() = default;
  constexpr bounded(T v) : value(std::move(v)) {}
  constexpr operator const T &() const & noexcept { return value; }
  constexpr operator T &() & noexcept { return value; }
  friend constexpr bool operator==(const bounded &, const bounded &) = default;
};

// Always-present heap box (0 presence bits) for recursive structs and variant alternatives.
template <class T>
class box {
public:
  using value_type = T;
  std::unique_ptr<T> ptr;

  constexpr box() requires std::default_initializable<T> : ptr(std::make_unique<T>()) {}
  constexpr explicit box(std::unique_ptr<T> p) noexcept : ptr(std::move(p)) {}
  constexpr box(T v) requires std::move_constructible<T> : ptr(std::make_unique<T>(std::move(v))) {}
  constexpr box(const box &other) requires std::copy_constructible<T>
      : ptr(other.ptr ? std::make_unique<T>(*other.ptr) : nullptr) {}
  constexpr box(box &&) noexcept = default;
  constexpr box &operator=(const box &other) requires std::copy_constructible<T> {
    if (this != &other) ptr = other.ptr ? std::make_unique<T>(*other.ptr) : nullptr;
    return *this;
  }
  constexpr box &operator=(box &&) noexcept = default;

  constexpr T &operator*() & noexcept { return *ptr; }
  constexpr const T &operator*() const & noexcept { return *ptr; }
  constexpr T *operator->() noexcept { return ptr.get(); }
  constexpr const T *operator->() const noexcept { return ptr.get(); }

  friend constexpr bool operator==(const box &a, const box &b) {
    if (!a.ptr && !b.ptr) return true;
    if (!a.ptr || !b.ptr) return false;
    return *a.ptr == *b.ptr;
  }
};

// ---- Type traits & concepts (std::variant + spl::variant + wrappers) ------

template <class T> struct is_bits : std::false_type {};
template <unsigned N, class T> struct is_bits<bits<N, T>> : std::true_type {};
template <class T> inline constexpr bool is_bits_v = is_bits<std::remove_cvref_t<T>>::value;

template <class T> struct is_ranged : std::false_type {};
template <auto Mn, auto Mx, class T> struct is_ranged<ranged<Mn, Mx, T>> : std::true_type {};
template <class T> inline constexpr bool is_ranged_v = is_ranged<std::remove_cvref_t<T>>::value;

template <class T> struct is_bounded : std::false_type {};
template <std::size_t M, class T> struct is_bounded<bounded<M, T>> : std::true_type {};
template <class T> inline constexpr bool is_bounded_v = is_bounded<std::remove_cvref_t<T>>::value;

template <class T> struct is_box : std::false_type {};
template <class T> struct is_box<box<T>> : std::true_type {};
template <class T> inline constexpr bool is_box_v = is_box<std::remove_cvref_t<T>>::value;

template <class T> struct is_optional : std::false_type {};
template <class T> struct is_optional<std::optional<T>> : std::true_type {};
template <class T> inline constexpr bool is_optional_v = is_optional<std::remove_cvref_t<T>>::value;

template <class T> struct is_unique_ptr : std::false_type {};
template <class T> struct is_unique_ptr<std::unique_ptr<T>> : std::true_type {};
template <class T> inline constexpr bool is_unique_ptr_v = is_unique_ptr<std::remove_cvref_t<T>>::value;

template <class T> struct is_vector : std::false_type {};
template <class T, class A> struct is_vector<std::vector<T, A>> : std::true_type {};
template <class T> inline constexpr bool is_vector_v = is_vector<std::remove_cvref_t<T>>::value;

template <class T> struct is_std_array : std::false_type {};
template <class T, std::size_t N> struct is_std_array<std::array<T, N>> : std::true_type {};
template <class T> inline constexpr bool is_std_array_v = is_std_array<std::remove_cvref_t<T>>::value;

template <class T> struct is_byte_span : std::false_type {};
template <> struct is_byte_span<std::span<const std::byte>> : std::true_type {};
template <class T> inline constexpr bool is_byte_span_v = is_byte_span<std::remove_cvref_t<T>>::value;

template <class T> struct is_map : std::false_type {};
template <class K, class V, class C, class A> struct is_map<std::map<K, V, C, A>> : std::true_type {};
template <class T> inline constexpr bool is_map_v = is_map<std::remove_cvref_t<T>>::value;

// Tag bases for zero-copy O(log N) map views (defined in bolt.read) and indexed maps.
struct map_view_base {};
struct indexed_map_view_base {};

template <class T>
inline constexpr bool is_map_view_v = std::derived_from<std::remove_cvref_t<T>, map_view_base>;

template <class T>
inline constexpr bool is_indexed_map_view_v = std::derived_from<std::remove_cvref_t<T>, indexed_map_view_base>;

// Non-owning wrapper to serialize any std::map with a compact random-access offset table
// so receivers can decode it as bolt::indexed_map_view<K, V> with O(log N) zero-copy lookup.
template <class Map>
  requires is_map_v<Map>
struct indexed_map_ref {
  using map_type = std::remove_cvref_t<Map>;
  using key_type = typename map_type::key_type;
  using mapped_type = typename map_type::mapped_type;
  const map_type &map;
};

template <class Map>
  requires is_map_v<Map>
[[nodiscard]] constexpr indexed_map_ref<Map> indexed(const Map &m) noexcept {
  return indexed_map_ref<Map>{m};
}

// Owning wrapper for a map serialized with an offset table (can be decoded into indexed_map or indexed_map_view).
template <class K, class V, class Compare = std::less<K>, class Alloc = std::allocator<std::pair<const K, V>>>
struct indexed_map {
  using map_type = std::map<K, V, Compare, Alloc>;
  using key_type = K;
  using mapped_type = V;
  map_type value{};

  friend constexpr bool operator==(const indexed_map &, const indexed_map &) = default;
};

template <class T> struct is_indexed_map_ref : std::false_type {};
template <class M> struct is_indexed_map_ref<indexed_map_ref<M>> : std::true_type {};
template <class T> inline constexpr bool is_indexed_map_ref_v = is_indexed_map_ref<std::remove_cvref_t<T>>::value;

template <class T> struct is_indexed_map : std::false_type {};
template <class K, class V, class C, class A> struct is_indexed_map<indexed_map<K, V, C, A>> : std::true_type {};
template <class T> inline constexpr bool is_indexed_map_v = is_indexed_map<std::remove_cvref_t<T>>::value;

template <class T> struct is_variant : std::false_type {};
template <class... Ts> struct is_variant<std::variant<Ts...>> : std::true_type {};
template <class... Ts> struct is_variant<spl::variant<Ts...>> : std::true_type {};
template <class T> inline constexpr bool is_variant_v = is_variant<std::remove_cvref_t<T>>::value;

template <class V> struct variant_traits;
template <class... Ts> struct variant_traits<std::variant<Ts...>> {
  static constexpr std::size_t size = sizeof...(Ts);
  static constexpr unsigned tag_bits = size <= 1u ? 0u : static_cast<unsigned>(std::bit_width(size - 1u));
  template <std::size_t I> using alt_t = std::variant_alternative_t<I, std::variant<Ts...>>;
  template <std::size_t I> static constexpr const auto &get(const std::variant<Ts...> &v) { return std::get<I>(v); }
  template <std::size_t I, class... Args> static constexpr auto &emplace(std::variant<Ts...> &v, Args &&...args) {
    return v.template emplace<I>(std::forward<Args>(args)...);
  }
};
template <class... Ts> struct variant_traits<spl::variant<Ts...>> {
  static constexpr std::size_t size = sizeof...(Ts);
  static constexpr unsigned tag_bits = size <= 1u ? 0u : static_cast<unsigned>(std::bit_width(size - 1u));
  template <std::size_t I> using alt_t = spl::variant_alternative_t<I, spl::variant<Ts...>>;
  template <std::size_t I> static constexpr const auto &get(const spl::variant<Ts...> &v) { return spl::get<I>(v); }
  template <std::size_t I, class... Args> static constexpr auto &emplace(spl::variant<Ts...> &v, Args &&...args) {
    return v.template emplace<I>(std::forward<Args>(args)...);
  }
};

template <class T> struct is_char_string : std::false_type {};
template <class A> struct is_char_string<std::basic_string<char, std::char_traits<char>, A>> : std::true_type {};
template <class T> inline constexpr bool is_char_string_v = is_char_string<std::remove_cvref_t<T>>::value;

template <class T> struct is_byte_vector : std::false_type {};
template <class A> struct is_byte_vector<std::vector<std::byte, A>> : std::true_type {};
template <class T> inline constexpr bool is_byte_vector_v = is_byte_vector<std::remove_cvref_t<T>>::value;

template <class T>
concept string_like = is_char_string_v<T> || std::same_as<std::remove_cvref_t<T>, std::string_view>;

template <class T>
concept raw_bytes_like = is_byte_vector_v<T> || std::same_as<std::remove_cvref_t<T>, std::span<const std::byte>>;

// ---- Extension Points -----------------------------------------------------
// 1. Primary trait for third-party / std:: types (supports partial specialization!).
//    Specializations provide:
//      static constexpr void write(auto& w, const T& v[, const rule_type& rule]);
//      static constexpr std::expected<T, error> read(auto& r[, const rule_type& rule]);
//      static consteval std::uint64_t hash([const rule_type& rule]);   // optional
//      using rule_type = ...;                                          // optional (defaults to unit_rule)
template <class T, class Enable = void>
struct codec {};

template <class T>
concept has_codec_trait = requires(
    bit_writer<counting_sink> &w,
    const T &v,
    bit_reader<span_source<std::byte>, default_alloc_t, false> &r,
    bit_reader<span_source<std::byte>, default_alloc_t, true> &tr) {
  requires(requires { codec<std::remove_cvref_t<T>>::write(w, v); codec<std::remove_cvref_t<T>>::read(r); } ||
           requires { codec<std::remove_cvref_t<T>>::write(w, v); codec<std::remove_cvref_t<T>>::read(tr); } ||
           requires(const typename codec<std::remove_cvref_t<T>>::rule_type &rule) {
             codec<std::remove_cvref_t<T>>::write(w, v, rule);
             codec<std::remove_cvref_t<T>>::read(r, rule);
           } ||
           requires(const typename codec<std::remove_cvref_t<T>>::rule_type &rule) {
             codec<std::remove_cvref_t<T>>::write(w, v, rule);
             codec<std::remove_cvref_t<T>>::read(tr, rule);
           });
};

// 2. Proxy mapping via ADL: bolt_as(bolt::type<T>) -> struct with .to_wire(const T&) and .from_wire(WireT)
template <class ToWire, class FromWire>
struct proxy {
  ToWire to_wire;
  FromWire from_wire;
};
template <class ToWire, class FromWire>
proxy(ToWire, FromWire) -> proxy<ToWire, FromWire>;

template <class T>
concept has_adl_proxy = requires(const std::remove_cvref_t<T> &v) {
  bolt_as(type<std::remove_cvref_t<T>>{}).to_wire(v);
};

// 3. Custom ADL codec hooks (2-arg or 3-arg rule-aware)
template <class T>
concept has_adl_codec = requires(
    bit_writer<counting_sink> &w,
    const T &v,
    bit_reader<span_source<std::byte>, default_alloc_t, false> &r,
    bit_reader<span_source<std::byte>, default_alloc_t, true> &tr) {
  bolt_write(w, v);
  requires(requires { bolt_read(r, type<T>{}); } || requires { bolt_read(tr, type<T>{}); });
};

template <class T>
concept has_adl_hash = requires {
  { bolt_hash(type<T>{}) } -> std::convertible_to<std::uint64_t>;
};

template <class T>
concept has_custom_codec = has_codec_trait<T> || has_adl_proxy<T> || has_adl_codec<T>;

template <class T>
concept plain_aggregate = std::is_aggregate_v<std::remove_cvref_t<T>> &&
                          !std::is_array_v<std::remove_cvref_t<T>> &&
                          !is_std_array_v<T> &&
                          !is_bits_v<T> && !is_ranged_v<T> && !is_bounded_v<T> && !is_box_v<T> &&
                          !is_optional_v<T> && !is_unique_ptr_v<T> && !is_vector_v<T> &&
                          !is_map_v<T> && !is_map_view_v<T> && !is_indexed_map_view_v<T> &&
                          !is_indexed_map_ref_v<T> && !is_indexed_map_v<T> &&
                          !is_variant_v<T> && !string_like<T> && !raw_bytes_like<T> &&
                          !has_custom_codec<T>;

// ---- C++26 structured binding packs for aggregates (including bitfields!) --

namespace detail {

template <class T>
constexpr auto arity_probe(const T &x) noexcept {
  const auto &[...fs] = x;
  return std::integral_constant<std::size_t, sizeof...(fs)>{};
}

template <class T>
consteval std::size_t aggregate_arity() {
  if constexpr (std::is_empty_v<T>) {
    return 0u;
  } else {
    return decltype(arity_probe(std::declval<const T &>()))::value;
  }
}

template <std::size_t I, class T>
constexpr decltype(auto) field_at(T &&v) noexcept {
  auto &&[...fs] = v;
  return (fs...[I]);
}

template <std::size_t I, class T>
using field_value_t = std::remove_cvref_t<decltype(field_at<I>(std::declval<T &>()))>;

template <class... Seen> struct seen_list {};

template <class Target, class List> struct seen_index;
template <class Target> struct seen_index<Target, seen_list<>> {
  static constexpr bool found = false;
  static constexpr std::size_t value = 0;
};
template <class Target, class Head, class... Tail>
struct seen_index<Target, seen_list<Head, Tail...>> {
  static constexpr bool found = std::same_as<Target, Head> || seen_index<Target, seen_list<Tail...>>::found;
  static constexpr std::size_t value = std::same_as<Target, Head> ? 0u : (1u + seen_index<Target, seen_list<Tail...>>::value);
};

template <class Target, class List> struct push_seen;
template <class Target, class... Ts> struct push_seen<Target, seen_list<Ts...>> {
  using type = seen_list<Target, Ts...>;
};

} // namespace detail

// ---- Typed per-field rules (IDE autocomplete adapts to exact field type!) --

struct unit_rule {
  friend constexpr bool operator==(const unit_rule &, const unit_rule &) = default;
};

struct recursive_rule {
  std::optional<std::size_t> max_depth{};
  friend constexpr bool operator==(const recursive_rule &, const recursive_rule &) = default;
};

struct int_rule {
  std::optional<unsigned> bits{};
  std::optional<std::int64_t> min{};
  std::optional<std::int64_t> max{};
  friend constexpr bool operator==(const int_rule &, const int_rule &) = default;
};

struct uint_rule {
  std::optional<unsigned> bits{};
  std::optional<std::uint64_t> min{};
  std::optional<std::uint64_t> max{};
  friend constexpr bool operator==(const uint_rule &, const uint_rule &) = default;
};

struct float_rule {
  std::optional<double> min{};
  std::optional<double> max{};
  std::optional<bool> finite{};
  friend constexpr bool operator==(const float_rule &, const float_rule &) = default;
};

struct string_rule {
  std::optional<std::size_t> max_len{};
  std::optional<bool> utf8{};
  friend constexpr bool operator==(const string_rule &, const string_rule &) = default;
};

struct bytes_rule {
  std::optional<std::size_t> max_len{};
  friend constexpr bool operator==(const bytes_rule &, const bytes_rule &) = default;
};

template <class ElemRule>
struct seq_rule {
  std::optional<std::size_t> max_len{};
  ElemRule each{};
  friend constexpr bool operator==(const seq_rule &, const seq_rule &) = default;
};

template <class InnerRule>
struct opt_rule {
  InnerRule each{};
  friend constexpr bool operator==(const opt_rule &, const opt_rule &) = default;
};

template <class KeyRule, class ValRule>
struct map_rule {
  std::optional<std::size_t> max_len{};
  KeyRule key{};
  ValRule value{};
  friend constexpr bool operator==(const map_rule &, const map_rule &) = default;
};

// Positional aggregate struct_rule<Rs...>: true C++ aggregate for 0..12 fields so
// nested `{ {.bits = 32}, {.min = 0, .max = 16} }` works cleanly with clangd hints!
template <class... Rs>
struct struct_rule {
  std::tuple<Rs...> fields{};
  template <std::size_t I> constexpr auto &get() & noexcept { return std::get<I>(fields); }
  template <std::size_t I> constexpr const auto &get() const & noexcept { return std::get<I>(fields); }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};

template <> struct struct_rule<> {
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0> struct struct_rule<R0> {
  R0 f0{};
  template <std::size_t I> constexpr auto &get() & noexcept { static_assert(I == 0); return f0; }
  template <std::size_t I> constexpr const auto &get() const & noexcept { static_assert(I == 0); return f0; }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0, class R1> struct struct_rule<R0, R1> {
  R0 f0{}; R1 f1{};
  template <std::size_t I> constexpr auto &get() & noexcept { if constexpr (I == 0) return f0; else return f1; }
  template <std::size_t I> constexpr const auto &get() const & noexcept { if constexpr (I == 0) return f0; else return f1; }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0, class R1, class R2> struct struct_rule<R0, R1, R2> {
  R0 f0{}; R1 f1{}; R2 f2{};
  template <std::size_t I> constexpr auto &get() & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1; else return f2;
  }
  template <std::size_t I> constexpr const auto &get() const & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1; else return f2;
  }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0, class R1, class R2, class R3> struct struct_rule<R0, R1, R2, R3> {
  R0 f0{}; R1 f1{}; R2 f2{}; R3 f3{};
  template <std::size_t I> constexpr auto &get() & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else return f3;
  }
  template <std::size_t I> constexpr const auto &get() const & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else return f3;
  }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0, class R1, class R2, class R3, class R4> struct struct_rule<R0, R1, R2, R3, R4> {
  R0 f0{}; R1 f1{}; R2 f2{}; R3 f3{}; R4 f4{};
  template <std::size_t I> constexpr auto &get() & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3; else return f4;
  }
  template <std::size_t I> constexpr const auto &get() const & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3; else return f4;
  }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0, class R1, class R2, class R3, class R4, class R5> struct struct_rule<R0, R1, R2, R3, R4, R5> {
  R0 f0{}; R1 f1{}; R2 f2{}; R3 f3{}; R4 f4{}; R5 f5{};
  template <std::size_t I> constexpr auto &get() & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3;
    else if constexpr (I == 4) return f4; else return f5;
  }
  template <std::size_t I> constexpr const auto &get() const & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3;
    else if constexpr (I == 4) return f4; else return f5;
  }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0, class R1, class R2, class R3, class R4, class R5, class R6>
struct struct_rule<R0, R1, R2, R3, R4, R5, R6> {
  R0 f0{}; R1 f1{}; R2 f2{}; R3 f3{}; R4 f4{}; R5 f5{}; R6 f6{};
  template <std::size_t I> constexpr auto &get() & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3;
    else if constexpr (I == 4) return f4; else if constexpr (I == 5) return f5; else return f6;
  }
  template <std::size_t I> constexpr const auto &get() const & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3;
    else if constexpr (I == 4) return f4; else if constexpr (I == 5) return f5; else return f6;
  }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};
template <class R0, class R1, class R2, class R3, class R4, class R5, class R6, class R7>
struct struct_rule<R0, R1, R2, R3, R4, R5, R6, R7> {
  R0 f0{}; R1 f1{}; R2 f2{}; R3 f3{}; R4 f4{}; R5 f5{}; R6 f6{}; R7 f7{};
  template <std::size_t I> constexpr auto &get() & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3;
    else if constexpr (I == 4) return f4; else if constexpr (I == 5) return f5;
    else if constexpr (I == 6) return f6; else return f7;
  }
  template <std::size_t I> constexpr const auto &get() const & noexcept {
    if constexpr (I == 0) return f0; else if constexpr (I == 1) return f1;
    else if constexpr (I == 2) return f2; else if constexpr (I == 3) return f3;
    else if constexpr (I == 4) return f4; else if constexpr (I == 5) return f5;
    else if constexpr (I == 6) return f6; else return f7;
  }
  friend constexpr bool operator==(const struct_rule &, const struct_rule &) = default;
};

// Rule-type synthesis with Seen<...> cycle breaker for recursive structs!
namespace detail {

template <class T, class Seen = seen_list<>>
struct rule_type;

template <class T, class Seen, class Seq>
struct aggregate_rule_helper;

template <class T, class Seen, std::size_t... Is>
struct aggregate_rule_helper<T, Seen, std::index_sequence<Is...>> {
  using next_seen = typename push_seen<T, Seen>::type;
  using type = struct_rule<typename rule_type<field_value_t<Is, T>, next_seen>::type...>;
};

template <class V, class Seen, class Seq>
struct variant_rule_helper;

template <class V, class Seen, std::size_t... Is>
struct variant_rule_helper<V, Seen, std::index_sequence<Is...>> {
  using next_seen = typename push_seen<V, Seen>::type;
  using type = struct_rule<typename rule_type<typename variant_traits<V>::template alt_t<Is>, next_seen>::type...>;
};

template <class RawT, class Seen>
struct rule_type {
  using T = std::remove_cvref_t<RawT>;
  static consteval auto compute() {
    if constexpr (seen_index<T, Seen>::found) {
      return recursive_rule{};
    } else if constexpr (has_codec_trait<T>) {
      if constexpr (requires { typename codec<T>::rule_type; }) return typename codec<T>::rule_type{};
      else return unit_rule{};
    } else if constexpr (has_adl_proxy<T>) {
      using WireT = std::remove_cvref_t<decltype(bolt_as(::bolt::type<T>{}).to_wire(std::declval<const T &>()))>;
      return typename rule_type<WireT, typename push_seen<T, Seen>::type>::type{};
    } else if constexpr (std::same_as<T, bool> || std::same_as<T, std::byte> || is_bits_v<T> || is_ranged_v<T> || has_adl_codec<T>) {
      return unit_rule{};
    } else if constexpr (is_bounded_v<T>) {
      return typename rule_type<typename T::value_type, Seen>::type{};
    } else if constexpr (std::signed_integral<T>) {
      return int_rule{};
    } else if constexpr (std::unsigned_integral<T>) {
      return uint_rule{};
    } else if constexpr (std::is_enum_v<T>) {
      using U = std::underlying_type_t<T>;
      if constexpr (std::signed_integral<U>) return int_rule{};
      else return uint_rule{};
    } else if constexpr (std::floating_point<T>) {
      return float_rule{};
    } else if constexpr (string_like<T>) {
      return string_rule{};
    } else if constexpr (raw_bytes_like<T>) {
      return bytes_rule{};
    } else if constexpr (is_vector_v<T>) {
      using Elem = typename T::value_type;
      return seq_rule<typename rule_type<Elem, Seen>::type>{};
    } else if constexpr (is_std_array_v<T>) {
      using Elem = typename T::value_type;
      return opt_rule<typename rule_type<Elem, Seen>::type>{};
    } else if constexpr (is_optional_v<T>) {
      using Inner = typename T::value_type;
      return opt_rule<typename rule_type<Inner, Seen>::type>{};
    } else if constexpr (is_unique_ptr_v<T>) {
      using Inner = typename T::element_type;
      return opt_rule<typename rule_type<Inner, Seen>::type>{};
    } else if constexpr (is_box_v<T>) {
      using Inner = typename T::value_type;
      return opt_rule<typename rule_type<Inner, Seen>::type>{};
    } else if constexpr (is_map_v<T> || is_map_view_v<T> || is_indexed_map_view_v<T> ||
                         is_indexed_map_ref_v<T> || is_indexed_map_v<T>) {
      return map_rule<typename rule_type<typename T::key_type, Seen>::type,
                      typename rule_type<typename T::mapped_type, Seen>::type>{};
    } else if constexpr (is_variant_v<T>) {
      return typename variant_rule_helper<T, Seen, std::make_index_sequence<variant_traits<T>::size>>::type{};
    } else if constexpr (plain_aggregate<T>) {
      return typename aggregate_rule_helper<T, Seen, std::make_index_sequence<aggregate_arity<T>()>>::type{};
    } else {
      return unit_rule{};
    }
  }
  using type = decltype(compute());
};

// Compile-time validation of a rule against its target type
template <class T, class Rule>
consteval void validate_rule(const Rule &r) {
  using U = std::remove_cvref_t<T>;
  if constexpr (std::same_as<Rule, int_rule>) {
    if (r.bits) {
      constexpr unsigned max_b = sizeof(U) * 8u;
      const unsigned b = *r.bits;
      if (b < 1u || b > max_b) throw "bolt: bit width out of range for signed integer";
    }
    if (r.min && r.max && *r.min > *r.max) throw "bolt: min > max";
  } else if constexpr (std::same_as<Rule, uint_rule>) {
    if (r.bits) {
      constexpr unsigned max_b = sizeof(U) * 8u;
      const unsigned b = *r.bits;
      if (b < 1u || b > max_b) throw "bolt: bit width out of range for unsigned integer";
    }
    if (r.min && r.max && *r.min > *r.max) throw "bolt: min > max";
  } else if constexpr (std::same_as<Rule, float_rule>) {
    if (r.min && r.max && *r.min > *r.max) throw "bolt: float min > max";
  }
}

template <class T, fixed_string Name>
consteval std::size_t find_member_index() {
  constexpr auto names = boost::pfr::names_as_array<T>();
  constexpr std::string_view target = Name.view();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (names[i] == target) return i;
  }
  throw "bolt: field name not found in struct";
}

// Helper for dot-path lookup ("border.colour") with automatic optional/unique_ptr/box unwrap!
template <fixed_string Path>
consteval std::size_t first_dot() {
  constexpr auto v = Path.view();
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (v[i] == '.') return i;
  }
  return v.size();
}

template <fixed_string Path, std::size_t Start, std::size_t Len>
consteval auto slice_fixed_string() {
  char buf[Len + 1]{};
  for (std::size_t i = 0; i < Len; ++i) buf[i] = Path.value[Start + i];
  buf[Len] = '\0';
  return fixed_string<Len + 1>(buf);
}

} // namespace detail

template <class T>
using rule_for = typename detail::rule_type<T>::type;

// ---- Declarative schema<T> builder ----------------------------------------

template <class T>
struct schema {
  using value_type = T;
  using rule_type = rule_for<T>;
  rule_type rules{};

  // Configure by field index (works on plain aggregates AND native C++ bitfield structs!)
  template <std::size_t I>
  [[nodiscard]] consteval schema field(const typename detail::rule_type<detail::field_value_t<I, T>, detail::seen_list<T>>::type &r) const {
    using F = detail::field_value_t<I, T>;
    detail::validate_rule<F>(r);
    schema out = *this;
    out.rules.template get<I>() = r;
    return out;
  }

  // Configure by field name or dot path ("background", "border", "border.colour")!
  template <fixed_string Path, class Arg>
  [[nodiscard]] consteval schema field(const Arg &arg) const {
    schema out = *this;
    apply_path<Path>(out.rules, arg);
    return out;
  }

  // Dedicated typed overload for single field name so `{.bits = 32}` / Option-C nested `{ {...}, {...} }`
  // gets direct IDE autocomplete without needing explicit type names!
  template <fixed_string Name>
    requires(detail::first_dot<Name>() == Name.size())
  [[nodiscard]] consteval schema field(
      const typename detail::rule_type<
          detail::field_value_t<detail::find_member_index<T, Name>(), T>,
          detail::seen_list<T>>::type &r) const {
    constexpr std::size_t idx = detail::find_member_index<T, Name>();
    using F = detail::field_value_t<idx, T>;
    detail::validate_rule<F>(r);
    schema out = *this;
    out.rules.template get<idx>() = r;
    return out;
  }

  // Dedicated typed overload when target field is optional<Sub> / unique_ptr<Sub> / box<Sub>
  // so `.field<"border">({ {.bits = 32}, {.min = 0, .max = 16} })` unwraps automatically!
  template <fixed_string Name>
    requires(detail::first_dot<Name>() == Name.size() &&
             (is_optional_v<detail::field_value_t<detail::find_member_index<T, Name>(), T>> ||
              is_unique_ptr_v<detail::field_value_t<detail::find_member_index<T, Name>(), T>> ||
              is_box_v<detail::field_value_t<detail::find_member_index<T, Name>(), T>>))
  [[nodiscard]] consteval schema field(
      const decltype(std::declval<typename detail::rule_type<
          detail::field_value_t<detail::find_member_index<T, Name>(), T>,
          detail::seen_list<T>>::type>().each) &inner_r) const {
    constexpr std::size_t idx = detail::find_member_index<T, Name>();
    schema out = *this;
    out.rules.template get<idx>().each = inner_r;
    return out;
  }

  // Dedicated typed overload for dot-paths ("border.colour") -> resolves leaf type so `{.bits = 32}` autocompletes!
  template <fixed_string Path>
    requires(detail::first_dot<Path>() < Path.size())
  [[nodiscard]] consteval schema field(const auto &r) const {
    schema out = *this;
    apply_path<Path>(out.rules, r);
    return out;
  }

private:
  template <fixed_string Path, class CurT = T, class CurRule, class Arg>
  static consteval void apply_path(CurRule &cur_rule, const Arg &arg) {
    if constexpr (is_optional_v<CurT>) {
      apply_path<Path, typename CurT::value_type>(cur_rule.each, arg);
    } else if constexpr (is_unique_ptr_v<CurT>) {
      apply_path<Path, typename CurT::element_type>(cur_rule.each, arg);
    } else if constexpr (is_box_v<CurT>) {
      apply_path<Path, typename CurT::value_type>(cur_rule.each, arg);
    } else {
      constexpr std::size_t dot = detail::first_dot<Path>();
      if constexpr (dot == Path.size()) {
        constexpr std::size_t idx = detail::find_member_index<CurT, Path>();
        using F = detail::field_value_t<idx, CurT>;
        auto &slot = cur_rule.template get<idx>();
        if constexpr (std::invocable<Arg, schema<F>>) {
          slot = arg(schema<F>{slot}).rules;
        } else if constexpr (is_optional_v<F> && std::invocable<Arg, schema<typename F::value_type>>) {
          slot.each = arg(schema<typename F::value_type>{slot.each}).rules;
        } else if constexpr (std::assignable_from<decltype(slot), Arg>) {
          detail::validate_rule<F>(arg);
          slot = arg;
        } else if constexpr (is_optional_v<F> || is_unique_ptr_v<F> || is_box_v<F>) {
          slot.each = arg;
        } else {
          static_assert(false, "bolt: incompatible rule type for field");
        }
      } else {
        constexpr auto head = detail::slice_fixed_string<Path, 0, dot>();
        constexpr auto tail = detail::slice_fixed_string<Path, dot + 1, Path.size() - dot - 1>();
        constexpr std::size_t idx = detail::find_member_index<CurT, head>();
        using F = detail::field_value_t<idx, CurT>;
        apply_path<tail, F>(cur_rule.template get<idx>(), arg);
      }
    }
  }
};

// ---- ADL schema resolution ------------------------------------------------

template <class T>
concept has_adl_schema = requires { bolt_schema(type<std::remove_cvref_t<T>>{}); };

template <class T>
consteval auto schema_rule_of() {
  using U = std::remove_cvref_t<T>;
  if constexpr (has_adl_schema<U>) {
    constexpr auto s = bolt_schema(type<U>{});
    if constexpr (requires { s.rules; }) return s.rules;
    else return s;
  } else {
    return rule_for<U>{};
  }
}

// ---- Consteval 64-bit structural schema_hash<T>() with De Bruijn cycles ---

namespace detail {

constexpr std::uint64_t fnv_mix(std::uint64_t h, std::uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) {
    h ^= (v & 0xFFu);
    h *= 1099511628211ull;
    v >>= 8u;
  }
  return h;
}

template <class Rule>
consteval std::uint64_t hash_leaf_rule(std::uint64_t h, const Rule &r) {
  if constexpr (std::same_as<Rule, int_rule>) {
    h = fnv_mix(h, r.bits.value_or(0u));
    h = fnv_mix(h, r.min ? 1u : 0u);
    if (r.min) h = fnv_mix(h, static_cast<std::uint64_t>(*r.min));
    h = fnv_mix(h, r.max ? 1u : 0u);
    if (r.max) h = fnv_mix(h, static_cast<std::uint64_t>(*r.max));
  } else if constexpr (std::same_as<Rule, uint_rule>) {
    h = fnv_mix(h, r.bits.value_or(0u));
    h = fnv_mix(h, r.min ? 1u : 0u);
    if (r.min) h = fnv_mix(h, *r.min);
    h = fnv_mix(h, r.max ? 1u : 0u);
    if (r.max) h = fnv_mix(h, *r.max);
  } else if constexpr (std::same_as<Rule, float_rule>) {
    h = fnv_mix(h, r.finite.value_or(true) ? 1u : 0u);
    if (r.min) h = fnv_mix(h, std::bit_cast<std::uint64_t>(*r.min));
    if (r.max) h = fnv_mix(h, std::bit_cast<std::uint64_t>(*r.max));
  } else if constexpr (std::same_as<Rule, string_rule>) {
    h = fnv_mix(h, r.max_len.value_or(0u));
    h = fnv_mix(h, r.utf8.value_or(true) ? 1u : 0u);
  } else if constexpr (std::same_as<Rule, bytes_rule>) {
    h = fnv_mix(h, r.max_len.value_or(0u));
  } else if constexpr (std::same_as<Rule, recursive_rule>) {
    h = fnv_mix(h, r.max_depth.value_or(0u));
  }
  return h;
}

template <class RawT, class Seen, class Rule>
consteval std::uint64_t schema_hash_impl(std::uint64_t h, const Rule &rule) {
  using T = std::remove_cvref_t<RawT>;
  if constexpr (seen_index<T, Seen>::found) {
    h = fnv_mix(h, 0xBAD00001ull); // De Bruijn back-reference tag
    h = fnv_mix(h, seen_index<T, Seen>::value);
    return hash_leaf_rule(h, rule);
  } else if constexpr (has_codec_trait<T>) {
    h = fnv_mix(h, 0xC0DE0002ull);
    if constexpr (requires { codec<T>::hash(rule); }) return fnv_mix(h, codec<T>::hash(rule));
    else if constexpr (requires { codec<T>::hash(); }) return fnv_mix(h, codec<T>::hash());
    else return fnv_mix(h, sizeof(T));
  } else if constexpr (has_adl_proxy<T>) {
    using WireT = std::remove_cvref_t<decltype(bolt_as(type<T>{}).to_wire(std::declval<const T &>()))>;
    h = fnv_mix(h, 0xC0DE0003ull);
    return schema_hash_impl<WireT, typename push_seen<T, Seen>::type>(h, rule);
  } else if constexpr (has_adl_hash<T>) {
    h = fnv_mix(h, 0xC0DE0001ull);
    return fnv_mix(h, static_cast<std::uint64_t>(bolt_hash(type<T>{})));
  } else if constexpr (std::same_as<T, bool>) {
    return fnv_mix(h, 0x01u);
  } else if constexpr (std::same_as<T, std::byte>) {
    return fnv_mix(h, 0x02u);
  } else if constexpr (is_bits_v<T>) {
    h = fnv_mix(h, 0x03u);
    h = fnv_mix(h, T::width);
    return fnv_mix(h, std::signed_integral<typename T::value_type> ? 1u : 0u);
  } else if constexpr (is_ranged_v<T>) {
    h = fnv_mix(h, 0x04u);
    h = fnv_mix(h, T::width);
    return fnv_mix(h, T::span);
  } else if constexpr (is_bounded_v<T>) {
    h = fnv_mix(h, 0x05u);
    h = fnv_mix(h, T::max_len);
    return schema_hash_impl<typename T::value_type, Seen>(h, rule);
  } else if constexpr (std::integral<T> || std::is_enum_v<T>) {
    h = fnv_mix(h, std::signed_integral<T> ? 0x10u : 0x11u);
    h = fnv_mix(h, sizeof(T));
    return hash_leaf_rule(h, rule);
  } else if constexpr (std::floating_point<T>) {
    h = fnv_mix(h, 0x12u);
    h = fnv_mix(h, sizeof(T));
    return hash_leaf_rule(h, rule);
  } else if constexpr (string_like<T>) {
    h = fnv_mix(h, 0x20u);
    return hash_leaf_rule(h, rule);
  } else if constexpr (raw_bytes_like<T>) {
    h = fnv_mix(h, 0x21u);
    return hash_leaf_rule(h, rule);
  } else if constexpr (is_vector_v<T>) {
    h = fnv_mix(h, 0x30u);
    h = fnv_mix(h, rule.max_len.value_or(0u));
    return schema_hash_impl<typename T::value_type, Seen>(h, rule.each);
  } else if constexpr (is_std_array_v<T>) {
    h = fnv_mix(h, 0x31u);
    h = fnv_mix(h, std::tuple_size_v<T>);
    return schema_hash_impl<typename T::value_type, Seen>(h, rule.each);
  } else if constexpr (is_optional_v<T>) {
    h = fnv_mix(h, 0x32u);
    return schema_hash_impl<typename T::value_type, Seen>(h, rule.each);
  } else if constexpr (is_unique_ptr_v<T>) {
    h = fnv_mix(h, 0x32u);
    return schema_hash_impl<typename T::element_type, Seen>(h, rule.each);
  } else if constexpr (is_box_v<T>) {
    h = fnv_mix(h, 0x33u);
    return schema_hash_impl<typename T::value_type, Seen>(h, rule.each);
  } else if constexpr (is_map_v<T> || is_map_view_v<T>) {
    h = fnv_mix(h, 0x34u);
    h = fnv_mix(h, rule.max_len.value_or(0u));
    h = schema_hash_impl<typename T::key_type, Seen>(h, rule.key);
    return schema_hash_impl<typename T::mapped_type, Seen>(h, rule.value);
  } else if constexpr (is_indexed_map_v<T> || is_indexed_map_ref_v<T> || is_indexed_map_view_v<T>) {
    h = fnv_mix(h, 0x35u);
    h = fnv_mix(h, rule.max_len.value_or(0u));
    h = schema_hash_impl<typename T::key_type, Seen>(h, rule.key);
    return schema_hash_impl<typename T::mapped_type, Seen>(h, rule.value);
  } else if constexpr (is_variant_v<T>) {
    using NextSeen = typename push_seen<T, Seen>::type;
    constexpr std::size_t n = variant_traits<T>::size;
    h = fnv_mix(h, 0x40u);
    h = fnv_mix(h, n);
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      ((h = schema_hash_impl<typename variant_traits<T>::template alt_t<Is>, NextSeen>(h, rule.template get<Is>())), ...);
    }(std::make_index_sequence<n>{});
    return h;
  } else if constexpr (plain_aggregate<T>) {
    using NextSeen = typename push_seen<T, Seen>::type;
    constexpr std::size_t n = aggregate_arity<T>();
    h = fnv_mix(h, 0x50u);
    h = fnv_mix(h, n);
    if constexpr (n > 0u) {
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        ((h = schema_hash_impl<field_value_t<Is, T>, NextSeen>(h, rule.template get<Is>())), ...);
      }(std::make_index_sequence<n>{});
    }
    return h;
  } else {
    return fnv_mix(h, 0xFFu);
  }
}

} // namespace detail

template <class T>
[[nodiscard]] consteval std::uint64_t schema_hash() {
  constexpr auto r = schema_rule_of<T>();
  return detail::schema_hash_impl<T, detail::seen_list<>>(14695981039346656037ull, r);
}

// Compile-time fixed bit width of a type under a given rule (std::nullopt if variable-length).
template <class RawT, class Rule>
[[nodiscard]] constexpr std::optional<std::size_t> fixed_bit_width(const Rule &rule) {
  using T = std::remove_cvref_t<RawT>;
  if constexpr (std::same_as<Rule, recursive_rule>) {
    return std::nullopt;
  } else if constexpr (has_adl_proxy<T>) {
    constexpr auto p = bolt_as(type<T>{});
    using WireT = std::remove_cvref_t<decltype(p.to_wire(std::declval<const T &>()))>;
    return fixed_bit_width<WireT>(rule);
  } else if constexpr (has_codec_trait<T> || has_adl_codec<T>) {
    return std::nullopt;
  } else if constexpr (std::same_as<T, bool>) {
    return std::size_t{1u};
  } else if constexpr (std::same_as<T, std::byte>) {
    return std::size_t{8u};
  } else if constexpr (is_bits_v<T>) {
    return std::size_t{T::width};
  } else if constexpr (is_ranged_v<T>) {
    return std::size_t{T::width};
  } else if constexpr (std::is_enum_v<T>) {
    return fixed_bit_width<std::underlying_type_t<T>>(rule);
  } else if constexpr (std::integral<T>) {
    if (rule.bits) return static_cast<std::size_t>(*rule.bits);
    if constexpr (sizeof(T) == 1u) return std::size_t{8u};
    return std::nullopt;
  } else if constexpr (std::floating_point<T>) {
    return sizeof(T) * 8u;
  } else if constexpr (is_std_array_v<T>) {
    using Elem = typename T::value_type;
    auto ew = fixed_bit_width<Elem>(rule.each);
    if (!ew) return std::nullopt;
    return std::tuple_size_v<T> * (*ew);
  } else if constexpr (plain_aggregate<T>) {
    constexpr std::size_t n = detail::aggregate_arity<T>();
    if constexpr (n == 0u) {
      return std::size_t{0u};
    } else {
      std::size_t total = 0;
      bool ok = true;
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        (([&] {
          if (!ok) return;
          auto w = fixed_bit_width<detail::field_value_t<Is, T>>(rule.template get<Is>());
          if (!w) ok = false;
          else total += *w;
        }()), ...);
      }(std::make_index_sequence<n>{});
      return ok ? std::optional<std::size_t>{total} : std::nullopt;
    }
  } else {
    return std::nullopt;
  }
}

template <class T>
[[nodiscard]] consteval std::optional<std::size_t> fixed_bit_width() {
  constexpr auto r = schema_rule_of<T>();
  return fixed_bit_width<T>(r);
}

// ---- Per-field / per-container / per-variant runtime allocator plans ------

struct unset_alloc_t {};

// Tag meaning "re-apply the enclosing field_alloc_plan recursively" (for recursive structs).
struct self_alloc_t {};
inline constexpr self_alloc_t self_alloc{};

template <class Outer, class Elem>
struct seq_alloc_plan : alloc_plan_base {
  using outer_type = Outer;
  using elem_type = Elem;
  [[no_unique_address]] Outer outer;
  [[no_unique_address]] Elem elem;
};

template <class Outer, class Elem>
[[nodiscard]] constexpr auto seq_alloc(Outer outer, Elem elem) {
  return seq_alloc_plan<std::remove_cvref_t<Outer>, std::remove_cvref_t<Elem>>{
      {}, std::move(outer), std::move(elem)};
}

template <class Outer, class Key, class Val>
struct map_alloc_plan : alloc_plan_base {
  using outer_type = Outer;
  using key_type = Key;
  using val_type = Val;
  [[no_unique_address]] Outer outer;
  [[no_unique_address]] Key key;
  [[no_unique_address]] Val val;
};

template <class Outer, class Key, class Val>
[[nodiscard]] constexpr auto map_alloc(Outer outer, Key key, Val val) {
  return map_alloc_plan<std::remove_cvref_t<Outer>, std::remove_cvref_t<Key>, std::remove_cvref_t<Val>>{
      {}, std::move(outer), std::move(key), std::move(val)};
}

template <class V, class Fallback, class SlotTuple>
struct variant_alloc_plan;

template <class T, class Fallback, class SlotTuple>
struct field_alloc_plan;

template <class A> struct is_seq_alloc_plan : std::false_type {};
template <class O, class E> struct is_seq_alloc_plan<seq_alloc_plan<O, E>> : std::true_type {};
template <class A> inline constexpr bool is_seq_alloc_plan_v = is_seq_alloc_plan<std::remove_cvref_t<A>>::value;

template <class A> struct is_map_alloc_plan : std::false_type {};
template <class O, class K, class V> struct is_map_alloc_plan<map_alloc_plan<O, K, V>> : std::true_type {};
template <class A> inline constexpr bool is_map_alloc_plan_v = is_map_alloc_plan<std::remove_cvref_t<A>>::value;

template <class A> struct is_variant_alloc_plan : std::false_type {};
template <class V, class F, class S> struct is_variant_alloc_plan<variant_alloc_plan<V, F, S>> : std::true_type {};
template <class A> inline constexpr bool is_variant_alloc_plan_v = is_variant_alloc_plan<std::remove_cvref_t<A>>::value;

template <class A> struct is_field_alloc_plan : std::false_type {};
template <class T, class F, class S> struct is_field_alloc_plan<field_alloc_plan<T, F, S>> : std::true_type {};
template <class A> inline constexpr bool is_field_alloc_plan_v = is_field_alloc_plan<std::remove_cvref_t<A>>::value;

namespace detail {

template <std::size_t N>
struct unset_tuple_helper {
  template <std::size_t... Is>
  static constexpr auto make(std::index_sequence<Is...>) {
    return std::tuple<std::conditional_t<true, unset_alloc_t, std::integral_constant<std::size_t, Is>>...>{};
  }
  using type = decltype(make(std::make_index_sequence<N>{}));
};

template <std::size_t I, class NewVal, class Tuple>
constexpr auto replace_tuple_slot(const Tuple &t, NewVal &&nv) {
  constexpr std::size_t N = std::tuple_size_v<Tuple>;
  return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    return std::make_tuple([&]() -> decltype(auto) {
      if constexpr (Is == I) return std::forward<NewVal>(nv);
      else return std::get<Is>(t);
    }()...);
  }(std::make_index_sequence<N>{});
}

template <class T>
struct unwrap_alloc_target {
  using type = T;
};
template <class T> struct unwrap_alloc_target<std::optional<T>> { using type = typename unwrap_alloc_target<T>::type; };
template <class T, class A> struct unwrap_alloc_target<std::vector<T, A>> { using type = typename unwrap_alloc_target<T>::type; };
template <class T, std::size_t N> struct unwrap_alloc_target<std::array<T, N>> { using type = typename unwrap_alloc_target<T>::type; };
template <std::size_t M, class T> struct unwrap_alloc_target<bounded<M, T>> { using type = typename unwrap_alloc_target<T>::type; };
template <class T> struct unwrap_alloc_target<std::unique_ptr<T>> { using type = typename unwrap_alloc_target<T>::type; };
template <class T> struct unwrap_alloc_target<box<T>> { using type = typename unwrap_alloc_target<T>::type; };

} // namespace detail

template <class V, class Fallback, class SlotTuple>
struct variant_alloc_plan : alloc_plan_base {
  using target_type = V;
  using fallback_type = Fallback;
  [[no_unique_address]] Fallback fallback;
  SlotTuple slots;

  template <std::size_t I, class A>
  [[nodiscard]] constexpr auto alt(A a) const {
    static_assert(I < variant_traits<V>::size, "bolt::variant_alloc: alternative index out of range");
    auto next_slots = detail::replace_tuple_slot<I>(slots, std::move(a));
    return variant_alloc_plan<V, Fallback, decltype(next_slots)>{{}, fallback, std::move(next_slots)};
  }
};

template <class V, class Fallback = default_alloc_t>
[[nodiscard]] constexpr auto variant_alloc(Fallback fb = {}) {
  static_assert(is_variant_v<V>, "bolt::variant_alloc<V>: V must be std::variant or spl::variant");
  using Slots = typename detail::unset_tuple_helper<variant_traits<V>::size>::type;
  return variant_alloc_plan<V, std::remove_cvref_t<Fallback>, Slots>{{}, std::move(fb), Slots{}};
}

template <class T, class Fallback = default_alloc_t>
[[nodiscard]] constexpr auto allocs(Fallback fb = {});

template <class T, class Fallback, class SlotTuple>
struct field_alloc_plan : alloc_plan_base {
  using target_type = T;
  using fallback_type = Fallback;
  [[no_unique_address]] Fallback fallback;
  SlotTuple slots;

  template <std::size_t I, class A>
  [[nodiscard]] constexpr auto field(A a) const {
    static_assert(I < detail::aggregate_arity<T>(), "bolt::allocs: field index out of range");
    auto next_slots = detail::replace_tuple_slot<I>(slots, std::move(a));
    return field_alloc_plan<T, Fallback, decltype(next_slots)>{{}, fallback, std::move(next_slots)};
  }

  template <class... As>
    requires(sizeof...(As) == detail::aggregate_arity<T>())
  [[nodiscard]] constexpr auto fields(As... as) const {
    auto next_slots = std::make_tuple(std::move(as)...);
    return field_alloc_plan<T, Fallback, decltype(next_slots)>{{}, fallback, std::move(next_slots)};
  }

  template <fixed_string Path, class A>
  [[nodiscard]] constexpr auto field(A a) const {
    constexpr std::size_t dot = detail::first_dot<Path>();
    if constexpr (dot == Path.size()) {
      constexpr std::size_t idx = detail::find_member_index<T, Path>();
      return field<idx>(std::move(a));
    } else {
      constexpr auto head = detail::slice_fixed_string<Path, 0, dot>();
      constexpr auto tail = detail::slice_fixed_string<Path, dot + 1, Path.size() - dot - 1>();
      constexpr std::size_t idx = detail::find_member_index<T, head>();
      using FieldT = detail::field_value_t<idx, T>;
      using InnerT = typename detail::unwrap_alloc_target<FieldT>::type;
      const auto &cur = std::get<idx>(slots);
      using CurT = std::remove_cvref_t<decltype(cur)>;
      auto update_inner = [&](const auto &existing) {
        using ExT = std::remove_cvref_t<decltype(existing)>;
        if constexpr (std::same_as<ExT, unset_alloc_t>) {
          return allocs<InnerT>(fallback).template field<tail>(std::move(a));
        } else if constexpr (is_field_alloc_plan_v<ExT>) {
          static_assert(std::same_as<typename ExT::target_type, InnerT>,
                        "bolt::allocs: nested plan target type mismatch");
          return existing.template field<tail>(std::move(a));
        } else {
          return allocs<InnerT>(existing).template field<tail>(std::move(a));
        }
      };
      if constexpr (is_seq_alloc_plan_v<CurT>) {
        return field<idx>(seq_alloc(cur.outer, update_inner(cur.elem)));
      } else {
        return field<idx>(update_inner(cur));
      }
    }
  }
};

template <class T, class Fallback>
[[nodiscard]] constexpr auto allocs(Fallback fb) {
  static_assert(plain_aggregate<T>, "bolt::allocs<T>: T must be a plain aggregate struct");
  using Slots = typename detail::unset_tuple_helper<detail::aggregate_arity<T>()>::type;
  return field_alloc_plan<T, std::remove_cvref_t<Fallback>, Slots>{{}, std::move(fb), Slots{}};
}

} // namespace bolt
