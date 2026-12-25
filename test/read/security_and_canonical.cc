// SPDX-License-Identifier: AGPL-3.0-only
import std;
import splice;
import bolt;
import gtest;

#include "gtest/gtest-macros.h"

namespace {

TEST(Read, NonCanonicalPaddingRejected) {
  std::array<std::byte, 1> bad_pad{std::byte{0x81}};
  auto r1 = bolt::try_read<bool>(bad_pad);
  ASSERT_FALSE(r1);
  EXPECT_TRUE(r1.error().is<bolt::err::non_canonical_padding>());

  std::string s(1, static_cast<char>(0x81));
  std::istringstream iss(s);
  auto r2 = bolt::try_read<bool>(std::istreambuf_iterator<char>(iss), std::istreambuf_iterator<char>{});
  ASSERT_FALSE(r2);
  EXPECT_TRUE(r2.error().is<bolt::err::non_canonical_padding>());
}

TEST(Read, TrailingDataRejected) {
  std::array<std::byte, 2> trailing{std::byte{0x01}, std::byte{0x00}};
  auto r = bolt::try_read<bool>(trailing);
  ASSERT_FALSE(r);
  EXPECT_TRUE(r.error().is<bolt::err::trailing_data>());
}

TEST(Read, OverlongVarintRejected) {
  std::array<std::byte, 2> overlong{std::byte{0x80}, std::byte{0x00}};
  auto r = bolt::try_read<std::uint32_t>(overlong);
  ASSERT_FALSE(r);
  EXPECT_TRUE(r.error().is<bolt::err::non_canonical_varint>());
}

TEST(Read, OomBombRejectedOnSpanAndStream) {
  auto bomb = bolt::write(std::uint64_t{10'000'000ull});
  auto r1 = bolt::try_read<std::vector<std::uint32_t>>(bomb);
  ASSERT_FALSE(r1);
  EXPECT_TRUE(r1.error().is<bolt::err::element_limit_exceeded>() ||
              r1.error().is<bolt::err::unexpected_eof>());

  auto sbomb = bolt::try_write_string(std::uint64_t{10'000'000ull});
  ASSERT_TRUE(sbomb);
  std::istringstream iss(*sbomb);
  auto r2 = bolt::try_read<std::vector<std::uint32_t>>(
      std::istreambuf_iterator<char>(iss), std::istreambuf_iterator<char>{}, {.max_elements = 1024});
  ASSERT_FALSE(r2);
  ASSERT_TRUE(r2.error().is<bolt::err::element_limit_exceeded>());
  EXPECT_EQ(r2.error().as<bolt::err::element_limit_exceeded>()->actual, 10'000'000u);
  EXPECT_EQ(r2.error().as<bolt::err::element_limit_exceeded>()->limit, 1024u);
}

TEST(Read, InvalidUtf8SurrogateRejected) {
  std::array<std::byte, 4> bad_utf8{std::byte{0x03}, std::byte{0xED}, std::byte{0xA0}, std::byte{0x80}};
  auto r = bolt::try_read<std::string>(bad_utf8);
  ASSERT_FALSE(r);
  EXPECT_TRUE(r.error().is<bolt::err::invalid_utf8>());
}

TEST(Read, NonFiniteFloatRejectedByDefaultAndAllowedWhenOptedIn) {
  const std::uint32_t qnan = 0x7FC00000u;
  std::array<std::byte, 4> nan_bytes{
      std::byte{static_cast<unsigned char>(qnan & 0xFF)},
      std::byte{static_cast<unsigned char>((qnan >> 8) & 0xFF)},
      std::byte{static_cast<unsigned char>((qnan >> 16) & 0xFF)},
      std::byte{static_cast<unsigned char>((qnan >> 24) & 0xFF)},
  };
  auto r1 = bolt::try_read<float>(nan_bytes);
  ASSERT_FALSE(r1);
  EXPECT_TRUE(r1.error().is<bolt::err::non_finite_float>());

  auto r2 = bolt::try_read<float>(nan_bytes, {.allow_non_finite = true});
  ASSERT_TRUE(r2);
  EXPECT_TRUE(std::isnan(*r2));
}

TEST(Read, UnsortedAndDuplicateMapKeysRejected) {
  // Hand-craft a canonical-looking map<uint8_t, uint8_t> with count=2, keys (20, 10) -> unsorted!
  std::vector<std::byte> unsorted{std::byte{2}, std::byte{20}, std::byte{1}, std::byte{10}, std::byte{2}};
  auto r1 = bolt::try_read<std::map<std::uint8_t, std::uint8_t>>(unsorted);
  ASSERT_FALSE(r1);
  EXPECT_TRUE(r1.error().is<bolt::err::duplicate_or_unsorted_key>());

  // Duplicate keys (10, 10) -> rejected!
  std::vector<std::byte> dup{std::byte{2}, std::byte{10}, std::byte{1}, std::byte{10}, std::byte{2}};
  auto r2 = bolt::try_read<std::map<std::uint8_t, std::uint8_t>>(dup);
  ASSERT_FALSE(r2);
  EXPECT_TRUE(r2.error().is<bolt::err::duplicate_or_unsorted_key>());

  // Strictly sorted keys (10, 20) -> accepted!
  std::vector<std::byte> ok{std::byte{2}, std::byte{10}, std::byte{1}, std::byte{20}, std::byte{2}};
  auto r3 = bolt::try_read<std::map<std::uint8_t, std::uint8_t>>(ok);
  ASSERT_TRUE(r3);
  EXPECT_EQ(r3->size(), 2u);
  EXPECT_EQ(r3->at(10), 1u);
  EXPECT_EQ(r3->at(20), 2u);
}

TEST(Read, VariantErrorPayloadsAndVisit) {
  // 3-alternative variant uses 2-bit tag -> tag value 3 is out of range.
  using V = spl::variant<std::uint8_t, std::uint16_t, std::uint32_t>;
  std::array<std::byte, 1> bad_tag{std::byte{0x03}};
  auto rv = bolt::try_read<V>(bad_tag);
  ASSERT_FALSE(rv);
  ASSERT_TRUE(rv.error().is<bolt::err::invalid_variant_index>());
  EXPECT_EQ(rv.error().as<bolt::err::invalid_variant_index>()->index, 3u);
  EXPECT_EQ(rv.error().as<bolt::err::invalid_variant_index>()->max_alternatives, 3u);

  // Length limit payload + spl::visit dispatch
  auto long_s = bolt::write(std::string("abcdefgh"));
  auto rs = bolt::try_read<std::string>(long_s, {.max_bytes = 4});
  ASSERT_FALSE(rs);
  std::size_t visited_actual = 0;
  std::size_t visited_limit = 0;
  spl::visit(
      [&](const auto &e) {
        if constexpr (std::same_as<std::remove_cvref_t<decltype(e)>, bolt::err::length_limit_exceeded>) {
          visited_actual = e.actual;
          visited_limit = e.limit;
        }
      },
      rs.error().kind);
  EXPECT_EQ(visited_actual, 8u);
  EXPECT_EQ(visited_limit, 4u);
}

struct CtPoint {
  std::uint32_t x;
  bool ok;
  std::string tag;
  friend constexpr bool operator==(const CtPoint &, const CtPoint &) = default;
};

TEST(Read, DirectThrowingReadAndWriteThrowBoltError) {
  // Throwing bolt::read throws dedicated bolt::ex::<Type> deriving from bolt::bolt_error!
  std::array<std::byte, 2> overlong{std::byte{0x80}, std::byte{0x00}};
  bool caught_specific = false;
  try {
    (void)bolt::read<std::uint32_t>(overlong);
  } catch (const bolt::ex::non_canonical_varint &ex) {
    caught_specific = true;
    EXPECT_EQ(ex.bit_offset, 0u);
    EXPECT_NE(std::string_view(ex.what()).find("varint"), std::string_view::npos);
  }
  EXPECT_TRUE(caught_specific);

  // Also catchable via base bolt::bolt_error and with structured payload fields directly on the exception!
  auto long_s = bolt::write(std::string("abcdefgh"));
  bool caught_len = false;
  try {
    (void)bolt::read<std::string>(long_s, {.max_bytes = 4});
  } catch (const bolt::ex::length_limit_exceeded &ex) {
    caught_len = true;
    EXPECT_EQ(ex.actual, 8u);
    EXPECT_EQ(ex.limit, 4u);
    const bolt::bolt_error &base = ex;
    EXPECT_EQ(base.bit_offset, 0u);
  }
  EXPECT_TRUE(caught_len);

  // Throwing bolt::write throws bolt::ex::non_finite_float directly
  bool caught_w = false;
  try {
    (void)bolt::write(std::numeric_limits<float>::quiet_NaN());
  } catch (const bolt::ex::non_finite_float &ex) {
    caught_w = true;
    EXPECT_EQ(ex.bit_offset, 0u);
  }
  EXPECT_TRUE(caught_w);

  // Throwing read/write also works on aggregates in constexpr!
  constexpr bool ct_ok = []() {
    CtPoint in{42u, true, "hi"};
    auto buf = bolt::write(in);
    CtPoint out = bolt::read<CtPoint>(buf);
    return out == in;
  }();
  static_assert(ct_ok);
  EXPECT_TRUE(ct_ok);
}

TEST(Read, ZeroCopyFixedWidthMapViewBinarySearch) {
  // Same wire format as std::map<bolt::fixed<uint32_t>, float>!
  using K = bolt::fixed<std::uint32_t>;
  using M = std::map<K, float>;
  using MV = bolt::map_view<K, float>;
  static_assert(bolt::schema_hash<M>() == bolt::schema_hash<MV>());

  M src;
  for (std::uint32_t i = 0; i < 64u; ++i) {
    src.emplace(K{i * 10u + 3u}, static_cast<float>(i) * 1.5f);
  }
  auto wire = bolt::write(src);

  auto mv = bolt::read<MV>(wire);
  ASSERT_EQ(mv.size(), 64u);
  EXPECT_TRUE(mv.contains(33u));
  EXPECT_FALSE(mv.contains(34u));
  auto found = mv.find(33u);
  ASSERT_TRUE(found.has_value());
  EXPECT_FLOAT_EQ(*found, 4.5f);
  EXPECT_FALSE(mv.find(9999u).has_value());

  // O(1) decode mode (skip linear order scan) still does O(log N) binary search
  auto mv_fast = bolt::read<MV>(wire, {.verify_map_view = false});
  ASSERT_EQ(mv_fast.size(), 64u);
  EXPECT_FLOAT_EQ(*mv_fast.find(633u), 63.0f * 1.5f);

  // Bit-packed non-byte-aligned map_view (10-bit key + 7-bit val = 17 bits per entry!)
  using BK = bolt::bits<10, std::uint16_t>;
  using BV = bolt::bits<7, std::uint8_t>;
  std::map<BK, BV> bsrc{{BK{5}, BV{11}}, {BK{100}, BV{42}}, {BK{511}, BV{127}}};
  auto bwire = bolt::write(bsrc);
  auto bmv = bolt::read<bolt::map_view<BK, BV>>(bwire);
  ASSERT_EQ(bmv.size(), 3u);
  EXPECT_EQ(bmv.find(100u)->value, 42u);
  EXPECT_EQ(bmv.find(511u)->value, 127u);
  EXPECT_FALSE(bmv.find(99u).has_value());

  std::size_t visited = 0;
  for (auto [k, v] : bmv) {
    EXPECT_EQ(bsrc.at(k).value, v.value);
    ++visited;
  }
  EXPECT_EQ(visited, 3u);

  // Unsorted bytes rejected by default
  std::vector<std::byte> unsorted{std::byte{2}, std::byte{20}, std::byte{1}, std::byte{10}, std::byte{2}};
  auto bad = bolt::try_read<bolt::map_view<std::uint8_t, std::uint8_t>>(unsorted);
  ASSERT_FALSE(bad);
  EXPECT_TRUE(bad.error().is<bolt::err::duplicate_or_unsorted_key>());
}

TEST(Read, ZeroCopyIndexedMapViewForVariableLengthStrings) {
  std::map<std::string, std::uint32_t> src{
      {"alpha", 1}, {"bravo", 2}, {"charlie", 3}, {"delta", 4}, {"echo", 5},
      {"foxtrot", 6}, {"golf", 7}, {"hotel", 8}, {"india", 9}, {"juliet", 10},
  };
  static_assert(bolt::schema_hash<bolt::indexed_map_ref<decltype(src)>>() ==
                bolt::schema_hash<bolt::indexed_map_view<std::string, std::uint32_t>>());

  // Zero-alloc char buffer + string_view keys: O(log N) binary search with 0 allocations!
  auto wire_str = bolt::write_string(bolt::indexed(src));
  auto view = bolt::read<bolt::indexed_map_view<std::string_view, std::uint32_t, char>>(wire_str);
  ASSERT_EQ(view.size(), src.size());
  EXPECT_TRUE(view.contains("delta"));
  EXPECT_FALSE(view.contains("zulu"));
  EXPECT_EQ(view.find("alpha"), 1u);
  EXPECT_EQ(view.find("golf"), 7u);
  EXPECT_EQ(view.find("juliet"), 10u);
  EXPECT_FALSE(view.find("missing").has_value());

  // Also decodes into owning bolt::indexed_map<std::string, std::uint32_t>
  auto wire_bytes = bolt::write(bolt::indexed(src));
  auto owned = bolt::read<bolt::indexed_map<std::string, std::uint32_t>>(wire_bytes);
  EXPECT_EQ(owned.value, src);

  // Variable-length values + PMR arena on find()
  std::map<std::string, std::string> kv{{"k1", "first value"}, {"k2", "second value"}, {"k3", "third value"}};
  auto kv_wire = bolt::write_string(bolt::indexed(kv));
  auto kv_view = bolt::read<bolt::indexed_map_view<std::string_view, std::pmr::string, char>>(kv_wire);
  std::array<std::byte, 256> arena_buf{};
  std::pmr::monotonic_buffer_resource arena(arena_buf.data(), arena_buf.size(), std::pmr::null_memory_resource());
  auto val = kv_view.find("k2", &arena);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(*val, "second value");
  EXPECT_EQ(val->get_allocator().resource(), &arena);
}

} // namespace

namespace immov {

struct NoMovePin {
  std::uint32_t value = 0;
  constexpr explicit NoMovePin(std::uint32_t v = 0) noexcept : value(v) {}
  NoMovePin(const NoMovePin &) = delete;
  NoMovePin(NoMovePin &&) = delete;
  NoMovePin &operator=(const NoMovePin &) = delete;
  NoMovePin &operator=(NoMovePin &&) = delete;
};

struct ImmovableNode {
  NoMovePin head;
  std::array<NoMovePin, 2> pair;
  std::optional<NoMovePin> opt;
  std::variant<NoMovePin, std::uint32_t> choice;
  std::unique_ptr<ImmovableNode> next;
};

static_assert(!std::is_copy_constructible_v<NoMovePin>);
static_assert(!std::is_move_constructible_v<NoMovePin>);
static_assert(!std::is_copy_constructible_v<ImmovableNode>);
static_assert(!std::is_move_constructible_v<ImmovableNode>);

} // namespace immov

namespace bolt {
template <>
struct codec<immov::NoMovePin> {
  static constexpr void write(auto &w, const immov::NoMovePin &p) {
    w.write_uleb128(p.value);
  }
  static constexpr immov::NoMovePin read(auto &r) requires(std::remove_cvref_t<decltype(r)>::throws) {
    return immov::NoMovePin{r.template read_uleb128<std::uint32_t>()};
  }
  static consteval std::uint64_t hash() { return 0x4E4F4D4F5645ull; }
};
} // namespace bolt

namespace {

TEST(Read, ImmovableNonCopyableStructsInThrowingRead) {
  // Build nested immovable structure in-place, serialize, and parse via guaranteed copy elision!
  immov::ImmovableNode src{
      immov::NoMovePin{10u},
      {immov::NoMovePin{20u}, immov::NoMovePin{30u}},
      std::optional<immov::NoMovePin>{std::in_place, 40u},
      std::variant<immov::NoMovePin, std::uint32_t>{std::in_place_index<0>, 50u},
      std::unique_ptr<immov::ImmovableNode>(new immov::ImmovableNode{
          immov::NoMovePin{99u},
          {immov::NoMovePin{1u}, immov::NoMovePin{2u}},
          std::nullopt,
          std::variant<immov::NoMovePin, std::uint32_t>{std::in_place_index<1>, 777u},
          nullptr,
      }),
  };

  auto wire = bolt::write(src);
  auto got = bolt::read<immov::ImmovableNode>(wire);
  EXPECT_EQ(got.head.value, 10u);
  EXPECT_EQ(got.pair[0].value, 20u);
  EXPECT_EQ(got.pair[1].value, 30u);
  ASSERT_TRUE(got.opt.has_value());
  EXPECT_EQ(got.opt->value, 40u);
  ASSERT_EQ(got.choice.index(), 0u);
  EXPECT_EQ(std::get<0>(got.choice).value, 50u);
  ASSERT_NE(got.next, nullptr);
  EXPECT_EQ(got.next->head.value, 99u);
  EXPECT_EQ(got.next->pair[0].value, 1u);
  EXPECT_EQ(got.next->pair[1].value, 2u);
  EXPECT_FALSE(got.next->opt.has_value());
  ASSERT_EQ(got.next->choice.index(), 1u);
  EXPECT_EQ(std::get<1>(got.next->choice), 777u);
  EXPECT_EQ(got.next->next, nullptr);

  // read_prefix also works with immovable types!
  auto wire_plus = wire;
  wire_plus.push_back(std::byte{0xAB});
  auto pref = bolt::read_prefix<immov::ImmovableNode>(wire_plus);
  EXPECT_EQ(pref.value.head.value, 10u);
  ASSERT_EQ(pref.rest.size(), 1u);
  EXPECT_EQ(pref.rest[0], std::byte{0xAB});

  // finish_guard still rejects trailing bytes on immovable bolt::read with bolt::ex::trailing_data!
  bool caught_trailing = false;
  try {
    auto bad = bolt::read<immov::ImmovableNode>(wire_plus);
    (void)bad;
  } catch (const bolt::ex::trailing_data &ex) {
    caught_trailing = true;
    EXPECT_EQ(ex.byte_offset(), wire.size());
  }
  EXPECT_TRUE(caught_trailing);
}

} // namespace
