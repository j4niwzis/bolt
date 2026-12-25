// SPDX-License-Identifier: AGPL-3.0-only
import std;
import splice;
import bolt;
import gtest;

#include "gtest/gtest-macros.h"

namespace shapes {

struct EightBools {
  bool b0, b1, b2, b3, b4, b5, b6, b7;
  friend constexpr bool operator==(const EightBools &, const EightBools &) = default;
};

struct Inner3 {
  bolt::bits<3, std::uint8_t> mode;
  friend constexpr bool operator==(const Inner3 &, const Inner3 &) = default;
};

struct Inner5 {
  bolt::ranged<0, 20, std::uint8_t> channel;
  friend constexpr bool operator==(const Inner5 &, const Inner5 &) = default;
};

struct NestedPacked {
  Inner3 a;
  Inner5 b;
  friend constexpr bool operator==(const NestedPacked &, const NestedPacked &) = default;
};

struct HwReg {
  std::uint8_t mode : 3;
  std::uint8_t ch : 5;
  friend constexpr bool operator==(const HwReg &, const HwReg &) = default;
};

consteval auto bolt_schema(bolt::type<HwReg>) {
  return bolt::schema<HwReg>()
      .field<0>({.bits = 3, .max = 6})
      .field<1>({.bits = 5});
}

struct EvPress {};
struct EvToggle { bool on = false; friend constexpr bool operator==(const EvToggle &, const EvToggle &) = default; };
struct EvSelect { bolt::ranged<0, 15, std::uint8_t> idx{0}; friend constexpr bool operator==(const EvSelect &, const EvSelect &) = default; };
struct EvKey { std::uint16_t code = 0; friend constexpr bool operator==(const EvKey &, const EvKey &) = default; };
using WireEvent = spl::variant<EvPress, EvToggle, EvSelect, EvKey>;

} // namespace shapes

namespace {

using namespace shapes;

consteval bool constexpr_bit_roundtrip() {
  std::array<std::byte, 8> buf{};
  NestedPacked np{{5}, {17}};
  auto n = bolt::write_into(std::span<std::byte>(buf), np);
  if (!n || *n != 1u) return false;
  auto got = bolt::try_read<NestedPacked>(std::span<const std::byte>(buf.data(), *n));
  if (!got || *got != np) return false;

  HwReg reg{4, 27};
  auto rn = bolt::write_into(std::span<std::byte>(buf), reg);
  if (!rn || *rn != 1u) return false;
  auto rg = bolt::try_read<HwReg>(std::span<const std::byte>(buf.data(), *rn));
  return rg.has_value() && *rg == reg;
}
static_assert(constexpr_bit_roundtrip());

TEST(Bits, EightBoolsPackIntoOneByte) {
  EightBools eb{true, false, true, true, false, false, true, false};
  EXPECT_EQ(bolt::encoded_bits(eb), 8u);
  auto bytes = bolt::write(eb);
  ASSERT_EQ(bytes.size(), 1u);
  auto got = bolt::try_read<EightBools>(bytes);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, eb);
}

TEST(Bits, EightThreeBitFieldsPackIntoThreeBytes) {
  std::array<bolt::bits<3, std::uint8_t>, 8> arr{0, 1, 2, 3, 4, 5, 6, 7};
  EXPECT_EQ(bolt::encoded_bits(arr), 24u);
  auto bytes = bolt::write(arr);
  ASSERT_EQ(bytes.size(), 3u);
  auto got = bolt::try_read<decltype(arr)>(bytes);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, arr);
}

TEST(Bits, NestedStructsShareBitsWithoutPadding) {
  NestedPacked np{{6}, {19}};
  EXPECT_EQ(bolt::encoded_bits(np), 8u);
  auto bytes = bolt::write(np);
  ASSERT_EQ(bytes.size(), 1u);
  auto got = bolt::try_read<NestedPacked>(bytes);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, np);
}

TEST(Bits, NativeCppBitfieldsViaIndexSchema) {
  HwReg reg{5, 29};
  EXPECT_EQ(bolt::encoded_bits(reg), 8u);
  auto bytes = bolt::write(reg);
  ASSERT_EQ(bytes.size(), 1u);
  auto got = bolt::try_read<HwReg>(bytes);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, reg);

  std::array<std::byte, 1> bad{std::byte{7}}; // mode=7 (>6)
  auto bad_got = bolt::try_read<HwReg>(bad);
  ASSERT_FALSE(bad_got);
  EXPECT_EQ(bad_got.error().kind, bolt::error_kind::out_of_range);
}

TEST(Bits, SplVariantUsesMinimalBitTag) {
  WireEvent e0 = EvPress{};
  EXPECT_EQ(bolt::encoded_bits(e0), 2u);
  auto g0 = bolt::try_read<WireEvent>(bolt::write(e0));
  ASSERT_TRUE(g0);
  EXPECT_EQ(g0->index(), 0u);

  WireEvent e1 = EvToggle{true};
  EXPECT_EQ(bolt::encoded_bits(e1), 3u);
  auto g1 = bolt::try_read<WireEvent>(bolt::write(e1));
  ASSERT_TRUE(g1);
  EXPECT_EQ(g1->index(), 1u);
  EXPECT_TRUE(spl::get<1>(*g1).on);

  WireEvent e2 = EvSelect{11};
  EXPECT_EQ(bolt::encoded_bits(e2), 6u);
  auto g2 = bolt::try_read<WireEvent>(bolt::write(e2));
  ASSERT_TRUE(g2);
  EXPECT_EQ(g2->index(), 2u);
  EXPECT_EQ(spl::get<2>(*g2).idx.value, 11u);
}

} // namespace
