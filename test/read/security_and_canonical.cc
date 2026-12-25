// SPDX-License-Identifier: AGPL-3.0-only
import std;
import bolt;
import gtest;

#include "gtest/gtest-macros.h"

namespace {

TEST(Read, NonCanonicalPaddingRejected) {
  std::array<std::byte, 1> bad_pad{std::byte{0x81}};
  auto r1 = bolt::try_read<bool>(bad_pad);
  ASSERT_FALSE(r1);
  EXPECT_EQ(r1.error().kind, bolt::error_kind::non_canonical_padding);

  std::string s(1, static_cast<char>(0x81));
  std::istringstream iss(s);
  auto r2 = bolt::try_read<bool>(std::istreambuf_iterator<char>(iss), std::istreambuf_iterator<char>{});
  ASSERT_FALSE(r2);
  EXPECT_EQ(r2.error().kind, bolt::error_kind::non_canonical_padding);
}

TEST(Read, TrailingDataRejected) {
  std::array<std::byte, 2> trailing{std::byte{0x01}, std::byte{0x00}};
  auto r = bolt::try_read<bool>(trailing);
  ASSERT_FALSE(r);
  EXPECT_EQ(r.error().kind, bolt::error_kind::trailing_data);
}

TEST(Read, OverlongVarintRejected) {
  std::array<std::byte, 2> overlong{std::byte{0x80}, std::byte{0x00}};
  auto r = bolt::try_read<std::uint32_t>(overlong);
  ASSERT_FALSE(r);
  EXPECT_EQ(r.error().kind, bolt::error_kind::non_canonical_varint);
}

TEST(Read, OomBombRejectedOnSpanAndStream) {
  auto bomb = bolt::write(std::uint64_t{10'000'000ull});
  auto r1 = bolt::try_read<std::vector<std::uint32_t>>(bomb);
  ASSERT_FALSE(r1);
  EXPECT_TRUE(r1.error().kind == bolt::error_kind::element_limit_exceeded ||
              r1.error().kind == bolt::error_kind::unexpected_eof);

  auto sbomb = bolt::try_write_string(std::uint64_t{10'000'000ull});
  ASSERT_TRUE(sbomb);
  std::istringstream iss(*sbomb);
  auto r2 = bolt::try_read<std::vector<std::uint32_t>>(
      std::istreambuf_iterator<char>(iss), std::istreambuf_iterator<char>{}, {.max_elements = 1024});
  ASSERT_FALSE(r2);
  EXPECT_EQ(r2.error().kind, bolt::error_kind::element_limit_exceeded);
}

TEST(Read, InvalidUtf8SurrogateRejected) {
  std::array<std::byte, 4> bad_utf8{std::byte{0x03}, std::byte{0xED}, std::byte{0xA0}, std::byte{0x80}};
  auto r = bolt::try_read<std::string>(bad_utf8);
  ASSERT_FALSE(r);
  EXPECT_EQ(r.error().kind, bolt::error_kind::invalid_utf8);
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
  EXPECT_EQ(r1.error().kind, bolt::error_kind::non_finite_float);

  auto r2 = bolt::try_read<float>(nan_bytes, {.allow_non_finite = true});
  ASSERT_TRUE(r2);
  EXPECT_TRUE(std::isnan(*r2));
}

TEST(Read, UnsortedAndDuplicateMapKeysRejected) {
  // Hand-craft a canonical-looking map<uint8_t, uint8_t> with count=2, keys (20, 10) -> unsorted!
  std::vector<std::byte> unsorted{std::byte{2}, std::byte{20}, std::byte{1}, std::byte{10}, std::byte{2}};
  auto r1 = bolt::try_read<std::map<std::uint8_t, std::uint8_t>>(unsorted);
  ASSERT_FALSE(r1);
  EXPECT_EQ(r1.error().kind, bolt::error_kind::duplicate_or_unsorted_key);

  // Duplicate keys (10, 10) -> rejected!
  std::vector<std::byte> dup{std::byte{2}, std::byte{10}, std::byte{1}, std::byte{10}, std::byte{2}};
  auto r2 = bolt::try_read<std::map<std::uint8_t, std::uint8_t>>(dup);
  ASSERT_FALSE(r2);
  EXPECT_EQ(r2.error().kind, bolt::error_kind::duplicate_or_unsorted_key);

  // Strictly sorted keys (10, 20) -> accepted!
  std::vector<std::byte> ok{std::byte{2}, std::byte{10}, std::byte{1}, std::byte{20}, std::byte{2}};
  auto r3 = bolt::try_read<std::map<std::uint8_t, std::uint8_t>>(ok);
  ASSERT_TRUE(r3);
  EXPECT_EQ(r3->size(), 2u);
  EXPECT_EQ(r3->at(10), 1u);
  EXPECT_EQ(r3->at(20), 2u);
}

} // namespace
