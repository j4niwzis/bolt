// SPDX-License-Identifier: AGPL-3.0-only
import std;
import bolt;
import gtest;

#include "gtest/gtest-macros.h"

namespace shapes {

class CustomToken {
  std::uint16_t tag_ = 0;
  std::uint8_t flags_ = 0;
public:
  constexpr CustomToken() = default;
  constexpr CustomToken(std::uint16_t t, std::uint8_t f) : tag_(t), flags_(f) {}
  friend constexpr bool operator==(const CustomToken &, const CustomToken &) = default;

  template <class Sink>
  friend constexpr void bolt_write(bolt::bit_writer<Sink> &w, const CustomToken &v) {
    w.write_bits(v.tag_, 12u);
    w.write_bits(v.flags_, 4u);
  }
  template <class Source, class Alloc>
  friend constexpr std::expected<CustomToken, bolt::error> bolt_read(bolt::bit_reader<Source, Alloc> &r, bolt::type<CustomToken>) {
    auto t = r.read_bits(12u);
    if (!t) return std::unexpected(t.error());
    auto f = r.read_bits(4u);
    if (!f) return std::unexpected(f.error());
    return CustomToken{static_cast<std::uint16_t>(*t), static_cast<std::uint8_t>(*f)};
  }
  friend consteval std::uint64_t bolt_hash(bolt::type<CustomToken>) { return 0x123456789ABCDEF0ull; }
};

struct PortNumber {
  std::uint16_t value = 1;
  friend constexpr bool operator==(const PortNumber &, const PortNumber &) = default;
};
consteval auto bolt_as(bolt::type<PortNumber>) {
  return bolt::proxy{
      [](const PortNumber &p) constexpr { return bolt::ranged<1, 65535, std::uint16_t>{p.value}; },
      [](bolt::ranged<1, 65535, std::uint16_t> w) constexpr { return PortNumber{w.value}; },
  };
}

struct FixedPoint {
  std::int32_t raw = 0;
  friend constexpr bool operator==(const FixedPoint &, const FixedPoint &) = default;
};

struct MiniJson {
  std::string key;
  std::int32_t num = 0;
  friend constexpr bool operator==(const MiniJson &, const MiniJson &) = default;
};

struct JsonPacket {
  bolt::bits<3, std::uint8_t> channel;
  MiniJson body;
  friend constexpr bool operator==(const JsonPacket &, const JsonPacket &) = default;
};

struct GainMsg {
  FixedPoint gain;
  PortNumber port;
  std::bitset<6> mask;
  friend constexpr bool operator==(const GainMsg &, const GainMsg &) = default;
};

struct CharViewPacket {
  bolt::bits<4, std::uint8_t> version;
  std::string_view topic;
  friend constexpr bool operator==(const CharViewPacket &, const CharViewPacket &) = default;
};

struct ByteViewPacket {
  bolt::bits<4, std::uint8_t> version;
  std::span<const std::byte> payload;
};

} // namespace shapes

namespace bolt {

template <std::size_t N>
struct codec<std::bitset<N>> {
  static constexpr void write(auto &w, const std::bitset<N> &bs) {
    for (std::size_t i = 0; i < N; ++i) w.write_bool(bs.test(i));
  }
  static constexpr std::expected<std::bitset<N>, error> read(auto &r) {
    std::bitset<N> out{};
    for (std::size_t i = 0; i < N; ++i) {
      auto b = r.read_bool();
      if (!b) return std::unexpected(b.error());
      out.set(i, *b);
    }
    return out;
  }
  static consteval std::uint64_t hash() { return 0xB175E700ull ^ N; }
};

template <>
struct codec<shapes::FixedPoint> {
  struct rule_type {
    unsigned bits = 16;
    friend constexpr bool operator==(const rule_type &, const rule_type &) = default;
  };
  static constexpr void write(auto &w, const shapes::FixedPoint &v, const rule_type &rule) {
    w.write_bits(static_cast<std::uint64_t>(v.raw), rule.bits);
  }
  static constexpr std::expected<shapes::FixedPoint, error> read(auto &r, const rule_type &rule) {
    auto raw = r.read_bits(rule.bits);
    if (!raw) return std::unexpected(raw.error());
    std::uint64_t u = *raw;
    if (rule.bits < 64u && (u & (std::uint64_t{1} << (rule.bits - 1u)))) {
      u |= (~std::uint64_t{0} << rule.bits);
    }
    return shapes::FixedPoint{static_cast<std::int32_t>(static_cast<std::int64_t>(u))};
  }
  static consteval std::uint64_t hash(const rule_type &rule) { return 0xF1ED0000ull ^ rule.bits; }
};

template <>
struct codec<shapes::MiniJson> {
  struct rule_type {
    std::size_t max_len = 256;
    friend constexpr bool operator==(const rule_type &, const rule_type &) = default;
  };
  static constexpr void write(auto &w, const shapes::MiniJson &v, const rule_type &) {
    auto out = w.byte_iterator();
    auto emit = [&](std::string_view s) { for (char c : s) *out++ = c; };
    emit("{\"k\":\"");
    emit(v.key);
    emit("\",\"n\":");
    std::int32_t n = v.num;
    if (n < 0) { *out++ = '-'; n = -n; }
    char digs[12]{};
    int k = 0;
    do { digs[k++] = static_cast<char>('0' + (n % 10)); n /= 10; } while (n > 0);
    while (k > 0) *out++ = digs[--k];
    *out++ = '}';
    *out++ = '\0';
  }
  static constexpr std::expected<shapes::MiniJson, error> read(auto &r, const rule_type &rule) {
    auto parse = [](std::string_view sv) -> std::expected<shapes::MiniJson, error> {
      if (!sv.starts_with("{\"k\":\"")) return std::unexpected(error{error_kind::custom, 0});
      sv.remove_prefix(6);
      auto q = sv.find("\",\"n\":");
      if (q == std::string_view::npos) return std::unexpected(error{error_kind::custom, 0});
      std::string key(sv.substr(0, q));
      sv.remove_prefix(q + 6);
      if (sv.empty() || sv.back() != '}') return std::unexpected(error{error_kind::custom, 0});
      sv.remove_suffix(1);
      bool neg = false;
      if (!sv.empty() && sv.front() == '-') { neg = true; sv.remove_prefix(1); }
      std::int32_t num = 0;
      for (char c : sv) {
        if (c < '0' || c > '9') return std::unexpected(error{error_kind::custom, 0});
        num = num * 10 + (c - '0');
      }
      return shapes::MiniJson{std::move(key), neg ? -num : num};
    };
    using Src = typename std::remove_cvref_t<decltype(r)>::source_type;
    if constexpr (Src::has_char_objects || (Src::is_contiguous && has_start_lifetime_as)) {
      auto sv = r.read_until_nul_view(rule.max_len);
      if (!sv) return std::unexpected(sv.error());
      return parse(*sv);
    } else {
      auto s = r.read_until_nul(rule.max_len);
      if (!s) return std::unexpected(s.error());
      return parse(*s);
    }
  }
  static consteval std::uint64_t hash(const rule_type &rule) { return 0x4A534F4E00ull ^ rule.max_len; }
};

} // namespace bolt

namespace shapes {
consteval auto bolt_schema(bolt::type<GainMsg>) {
  return bolt::schema<GainMsg>().field<"gain">({.bits = 10});
}
} // namespace shapes

namespace {

using namespace shapes;

consteval bool constexpr_views_and_json() {
  std::array<char, 64> cbuf{};
  CharViewPacket vp{7, "caplet/seL4"};
  auto n = bolt::write_into(std::span<char>(cbuf), vp);
  if (!n) return false;
  auto gv = bolt::try_read<CharViewPacket>(std::span<const char>(cbuf.data(), *n));
  if (!gv || *gv != vp) return false;
  if (gv->topic.data() < cbuf.data() || gv->topic.data() >= cbuf.data() + *n) return false;

  JsonPacket jp{{5}, {"temp", -12}};
  auto jn = bolt::write_into(std::span<char>(cbuf), jp);
  if (!jn) return false;
  auto gj = bolt::try_read<JsonPacket>(std::span<const char>(cbuf.data(), *jn));
  return gj.has_value() && *gj == jp;
}
static_assert(constexpr_views_and_json());

TEST(Ext, AdlCustomCodecAndProxyAndBitset) {
  CustomToken tok{0xABCu, 0xDu};
  auto tb = bolt::write(tok);
  ASSERT_EQ(tb.size(), 2u);
  auto tgot = bolt::try_read<CustomToken>(tb);
  ASSERT_TRUE(tgot);
  EXPECT_EQ(*tgot, tok);

  GainMsg gm{{-123}, {8448}, std::bitset<6>(0b101101)};
  EXPECT_EQ(bolt::encoded_bits(gm), 32u); // 10 + 16 + 6
  auto gb = bolt::write(gm);
  ASSERT_EQ(gb.size(), 4u);
  auto ggot = bolt::try_read<GainMsg>(gb);
  ASSERT_TRUE(ggot);
  EXPECT_EQ(*ggot, gm);

  GainMsg bad_port{{10}, {0}, {}};
  EXPECT_FALSE(bolt::try_write(bad_port));
}

TEST(Ext, SinglePassNulTerminatedJsonOnSpanAndIstream) {
  JsonPacket jp{{6}, {"co2", 640}};
  auto s = bolt::try_write_string(jp);
  ASSERT_TRUE(s);

  auto g1 = bolt::try_read<JsonPacket>(std::span<const char>(s->data(), s->size()));
  ASSERT_TRUE(g1);
  EXPECT_EQ(*g1, jp);

  std::istringstream iss(*s);
  auto g2 = bolt::try_read<JsonPacket>(std::istreambuf_iterator<char>(iss), std::istreambuf_iterator<char>{});
  ASSERT_TRUE(g2);
  EXPECT_EQ(*g2, jp);
}

TEST(Ext, InputRangeAndZeroCopyByteSpan) {
  std::array<std::byte, 4> pay{std::byte{0xCA}, std::byte{0xFE}, std::byte{0xBA}, std::byte{0xBE}};
  ByteViewPacket bp{9, pay};
  std::array<std::byte, 32> buf{};
  auto n = bolt::write_into(std::span<std::byte>(buf), bp);
  ASSERT_TRUE(n);
  auto got = bolt::try_read<ByteViewPacket>(std::span<const std::byte>(buf.data(), *n));
  ASSERT_TRUE(got);
  EXPECT_EQ(got->version.value, 9u);
  EXPECT_EQ(got->payload.size(), 4u);
  EXPECT_GE(got->payload.data(), buf.data());
  EXPECT_LT(got->payload.data(), buf.data() + *n);

  std::vector<std::string> words{"tor", "i2pd", "yggdrasil", "monero"};
  auto enc = bolt::write(words);
  std::forward_list<std::byte> flist(enc.begin(), enc.end());
  auto decoded = bolt::try_read<std::vector<std::string>>(flist);
  ASSERT_TRUE(decoded);
  EXPECT_EQ(*decoded, words);
}

TEST(Ext, ReadDirectlyFromStringStringViewVectorCharUint8) {
  std::vector<std::string> orig{"seL4", "Guix", "Skia", "Caplet"};
  auto str = bolt::try_write_string(orig);
  ASSERT_TRUE(str);

  // 1. std::string directly
  auto from_str = bolt::try_read<std::vector<std::string>>(*str);
  ASSERT_TRUE(from_str);
  EXPECT_EQ(*from_str, orig);

  // 2. std::string_view directly (also supports zero-copy std::string_view fields!)
  std::string_view sv = *str;
  auto from_sv = bolt::try_read<std::vector<std::string_view>>(sv);
  ASSERT_TRUE(from_sv);
  ASSERT_EQ(from_sv->size(), orig.size());
  EXPECT_EQ((*from_sv)[0], "seL4");
  EXPECT_GE((*from_sv)[0].data(), sv.data());
  EXPECT_LT((*from_sv)[0].data(), sv.data() + sv.size());

  // 3. std::vector<char> directly
  std::vector<char> vc(str->begin(), str->end());
  auto from_vc = bolt::try_read<std::vector<std::string>>(vc);
  ASSERT_TRUE(from_vc);
  EXPECT_EQ(*from_vc, orig);

  // 4. std::vector<std::uint8_t> directly
  std::vector<std::uint8_t> vu;
  for (char c : *str) vu.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(c)));
  auto from_vu = bolt::try_read<std::vector<std::string>>(vu);
  ASSERT_TRUE(from_vu);
  EXPECT_EQ(*from_vu, orig);

  // 5. std::list<char> directly (non-contiguous input_range)
  std::list<char> lc(str->begin(), str->end());
  auto from_lc = bolt::try_read<std::vector<std::string>>(lc);
  ASSERT_TRUE(from_lc);
  EXPECT_EQ(*from_lc, orig);
}

} // namespace
