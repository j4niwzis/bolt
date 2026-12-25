// SPDX-License-Identifier: AGPL-3.0-only
import std;
import bolt;
import gtest;

#include "gtest/gtest-macros.h"

namespace shapes {

struct Border {
  std::uint32_t colour = 0;
  float width = 1.0f;
  friend constexpr bool operator==(const Border &, const Border &) = default;
};

struct MiniSpec {
  bool fill = false;
  bool fillX = false;
  bool fillY = false;
  std::optional<float> width{};
  std::optional<float> height{};
  std::optional<float> cornerRadius{};
  std::optional<std::uint32_t> background{};
  std::optional<Border> border{};
  std::optional<bool> visible{};
  std::optional<bool> selected{};
  std::optional<bool> disabled{};
  std::vector<std::string> roles{};
  friend constexpr bool operator==(const MiniSpec &, const MiniSpec &) = default;
};

consteval auto bolt_schema(bolt::type<MiniSpec>) {
  return bolt::schema<MiniSpec>()
      .field<"background">({.bits = 32})
      .field<"cornerRadius">({.min = 0.0, .max = 64.0, .finite = true})
      .field<"border">({
          {.bits = 32},
          {.min = 0.0, .max = 16.0, .finite = true},
      })
      .field<"roles">({
          .max_len = 8,
          .each = {.max_len = 32, .utf8 = true},
      });
}

struct WireNode {
  std::uint8_t kind = 0;
  std::string label{};
  std::vector<WireNode> children{};
  friend constexpr bool operator==(const WireNode &, const WireNode &) = default;
};

consteval auto bolt_schema(bolt::type<WireNode>) {
  return bolt::schema<WireNode>()
      .field<"kind">({.bits = 4})
      .field<"label">({.max_len = 64})
      .field<"children">({.max_len = 32, .each = {.max_depth = 8}});
}

struct BinTree {
  std::int32_t val = 0;
  std::unique_ptr<BinTree> left{};
  std::unique_ptr<BinTree> right{};
};

struct NodeB;
struct NodeA {
  std::int16_t id = 0;
  std::vector<NodeB> kids{};
};
struct NodeB {
  bool flag = false;
  std::unique_ptr<NodeA> next{};
};

struct HashA { std::uint32_t x; };
struct HashB { std::uint32_t x; };
consteval auto bolt_schema(bolt::type<HashB>) {
  return bolt::schema<HashB>().field<"x">({.bits = 32});
}

} // namespace shapes

namespace {

using namespace shapes;

consteval bool constexpr_spec_and_tree() {
  MiniSpec sp;
  sp.fillX = true;
  sp.background = 0xFF151A22u;
  sp.cornerRadius = 14.0f;
  sp.border = Border{0xFF293442u, 2.0f};
  sp.roles = {"card", "accent"};
  auto b1 = bolt::try_write(sp);
  if (!b1) return false;
  auto g1 = bolt::try_read<MiniSpec>(std::span<const std::byte>(*b1));
  if (!g1 || *g1 != sp) return false;

  WireNode root{1, "root", {WireNode{2, "leaf", {}}}};
  auto b2 = bolt::try_write(root);
  if (!b2) return false;
  auto g2 = bolt::try_read<WireNode>(std::span<const std::byte>(*b2));
  return g2.has_value() && *g2 == root;
}
static_assert(constexpr_spec_and_tree());
static_assert(bolt::schema_hash<HashA>() != bolt::schema_hash<HashB>());
static_assert(bolt::schema_hash<NodeA>() != bolt::schema_hash<NodeB>());

bool eq_tree(const BinTree *a, const BinTree *b) {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return a->val == b->val && eq_tree(a->left.get(), b->left.get()) && eq_tree(a->right.get(), b->right.get());
}

TEST(Schema, OptionCNestedRulesOnMiniSpec) {
  MiniSpec sparse;
  sparse.fillX = true;
  sparse.background = 0xFF151A22u;
  sparse.cornerRadius = 14.0f;
  auto b_sparse = bolt::write(sparse);
  EXPECT_LE(b_sparse.size(), 12u);
  auto got = bolt::try_read<MiniSpec>(b_sparse);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, sparse);

  MiniSpec full = sparse;
  full.border = Border{0xFF293442u, 1.5f};
  full.visible = true;
  full.roles = {"card", "primary"};
  auto got_full = bolt::try_read<MiniSpec>(bolt::write(full));
  ASSERT_TRUE(got_full);
  EXPECT_EQ(*got_full, full);

  MiniSpec bad_w = full;
  bad_w.border->width = 20.0f; // > max 16.0
  EXPECT_FALSE(bolt::try_write(bad_w));
}

TEST(Schema, RecursiveWireNodeAndDepthGuard) {
  WireNode root{1, "root", {
      WireNode{2, "status", {}},
      WireNode{3, "card", {WireNode{4, "22:45", {}}}},
  }};
  auto bytes = bolt::write(root);
  auto got = bolt::try_read<WireNode>(bytes);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, root);

  auto too_deep = bolt::try_read<WireNode>(bytes, {.max_depth = 1});
  ASSERT_FALSE(too_deep);
  ASSERT_TRUE(too_deep.error().is<bolt::err::depth_limit_exceeded>());
  EXPECT_EQ(too_deep.error().as<bolt::err::depth_limit_exceeded>()->limit, 1u);
}

TEST(Schema, RecursiveUniquePtrAndMutualRecursion) {
  BinTree bt{10, std::make_unique<BinTree>(5, nullptr, nullptr),
                 std::make_unique<BinTree>(20, nullptr, nullptr)};
  auto got_bt = bolt::try_read<BinTree>(bolt::write(bt));
  ASSERT_TRUE(got_bt);
  EXPECT_TRUE(eq_tree(&bt, &*got_bt));

  NodeA a{42, {}};
  a.kids.push_back(NodeB{true, std::make_unique<NodeA>(NodeA{99, {}})});
  auto got_a = bolt::try_read<NodeA>(bolt::write(a));
  ASSERT_TRUE(got_a);
  EXPECT_EQ(got_a->id, 42);
  ASSERT_EQ(got_a->kids.size(), 1u);
  EXPECT_TRUE(got_a->kids[0].flag);
  ASSERT_NE(got_a->kids[0].next, nullptr);
  EXPECT_EQ(got_a->kids[0].next->id, 99);
}

} // namespace
