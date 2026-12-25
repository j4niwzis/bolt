// SPDX-License-Identifier: AGPL-3.0-only
import std;
import splice;
import bolt;
import gtest;

#include "gtest/gtest-macros.h"

namespace pmr_shapes {

struct PmrWireNode {
  bolt::bits<4, std::uint8_t> kind;
  std::pmr::string name;
  std::pmr::vector<std::byte> blob;
  std::pmr::map<std::pmr::string, std::pmr::vector<std::pmr::string>> attrs;
  spl::variant<std::pmr::string, std::pmr::vector<std::int32_t>> extra;
  std::pmr::vector<PmrWireNode> children;

  friend bool operator==(const PmrWireNode &, const PmrWireNode &) = default;
};

struct CountingState {
  std::size_t allocations = 0;
  std::size_t bytes = 0;
};

// Stateful, NON-default-constructible standard C++ allocator.
template <class T>
class CountingAlloc {
public:
  using value_type = T;
  CountingState *state;

  explicit CountingAlloc(CountingState *s) noexcept : state(s) {}
  template <class U>
  CountingAlloc(const CountingAlloc<U> &other) noexcept : state(other.state) {}

  [[nodiscard]] T *allocate(std::size_t n) {
    ++state->allocations;
    state->bytes += n * sizeof(T);
    return std::allocator<T>{}.allocate(n);
  }
  void deallocate(T *p, std::size_t n) noexcept { std::allocator<T>{}.deallocate(p, n); }

  template <class U>
  friend bool operator==(const CountingAlloc &a, const CountingAlloc<U> &b) noexcept {
    return a.state == b.state;
  }
};

using CStr = std::basic_string<char, std::char_traits<char>, CountingAlloc<char>>;
using CVecStr = std::vector<CStr, CountingAlloc<CStr>>;
using CMap = std::map<CStr, CVecStr, std::less<CStr>, CountingAlloc<std::pair<const CStr, CVecStr>>>;

struct CustomDoc {
  std::uint32_t id;
  CStr title;
  CVecStr tags;
  CMap sections;

  friend bool operator==(const CustomDoc &, const CustomDoc &) = default;
};

// Distinct non-scoped allocator types for mixed-allocator per-field test.
template <int Tag, class T>
class TaggedAlloc {
public:
  using value_type = T;
  template <class U>
  struct rebind {
    using other = TaggedAlloc<Tag, U>;
  };
  CountingState *state;

  explicit TaggedAlloc(CountingState *s) noexcept : state(s) {}
  template <class U>
  TaggedAlloc(const TaggedAlloc<Tag, U> &other) noexcept : state(other.state) {}

  [[nodiscard]] T *allocate(std::size_t n) {
    ++state->allocations;
    state->bytes += n * sizeof(T);
    return std::allocator<T>{}.allocate(n);
  }
  void deallocate(T *p, std::size_t n) noexcept { std::allocator<T>{}.deallocate(p, n); }

  template <class U>
  friend bool operator==(const TaggedAlloc &a, const TaggedAlloc<Tag, U> &b) noexcept {
    return a.state == b.state;
  }
};

using Str1 = std::basic_string<char, std::char_traits<char>, TaggedAlloc<1, char>>;
using Str2 = std::basic_string<char, std::char_traits<char>, TaggedAlloc<2, char>>;
using Str3 = std::basic_string<char, std::char_traits<char>, TaggedAlloc<3, char>>;
using VecOfStr2 = std::vector<Str2, TaggedAlloc<4, Str2>>;
using Map12 = std::map<Str1, Str3, std::less<Str1>, TaggedAlloc<5, std::pair<const Str1, Str3>>>;

struct HeterogeneousPacket {
  Str1 header;
  VecOfStr2 items;
  Map12 headers;
  std::pmr::string note;

  friend bool operator==(const HeterogeneousPacket &, const HeterogeneousPacket &) = default;
};

struct Meta {
  std::pmr::string author;
  std::pmr::string license;
  friend bool operator==(const Meta &, const Meta &) = default;
};

struct Section {
  std::pmr::string label;
  std::pmr::vector<std::pmr::string> tags;
  friend bool operator==(const Section &, const Section &) = default;
};

struct Article {
  Meta meta;
  std::pmr::vector<Section> sections;
  friend bool operator==(const Article &, const Article &) = default;
};

} // namespace pmr_shapes

namespace {

using namespace pmr_shapes;

void assert_all_pmr_resources(const PmrWireNode &n, std::pmr::memory_resource *expected) {
  EXPECT_EQ(n.name.get_allocator().resource(), expected);
  EXPECT_EQ(n.blob.get_allocator().resource(), expected);
  EXPECT_EQ(n.attrs.get_allocator().resource(), expected);
  for (const auto &[k, vec] : n.attrs) {
    EXPECT_EQ(k.get_allocator().resource(), expected);
    EXPECT_EQ(vec.get_allocator().resource(), expected);
    for (const auto &item : vec) {
      EXPECT_EQ(item.get_allocator().resource(), expected);
    }
  }
  if (n.extra.index() == 0u) {
    EXPECT_EQ(spl::get<0>(n.extra).get_allocator().resource(), expected);
  } else {
    EXPECT_EQ(spl::get<1>(n.extra).get_allocator().resource(), expected);
  }
  EXPECT_EQ(n.children.get_allocator().resource(), expected);
  for (const auto &ch : n.children) {
    assert_all_pmr_resources(ch, expected);
  }
}

PmrWireNode build_sample_tree(std::pmr::memory_resource *mr) {
  std::pmr::polymorphic_allocator<std::byte> pa(mr);

  PmrWireNode leaf{
      {3},
      std::pmr::string("leaf-node-with-long-heap-name-0123456789", mr),
      std::pmr::vector<std::byte>({std::byte{0xDE}, std::byte{0xAD}, std::byte{0xBE}, std::byte{0xEF}}, mr),
      std::pmr::map<std::pmr::string, std::pmr::vector<std::pmr::string>>(mr),
      spl::variant<std::pmr::string, std::pmr::vector<std::int32_t>>(
          std::in_place_index<1>, std::pmr::vector<std::int32_t>({10, -20, 300, -4000}, mr)),
      std::pmr::vector<PmrWireNode>(mr),
  };
  leaf.attrs.emplace(
      std::pmr::string("service-endpoint-name-long", mr),
      std::pmr::vector<std::pmr::string>(
          {std::pmr::string("tor-hidden-service-v3-address-long", mr),
           std::pmr::string("yggdrasil-ipv6-address-long-string", mr)},
          mr));

  PmrWireNode root{
      {1},
      std::pmr::string("caplet-root-ui-scene-tree-long-name", mr),
      std::pmr::vector<std::byte>({std::byte{0x01}, std::byte{0x02}, std::byte{0x03}}, mr),
      std::pmr::map<std::pmr::string, std::pmr::vector<std::pmr::string>>(mr),
      spl::variant<std::pmr::string, std::pmr::vector<std::int32_t>>(
          std::in_place_index<0>, std::pmr::string("variant-string-exceeding-sso-threshold-12345", mr)),
      std::pmr::vector<PmrWireNode>(mr),
  };
  root.attrs.emplace(
      std::pmr::string("stack-components-long-key", mr),
      std::pmr::vector<std::pmr::string>(
          {std::pmr::string("seL4-microkernel-capability-space", mr),
           std::pmr::string("gnu-guix-reproducible-packages", mr)},
          mr));
  root.children.push_back(std::move(leaf));
  (void)pa;
  return root;
}

TEST(Allocators, StackOnlyPmrArenaPropagatesRecursively) {
  // Upstream is null_memory_resource(): ANY overflow throws std::bad_alloc.
  alignas(std::max_align_t) std::array<std::byte, 64 * 1024> src_buf{};
  std::pmr::monotonic_buffer_resource src_arena(src_buf.data(), src_buf.size(), std::pmr::null_memory_resource());
  PmrWireNode orig = build_sample_tree(&src_arena);

  alignas(std::max_align_t) std::array<std::byte, 64 * 1024> wire_buf{};
  std::pmr::monotonic_buffer_resource wire_arena(wire_buf.data(), wire_buf.size(), std::pmr::null_memory_resource());
  auto wire = bolt::try_write(orig, &wire_arena);
  ASSERT_TRUE(wire);
  EXPECT_EQ(wire->get_allocator().resource(), &wire_arena);

  // Decode into a completely separate stack-only arena via memory_resource*.
  alignas(std::max_align_t) std::array<std::byte, 64 * 1024> dst_buf{};
  std::pmr::monotonic_buffer_resource dst_arena(dst_buf.data(), dst_buf.size(), std::pmr::null_memory_resource());
  auto decoded = bolt::try_read<PmrWireNode>(*wire, &dst_arena);
  ASSERT_TRUE(decoded);
  EXPECT_EQ(*decoded, orig);
  assert_all_pmr_resources(*decoded, &dst_arena);

  // Also test passing polymorphic_allocator directly + try_read_prefix.
  alignas(std::max_align_t) std::array<std::byte, 64 * 1024> pa_buf{};
  std::pmr::monotonic_buffer_resource pa_arena(pa_buf.data(), pa_buf.size(), std::pmr::null_memory_resource());
  std::pmr::polymorphic_allocator<std::byte> pa(&pa_arena);
  auto pref = bolt::try_read_prefix<PmrWireNode>(*wire, pa);
  ASSERT_TRUE(pref);
  EXPECT_TRUE(pref->rest.empty());
  EXPECT_EQ(pref->value, orig);
  assert_all_pmr_resources(pref->value, &pa_arena);

  // Also test streaming input_iterator (std::istreambuf_iterator) + PMR!
  auto wire_str = bolt::try_write_string(orig, &wire_arena);
  ASSERT_TRUE(wire_str);
  EXPECT_EQ(wire_str->get_allocator().resource(), &wire_arena);
  std::istringstream iss(std::string(wire_str->data(), wire_str->size()));
  alignas(std::max_align_t) std::array<std::byte, 64 * 1024> stream_buf{};
  std::pmr::monotonic_buffer_resource stream_arena(stream_buf.data(), stream_buf.size(), std::pmr::null_memory_resource());
  auto from_stream = bolt::try_read<PmrWireNode>(
      std::istreambuf_iterator<char>(iss), std::istreambuf_iterator<char>{}, &stream_arena);
  ASSERT_TRUE(from_stream);
  EXPECT_EQ(*from_stream, orig);
  assert_all_pmr_resources(*from_stream, &stream_arena);
}

TEST(Allocators, NonDefaultConstructibleStatefulAllocatorRebindsEverywhere) {
  CountingState build_state{};
  CountingAlloc<std::byte> ba(&build_state);

  CustomDoc orig{
      42u,
      CStr("a-very-long-title-string-that-definitely-bypasses-sso", ba),
      CVecStr({CStr("tag-one-long-heap-allocation-string", ba),
               CStr("tag-two-long-heap-allocation-string", ba)},
              ba),
      CMap(ba),
  };
  orig.sections.emplace(
      CStr("section-alpha-long-key-string-0123456789", ba),
      CVecStr({CStr("item-alpha-one-long-value-string-0123456789", ba),
               CStr("item-alpha-two-long-value-string-0123456789", ba)},
              ba));

  CountingState write_state{};
  auto wire = bolt::write(orig, CountingAlloc<std::byte>(&write_state));
  EXPECT_GT(write_state.allocations, 0u);
  EXPECT_EQ(wire.get_allocator().state, &write_state);

  CountingState read_state{};
  auto got = bolt::try_read<CustomDoc>(wire, CountingAlloc<std::byte>(&read_state));
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, orig);
  EXPECT_GT(read_state.allocations, 0u);
  EXPECT_EQ(got->title.get_allocator().state, &read_state);
  EXPECT_EQ(got->tags.get_allocator().state, &read_state);
  for (const auto &t : got->tags) EXPECT_EQ(t.get_allocator().state, &read_state);
  EXPECT_EQ(got->sections.get_allocator().state, &read_state);
  for (const auto &[k, v] : got->sections) {
    EXPECT_EQ(k.get_allocator().state, &read_state);
    EXPECT_EQ(v.get_allocator().state, &read_state);
    for (const auto &item : v) EXPECT_EQ(item.get_allocator().state, &read_state);
  }
}

TEST(Allocators, PerFieldPmrArenasWithVariantAndSelfRecursion) {
  alignas(std::max_align_t) std::array<std::byte, 64 * 1024> src_buf{};
  std::pmr::monotonic_buffer_resource src_arena(src_buf.data(), src_buf.size(), std::pmr::null_memory_resource());
  PmrWireNode orig = build_sample_tree(&src_arena);
  auto wire = bolt::write(orig);

  // Separate stack-only arenas for each field + each variant alternative + recursive children!
  alignas(std::max_align_t) std::array<std::byte, 16 * 1024> b_def{}, b_name{}, b_blob{}, b_attrs{}, b_v0{}, b_v1{}, b_kids{};
  std::pmr::monotonic_buffer_resource a_def(b_def.data(), b_def.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_name(b_name.data(), b_name.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_blob(b_blob.data(), b_blob.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_attrs(b_attrs.data(), b_attrs.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_v0(b_v0.data(), b_v0.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_v1(b_v1.data(), b_v1.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_kids(b_kids.data(), b_kids.size(), std::pmr::null_memory_resource());

  using ExtraVar = spl::variant<std::pmr::string, std::pmr::vector<std::int32_t>>;
  auto plan = bolt::allocs<PmrWireNode>(&a_def)
                  .field<"name">(&a_name)
                  .field<"blob">(&a_blob)
                  .field<"attrs">(&a_attrs)
                  .field<"extra">(bolt::variant_alloc<ExtraVar>(&a_def).alt<0>(&a_v0).alt<1>(&a_v1))
                  .field<"children">(bolt::seq_alloc(&a_kids, bolt::self_alloc));

  auto decoded = bolt::try_read<PmrWireNode>(wire, plan);
  ASSERT_TRUE(decoded);
  EXPECT_EQ(*decoded, orig);

  // Verify root node fields
  EXPECT_EQ(decoded->name.get_allocator().resource(), &a_name);
  EXPECT_EQ(decoded->blob.get_allocator().resource(), &a_blob);
  EXPECT_EQ(decoded->attrs.get_allocator().resource(), &a_attrs);
  ASSERT_EQ(decoded->extra.index(), 0u);
  EXPECT_EQ(spl::get<0>(decoded->extra).get_allocator().resource(), &a_v0);
  EXPECT_EQ(decoded->children.get_allocator().resource(), &a_kids);

  // Verify recursive child ALSO received the exact same per-field arenas via bolt::self_alloc!
  ASSERT_EQ(decoded->children.size(), 1u);
  const auto &leaf = decoded->children[0];
  EXPECT_EQ(leaf.name.get_allocator().resource(), &a_name);
  EXPECT_EQ(leaf.blob.get_allocator().resource(), &a_blob);
  EXPECT_EQ(leaf.attrs.get_allocator().resource(), &a_attrs);
  ASSERT_EQ(leaf.extra.index(), 1u);
  EXPECT_EQ(spl::get<1>(leaf.extra).get_allocator().resource(), &a_v1);
  EXPECT_EQ(leaf.children.get_allocator().resource(), &a_kids);
}

TEST(Allocators, NestedDottedPathPerFieldArenas) {
  alignas(std::max_align_t) std::array<std::byte, 32 * 1024> src_buf{};
  std::pmr::monotonic_buffer_resource src_arena(src_buf.data(), src_buf.size(), std::pmr::null_memory_resource());
  Article orig{
      Meta{std::pmr::string("long-author-name-for-heap-allocation-0123", &src_arena),
           std::pmr::string("AGPL-3.0-only-with-full-long-license-text", &src_arena)},
      std::pmr::vector<Section>(&src_arena),
  };
  orig.sections.push_back(Section{
      std::pmr::string("section-one-long-label-0123456789", &src_arena),
      std::pmr::vector<std::pmr::string>(
          {std::pmr::string("tag-sel4-long-string-0123456789", &src_arena),
           std::pmr::string("tag-guix-long-string-0123456789", &src_arena)},
          &src_arena),
  });
  auto wire = bolt::write(orig);

  alignas(std::max_align_t) std::array<std::byte, 16 * 1024> b_def{}, b_auth{}, b_lic{}, b_secv{}, b_lbl{}, b_tags{};
  std::pmr::monotonic_buffer_resource a_def(b_def.data(), b_def.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_auth(b_auth.data(), b_auth.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_lic(b_lic.data(), b_lic.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_secv(b_secv.data(), b_secv.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_lbl(b_lbl.data(), b_lbl.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource a_tags(b_tags.data(), b_tags.size(), std::pmr::null_memory_resource());

  auto plan = bolt::allocs<Article>(&a_def)
                  .field<"meta.author">(&a_auth)
                  .field<"meta.license">(&a_lic)
                  .field<"sections">(bolt::seq_alloc(&a_secv, &a_def))
                  .field<"sections.label">(&a_lbl)
                  .field<"sections.tags">(&a_tags);

  auto got = bolt::try_read<Article>(wire, plan);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, orig);
  EXPECT_EQ(got->meta.author.get_allocator().resource(), &a_auth);
  EXPECT_EQ(got->meta.license.get_allocator().resource(), &a_lic);
  EXPECT_EQ(got->sections.get_allocator().resource(), &a_secv);
  ASSERT_EQ(got->sections.size(), 1u);
  EXPECT_EQ(got->sections[0].label.get_allocator().resource(), &a_lbl);
  EXPECT_EQ(got->sections[0].tags.get_allocator().resource(), &a_tags);
  for (const auto &t : got->sections[0].tags) {
    EXPECT_EQ(t.get_allocator().resource(), &a_tags);
  }
}

TEST(Allocators, HeterogeneousDistinctAllocatorTypesInOneStruct) {
  CountingState b1{}, b2{}, b3{}, b4{}, b5{};
  alignas(std::max_align_t) std::array<std::byte, 16 * 1024> b_pmr_src{}, b_pmr_dst{};
  std::pmr::monotonic_buffer_resource pmr_src(b_pmr_src.data(), b_pmr_src.size(), std::pmr::null_memory_resource());
  std::pmr::monotonic_buffer_resource pmr_dst(b_pmr_dst.data(), b_pmr_dst.size(), std::pmr::null_memory_resource());

  HeterogeneousPacket orig{
      Str1("heterogeneous-header-string-long-0123456789", TaggedAlloc<1, char>(&b1)),
      VecOfStr2({Str2("item-one-long-heap-string-0123456789", TaggedAlloc<2, char>(&b2)),
                 Str2("item-two-long-heap-string-0123456789", TaggedAlloc<2, char>(&b2))},
                TaggedAlloc<4, Str2>(&b4)),
      Map12(TaggedAlloc<5, std::pair<const Str1, Str3>>(&b5)),
      std::pmr::string("pmr-note-string-long-enough-to-allocate", &pmr_src),
  };
  orig.headers.emplace(
      Str1("x-caplet-key-long-heap-string-0123456789", TaggedAlloc<1, char>(&b1)),
      Str3("x-caplet-val-long-heap-string-0123456789", TaggedAlloc<3, char>(&b3)));

  auto wire = bolt::write(orig);

  CountingState r_hdr{}, r_elem{}, r_vec{}, r_map{}, r_k{}, r_v{};
  // Named + seq_alloc + map_alloc + PMR all in one struct!
  auto plan = bolt::allocs<HeterogeneousPacket>()
                  .field<"header">(TaggedAlloc<1, char>(&r_hdr))
                  .field<"items">(bolt::seq_alloc(TaggedAlloc<4, std::byte>(&r_vec), TaggedAlloc<2, char>(&r_elem)))
                  .field<"headers">(bolt::map_alloc(TaggedAlloc<5, std::byte>(&r_map),
                                                    TaggedAlloc<1, char>(&r_k),
                                                    TaggedAlloc<3, char>(&r_v)))
                  .field<"note">(&pmr_dst);

  auto got = bolt::try_read<HeterogeneousPacket>(wire, plan);
  ASSERT_TRUE(got);
  EXPECT_EQ(*got, orig);
  EXPECT_EQ(got->header.get_allocator().state, &r_hdr);
  EXPECT_GT(r_hdr.allocations, 0u);
  EXPECT_EQ(got->items.get_allocator().state, &r_vec);
  EXPECT_GT(r_vec.allocations, 0u);
  for (const auto &it : got->items) EXPECT_EQ(it.get_allocator().state, &r_elem);
  EXPECT_GT(r_elem.allocations, 0u);
  EXPECT_EQ(got->headers.get_allocator().state, &r_map);
  EXPECT_GT(r_map.allocations, 0u);
  for (const auto &[k, v] : got->headers) {
    EXPECT_EQ(k.get_allocator().state, &r_k);
    EXPECT_EQ(v.get_allocator().state, &r_v);
  }
  EXPECT_GT(r_k.allocations, 0u);
  EXPECT_GT(r_v.allocations, 0u);
  EXPECT_EQ(got->note.get_allocator().resource(), &pmr_dst);

  // Also test positional .fields(...) shorthand!
  auto pos_plan = bolt::allocs<HeterogeneousPacket>().fields(
      TaggedAlloc<1, char>(&r_hdr),
      bolt::seq_alloc(TaggedAlloc<4, std::byte>(&r_vec), TaggedAlloc<2, char>(&r_elem)),
      bolt::map_alloc(TaggedAlloc<5, std::byte>(&r_map), TaggedAlloc<1, char>(&r_k), TaggedAlloc<3, char>(&r_v)),
      &pmr_dst);
  auto got2 = bolt::try_read<HeterogeneousPacket>(wire, pos_plan);
  ASSERT_TRUE(got2);
  EXPECT_EQ(*got2, orig);
}

} // namespace
