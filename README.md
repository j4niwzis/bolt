# bolt

Compact, canonical, bit-packed C++26 binary serialization library built as C++ modules (`import bolt;`).

## Features

- **Bit-level packing across nested aggregates** — 1-bit `bool`, `bolt::bits<N, T>`, `bolt::ranged<Min, Max, T>`, `bolt::fixed<T>`, native C++ bitfields, minimal-tag `std::variant` and `spl::variant`.
- **Declarative compile-time schemas** — `bolt::schema<T>` with `.field<"name">({...})`, dot-paths (`.field<"border.colour">({...})`), index rules (`.field<0>({...})`), recursive cycle breaking, and `consteval bolt::schema_hash<T>()`.
- **Strict C++26 object model** — zero `reinterpret_cast`, `std::string_view` zero-copy decoding gated on `__cpp_lib_start_lifetime_as` (or contiguous `char` buffers), full `constexpr`/`consteval` round-trip support.
- **Hardened canonical decoder** — rejects non-canonical padding bits, overlong varints, trailing bytes, invalid UTF-8, non-finite floats (by default), duplicate or unsorted `map` keys, excessive nesting depth, and OOM length bombs.
- **Single-pass streaming & chunked I/O** — reads directly from `std::string`, `std::string_view`, `std::vector<std::byte|char|uint8_t>`, `std::span`, arbitrary `std::input_iterator` / `std::ranges::input_range`, or `byte_chunk_producer` (`chunk_source`), and writes via `write_into`, `write_to`, `try_write`, and `byte_iterator()`.
- **Custom allocators & `std::pmr`** — uniform `std::pmr::memory_resource*`, `polymorphic_allocator`, stateful rebindable allocators, and per-field / per-container / per-variant runtime plans (`bolt::allocs<T>`, `bolt::seq_alloc`, `bolt::map_alloc`, `bolt::variant_alloc`, `bolt::self_alloc`).
- **Runtime SIMD kernels** — automatic x86-64 AVX2 dispatch (SSE2 fallback), ARM NEON, and 64-bit SWAR in a separate implementation unit (`src/simd.cc`), keeping `.pcm` files independent of target SIMD flags.

## Modules

- `bolt.bits` — canonical LSB-first `bit_writer` / `bit_reader`, sinks, sources, allocator helpers, limits & errors.
- `bolt.schema` — field wrappers, `schema<T>`, `schema_hash<T>()`, extension traits (`codec<T>`, `bolt_as`, `bolt_write`/`bolt_read`), and per-field allocator plans.
- `bolt.write` — `encoded_bits`, `encoded_size`, `write_into`, `write_to`, `try_write`, `try_write_string`, `write`.
- `bolt.read` — `try_read`, `try_read_prefix`, `read`.
- `bolt` — umbrella module re-exporting all partitions.

## Quick Example

```cpp
import std;
import bolt;

struct Packet {
  bool urgent;
  bolt::bits<3, std::uint8_t> channel;
  bolt::ranged<0, 100, std::uint8_t> battery;
  std::string topic;
};

int main() {
  Packet p{true, 5, 87, "caplet/radio"};
  auto wire = bolt::write(p);
  auto decoded = bolt::try_read<Packet>(wire);
}
```

## Build & Test

Requires CMake 4.3.4+ and Clang 23+ with `libc++` C++26 modules (`import std;`).

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## License

AGPL-3.0-only. See [LICENSE](LICENSE).
