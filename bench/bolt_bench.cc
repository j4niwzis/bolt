// SPDX-License-Identifier: AGPL-3.0-only
import std;
import bolt;

namespace {

struct SensorFrame {
  bool valid;
  bolt::bits<3, std::uint8_t> channel;
  bolt::ranged<0, 100, std::uint8_t> battery;
  std::uint32_t seq;
  float temp;
};

struct UiWidget {
  bolt::bits<4, std::uint8_t> kind;
  bool visible;
  bool focused;
  bolt::bits<10, std::int16_t> x;
  bolt::bits<10, std::int16_t> y;
  bolt::bits<10, std::uint16_t> w;
  bolt::bits<10, std::uint16_t> h;
  bolt::fixed<std::uint32_t> bg;
  std::pmr::string text;
};

struct UiFrame {
  std::uint32_t frame_id;
  std::pmr::vector<UiWidget> widgets;
};

template <class T>
void do_not_optimize(const T &x) {
  asm volatile("" : : "r,m"(x) : "memory");
}

template <class Fn>
double bench_gbps(std::string_view name, std::size_t bytes_per_iter, int iters, Fn &&fn) {
  // Warmup
  for (int i = 0; i < 3; ++i) fn();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  double gbps = (static_cast<double>(bytes_per_iter) * iters) / (sec * 1e9);
  double us = (sec * 1e6) / iters;
  std::printf("%-34.*s  %7.2f GB/s   (%7.1f us/iter, %zu B)\n",
              static_cast<int>(name.size()), name.data(), gbps, us, bytes_per_iter);
  return gbps;
}

} // namespace

int main() {
  // 1. Bit-packed struct array (10,000 frames)
  std::vector<SensorFrame> frames;
  frames.reserve(10000);
  for (std::uint32_t i = 0; i < 10000; ++i) {
    frames.push_back(SensorFrame{
        (i & 1u) != 0,
        static_cast<std::uint8_t>(i & 7u),
        static_cast<std::uint8_t>(i % 101u),
        i * 3u,
        20.0f + static_cast<float>(i % 40) * 0.25f,
    });
  }
  auto frames_wire = bolt::write(frames);
  std::vector<std::byte> scratch(frames_wire.size() + 64);

  bench_gbps("1a. bit-packed structs encode", frames_wire.size(), 400, [&] {
    auto n = bolt::write_into(std::span<std::byte>(scratch), frames);
    do_not_optimize(n);
  });
  bench_gbps("1b. bit-packed structs decode", frames_wire.size(), 400, [&] {
    auto r = bolt::try_read<std::vector<SensorFrame>>(frames_wire);
    do_not_optimize(r);
  });

  // 2. Dense vector<fixed<uint32_t>> (65536 elems = 256 KB)
  std::vector<bolt::fixed<std::uint32_t>> u32s(65536);
  for (std::size_t i = 0; i < u32s.size(); ++i) u32s[i] = static_cast<std::uint32_t>(i * 2654435761u);
  auto u32s_wire = bolt::write(u32s);
  scratch.resize(u32s_wire.size() + 64);

  bench_gbps("2a. vec<fixed<u32>> encode", u32s_wire.size(), 400, [&] {
    auto n = bolt::write_into(std::span<std::byte>(scratch), u32s);
    do_not_optimize(n);
  });
  bench_gbps("2b. vec<fixed<u32>> decode", u32s_wire.size(), 400, [&] {
    auto r = bolt::try_read<std::vector<bolt::fixed<std::uint32_t>>>(u32s_wire);
    do_not_optimize(r);
  });

  // 3. Dense vector<float> (65536 elems = 256 KB, finite checked)
  std::vector<float> flts(65536);
  for (std::size_t i = 0; i < flts.size(); ++i) flts[i] = static_cast<float>(i) * 0.125f - 100.0f;
  auto flts_wire = bolt::write(flts);
  scratch.resize(flts_wire.size() + 64);

  bench_gbps("3a. vec<float> encode", flts_wire.size(), 400, [&] {
    auto n = bolt::write_into(std::span<std::byte>(scratch), flts);
    do_not_optimize(n);
  });
  bench_gbps("3b. vec<float> decode", flts_wire.size(), 400, [&] {
    auto r = bolt::try_read<std::vector<float>>(flts_wire);
    do_not_optimize(r);
  });

  // 4. Dense vector<uint32_t> varint (65536 elems: 80% 1-byte, 20% 2-byte)
  std::vector<std::uint32_t> varints(65536);
  for (std::size_t i = 0; i < varints.size(); ++i) {
    varints[i] = (i % 5 == 0) ? static_cast<std::uint32_t>(128 + (i % 16000)) : static_cast<std::uint32_t>(i % 128);
  }
  auto var_wire = bolt::write(varints);
  scratch.resize(var_wire.size() + 64);

  bench_gbps("4a. vec<u32> varint encode", var_wire.size(), 400, [&] {
    auto n = bolt::write_into(std::span<std::byte>(scratch), varints);
    do_not_optimize(n);
  });
  bench_gbps("4b. vec<u32> varint decode", var_wire.size(), 400, [&] {
    auto r = bolt::try_read<std::vector<std::uint32_t>>(var_wire);
    do_not_optimize(r);
  });

  // 5. UTF-8 string (256 KB ASCII text) + zero-copy string_view
  std::string text;
  text.reserve(256 * 1024);
  while (text.size() < 256 * 1024) text += "caplet-v0.8/seL4/guix/skiff.wire/monero/tor/yggdrasil ";
  text.resize(256 * 1024);
  auto text_wire = bolt::try_write_string(text).value();
  std::string char_scratch(text_wire.size() + 64, '\0');

  bench_gbps("5a. 256KB UTF-8 str encode", text_wire.size(), 500, [&] {
    auto n = bolt::write_into(std::span<char>(char_scratch), text);
    do_not_optimize(n);
  });
  bench_gbps("5b. 256KB UTF-8 str decode", text_wire.size(), 500, [&] {
    auto r = bolt::try_read<std::string>(text_wire);
    do_not_optimize(r);
  });
  bench_gbps("5c. 256KB UTF-8 sv zero-copy", text_wire.size(), 1000, [&] {
    auto r = bolt::try_read<std::string_view>(text_wire);
    do_not_optimize(r);
  });

  // 6. Raw bytes (256 KB)
  std::vector<std::byte> blob(256 * 1024, std::byte{0x5A});
  auto blob_wire = bolt::write(blob);
  scratch.resize(blob_wire.size() + 64);

  bench_gbps("6a. 256KB raw bytes encode", blob_wire.size(), 500, [&] {
    auto n = bolt::write_into(std::span<std::byte>(scratch), blob);
    do_not_optimize(n);
  });
  bench_gbps("6b. 256KB raw bytes decode", blob_wire.size(), 500, [&] {
    auto r = bolt::try_read<std::vector<std::byte>>(blob_wire);
    do_not_optimize(r);
  });

  // 7. Realistic skiff.wire UI frame (512 widgets on PMR stack arena)
  std::vector<std::byte> pmr_src_buf(256 * 1024);
  std::pmr::monotonic_buffer_resource pmr_src(pmr_src_buf.data(), pmr_src_buf.size());
  UiFrame frame{42u, std::pmr::vector<UiWidget>(&pmr_src)};
  frame.widgets.reserve(512);
  for (int i = 0; i < 512; ++i) {
    frame.widgets.push_back(UiWidget{
        static_cast<std::uint8_t>(i & 15),
        true,
        i == 0,
        static_cast<std::int16_t>((i * 17) % 368),
        static_cast<std::int16_t>((i * 11) % 208),
        static_cast<std::uint16_t>(48 + (i % 64)),
        static_cast<std::uint16_t>(20 + (i % 24)),
        0xFF1E222Au,
        std::pmr::string("Widget #12345 Caplet", &pmr_src),
    });
  }
  auto ui_wire = bolt::write(frame);
  std::vector<std::byte> pmr_dst_buf(256 * 1024);
  scratch.resize(ui_wire.size() + 64);

  bench_gbps("7a. skiff.wire 512w encode", ui_wire.size(), 1000, [&] {
    auto n = bolt::write_into(std::span<std::byte>(scratch), frame);
    do_not_optimize(n);
  });
  bench_gbps("7b. skiff.wire 512w PMR decode", ui_wire.size(), 1000, [&] {
    std::pmr::monotonic_buffer_resource arena(pmr_dst_buf.data(), pmr_dst_buf.size(), std::pmr::null_memory_resource());
    auto r = bolt::try_read<UiFrame>(ui_wire, &arena);
    do_not_optimize(r);
  });

  return 0;
}
