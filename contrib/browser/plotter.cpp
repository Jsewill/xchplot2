// A small standalone practice file or a streamed member for the native pool.
#include "host/BrowserFragments.hpp"
#include "host/CpuReplay.hpp"
#include "plot/PlotFile.hpp"

#include <array>
#include <charconv>
#include <cstdio>
#include <emscripten.h>
#include <string>
#include <string_view>

// The dedicated worker blocks for the receiver's acknowledgement. Keep
// just this frame alive and use unsigned addresses above the wasm32 midpoint.
EM_JS(void, send_frame, (uint32_t const* data, unsigned bytes), {
    const start = data >>> 0;
    Module['sendFrame'](HEAPU8.subarray(start, start + bytes));
});

static unsigned number(std::string_view text)
{
    unsigned result = 0;
    auto const end = text.data() + text.size();
    auto const parsed = std::from_chars(text.data(), end, result);
    if (parsed.ec != std::errc() || parsed.ptr != end) throw std::invalid_argument("invalid plot parameter");
    return result;
}

static void lend(unsigned k, unsigned strength, char const* id)
{
    using namespace pos2gpu;
    validate_plot_parameters(k, strength);
    auto const params = PlotProofParams::create_raw(PlotId::from_hex_str(id), uint8_t(k), uint8_t(strength));
    auto buckets = cpu::generate_streaming(params, 1, cpu::replay::three_pass.bytes());
    if (!buckets.size() || buckets.size() > cpu::member_bound(k))
        throw std::length_error("browser plot exceeds the available memory");
    browser::Encoder encoder(uint32_t(buckets.size()));
    // A single lane only sorts one bin at a time. The encoder joins bins
    // into network frames without retaining a whole destination window.
    buckets.visit(1, {}, [&](auto rows) {
        encoder.append(rows, [](auto frame) { send_frame(frame.data(), unsigned(frame.size_bytes())); });
    });
}

int main(int argc, char** argv)
try {
    if (argc == 5 && std::string_view(argv[1]) == "lend") {
        lend(number(argv[2]), number(argv[3]), argv[4]);
        return 0;
    }
    std::string_view const size = argc == 3 ? argv[1] : "";
    if (size != "18" && size != "20" && size != "22") return 2;
    unsigned const k = std::stoi(argv[1]);
    PlotGroupParams const group(PlotGroupId::from_hex_str(argv[2]), k, 2, 0);
    constexpr std::array<uint8_t, 112> memo{};
    ChunkedProofFragments plot;
    plot.proof_fragments_chunks.resize(PlotGroupFile::getChunkCountForK(k));
    {
        // These small sizes fit in one sorted vector. Release it before encoding.
        auto const params = group.get_plot_params_for_index(0);
        auto const rows = pos2gpu::cpu::generate(params, 1, uint64_t{192} << 20);
        std::puts("encoding");
        auto const bits = k + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        for (auto row : rows) plot.proof_fragments_chunks.at(row >> bits).push_back(row);
    }
    PlotGroupFile::writeData("member.gplot", plot, group, PlotGroupFile::PROOFS_PER_CHUNK_BITS, memo);
    return 0;
} catch (std::exception const& error) {
    std::fprintf(stderr, "CPU plot failed: %s\n", error.what());
    return 1;
}
