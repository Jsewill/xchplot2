// A complete, single-member practice file in the worker's in-memory filesystem.
#include "host/CpuTables.hpp"
#include "plot/PlotFile.hpp"

#include <array>
#include <cstdio>
#include <string>
#include <string_view>

int main(int argc, char** argv)
try {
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
