// Compare real split and sharded GPU work with pos2-chip's CPU fragments.
// Repeated device ids exercise both handoffs on a single physical adapter.
#include "host/MultiGpuPipelineParallel.hpp"
#include "host/MultiGpuPlotPipeline.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotRuntimeOptions.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string_view>

using namespace pos2gpu;

namespace {
int number(char const* argument)
{
    std::string_view text(argument);
    int value = 0;
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) throw std::invalid_argument("invalid integer argument");
    return value;
}

template<class Plot>
void compare(Plot const& plot, std::span<uint64_t const> reference, std::array<uint64_t, 2> counts, char const* mode)
{
    if (!counts[0] || !counts[1] || plot.t1_count != counts[0] || plot.t2_count != counts[1] ||
        plot.t3_count != reference.size() || !std::ranges::equal(plot.fragments(), reference))
        throw std::runtime_error(std::string(mode) + " differs from CPU fragments or intermediate table counts");
}
} // namespace

int main(int argc, char** argv)
try {
    if (argc > 5) throw std::invalid_argument("usage: cuda_cooperative_parity [k [strength [first_device [second_device]]]]");
    GpuPipelineConfig cfg;
    cfg.k = argc > 1 ? number(argv[1]) : 18;
    cfg.strength = argc > 2 ? number(argv[2]) : 2;
    std::vector<int> const devices{argc > 3 ? number(argv[3]) : 0, argc > 4 ? number(argv[4]) : 0};
    std::vector<GpuPipelineConfig> jobs;
    std::vector<std::vector<uint64_t>> cpu;
    std::vector<std::array<uint64_t,2>> counts;
    for (int row = 0; row < 2; ++row) {
        for (size_t i = 0; i < cfg.plot_id.size(); ++i) cfg.plot_id[i] = uint8_t(19 * i + 17 * (row + 1));
        jobs.push_back(cfg);
        cpu.push_back(run_cpu_plotter_to_fragments(cfg.plot_id.data(), cfg.k, cfg.strength, 0, false));
        auto const sharded = run_cuda_sharded(cfg, devices, row == 1);
        counts.push_back({sharded.t1_count, sharded.t2_count});
        compare(sharded, cpu.back(), counts.back(), row ? "sharded host bounce" : "direct sharding");
    }
    for (bool peer : {false, true}) {
        plot_runtime_options().pipeline_peer_copy = peer;
        for (auto source : {PipelineStageTier::Tiny, PipelineStageTier::Minimal})
            for (auto dest : {PipelineStageTier::Tiny, PipelineStageTier::Minimal}) {
                auto const row = run_pipeline_parallel_split(jobs[0], devices, {source, dest});
                compare(row, cpu[0], counts[0], peer ? "T2 peer handoff" : "T2 pinned handoff");
            }
    }
    plot_runtime_options().pipeline_peer_copy = false;
    std::vector<PipelineStageStats> stats;
    std::vector<bool> completed(jobs.size());
    std::vector<int> const three{devices[0], devices[1], devices[0]};
    bool ready = false;
    run_pipeline_parallel_batch(jobs, three, 2, {PipelineStageTier::Minimal, PipelineStageTier::Tiny, PipelineStageTier::Minimal},
        [&](int i, PipelineParallelSplitResult&& row) {
            if (!ready || completed.at(i)) throw std::runtime_error("unexpected pipeline completion");
            compare(row, cpu[i], counts[i], "three-stage pipeline");
            completed[i] = true;
        }, [&] { ready = true; }, &stats);
    if (std::find(completed.begin(), completed.end(), false) != completed.end() || stats.size() != three.size() ||
        std::any_of(stats.begin(), stats.end(), [&](auto const& stage) { return stage.plots != jobs.size(); }))
        throw std::runtime_error("incomplete pipelined batch");
    std::puts("CUDA sharded and staged CPU fragment parity passed");
    return 0;
} catch (std::exception const& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
