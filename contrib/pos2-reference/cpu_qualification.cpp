// Standalone qualification of production CPU generation and ordinary single-member group files.
#include "host/CpuReplay.hpp"
#include "full_proofs.hpp"
#include "host/HostMemory.hpp"
#include "host/PlotOutputTemp.hpp"
#include "plot/PlotFile.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

int main(int argc, char** argv)
try {
    const bool replay = argc > 1 && std::string_view(argv[1]) == "--low-memory";
    const std::string_view size = argc == (replay ? 4 : 3) ? argv[argc - 2] : "";
    if (size != "28" && (replay || size != "18")) {
        std::cerr << "Usage: xchplot2_cpu_qualification 18|28 path/to/new/member.gplot\n"
                     "       xchplot2_cpu_qualification --low-memory 28 path/to/new/member.gplot\n";
        return 2;
    }
    unsigned const k = size == "18" ? 18 : 28;
    std::filesystem::path const destination(argv[argc - 1]);
    if (std::filesystem::exists(std::filesystem::symlink_status(destination)))
        throw std::runtime_error("output already exists: " + destination.string());

    constexpr unsigned strength = 2;
    constexpr uint64_t mib = uint64_t{1} << 20;
    auto const memory = group_grow::profile_detail::memory_bound();
    if (!memory.observed) throw std::runtime_error("could not measure available host RAM");
    unsigned const limit = std::clamp(std::thread::hardware_concurrency(), 1u, 4u);
    auto const [threads, required] = replay
        ? std::pair{limit, pos2gpu::cpu::replay::three_pass.bytes()}
        : pos2gpu::cpu::worker_grant(k, strength, limit, memory.available);
    if (required > memory.available)
        throw std::runtime_error("k" + std::to_string(k) + " needs at least " +
            std::to_string((required + mib - 1) / mib) + " MiB of available host RAM. Only " +
            std::to_string(memory.available / mib) + " MiB is available now. Close memory-intensive applications and retry.");
    std::cerr << "k=" << k << " strength=" << strength << " cpu_threads=" << threads
              << " required_MiB=" << (required + mib - 1) / mib << " available_MiB=" << memory.available / mib << '\n';

    std::array<uint8_t, 32> id;
    id.fill(0xab);
    PlotGroupParams const group(PlotGroupId(id), k, strength, 0);
    constexpr std::array<uint8_t, 112> memo{};
    pos2gpu::PlotOutputTemp temporary(destination, pos2gpu::OutputAccess::destination);
    using Clock = std::chrono::steady_clock;
    using Seconds = std::chrono::duration<double>;
    auto const started = Clock::now();
    auto generated = started;
    {
        // Use the same sorted windows as the production writer. Keeping a
        // whole uncompressed member alongside growing chunk vectors can
        // otherwise exceed the grant after generation has finished.
        auto const params = group.get_plot_params_for_index(0);
        auto buckets = pos2gpu::cpu::generate_streaming(params, threads, required);
        const auto bits = k + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        const auto bins = buckets.destination_window(PlotGroupFile::getChunkCountForK(k) * 128, uint64_t{1} << bits, 64);
        if (!bins) throw std::length_error("CPU plot needs more RAM for encoding");
        ChunkedProofFragments plot;
        plot.proof_fragments_chunks.resize(PlotGroupFile::getChunkCountForK(k));
        buckets.visit(bins, {}, [&](std::span<const uint64_t> window) {
            // Each window contains only complete chunks.
            while (!window.empty()) {
                auto const index = window.front() >> bits;
                auto const end = std::lower_bound(window.begin(), window.end(), (index + 1) << bits);
                plot.proof_fragments_chunks.at(index).assign(window.begin(), end);
                window = window.subspan(size_t(end - window.begin()));
            }
        });
        generated = Clock::now();
        PlotGroupFile::writeData(temporary.path, plot, group, PlotGroupFile::PROOFS_PER_CHUNK_BITS, memo);
        temporary.sync_and_close();
    }
    auto const written = Clock::now();
    size_t validated;
    {
        GroupProver prover(temporary.path);
        auto& file = prover.getPlotGroup();
        auto const& info = file.getInfo();
        auto const actual_memo = file.readMemo();
        if (info.group_size != 1 || info.group_id != group.get_plot_group_id() ||
            info.k != k || info.strength != strength || info.meta_group != 0 ||
            !std::equal(memo.begin(), memo.end(), actual_memo.begin(), actual_memo.end()))
            throw std::runtime_error("group header or memo differs from the requested fixture");
        validated = verify_member_proofs(prover, group, 0, threads);
    }
    namespace io = group_grow::file_io;
    if (io::publish_temporary_file(io::native_path(temporary.path), destination))
        throw std::system_error(errno, std::generic_category(), "publish " + destination.string());
    temporary.renamed = true;
    std::cout << std::fixed << std::setprecision(3)
              << "PASS k=" << k << " generate_seconds=" << Seconds(generated - started).count()
              << " write_seconds=" << Seconds(written - generated).count()
              << " verify_seconds=" << Seconds(Clock::now() - written).count()
              << " full_proofs=" << validated << '\n';
    return 0;
} catch (std::exception const& error) {
    std::cerr << "CPU qualification failed: " << error.what() << '\n';
    return 1;
}
