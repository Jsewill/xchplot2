// plot_file_parity — round-trip test for the parallel plot-file writer.
//
// Produces a sorted uint64 fragment stream, writes it via
// `write_plot_file_parallel`, reads it back via `read_plot_file_fragments`,
// and asserts bit-exact equality. Closes the correctness gap introduced
// by the parallel chunkify + coarse-task fan-out in the writer, which
// was only indirectly exercised before (via "file opens" checks).
//
// CPU-side test; no GPU required.

#include "host/PlotFileWriterParallel.hpp"
#include "host/BatchBackend.hpp"
#include "host/BatchGpuSelection.hpp"
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/CpuPlotMemory.hpp"
#include "host/BatchProgress.hpp"
#include "host/GroupFile.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/SortedBin.hpp"
#include "gpu/AsyncErrorLog.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

bool standby_after_loss()
{
    using namespace pos2gpu;
    BatchOptions opts;
    opts.use_all_devices = true;
    BatchResult prior;
    BatchGpuSelection selection{prior.lost_gpu_devices};
    auto ids = batch_gpu_candidates(opts, selection, [] { return std::vector<int>{0, 1, 2}; });
    std::vector<std::string> dropped;
    auto kept = usable_batch_devices(opts, ids, [](int id, StreamingTier) {
        if (id == 0) {
#ifdef XCHPLOT2_NATIVE_CUDA
            // Ordinary failures must not be classified by their message.
            throw std::runtime_error("cudaErrorLaunchFailure");
#else
            record_async_error("ZE_RESULT_ERROR_DEVICE_LOST");
            check_gpu_output();
#endif
        }
        return std::pair<size_t, size_t>{id == 1 ? 0 : SIZE_MAX, 1};
    }, &dropped, &selection.lost);
    if (kept != std::vector<int>{2} || dropped.size() != 2) return false;
#ifdef XCHPLOT2_NATIVE_CUDA
    if (!selection.lost.empty()) return false;
    selection.lost.insert(0);
#endif
    ids = batch_gpu_candidates(opts, selection, [] { return std::vector<int>{}; });
    if (ids != std::vector<int>{1, 2}) return false;

    ScopedAsyncErrors original(std::make_shared<AsyncErrorLog>());
    record_async_error("ZE_RESULT_ERROR_DEVICE_LOST");
    auto const retried = run_single_batch_worker(2, prior, [] {
        check_gpu_output();
        BatchResult result;
        result.plots_written = 1;
        return result;
    });
    return retried.plots_written == 1 && !async_device_loss().empty();
}

std::array<uint8_t, 32> derive_group_id(uint32_t seed)
{
    std::array<uint8_t, 32> id{};
    uint64_t s = 0x9E3779B97F4A7C15ULL ^ uint64_t(seed) * 0x100000001B3ULL;
    for (size_t i = 0; i < id.size(); ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        id[i] = static_cast<uint8_t>(s >> 56);
    }
    return id;
}

// Runs pos2-chip's CPU plotter to produce a real, spec-valid T3
// fragment stream for the given plot_id at k,strength. Synthetic
// fragments don't satisfy the delta-fits-in-one-byte constraint of
// ChunkCompressor::deltifyAndStubProofFragments across all counts;
// using real output sidesteps that entirely.
std::vector<uint64_t> real_fragments(std::array<uint8_t, 32> const& plot_id,
                                     int k, int strength)
{
    return pos2gpu::run_cpu_plotter_to_fragments(
        plot_id.data(),
        static_cast<uint8_t>(k),
        static_cast<uint8_t>(strength),
        /*testnet=*/uint8_t{0},
        /*verbose=*/false);
}

bool run_one(char const* label, uint32_t seed, int k, int strength, bool raw, unsigned lanes = 0)
{
    pos2gpu::BatchEntry entry;
    entry.k = k; entry.strength = strength; entry.raw = raw;
    entry.group_id = derive_group_id(seed);
    entry.plot_index = raw ? 65535 : 0;
    entry.collection = 255;
    entry.plot_id = pos2gpu::plot_id_for_group(entry.group_id, entry.plot_index, entry.collection);
    if (!lanes) lanes = seed % 3 + 1;
    // A CPU quota can narrow the team. Some smaller teams need more RAM.
    const auto memory = pos2gpu::cpu::member_peak(k, lanes, strength);
    auto fragments = pos2gpu::native_cpu_fragments(entry.plot_id.data(), k, strength, lanes, memory, {});
    if (fragments != real_fragments(entry.plot_id, k, strength)) {
        std::fprintf(stderr, "native CPU fragments differ from reference for %s seed=%u\n", label, seed);
        return false;
    }

    std::printf("[%s seed=%u k=%d strength=%d count=%zu]\n",
                label, seed, k, strength, fragments.size());

    std::filesystem::path tmp =
        std::filesystem::temp_directory_path() /
        ("xch_rt_s" + std::to_string(seed) + "_s" + std::to_string(strength) + (raw ? ".plot2" : ".gplot"));

    entry.out_dir = tmp.parent_path().string();
    entry.out_name = tmp.filename().string();
    namespace io = group_grow::file_io;
    bool identified = false;
    unsigned releases = 0;
    pos2gpu::write_plot_file_parallel(tmp.string(), fragments, entry, 0, {},
        [&](auto const&, pos2gpu::PublishedPlotFile file) {
            io::Stat named{};
            identified = releases == 1 && !io::inspect_link(tmp, &named, io::FileUse::ordinary) && file.matches(named);
        }, nullptr, [&] { ++releases; });
    if (releases != 1) return false;
    if (!identified) { std::fprintf(stderr, "writer did not identify its published plot\n"); return false; }
    if (raw || seed == 2) {
        auto const streamed = tmp.parent_path() / ("cpu_" + entry.out_name);
        entry.out_name = streamed.filename().string();
        // Retry on the failed producer's thread. CPU output is independent
        // and the failed GPU output must remain fenced after the retry.
        pos2gpu::ScopedAsyncErrors gpu_errors(std::make_shared<pos2gpu::AsyncErrorLog>());
        pos2gpu::record_async_error("injected GPU setup failure");
        auto const bytes = pos2gpu::write_cpu_plot_file(streamed.string(), entry, lanes, memory + pos2gpu::cpu::worker_overhead, {});
        try { pos2gpu::check_gpu_output(); return false; }
        catch (std::runtime_error const& e) {
            if (std::string_view(e.what()).find("injected GPU setup failure") == std::string_view::npos) return false;
        }
        std::ifstream expected(tmp, std::ios::binary), actual(streamed, std::ios::binary);
        bool const equal = expected && actual && bytes == std::filesystem::file_size(tmp) &&
            std::equal(std::istreambuf_iterator<char>(expected), {}, std::istreambuf_iterator<char>(actual),
                       std::istreambuf_iterator<char>());
        actual.close();
        std::filesystem::remove(streamed);
        if (!equal) { std::fprintf(stderr, "streamed CPU file differs for %s\n", label); return false; }
    }
    if (!raw) fragments.erase(std::unique(fragments.begin(), fragments.end()), fragments.end());

    std::vector<uint64_t> roundtrip = pos2gpu::read_plot_file_fragments(tmp.string());

    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    std::printf("  wrote %zu, read back %zu\n", fragments.size(), roundtrip.size());
    if (roundtrip.size() != fragments.size()) {
        std::printf("  FAIL: size mismatch\n");
        return false;
    }
    uint64_t mismatches = 0;
    for (size_t i = 0; i < fragments.size(); ++i) {
        if (roundtrip[i] != fragments[i]) {
            if (mismatches < 5) {
                std::printf("  MISMATCH i=%zu: wrote=0x%llx read=0x%llx\n",
                            i,
                            static_cast<unsigned long long>(fragments[i]),
                            static_cast<unsigned long long>(roundtrip[i]));
            }
            ++mismatches;
        }
    }
    if (mismatches == 0) {
        std::printf("  OK %zu fragments bit-exact round-trip\n", fragments.size());
        return true;
    }
    std::printf("  FAIL %llu / %zu mismatches\n",
                static_cast<unsigned long long>(mismatches), fragments.size());
    return false;
}

bool group_delta_boundaries(std::filesystem::path const& dir, pos2gpu::BatchEntry entry)
{
    entry.out_name = "group-deltas.gplot";
    auto const path = (dir / entry.out_name).string();
    unsigned const low_bits = entry.k - 8;
    uint64_t const chunk_range = 1ull << (entry.k + 6);
    uint64_t const largest_delta = (64 - low_bits) * (178ull << low_bits) - 1;
    std::vector<uint64_t> fragments;
    for (uint64_t start = 0, chunk = 0; start < (1ull << (2 * entry.k)); start += chunk_range, ++chunk) {
        // At k18 a unit delta uses 11 bits. These prefixes place a 64-bit
        // field at every starting bit in a word, including an exact fit.
        uint64_t value = start;
        for (unsigned i = 0; i < chunk % 64; ++i) fragments.push_back(++value);
        value += largest_delta;
        // The reference writer checks that the ANS payload fits the raw symbol count.
        for (unsigned i = 0; i < 64; ++i) fragments.push_back(value++);
    }
    pos2gpu::write_plot_file_parallel(path, fragments, entry);
    if (pos2gpu::read_plot_file_fragments(path) != fragments) return false;

    // Zero is a valid first delta in every chunk. Later copies of the
    // same fragment, including at a task boundary, must collapse.
    std::vector<uint64_t> repeated;
    for (auto const value : fragments) {
        auto const start = value / chunk_range * chunk_range;
        if (repeated.empty() || repeated.back() < start) repeated.insert(repeated.end(), 2, start);
        repeated.insert(repeated.end(), 2, value);
    }
    pos2gpu::write_plot_file_parallel(path, repeated, entry, 3);
    repeated.erase(std::unique(repeated.begin(), repeated.end()), repeated.end());
    if (pos2gpu::read_plot_file_fragments(path) != repeated) return false;

    ++fragments.front(); // The first field now needs 65 bits.
    try { pos2gpu::write_plot_file_parallel(path, fragments, entry); }
    catch (std::invalid_argument const& e) {
        return std::string_view(e.what()) == "unencodable group fragment delta";
    }
    return false;
}

bool replay_merge()
{
    // Equal rows, the exact escape value and larger gaps can all
    // cross the boundary between one replay contribution and the next.
    constexpr uint64_t base = 15ull << 52;
    constexpr uint64_t wide = base + UINT32_MAX;
    std::array<uint64_t, 8> rows{base, wide, wide, 2 * wide - base + 1,
                                 base, base + 1, wide, wide + 1};
    pos2gpu::SortedBin run;
    run.count = 4;
    run.words = std::make_shared_for_overwrite<uint32_t[]>(run.count);
    std::array<uint64_t, 4> escapes{};
    auto const n = run.encode(base, std::span(rows).first(run.count), escapes.data());
    if (n != 2) return false;
    run.wide.assign(escapes.begin(), escapes.begin() + n);
    auto expected = rows;
    std::sort(expected.begin(), expected.end());
    run.merge(base, rows);
    return rows == expected;
}

std::set<std::filesystem::path> filenames(std::filesystem::path const& dir)
{
    std::set<std::filesystem::path> names;
    for (auto const& file : std::filesystem::directory_iterator(dir)) names.insert(file.path());
    return names;
}

bool raw_windows(std::filesystem::path const& dir, pos2gpu::BatchEntry entry)
{
    // Small, encodable rows in each raw chunk exercise every boundary
    // and the offset prefix without allocating a full k28 member.
    std::vector<uint64_t> rows;
    for (uint64_t chunk = 0; chunk < 4096; ++chunk)
        for (unsigned i = 0; i < 64; ++i)
            rows.push_back((chunk << 44) + (uint64_t(i) << 27) + i);
    using pos2gpu::replay::Method;
    entry.out_name = "whole.plot2";
    auto const whole = (dir / entry.out_name).string();
    pos2gpu::write_plot_file_parallel(whole, rows, entry, 2);
    struct Mode { Method method; unsigned width; bool tiled = false; };
    for (auto [method, width, tiled] : {Mode{Method::packed, 16u}, {Method::packed, 16u, true},
                                        {Method::halves, 16u}, {Method::halves, 8u}, {Method::halves, 6u},
                                        {Method::halves, 3u}, {Method::quarters, 16u}, {Method::quarters, 8u},
                                        {Method::quarters, 6u}, {Method::quarters, 4u}, {Method::quarters, 3u},
                                        {Method::quarters, 2u}, {Method::quarters, 1u}, {Method::windows, 16u}}) {
        pos2gpu::replay::Plan plan{0, false, method};
        plan.width = width;
        plan.tiled_readback = tiled;
        auto const runs = plan.runs_per_range();
        auto const units = tiled ? pos2gpu::replay::tiles : pos2gpu::replay::bands;
        auto const rows_per_band = rows.size() / units;
        std::vector<uint64_t> collected;
        auto traverse = [&](auto send) {
            for (unsigned start = 0; start < units; start += width)
                for (unsigned run = 0; run < runs; ++run)
                    for (unsigned i = start; i < start + width && i < units; ++i) send(run, i);
        };
        auto generate = [&](auto receive) {
            traverse([&](unsigned run, unsigned i) {
                std::vector<uint64_t> band;
                for (auto j = i * rows_per_band + run; j < (i + 1) * rows_per_band; j += runs)
                    band.push_back(rows[j]);
                receive(run, i, band, rows.size() / runs);
            });
        };
        auto const total = pos2gpu::replay::visit(generate, plan, {}, [&](auto tile, uint64_t count) {
            if (count != rows.size()) throw std::runtime_error("wrong GPU replay member size");
            collected.insert(collected.end(), tile.begin(), tile.end());
        });
        if (total != rows.size() || collected != rows) {
            std::cerr << "GPU replay tile mismatch in " << plan.pipeline() << '\n';
            return false;
        }

        if (runs > 1) {
            // The first tile needs the exact total, even when the
            // last run contributes nothing to the first few bands.
            auto sparse = [&](auto receive) {
                traverse([&](unsigned run, unsigned band) {
                    auto const count = run + 1 == runs ? rows.size() - rows_per_band * run : rows_per_band;
                    auto const n = std::min(band, runs - 1) == run ? rows_per_band : 0;
                    receive(run, band, std::span(rows).subspan(band * rows_per_band, n), count);
                });
            };
            collected.clear();
            pos2gpu::replay::visit(sparse, plan, {}, [&](auto tile, uint64_t count) {
                if (count != rows.size()) throw std::runtime_error("wrong sparse GPU replay member size");
                collected.insert(collected.end(), tile.begin(), tile.end());
            });
            if (collected != rows) return false;
        }

        entry.out_name = plan.pipeline() + ".plot2";
        auto const path = (dir / entry.out_name).string();
        pos2gpu::PlotStageTimes stages;
        pos2gpu::write_replayed_plot_file(path, entry, plan, generate, 2, {}, {}, &stages);
        std::ifstream a(whole, std::ios::binary), b(path, std::ios::binary);
        using It = std::istreambuf_iterator<char>;
        if (!a || !b || stages.generation <= 0 || (plan.ordered() ? stages.sort != 0 : stages.sort <= 0) ||
            !std::equal(It(a), It{}, It(b), It{})) return false;

        // Interrupt a tile, an interior range and a short final range. No
        // malformed or interrupted stream may leave output behind.
        if (tiled || width == 4 || width == 6) {
            auto const target = width == 6 ? (plan.ranges() - 1) * width : width;
            auto const before = filenames(dir);
            entry.out_name = "interrupted.plot2";
            for (std::string_view reason : {"inconsistent", "out-of-order", "interrupted", "incomplete"}) {
                auto interrupt = [&](auto receive) {
                    generate([&](unsigned run, unsigned band, auto values, uint64_t count) {
                        if (reason == "incomplete" && run + 1 == runs && band + 1 == units)
                            return;
                        if (!run && band == target) {
                            if (reason == "interrupted") throw pos2gpu::PlotInterrupted{};
                            if (reason == "inconsistent") ++count;
                            if (reason == "out-of-order" && width == 6) ++run;
                            if (reason == "out-of-order" && tiled) ++band;
                        }
                        receive(run, band, values, count);
                    });
                    // At an exact boundary a stray band must be rejected
                    // before computing an offset in an empty range.
                    if (reason == "out-of-order" && width == 4) receive(0, 0, {}, 1);
                };
                try {
                    pos2gpu::write_replayed_plot_file((dir / entry.out_name).string(), entry,
                                                      plan, interrupt, 2, {}, {}, nullptr);
                    return false;
                } catch (std::runtime_error const& e) {
                    if (std::string_view(e.what()).find(reason) == std::string_view::npos || filenames(dir) != before)
                        return false;
                }
            }
        }
    }
    return true;
}

bool tail_guard_handoff()
{
    // The first GPU withdraws while its writer is still draining. Its peer
    // then publishes slowly enough to reverse their ranks.
    using namespace std::chrono;
    pos2gpu::BatchProgress live(2, 5, {});
    auto& first = live.workers[0];
    auto& second = live.workers[1];
    first.written = 2;
    first.first_done = 1;
    first.last_done = 6;
    second.written = 2;
    second.first_done = 1;
    second.last_done = 2;
    auto const start = steady_clock::now() - seconds(30);
    std::atomic<size_t> next{4};
    if (!tail_guard_should_retire(live, 0, next, 5, start, nullptr)) return false;
    second.last_done = 20;
    return !tail_guard_should_retire(live, 1, next, 5, start, nullptr) && second.available;
}

bool cpu_memory_handoff()
{
    using namespace std::chrono;
    using namespace pos2gpu;
    auto const bytes = cpu::worker_peak(18, 1);
    cpu::BatchWorker const worker{0, 1, {}, bytes};
    CpuMemoryGate gate(18, 2, 0, bytes, bytes, {}, [] { return 1u; }, 1, [=] { return 2 * bytes; });
    BatchProgress live(2, 20, {});
    auto& gpu = live.workers[0];
    auto& cpu = live.workers[1];
    gpu.written = cpu.written = 2;
    gpu.first_done = cpu.first_done = 1;
    gpu.last_done = 6;
    cpu.last_done = 2;
    auto const start = steady_clock::now() - seconds(30);
    std::atomic<size_t> next{4};
    auto const deadline = steady_clock::now() + seconds(5);
    auto waiting = std::async(std::launch::async, [&] {
        return gate.acquire(worker, "", true, [&] { return steady_clock::now() < deadline; }, &cpu.available);
    });
    while (cpu.available && steady_clock::now() < deadline) std::this_thread::sleep_for(milliseconds(1));
    // A quick but unfunded CPU must not make the only GPU stand down.
    next = 19;
    bool const covered = !cpu.available && !tail_guard_should_retire(live, 0, next, 20, start, nullptr);
    // The other worker now has the faster measured rate. On wake, leave
    // the final row to it and return the unused CPU reservation.
    gpu.last_done = 2;
    cpu.last_done = 6;
    gate.retire_gpu();
    {
        auto const grant = waiting.get();
        CpuMemoryLease hold(&gate, worker, grant);
        if (!covered || grant.second != bytes || resume_cpu_claim(live, 1, next, 20, start, nullptr) ||
            cpu.available || !gpu.available || next != 19) return false;
    }
    auto const grant = gate.acquire(worker, "", true, [] { return false; });
    CpuMemoryLease hold(&gate, worker, grant);
    return grant.second == bytes && resume_cpu_claim(live, 1, next, 40, start, nullptr) && cpu.available;
}

bool publication_retry(pos2gpu::BatchEntry entry)
{
    namespace io = group_grow::file_io;
    entry.out_name = "handoff.gplot";
    entry.group_id = derive_group_id(271);
    entry.plot_id = pos2gpu::plot_id_for_group(entry.group_id, entry.plot_index, entry.collection);
    auto const path = std::filesystem::path(entry.out_dir) / entry.out_name;
    pos2gpu::BatchOptions options;
    options.devices_specified = options.use_all_cpu_nodes = true;
    options.cpu_workers = 1;
    options.has_max_host_ram = true;
    options.max_host_ram = 512ull << 20;
    options.quiet = options.skip_existing = options.continue_on_error = options.measure_stages = true;
    options.progress = true;
    std::string summary;
    options.display_progress = [&](group_grow::DashboardFrame frame) {
        summary = std::move(frame.summary);
        return true;
    };

    // A failed handoff is one failed row, even if its output is already
    // durable. A retry must use that same file and repeat the handoff.
    unsigned calls = 0;
    bool in_flight = false;
    options.on_plot_ready = [&](auto const&) {
        in_flight = summary.find("1 in flight") != std::string::npos;
        ++calls;
        throw std::runtime_error("injected handoff failure");
    };
    auto fails_once = [&] {
        summary.clear();
        auto const result = pos2gpu::run_batch({entry}, options);
        return result.plots_failed == 1 && !result.plots_written && !result.plots_skipped &&
               !result.bytes_written && result.completion_seconds.empty() && result.stages.empty() &&
               summary.find("1 failed") != std::string::npos &&
               pos2gpu::plot_file_matches(path.string(), entry);
    };
    io::Stat original{}, kept{};
    if (!fails_once() || !in_flight || calls != 1 || io::inspect_link(path, &original, io::FileUse::ordinary)) return false;
    if (!fails_once() || in_flight || calls != 2) return false;
    options.on_plot_ready = [](auto const&) {
        pos2gpu::request_cancel();
        pos2gpu::check_plot_cancelled();
    };
    // Cancelling the handoff leaves the file intact and the row pending.
    auto const stopped = pos2gpu::run_batch({entry}, options);
    bool const stopped_audit = pos2gpu::cancel_requested();
    pos2gpu::reset_cancel_for_tests();
    if (!stopped_audit || stopped.plots_failed || stopped.plots_skipped || stopped.plots_written)
        return false;
#ifdef XCHPLOT2_NATIVE_CUDA
    // Reach the shard producer's cancellation path through a late skip,
    // before it needs to allocate anything on a GPU.
    size_t claimed = 0;
    std::array<size_t, 1> const indices{0};
    auto const interrupted = pos2gpu::run_batch_sharded({std::span(&entry, 1), indices}, options, {0, 1},
        std::chrono::steady_clock::now(), 1, {}, claimed);
    bool const cancelled = pos2gpu::cancel_requested();
    pos2gpu::reset_cancel_for_tests();
    if (!cancelled || claimed != 1 || interrupted.plots_failed || interrupted.plots_skipped || interrupted.plots_written)
        return false;
#endif
    options.on_plot_ready = [&](auto const&) { ++calls; };
    options.display_progress = [](group_grow::DashboardFrame) -> bool {
        throw std::runtime_error("injected dashboard error");
    };
    auto const resumed = pos2gpu::run_batch({entry}, options);
    if (calls != 3 || resumed.plots_skipped != 1 || resumed.plots_failed || resumed.plots_written ||
        io::inspect_link(path, &kept, io::FileUse::ordinary) || !io::same_file(original, kept)) return false;
    // A cooperative writer can encounter the same file after the initial
    // scan, while another row is in generation and a third still queued.
    auto cooperative = options;
    std::string queue;
    cooperative.display_progress = [&](group_grow::DashboardFrame frame) {
        summary = std::move(frame.summary);
        for (auto& row : frame.rows[frame.decisions]) if (row.value == "Work queue") queue = std::move(row.detail);
        return true;
    };
    pos2gpu::BatchResult late;
    pos2gpu::BatchProgress live(1, 3, late);
    auto const epoch = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    pos2gpu::live_claim(live, 0, epoch, cooperative, "[pipeline-plot]");
    if (queue != "2 queued entries   1 already assigned") return false;
    pos2gpu::live_claim(live, 0, epoch, cooperative, "[pipeline-plot]");
    if (queue != "1 queued entry   2 already assigned") return false;
    if (!pos2gpu::skip_batch_output(entry, 0, cooperative, late, live, epoch, "[pipeline-plot]") ||
        calls != 4 || late.plots_skipped != 1 || late.plots_written || live.skipped != 1 ||
        live.retired != 1 || live.workers.front().in_flight != 1 || summary.find("1 existing") == std::string::npos ||
        queue != "1 queued entry   1 already assigned" ||
        io::inspect_link(path, &kept, io::FileUse::ordinary) || !io::same_file(original, kept)) return false;
    pos2gpu::live_fail(live, 0, "[pipeline-plot]", cooperative, epoch);
    if (live.workers.front().in_flight || queue != "1 queued entry   0 already assigned") return false;
    entry.out_name = "progress.gplot";
    auto const fresh = pos2gpu::run_batch({entry}, options);
    return calls == 5 && fresh.plots_written == 1 && !fresh.plots_skipped && !fresh.plots_failed &&
           fresh.completion_seconds.size() == 1 && fresh.bytes_written;
}

bool file_safety(bool raw)
{
    auto dir = std::filesystem::temp_directory_path();
    std::random_device random;
    do { dir = std::filesystem::temp_directory_path() / ("xch_safety_" + std::to_string(random())); }
    while (!std::filesystem::create_directory(dir));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } cleanup{dir};
    auto const path = dir / (raw ? "plot.plot2" : "plot.gplot"), victim = dir / "sentinel";
    { std::ofstream out(victim); out << "preserve me"; }
#ifndef _WIN32
    std::filesystem::create_symlink(victim, path.string() + ".partial");
#endif
    pos2gpu::BatchEntry entry;
    entry.k = 18; entry.group_id = derive_group_id(1); entry.memo = {1, 2, 3};
    entry.raw = raw; entry.plot_index = raw ? 65535 : 0;
    entry.plot_id = pos2gpu::plot_id_for_group(entry.group_id, entry.plot_index, entry.collection);
    entry.out_dir = dir.string(); entry.out_name = path.filename().string();
    try { pos2gpu::write_manifest(path.string(), {entry}); return false; }
    catch (std::invalid_argument const&) {}
    if (std::filesystem::exists(path)) return false;
    // A partial pass, misplaced row or stale device error must never
    // reach the writer, even after accepting valid runs.
    auto replay = entry;
    replay.k = 28;
    using pos2gpu::replay::Method;
    auto rejected = [&](pos2gpu::replay::Generate generate, std::string_view reason, Method method = Method::quarters) {
        try {
            pos2gpu::write_replayed_plot_file(path.string(), replay, {0, false, method}, generate, 1, {}, {}, nullptr);
        } catch (std::runtime_error const& e) {
            if (std::string_view(e.what()).find(reason) != std::string_view::npos && !std::filesystem::exists(path))
                return true;
            std::cerr << "Expected replay rejection '" << reason << "', got " << e.what() << '\n';
            return false;
        }
        return false;
    };
    if (!rejected([](auto receive) {
            receive(0, 0, std::array<uint64_t, 4>{0, 0, UINT32_MAX, uint64_t{1} << 40}, 4);
        }, "incomplete")) return false;
    for (auto method : {Method::quarters, Method::halves, Method::windows}) {
        if (!rejected([](auto receive) { receive(0, 1, {}, 1); }, "out-of-order", method)) return false;
        if (!rejected([](auto receive) {
                receive(0, 0, std::array<uint64_t, 2>{2, 1}, 2);
            }, "invalid sorted", method)) return false;
        if (!rejected([](auto receive) {
                receive(0, 0, std::array<uint64_t, 1>{uint64_t{1} << 52}, 1);
            }, "invalid sorted", method)) return false;
        std::array<uint64_t, 64> first{};
        for (size_t i = 0; i < first.size(); ++i) first[i] = i + 1;
        if (!rejected([&](auto receive) {
                receive(0, 0, first, first.size() - 1);
            }, "inconsistent", method)) return false;
        if (!rejected([&](auto receive) {
                receive(0, 0, first, first.size() * 2);
                receive(0, 1, first, first.size() * 3);
            }, "inconsistent", method)) return false;
        try {
            pos2gpu::replay::visit([](auto receive) {
                for (unsigned i = 0; i < pos2gpu::replay::bands; ++i)
                    receive(0, i, std::array<uint64_t, 1>{uint64_t(i) << 52}, pos2gpu::replay::bands + 1);
            }, {0, false, method}, {}, [](auto, uint64_t) {});
            return false;
        } catch (std::runtime_error const& e) {
            if (std::string_view(e.what()).find("incomplete GPU replay pass") == std::string_view::npos) return false;
        }
        if (!rejected([&](auto receive) { receive(0, 0, first, first.size() * pos2gpu::replay::bands); }, "incomplete", method)) return false;
        if (!rejected([&](auto receive) {
                receive(0, 0, first, first.size() * pos2gpu::replay::bands);
                receive(0, 0, first, first.size() * pos2gpu::replay::bands);
            }, "out-of-order", method)) return false;
        if (!rejected([&](auto receive) {
                receive(0, 0, first, first.size() * pos2gpu::replay::bands);
                throw std::runtime_error("cancelled replay");
            }, "cancelled replay", method)) return false;
        pos2gpu::ScopedAsyncErrors errors(std::make_shared<pos2gpu::AsyncErrorLog>());
        if (!rejected([&](auto receive) {
                receive(0, 0, first, first.size() * pos2gpu::replay::bands);
                pos2gpu::record_async_error("replay readback failed");
            }, "replay readback failed", method)) return false;
    }
    if (raw && !raw_windows(dir, replay)) return false;
    auto const fragments = real_fragments(entry.plot_id, entry.k, entry.strength);
    // An inverted pair can fall inside a task or across a split. Reject
    // either before handing the input back to the next GPU member.
    for (auto index : {fragments.size() / 2, fragments.size() - 2}) {
        auto broken = fragments;
        broken[index] = 0;
        bool consumed = false;
        try {
            pos2gpu::write_plot_file_parallel(path.string(), broken, entry, 2, {}, {}, nullptr,
                                             [&] { consumed = true; });
            return false;
        } catch (std::invalid_argument const&) {}
        if (consumed || std::filesystem::exists(path)) return false;
    }
    // A failed D2H may leave all of the previous member's valid fragments
    // in a pinned slot. Compression and the resume header both accept them.
    auto stale = entry;
    stale.group_id = derive_group_id(2);
    stale.plot_id = pos2gpu::plot_id_for_group(stale.group_id, stale.plot_index, stale.collection);
    bool rejected_copy = false;
    std::thread failed_gpu([&] {
        pos2gpu::record_async_error("injected final device copy failure");
        try { pos2gpu::write_plot_file_parallel(path.string(), fragments, stale); }
        catch (std::runtime_error const& e) {
            rejected_copy = std::string_view(e.what()).find("injected final device copy failure") != std::string_view::npos;
        }
    });
    failed_gpu.join();
    if (!rejected_copy || std::filesystem::exists(path) || pos2gpu::plot_file_matches(path.string(), stale)) return false;
#ifndef XCHPLOT2_NATIVE_CUDA
    // A shared SYCL queue can report the loss after the input slot was
    // returned. The final check must stop publication and retire the GPU.
    {
        pos2gpu::ScopedAsyncErrors scope(std::make_shared<pos2gpu::AsyncErrorLog>());
        try {
            pos2gpu::write_plot_file_parallel(path.string(), fragments, stale, 2, {}, {}, nullptr, [] {
                pos2gpu::record_async_error("ZE_RESULT_ERROR_DEVICE_LOST");
            });
            return false;
        } catch (pos2gpu::GpuOutputError const& e) {
            if (!pos2gpu::batch_device_lost(e) || std::filesystem::exists(path)) return false;
        }
    }
#endif
    auto expected = fragments;
    if (!raw) expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
    auto write = [&] { pos2gpu::write_plot_file_parallel(path.string(), fragments, entry); };
    auto refuses_replacement = [&] {
        std::ifstream before(path, std::ios::binary);
        std::string original{std::istreambuf_iterator<char>(before), {}};
        before.close();
        try { write(); return false; } catch (std::exception const&) {}
        std::ifstream after(path, std::ios::binary);
        return original == std::string(std::istreambuf_iterator<char>(after), {});
    };
    { std::ofstream unrelated(path); unrelated << "private recovery manifest\n"; }
    if (!refuses_replacement()) return false;
    std::filesystem::remove(path);
    {
        // Run an ordinary batch-style consumer with timing off for the group
        // file and on for the raw file. Both must publish normally.
        struct Capture {
            std::ostringstream text;
            std::streambuf* previous = std::cerr.rdbuf(text.rdbuf());
            bool previous_timing = pos2gpu::plot_runtime_options().phase_timing;
            ~Capture() {
                pos2gpu::plot_runtime_options().phase_timing = previous_timing;
                std::cerr.rdbuf(previous);
            }
        } capture;
        pos2gpu::plot_runtime_options().phase_timing = raw;
        std::async(std::launch::async, [&] {
            auto buffer = fragments;
            unsigned released = 0;
            pos2gpu::write_plot_file_parallel(path.string(), buffer, entry, 0, {}, {}, nullptr, [&] {
                std::vector<uint64_t>().swap(buffer);
                ++released;
            });
            if (released != 1) throw std::runtime_error("writer did not release its input exactly once");
        }).get();
        auto const report = capture.text.str();
        for (auto field : {"[phase-timing][writer] target=", " written_bytes=", " compression_ns=",
                           " write_ns=", " flush_ns=", " file_sync_ns=", " close_ns=", " publish_ns="}) {
            if ((report.find(field) != std::string::npos) != raw) {
                std::fprintf(stderr, "unexpected writer timing for %s (field %s)\n", entry.out_name.c_str(), field);
                return false;
            }
        }
    }
    // Cancel after the replacement has been flushed. The original file must
    // keep its identity and the temporary file must be removed.
    namespace io = group_grow::file_io;
    io::Stat original{}, kept{};
    if (io::inspect_link(path, &original, io::FileUse::ordinary)) return false;
    auto const before = filenames(dir);
    auto cancel_replacement = [&] {
        for (auto const& file : std::filesystem::directory_iterator(dir))
            if (!before.contains(file.path()) && std::filesystem::is_regular_file(file.symlink_status()) &&
                file.file_size() == static_cast<std::uintmax_t>(original.st_size))
                throw pos2gpu::PlotInterrupted{};
    };
    for (bool native : {false, true}) {
        try {
            if (native)
                pos2gpu::write_cpu_plot_file(path.string(), entry, 1,
                    pos2gpu::cpu::worker_peak(entry.k, 1, entry.strength), cancel_replacement);
            else pos2gpu::write_plot_file_parallel(path.string(), fragments, entry, 1, cancel_replacement);
            return false;
        } catch (pos2gpu::PlotInterrupted const&) {}
        if (io::inspect_link(path, &kept, io::FileUse::ordinary) || !io::same_file(original, kept)) return false;
        if (filenames(dir) != before) return false;
    }
    std::ifstream in(victim);
    std::string sentinel; std::getline(in, sentinel);
    if (sentinel != "preserve me" || std::filesystem::is_symlink(path)) return false;
    if (!pos2gpu::plot_file_matches(path.string(), entry)) return false;
    auto wrong = entry; wrong.plot_id[0] ^= 1;
    if (pos2gpu::plot_file_matches(path.string(), wrong)) return false;
    wrong = entry; wrong.memo.push_back(4);
    if (pos2gpu::plot_file_matches(path.string(), wrong)) return false;
    wrong.memo.clear();
    if (pos2gpu::plot_file_matches(path.string(), wrong)) return false;
    // Grow keeps this native lock across a publication rename. A competing
    // ordinary writer must preserve the file while another handle owns it.
    int const held = io::open_file(path, io::read_only | io::close_on_exec | io::no_follow, 0600, io::FileUse::ordinary);
    if (held < 0) return false;
    bool refused = false;
    if (!io::lock_file(held, io::lock_exclusive | io::lock_nonblocking, io::FileUse::ordinary)) {
        try { write(); }
        catch (std::exception const& error) { refused = std::string(error.what()).find("already in use") != std::string::npos; }
    }
    if (io::close_file(held) || !refused || pos2gpu::read_plot_file_fragments(path.string()) != expected) return false;
    for (int attempt = 0; attempt < 16; ++attempt) {
        std::exception_ptr errors[2];
        std::thread writers[2];
        for (int i = 0; i < 2; ++i) writers[i] = std::thread([&, i] {
            try { write(); } catch (...) { errors[i] = std::current_exception(); }
        });
        for (auto& writer : writers) writer.join();
        for (auto const& error : errors) if (error) {
            try { std::rethrow_exception(error); }
            catch (std::exception const& e) {
                std::printf("  FAIL concurrent writer: %s\n", e.what());
            }
            return false;
        }
        if (pos2gpu::read_plot_file_fragments(path.string()) != expected) return false;
    }
    auto const verification = pos2gpu::verify_plot_file(path.string(), 100, true);
    if (!verification.covers_group(true) || verification.members_sampled != 1) return false;
    if (!raw) {
        constexpr uint64_t memory_bytes = uint64_t(512) << 20;
        // k18 fits its validated index in 64 KiB beyond the fixed reader
        // reservation, below the old full expansion/re-encoding budget.
        pos2gpu::check_plot_file_structure_bounded(path.string(), (1 << 20) + (64 << 10));
        auto const bounded = pos2gpu::verify_plot_file_bounded(path.string(), {100, 1}, memory_bytes, {}, 1);
        if (bounded.full_proofs_validated != 1 || !bounded.trials || bounded.trials > 100) return false;
        auto rejects = [](auto operation) {
            try { operation(); } catch (std::exception const&) { return true; }
            return false;
        };
        if (!rejects([&] { pos2gpu::check_plot_file_structure_bounded(path.string(), 0); })) return false;
        if (!rejects([&] { pos2gpu::check_plot_file_structure_bounded(path.string(), 1); })) return false;
        if (!rejects([&] { pos2gpu::check_plot_file_structure_bounded(path.string(), memory_bytes,
            [] { throw std::runtime_error("cancelled structural check"); }); })) return false;
        unsigned cancellation_checks = 0;
        if (!rejects([&] { pos2gpu::check_plot_file_structure_bounded(path.string(), memory_bytes,
            [&] { if (++cancellation_checks == 2) throw std::runtime_error("cancelled structural check"); }); })) return false;
        if (!rejects([&] { pos2gpu::verify_plot_file_bounded(path.string(), {100, 1}, 1); })) return false;
        if (!rejects([&] { pos2gpu::verify_plot_file_bounded(path.string(), {100, 1}, memory_bytes,
            [] { throw std::runtime_error("cancelled proof sample"); }); })) return false;
        // A zero tail can decode to the same chunk sizes; production validation
        // must still reject a noncanonical index instead of accepting padding.
        { std::ofstream append(path, std::ios::binary | std::ios::app); append.put(0); }
        if (!rejects([&] { pos2gpu::check_plot_file_structure_bounded(path.string(), memory_bytes); })) return false;
        if (!rejects([&] { pos2gpu::verify_plot_file_bounded(path.string(), {100, 1}, memory_bytes); })) return false;
        write();
    }
    auto corrupt_u64 = [&](std::streamoff offset) {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        uint64_t const impossible = ~uint64_t{0};
        file.seekp(offset); file.write(reinterpret_cast<char const*>(&impossible), sizeof(impossible));
        file.close();
        bool rejected = !pos2gpu::plot_file_matches(path.string(), entry);
        if (!raw) {
            try { pos2gpu::check_plot_file_structure_bounded(path.string(), uint64_t(512) << 20); rejected = false; }
            catch (std::exception const&) {}
        }
        write();
        return rejected;
    };
    // Raw chunk count/offsets and grouped chunk-index offsets are bounded before use.
    if (raw) {
        if (!corrupt_u64(43 + entry.memo.size()) || !corrupt_u64(51 + entry.memo.size())) return false;
    } else if (!corrupt_u64(42)) return false;
    // The previous raw format must never be mistaken for a current plot.
    {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(4); file.put(1);
    }
    if (pos2gpu::plot_file_matches(path.string(), entry)) return false;
    if (!refuses_replacement()) return false;
    std::filesystem::remove(path);
    write();
    auto const size = std::filesystem::file_size(path);
    std::filesystem::resize_file(path, size - 1);
    if (pos2gpu::plot_file_matches(path.string(), entry)) return false;
    if (!raw) {
        try { pos2gpu::check_plot_file_structure_bounded(path.string(), uint64_t(512) << 20); return false; }
        catch (std::exception const&) {}
    }
    entry.memo[0] ^= 1;
    if (!refuses_replacement()) return false;
    entry.memo[0] ^= 1;
    write();
    if (!pos2gpu::plot_file_matches(path.string(), entry)) return false;
    { std::ofstream junk(path); junk << "pos2" << std::string(60, 'x'); }
    if (pos2gpu::plot_file_matches(path.string(), entry) || !refuses_replacement()) return false;
    if (!raw && !group_delta_boundaries(dir, entry)) return false;
    if (!raw && !tail_guard_handoff()) {
        std::cerr << "a retiring GPU left a pending row without a worker\n";
        return false;
    }
    if (!raw && !cpu_memory_handoff()) {
        std::cerr << "CPU memory waits stranded or delayed the final plot\n";
        return false;
    }
    if (!raw && !publication_retry(entry)) {
        std::cerr << "failed publication handoff was counted twice or replaced on retry\n";
        return false;
    }
    std::printf("  OK exclusive temp, concurrent writers, resume identity/bounds, and %zu full proofs\n",
                verification.full_proofs_validated);
    return true;
}

} // namespace

int main()
{
    if (!standby_after_loss()) {
        std::cerr << "GPU loss did not preserve a clean standby and temporary memory refusals\n";
        return 1;
    }
    bool all_ok = replay_merge();
    auto id = derive_group_id(123);
    try {
        (void)pos2gpu::cpu::Layout(28, 2).peak_bytes(18);
        return 1;
    } catch (std::invalid_argument const&) {}
    // Block padding must fit the per-bucket row offset before allocation.
    try {
        const pos2gpu::cpu::Layout layout(28, 2);
        (void)layout.blocks(UINT32_MAX, layout.buckets);
        return 1;
    } catch (std::length_error const&) {}
    try {
        const auto too_small = pos2gpu::cpu::Layout(18, 2).peak_bytes() - 1;
        pos2gpu::native_cpu_fragments(id.data(), 18, 2, 2, too_small, {});
        return 1;
    } catch (std::length_error const&) {}
    struct Cancelled {};
    unsigned polls = 0;
    try {
        pos2gpu::native_cpu_fragments(id.data(), 18, 2, 2, pos2gpu::cpu::member_peak(18, 2), [&] {
            if (++polls >= 6) throw Cancelled{};
        });
        return 1;
    } catch (Cancelled const&) {}

    // Round-trip over varied plot ids at k=18, strength=2 — uses the real
    // CPU plotter to produce fragment streams that are guaranteed valid
    // inputs to the compression format.
    for (uint32_t seed : {1u, 2u, 17u, 42u, 0xCAFEBABEu, 0xDEADBEEFu}) {
        all_ok = run_one("k18s2",   seed, 18, 2, false) && all_ok;
    }
    // Boundary seeds.
    for (uint32_t seed : {0u, 0xFFFFFFFFu, 0x80000000u}) {
        all_ok = run_one("boundary", seed, 18, 2, false) && all_ok;
    }
    // Different strength, same k.
    for (uint32_t seed : {1u, 17u}) {
        all_ok = run_one("k18s4",   seed, 18, 4, false) && all_ok;
    }

    // One lane at k=20 gives the direct index two rows per target.
    // Exercise multiple probe batches and partially filled bucket tails.
    all_ok = run_one("k20s2", 1, 20, 2, false, 1) && all_ok;
    // Within one member, T1 can partition queries while T2/T3 share an index.
    const pos2gpu::cpu::Layout mixed(20, 3);
    if (mixed.peak_bytes(5) >= mixed.peak_bytes(2)) return 1;
    all_ok = run_one("k20s5", 2, 20, 5, false) && all_ok;
    // Six lanes at k=22 leave room for only one duplicate per three targets.
    // Replay overflowing bins without losing or double-counting matches.
    all_ok = run_one("k22s2-replay", 2, 22, 2, false, 6) && all_ok;
    // Twelve lanes at k=22 give each right index fewer rows than one input
    // bucket. Repeated tiles must preserve every matching pair and duplicate.
    all_ok = run_one("k22s2", 2, 22, 2, false, 12) && all_ok;
    // Two keys share each retirement region at strength 3. Retiring after
    // just the first key would silently drop right-hand matches.
    all_ok = run_one("k22s3", 2, 22, 3, false, 4) && all_ok;
    all_ok = run_one("raw-k18s2", 1, 18, 2, true) && all_ok;
    all_ok = file_safety(false) && all_ok;
    all_ok = file_safety(true) && all_ok;
    std::printf("\n==> %s\n", all_ok ? "ALL OK" : "FAIL");
    return all_ok ? 0 : 1;
}
