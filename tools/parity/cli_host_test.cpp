#include "host/PlotRuntimeOptions.hpp"
// Exercise the real CLI/config/manifest code; plotting entry points are inert.
#undef NDEBUG
#ifdef XCHPLOT2_NATIVE_CUDA
#include "gpu/CudaDeviceList.hpp"
#else
#include "gpu/SyclDeviceList.hpp"
#endif
#include "host/BatchPlotter.hpp"
#include "host/BatchGpuSelection.hpp"
#include "../xchplot2/device_options.hpp"
#include "../xchplot2/doctor.hpp"
#include "host/Cancel.hpp"
#include "host/GroupFile.hpp"
#include "host/DashboardPreferences.hpp"
#include "host/WindowsFile.hpp"
#include "host/GroupPlotter.hpp"
#include "host/ShellArgument.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/VramBudget.hpp"
#include "pos2_keygen.h"
#ifdef XCHPLOT2_GROUP_COMMANDS
#include "../xchplot2/group_commands.hpp"
#endif
#include <cassert>
#include <csignal>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#ifdef __linux__
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif
#ifdef _WIN32
#include <windows.h>
#include <aclapi.h>
#endif
#ifdef CLI_TEST_WRAP_DIRECTORY_SYNC
#include <sys/stat.h>
enum class DirectoryFailure { none, sync, close, unsupported_sync };
static DirectoryFailure directory_failure = DirectoryFailure::none;
static int exclusive_rename_error = 0;
static std::string unsupported_link_target;
extern "C" int __real_link(char const*, char const*);
extern "C" int __wrap_link(char const* from, char const* to)
{
    if (unsupported_link_target == to) { errno = EOPNOTSUPP; return -1; }
    return __real_link(from, to);
}
extern "C" int __real_renameat2(int, char const*, int, char const*, unsigned);
extern "C" int __wrap_renameat2(int from, char const* old_name, int to, char const* new_name, unsigned flags)
{
    if (exclusive_rename_error && flags == RENAME_NOREPLACE) { errno = exclusive_rename_error; return -1; }
    return __real_renameat2(from, old_name, to, new_name, flags);
}
static struct stat manifest_directory{};
static thread_local int synced_directory = -1;
extern "C" int __real_fsync(int);
extern "C" int __wrap_fsync(int fd)
{
    struct stat info{};
    if (directory_failure != DirectoryFailure::none && !::fstat(fd, &info) &&
        info.st_dev == manifest_directory.st_dev && info.st_ino == manifest_directory.st_ino) {
        if (directory_failure == DirectoryFailure::sync) { errno = EIO; return -1; }
        if (directory_failure == DirectoryFailure::unsupported_sync) { errno = EOPNOTSUPP; return -1; }
        synced_directory = fd;
    }
    return __real_fsync(fd);
}
extern "C" int __real_close(int);
extern "C" int __wrap_close(int fd)
{
    int const result = __real_close(fd);
    if (fd == synced_directory && fd >= 0) { synced_directory = -1; errno = EIO; return -1; }
    return result;
}
#endif

extern "C" int xchplot2_main(int, char**);
namespace {
size_t verified_trials = 0;
bool verified_full = false;
pos2gpu::VerifyDevices verified_devices;
std::vector<pos2gpu::GpuDeviceInfo> visible_gpus;
int gpu_discovery_calls = 0;
bool fail_gpu_discovery = false;
pos2gpu::BatchOptions last_options;
pos2gpu::GpuPlotOptions last_test_options;
int batch_calls = 0;
#ifdef XCHPLOT2_GROUP_COMMANDS
pos2gpu::GroupOptions last_group_options;
std::optional<pos2gpu::GroupIndexLimit> group_index_failure;
int group_calls = 0;
std::vector<std::filesystem::path> checked_group_directories;
std::vector<std::filesystem::path> checked_group_paths;
std::vector<std::string> last_compute;
#endif
std::vector<pos2gpu::BatchEntry> last_entries;
std::size_t write_limit = std::numeric_limits<std::size_t>::max();
bool fail_remaining = false;
bool throw_remaining = false;
bool lose_gpu = false;
bool sample_shared_gpu = false;
std::filesystem::path disappearing_bench_directory;
class TestGpuUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
int keygen_calls = 0;
int interrupt_keygen_call = 0;
int cli(std::vector<std::string> args, char const* program = "xchplot2")
{
    args.insert(args.begin(), program);
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    return xchplot2_main(static_cast<int>(argv.size()), argv.data());
}
void put(std::filesystem::path const& path, std::string const& data)
{
    std::ofstream out(path, std::ios::binary); out << data; assert(out.good());
}
}
namespace pos2gpu {
std::array<uint8_t, 32> plot_id_for_group(
    std::array<uint8_t, 32> const& group, uint16_t index, uint8_t meta)
{
    auto id = group;
    id[29] ^= uint8_t(index >> 8);
    id[30] ^= uint8_t(index);
    id[31] ^= uint8_t(meta ^ 0xa5);
    return id;
}
#ifdef XCHPLOT2_NATIVE_CUDA
CudaDeviceQueryResult list_cuda_devices() { return {}; }
#endif
std::vector<GpuDeviceInfo> list_gpu_devices()
{
    ++gpu_discovery_calls;
    if (fail_gpu_discovery) throw std::runtime_error("GPU discovery unavailable");
    return visible_gpus;
}
std::string plot_to_file(GpuPlotOptions const& options, std::string const&)
{ last_test_options = options; return {}; }
std::vector<std::string> worker_labels(std::vector<int> const& d) { return std::vector<std::string>(d.size(), "test"); }
bool batch_gpu_unavailable(std::exception const& error) { return dynamic_cast<TestGpuUnavailable const*>(&error); }
size_t batch_worker_count(BatchOptions const&, int, int) { return 1; }
BatchResult run_batch(std::vector<BatchEntry> const& entries, BatchOptions const& opts)
{
    ++batch_calls; last_options = opts; last_entries = entries;
    BatchResult result;
    WorkerTimeline worker;
    if (opts.device_ids.size() > 1 && (opts.shard_plot || opts.pipeline_plot)) {
        worker.device_id = opts.device_ids.front();
        worker.team_devices = opts.device_ids;
        worker.team_strategy = opts.shard_plot ? "shard-plot" : "pipeline-plot";
        // Stage placement can differ from the requested device order.
        if (opts.pipeline_plot) std::reverse(worker.team_devices.begin(), worker.team_devices.end());
    }
    for (auto const& entry : entries) {
        auto const path = group_grow::file_io::native_path(entry.out_dir) / group_grow::file_io::native_path(entry.out_name);
        if (opts.skip_existing && std::filesystem::exists(path)) {
            ++result.plots_skipped;
            if (opts.on_plot_ready) opts.on_plot_ready(entry);
            continue;
        }
        if (result.plots_written == write_limit) {
            if (lose_gpu) {
                if (throw_remaining) throw TestGpuUnavailable("test GPU unavailable");
                ++result.plots_failed;
                result.lost_gpu_devices.insert(0);
                break;
            }
            if (throw_remaining) throw std::runtime_error("test write failure");
            if (fail_remaining) { ++result.plots_failed; continue; }
            break;
        }
        put(path, "stub plot");
        if (opts.on_plot_visible) {
            PublishedPlotFile file;
            assert(group_grow::file_io::inspect_link(path, &file.info, group_grow::file_io::FileUse::ordinary) == 0);
            opts.on_plot_visible(entry, std::move(file));
        }
        ++result.plots_written;
        if (opts.on_plot_ready) opts.on_plot_ready(entry);
        worker.completion_seconds.push_back(worker.completion_seconds.size() + 1);
    }
    if (!disappearing_bench_directory.empty())
        assert(std::filesystem::remove(disappearing_bench_directory));
    if (sample_shared_gpu) {
        // The shared RTX 4090 finished the queue while board-wide usage rose
        // 5,074 MiB, above the worker's 4,808 MiB allowance.
        auto const peak = check_sampled_vram_peak(5074ULL << 20, 4808ULL << 20, plot_runtime_options().check_vram);
        assert(peak != VramPeakResult::WithinBudget);
        if (peak == VramPeakResult::Failure) throw std::runtime_error("VRAM assertion failed");
    }
    result.bytes_written = 9 * result.plots_written;
    result.total_wall_seconds = entries.size(); result.workers.push_back(worker);
    return result;
}
#ifdef XCHPLOT2_GROUP_COMMANDS
void prepare_group_compute(GroupOptions&, bool) {}
void change_dashboard_plotting_pool(std::filesystem::path const&, std::string const&, bool,
    std::stop_token, std::function<void(std::string)> const&) {}
bool saved_compute_available(std::filesystem::path const&, std::string*, bool) { return false; }
std::array<uint8_t, 32> compute_owner_seed(std::array<uint8_t, 32> const& seed, std::string_view owner)
{ auto result = seed; for (size_t i = 0; i < owner.size(); ++i) result[i % result.size()] ^= uint8_t(owner[i]); return result; }
#ifdef __linux__
std::vector<std::string> local_nvme_devices(std::filesystem::path const&) { return {}; }
#endif
std::string inspect_loaded_plot(std::filesystem::path const&, group_grow::LoadedPlot const&) { return {}; }
std::vector<FillStorageCheck> inspect_fill_storage(std::vector<std::filesystem::path> const& paths, uint64_t)
{
    if (paths.empty()) return {};
    auto const& root = paths.front();
    return {{root / "mounted", "read-only mount"}, {root / "other", "outside the saved job", true}};
}
int run_group(GroupOptions const& options)
{ ++group_calls; last_group_options = options; return 0; }
void install_farm_output_checks() {}
void check_collection_outputs(PlotCollectionSet const&, std::filesystem::path const&, BatchOptions const&) {}
void locate_saved_plot_outputs(std::vector<BatchEntry>&, BatchOptions const&) {}
void check_group_output_directory(std::filesystem::path const& directory)
{ checked_group_directories.push_back(directory); }
void check_group_output_path(std::filesystem::path const& path)
{ checked_group_paths.push_back(path); }
BatchResult run_group_batch(std::vector<BatchEntry> const& entries, BatchOptions const& opts, GroupOptions group)
{
    ++group_calls;
    last_group_options = group;
    if (group_index_failure) throw *group_index_failure;
    return run_batch(entries, opts);
}
int run_compute_broker(int argc, char** argv)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_worker(int argc, char** argv, std::string_view)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_pool_command(int argc, char** argv)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_membership(int argc, char** argv)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_discover(int argc, char** argv)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_approval(int argc, char** argv)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_status(int argc, char** argv)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_service(int argc, char** argv, bool, bool)
{ last_compute.assign(argv, argv + argc); return 0; }
int run_compute_firewall(int argc, char** argv)
{ last_compute.assign(argv, argv + argc); return 0; }
#endif
VerifyResult verify_plot_file(std::string const& path, size_t trials, bool full, VerifyDevices const& devices,
                             VerifyProgress const& progress)
{
    verified_trials = trials; verified_full = full; verified_devices = devices;
    VerifyResult result;
    result.trials = trials;
    result.member_count = 1;
    if (path == "no-chains.gplot") return result;
    if (path == "invalid-proof.gplot") throw std::runtime_error("Quality chain has no valid full proof");
    result.challenges_with_proof = result.proofs_found = 1;
    result.members_sampled = 1;
    if (path.ends_with("partial-sample.gplot")) result.member_count = 2;
    if (path.ends_with("unavailable.gplot")) throw VerifyDeviceError("GPU unavailable. Retry with --devices cpu.");
    if (path.ends_with("low-ram.gplot")) throw VerifyResourcesUnavailable("Free memory and retry.");
    if (progress) progress(0, 0, result.member_count);
    if (full) {
        result.full_proofs_validated = 1;
        result.min_full_proofs_per_member = result.member_count == 1;
        if (path == "gpu-fallback.gplot") result.device_warnings.emplace_back("GPU candidate search failed");
        else result.proof_gpu_devices = devices.gpu_ids;
        if (result.proof_gpu_devices.empty()) result.cpu_candidate_searches = 1;
    }
    return result;
}
}
extern "C" {
int pos2_keygen_decode_address(char const*, uint8_t*) { return POS2_BAD_ADDRESS; }
int pos2_sha256_segments(pos2_sha256_segment const*, size_t, uint8_t*) { return POS2_BAD_HASH_INPUT; }
bool pos2_keygen_matches_memo(uint8_t const* memo, size_t size, uint8_t, uint8_t const* id)
{ return (size == 112 || size == 128) && std::equal(memo + size - 32, memo + size, id); }
int pos2_keygen_derive_group(uint8_t const* seed, size_t, uint8_t const* farmer, uint8_t const* pool,
    int kind, uint8_t, uint8_t* id, uint8_t* memo, size_t* size)
{
    if (++keygen_calls == interrupt_keygen_call) std::raise(SIGINT);
    std::copy_n(seed, 32, id);
    std::size_t const pool_size = kind == POS2_POOL_PK ? 48 : 32;
    std::copy_n(pool, pool_size, memo);
    std::copy_n(farmer, 48, memo + pool_size);
    std::copy_n(seed, 32, memo + pool_size + 48);
    *size = pool_size + 80;
    return POS2_OK;
}
int pos2_keygen_derive_subseed(uint8_t const* seed, uint64_t index, uint8_t* out)
{
    std::copy_n(seed, 32, out);
    for (int i = 0; i < 8; ++i) out[i] ^= static_cast<uint8_t>(index >> (8 * i));
    return POS2_OK;
}
}
int main(int argc, char** argv)
{
#ifdef _WIN32
    auto const executable = std::filesystem::absolute(argv[0]);
    if (executable.filename() == "quote'_test.exe") {
        put(executable.parent_path().parent_path() / "executed", "executed");
        return 17;
    }
#else
    (void)argc; (void)argv;
#endif
    std::filesystem::path dir;
    std::random_device random;
    do { dir = std::filesystem::temp_directory_path() / ("xchplot2 cli é-" + std::to_string(random())); }
    while (!std::filesystem::create_directory(dir));
    auto const config = dir / "config.toml", manifest = dir / "manifest.tsv";
    auto line = [&](std::string const& fields, std::string const& name = "plot.gplot") {
        std::ostringstream row;
        row << fields << ' ' << std::string(64, 'a') << " 00 "
            << std::quoted(dir.string()) << ' ' << std::quoted(name) << '\n';
        return row.str();
    };
    auto capture = [&](std::vector<std::string> const& command, std::string* errors = nullptr,
                       char const* program = "xchplot2") {
        std::ostringstream output, error;
        auto* previous = std::cout.rdbuf(output.rdbuf());
        auto* previous_error = errors ? std::cerr.rdbuf(error.rdbuf()) : nullptr;
        int const code = cli(command, program);
        std::cout.rdbuf(previous);
        if (errors) { std::cerr.rdbuf(previous_error); *errors = error.str(); }
        return std::pair{code, output.str()};
    };
    {
        using namespace pos2gpu;
        BatchOptions selection;
        constexpr auto pci = "pci:0000:2a:00.0";
        assert(parse_devices_arg("cpu,pci:00000000:2A:00.0:tiny,gpu1", selection));
        assert(selection.pci_device_tiers.at(pci) == "tiny" && selection.use_all_cpu_nodes);
        GpuDeviceInfo first{}, other{};
        first.id = 1; first.backend = "cuda"; first.physical_identity = pci; first.auto_dispatchable = true;
        other.id = 0; other.backend = "cuda"; other.physical_identity = "pci:0000:01:00.0";
        auto bound = selection;
        bind_batch_pci_devices(bound, std::vector{other, first});
        assert(bound.device_ids == std::vector<int>{1} && bound.per_device_tier.at(1) == "tiny");
        std::swap(first.id, other.id);
        assert(gpu_at_pci(pci, std::vector{first, other}) == 0);
        auto rejected = [](auto run) { try { run(); return false; } catch (std::invalid_argument const&) { return true; } };
        assert(rejected([&] { gpu_at_pci(pci, std::vector{other}); }));
        auto alias = first; alias.id = 2; alias.backend = "opencl"; alias.auto_dispatchable = false;
        assert(gpu_at_pci(pci, std::vector{alias, first}) == 0);
        alias.backend = "cuda";
        assert(rejected([&] { gpu_at_pci(pci, std::vector{first, alias}); }));
        assert(parse_devices_arg("gpu0:plain,pci:0000:2a:00.0:tiny", selection));
        assert(rejected([&] { bind_batch_pci_devices(selection, std::vector{first}); }));
        assert(parse_devices_arg("cpu", selection) && selection.pci_device_tiers.empty());
        assert(!parse_devices_arg("pci:0000:00:00.8", selection));
        assert(!parse_devices_arg("pci:0000:00:20.0", selection));
        assert(!parse_devices_arg("pci:0000:01:00.0:", selection));
        assert(!parse_devices_arg("pci:01:00", selection));
        assert(!parse_devices_arg("gpu0:pool", selection));
        assert(parse_devices_arg("gpu0:pinned", selection) == group_grow::valid_gpu_tier("pinned"));
    }
    put(manifest, line("18 2 0 0 gplot-v2"));
    assert(cli({"batch", manifest.string(), "--config", (dir / "absent.toml").string()}) == 1);
    assert(cli({"batch", manifest.string(), "--config", dir.string()}) == 1);
    assert(cli({"batch", manifest.string(), "--config", ""}) == 1);
    {
        auto const settings = dir / "settings";
        auto const automatic = settings / "xchplot2" / "config.toml";
        std::filesystem::create_directories(automatic.parent_path());
#ifdef _WIN32
        auto const variable = "APPDATA";
        auto set_base = [&](char const* base) { _putenv_s(variable, base ? base : ""); };
#else
        auto const variable = "XDG_CONFIG_HOME";
        auto set_base = [&](char const* base) { if (base) ::setenv(variable, base, 1); else ::unsetenv(variable); };
#endif
        auto const* original = std::getenv(variable);
        auto const saved = original ? std::optional<std::string>(original) : std::nullopt;
        set_base(settings.string().c_str());
        {
            auto const before = gpu_discovery_calls;
            auto const health = pos2gpu::doctor::nvme_health(
                R"({"nvme_smart_health_information_log":{"percentage_used":103,"critical_warning":2,"data_units_written":10}})");
            assert(health && health->used == 103 && health->warning == 2 && health->host_bytes == 5120000 &&
                !pos2gpu::doctor::nvme_health(R"({"nvme_smart_health_information_log":{"percentage_used":0}})") &&
                !pos2gpu::doctor::nvme_health("unsupported") &&
                !pos2gpu::doctor::nvme_health(R"({"nvme_smart_health_information_log":{"percentage_used":1,"critical_warning":256}})"));
            {
                std::string ns(4096, 0), log(512, 0);
                auto estimate = [&]
                {
                    using Args = std::vector<std::filesystem::path>;
                    return pos2gpu::doctor::nvme_amplification("/dev/nvme3n2", [&](Args const& args, size_t size)
                    {
                        if (size == 4096)
                        {
                            assert((args == Args{"id-ns", "/dev/nvme3n2", "--output-format=binary"}));
                            return ns;
                        }
                        assert((size == 512 && args == Args{"endurance-log", "/dev/nvme3n2", "--group-id=384",
                                                           "--output-format=binary"}));
                        return log;
                    });
                };
                assert(estimate().empty());
                ns[102] = char(128);
                ns[103] = 1;
                assert(estimate().empty());
                log[64] = 2;
                log[80] = 3;
                assert(estimate().empty()); // Rounded GB counts are too coarse.
                log[65] = 2;
                log[81] = 3;
                assert(estimate().find("1.5x for endurance group 384") != std::string::npos);
                log[81] = 1;
                assert(estimate().empty());
                log[72] = 2;
                log[88] = 5;
                assert(estimate().find("2.5x") != std::string::npos);
                log.replace(80, 16, 16, char(255));
                assert(estimate().empty());
                log.resize(511);
                assert(estimate().empty());
                ns.resize(103);
                assert(estimate().empty());
            }
            auto const [help_status, help] = capture({"doctor", "--json", "--help"});
            assert(help_status == 0 && help.find("Usage:") != std::string::npos && gpu_discovery_calls == before);
            assert(help.find("--verbose") != help.npos && help.find("--verbose") == help.rfind("--verbose"));
            std::filesystem::create_directory(dir / "mounted");
            {
                auto const scan = dir / "scan";
                std::filesystem::create_directory(scan);
                put(scan / "a.gplot", "a");
                put(scan / "b.gplot", "b");
                int visits = 0;
                pos2gpu::plot_directory::walk({scan}, false,
                    [&](auto const&, auto const&) { ++visits; return false; },
                    [](auto const&, auto const&) { assert(false); });
                assert(visits == 1);
                for (auto name : {".xchplot2", ".xchplot2-work", ".xchplot2-work-42", ".xchplot2-farm"}) {
                    std::filesystem::create_directory(scan / name);
                    put(scan / name / "copy.gplot", "copy");
                }
                std::set<std::filesystem::path> seen;
                pos2gpu::plot_directory::walk({scan}, true,
                    [&](auto const& path, auto const&) { seen.insert(path); return true; },
                    [](auto const&, auto const&) { assert(false); });
                assert(seen.size() == 3 && seen.contains(scan / ".xchplot2-farm" / "copy.gplot"));
            }
            {
                auto const scan = dir / "changing";
                auto const first = scan / "first", second = scan / "second";
                for (auto const& drive : {first, second}) {
                    std::filesystem::create_directories(drive);
                    put(drive / "member.gplot", "plot");
                }
                // Both directories have been queued before either is visited.
                std::filesystem::path replaced, failed;
                pos2gpu::plot_directory::walk({scan}, false,
                    [&](auto const& path, auto const&) {
                        assert(replaced.empty());
                        replaced = path.parent_path() == first ? second : first;
                        std::filesystem::rename(replaced, dir / "offline");
                        std::filesystem::create_directory(replaced);
                        return true;
                    }, [&](auto const& path, char const* reason) {
                        assert(failed.empty() && std::string_view(reason).find("mount") != std::string_view::npos);
                        failed = path;
                    });
                assert(!replaced.empty() && failed == replaced);
                // The first drive can also be unplugged after its files
                // were checked while we are still scanning the second.
                put(replaced / "member.gplot", "replacement");
                replaced.clear();
                failed.clear();
                pos2gpu::plot_directory::walk({scan}, false,
                    [&](auto const& path, auto const&) {
                        if (replaced.empty()) replaced = path.parent_path();
                        else {
                            assert(path.parent_path() != replaced);
                            std::filesystem::rename(replaced, dir / "unmounted");
                            std::filesystem::create_directory(replaced);
                        }
                        return true;
                    }, [&](auto const& path, char const* reason) {
                        assert(failed.empty() && std::string_view(reason).find("mount") != std::string_view::npos);
                        failed = path;
                    });
                assert(!replaced.empty() && failed == replaced);
                // Doctor can receive these same drives as separate roots.
                // Check both the still-pending drive and the completed one.
                for (bool before : {true, false}) {
                    put(first / "member.gplot", "first");
                    put(second / "member.gplot", "second");
                    replaced.clear(); failed.clear();
                    size_t visits = 0;
                    pos2gpu::plot_directory::walk({first, second}, true,
                        [&](auto const& path, auto const&) {
                            ++visits;
                            if (visits == 1) replaced = before ? (path.parent_path() == first ? second : first) : path.parent_path();
                            if (visits == (before ? 1u : 2u)) {
                                std::filesystem::rename(replaced, dir / (before ? "queued-root" : "finished-root"));
                                std::filesystem::create_directory(replaced);
                            }
                            return true;
                        }, [&](auto const& path, char const* reason) {
                            assert(failed.empty() && std::string_view(reason).find("mount") != std::string_view::npos);
                            failed = path;
                        });
                    assert(visits == (before ? 1u : 2u) && failed == replaced);
                }
            }
            auto const [ok, report] = capture({"doctor", "--json", dir.string()});
            assert(report.find(std::string("\"gpu_build\":\"") + pos2gpu::gpu_build + '"') != report.npos);
            assert(ok == 0 && report.find("\"ok\":true") != std::string::npos && report.find("Storage") != std::string::npos);
#ifdef XCHPLOT2_GROUP_COMMANDS
            assert(report.find("Storage selected by fill") != report.npos && report.find("read-only mount") != report.npos &&
                report.find("Skipped by fill") != report.npos && report.find("outside the saved job") != report.npos);
#endif
            pos2gpu::GpuDeviceInfo device{};
            device.name = "test GPU"; device.backend = "test"; device.auto_dispatchable = true;
            device.vram_bytes = 8ULL << 30;
            visible_gpus = {device};
            auto gpu_report = [&] { return capture({"doctor", "--json"}).second; };
            assert(gpu_report().find("Cannot check free device memory") != std::string::npos);
            visible_gpus.front().free_memory_bytes = 0;
            auto const busy = gpu_report();
            assert(busy.find("0 B free of 8 GiB") != busy.npos && busy.find("--devices cpu") != busy.npos);
            visible_gpus.front().free_memory_bytes = 6ULL << 30;
            visible_gpus.front().host_unified_memory = true;
            assert(gpu_report().find("6 GiB free of 8 GiB shared memory") != std::string::npos);
            visible_gpus.clear();
            assert(!std::filesystem::exists(dir / "mounted" / ".xchplot2"));
            assert(!std::filesystem::exists(dir / ".xchplot2"));
            assert(cli({"doctor", "--replot", "--chia-root", (dir / "absent").string()}) == 2);
            auto const [missing, checks] = capture({"doctor", "--quiet", "--chia-root", (dir / "no-root").string(),
                                                    "--chia-executable", (dir / "no-cli").string()});
            assert(missing == 2 && checks.find("[error] Chia config") != checks.npos && checks.find("no-root") != checks.npos &&
                checks.find("--chia-root") != checks.npos && checks.find("[error] Chia CLI") != checks.npos &&
                checks.find("no-cli") != checks.npos && checks.find("--chia-executable") != checks.npos);
#ifndef _WIN32
            auto const reader = dir / "reader";
            std::filesystem::create_directories(reader / "config");
            put(reader / "config/config.yaml", "private content");
            std::filesystem::permissions(reader / "config", std::filesystem::perms::none);
            auto const [blocked, restricted] = capture({"doctor", "--json", "--chia-root", reader.string(),
                                                       "--chia-executable", manifest.string()});
            if (::access((reader / "config").c_str(), X_OK))
                assert(restricted.find("\"name\":\"Chia config\",\"status\":\"error\"") != restricted.npos);
            std::filesystem::permissions(reader / "config", std::filesystem::perms::owner_all);
            assert(blocked == 2 && restricted.find("\"name\":\"Chia CLI\",\"status\":\"error\"") != restricted.npos &&
                restricted.find("execute") != restricted.npos && restricted.find("private content") == restricted.npos);
#endif
            assert(cli({"doctor", "--inspect", dir.string()}) == 1);
            assert(cli({"doctor", "--inspect", "--live"}) == 1);
            assert(cli({"doctor", "--inspect", "--no-inspect", dir.string()}) == 0);
            assert(cli({"doctor", "--save-plan", (dir / "no-write").string()}) != 0 && !std::filesystem::exists(dir / "no-write"));
            gpu_discovery_calls = before;
        }
        assert(cli({"verify", "test.gplot"}) == 0 && verified_trials == 100);
        using namespace group_grow;
        auto const preference = automatic.parent_path() / "dashboard.appearance";
        assert(resolve_dashboard_appearance({}) == DashboardAppearance{} && !std::filesystem::exists(preference));
        put(automatic, "[defaults]\ntui-layout=instrument\ntui-theme=light\n");
        assert(cli({"verify", "test.gplot"}) == 0 && !std::filesystem::exists(preference));
        DashboardAppearance const saved_view{DashboardLayout::explorer, DashboardTheme::mint};
        assert(save_dashboard_appearance(saved_view).empty() && resolve_dashboard_appearance({}) == saved_view);
        assert(pos2gpu::ConfigFile::load(automatic.string()).get("defaults", "tui-theme") == "light");
        DashboardAppearanceOptions explicit_theme;
        explicit_theme.set("--tui-theme", "mono");
        assert((resolve_dashboard_appearance(explicit_theme) == DashboardAppearance{DashboardLayout::explorer, DashboardTheme::mono}));
        assert(save_dashboard_appearance({DashboardLayout::instrument, DashboardTheme::amber}).empty());
        assert(resolve_dashboard_appearance({}).theme == DashboardTheme::amber);
        put(preference, "unrecognized or incomplete\n");
        assert(resolve_dashboard_appearance({}) == DashboardAppearance{});
        std::filesystem::remove(preference);
        std::filesystem::create_directory(preference);
        assert(!save_dashboard_appearance(saved_view).empty() && std::filesystem::is_directory(preference));
        std::filesystem::remove(preference);
        put(automatic, "[verify]\ntrials = 2\n");
        assert(cli({"verify", "test.gplot"}) == 0 && verified_trials == 2);
        put(automatic, "trials=3\nfull=true\n");
        assert(cli({"verify", "test.gplot"}) == 0 && verified_trials == 3 && verified_full);
        put(automatic, "trials=3\nfull=true\n[defaults]\ntrials=4\n[verify]\nfull=false\n");
        assert(cli({"verify", "test.gplot"}) == 0 && verified_trials == 4 && !verified_full);
        assert(cli({"verify", "test.gplot", "--trials", "5", "--full"}) == 0 && verified_trials == 5 && verified_full);
        put(automatic, "[verify\n");
        assert(cli({"verify", "test.gplot"}) == 1);
        put(automatic, "[verify]\nfull = perhaps\n");
        assert(cli({"verify", "test.gplot"}) == 1);
        for (auto const* malformed : {"[verify]]\ntrials = 7\n", "[verify]\ntrials =\n",
                                      "[verify]\ntrials = 2\ntrials = 7\n", "[verify]\ntrials = [2, 7]\n"}) {
            put(automatic, malformed);
            assert(cli({"verify", "test.gplot"}) == 1);
        }
        // Syntax errors in another valid section still identify the offending line.
        for (auto const* malformed : {"out\"=plots", "out[0]=plots", "out name=plots", "out=broken\"tail",
                                      "out='plots'", "out=[missing", "out=extra]", "out={open",
                                      "out==plots", "out=two tokens"}) {
            put(automatic, std::string("[plot]\n") + malformed + '\n');
            std::string errors;
            assert(capture({"verify", "test.gplot"}, &errors).first == 1);
            assert(errors.find(automatic.string() + ":2:") != errors.npos);
        }
        put(automatic, "[verify]\ntrials = 2\n");
#ifndef _WIN32
        std::filesystem::permissions(automatic, std::filesystem::perms::none);
        if (!std::ifstream{automatic}) assert(cli({"verify", "test.gplot"}) == 1);
        std::filesystem::remove(automatic);
        std::filesystem::create_symlink(dir / "missing-target", automatic);
        assert(cli({"verify", "test.gplot"}) == 1);
#endif
        set_base(saved ? saved->c_str() : nullptr);
    }
    put(config, "");
    assert(cli({"batch", dir.string(), "--config", config.string()}) == 2);
#ifdef XCHPLOT2_NATIVE_CUDA
    for (std::vector<std::string> command : std::vector<std::vector<std::string>>{
             {"bench"}, {"plot"}, {"batch", dir.string()}}) {
        command.insert(command.end(), {"--tier", "pinned", "--config", config.string()});
        std::string errors;
        assert(capture(command, &errors).first == 1);
        assert(errors.find("--tier expects") != errors.npos);
    }
#endif
    auto empty_manifest = dir / "empty.tsv";
    put(empty_manifest, "# unfinished job\n");
    assert(cli({"batch", empty_manifest.string(), "--resume", "--config", config.string()}) == 2);
    put(config, "");
    put(config, "this is not valid configuration\n");
    {
        auto const* program = "user's tools/xchplot2-cuda";
        auto const quoted = pos2gpu::shell_program(program);
        auto help = [&](std::vector<std::string> command)
        {
            command.insert(command.end(), {"--config", config.string()});
            auto const [code, text] = capture(command, nullptr, program);
            assert(code == 0);
            return text;
        };
        assert(help({"--help"}).starts_with("Usage: " + quoted + " COMMAND"));
        assert(help({"--help-all"}).find(quoted + " verify ") != std::string::npos);
        auto const verify = help({"verify", "--help"});
        assert(verify.starts_with("Usage: " + quoted + " verify ") &&
            verify.find(quoted + " verify --recursive") != std::string::npos &&
            verify.find("Use " + quoted + " verify --help-all") != std::string::npos);
        std::string error;
        assert(help({"batch", "--help-all"}).find(quoted + " batch ") != std::string::npos);
        assert(capture({"batch"}, &error, program).first != 0 &&
            error.find("Usage: " + quoted + " batch ") != std::string::npos);
    }
    {
        auto const [status, index] = capture({"--help", "--config", config.string()});
        assert(status == 0 && index.starts_with("Usage:") && index.find("devices -v") != index.npos &&
            index.find("--devices cpu") != index.npos && index.find("--help-all") != index.npos &&
            index.find("will not be valid on Chia mainnet") != index.npos);
        assert(capture({"-h", "--config", config.string()}).second == index);
        auto const [full_status, full] = capture({"--help-all", "--config", config.string()});
        assert(full_status == 0 && full.find("--max-host-ram") != full.npos && index.find("--max-host-ram") == index.npos);
#ifdef XCHPLOT2_GROUP_COMMANDS
        assert(index.find("plan DIR") != index.npos && index.find("compute join") != index.npos);
#else
        assert(index.find("fill DIR") == index.npos && index.find("compute join") == index.npos);
#endif
#ifdef XCHPLOT2_DESKTOP_COMMANDS
        assert(index.find("practice") != index.npos && index.find("market") != index.npos);
#else
        assert(index.find("practice") == index.npos && index.find("market") == index.npos);
#endif
        auto const compute = capture({"compute", "--help"}, nullptr, "xchplot2-cuda");
        assert(compute.first == 0 && compute.second.find("xchplot2-cuda") != compute.second.npos);
    }
#ifdef XCHPLOT2_GROUP_COMMANDS
    for (auto const* command : {"plan", "fill", "status", "compute"})
        assert(capture({command, "--help", "--config", config.string()}).first == 0);
    assert(capture({"compute", "join", "--help", "--config", config.string()}).first == 0);
    assert(cli({"compute", "join", "--name", "--help", "--config", config.string()}) != 0);
#endif
    auto const [version_code, version] = capture({"--version", "--config", config.string()});
    assert(version_code == 0 && version.starts_with("xchplot2 ") && version.find(" (") != std::string::npos);
    assert(capture({"-V", "--config", config.string()}).second == version);
    for (auto flag : {"-V", "--version"}) {
        assert(capture({"--config", config.string(), flag}) == std::make_pair(0, version));
        assert(capture({"--config", (dir / "absent.toml").string(), flag}) == std::make_pair(0, version));
    }
    assert(batch_calls == 0 && keygen_calls == 0);
    for (auto setting : {"[plot]\ngroupp-members=1", "[verify]\nfull=possibly", "[test]\nout-name=../other", "[bench]\nwarmup=three",
                         "[verify]\ntrials=0", "[verify]\ndevices=gpu:tiny", "[fill]\nconstruction=unknown", "[compute.join]\nbackground=maybe",
                         "[compute.join]\ntls-timeout-ms=7200000", "[compute.join]\nmax-task-bytes=4095",
                         "[plot]\ncompute-inflight=+2", "[compute.join]\nname=\"Office\tPC\"",
                         "[compute.join]\ninterface=\"invalid\tinterface\"", "[compute.broker]\nowner-share=\"bad owner:1\"",
                         "[compute.firewall]\nfrom=2001:db8::/129", "[compute.firewall]\nfrom=host.example",
                         "[compute.firewall]\nzone=bad/zone", "[compute.firewall]\ninterface=LAN*",
                         "[verify]\nconstruction=staged", "[plan]\npolicy-only=true", "[fill]\npolicy-only=false",
                         "[plan]\nphase-timing=sometimes", "[defaults]\nunrecognized=true"}) {
        put(config, setting);
        std::string errors;
        assert(capture({"devices", "--config", config.string()}, &errors).first == 1);
        assert(errors.find(config.string()) != errors.npos);
    }
    put(config, "[verify]\ntrials=3\n[bench]\nmax-vram=256M\nmax-host-ram=MIN\n[plan]\npaths-from=absent.list\ncompute-broker=auto\n"
                "[compute.join]\nbroker=[::1]:18444\ninterface=auto\nname=\"Office PC\"\nmax-frame-bytes=4K\nmax-task-bytes=4K\n"
                "[compute.plotting.add-pool]\nbroker=auto\n[compute.broker]\nowner-share=node:worker-1:2\n"
                "[compute.firewall]\nfrom=2001:db8::/32\nfirewall=windows\ninterface=\"Office LAN\"\n");
    assert(cli({"verify", "test.gplot", "--config", config.string()}) == 0 && verified_trials == 3);
    assert(!pos2gpu::plot_runtime_options().max_vram);
    put(config, "");
    assert(cli({"--config", config.string()}) != 0);
    assert(cli({"--unknown", "--config", config.string()}) != 0);
    for (auto const* command : {"plot", "batch", "bench", "test", "verify", "doctor", "devices", "parity-check", "completions"}) {
        int const calls_before_help = batch_calls;
        auto const [code, help] = capture({command, "--help", "--config", config.string()});
        assert(code == 0 && help.starts_with("Usage:") && help.find(command) != std::string::npos);
        std::string_view const name = command;
        bool const plots = name == "plot" || name == "batch" || name == "bench" || name == "test";
        assert((help.find("will not be valid on Chia mainnet") != help.npos) == plots);
        assert(batch_calls == calls_before_help);
        assert(capture({command, "-h", "--config", config.string()}).second == help);
        auto const [full_code, full] = capture({command, "--help-all", "--config", config.string()});
        assert(full_code == 0 && full.starts_with("Usage:"));
        if (name == "plot") assert(help.find("--group-members") != help.npos);
        if (name == "bench" || name == "batch")
            assert(help.find("--max-host-ram") != help.npos && help.find("'min'") != help.npos);
#ifdef XCHPLOT2_GROUP_COMMANDS
        if (name == "plot" || name == "batch") assert(full.find("--tier pool|") != full.npos);
#endif
        if (name == "bench") assert(full.find("--tier pool") == full.npos);
        if (name != "completions") assert(full.find("--no-verbose") != full.npos && full.find("--no-quiet") != full.npos);
        for (size_t at = help.find("--"); at != help.npos; at = help.find("--", at + 2)) {
            auto option = help.substr(at, help.find_first_not_of("-abcdefghijklmnopqrstuvwxyz0123456789", at) - at);
            if (option != "--help-all") assert(full.find(option) != full.npos);
        }
        if (name == "plot" || name == "batch")
            for (auto const* option : {"--batch-members", "--scratch-write-limit", "--io-overlap", "--compute-output",
                                       "--tui-layout", "--tui-theme", "--max-vram", "--vram-margin"})
                assert(full.find(option) != full.npos);
    }
    // Help-like option values must reach their actual parser.
    assert(cli({"plot", "--farmer-pk", "--help", "--config", config.string()}) != 0);
    assert(cli({"verify", "unused.gplot", "--trials", "--help", "--config", config.string()}) != 0);
    put(config, "[defaults]\nverbose=true\nquiet=false\n");
    for (auto const* command : {"plot", "batch", "bench", "test", "verify", "devices", "parity-check", "completions"})
        assert(capture({command, "--config", config.string(), "--help"}).first == 0);
    assert(capture({"--config", config.string(), "batch", "--help"}).first == 0);
    assert(capture({"compute", "--config", config.string(), "--help"}).first == 0);
    assert(capture({"--config", config.string(), "compute", "--help-all"}).first == 0);
    std::string detail;
    assert(capture({"verify", "unused.gplot", "--config", config.string()}, &detail).first == 0);
    assert(detail.find("random challenges") != std::string::npos && detail.find("[verify] OK") != std::string::npos);
    assert(capture({"verify", "--config", config.string(), "--no-verbose", "-q", "--", "--help"}, &detail).first == 0);
    assert(detail.find("random challenges") == std::string::npos && detail.find("[verify] OK") != std::string::npos);
    assert(cli({"test", "18", std::string(64, 'a'), "--config", config.string()}) == 0 && last_test_options.verbose);
    assert(last_test_options.memo == std::vector<uint8_t>(112, 0));
    assert(cli({"test", "18", std::string(64, 'a'), "-m", "", "--config", config.string()}) == 0);
    assert(last_test_options.memo.empty());
    assert(cli({"test", "18", std::string(64, 'a'), "2", "0", "0", "1", "--no-verbose", "--config", config.string()}) == 0);
    assert(!last_test_options.verbose);
    assert(cli({"test", "18", std::string(64, 'a'), "-q", "--config", config.string()}) == 0);
    assert(!last_test_options.verbose);
    assert(cli({"test", "18", std::string(64, 'a'), "-q", "-v", "--config", config.string()}) != 0);
    put(config, "[test]\nraw = true\ngpu-all = true\nprofile = true\n");
    assert(cli({"test", "18", std::string(64, 'a'), "--config", config.string()}) == 0);
    assert(last_test_options.raw && last_test_options.profile && last_test_options.gpu);
    assert(cli({"test", "18", std::string(64, 'a'), "--config", config.string(), "--no-gpu-all"}) != 0);
    assert(cli({"test", "18", std::string(64, 'a'), "--config", config.string(),
                "--no-raw", "--no-profile", "--no-gpu-all"}) == 0);
    assert(!last_test_options.raw && !last_test_options.profile && !last_test_options.gpu);
    assert(cli({"test", "18", std::string(64, 'a'), "--gpu-t1", "--config", config.string()}) != 0);
    put(config, "[verify]\ntrials=1\nfull=true\n");
    assert(cli({"verify", "unused.gplot", "--config", config.string()}) == 0);
    assert(verified_trials == 1 && verified_full);
    assert(cli({"verify", "unused.gplot", "--config", config.string(), "--trials", "2", "--no-full"}) == 0);
    assert(verified_trials == 2 && !verified_full);
    {
        auto const arguments = dir / "verify.args";
        put(config, "\xef\xbb\xbf[defaults]\ndevices=cpu0\nverbose=true\n[verify]\nfull=true\n");
        put(arguments, "\xef\xbb\xbf--quiet -d cpu --trials 7\n");
        assert(cli({"verify", "unused.gplot", "--config", config.string(), "@" + arguments.string()}) == 0);
        assert(verified_trials == 7 && verified_full && verified_devices.gpu_ids.empty() && verified_devices.allow_cpu);
        put(arguments, std::string("--trials 3") + '\0' + "--full\n");
        assert(capture({"verify", "unused.gplot", "--config", config.string(), "@" + arguments.string()}, &detail).first == 1);
        assert(detail.find("NUL") != detail.npos);
        put(config, "[defaults]\ntier=pool\n[doctor]\ncompute-directory=pools\n");
        assert(cli({"bench", "--config", config.string(), "--out", dir.string(), "--tier", "auto", "--quiet"}) == 0);
        put(config, "[verify]\ntrials=1\nfull=true\n");
    }
    for (auto const* mode : {"--full", "--no-full"}) {
        assert(capture({"verify", "no-chains.gplot", "--config", config.string(), mode, "--quiet"}, &detail).first == 4);
        assert(detail.find("INCONCLUSIVE") != detail.npos && detail.find("Increase --trials") != detail.npos);
        auto const [code, report] = capture({"verify", "partial-sample.gplot", "--config", config.string(),
                                             mode, "--json", "--quiet"}, &detail);
        assert(code == 4 && report.find("\"status\":\"inconclusive\"") != report.npos &&
            report.find("\"members_sampled\":1") != report.npos && report.find("\"member_count\":2") != report.npos);
        assert(detail.find("1 of 2 members") != detail.npos && detail.find("Increase --trials") != detail.npos);
    }
    assert(capture({"verify", "invalid-proof.gplot", "--config", config.string(), "--full"}, &detail).first == 2);
    assert(detail.find("no valid full proof") != detail.npos && detail.find("INCONCLUSIVE") == detail.npos);
    {
        auto const scan = dir / "verification";
        std::filesystem::create_directory(scan);
        auto const partial = scan / "partial-sample.gplot";
        put(partial, "group");
        auto check = [&](int expected) {
            auto const [code, report] = capture({"verify", scan.string(), "--config", config.string(), "--recursive",
                                                 "--devices", "cpu", "--verbose", "--json"}, &detail);
            assert(code == expected);
            return report;
        };
        auto const incomplete = check(4);
        assert(incomplete.find("\"inconclusive\":1") != incomplete.npos &&
            incomplete.find("\"members_sampled\":1") != incomplete.npos &&
            detail.find("candidate search: cpu") != detail.npos);
        auto const limited = scan / "low-ram.gplot";
        std::filesystem::rename(partial, limited);
        auto const [code, single] = capture({"verify", limited.string(), "--config", config.string(), "--json"}, &detail);
        assert(code == 4 && single.find("resource-unavailable") != single.npos &&
            detail.find("Free memory") != detail.npos && detail.find("INCONCLUSIVE") != detail.npos);
        auto const busy = check(4);
        assert(busy.find("\"inconclusive\":1") != busy.npos && busy.find("\"failed\":0") != busy.npos &&
            busy.find("resource-unavailable") != busy.npos && busy.find("Scan stopped") != busy.npos);
        std::filesystem::rename(limited, scan / "unavailable.gplot");
        put(scan / "also-unavailable.gplot", "group");
        auto const stopped = check(2);
        assert(stopped.find("\"device_error\":true") != stopped.npos && stopped.find("\"failed\":0") != stopped.npos);
        assert(stopped.find("device-unavailable") == stopped.rfind("device-unavailable") &&
            stopped.find("device-unavailable") != stopped.npos && detail.find("No .gplot") == detail.npos);
        std::filesystem::remove_all(scan);
    }
    {
        auto verify = [&](std::vector<std::string> options, std::string const& file = "unused.gplot") {
            options.insert(options.begin(), {"verify", file, "--config", config.string(), "--verbose"});
            return capture(options, &detail).first;
        };
        auto const before = gpu_discovery_calls;
        assert(verify({"--no-full"}) == 0 && detail.find("candidate search:") == detail.npos);
        assert(verify({"--devices", "cpu"}) == 0 && detail.find("full proof candidate search: cpu") != detail.npos);
        assert(verify({"--no-full", "-d", "cpu"}) == 0);
        for (auto const* selector : {"gpu", "all", "1,cpu", "pci:0000:07:00.0"}) {
            assert(verify({"-d", selector, "--no-full"}) == 1 && detail.find("requires --full") != detail.npos);
        }
        for (auto const* selector : {"cpu1", "gpu0:tiny", "pci:0000:07:00.0:plain"})
            assert(verify({"--devices", selector}) == 1);
        assert(gpu_discovery_calls == before);

        assert(verify({}) == 0 && verified_devices.gpu_ids.empty() && verified_devices.allow_cpu);
        assert(verify({"--devices", "gpu"}) == 2 && detail.find("--devices cpu") != detail.npos);
        pos2gpu::GpuDeviceInfo first{}, second{}, third{};
        first.id = 0; first.auto_dispatchable = true;
        second.id = 1; second.physical_identity = "pci:0000:07:00.0";
        third.id = 2; third.auto_dispatchable = true;
        visible_gpus = {first, second, third};
        std::vector<int> const eligible{0, 2};
        assert(verify({}) == 0 && verified_devices.gpu_ids == eligible && verified_devices.allow_cpu);
        assert(detail.find("full proof candidate search: gpu0, gpu2") != detail.npos);
        assert(verify({"-d", "gpu"}) == 0 && verified_devices.gpu_ids == eligible && !verified_devices.allow_cpu);
        assert(verify({"--devices", "all"}) == 0 && verified_devices.gpu_ids == eligible && verified_devices.allow_cpu);
        assert(verify({"-d", "gpu1,1,cpu"}) == 0 && verified_devices.gpu_ids == std::vector<int>{1} && verified_devices.allow_cpu);
        assert(verify({"--devices", "gpu9"}) == 2 && detail.find("gpu9 is unavailable") != detail.npos);
        assert(verify({"-d", "gpu9,cpu"}) == 0 && detail.find("gpu9 is unavailable") != detail.npos &&
            detail.find("candidate search: cpu") != detail.npos);
        assert(verify({"--devices", "gpu"}, "no-chains.gplot") == 4 && detail.find("candidate search:") == detail.npos);
        assert(verify({}, "gpu-fallback.gplot") == 0 && detail.find("WARNING: GPU candidate search failed") != detail.npos);
        assert(detail.find("full proof candidate search: cpu") != detail.npos && detail.find("gpu0") == detail.npos);
        put(config, "[verify]\nfull=true\ndevices=pci:0000:07:00.0\n");
        assert(verify({}) == 0 && verified_devices.gpu_ids == std::vector<int>{1} && !verified_devices.allow_cpu);
        assert(verify({"-d", "cpu"}) == 0 && verified_devices.gpu_ids.empty() && verified_devices.allow_cpu);
        put(config, "[verify]\ntrials=1\nfull=true\n");
        auto required_device_error = [&](std::string const& selector) {
            auto const [code, missing_device] = capture({"verify", "unused.gplot", "--config", config.string(),
                                                         "--devices", selector, "--json"}, &detail);
            assert(code == 2 && missing_device.find("\"status\":\"device-unavailable\"") != missing_device.npos);
            auto const [scan_code, unavailable] = capture({"verify", dir.string(), "--config", config.string(),
                "--recursive", "--incremental", dir.string(), "--devices", selector, "--json"}, &detail);
            assert(scan_code == 2 && unavailable.find("\"status\":\"device-unavailable\"") != unavailable.npos &&
                unavailable.find("\"device_error\":true") != unavailable.npos && unavailable.find("\"failed\":0") != unavailable.npos &&
                unavailable.find("\"inventory_status\":\"skipped\"") != unavailable.npos && detail.find("No .gplot") == detail.npos);
        };
        assert(verify({"-d", "pci:0000:08:00.0,cpu"}) == 0 && verified_devices.gpu_ids.empty() &&
            detail.find("pci:0000:08:00.0 is unavailable") != detail.npos);
        visible_gpus[0].physical_identity = second.physical_identity;
        visible_gpus[0].backend = visible_gpus[1].backend = "cuda";
        required_device_error(second.physical_identity);
        assert(verify({"-d", second.physical_identity + ",gpu2,cpu"}) == 0 && verified_devices.allow_cpu &&
            verified_devices.gpu_ids == std::vector<int>{2} && detail.find("has multiple visible devices") != detail.npos);
        fail_gpu_discovery = true;
        assert(verify({}) == 0 && detail.find("WARNING: GPU discovery failed") != detail.npos);
        assert(verify({"--devices", "gpu"}) == 2 && detail.find("--devices cpu") != detail.npos);
        required_device_error("gpu");
        fail_gpu_discovery = false;
        visible_gpus.clear();
    }
    // Strict conversion rejects prefixes/overflow without changing numeric
    // signs, leading whitespace, config precedence, or verification aliases.
    for (auto const* value : {"2junk", "", "9999999999999999999999999"}) {
        assert(cli({"verify", "unused.gplot", "--config", config.string(), "-n", value}) == 1);
        for (auto const* option : {"--k", "--num", "--strength", "--warmup"})
            assert(cli({"bench", "--config", config.string(), option, value}) == 1);
        for (auto const* option : {"--k", "--num", "--strength", "--plot-index", "--collection", "-g", "--pipeline-depth"})
            assert(cli({"plot", "--config", config.string(), option, value}) == 1);
        assert(cli({"batch", manifest.string(), "--config", config.string(), "--pipeline-depth", value}) == 1);
        assert(cli({"test", value, std::string(64, 'a'), "--config", config.string()}) == 1);
    }
#ifndef XCHPLOT2_NATIVE_CUDA
    static_assert(pos2gpu::gpu_requires_explicit_index(true, 0x8086, true));
    static_assert(!pos2gpu::gpu_requires_explicit_index(true, 0x8086, false));
    static_assert(!pos2gpu::gpu_requires_explicit_index(false, 0x8086, true));
#endif
    auto const keys_before_invalid = keygen_calls;
    for (auto const& [k, strength] : {std::pair{"18", "1"}, {"18", "16"}, {"28", "18"}}) {
        assert(cli({"bench", "--config", config.string(), "--devices", "cpu", "--k", k, "--strength", strength}) == 1);
        assert(cli({"plot", "--config", config.string(), "--k", k, "--strength", strength}) == 1);
        assert(cli({"test", k, std::string(64, 'a'), strength, "--config", config.string()}) == 1);
        pos2gpu::BatchEntry invalid; invalid.k = std::stoi(k); invalid.strength = std::stoi(strength);
        try { pos2gpu::validate_batch_entry(invalid); assert(false); }
        catch (std::invalid_argument const& error) { assert(std::string_view(error.what()).find("strength") != std::string_view::npos); }
    }
    assert(keygen_calls == keys_before_invalid);
    assert(cli({"verify", "unused.gplot", "--config", config.string(), "-n", " +002"}) == 0);
    assert(verified_trials == 2);
    put(config, "");
    for (auto const* value : {"2junk", "nan", "inf", "1e999", "0", "-1"})
        assert(cli({"bench", "--config", config.string(), "--target-size", value}) == 1);
    for (auto const* value : {"nan", "inf", "1e999", "18446744073709551616", "-1G", "2GiBjunk"})
        assert(cli({"bench", "--config", config.string(), "--max-host-ram", value}) == 1);
    for (int position = 2; position <= 5; ++position) {
        std::vector<std::string> test = {"test", "18", std::string(64, 'a'), "2", "0", "0", "1", "--config", config.string()};
        test[position + 1] = "2junk";
        assert(cli(test) == 1);
    }
    static_assert(group_grow::valid_gpu_tier("pool") && group_grow::valid_gpu_tier("auto"));
#ifdef XCHPLOT2_NATIVE_CUDA
    static_assert(!group_grow::valid_gpu_tier("pinned"));
#else
    static_assert(group_grow::valid_gpu_tier("pinned"));
#endif
    static_assert(!group_grow::valid_gpu_tier("") && !group_grow::valid_gpu_tier("plain compact"));
    static_assert(!group_grow::valid_gpu_tier("tin") && !group_grow::valid_gpu_tier("tiny "));
    for (auto const* shell : {"bash", "zsh", "fish"}) {
        auto const [code, script] = capture({"completions", shell, "--config", config.string()});
        assert(code == 0 && script.find("verify") != std::string::npos);
        for (auto const* installed : {"bin/xchplot2-cuda", "xchplot2-cuda.exe"}) {
            auto const [result, side] = capture({"completions", shell, "--config", config.string()}, nullptr, installed);
            assert(result == 0 && side.find("xchplot2-cuda") != std::string::npos);
            assert(side.find("_xchplot2()") == std::string::npos);
            assert(side.find("complete -c xchplot2 ") == std::string::npos);
            assert(side.find("#compdef xchplot2\n") == std::string::npos);
        }
        assert(script.find(group_grow::streaming_tier_names) != std::string::npos);
        for (auto const* option : {"save-plan", "from-plan", "save-profile", "harvester", "help-all",
                "version", "replot-delete-ahead",
                "discover-drives", "mounts-under", "leave-free", "headroom-bytes", "watch", "inspect", "destination", "retire",
                "policy-only", "alternative", "upgrade-job"})
            assert(script.find(option) != std::string::npos);
        assert(script.find("farming-detect-local") == std::string::npos && script.find("farming-profile") == std::string::npos);
        assert(script.find("reclaim-before-bytes") == std::string::npos);
        if (std::string(shell) == "zsh") {
            assert(script.find("'2:plot file:_files'") != std::string::npos);
            assert(script.find("'--trials[Random challenges]:count:'") != std::string::npos);
            assert(script.find("'-n[Random challenges]:count:'") != std::string::npos);
        }
        for (auto const* option : {"tui-layout", "tui-theme", "trials", "full", "json", "warmup", "max-host-ram", "cpu-workers", "plan", "fill", "grow", "broker", "worker", "group-members", "plan-only", "paths-from", "paths0-from", "extend", "allow-missing", "relocate", "construction", "compute-broker", "compute-local", "compute-directory", "create", "invite", "join", "leave", "plotting", "add-pool", "remove-pool", "background", "configure", "status", "offer-ram", "offer-vram", "max-frame-bytes", "phase-timing", "vram-margin", "max-vram", "lend-when", "windows", "members", "revoke", "renew-request", "renew-sign", "renew-import", "policy-export", "policy-import", "pause", "drain", "resume", "service", "restart", "remove", "max-brokers", "limit", "role"})
            assert(script.find(option) != std::string::npos);
    }
    put(config, "[batch]\ndevices=\"0\"\nquiet=0\nprogress=false\ncpu=false\nauto-spill=false\n");
    assert(capture({"batch", manifest.string(), "--config", config.string(), "--temp-dir", dir.string(), "--quiet"}, &detail).first == 0);
    assert(detail.find("will not be valid on Chia mainnet") != detail.npos);
    assert(cli({"batch", manifest.string(), "--config", config.string(), "--offer-ram", "0G",
                "--offer-cpus", "0", "--offer-backend", "auto", "--compute-local", "on",
                "--temp-dir", dir.string(), "--phase-timing", "on", "--max-vram", "1.5G"}) == 0);
    assert(pos2gpu::plot_runtime_options().phase_timing && pos2gpu::plot_runtime_options().max_vram == (1536ULL << 20));
    assert(cli({"batch", manifest.string(), "--config", config.string(), "--drain-slots", "4"}) != 0);
    assert(cli({"batch", manifest.string(), "--config", config.string(), "--vram-margin", "-1"}) != 0);
    assert(cli({"batch", manifest.string(), "--config", config.string(), "--gpu-trace", "sometimes"}) != 0);
    assert(cli({"batch", manifest.string(), "--config", config.string(), "--temp-dir", dir.string()}) == 0);
    assert(pos2gpu::plot_runtime_options().temp_directory == dir.string());
    assert(last_options.device_ids == std::vector<int>{0} && !last_options.quiet);
    assert(last_options.cpu_workers == 0 && !last_options.auto_host_ram_spill);
    assert(cli({"batch", manifest.string(), "--config", config.string(), "-d", "2", "-M", "256M",
                "-t", dir.string(), "--no-resume", "-r"}) == 0);
    assert(last_options.device_ids == std::vector<int>{2} && last_options.skip_existing);
    assert(last_options.has_max_host_ram && last_options.max_host_ram == 256ull * 1024 * 1024);
    assert(pos2gpu::plot_runtime_options().temp_directory == dir.string());
    put(config, "[bench]\nwarmup=0\nnum=1\nkeep=false\nverbose=false\n");
    int const before = batch_calls;
    assert(cli({"bench", "--config", config.string(), "--out", dir.string(),
                "-d", "cpu", "-M", "256M", "-t", dir.string()}) == 0);
    assert(batch_calls == before + 1);
    assert(last_options.cpu_selected() && last_options.has_max_host_ram && last_options.max_host_ram == 256ull * 1024 * 1024);
    assert(!last_options.verbose);
    assert(cli({"bench", "--config", config.string(), "--out", dir.string(), "-q", "--progress"}) == 0);
    assert(last_options.quiet && last_options.progress && !last_options.verbose);
    assert(cli({"bench", "--config", config.string(), "--out", dir.string(), "-v", "--no-progress"}) == 0);
    assert(last_options.verbose && !last_options.progress);
    assert(cli({"bench", "--config", config.string(), "--out", dir.string(), "-q", "-v"}) != 0);
    auto const [json_code, json_report] = capture({"bench", "--config", config.string(), "--out", dir.string(), "--json"}, &detail);
    assert(detail.find("will not be valid on Chia mainnet") != detail.npos && json_report.find("WARNING") == json_report.npos);
    assert(json_code == 0 && json_report.starts_with("{\"version\":"));
    assert(json_report.find("\"queue_plots\":1") != std::string::npos);
    assert(json_report.find("\"s_per_plot\":1") != std::string::npos);
    assert(json_report.find("\"label\":\"end-to-end\"") != std::string::npos);
    assert(json_report.find("\"devices_requested\":\"\"") != json_report.npos);
    assert(json_report.find("\"pipeline\":\"\"") != std::string::npos);
    assert(json_report.find("\"strategy\"") == json_report.npos);
    auto const [tier_code, tiers] = capture({"bench", "--config", config.string(), "--out", dir.string(),
        "--devices", "cpu", "-d", "gpu:tiny,2:auto", "--tier", "plain", "--json"});
    assert(tier_code == 0 && tiers.find("\"devices_requested\":\"gpu:tiny,2:auto\"") != tiers.npos &&
           tiers.find("\"requested_tier\":\"plain\"") != tiers.npos);
    // Lose the directory after the writer has released the last temporary
    // plot. Only the optional estimate using free space depends on it.
    disappearing_bench_directory = dir / "released-benchmark";
    for (bool explicit_size : {false, true}) {
        assert(std::filesystem::create_directory(disappearing_bench_directory));
        std::vector<std::string> command{"bench", "--config", config.string(), "--out",
            group_grow::file_io::path_text(disappearing_bench_directory), "--json"};
        if (explicit_size) command.insert(command.end(), {"--target-size", "1"});
        auto const [code, report] = capture(command, &detail);
        assert(code == 0 && report.find("\"s_per_plot\":1") != report.npos);
        assert((detail.find("Free space unavailable") != detail.npos) == !explicit_size);
    }
    disappearing_bench_directory.clear();
    for (bool split : {false, true}) {
        auto const [code, report] = capture({"bench", "--config", config.string(), "--out", dir.string(),
            "--devices", "gpu0,gpu2", split ? "--pipeline-plot" : "--shard-plot", "-v", "--json", "--compute-only"});
        auto const team = split ? R"("device":"gpu2,gpu0","strategy":"pipeline-plot","pipeline":"")"
                                : R"("device":"gpu0,gpu2","strategy":"shard-plot","pipeline":"")";
        assert(code == 0 && report.find(team) != report.npos && report.find(team) != report.rfind(team));
        assert(last_options.streaming_tier.empty() && report.find("stage_seconds_per_plot") == report.npos &&
               report.find("modeled_seconds_per_plot") == report.npos);
    }
    auto const [single_code, single_report] = capture({"bench", "--config", config.string(), "--out", dir.string(),
        "--devices", "gpu0", "--shard-plot", "--json"});
    assert(single_code == 0 && single_report.find("\"strategy\"") == single_report.npos);
    auto const [plain_code, plain_output] = capture({"bench", "--config", config.string(), "--out", dir.string(), "--json", "--no-json"});
    assert(plain_code == 0 && plain_output.empty());
#ifndef _WIN32
    std::ostringstream escaped;
    auto* previous = std::cout.rdbuf(escaped.rdbuf());
    // Exercise string escaping through an actual output directory.
    auto const quoted = dir / "quote\"\\tab\t";
    std::filesystem::create_directory(quoted);
    assert(cli({"bench", "--config", config.string(), "--out", quoted.string(), "--json"}) == 0);
    std::cout.rdbuf(previous);
    assert(escaped.str().find("quote\\\"\\\\tab\\u0009") != std::string::npos);
    auto const invalid_utf8 = dir / std::string("byte-\xff");
    std::filesystem::create_directory(invalid_utf8);
    auto const [bytes_code, bytes_report] = capture({"bench", "--config", config.string(), "--out", invalid_utf8.string(), "--json"});
    assert(bytes_code == 0 && bytes_report.find(R"("output_directory":{"bytes_hex":")") != std::string::npos &&
        bytes_report.find("627974652dff\"}") != std::string::npos);
#endif

    sample_shared_gpu = true;
    std::vector<std::string> shared_bench{"bench", "--config", config.string(), "--out", dir.string(),
                                          "--warmup", "1", "-n", "10", "--json"};
    auto const [shared_code, shared_report] = capture(shared_bench);
    assert(shared_code == 0 && shared_report.find("\"plots_measured\":10") != std::string::npos);
    shared_bench.insert(shared_bench.end(), {"--check-vram", "on"});
    auto const [strict_code, strict_report] = capture(shared_bench);
    assert(strict_code == 2 && strict_report.empty());
    shared_bench.back() = "off";
    assert(capture(shared_bench).first == 0);
    sample_shared_gpu = false;
    for (auto const& fields : {"-1 2 0 0 gplot-v2", "19 2 0 0 gplot-v2", "30 2 0 0 gplot-v2",
                               "18 999 0 0 gplot-v2", "18 2 -1 0 raw-v2", "18 2 1 0 gplot-v2",
                               "18 2 65536 0 raw-v2", "18 2 0 256 gplot-v2", "18 2 0 0 nonsense",
                               "18 2 0 0 false", "18 2 0 0 true", "18 2 0 0 0"}) {
        put(manifest, line(fields));
        bool threw = false;
        try { pos2gpu::parse_manifest(manifest.string()); }
        catch (std::exception const&) { threw = true; }
        assert(threw);
    }
    put(manifest, line("18 2 65535 255 raw-v2"));
    auto const raw_member = pos2gpu::parse_manifest(manifest.string()).front();
    assert(raw_member.raw && raw_member.plot_index == 65535 && raw_member.collection == 255);
    for (auto command : {"plot", "bench", "test"})
        assert(cli({command, "--testnet", "--config", config.string()}) == 1);
    for (auto name : {"../escape.gplot", "/absolute.gplot", "sub/file.gplot", "..\\escape.gplot"}) {
        put(manifest, line("18 2 0 0 gplot-v2", name));
        bool threw = false;
        try { pos2gpu::parse_manifest(manifest.string()); }
        catch (std::exception const&) { threw = true; }
        assert(threw);
    }
    auto const tests = dir / "space;true # directory";
    std::filesystem::create_directory(tests);
    auto const marker = dir / "executed";
#ifdef _WIN32
    auto const failing = tests / "quote'_test.exe";
    std::filesystem::copy_file(executable, failing);
#else
    auto const failing = tests / "quote'\"_test";
    put(failing, "#!/bin/sh\nprintf executed > '" + marker.string() + "'\nexit 17\n");
    std::filesystem::permissions(failing, std::filesystem::perms::owner_all);
#endif
    put(config, "");
    auto const parity_check = std::vector<std::string>{"parity-check", "--config", config.string(), "--dir", tests.string()};
    assert(cli(parity_check) != 0);
    assert(std::filesystem::exists(marker));
    std::filesystem::remove(marker);
    auto const parity_tools = tests / "parity-tools.txt";
    std::filesystem::create_directory(parity_tools);
    std::string parity_error;
    assert(capture(parity_check, &parity_error).first == 2);
    assert(parity_error.find("cannot read parity manifest") != std::string::npos);
    assert(parity_error.find("parity-tools.txt") != std::string::npos);
    assert(!std::filesystem::exists(marker));
    std::filesystem::remove(parity_tools);
    put(parity_tools, "missing_test\n");
    assert(cli(parity_check) == 2);
    assert(!std::filesystem::exists(marker));
    put(parity_tools, failing.filename().string() + "\n");
    assert(cli(parity_check) != 0);
    assert(std::filesystem::exists(marker));

    // A saved job round-trips empty memos and quoted paths, is private, and
    // cannot be replaced by another job (including concurrent publishers).
    pos2gpu::BatchEntry entry;
    entry.k = 18;
#ifdef _WIN32
    // The manifest quotes whitespace and escapes the native path separators.
    entry.out_dir = (dir / "space and 'quote'").string();
#else
    entry.out_dir = (dir / "space and \"quote\"").string();
#endif
    entry.plot_id = pos2gpu::plot_id_for_group(entry.group_id, 0, 0);
    entry.out_name = "plot with spaces.gplot";
    auto const saved = dir / "saved.tsv";
    {
        auto const directory = dir / "short names";
        std::filesystem::create_directory(directory);
        auto a = entry, b = entry;
        a.out_name = "OrchardHarvest.gplot"; b.out_name = "ORCHAR~1.GPL";
        a.out_dir = group_grow::file_io::path_text(directory);
        a.grouped = true;
        pos2gpu::check_unique_batch_outputs({a});
        a.grouped = false;
        auto const witness = directory / a.out_name;
        put(witness, "witness");
        std::error_code ec;
        bool const generates = std::filesystem::equivalent(witness, directory / b.out_name, ec);
        std::filesystem::remove(witness);
        auto rejects = [](std::vector<pos2gpu::BatchEntry> rows) {
            try { pos2gpu::check_unique_batch_outputs(rows); }
            catch (std::invalid_argument const&) { return true; }
            return false;
        };
        auto compact = a, alias = a, unrelated = a;
        compact.out_name = "ab+c.txt"; alias.out_name = "AB_C.TXT"; unrelated.out_name = "other.txt";
        put(directory / compact.out_name, "witness");
        bool const unnumbered = std::filesystem::equivalent(directory / compact.out_name, directory / alias.out_name, ec);
        std::filesystem::remove(directory / compact.out_name);
        assert(rejects({compact, unrelated, alias}) == unnumbered && rejects({alias, unrelated, compact}) == unnumbered);
        assert(!rejects({compact, unrelated}));
        for (auto const& parent : {directory, directory / "prospective"}) {
            a.out_dir = b.out_dir = group_grow::file_io::path_text(parent);
            b.out_name = "ORCHAR~1.GPL";
            assert(rejects({a, b}) == generates && rejects({b, a}) == generates);
            b.out_name = "ORCHAR~1.PAR";
            assert(rejects({a, b}) == generates);
            b.out_name = "ORCHAR~2.GPL";
            assert(!rejects({a, b}));
            auto c = a; c.out_name = "OrchardMeadow.gplot";
            assert(rejects({c, b, a}) == generates);
            for (auto name : {"ORCHAR~Z.GPL", "ORCHAR~0.GPL", "ORC~9999.GPL", "PINE~1.GPL"}) {
                b.out_name = name;
                assert(!rejects({a, b}));
            }
            a.grouped = b.grouped = true; b.out_name = "ORCHAR~1.RET";
            assert(rejects({b, a}) == generates);
            a.grouped = b.grouped = false; b.out_name = "ORCHAR~2.GPL";
            b.out_dir = group_grow::file_io::path_text(parent / "other");
            assert(!rejects({a, b}));
            b.out_dir = group_grow::file_io::path_text(parent / "ORCHAR~1.GPL"); b.out_name = "member";
            assert(rejects({b, a}) == generates);
        }
        assert(std::filesystem::is_empty(directory));
        a.out_dir = b.out_dir = group_grow::file_io::path_text(directory);
        put(directory / "ORCHAR~1.GPL", "occupied");
        b.out_name = "ORCHAR~2.GPL";
        assert(rejects({a, b}) == generates);
        assert(std::filesystem::file_size(directory / "ORCHAR~1.GPL") == 8);
        // Short-first publication can legitimately have created two primary
        // entries. A completed manifest must still resolve both read-only.
        put(witness, "other");
        b.out_name = "ORCHAR~1.GPL";
        assert(!rejects({b, a}));
        b.out_name = "ORCHAR~2.GPL";
        assert(rejects({a, b}) == generates);
    }
#ifdef _WIN32
    {
        auto const directory = dir / "case-sensitive batch";
        std::filesystem::create_directory(directory);
        auto a = entry, b = entry; a.out_dir = b.out_dir = directory.string();
        a.out_name = "Harvest.gplot"; b.out_name = "harvest.gplot";
        put(directory / a.out_name, "first");
        bool const aliases = std::filesystem::exists(directory / b.out_name);
        std::filesystem::remove(directory / a.out_name);
        if (aliases) {
            bool duplicate = false;
            try { pos2gpu::check_unique_batch_outputs({a, b}); }
            catch (std::invalid_argument const&) { duplicate = true; }
            assert(duplicate);
        }
        auto handle = ::CreateFileW(directory.c_str(), FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        assert(handle != INVALID_HANDLE_VALUE);
        FILE_CASE_SENSITIVE_INFO sensitive{FILE_CS_FLAG_CASE_SENSITIVE_DIR};
        bool const enabled = ::SetFileInformationByHandle(handle, FILE_INFO_BY_HANDLE_CLASS(23), &sensitive, sizeof(sensitive));
        ::CloseHandle(handle);
        if (enabled) {
            pos2gpu::check_unique_batch_outputs({a, b});
            put(directory / a.out_name, "first");
            assert(!std::filesystem::exists(directory / b.out_name));
        }
    }
#endif
#ifdef __linux__
    {
        auto const directory = dir / "batch-names";
        std::filesystem::create_directory(directory);
        int const fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        assert(fd >= 0);
        int flags = 0;
        bool const supports_flags = !::ioctl(fd, FS_IOC_GETFLAGS, &flags);
        if (supports_flags && !(flags & FS_CASEFOLD_FL)) {
            auto a = entry, b = entry; a.out_dir = b.out_dir = directory.string();
            a.out_name = "Harvest.gplot"; b.out_name = "harvest.gplot";
            pos2gpu::check_unique_batch_outputs({a, b});
        }
        flags |= FS_CASEFOLD_FL;
        bool const folded = supports_flags && !::ioctl(fd, FS_IOC_SETFLAGS, &flags);
        assert(!::close(fd));
        if (folded) {
            auto a = entry, b = entry; a.out_dir = b.out_dir = directory.string();
            auto rejects = [&] {
                try { pos2gpu::check_unique_batch_outputs({a, b}); }
                catch (std::invalid_argument const&) { return true; }
                return false;
            };
            a.out_name = "Harvest.gplot"; b.out_name = "harvest.gplot";
            assert(rejects());
            a.out_name = "Café-K"; b.out_name = "Café-K.PARTIAL";
            assert(rejects());
            a.grouped = b.grouped = true; b.out_name = "café-k.EXTERNAL.RETIRED-plot";
            assert(rejects());
            b.out_dir = (directory / "café-k").string(); b.out_name = "child";
            assert(rejects());
            b.out_dir = directory.string(); b.out_name = "Cafè-K";
            pos2gpu::check_unique_batch_outputs({a, b});
            assert(std::filesystem::is_empty(directory));

            auto const child = directory / "Birch";
            std::filesystem::create_directory(child);
            int const child_fd = ::open(child.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            assert(child_fd >= 0 && !::ioctl(child_fd, FS_IOC_GETFLAGS, &flags));
            flags &= ~FS_CASEFOLD_FL;
            if (!::ioctl(child_fd, FS_IOC_SETFLAGS, &flags)) {
                a.out_dir = child.string(); b.out_dir = (directory / "birch").string();
                a.out_name = b.out_name = "Same.gplot";
                assert(rejects());
                b.out_name = "same.gplot";
                pos2gpu::check_unique_batch_outputs({a, b});
            }
            assert(!::close(child_fd) && std::filesystem::is_empty(child));

            auto const restricted = directory / "search-only";
            std::filesystem::create_directory(restricted);
            assert(!::chmod(restricted.c_str(), 0333));
            a.out_dir = (restricted / "Oak").string(); b.out_dir = (restricted / "OAK").string();
            a.out_name = b.out_name = "Same.gplot";
            assert(rejects());
            pos2gpu::check_unique_batch_outputs({a});
            b.out_dir = (restricted / "oak" / ".XCHPLOT2-WORK" / "SAME.GPLOT").string();
            b.out_name = "EXTERNAL";
            assert(rejects());
            b.out_dir = (restricted / "oak" / (".XCHPLOT2-WORK-" + std::to_string(::geteuid())) / "SAME.GPLOT").string();
            assert(rejects());
            assert(!::chmod(restricted.c_str(), 0700) && std::filesystem::is_empty(restricted));
        }
    }
#endif
    // Neither spelling has an existing first path component. Resolve both
    // against the same working directory before comparing the manifest rows.
    for (bool grouped : {false, true}) {
        auto first = entry;
        first.grouped = grouped;
        first.out_dir = dir.filename().string() + "-uncreated";
        assert(!std::filesystem::exists(first.out_dir));
        first.out_name = "sample.gplot";
        auto second = first;
        second.out_dir = "./" + first.out_dir;
        auto refuses_alias = [&] {
            try { pos2gpu::write_manifest(saved.string(), {first, second}); }
            catch (std::invalid_argument const& e) { return std::string_view(e.what()).starts_with("duplicate batch output"); }
            return false;
        };
        assert(refuses_alias() && !std::filesystem::exists(saved));
        second.out_name = first.out_name + ".partial";
        assert(refuses_alias() && !std::filesystem::exists(saved));
        std::swap(first, second);
        assert(refuses_alias() && !std::filesystem::exists(saved));
        std::swap(first, second);
        second.out_name = first.out_name;
#ifdef _WIN32
        second.out_dir = first.out_dir;
        second.out_name = "SAMPLE.GPLOT";
        assert(refuses_alias() && !std::filesystem::exists(saved));
        auto const long_dir = dir / std::wstring(195, L'w');
        std::filesystem::create_directory(pos2gpu::private_storage_path(long_dir, true));
        first.out_dir = group_grow::file_io::path_text(long_dir);
        second.out_dir = group_grow::file_io::path_text(std::filesystem::path(L"\\\\?\\" + long_dir.native()));
        first.out_name = group_grow::file_io::path_text(std::filesystem::path(L"Groupe-É"));
        second.out_name = group_grow::file_io::path_text(std::filesystem::path(L"groupe-é.PARTIAL"));
        assert(refuses_alias() && !std::filesystem::exists(saved));
        assert(std::filesystem::remove(pos2gpu::private_storage_path(long_dir)));
#else
        auto const physical = dir / "physical", link = dir / "link";
        if (!std::filesystem::exists(link)) {
            std::filesystem::create_directories(physical / "child");
            std::filesystem::create_directory_symlink(physical / "child", link);
        }
        first.out_dir = (link / ".." / "new").string();
        second.out_dir = (physical / "new").string();
        assert(refuses_alias() && !std::filesystem::exists(saved));
        second.out_dir = (dir / "new").string();
        pos2gpu::check_unique_batch_outputs({first, second});
        first.out_dir = (dir / "missing-parent" / ".." / "new").string();
        bool invalid_parent = false;
        try { pos2gpu::write_manifest(saved.string(), {first}); }
        catch (std::filesystem::filesystem_error const&) { invalid_parent = true; }
        assert(invalid_parent && !std::filesystem::exists(saved));
#endif
    }
    pos2gpu::write_manifest(saved.string(), {entry});
    assert(pos2gpu::parse_manifest(saved.string()) == std::vector{entry});
#ifdef _WIN32
    std::filesystem::path const unc(L"\\\\server\\share\\plots"), native_unc(L"\\\\?\\UNC\\server\\share\\plots");
    assert(group_grow::file_io::is_absolute_path(unc) && group_grow::file_io::is_absolute_path(native_unc) &&
        group_grow::file_io::is_absolute_path(std::filesystem::path(L"\\\\?\\" + dir.native())) &&
        !group_grow::file_io::is_absolute_path(L"C:relative") && !group_grow::file_io::is_absolute_path(L"\\local") &&
        group_grow::file_io::normalized_absolute(unc).native() == unc.native() &&
        group_grow::file_io::normalized_absolute(native_unc).native() == native_unc.native() &&
        pos2gpu::windows_dos_path(native_unc).native() == unc.native());
    auto const drive = dir.root_name().native();
    if (drive.size() == 2 && drive[1] == L':') {
        auto const relative = std::filesystem::path(drive.substr(0, 1) + L"$") / dir.relative_path();
        auto const shared = std::filesystem::path(L"\\\\localhost") / relative;
        std::error_code error;
        if (std::filesystem::is_directory(shared, error)) {
            auto a = entry, b = entry;
            a.out_dir = group_grow::file_io::path_text(shared / L"future");
            b.out_dir = group_grow::file_io::path_text(std::filesystem::path(L"\\\\?\\UNC\\localhost") / relative / L"future");
            b.out_name = "another.gplot";
            pos2gpu::check_unique_batch_outputs({a, b});
            b.out_name = a.out_name;
            bool duplicate = false;
            try { pos2gpu::check_unique_batch_outputs({a, b}); }
            catch (std::invalid_argument const&) { duplicate = true; }
            assert(duplicate);
        }
    }
    PSID owner = nullptr;
    PACL acl = nullptr;
    PSECURITY_DESCRIPTOR security = nullptr;
    assert(::GetNamedSecurityInfoW(saved.c_str(), SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
        &owner, nullptr, &acl, nullptr, &security) == ERROR_SUCCESS);
    SECURITY_DESCRIPTOR_CONTROL control{};
    DWORD revision = 0;
    assert(::GetSecurityDescriptorControl(security, &control, &revision));
    assert((control & SE_DACL_PROTECTED) && acl && acl->AceCount == 1);
    ACCESS_ALLOWED_ACE* ace = nullptr;
    assert(::GetAce(acl, 0, reinterpret_cast<void**>(&ace)));
    assert(ace->Header.AceType == ACCESS_ALLOWED_ACE_TYPE && ::EqualSid(owner, &ace->SidStart));
    assert((ace->Mask & FILE_ALL_ACCESS) == FILE_ALL_ACCESS);
    ::LocalFree(security);
#else
    assert((std::filesystem::status(saved).permissions() &
            (std::filesystem::perms::group_all | std::filesystem::perms::others_all))
           == std::filesystem::perms::none);
#endif
#ifndef _WIN32
    std::filesystem::permissions(saved, std::filesystem::perms::group_read, std::filesystem::perm_options::add);
    bool public_manifest_refused = false;
    try { pos2gpu::write_manifest(saved.string(), {entry}); }
    catch (pos2gpu::PrivateStorageUnavailable const&) { public_manifest_refused = true; }
    assert(public_manifest_refused && pos2gpu::parse_manifest(saved.string()) == std::vector{entry});
    std::filesystem::permissions(saved, std::filesystem::perms::group_read, std::filesystem::perm_options::remove);
#endif
    std::thread same([&] { pos2gpu::write_manifest(saved.string(), {entry}); });
    pos2gpu::write_manifest(saved.string(), {entry});
    same.join();
    bool reservation_refused = false;
    try { pos2gpu::write_manifest(saved.string(), {entry}, {}, true); }
    catch (std::runtime_error const&) { reservation_refused = true; }
    assert(reservation_refused && pos2gpu::parse_manifest(saved.string()) == std::vector{entry});
    auto different = entry; different.group_id[0] = 1;
    different.plot_id = pos2gpu::plot_id_for_group(different.group_id, 0, 0);
    bool refused = false;
    try { pos2gpu::write_manifest(saved.string(), {different}); }
    catch (std::exception const&) { refused = true; }
    assert(refused && pos2gpu::parse_manifest(saved.string()) == std::vector{entry});
#ifdef _WIN32
    refused = false;
    try { pos2gpu::write_manifest(saved.string() + ":keys", {entry}); }
    catch (std::invalid_argument const&) { refused = true; }
    assert(refused && pos2gpu::parse_manifest(saved.string()) == std::vector{entry});
    for (auto const* name : {"plot:keys", "plot.", "plot ", "plot*"}) {
        auto invalid = entry; invalid.out_name = name;
        refused = false;
        try { pos2gpu::validate_batch_entry(invalid); }
        catch (std::invalid_argument const&) { refused = true; }
        assert(refused);
    }
#endif
    auto const race = dir / "race.tsv";
    auto publish = [&](pos2gpu::BatchEntry const& e) {
        try { pos2gpu::write_manifest(race.string(), {e}); return true; }
        catch (std::exception const&) { return false; }
    };
    bool first_won = false;
    std::thread first([&] { first_won = publish(entry); });
    bool const second_won = publish(different);
    first.join();
    assert(first_won != second_won);
    assert(pos2gpu::parse_manifest(race.string()) == std::vector{first_won ? entry : different});
    {
        auto scoped = entry;
        scoped.grouped = true;
        auto const owner_job = (dir / "owner.tsv").string();
        auto save_owner = [&](std::string const& owner) {
            try { pos2gpu::write_manifest(owner_job, {scoped}, owner); return true; }
            catch (std::exception const&) { return false; }
        };
        bool left = false;
        std::thread competing([&] { left = save_owner("left"); });
        bool const right = save_owner("right");
        competing.join();
        std::optional<std::string> winner;
        assert(left != right && pos2gpu::parse_manifest(owner_job, nullptr, &winner) == std::vector{scoped});
        assert(winner == (left ? "left" : "right") && save_owner(*winner) && !save_owner("") && !save_owner(left ? "right" : "left"));
        auto const long_job = dir / std::string(250, 'm');
        pos2gpu::write_manifest(group_grow::file_io::path_text(long_job), {scoped}, winner);
        assert(pos2gpu::parse_manifest(group_grow::file_io::path_text(long_job), nullptr, &winner) == std::vector{scoped});
        assert(std::filesystem::remove(pos2gpu::private_storage_path(long_job)));
        auto const legacy = (dir / "legacy-local.tsv").string();
        pos2gpu::write_manifest(legacy, {scoped});
        pos2gpu::write_manifest(legacy, {scoped}, std::string{});
        assert(pos2gpu::parse_manifest(legacy, nullptr, &winner) == std::vector{scoped} && !winner);
    }
    for (bool grouped : {false, true}) {
        auto output = entry;
        output.grouped = grouped;
        output.out_dir = dir.string();
        output.out_name = "custom group";
        auto const job = dir / (output.out_name + ".partial");
        bool conflict = false;
        try { pos2gpu::write_manifest(job.string(), {output}); }
        catch (std::invalid_argument const&) { conflict = true; }
        assert(conflict && !std::filesystem::exists(job));
    }
    different.out_dir += '\n';
    refused = false;
    try { pos2gpu::write_manifest((dir / "bad.tsv").string(), {different}); }
    catch (std::exception const&) { refused = true; }
    assert(refused && !std::filesystem::exists(dir / "bad.tsv"));

    // A shape change on an all-device run must not probe a lost GPU or
    // select a different backend for it. The already-admitted peer survives.
    {
        pos2gpu::BatchOptions selection; selection.use_all_devices = true; selection.device_ids = {2};
        std::set<int> lost;
        pos2gpu::BatchGpuSelection prior{lost};
        int enumerations = 0;
        auto discover = [&] { ++enumerations; return std::vector<int>{1, 2, 3}; };
        assert((pos2gpu::batch_gpu_candidates(selection, prior, discover) == std::vector<int>{1, 2, 3}));
        lost.insert(2);
        assert((pos2gpu::batch_gpu_candidates(selection, prior, discover) == std::vector<int>{1, 3}));
        lost.insert(3);
        assert((pos2gpu::batch_gpu_candidates(selection, prior, discover) == std::vector<int>{1}));
        selection.use_all_devices = false;
        assert(pos2gpu::batch_gpu_candidates(selection, prior, discover).empty() && enumerations == 1);
    }

    auto const plots = dir / "plots with spaces";
    std::vector<std::string> args = {"plot", "--config", config.string(), "-k", "18", "-n", "3",
        "-f", std::string(96, 'a'), "--pool-ph", std::string(64, 'b'), "-o", plots.string(),
        "-d", "cpu", "-M", "256M", "-t", dir.string(), "--quiet", "--no-progress", "--continue-on-error"};
#ifdef CLI_TEST_WRAP_DIRECTORY_SYNC
    assert(!::stat(dir.c_str(), &manifest_directory));
    {
        // A complete temporary file can use no-clobber linking on a volume
        // without exclusive rename. Preserve a competing file and real errors.
        namespace io = group_grow::file_io;
        auto const source = dir / "temporary-source", target = dir / "published-target";
        put(source, "complete");
        exclusive_rename_error = EOPNOTSUPP;
        assert(!io::publish_temporary_file(source, target) && !std::filesystem::exists(source));
        put(source, "different");
        assert(io::publish_temporary_file(source, target) && errno == EEXIST &&
               std::filesystem::file_size(target) == 8 && std::filesystem::file_size(source) == 9);
        unsupported_link_target = (dir / "unsupported-publication.tsv").string();
        bool actionable = false;
        try { pos2gpu::write_manifest(unsupported_link_target, {entry}); }
        catch (std::filesystem::filesystem_error const& error) {
            actionable = error.code() == std::errc::operation_not_supported &&
                std::string(error.what()).find("--manifest location") != std::string::npos;
        }
        assert(actionable && !std::filesystem::exists(unsupported_link_target));
        unsupported_link_target.clear();
        exclusive_rename_error = EIO;
        assert(io::publish_temporary_file(source, dir / "unpublished-target") && errno == EIO &&
               !std::filesystem::exists(dir / "unpublished-target"));
        exclusive_rename_error = 0;
        directory_failure = DirectoryFailure::unsupported_sync;
        io::sync_directory(dir, "portable publication");
        directory_failure = DirectoryFailure::none;
    }
    for (auto failure : {DirectoryFailure::sync, DirectoryFailure::close}) {
        std::string const operation = failure == DirectoryFailure::sync ? "sync" : "close";
        auto const unpublished = dir / ("directory-" + operation);
        auto const saved_job = dir / ("durable-" + operation + ".tsv");
        auto command = args;
        command.insert(command.end(), {"-o", unpublished.string(), "--manifest", saved_job.string()});
        directory_failure = failure;
        for (bool resume : {false, true}) {
            if (resume) command.emplace_back("--resume");
            std::string error;
            auto const [status, paths] = capture(command, &error);
            assert(status == 2 && paths.empty() && error.find(operation + " job manifest directory") != error.npos);
            assert(std::filesystem::is_empty(unpublished) && std::filesystem::is_regular_file(saved_job));
        }
        auto const alias_dir = dir / ("alias-" + operation);
        std::filesystem::create_directory(alias_dir);
        auto const alias = alias_dir / "linked.tsv";
        std::filesystem::create_symlink(saved_job, alias);
        auto through_link = command;
        std::replace(through_link.begin(), through_link.end(), saved_job.string(), alias.string());
        assert(capture(through_link).first == 2 && std::filesystem::is_empty(unpublished));
        directory_failure = DirectoryFailure::none;
        assert(capture(command).first == 0 && !std::filesystem::is_empty(unpublished));
    }
#endif
    auto const interrupted_directory = dir / "interrupted preparation";
    auto interrupted = args;
    interrupted.insert(interrupted.end(), {"-o", interrupted_directory.string()});
    for (int stop_after : {1, 3}) {
        interrupt_keygen_call = keygen_calls + stop_after;
        int const before = batch_calls;
        auto const [code, output] = capture(interrupted);
        assert(code == 4 && output.empty() && batch_calls == before && keygen_calls == interrupt_keygen_call);
        assert(std::filesystem::is_empty(interrupted_directory));
        pos2gpu::reset_cancel_for_tests();
    }
    write_limit = 1; fail_remaining = true;
    auto [failed_code, failed_output] = capture(args);
    assert(failed_code == 3 && std::count(failed_output.begin(), failed_output.end(), '\n') == 1);
#ifdef XCHPLOT2_GROUP_COMMANDS
    assert(!checked_group_directories.empty() && checked_group_directories.back() == plots);
#endif
    assert(last_options.cpu_selected() && last_options.has_max_host_ram && last_options.max_host_ram == 256ull * 1024 * 1024);
    auto const original = last_entries;
    std::filesystem::path job;
    for (auto const& file : std::filesystem::directory_iterator(plots))
        if (file.path().extension() == ".tsv") job = file.path();
    assert(pos2gpu::parse_manifest(job.string()) == original);
    // A GPU failure after private identities exist includes the exact original
    // manifest even in quiet mode. Generic failures keep the selected device.
    put(config, "[batch]\ntier=pool\nstrategy=pipeline\ncpu-workers=off\n");
    auto failed_job = args;
    auto const loss_path = dir / "worker's job.tsv";
    failed_job.insert(failed_job.end(), {"--manifest", loss_path.string(), "-d", "gpu0"});
    std::string recovery;
    lose_gpu = true;
    assert(capture(failed_job, &recovery).first == 3);
    std::vector<std::string> cpu_resume{"batch", "--resume", "--devices", "cpu", "--strategy", "work-queue", "--tier", "auto",
#ifndef XCHPLOT2_NATIVE_CUDA
        "--sycl-cpu-test", "off",
#endif
        "--cpu-workers", "auto", "--max-host-ram", "268435456"};
    std::string cpu_retry = "xchplot2";
    for (auto const& token : cpu_resume) cpu_retry += " " + token;
    cpu_retry += " --config '" + config.string() + "' -- ";
    cpu_resume.insert(cpu_resume.end(), {"--config", config.string(), "--", loss_path.string()});
#ifdef _WIN32
    std::string const quote_name = "worker''s job.tsv'";
#else
    std::string const quote_name = "worker'\\''s job.tsv'";
#endif
    assert(recovery.find(cpu_retry) != recovery.npos && recovery.find(quote_name) != recovery.npos);
    auto batch_retry = std::vector<std::string>{"batch", loss_path.string(), "--config", config.string(),
        "--resume", "--devices", "gpu0", "-M", "256M", "--quiet", "--tier", "auto", "--strategy", "work-queue"};
    throw_remaining = true; write_limit = 0;
    assert(capture(batch_retry, &recovery).first == 2 && recovery.find(cpu_retry) != recovery.npos);
    lose_gpu = false;
    assert(capture(batch_retry, &recovery).first == 2 && recovery.find("--devices 'gpu0'") != recovery.npos &&
        recovery.find("--strategy work-queue") != recovery.npos && recovery.find("--tier 'auto'") != recovery.npos &&
        recovery.find("on the CPU") == recovery.npos);
    throw_remaining = false; write_limit = std::numeric_limits<std::size_t>::max();
    assert(capture(cpu_resume).first == 0 && last_options.cpu_selected() && last_options.device_ids.empty() &&
           last_options.strategy == pos2gpu::BatchStrategy::WorkQueue && last_options.streaming_tier.empty());
    put(config, "");
    assert(failed_output == (plots / original[0].out_name).string() + '\n');
    write_limit = 0; fail_remaining = false;
    auto resume = args; resume.push_back("-r");
    int const generated = keygen_calls;
    auto [cancelled_code, cancelled_output] = capture(resume);
    assert(cancelled_code == 4 && last_entries == original && keygen_calls == generated);
    assert(cancelled_output == failed_output);  // the one validated existing plot
    write_limit = std::numeric_limits<std::size_t>::max();
    auto [resumed_code, resumed_output] = capture(resume);
    assert(resumed_code == 0 && last_entries == original && keygen_calls == generated);
    assert(std::count(resumed_output.begin(), resumed_output.end(), '\n') == 3);
    assert(capture(resume).first == 0 && keygen_calls == generated);
    auto unmatched = resume; unmatched.insert(unmatched.end(), {"--strength", "4"});
    assert(capture(unmatched).first == 2 && keygen_calls == generated);
    assert(capture(args).first == 0);  // a new job preserves the old manifest
    // Fresh identities within each unseeded job and across identical requests.
    std::set<std::array<uint8_t, 32>> plot_ids;
    std::set<std::vector<uint8_t>> memos;
    for (auto const& entries : {original, last_entries}) {
        for (auto const& e : entries) {
            assert(plot_ids.insert(e.plot_id).second);
            assert(memos.insert(e.memo).second);
        }
    }
    assert(capture(resume).first == 2);  // ambiguous recovery must be explicit
    resume.insert(resume.end(), {"--manifest", job.string()});
    assert(capture(resume).first == 0 && last_entries == original);
    auto wrong = resume; wrong.insert(wrong.end(), {"--strength", "4"});
    assert(capture(wrong).first == 2);
    assert(pos2gpu::parse_manifest(job.string()) == original);

    write_limit = 1; throw_remaining = true;
    auto [throw_code, throw_output] = capture(args);
    assert(throw_code == 2 && std::count(throw_output.begin(), throw_output.end(), '\n') == 1);
    write_limit = 0; throw_remaining = false;
    auto [empty_code, empty_output] = capture(args);
    assert(empty_code == 4 && empty_output.empty());
    fail_remaining = true;
    auto [all_failed_code, all_failed_output] = capture(args);
    assert(all_failed_code == 3 && all_failed_output.empty());
    fail_remaining = false; write_limit = std::numeric_limits<std::size_t>::max();
    auto seeded = args;
    seeded.insert(seeded.end(), {"--seed", std::string(64, 'c'), "--manifest", (dir / "seeded.tsv").string()});
#ifdef XCHPLOT2_GROUP_COMMANDS
    checked_group_directories.clear();
    checked_group_paths.clear();
#endif
    assert(capture(seeded).first == 0);
#ifdef XCHPLOT2_GROUP_COMMANDS
    assert((checked_group_directories == std::vector{plots}));
    assert((checked_group_paths == std::vector{dir / "seeded.tsv"}));
#endif
    auto const seeded_entries = last_entries;
    seeded.push_back("--resume");
    interrupt_keygen_call = keygen_calls + 1;
    assert(capture(seeded).first == 4 && keygen_calls == interrupt_keygen_call);
    pos2gpu::reset_cancel_for_tests();
    assert(pos2gpu::parse_manifest((dir / "seeded.tsv").string()) == seeded_entries);
    assert(capture(seeded).first == 0 && last_entries == seeded_entries);
    assert(std::filesystem::remove(dir / "seeded.tsv"));
    assert(capture(seeded).first == 0 && pos2gpu::parse_manifest((dir / "seeded.tsv").string()) == seeded_entries);
    // A fixed seed shares group keys across collections, but their files and
    // default job manifests must remain distinct.
    auto seeded_collection = args;
    seeded_collection.insert(seeded_collection.end(), {"--seed", std::string(64, 'd')});
    assert(capture(seeded_collection).first == 0);
    auto const collection_zero = last_entries;
    seeded_collection.insert(seeded_collection.end(), {"-g", "1"});
    assert(capture(seeded_collection).first == 0);
    for (std::size_t i = 0; i < last_entries.size(); ++i) {
        assert(last_entries[i].group_id == collection_zero[i].group_id);
        assert(last_entries[i].plot_id != collection_zero[i].plot_id);
        assert(last_entries[i].out_name != collection_zero[i].out_name);
    }
    auto const collection_entries = last_entries;
    seeded_collection[seeded_collection.size() - 2] = "--collection";
    seeded_collection.push_back("--resume");
    assert(capture(seeded_collection).first == 0 && last_entries == collection_entries);
    seeded_collection[seeded_collection.size() - 3] = "--meta-group";
    assert(capture(seeded_collection).first == 1);
    // Spelling out the default count must not opt into grouped construction.
    {
        auto const single_job = dir / "single.tsv";
        std::vector<std::string> single = {"plot", "--config", config.string(), "-k", "18",
            "-f", std::string(96, 'a'), "--pool-ph", std::string(64, 'b'), "-o", (dir / "single").string(),
            "--devices", "gpu0", "--compute", "off", "--quiet"};
        auto ordinary = single;
        ordinary.insert(ordinary.end(), {"--group-members", "1", "--manifest", single_job.string()});
#ifdef XCHPLOT2_GROUP_COMMANDS
        int const before = group_calls;
#endif
        assert(capture(ordinary).first == 0);
        auto const saved = pos2gpu::parse_manifest(single_job.string());
        assert(saved.size() == 1 && !saved.front().grouped && saved.front().group_members == 1);
        ordinary.push_back("--resume");
        assert(capture(ordinary).first == 0 && last_entries == saved);
        auto incompatible = ordinary;
        incompatible.insert(incompatible.end(), {"--tier", "pool"});
        std::string error;
        assert(capture(incompatible, &error).first == 2 && error.find("--tier auto") != std::string::npos);
        assert(capture({"batch", single_job.string(), "--config", config.string(), "--tier", "pool"}, &error).first == 2 &&
               error.find("--tier auto") != std::string::npos);
        auto const calls = batch_calls;
        assert(capture({"batch", single_job.string(), "--config", config.string(), "-j", "4", "--compute", "off",
                        "--construction", "auto", "--offer-ram", "4G", "--offer-ram", "0G"}, &error).first == 2);
        assert(error.find("Remove --construction, -j") != error.npos && error.find("--offer-ram") == error.npos);
        assert(error.find("queued") == error.npos && batch_calls == calls);
        auto wrong_workers = ordinary;
        wrong_workers.insert(wrong_workers.end(), {"--workers", "3"});
        assert(capture(wrong_workers, &error).first == 2 && error.find("Remove --workers") != error.npos);
        assert(capture({"batch", single_job.string(), "--config", config.string(), "--backend", "gpu",
                        "--devices", "cpu"}, &error).first == 2 && error.find("Remove --backend") != error.npos);
        assert(batch_calls == calls);
        assert(capture({"batch", single_job.string(), "--config", config.string(), "--resume", "--no-quiet"}, &error).first == 0);
        assert(error.find("1 plot queued") != error.npos);
        auto overridden = single;
        overridden.insert(overridden.end(), {"--group-members", "2", "--tier", "pool", "--tier", "auto", "--group-members", "1"});
        assert(capture(overridden).first == 0 && !last_entries.front().grouped);
#ifdef XCHPLOT2_GROUP_COMMANDS
        assert(group_calls == before);
        // An older explicit-one job has a grouped manifest. Resume it as saved.
        auto grouped = single;
        grouped.insert(grouped.end(), {"--manifest", (dir / "one-group.tsv").string()});
        auto construct = grouped;
        construct.insert(construct.end(), {"--construction", "auto"});
        assert(capture(construct).first == 0 && group_calls == before + 1);
        auto const prior = last_entries;
        assert(prior.front().grouped && prior.front().group_members == 1);
        grouped.insert(grouped.end(), {"--group-members", "1", "--resume"});
        assert(capture(grouped).first == 0 && last_entries == prior && group_calls == before + 2);
        single.insert(single.end(), {"--tier", "pool"});
        assert(capture(single).first == 0 && group_calls == before + 3 && last_group_options.tier == "pool");
        single.insert(single.end(), {"--group-members", "1"});
        assert(capture(single).first == 0 && group_calls == before + 4 && last_group_options.tier == "pool");
#endif
    }
    // Grouped jobs retain membership in durable manifests, including one-member
    // jobs, so an old batch runner cannot silently treat them as ordinary jobs.
    auto grouped_entry = entry; grouped_entry.grouped = true; grouped_entry.group_members = 7;
    auto const grouped_manifest = dir / "grouped.tsv";
    pos2gpu::write_manifest(grouped_manifest.string(), {grouped_entry});
    assert(pos2gpu::parse_manifest(grouped_manifest.string()) == std::vector{grouped_entry});
    for (int count : {0, 65536}) {
        auto invalid = grouped_entry; invalid.group_members = count;
        refused = false;
        try { pos2gpu::validate_batch_entry(invalid); } catch (std::exception const&) { refused = true; }
        assert(refused);
    }
    for (auto const& parent : {dir / ".xchplot2", dir / ".xchplot2" / "replot-absent"}) {
        for (auto invalid : {entry, grouped_entry}) {
            invalid.out_dir = parent.string(); refused = false;
            try { pos2gpu::validate_batch_entry(invalid); }
            catch (std::invalid_argument const& error) { refused = std::string(error.what()).find("reserved .xchplot2") != std::string::npos; }
            assert(refused && !std::filesystem::exists(parent));
            invalid.raw = true; invalid.grouped = false; invalid.group_members = 1; refused = false;
            try { pos2gpu::validate_batch_entry(invalid); }
            catch (std::invalid_argument const& error) { refused = std::string(error.what()).find("reserved .xchplot2") != std::string::npos; }
            assert(refused && !std::filesystem::exists(parent));
        }
    }
    for (auto const* suffix : {"", " 0", " 65536", " 2junk", " 2 extra"}) {
        auto text = line("18 2 0 0 gplot-v2-grouped"); text.pop_back(); text += suffix; text += '\n';
        put(manifest, text); refused = false;
        try { (void)pos2gpu::parse_manifest(manifest.string()); } catch (std::exception const&) { refused = true; }
        assert(refused);
    }
#ifdef XCHPLOT2_GROUP_COMMANDS
    auto const [fill_help_code, fill_help] = capture({"fill", "--config", config.string(), "--help"});
    assert(fill_help_code == 0 && fill_help.find("fill [OPTIONS] -F PLAN") != std::string::npos);
    assert(fill_help.find("-F, --from-plan") != std::string::npos && fill_help.find("[-r] --manifest FILE") != std::string::npos);
    assert(fill_help.find("fill farm.plan") != std::string::npos && fill_help.find("destination directory") != std::string::npos);
    assert(fill_help.find("--discover-drives") != std::string::npos && fill_help.find("--leave-free") != std::string::npos);
    assert(fill_help.find("--paths-from") != fill_help.npos && fill_help.find("--max-total-members") != fill_help.npos);
    assert(fill_help.find("chia keys show") != fill_help.npos && fill_help.find("chia plotnft show") != fill_help.npos);
    auto const [fill_all_code, fill_all] = capture({"fill", "--config", config.string(), "--help-all"});
    assert(fill_all_code == 0 && fill_all.find("--paths-from") != std::string::npos && fill_all.size() > fill_help.size());
    assert(fill_help.find("Enter on an empty line") != std::string::npos && fill_all.find("Enter on an empty line") != std::string::npos);
    assert(fill_all.find("--config FILE") != fill_all.npos && fill_all.find("--no-plan-only") != fill_all.npos);
    assert(fill_help.find("--pace VALUE") != fill_help.npos && fill_all.find("--pace VALUE") != fill_all.npos);
    assert(fill_help.find("--collection") != std::string::npos && fill_all.find("--collection") != std::string::npos);
    assert(fill_help.find("--replot-delete-ahead auto|off|SIZE") != std::string::npos &&
        fill_all.find("--replot-delete-ahead auto|off|SIZE") != std::string::npos);
    auto const [grow_help_code, grow_help] = capture({"grow", "--config", config.string(), "--help"});
    assert(grow_help_code == 0 && grow_help.find("always enabled") != std::string::npos);
    assert(grow_help.find("--paths-from") == std::string::npos && grow_help.find("--manifest") == std::string::npos);
    assert(grow_help.find("--farming-") == std::string::npos && grow_help.find("--extend") == std::string::npos);
    for (auto const* section : {"fiil", "compute.jion", "compute.plotting.add-pools"}) {
        put(config, std::string("[") + section + "]\nplan-only=true\n");
        int const before = group_calls;
        std::string errors;
        assert(capture({"fill", dir.string(), "--config", config.string()}, &errors).first == 1);
        assert(group_calls == before && errors.find(config.string()) != errors.npos &&
               errors.find("unknown configuration section [" + std::string(section) + "]") != errors.npos);
    }
    put(config, "plan-only=true\n[fill]\njson=true\nmax-host-ram=\"512M\"\n");
    assert(cli({"fill", dir.string(), "--config", config.string(), "--devices", "cpu"}) == 0);
    assert(last_group_options.plan_only && last_group_options.json && last_group_options.backend == "cpu");
    assert(last_group_options.max_ram == 512ull * 1024 * 1024);
    using Pace = group_grow::FillPace::Kind;
    assert(last_group_options.pace.kind == Pace::unlimited);
    auto paced = [&](std::string const& value) {
        return capture({"fill", dir.string(), "--config", config.string(), "--pace", value}).first;
    };
    for (auto const* unit : {"2T/day", "2TiB/day", "2tb/d", "2048G/day"})
    {
        assert(paced(unit) == 0 && last_group_options.pace.kind == Pace::bytes &&
            last_group_options.pace.seconds == 86400.L / (2ull << 40));
    }
    assert(paced("1h30m") == 0 && last_group_options.pace.seconds == 5400);
    assert(paced("1w2d") == 0 && last_group_options.pace.seconds == 9 * 86400);
    assert(paced("0.5TiB/6h") == 0 && last_group_options.pace.seconds == 21600.L / (1ull << 39));
    assert(paced("1/2minutes") == 0 && last_group_options.pace.seconds == 120);
    assert(paced("1week2days3hrs4mins5secs") == 0 && last_group_options.pace.seconds == 788645);
    assert(paced("120members/1h30m") == 0 && last_group_options.pace.seconds == 45);
    assert(paced("2minutes/member") == 0 && last_group_options.pace.seconds == 120);
    assert(paced("6/second") == 0 && last_group_options.pace.seconds == 1.L / 6);
    assert(paced("1G/week") == 0 && last_group_options.pace.seconds == 604800.L / (1ull << 30));
    assert(paced("30m") == 0 && last_group_options.pace.kind == Pace::duration && last_group_options.pace.seconds == 1800);
    assert(paced("1.5M/min") == 0 && last_group_options.pace.seconds == 60.L / (1536 * 1024));
    assert(paced("120/day") == 0 && last_group_options.pace.kind == Pace::members && last_group_options.pace.seconds == 720);
    assert(paced("2.5s/member") == 0 && last_group_options.pace.seconds == 2.5);
    assert(paced("2028-02-29") == 0 && last_group_options.pace.kind == Pace::deadline);
    auto const date_end = last_group_options.pace.seconds;
    assert(paced("2028-03-01T00:00Z") == 0 && last_group_options.pace.seconds == date_end);
    for (auto const* bad : {"-3d", "0/day", "2", "1T", "2T/week/day", "1.2.3d", "nan/h", "2T/0h",
            "2M", "2/day/hour", "2h1day", "1w2weeks", "1/month", "1e-3M/h", "2G/1M",
            "2027-02-29", "2027-05-01T24:00Z", "2027-05-01T12:00", "2027-05-01T12:60Z"})
        assert(paced(bad) != 0);
    assert(capture({"plan", dir.string(), "--config", config.string(), "--pace", "30d"}).first != 0);
    put(config, "[fill]\npace=transition\n");
    assert(cli({"fill", dir.string(), "--config", config.string()}) == 0 && last_group_options.pace.kind == Pace::transition);
    assert(paced("unlimited") == 0 && last_group_options.pace.kind == Pace::unlimited);
    assert(last_group_options.destination_temp == "on" && !last_group_options.destination_temp_set);
    put(config, "[plan]\npool-local=off\n");
    assert(cli({"plan", dir.string(), "--config", config.string()}) == 0 && !last_group_options.automatic_local_compute);
    put(config, "[fill]\nplan-only=true\nmax-host-ram=\"512M\"\ndestination-temp=\"off\"\n");
    assert(cli({"fill", dir.string(), "--config", config.string()}) == 0);
    assert(last_group_options.destination_temp == "off" && last_group_options.destination_temp_set);
    assert(cli({"fill", dir.string(), "--config", config.string(), "--destination-temp", "on"}) == 0);
    assert(last_group_options.destination_temp == "on" && last_group_options.destination_temp_set);
    std::ostringstream fill_config;
    fill_config << "[fill]\nplan-only=true\nmax-host-ram=\"512M\"\ntemp-dir=" << std::quoted(dir.string()) << '\n';
    put(config, fill_config.str());
    assert(cli({"fill", dir.string(), "--config", config.string()}) == 0);
    assert(last_group_options.destination_temp == "off" && !last_group_options.destination_temp_set &&
        last_group_options.temporary == std::vector<std::filesystem::path>{dir});
    put(config, "[fill]\nplan-only=true\njson=true\nmax-host-ram=\"512M\"\n");
    assert(cli({"plan", dir.string(), "--config", config.string(), "--progress"}) == 0);
    assert(last_group_options.progress && !last_group_options.verbose);
    assert(cli({"plan", dir.string(), "--config", config.string(), "-v", "--no-progress"}) == 0);
    assert(last_group_options.verbose && !last_group_options.progress);
    assert(cli({"plan", dir.string(), "--config", config.string(), "-q", "--progress"}) == 0);
    assert(last_group_options.quiet && last_group_options.progress && !last_group_options.verbose);
    assert(cli({"plan", dir.string(), "--config", config.string(), "-q", "-v"}) != 0);
    auto const other = dir / "another destination";
    auto const third = dir / "third destination";
    std::filesystem::create_directory(other);
    std::filesystem::create_directory(third);
    {
        std::vector<std::string> arguments{"xchplot2_grow", dir.string(), "--plan-only",
            "--destination", other.string(), "--destination", third.string()};
        std::vector<char*> argv;
        for (auto& argument : arguments) argv.push_back(argument.data());
        auto const standalone = pos2gpu::parse_group_options(static_cast<int>(argv.size()), argv.data());
        assert(standalone.command.empty() && standalone.farm_action.empty() && standalone.action_destinations.empty());
        assert(standalone.plan_only && standalone.directory_farm && standalone.target == std::filesystem::canonical(dir));
        assert((standalone.destinations == std::vector{std::filesystem::canonical(other), std::filesystem::canonical(third)}));
    }
    assert(cli({"fill", "--config", config.string(), "-r", "-d", "gpu2:tiny", "-M", "768M",
                "-j", "2", "-t", other.string(), "--temp-dir", third.string(),
                "--", dir.string(), other.string(), third.string()}) == 0);
    assert(last_group_options.plan_only && last_group_options.resume && last_group_options.backend == "gpu");
    assert(last_group_options.device == 2 && last_group_options.tier == "tiny" && last_group_options.workers == 2);
    assert(last_group_options.max_ram == 768ull * 1024 * 1024);
    assert(last_group_options.max_ram_set && last_group_options.max_ram_limit == last_group_options.max_ram &&
        last_group_options.workers_set && last_group_options.device_set);
    assert((last_group_options.destinations == std::vector<std::filesystem::path>{other, third}));
    assert((last_group_options.temporary == std::vector<std::filesystem::path>{other, third}));
    assert(last_group_options.destination_temp == "off" && !last_group_options.destination_temp_set);
    assert(cli({"fill", dir.string(), "--config", config.string(), "--replot", "--no-plan-only",
                "--temp-dirs", other.string(), third.string(), "--exclude-destination", other.string(), third.string(),
                "--farm-config", other.string(), third.string(), "--replot-confirmation", "directory",
                "--reclaim-before-bytes", "0"}) == 0);
    assert(last_group_options.replot && !last_group_options.plan_only && last_group_options.target == dir);
    assert((last_group_options.temporary == std::vector<std::filesystem::path>{other, third}));
    assert(last_group_options.farm_configs == last_group_options.temporary &&
        last_group_options.excluded_destinations == last_group_options.temporary);
    assert(last_group_options.destination_temp == "off" && !last_group_options.destination_temp_set);
    assert(last_group_options.replot_confirmation == "directory" && last_group_options.replot_delete_ahead_bytes == 0);
    {
        auto const policy_config = dir / "replot policy.toml";
        put(policy_config, "[plan]\nreclaim-before-bytes=0\n");
        assert(cli({"plan", dir.string(), "--replot", "--config", policy_config.string()}) == 0);
        assert(last_group_options.replot_delete_ahead_bytes == 0);
        assert(cli({"plan", dir.string(), "--config", policy_config.string(), "--replot-delete-ahead", "auto", "--replot"}) == 0);
        assert(!last_group_options.replot_delete_ahead_bytes);
        put(policy_config, "[fill]\nreplot-delete-ahead=off\n");
        assert(cli({"fill", dir.string(), "--replot", "--config", policy_config.string()}) == 0);
        assert(last_group_options.replot_delete_ahead_bytes == 0);
        assert(cli({"fill", dir.string(), "--config", policy_config.string(), "--plan-only"}) == 0);
        assert(!last_group_options.replot);
        for (auto spelling : {"--replot-delete-ahead", "--reclaim-before-bytes"}) {
            assert(cli({"fill", dir.string(), "--replot", "--config", policy_config.string(), spelling, "1.5GiB"}) == 0);
            assert(last_group_options.replot_delete_ahead_bytes == (1536ULL << 20));
            assert(cli({"fill", dir.string(), "--replot", "--config", policy_config.string(), spelling, "0"}) == 0);
            assert(last_group_options.replot_delete_ahead_bytes == 0);
        }
        assert(cli({"plan", dir.string(), "--config", policy_config.string(), "--replot-delete-ahead", "auto"}) != 0);
        for (auto invalid : {"on", "-1", "18446744073709551616"}) {
            assert(cli({"plan", dir.string(), "--replot", "--config", policy_config.string(), "--replot-delete-ahead", invalid}) != 0);
        }
        assert(cli({"plan", dir.string(), "--replot", "--config", policy_config.string(), "--reclaim-before-bytes", "off"}) != 0);
        put(policy_config, "[fill]\nreplot-delete-ahead=on\n");
        assert(cli({"fill", dir.string(), "--replot", "--config", policy_config.string()}) != 0);
        put(policy_config, "[fill]\nreclaim-before-bytes=0\nreplot-delete-ahead=auto\n");
        assert(cli({"fill", dir.string(), "--replot", "--config", policy_config.string()}) != 0);
        put(policy_config, "[defaults]\nreplot-objective=balanced\n[fill]\nreplot-objective=continuity\n");
        for (auto const* cmd : {"fill", "resume"}) {
            assert(cli({cmd, dir.string(), "--config", policy_config.string()}) == 0);
            assert(!last_group_options.replot && last_group_options.replot_delete_ahead_bytes == 0);
        }
        assert(cli({"pause", dir.string(), "--config", policy_config.string()}) == 0);
        assert(!last_group_options.replot_delete_ahead_bytes);
        put(policy_config, "replot-objective=continuity\n[fill]\nreplot-objective=balanced\n");
        assert(cli({"resume", dir.string(), "--config", policy_config.string()}) == 0);
        assert(!last_group_options.replot_delete_ahead_bytes);
        assert(cli({"plan", dir.string(), "--config", policy_config.string(), "--replot", "--replot-objective", "fastest"}) == 0);
        assert(!last_group_options.replot_delete_ahead_bytes && last_group_options.replot_objective == "fastest");
    }
    {
        put(dir / "automatic.gplot", "existing group fixture");
        for (auto const* command : {"plan", "fill", "grow", "plot"})
        {
            std::vector<std::string> arguments{"xchplot2", command == std::string_view("grow") ||
                command == std::string_view("plot") ? (dir / "automatic.gplot").string() : dir.string(), "--compute", "off"};
            std::vector<char*> argv; for (auto& argument : arguments) argv.push_back(argument.data());
            auto const automatic = pos2gpu::parse_group_options(int(argv.size()), argv.data(), command);
            assert(!automatic.max_ram_set && !automatic.max_ram_limit && automatic.max_ram >= 16ull * 1024 * 1024);
            assert(automatic.destination_temp == "on" && !automatic.destination_temp_set);
            if (command == std::string_view("plan"))
            {
                arguments.emplace_back("--replot"); argv.clear();
                for (auto& argument : arguments) argv.push_back(argument.data());
                auto const replot = pos2gpu::parse_group_options(int(argv.size()), argv.data(), command);
                assert(!replot.max_ram_set && !replot.max_ram_limit && replot.max_ram >= 16ull * 1024 * 1024);
            }
        }
        auto const automatic = pos2gpu::group_batch_options({}, {"--compute", "off"});
        assert(!automatic.max_ram_set && !automatic.max_ram_limit && automatic.max_ram >= 16ull * 1024 * 1024);
        assert(automatic.destination_temp == "on" && !automatic.destination_temp_set);
        auto const separate = pos2gpu::group_batch_options({}, {"--compute", "off", "--temp-dir", other.string()});
        assert(separate.destination_temp == "off" && separate.temporary == std::vector<std::filesystem::path>{other});
    }
    assert(cli({"plan", "--config", config.string(), "--replot", "--discover-farm"}) == 0);
    assert(last_group_options.replot && last_group_options.plan_only && last_group_options.discover_farm && last_group_options.target.empty());
    assert(cli({"plan", "--replot-objective", "continuity", "--replot", "--discover-farm"}) == 0);
    assert(last_group_options.replot_delete_ahead_bytes == 0 && last_group_options.replot_objective == "continuity");
    assert(cli({"plan", "--replot", "--replot-delete-ahead", "1G", "--replot-objective", "continuity"}) != 0);
    assert(cli({"plan", "--replot", "--replot-objective", "invalid"}) != 0);
    assert(cli({"plan", "--replot-objective", "balanced", "."}) != 0);
    assert(cli({"plan", "--compare", "--scratch-write-limit", "2TiB", dir.string()}) == 0);
    assert(last_group_options.compare && last_group_options.scratch_writes->remaining() == (2ull << 40));
    assert(!last_group_options.scratch_writes->daily());
    assert(cli({"plan", "--scratch-write-limit", "2TiB/day", dir.string()}) == 0);
    assert(last_group_options.scratch_writes->setting() == std::to_string(2ull << 40) + "/day");
    assert(cli({"plan", "--scratch-write-limit", "1G/hour", dir.string()}) != 0);
    put(config, "[plan]\nscratch-write-limit=512M/day\n");
    assert(cli({"plan", "--config", config.string(), dir.string()}) == 0);
    assert(last_group_options.scratch_writes->daily() && last_group_options.scratch_writes->remaining() == (512ull << 20));
    assert(cli({"plan", "--config", config.string(), "--scratch-write-limit", "unlimited", dir.string()}) == 0);
    assert(!last_group_options.scratch_writes && last_group_options.scratch_write_setting() == "unlimited");
    assert(cli({"plan", "--scratch-write-limit", "unlimited/day", dir.string()}) != 0);
    assert(cli({"plan", "--config", config.string(), "--scratch-write-limit", "0", dir.string()}) == 0);
    assert(!last_group_options.scratch_writes->daily() && !last_group_options.scratch_writes->remaining());
    assert(cli({"plan", "--scratch-write-limit", "0", "--construction", "external", dir.string()}) != 0);
    assert(cli({"fill", "--compare", dir.string()}) != 0);
    for (auto const* command : {"plan", "fill"}) {
        for (bool enabled : {false, true}) {
            auto const value = enabled ? "true" : "false";
            put(config, std::string("[defaults]\nreplot=") + value + "\ndiscover-farm=" + value +
                "\n[" + command + "]\nplan-only=true\n");
            assert(cli({command, dir.string(), "--config", config.string()}) == 0);
            assert(last_group_options.replot == enabled && last_group_options.discover_farm == enabled);
            assert(last_group_options.discover_farm_set && last_group_options.target == dir &&
                last_group_options.destinations.empty());
            assert(cli({command, dir.string(), "--config", config.string(),
                enabled ? "--no-replot" : "--replot", enabled ? "--no-discover-farm" : "--discover-farm"}) == 0);
            assert(last_group_options.replot != enabled && last_group_options.discover_farm != enabled &&
                last_group_options.destinations.empty());
        }
        put(config, std::string("[defaults]\nreplot=true\ndiscover-farm=true\n[") + command +
            "]\nplan-only=true\nreplot=false\ndiscover-farm=false\n");
        assert(cli({command, dir.string(), "--config", config.string()}) == 0);
        assert(!last_group_options.replot && !last_group_options.discover_farm && last_group_options.destinations.empty());
        put(config, std::string("[") + command + "]\nreplot=false\nreplot-inventory=old.json\n");
        assert(cli({command, dir.string(), "--config", config.string()}) == 0);
        assert(!last_group_options.replot && last_group_options.replot_disabled && last_group_options.replot_inventory.empty());
        assert(cli({command, dir.string(), "--config", config.string(), "--replot"}) == 0);
        assert(last_group_options.replot && last_group_options.replot_inventory == std::filesystem::current_path() / "old.json");
        assert(cli({command, dir.string(), "--config", config.string(), "--replot-inventory", "new.json"}) == 0);
        assert(last_group_options.replot && !last_group_options.replot_disabled &&
            last_group_options.replot_inventory == std::filesystem::current_path() / "new.json");
    }
    put(config, "[fill]\nplan-only=true\njson=true\nmax-host-ram=\"512M\"\n");
    for (auto const* option : {"--temp-dirs", "--farm-config", "--exclude-destination"})
        assert(cli({"fill", dir.string(), "--config", config.string(), option, "--json"}) != 0);
    assert(cli({"fill", dir.string(), "--config", config.string(), "--replot-confirmation", "directory"}) == 0);
    assert(last_group_options.deferred_reader_selection);
    assert(cli({"fill", dir.string(), "--config", config.string(), "--replot", "--replot-confirmation", "none"}) != 0);
    auto const paths_file = dir / "destinations.txt";
    put(paths_file, other.string() + "\r\n" + third.string() + "\n");
    assert(cli({"plan", "--config", config.string(), "--paths-from", paths_file.string()}) == 0);
    assert(last_group_options.target == other && last_group_options.destinations == std::vector{third});
    auto const nul_file = dir / "destinations.nul";
    put(nul_file, other.string() + '\0' + third.string() + '\0');
    assert(cli({"plan", "--config", config.string(), "--paths0-from", nul_file.string()}) == 0);
    assert(last_group_options.target == other && last_group_options.destinations == std::vector{third});
    assert(cli({"plan", "--config", config.string(), "--paths-from", nul_file.string()}) != 0);
    std::istringstream paths_input(other.string() + '\0' + third.string() + '\0');
    auto* previous_input = std::cin.rdbuf(paths_input.rdbuf());
    assert(cli({"plan", "--config", config.string(), "--paths0-from", "-"}) == 0);
    std::cin.rdbuf(previous_input); std::cin.clear();
    assert(last_group_options.target == other && last_group_options.destinations == std::vector{third});
    put(paths_file, "");
    assert(cli({"plan", "--config", config.string(), "--paths-from", paths_file.string()}) != 0);
    auto const previous_directory = std::filesystem::current_path();
    std::filesystem::current_path(dir);
    for (auto const* command : {"plan", "fill"}) {
        assert(cli({command, "--config", config.string(), "plots-bytes"}) == 0);
        assert(last_group_options.target == dir / "plots-bytes" && last_group_options.destinations.empty());
        assert(cli({command, "--config", config.string(), (dir / "plots-bytes").string(), "second-bytes",
            "--headroom-bytes", "32M"}) == 0);
        assert(last_group_options.target == dir / "plots-bytes" &&
            last_group_options.destinations == std::vector{dir / "second-bytes"});
        assert(last_group_options.headroom_set && last_group_options.headroom == 32ull * 1024 * 1024);
    }
    assert(cli({"plan", "--config", config.string(), "--temp-dirs", "@scratch", "another scratch-bytes",
                "--exclude-destination", "@excluded", "--", "@destination"}) == 0);
    assert(last_group_options.target == dir / "@destination" &&
        (last_group_options.temporary == std::vector{dir / "@scratch", dir / "another scratch-bytes"}) &&
        last_group_options.excluded_destinations == std::vector{dir / "@excluded"});
    auto const calls_before_literal = group_calls;
    assert(cli({"plan", "--config", config.string(), "--", "--help", "@literal", "--config"}) == 0);
    assert(group_calls == calls_before_literal + 1 && last_group_options.target == dir / "--help");
    assert((last_group_options.destinations == std::vector{dir / "@literal", dir / "--config"}));
    put(dir / "--", other.string() + "\n");
    assert(cli({"plan", "--config", config.string(), "--paths-from", "--", "-M", "256M"}) == 0);
    assert(last_group_options.target == other && last_group_options.max_ram == 256ull * 1024 * 1024);
    put(dir / "@paths", third.string() + "\n");
    assert(cli({"plan", "--config", config.string(), "--paths-from", "@paths", "--manifest", "--help"}) == 0);
    assert(last_group_options.target == third && last_group_options.manifest == dir / "--help");
    assert(cli({"--config", config.string(), "plan", "--paths-from", "@paths"}) == 0);
    assert(last_group_options.target == third);
    put(dir / "@config", "");
    assert(cli({"--config", "@config", "plan", "--paths-from", "@paths"}) == 0);
    assert(last_group_options.target == third);
    assert(cli({"plan", "--config", config.string(), "--relocate", "--config", "@new"}) == 0);
    assert((last_group_options.target.empty() && last_group_options.relocations == std::vector{std::pair{dir / "--config", dir / "@new"}}));
    assert(cli({"--config", config.string(), "plan", "--relocate", "--config", "@new"}) == 0);
    assert((last_group_options.relocations == std::vector{std::pair{dir / "--config", dir / "@new"}}));
    put(config, "[plan]\npaths-from=\"@paths\"\nmanifest=\"--help\"\ncapacity-bytes=\"64M\"\n");
    assert(cli({"plan", "--config", config.string()}) == 0);
    assert(last_group_options.target == third && last_group_options.destinations.empty());
    assert(last_group_options.manifest == dir / "--help" && last_group_options.capacity_set);
    assert(cli({"plan", "--config", config.string(), "--", "--config"}) == 0);
    assert(last_group_options.target == dir / "--config" && last_group_options.destinations.empty());
    assert(last_group_options.manifest.empty() && last_group_options.capacity_set);
    assert(cli({"plan", "--config", config.string(), "--paths-from", "@paths", "--manifest", "--help",
                "--", "--config"}) == 0);
    assert(last_group_options.target == third && last_group_options.destinations == std::vector{dir / "--config"});
    assert(last_group_options.manifest == dir / "--help" && last_group_options.capacity_set);
    put(config, "[defaults]\npaths-from=\"missing-list\"\n[plan]\npaths-from=\"@paths\"\n");
    assert(cli({"plan", "--config", config.string(), "--temp-dirs", "one", "two", "--exclude-destination", "a", "b"}) == 0);
    assert(last_group_options.target == third && last_group_options.destinations.empty());
    assert(last_group_options.temporary.size() == 2 && last_group_options.excluded_destinations.size() == 2);
    assert(cli({"plan", "--config", config.string(), "--directory-only", other.string()}) == 0);
    assert(last_group_options.target == other && last_group_options.destinations.empty());
    assert(cli({"fill", "--config", config.string(), "--discover-drives", other.string()}) == 0);
    assert(last_group_options.target.empty() && last_group_options.mounts_under == std::vector{other});
    put(config, "[defaults]\nmanifest=\"configured\"\nreplot-source-root=\"saved\"\n");
    assert(cli({"status", "--config", config.string(), other.string()}) == 0);
    assert(last_group_options.target == other && last_group_options.manifest.empty());
    assert(cli({"plan", "--config", config.string(), other.string(), "--replot", "--replot-source-root", "first",
                "--replot-source-root", "second", "--replot-exclude-root", "protected"}) == 0);
    assert((last_group_options.replot_source_roots == std::vector{dir / "first", dir / "second"}));
    assert(last_group_options.replot_exclude_roots == std::vector{dir / "protected"});
    put(config, "[fill]\nreplot=true\nreplot-source-root=\"saved\"\nreplot-exclude-root=\"protected\"\n");
    assert(cli({"fill", "--config", config.string(), "--no-replot", other.string()}) == 0);
    assert(!last_group_options.replot && last_group_options.replot_disabled &&
        last_group_options.replot_source_roots.empty() && last_group_options.replot_exclude_roots.empty());
    assert(cli({"fill", "--config", config.string(), other.string(), "--replot-source-root", "chosen"}) == 0);
    assert(last_group_options.replot && last_group_options.replot_source_roots == std::vector{dir / "chosen"} &&
        last_group_options.replot_exclude_roots == std::vector{dir / "protected"});
    put(config, "[defaults]\nmanifest=\"configured\"\ndestination=\"configured-drive\"\nexclude-destination=\"system\"\n"
                "[fill]\nexclude-destination=\"private\"\npaths-from=\"missing-list\"\n");
    for (auto const* action : {"pause", "drain", "resume", "retire"}) {
        assert(cli({action, "--config", config.string(), other.string()}) == 0);
        if (std::string_view(action) == "resume" || std::string_view(action) == "retire")
            assert((last_group_options.excluded_destinations == std::vector{dir / "system", dir / "private"}));
        else assert(last_group_options.excluded_destinations.empty());
        assert(last_group_options.action_destinations == std::vector{dir / "configured-drive"});
        assert(cli({action, "--config", config.string(), other.string(), "--destination", "one", "--destination", "two"}) == 0);
        assert(last_group_options.target == other && last_group_options.manifest.empty());
        assert((last_group_options.action_destinations == std::vector{dir / "one", dir / "two"}));
    }
    put(config, "[fill]\nplan-only=true\njson=true\nmax-host-ram=\"512M\"\n");
    std::filesystem::current_path(previous_directory);
    assert(cli({"fill", "--config", config.string(), "-r", "--allow-missing", other.string()}) == 0);
    assert(last_group_options.resume && last_group_options.resume_set && last_group_options.allow_missing && last_group_options.target == other);
    assert(cli({"fill", "--config", config.string(), "--extend", other.string(), third.string()}) == 0);
    assert(last_group_options.resume && last_group_options.extend);
    assert(cli({"fill", "--config", config.string(), "--relocate", other.string(), third.string()}) == 0);
    assert((last_group_options.resume && last_group_options.target.empty() && last_group_options.relocations == std::vector{std::pair{other, third}}));
    assert(cli({"fill", "--config", config.string(), "-r", "--manifest", manifest.string()}) == 0);
    assert(last_group_options.resume && last_group_options.target.empty() && last_group_options.manifest == manifest);
    assert(cli({"plan", "--config", config.string()}) == 0 && last_group_options.target.empty());
    assert(cli({"fill", "--config", config.string(), "-r"}) == 0 && last_group_options.target.empty());
    assert(cli({"fill", "--config", config.string(), "--no-resume", other.string()}) == 0);
    assert(!last_group_options.resume && last_group_options.resume_set);
    assert(cli({"fill", "--config", config.string(), other.string()}) == 0 && !last_group_options.resume_set);
    assert(cli({"plan", "--config", config.string(), "--discover-drives", other.string(), "--mounts-under", third.string()}) == 0);
    assert((last_group_options.mounts_under == std::vector{other, third}));
    assert(cli({"plan", "--config", config.string(), other.string(), "--headroom-bytes", "32M", "--leave-free", "64MiB"}) == 0);
    assert(last_group_options.headroom_set && last_group_options.headroom == 64ull * 1024 * 1024);
    assert(cli({"plan", "--config", config.string(), other.string(), "--group-members", "auto"}) == 0);
    assert(last_group_options.group_auto && last_group_options.group_members_set && !last_group_options.group_members);
    assert(cli({"plan", "--config", config.string(), other.string()}) == 0 && !last_group_options.group_members_set);
    assert(cli({"plan", "--config", config.string(), other.string(), "-k", "18", "-s", "3", "--collection", "7"}) == 0);
    assert(last_group_options.k_set && last_group_options.strength_set && last_group_options.collection_set);
    assert(cli({"plan", "--config", config.string(), other.string()}) == 0);
    assert(!last_group_options.k_set && !last_group_options.strength_set && !last_group_options.collection_set);
    auto const collection_config = dir / "collection.conf";
    put(collection_config, "[plan]\ncollection=255\n[fill]\ncollection=7\n");
    assert(cli({"plan", "--config", collection_config.string(), other.string()}) == 0 && last_group_options.collection == 255);
    assert(cli({"fill", "--config", collection_config.string(), other.string()}) == 0 && last_group_options.collection == 7);
    assert(cli({"plan", "--config", collection_config.string(), other.string(), "-g", "0"}) == 0 && last_group_options.collection == 0);
    assert(cli({"fill", "--config", config.string(), other.string(), "--meta-group", "7"}) != 0);
    auto const [status_help_code, status_help] = capture({"status", "--config", config.string(), "--help"});
    assert(status_help_code == 0 && status_help.find("--watch") != std::string::npos && status_help.find("--inspect") != std::string::npos);
    assert(status_help.find("--construction") == std::string::npos);
    assert(cli({"status", "--config", config.string(), other.string(), "--watch", "--inspect", "--json"}) == 0);
    assert(last_group_options.command == "status" && last_group_options.replot_status && last_group_options.plan_only &&
        last_group_options.status_watch && last_group_options.status_inspect && last_group_options.json &&
        last_group_options.target == other && !last_group_options.automatic_compute && !last_group_options.farming_profile);
    assert(cli({"plan", "--config", config.string(), "--status", other.string(), "--watch", "--inspect"}) == 0);
    assert(last_group_options.replot_status && last_group_options.status_watch && last_group_options.status_inspect);
    put(config, "[status]\nwatch=true\ninspect=true\n");
    assert(cli({"status", "--config", config.string(), "--no-watch", "--no-inspect"}) == 0);
    assert(last_group_options.replot_status && !last_group_options.status_watch && !last_group_options.status_inspect && last_group_options.target.empty());
    put(config, "");
    assert(cli({"status", "--config", config.string(), "--manifest", "--help"}) == 0);
    assert(last_group_options.manifest.filename() == "--help");
    assert(cli({"status", "--config", config.string(), "--", "--help"}) == 0);
    assert(last_group_options.target.filename() == "--help");
    auto const status_plan = dir / "status.plan", status_manifest = dir / "status.manifest";
    put(status_plan, "ordinary-group-farming-preview-v5\n");
    put(status_manifest, "ordinary-group-farming-v11\n");
    put(config, "[defaults]\nresume=true\nallow-missing=true\n[fill]\nreplot=true\n"
                "discover-farm=true\nreplot-delete-ahead=off\nexclude-destination=protected\nplan-only=true\n");
    for (auto const* selector : {"--from-plan", "-F", "--"}) {
        assert(cli({"fill", "--config", config.string(), selector, status_plan.string()}) == 0);
        assert(last_group_options.from_plan == status_plan && last_group_options.plan_only);
        assert(!last_group_options.replot && !last_group_options.resume_set && !last_group_options.allow_missing);
        assert(!last_group_options.discover_farm && last_group_options.replot_delete_ahead_bytes == 0);
        assert(last_group_options.excluded_destinations == std::vector{previous_directory / "protected"});
    }
    assert(cli({"fill", "--config", config.string(), "--from-plan", status_plan.string(), "--resume"}) != 0);
    assert(cli({"fill", "--config", config.string(), "--from-plan", status_plan.string(), "--replot"}) != 0);
    put(config, "[fill]\nresume=false\nreplot=false\n");
    assert(cli({"fill", "--config", config.string(), status_plan.string()}) == 0);
    assert(last_group_options.replot_disabled && last_group_options.resume_set && !last_group_options.resume);
    auto const review = dir / "migration.plan";
    put(review, "ordinary-group-replot-review-v7\n");
    put(config, "[defaults]\nreplot=false\nresume=false\n[fill]\nresume=true\nreplot=true\n"
                "replot-objective=continuity\nreplot-inventory=old.json\nreplot-source-root=old\n"
                "replot-verification=strict\nreplot-confirmation=file\nreplot-max-source-bytes=1G\n");
    for (auto const* option : {"--from-plan", "--"}) {
        assert(cli({"fill", "--config", config.string(), option, review.string()}) == 0);
        assert(last_group_options.from_plan == review && !last_group_options.replot && !last_group_options.replot_disabled);
        assert(!last_group_options.resume_set && last_group_options.replot_delete_ahead_bytes == 0);
        assert(last_group_options.replot_inventory == previous_directory / "old.json");
        assert(last_group_options.replot_source_roots == std::vector{previous_directory / "old"});
        assert(last_group_options.replot_max_source_bytes && last_group_options.replot_verification == "strict");
        assert(last_group_options.replot_confirmation == "file");
    }
    for (auto const* option : {"--resume", "-r"}) {
        assert(cli({"fill", "--config", config.string(), option, other.string()}) == 0);
        assert(!last_group_options.replot && last_group_options.resume && last_group_options.deferred_reader_selection);
        assert(last_group_options.replot_delete_ahead_bytes == 0 && last_group_options.replot_confirmation == "file");
        assert(last_group_options.replot_inventory == previous_directory / "old.json");
    }
    assert(cli({"resume", "--config", config.string(), "--policy-only", other.string()}) == 0);
    assert(last_group_options.replot_delete_ahead_bytes == 0 && last_group_options.replot_confirmation == "file");
    assert(last_group_options.replot_inventory == previous_directory / "old.json" && last_group_options.replot_max_source_bytes == 1ull << 30);
    put(config, "[defaults]\nreplot=true\ndiscover-farm=true\nfarm-config=absent\nexclude-destination=protected\n"
                "[plan]\nsave-profile=unused.json\nupgrade-job=true\n[fill]\nupdate=true\n");
    for (auto const* operation : {"plan", "fill"}) {
        assert(cli({operation, "--config", config.string(), other.string(), "--repair-damaged", "affected.gplot"}) == 0);
        assert(last_group_options.repair_only && last_group_options.repair_damaged == previous_directory / "affected.gplot");
        assert(!last_group_options.replot && !last_group_options.update && !last_group_options.upgrade_job);
        assert(last_group_options.save_profile.empty() && last_group_options.farm_configs.empty() && !last_group_options.discover_farm);
        assert(last_group_options.excluded_destinations == std::vector{previous_directory / "protected"});
        assert(cli({operation, "--config", config.string(), "--extend", other.string(), third.string()}) == 0);
        assert(last_group_options.extend && last_group_options.resume && !last_group_options.replot && !last_group_options.update);
        assert(cli({operation, "--config", config.string(), "--update", other.string()}) == 0);
        assert(last_group_options.update && last_group_options.resume && !last_group_options.replot);
    }
    assert(cli({"fill", "--config", config.string(), "--cancel-update", other.string()}) == 0);
    assert(last_group_options.cancel_update && !last_group_options.update && !last_group_options.replot);
    assert(cli({"fill", "--config", config.string(), "--relocate", other.string(), third.string()}) == 0);
    assert(last_group_options.relocations.size() == 1 && !last_group_options.update && !last_group_options.replot);
    assert(cli({"fill", "--config", config.string(), "--repair-damaged", "affected.gplot", "--update", other.string()}) != 0);
    for (auto const* selector : {"from-plan", "-F"}) {
        std::ostringstream review_config;
        review_config << "[defaults]\nresume=true\nreplot=true\ndiscover-farm=true\nfarm-config=absent\n[fill]\n"
                      << selector << '=' << std::quoted(review.string()) << '\n';
        put(config, review_config.str());
        assert(cli({"fill", "--config", config.string()}) == 0);
        assert(last_group_options.from_plan == review && !last_group_options.replot && !last_group_options.resume_set);
        assert(!last_group_options.discover_farm && last_group_options.farm_configs.empty());
    }
    put(config, "[fill]\nreplot=true\n");
    auto const inventory = dir / "regular farm inventory";
    put(inventory, "{}\n");
    assert(cli({"fill", "--config", config.string(), inventory.string()}) == 0);
    assert(last_group_options.replot && last_group_options.replot_inventory == inventory && last_group_options.from_plan.empty());
    put(config, "[defaults]\nwatch=true\ninspect=true\nlive=true\ntimeout-ms=180000\n"
                "max-host-ram=min\ndiscover-farm=false\ntemp-dir=missing\n[status]\ntimeout-ms=270000\n");
    assert(cli({"status", "--config", config.string(), "-M", "512M", status_plan.string()}) == 0);
    assert(last_group_options.status_watch && last_group_options.status_inspect &&
        last_group_options.status_live && last_group_options.status_timeout_ms == 270000);
    assert(cli({"plan", "--config", config.string(), "-M", "512M", "-F", status_plan.string(),
                "-t", other.string(), "--temp-dir", third.string()}) == 0);
    assert(last_group_options.max_ram == (512ull << 20) && !last_group_options.status_watch &&
        !last_group_options.status_inspect && !last_group_options.status_live && !last_group_options.discover_farm &&
        (last_group_options.temporary == std::vector{other, third}));
    assert(cli({"plan", "--config", config.string(), "-M", "512M", "-F", status_plan.string(), "--watch"}) != 0);
    put(config, "[defaults]\nmax-host-ram=min\n[plan]\nmax-host-ram=256M\n");
    assert(cli({"plan", "--config", config.string(), other.string()}) == 0);
    assert(last_group_options.max_ram == (256ull << 20));
    put(config, "");
    assert(cli({"status", "--config", config.string(), status_plan.string()}) == 0);
    assert(last_group_options.from_plan == status_plan && last_group_options.manifest.empty());
    assert(cli({"status", "--config", config.string(), status_manifest.string()}) == 0);
    assert(last_group_options.from_plan.empty() && last_group_options.manifest == status_manifest);
#ifndef _WIN32
    auto const linked_status = dir / "linked-status.plan";
    std::filesystem::create_symlink(status_plan, linked_status);
    assert(cli({"status", "--config", config.string(), linked_status.string()}) != 0);
    auto const ancestor = dir / "status-link";
    std::filesystem::create_directory_symlink(dir / "physical" / "child", ancestor);
    put(dir / "physical" / "status.plan", "ordinary-group-farming-preview-v5\n");
    assert(cli({"status", "--config", config.string(), (ancestor / ".." / "status.plan").string()}) != 0);
    std::filesystem::remove(linked_status);
#endif
    assert(cli({"status", "--config", config.string(), other.string(), third.string()}) != 0);
    assert(cli({"status", "--config", config.string(), "--discover-drives", other.string()}) != 0);
    assert(cli({"status", "--config", config.string(), other.string(), "--web"}) == 0 && last_group_options.status_web);
    assert(cli({"status", "--web", "--json", other.string()}) != 0);
    assert(cli({"status", "--web", "--tui", other.string()}) != 0);
    assert(cli({"status", other.string(), "--web-dir", dir.string()}) == 0 && last_group_options.status_web &&
        last_group_options.status_web_directory == dir);
    assert(cli({"status", other.string(), "--web-dir", dir.string(), "--no-web"}) == 0 &&
        !last_group_options.status_web && last_group_options.status_web_directory.empty());
    assert(cli({"status", other.string(), "--web-dir", ""}) != 0);
    assert(cli({"fill", other.string(), "--web-dir", dir.string()}) != 0);
    assert(cli({"fill", "--web", other.string()}) != 0);
    std::string status_scope_error;
    int const status_scope_code = capture({"status", "--config", config.string(), "--paths-from", "missing-path-list"}, &status_scope_error).first;
    assert(status_scope_code != 0 && status_scope_error.find("farm status accepts a job selector") != std::string::npos);
    assert(cli({"status", "--config", config.string(), other.string(), "--live", "--timeout-ms", "1500", "--compute", "off"}) == 0);
    assert(last_group_options.status_live && last_group_options.status_timeout_ms == 1500 && last_group_options.compute_mode == "off");
    assert(cli({"status", "--config", config.string(), other.string(), "--live", "--no-live"}) == 0 && !last_group_options.status_live);
    assert(cli({"status", "--config", config.string(), other.string(), "--live", "--timeout-ms", "180000"}) == 0 &&
        last_group_options.status_timeout_ms == 180000);
    for (auto const* timeout : {"0", "99", "3600001"})
        assert(cli({"status", "--config", config.string(), other.string(), "--live", "--timeout-ms", timeout}) != 0);
    assert(cli({"status", "--config", config.string(), other.string(), "--timeout-ms", "1500"}) != 0);
    assert(cli({"plan", "--config", config.string(), other.string(), "--live"}) != 0);
    assert(cli({"plan", "--config", config.string(), other.string(), "--watch"}) != 0);
    for (auto const* action : {"pause", "drain", "resume", "retire"})
    {
        auto const [action_help_code, action_help] = capture({action, "--config", config.string(), "--help"});
        assert(action_help_code == 0 && action_help.find("--destination") != std::string::npos && action_help.find("--construction") == std::string::npos);
        assert(action_help.find("--policy-only") != std::string::npos && action_help.find("Without --destination") != std::string::npos);
        bool const accepts_review = std::string_view(action) != "retire";
        assert((action_help.find("-F, --from-plan REVIEW") != std::string::npos) == accepts_review);
        assert(action_help.find("--max-host-ram") != std::string::npos);
        for (auto const* option : {"-F", "--from-plan", "--"}) {
            std::string reason;
            assert(capture({action, "--config", config.string(), option, status_plan.string()}, &reason).first != 0);
            assert(reason.find("job destination") != reason.npos && reason.find("plan preview") != reason.npos);
            assert((capture({action, "--config", config.string(), option, review.string()}, &reason).first == 0) == accepts_review);
            if (accepts_review) assert(last_group_options.from_plan == review && last_group_options.farm_action == action);
            else assert(reason.find("pause with --destination DIR") != reason.npos);
        }
        bool const starts_work = std::string_view(action) == "resume" || std::string_view(action) == "retire";
        assert((action_help.find("will not be valid on Chia mainnet") != std::string::npos) == starts_work);
        assert((action_help.find("permanently delete old plots") != std::string::npos) == (std::string_view(action) == "resume"));
        assert(cli({action, "--config", config.string(), other.string(), "--destination", other.string(), "--destination", third.string()}) == 0);
        assert(last_group_options.farm_action == action && last_group_options.target == other &&
            last_group_options.directory_farm && last_group_options.resume && !last_group_options.resume_set &&
            !last_group_options.plan_only && !last_group_options.replot_status &&
            !last_group_options.automatic_compute && !last_group_options.farming_profile);
        assert((last_group_options.action_destinations == std::vector{other, third}));
        assert(cli({action, "--config", config.string(), "--manifest", status_manifest.string()}) == 0);
        assert(last_group_options.action_destinations.empty() && last_group_options.manifest == status_manifest);
        assert(cli({action, "--config", config.string(), other.string(), "--policy-only"}) == 0 && last_group_options.policy_only);
        assert(cli({action, "--config", config.string(), other.string(), "--policy-only", "--no-policy-only"}) == 0 && !last_group_options.policy_only);
        assert(cli({action, "--config", config.string()}) == 0 && last_group_options.target.empty());
        assert(cli({action, "--config", config.string(), other.string(), third.string()}) != 0);
        assert(cli({action, "--config", config.string(), other.string(), "--status"}) != 0);
        assert(cli({action, "--config", config.string(), "--paths-from", "missing-path-list"}) != 0);
    }
    assert(cli({"pause", "--config", config.string(), "--manifest", "--help", "--destination", "--config", "--destination", "@literal"}) == 0);
    assert(last_group_options.manifest.filename() == "--help" && last_group_options.action_destinations.front().filename() == "--config" &&
        last_group_options.action_destinations.back().filename() == "@literal");
    assert(cli({"plan", "--config", config.string(), other.string(), "--destination", third.string()}) != 0);
    assert(cli({"fill", "--config", config.string(), other.string(), "--policy-only"}) != 0);
    for (auto const* name : {"memory", "eligible-groups", "deadline", "cpu-cores", "lookup-workers", "capacity", "memory,eligible-groups"})
    {
        assert(cli({"plan", "--config", config.string(), other.string(), "--alternative", name}) == 0);
        assert(last_group_options.farming_alternative == name && !last_group_options.upgrade_job);
    }
    assert(cli({"plan", "--config", config.string(), "--manifest", status_manifest.string(), "--alternative", "memory"}) == 0);
    assert(last_group_options.manifest == status_manifest && last_group_options.farming_alternative == "memory");
    for (auto const* value : {"", "unknown", "memory,memory", "memory,", ",memory", "memory,,deadline", "capacity,memory"})
        assert(cli({"plan", "--config", config.string(), other.string(), "--alternative", value}) != 0);
    for (auto const* mode : {"fill", "grow", "status", "pause", "resume"})
    {
        assert(cli({mode, "--config", config.string(), other.string(), "--alternative", "memory"}) != 0);
        assert(cli({mode, "--config", config.string(), other.string(), "--upgrade-job"}) != 0);
    }
    assert(cli({"plan", "--config", config.string(), "--alternative", "memory"}) != 0);
    assert(cli({"plan", "--config", config.string(), status_plan.string(), "--alternative", "memory"}) != 0);
    assert(cli({"plan", "--config", config.string(), "--from-plan", status_plan.string(), "--upgrade-job"}) != 0);
    assert(cli({"plan", "--config", config.string(), "--manifest", status_manifest.string(), "--upgrade-job"}) == 0);
    assert(last_group_options.upgrade_job && !last_group_options.update && last_group_options.farming_alternative.empty());
    assert(cli({"plan", "--config", config.string(), other.string(), "--upgrade-job", "--alternative", "memory"}) != 0);
    for (auto const* scope : {"--metadata-only", "--inventory", "--assess-jobs", "--calibrate", "--status"})
        assert(cli({"plan", "--config", config.string(), other.string(), "--alternative", "memory", scope}) != 0);
    put(config, "[plan]\nalternative=\"memory\"\nupgrade-job=false\n");
    assert(cli({"plan", "--config", config.string(), other.string(), "--alternative", "capacity"}) == 0);
    assert(last_group_options.farming_alternative == "capacity" && !last_group_options.upgrade_job);
    put(config, "[pause]\npolicy-only=true\n[drain]\npolicy-only=true\n[resume]\npolicy-only=true\n[retire]\npolicy-only=true\n");
    for (auto const* action : {"pause", "drain", "resume", "retire"}) {
        assert(cli({action, "--config", config.string(), other.string()}) == 0 && last_group_options.policy_only);
        assert(cli({action, "--config", config.string(), other.string(), "--no-policy-only"}) == 0 && !last_group_options.policy_only);
    }
    put(config, "[fill]\nplan-only=true\njson=true\nmax-host-ram=\"512M\"\n");
    assert(cli({"fill", "--config", config.string(), "-D", other.string()}) != 0);
    assert(cli({"fill", dir.string(), "--config", config.string(), "--no-plan-only", "--no-json"}) == 0);
    assert(!last_group_options.plan_only && !last_group_options.json);
    auto const forwarded = dir / "forwarded harvester.log", second = other / "reader.log";
    assert(cli({"fill", dir.string(), "--config", config.string(), "--no-plan-only",
        "--harvester-log", dir.string(), forwarded.string(), "--harvester-log", other.string(), second.string()}) == 0);
    assert(last_group_options.harvester_logs == (decltype(last_group_options.harvester_logs){{dir, forwarded}, {other, second}}) &&
        !last_group_options.farming_profile);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--harvester-log", dir.string(), forwarded.string()}) == 0);
    assert(last_group_options.plan_only && last_group_options.harvester_logs.size() == 1);
    assert(cli({"fill", dir.string(), "--config", config.string(), "--plan-only", "--harvester", "local",
        "--harvester-log", dir.string(), forwarded.string()}) == 0);
    assert(last_group_options.plan_only && last_group_options.farming_detect_local && last_group_options.harvester_logs.size() == 1);
    assert(cli({"fill", dir.string(), "--config", config.string(), "--harvester", "off", "--plan-only"}) == 0);
    assert(last_group_options.farming_observation_off && !last_group_options.farming_detect_local && last_group_options.farming_profile_path.empty());
    auto const argfile = dir / "group.args";
    put(argfile, "--group-members 3\n--max-host-ram 768M\n");
    assert(cli({"plan", dir.string(), "--config", config.string(), "@" + argfile.string()}) == 0);
    assert(last_group_options.plan_only && last_group_options.group_members == 3 && last_group_options.max_ram == 768ull * 1024 * 1024);
    auto const before_argfile_error = group_calls;
    for (auto const& unreadable : {dir / "missing.args", dir}) {
        assert(cli({"fill", dir.string(), "--config", config.string(), "--no-plan-only",
                    "@" + argfile.string(), "@" + unreadable.string()}) == 1);
    }
    assert(group_calls == before_argfile_error);
    put(argfile, "");
    assert(cli({"plan", dir.string(), "--config", config.string(), "@" + argfile.string()}) == 0);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "all"}) == 0);
    assert(last_group_options.devices == "all" && last_group_options.backend == "cpu" &&
        last_group_options.compute_requested_backend == "auto" && last_group_options.gpu_device_id() < 0);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--device", "2", "--devices", "all"}) == 0);
    assert(!last_group_options.device_set && last_group_options.gpu_device_id() < 0);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "gpu", "--compute", "off"}) != 0);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "gpu", "--compute-local", "off"}) == 0);
    assert(last_group_options.backend == "gpu" && !last_group_options.device_set);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "gpu0", "--compute-local", "off"}) != 0);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "gpu0"}) == 0);
    assert(last_group_options.backend == "gpu" && last_group_options.gpu_device_id() == 0);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "cpu,cpu"}) == 0);
    assert(last_group_options.backend == "cpu");
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "all", "--backend", "gpu", "--device", "2"}) == 0);
    assert(last_group_options.devices.empty() && last_group_options.backend == "gpu" && last_group_options.device == 2);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "cpu:tiny"}) != 0);
    assert(cli({"plan", dir.string(), "--config", config.string(), "--devices", "gpu2:tiny,gpu2:plain"}) != 0);
    int const before_missing_value = group_calls;
    for (auto const* option : {"-d", "-M", "-j", "-t", "--paths-from", "--paths0-from", "--manifest", "--relocate", "--discover-drives", "--leave-free", "--destination"})
        assert(cli({"plan", dir.string(), "--config", config.string(), option}) != 0);
    assert(group_calls == before_missing_value);
    put(config, "[compute.join]\noffer-ram=\"1000000000\"\n");
    assert(cli({"compute", "join", "--config", config.string(), "--offer-ram", "2000000000"}) == 0);
    assert((last_compute == std::vector<std::string>{"join", "--offer-ram", "1000000000", "--offer-ram", "2000000000"}));
    put(config, "[compute.join]\ntier=pool\n");
    assert(cli({"compute", "join", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"join", "--tier", "pool"}));
    put(config, "[bench]\ntier=pool\n");
    assert(cli({"bench", "--config", config.string()}) == 1);
    put(config, "[compute.join]\ntier=pinned\n");
#ifdef XCHPLOT2_NATIVE_CUDA
    assert(cli({"compute", "join", "--config", config.string()}) == 1);
#else
    assert(cli({"compute", "join", "--config", config.string()}) == 0);
#endif
    put(config, "[compute.join]\nbackground=true\n");
    assert(cli({"compute", "join", "--config", config.string(), "--no-background"}) == 0);
    assert((last_compute == std::vector<std::string>{"join", "--background", "--no-background"}));
    put(config, "pool=0000aaaa\n[defaults]\npool=1111aaaa\n[compute]\npool=aaaabbbb\n"
                "[compute.plotting]\npool=2222cccc\n[compute.plotting.remove-pool]\npool=bbbbcccc\n");
    assert(cli({"compute", "plotting", "remove-pool", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"plotting", "remove-pool", "--pool", "bbbbcccc"}));
    put(argfile, "--pool dddd0000");
    assert(cli({"compute", "plotting", "remove-pool", "@" + argfile.string(), "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"plotting", "remove-pool", "--pool", "dddd0000"}));
    put(config, "broker=[::1]:18444\n");
    assert(cli({"compute", "join", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"join", "--broker", "[::1]:18444"}));
    assert(cli({"compute", "join", "--tui", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"join", "--tui"}));
    put(config, "[compute.plotting.add-pool]\nno-tui=false\n");
    assert(cli({"compute", "plotting", "add-pool", "--broker", "127.0.0.1:18444", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"plotting", "add-pool", "--broker", "127.0.0.1:18444"}));
    put(config, "[compute]\npool=aaaabbbb\n");
    for (auto command : {"configure", "status"}) {
        assert(cli({"compute", command, "--broker", "127.0.0.1:18444", "--config", config.string()}) == 0);
        assert((last_compute == std::vector<std::string>{command, "--pool", "aaaabbbb", "--broker", "127.0.0.1:18444"}));
    }
    put(config, "[compute.plotting.add-pool]\njoin-policy=\"approve\"\n");
    assert(cli({"compute", "plotting", "add-pool", "abcd", "--config", config.string(), "--join-policy", "open"}) == 0);
    assert((last_compute == std::vector<std::string>{"plotting", "add-pool", "abcd", "--join-policy", "approve", "--join-policy", "open"}));
    put(config, "[compute.join]\ndirectory=C:\\pools\\node[1]\ninvitation=\"My pool #1\"\n");
    assert(cli({"compute", "join", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"join", "--directory", "C:\\pools\\node[1]", "--invitation", "My pool #1"}));
    put(config, "[defaults]\nquiet=true\n[compute.worker]\nrole=\"broker\"\n[fiil]\nplan-only=true\n");
    assert(cli({"compute", "worker", "--directory", dir.string(), "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"worker", "--directory", dir.string()}));
    put(config, "");
    for (auto const* command : {"members", "revoke", "renew-request", "renew-sign", "renew-import",
                               "policy-export", "policy-import", "status", "pause", "drain", "resume", "service"}) {
        assert(cli({"compute", command, "--config", config.string(), "--help"}) == 0);
        assert((last_compute == std::vector<std::string>{command, "--help"}));
    }
    auto const group_dir = dir / "groups";
    auto const group_job = dir / "group-job.tsv";
    std::vector<std::string> group_args = {"plot", "--config", config.string(), "-k", "18", "-n", "2",
        "-f", std::string(96, 'a'), "--pool-ph", std::string(64, 'b'), "-o", group_dir.string(),
        "--group-members", "3", "-d", "cpu", "-M", "512M", "-j", "2", "-t", dir.string(),
        "--manifest", group_job.string(), "--quiet"};
    put(config, "[defaults]\ngroup-members=auto\ntemp-dir=obsolete\npool-pk=" + std::string(96, 'c') + "\n");
    auto const [group_code, group_paths] = capture(group_args);
    put(config, "");
    assert(group_code == 0 && std::count(group_paths.begin(), group_paths.end(), '\n') == 2);
    assert(last_entries.size() == 2 && last_entries.front().group_members == 3 && last_entries.front().grouped);
    assert(last_group_options.workers == 2 && last_group_options.max_ram == 512ull * 1024 * 1024);
    assert(last_group_options.temporary == std::vector<std::filesystem::path>{dir});
    auto const group_entries = last_entries;
    int const prior_derivations = keygen_calls;
    group_args.emplace_back("--resume");
    assert(capture(group_args).first == 0 && last_entries == group_entries && keygen_calls == prior_derivations);
    auto gpu_resume = group_args;
    auto pci_resume = gpu_resume;
    pci_resume.insert(pci_resume.end(), {"--devices", "pci:0000:2a:00.0:tiny"});
    assert(capture(pci_resume).first == 0 && last_group_options.device_pci == "pci:0000:2a:00.0" &&
        last_group_options.tier == "tiny" && last_entries == group_entries);
    gpu_resume.insert(gpu_resume.end(), {"--devices", "gpu1"});
    assert(capture(gpu_resume).first == 0 && last_group_options.gpu_device_id() == 1 && last_entries == group_entries);
    // Match fill's selector order through grouped conversion and the printed retry.
    put(config, "[defaults]\nbackend=gpu\ndevice=2\n");
    assert(capture(group_args).first == 0 && last_group_options.backend == "cpu" && last_group_options.devices == "cpu");
    assert(capture(pci_resume).first == 0 && last_group_options.device_pci == "pci:0000:2a:00.0" &&
        last_group_options.tier == "tiny");
    std::vector<std::string> selected{"batch", group_job.string(), "--config", config.string(), "--devices", "cpu"};
    auto limited = selected;
    limited.insert(limited.end(), {"--batch-members", "1", "--max-host-ram", "512M"});
    group_index_failure.emplace("intermediate index limit", false, 3);
    assert(capture(limited, &recovery).first == 2);
    assert(recovery.find("batch --resume") != recovery.npos && recovery.find("--max-host-ram 536870912") != recovery.npos);
    assert(recovery.find("--batch-members 3") != recovery.npos &&
           recovery.find("--batch-members") == recovery.rfind("--batch-members"));
    group_index_failure.emplace("final index limit", true, 0);
    assert(capture(limited, &recovery).first == 2 && recovery.find("batch --resume") == recovery.npos &&
           recovery.find("different group size") != recovery.npos && recovery.find(group_job.string()) != recovery.npos);
    group_index_failure.reset();
    throw_remaining = true; write_limit = 0;
    assert(capture(selected, &recovery).first == 2 && last_group_options.backend == "cpu");
    auto const cpu_selection = recovery.find("--devices 'cpu'");
    assert(cpu_selection != recovery.npos && recovery.find("--backend 'gpu'") < cpu_selection &&
           recovery.find("--device '2'") < cpu_selection);
    throw_remaining = false; write_limit = std::numeric_limits<std::size_t>::max();
    selected.insert(selected.end(), {"--resume", "--backend", "gpu", "--device", "1"});
    assert(capture(selected).first == 0 && last_group_options.devices.empty() &&
           last_group_options.backend == "gpu" && last_group_options.gpu_device_id() == 1);
    put(config, "");
    auto group_progress = group_args;
    group_progress.emplace_back("--progress");
    assert(capture(group_progress).first == 0);
    assert(last_options.progress && last_group_options.progress && !last_group_options.verbose);
    group_progress.insert(group_progress.end(), {"--no-quiet", "-v", "--no-progress"});
    assert(capture(group_progress).first == 0);
    assert(last_options.verbose && last_group_options.verbose && !last_group_options.progress);
    assert(capture({"batch", group_job.string(), "-r", "-d", "cpu", "-M", "256M", "-j", "3", "-t", dir.string(),
                    "--config", config.string()}).first == 0);
    assert(last_entries == group_entries);
    assert(last_group_options.command == "batch");
    assert(last_group_options.workers == 3 && last_group_options.max_ram == 256ull * 1024 * 1024);
    assert(last_group_options.temporary == std::vector<std::filesystem::path>{dir});
    put(config, "[defaults]\ntui-layout=explorer\ntui-theme=mint\n[batch]\ntui-theme=amber\n");
    assert(capture({"batch", group_job.string(), "--resume", "--devices", "cpu", "--config", config.string()}).first == 0);
    using group_grow::DashboardAppearance;
    using group_grow::DashboardLayout;
    using group_grow::DashboardTheme;
    assert((last_options.appearance.apply() == DashboardAppearance{DashboardLayout::explorer, DashboardTheme::amber}));
    assert(last_group_options.appearance.apply() == last_options.appearance.apply() &&
        last_options.tui != group_grow::DashboardStart::open && last_group_options.tui == last_options.tui);
    auto styled_plot = group_progress;
    styled_plot.insert(styled_plot.end(), {"--tui-layout", "instrument", "--tui-theme", "terminal"});
    assert(capture(styled_plot).first == 0);
    assert((last_group_options.appearance.apply() == DashboardAppearance{DashboardLayout::instrument, DashboardTheme::terminal}));
    assert(cli({"status", dir.string(), "--tui-theme", "auto", "--config", config.string()}) == 0);
    assert((last_group_options.appearance.apply() == DashboardAppearance{DashboardLayout::explorer, DashboardTheme::automatic}));
    for (std::vector<std::string> route : {std::vector<std::string>{"join"}, {"discover"}, {"status"}, {"plotting", "add-pool"}, {"plotting", "remove-pool"}}) {
        auto command = route;
        command.insert(command.begin(), "compute"); command.insert(command.end(), {"--config", config.string()});
        assert(cli(command) == 0);
        route.insert(route.end(), {"--tui-layout", "explorer", "--tui-theme", "mint"});
        assert(last_compute == route);
    }
    put(config, "[defaults]\ntui=true\n[compute.status]\ntui-theme=light\n");
    assert(cli({"compute", "status", "--no-tui", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"status", "--tui", "--tui-theme", "light", "--no-tui"}));
    assert(cli({"compute", "pause", "--config", config.string()}) == 0 && last_compute == std::vector<std::string>{"pause"});
    put(config, "[compute.status]\nbroker=auto\n");
    assert(cli({"compute", "status", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"status", "--broker", "auto"}));
    assert(cli({"compute", "status", "--tui", "--worker", "127.0.0.1:18445", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"status", "--tui", "--worker", "127.0.0.1:18445"}));
    put(config, "[compute]\nbroker=auto\n");
    for (auto name : {"pause", "drain", "resume", "approve", "deny"}) {
        assert(cli({"compute", name, "--config", config.string()}) == 0);
        assert(last_compute == std::vector<std::string>{name});
    }
    assert(cli({"compute", "status", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"status", "--broker", "auto"}));
    put(config, "[compute.pause]\nbroker=auto\n");
    assert(cli({"compute", "pause", "--config", config.string()}) != 0);
    put(config, "[compute]\npool=aaaabbbb\nworker=127.0.0.1:18445\n");
    assert(cli({"compute", "status", "--broker", "auto", "--tui", "--config", config.string()}) == 0);
    assert((last_compute == std::vector<std::string>{"status", "--pool", "aaaabbbb", "--broker", "auto", "--tui"}));
    for (auto name : {"status", "pause", "drain", "resume"}) {
        assert(cli({"compute", name, "--worker", "[::1]:18445", "--worker", "127.0.0.1:18446",
            "--broker", "127.0.0.1:18444", "--config", config.string()}) == 0);
        assert((last_compute == std::vector<std::string>{name, "--pool", "aaaabbbb", "--worker", "[::1]:18445",
            "--worker", "127.0.0.1:18446", "--broker", "127.0.0.1:18444"}));
    }
    put(config, "");
    for (auto const* command : {"plot", "batch", "plan", "fill", "grow", "status"}) {
        std::string errors;
        auto result = capture({command, "--tui-theme", "ultraviolet", "--config", config.string()}, &errors);
        assert(result.first != 0 && errors.find("--tui-theme requires") != errors.npos);
    }
    put(config, "[plan]\ntui-layout=cartography\n");
    assert(cli({"plan", dir.string(), "--config", config.string()}) != 0);
    put(config, "");
    group_args.insert(group_args.end(), {"--group-members", "4"});
    assert(capture(group_args).first != 0);
    auto const invalid_job = dir / "invalid-group.tsv";
    group_args.insert(group_args.end(), {"--group-members", "0", "--manifest", invalid_job.string()});
    assert(capture(group_args).first != 0 && !std::filesystem::exists(invalid_job));
#endif
    for (auto const& file : std::filesystem::recursive_directory_iterator(dir))
        assert(file.path().filename().string().find(".partial.") == std::string::npos);
    std::filesystem::remove_all(dir);
    std::cout << "CLI: config, manifests, durable resume, completed outputs, and literal test paths passed\n";
}
