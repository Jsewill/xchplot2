// xchplot2 command dispatch for the CMake and Cargo entry points.

#include "host/PlotParameters.hpp"
#include "host/PlotNames.hpp"
#ifdef XCHPLOT2_NATIVE_CUDA
#include "gpu/CudaDeviceList.hpp"
#else
#include "gpu/GpuDeviceList.hpp"
#endif
#include "config_options.hpp"
#include "device_options.hpp"
#include "runtime_options.hpp"
#include "verify_directory.hpp"
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
#include "host/ComputeDiscovery.hpp"
#include "host/ComputeWorker.hpp"
#endif
#include "bench_stats.hpp"
#include "doctor.hpp"
#include "size_options.hpp"
#include "host/ShellArgument.hpp"
#include "gpu/DeviceIds.hpp"   // device_label() — never print a raw device id
#include "host/GpuPlotter.hpp"
#include "host/TempFile.hpp"
#include "host/BatchPlotter.hpp"
#include "host/GroupFile.hpp"
#include "host/GroupFarmFile.hpp"
#include "host/GroupNativeIdentity.hpp"
#include "host/GroupScratchBudget.hpp"
#include "host/GroupDashboard.hpp"
#include "host/GroupDashboardJson.hpp"
#include "host/WindowsFile.hpp"
#include "group_commands.hpp"
#include "host/NumaTopology.hpp"  // available_numa_nodes() — one `devices` row per CPU node
#include "host/Cancel.hpp"
#ifdef XCHPLOT2_DESKTOP_COMMANDS
#include "browser_worker.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/HostMemory.hpp"
namespace pos2gpu { struct FillOwnerInfo; }
struct MarketLanOptions {
    char const *network, *interface_name, *pin, *name, *host;
    uint16_t port;
};
struct MarketLanEntry {
    char name[65], host[65], pin[65];
    uint16_t port;
};
// Shared with keygen-rs/src/desktop.rs. The desktop owns platform-specific
// resource checks, filenames and the persistent identity of mounted folders.
struct DesktopHost {
    bool (*cancelled)();
    uint64_t (*available)(char const*);
    bool (*host_path)(char const*, bool, char*, size_t);
    bool (*plot_name)(uint8_t const*, uint8_t, uint8_t, uint8_t, uint16_t, uint64_t, char*, size_t);
    bool (*check_resources)(char const*, char const*, char const*, char const*, char const*, uint8_t, uint8_t, uint16_t, uint32_t);
    bool (*directory_id)(char const*, char const*, char*, size_t);
    bool (*line_ready)();
    uint64_t (*file_bytes)(uint8_t, uint8_t, uint16_t);
    bool (*running_fill)(char const*, pos2gpu::FillOwnerInfo*);
    void* (*lan_start)(MarketLanOptions const*);
    size_t (*lan_read)(void*, MarketLanEntry*, size_t);
    void (*lan_stop)(void*);
    size_t (*shell_path)(char const*, char*, size_t);
    BrowserWorker* browser_worker;
    char const* (*version)();
};
extern "C" int xchplot2_desktop_command(int, char* const*, char const*, bool, DesktopHost const*);
#endif
#include "host/ConfigFile.hpp"
#include "host/Random.hpp"
#include "host/Json.hpp"
#include "BuildVersion.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "pos2_keygen.h" // Rust shim for plot_id + memo derivation

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <cctype>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#include <io.h>
#else
#include <unistd.h>  // isatty — progress defaults to on for interactive runs
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace {
using group_grow::DashboardStart;

void enable_progress_json(pos2gpu::BatchOptions& opts)
{
    opts.tui = DashboardStart::off;
    opts.progress = opts.progress_json = true;
    opts.display_progress = [](group_grow::DashboardFrame frame) {
        group_grow::dashboard_record(frame);
        return true;
    };
}

bool read_dashboard_option(group_grow::DashboardAppearanceOptions& options, int& index, int argc, char** argv)
{
    try {
        if (index + 1 >= argc) throw std::invalid_argument(std::string(argv[index]) + " requires a value");
        options.set(argv[index], argv[index + 1]); ++index;
        return true;
    } catch (std::invalid_argument const& error) { std::cerr << "Error: " << error.what() << '\n'; return false; }
}

bool read_runtime_option(int& index, int argc, char** argv)
{
    try {
        if (index + 1 >= argc) throw std::invalid_argument(std::string(argv[index]) + " requires a value");
        pos2gpu::set_plot_runtime_option(argv[index], argv[index + 1]); ++index;
        return true;
    } catch (std::exception const& error) { std::cerr << "Error: " << error.what() << '\n'; return false; }
}

int run_parity_test(std::filesystem::path const& path, std::FILE* log)
{
#ifdef _WIN32
    int saved_out = _dup(1), saved_err = _dup(2);
    if (saved_out < 0 || saved_err < 0) {
        if (saved_out >= 0) _close(saved_out);
        if (saved_err >= 0) _close(saved_err);
        return 127;
    }
    std::fflush(nullptr);
    bool const redirected = _dup2(_fileno(log), 1) == 0 && _dup2(_fileno(log), 2) == 0;
    // The CRT joins the arguments into a command line. Quote argv[0] so
    // tests can locate their executable even when its directory has spaces.
    auto const program = L"\"" + path.native() + L"\"";
    wchar_t const* args[] = {program.c_str(), nullptr};
    auto const rc = redirected ? _wspawnv(_P_WAIT, path.c_str(), args) : -1;
    _dup2(saved_out, 1); _dup2(saved_err, 2);
    _close(saved_out); _close(saved_err);
    return rc < 0 ? 127 : static_cast<int>(rc);
#else
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return 127;
    int rc = posix_spawn_file_actions_adddup2(&actions, fileno(log), STDOUT_FILENO);
    if (rc == 0) rc = posix_spawn_file_actions_adddup2(&actions, fileno(log), STDERR_FILENO);
    pid_t pid = 0;
    char* args[] = {const_cast<char*>(path.c_str()), nullptr};
    if (rc == 0) rc = posix_spawn(&pid, path.c_str(), &actions, nullptr, args, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0) return 127;
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return 127;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
}

// Keep decimal signs/leading whitespace accepted by strtol, but consume the
// entire argument and reject overflow before narrowing to the destination.
template<class T>
bool parse_integer_arg(std::string const& s, T& out, std::string const& name)
{
    char* end = nullptr;
    errno = 0;
    long long const value = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || end != s.c_str() + s.size() || errno == ERANGE ||
        value < std::numeric_limits<T>::min() || value > std::numeric_limits<T>::max()) {
        std::cerr << "Error: " << name << " expects an integer (got '" << s << "')\n";
        return false;
    }
    out = static_cast<T>(value);
    return true;
}

bool check_plot_parameters(int k, int strength)
{
    try { pos2gpu::validate_plot_parameters(k, strength); }
    catch (std::invalid_argument const& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return false;
    }
    return true;
}

pos2gpu::VerifyDevices resolve_verify_gpus(pos2gpu::BatchOptions& selection, std::vector<std::string>& activity_ids)
{
    pos2gpu::VerifyDevices devices;
    devices.allow_cpu = !selection.devices_specified || selection.cpu_selected();
    std::vector<pos2gpu::GpuDeviceInfo> available;
    try {
        available = pos2gpu::list_gpu_devices();
    } catch (std::exception const& error) {
        if (!devices.allow_cpu)
            throw pos2gpu::VerifyDeviceError(std::string("Cannot list GPUs: ") + error.what() +
                ". Run " + pos2gpu::shell_program() + " devices -v or use --devices cpu.");
        std::cerr << "[verify] WARNING: GPU discovery failed (" << error.what()
                  << "). Using the CPU for proof candidate search.\n";
        return devices;
    }
    auto unavailable = [&](std::string const& reason) {
        auto const message = reason + ". Run " + pos2gpu::shell_program() + " devices -v to select a visible gpuN or use --devices cpu.";
        if (!devices.allow_cpu) throw pos2gpu::VerifyDeviceError(message);
        std::cerr << "[verify] WARNING: " << message << '\n';
        return true;
    };
    std::erase_if(selection.device_ids, [&](int id) {
        return std::none_of(available.begin(), available.end(), [id](auto const& gpu) { return gpu.id == size_t(id); }) &&
            unavailable("GPU " + pos2gpu::device_label(id) + " is unavailable");
    });
    std::erase_if(selection.pci_device_tiers, [&](auto const& named) {
        // A visible PCI function can still have several indistinguishable partitions.
        try { (void)pos2gpu::gpu_at_pci(named.first, available, false); }
        catch (std::invalid_argument const& error) { return unavailable(error.what()); }
        return false;
    });
    if (!selection.devices_specified || selection.use_all_devices)
        for (auto const& gpu : available)
            if (gpu.auto_dispatchable) selection.device_ids.push_back(int(gpu.id));
    pos2gpu::bind_batch_pci_devices(selection, available);
    if (!devices.allow_cpu && selection.device_ids.empty())
        throw pos2gpu::VerifyDeviceError("No eligible GPU for proof verification. Run " + pos2gpu::shell_program() + " devices -v or use --devices cpu.");
    for (auto id : selection.device_ids)
        for (auto const& gpu : available) if (gpu.id == size_t(id))
#ifdef _WIN32
            activity_ids.push_back(gpu.activity_luid);
#else
            activity_ids.push_back(gpu.physical_identity);
#endif
    devices.gpu_ids = std::move(selection.device_ids);
    return devices;
}

// Tri-state --progress resolution: explicit --progress/--no-progress
// wins; otherwise default to on when stderr is a TTY (where the line
// rewrites in place) and off when redirected or under -q/--quiet.
// -1 = auto, 0 = forced off, 1 = forced on.
bool resolve_progress(int tri, bool quiet)
{
    if (tri >= 0) return tri != 0;
#ifdef _WIN32
    return !quiet && ::_isatty(::_fileno(stderr)) != 0;
#else
    return !quiet && ::isatty(::fileno(stderr)) != 0;
#endif
}

void print_commands(char const* prog, std::ostream& out = std::cerr)
{
    out << "Usage: " << pos2gpu::shell_program(prog) << " COMMAND [OPTIONS]\n\n"
        << pos2gpu::plot_format_warning
#ifdef XCHPLOT2_GROUP_COMMANDS
        << pos2gpu::replot_warning
#endif
        << "\nGet started\n"
#ifdef XCHPLOT2_DESKTOP_COMMANDS
        << "  practice          Make and verify a small test plot offline, without keys\n"
#endif
        << "  devices -v        List CPUs, GPUs and their device IDs\n"
        << "  bench             Measure GPU plotting speed. Use --devices cpu for CPU\n"
        << "  doctor [DIR]      Check hardware, storage and saved jobs\n"
#ifdef XCHPLOT2_GROUP_COMMANDS
        << "\nFill a farm\n"
        << "  plan DIR          Preview the drives and capacity without plotting\n"
        << "  fill DIR          Plot to available space. Add --tui to watch progress\n"
        << "  plan --replot DIR Preview replacement of PoS1 plots before any deletion\n"
        << "  status DIR        Inspect a saved job. Add --watch for live updates\n"
        << "  compute join      Lend this machine to a pool. See compute --help\n"
        << "  pause, drain, resume, retire    Control a running fill\n"
#endif
        << "\nPlot and check files\n"
        << "  plot              Create plots with a farmer public key and v2 Plot NFT\n"
        << "  batch FILE        Run a manifest. Use --resume to finish a saved job\n"
        << "  verify FILE       Check one plot, or use verify DIR --recursive\n"
#ifdef XCHPLOT2_GROUP_COMMANDS
        << "  grow FILE         Append members to a plot group\n"
#endif
#ifdef XCHPLOT2_DESKTOP_COMMANDS
        << "  phone             Connect a phone for practice or pool work\n"
        << "  market            Explore paid compute with test coins only\n"
#endif
        << "\nTools             completions, parity-check, test\n"
        << "Use COMMAND --help for options, --help-all for the full reference,\n"
        << "or --version to see the installed version.\n";
}

void print_usage(char const* program, std::ostream& out = std::cerr, std::string_view command = {})
{
    auto const prog = pos2gpu::shell_program(program);
    bool const all = command.empty();
    bool const grouped = command == "plot" || command == "batch";
    out << "Usage:\n";
    if (all) out
#ifdef XCHPLOT2_GROUP_COMMANDS
        << "  " << prog << " plan [OPTIONS] [--] [DIR...]\n"
        << "  " << prog << " fill [OPTIONS] [--] [DIR... | PLAN]\n"
        << "  " << prog << " fill --replot [OPTIONS] [DIR...]\n"
        << "  " << prog << " fill --resume [OPTIONS] [DIR...]\n"
        << "  " << prog << " status [DIR|PLAN|--manifest FILE] [--watch] [--inspect] [--live] [--tui | --web | --web-dir DIR]\n"
        << "  " << prog << " pause|drain|resume|retire [DIR|--manifest FILE] [--destination DIR]...\n"
        << "  " << prog << " grow FILE [--max-members N] [OPTIONS]\n"
        << "  " << prog << " compute COMMAND [OPTIONS]\n"
        << "    A new ordinary fill needs supplied or discovered destinations, or a saved plan.\n"
        << "    Previews write only requested plan or profile exports.\n"
        << pos2gpu::replot_warning
#endif
#ifdef XCHPLOT2_DESKTOP_COMMANDS
        << "  " << prog << " practice [--keep FILE.gplot]\n"
        << "  " << prog << " phone [--address IP] [--port PORT] [--broker IP:PORT] [--apk FILE]\n"
        << "  " << prog << " market [COMMAND] [OPTIONS]\n"
        << "    Experimental paid compute uses test coins only. Run market for guided setup,\n"
        << "    market demo to try it without a wallet or market find to browse pools.\n"
#endif
        << "    Use COMMAND --help for its options.\n"
        << pos2gpu::plot_format_warning
        << "  " << prog << " test <k> <group_id_hex> [strength] [plot_index] [collection] [verbose]\n"
        << "         [--raw] [-o|--out DIR] [-m|--memo HEX] [-N|--out-name NAME]\n"
        << "         [-G|--gpu-all] [-P|--profile]\n";
    if (all || command == "batch") out
        << "  " << prog << " batch <manifest.tsv> [-v|--verbose] [-q|--quiet]\n"
        << "         [-r|--resume] [--continue-on-error]\n"
        << "         [--progress|--no-progress] [-d|--devices <SPEC>]\n"
        << "    Manifest: one plot per non-empty/non-# line, whitespace-separated:\n"
        << "      k strength plot_index collection format group_id_hex memo_hex out_dir out_name\n"
        << "    The gplot-v2-grouped format adds a final member count.\n"
        << "    GPU workers can overlap plotting with writing the previous file.\n"
        << "    CPU workers and Tiny replay finish one file before starting the next.\n";
    if (all || command == "bench") out
        << "  " << prog << " bench [-k|--k K] [-s|--strength S] [-n|--num N] [-o|--out DIR] [-d|--devices SPEC]\n"
        << "         [--tier T] [--cpu] [--warmup W] [--keep]\n"
        << "         [--target-size TiB] [--compute-only] [--json] [-q|--quiet] [-v|--verbose]\n"
        << "         [--progress|--no-progress] [--no-keep] [--no-compute-only] [--no-json]\n"
        << "    Measure plotting throughput (TiB/hour, TiB/day, TiB/month) on\n"
        << "    synthetic unfarmable plots (default queue: 1 warmup + 10 measured\n"
        << "    plots/worker). Each .gplot file is removed after measurement.\n"
        << "    Add --keep to retain the plots in the output directory.\n";
    if (all || command == "plot") out
        << "  " << prog << " plot -f FARMER_KEY (-c POOL_ADDRESS | --pool-ph HEX)\n"
        << "         [-k K] [-n N] [-s S] [-o DIR] [-i N] [-g N] [-S HEX] [-v] [-q]\n"
        << "         [-r|--resume] [--manifest FILE] [--continue-on-error]\n"
        << "         [--group-members N] [--construction auto|incremental|staged|merged|external]\n"
        << "         [--compute auto|off] [--compute-local on|off] [--compute-directory DIR]\n"
        << "    Create testnet11 plot groups with your farmer public key and a v2 Plot NFT.\n"
        << "    Selected plotting pools enable automatic shared compute.\n"
        << "    -f, --farmer-pk HEX             : 96 hex chars (48 B G1 public key).\n"
        << "    -p, --pool-pk HEX               : 96 hex chars. OG pool public key for legacy tests only.\n"
        << "        --pool-ph HEX               : v2 Plot NFT p2_singleton_puzzle_hash (64 hex digits, optional 0x).\n"
        << "    -c, --pool-contract-address ADR : v2 Plot NFT pool contract address, xch1... or txch1...\n"
        << "                                      Confirm current.version is 2 with chia plotnft inspect -i ID.\n"
        << "    -k, --k K                       : k size: " << pos2gpu::plot_format::farming_k
        << " for farming (default); other sizes for testing.\n"
        << "    -n, --num N                     : number of output files (default 1).\n"
        << "    --group-members N               : members per file, 1..65535 (default 1).\n"
#ifdef XCHPLOT2_GROUP_COMMANDS
        << "                                      For grouped construction with one member,\n"
        << "                                      add --construction auto.\n"
#endif
        << "    -s, --strength S                : v2 PoS strength (default 2).\n"
        << "    -o, --out DIR                   : output directory (default current directory).\n"
        << "    --manifest FILE                 : save/reuse this job manifest (default: unique\n"
        << "                                      xchplot2-job-*.tsv in the output directory).\n"
        << "    -i, --plot-index N              : member index (must be 0 for single-member groups).\n"
        << "    -g, --collection N              : index 0..255 (default 0). Separate group IDs can pass together.\n"
        << "    --collection-set NAME           : coordinate files on one drive across plot runs. Reuse the\n"
        << "                                      name for one shared group ID and consecutive free indices.\n"
        << "                                      Up to 256 files. --resume retries the last job in the set.\n"
        << "                                      Uses private job manifests. Omit --manifest and --seed.\n"
        << "    -S, --seed HEX                  : optional 64 hex chars of master-SK\n"
        << "                                      entropy. Per-plot seed = SHA256(seed || i).\n"
        << "                                      Reproducible across runs. Defaults to\n"
        << "                                      a fresh random seed per plot.\n";
    if (!all) out << pos2gpu::plot_format_warning;
    if (all || grouped) out
        << "    -v, --verbose                   : per-plot progress on stderr.\n"
        << "    -q, --quiet                     : suppress info-level stderr output\n"
        << "                                      (progress line, summaries, tier\n"
        << "                                      notes). Warnings/errors and the\n"
        << "                                      stdout path listing still print.\n"
        << "    --progress / --no-progress      : force the aggregate progress line\n"
        << "    --progress-json                : send framed progress records to stderr\n"
        << "                                      on/off. Default: on when stderr is\n"
        << "                                      a terminal (rewrites in place),\n"
        << "                                      off when redirected or with -q.\n"
        << "    -r, --resume, --skip-existing   : recover the saved plot job and skip files\n"
        << "                                      with matching identity, memo, and valid bounds.\n"
        << "    --continue-on-error             : log per-plot failures and keep going\n"
        << "                                      instead of aborting the batch.\n";
    out << "    -d, --devices SPEC              : multi-device. SPEC is a comma\n"
        << "                                      list mixing any of:\n"
        << "                                        all       — every GPU + every CPU node\n"
        << "                                        gpu       — every visible GPU\n"
        << "                                        cpu       — every CPU node\n"
        << "                                        gpu0,gpu2 — those GPUs\n"
        << "                                        pci:0000:01:00.0 — GPU at this PCI address\n"
        << "                                        cpu1      — that CPU (NUMA) node only\n"
        << "                                        0,1,3     — explicit GPU ids (== gpu0,..)\n"
        << "                                      e.g. gpu,cpu == all. This flag names\n"
        << "                                      DEVICES; --cpu-workers says how many\n"
        << "                                      plots run on each, so `cpu,cpu` is just\n"
        << "                                      `cpu` — repeats dedup, as `0,0` does.\n"
        << "                                      Any GPU selector accepts a `:tier`\n"
        << "                                      suffix to pin the streaming tier for\n"
        << "                                      that device. Streaming choices\n"
        << "                                      " << pos2gpu::gpu_tier_help(group_grow::streaming_tier_names) << ".\n"
        << "                                      Per-GPU override wins over gpu:<tier>\n"
        << "                                      wins over global --tier. Examples:\n"
        << "                                        gpu,2:tiny      all GPUs auto, 2 = tiny\n"
        << "                                        all,2:tiny      all GPUs + CPU; 2 = tiny\n"
        << "                                        gpu:tiny,2:plain    all tiny, 2 = plain\n"
        << "                                        gpu:tiny,2:auto     all tiny, 2 auto\n"
        << "                                      `cpu:<tier>` is rejected (no tier on\n"
        << "                                      CPU worker).\n"
        << "                                      Omitted = single device via default\n"
        << "                                      GPU selector (zero-config).\n"
        << "    CPU plotting is OPT-IN: ask for it with `--devices cpu` / `--devices all`\n"
        << "    (or --cpu, which adds it to whatever GPUs are already selected). CPU\n"
        << "    plots run alongside the GPUs, niced below them, and on a multi-socket\n"
        << "    host each worker is pinned to its own NUMA node.\n"
        << "    --cpu                           : add CPU workers to the current selection\n"
        << "                                      (every node), without naming --devices.\n"
        << "    --cpu-workers auto|max|N|off    : how many CPU plots run concurrently\n"
        << "                                      ON EACH selected node. Naming any count\n"
        << "                                      but 0 also opts the CPU in.\n"
        << "                                        auto (default) — estimate which count\n"
        << "                                            finishes this batch soonest. Up to 4\n"
        << "                                            per node, normally 1 beside a GPU.\n"
        << "                                        max            — as many as fit in RAM,\n"
        << "                                                         capped at core count.\n"
        << "                                        N              — up to N per node.\n"
        << "                                        off            — none, overriding\n"
        << "                                                         --devices cpu.\n"
        << "                                      Available RAM and the Linux CPU quota cap\n"
        << "                                      the total across selected nodes.\n"
        << "    --pipeline-plot                 : distribute pipeline stages across selected GPUs.\n"
        << "    --shard-plot                    : EXPERIMENTAL — opt in to single-plot\n"
        << "                                      multi-GPU. Each plot is processed by\n"
        << "                                      ALL --devices cooperatively (one plot\n"
        << "                                      at a time, sharded across GPUs)\n"
        << "                                      instead of the default work-queue\n"
        << "                                      (one plot per GPU). Drop the flag for\n"
        << "                                      the default work-queue behaviour.\n"
        << "    --no-pipeline-plot, --no-shard-plot, --no-cpu  turn off the corresponding selection.\n";
    if (all || grouped) out
        << "    --strategy auto|work-queue|pipeline|shard  select a multi-GPU strategy.\n"
        << "    --pipeline-depth N              : number of preallocated stage buffers.\n"
        << "    --pipeline-stage-tiers LIST     : one tier per stage, e.g. tiny:minimal.\n"
        << "    --host-bounce                   : with --shard-plot, force the distributed\n"
        << "                                      sort traffic through host-pinned bounce\n"
        << "                                      instead of the default Peer transport.\n"
        << "                                      Use on tight-VRAM (<10 GB) cards at\n"
        << "                                      large k where the Peer path's per-\n"
        << "                                      source staging (~1.6 GB/shard for u32\n"
        << "                                      pairs at k=28; up to ~3.2 GB/shard\n"
        << "                                      for T2's u32_u64+u32) doesn't fit.\n"
        << "                                      The Peer default is faster on every\n"
        << "                                      tested topology — NVLink hosts route\n"
        << "                                      direct, PCIe-only hosts get implicit\n"
        << "                                      single-bounce via GPU D2D, still\n"
        << "                                      one copy fewer than HostBounce.\n"
        << "    --no-host-bounce                : prefer peer transfers.\n"
        << "    --no-resume, --no-skip-existing, --no-continue-on-error  reset recovery options.\n";
    auto tiers = group_grow::streaming_tier_names;
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (grouped) tiers = group_grow::gpu_tier_names;
#endif
    out << "    --tier " << pos2gpu::gpu_tier_help(tiers) << "\n"
        << "                                    : choose the GPU memory tier.\n"
        << "                                      Every tier must fit its peak plus VRAM buffer.\n"
        << "                                      Lower VRAM tiers use more host RAM.\n"
#ifndef XCHPLOT2_NATIVE_CUDA
        << "                                      Pinned is manual; Tiny is the automatic floor.\n"
#endif
        << "                                      auto selects a tier from measured VRAM.\n";
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (grouped || all) out
        << "                                      --tier pool selects grouped construction for new\n"
        << "                                      plots and requires a grouped manifest on resume or batch.\n";
#endif
    out << "    -M, --max-host-ram SIZE         : cap modeled host RAM across batch workers.\n"
        << "                                      Limits CPU concurrency and GPU drain buffers.\n"
        << "                                      Streaming GPU tiers can spill cold tables\n"
        << "                                      to --temp-dir. Accepts 8G, 8192M, bytes\n"
        << "                                      or 'min' for the lowest working footprint.\n"
        << "                                      With CPU only, 'min' uses one worker.\n"
        << "                                      Group construction needs a positive size.\n"
        << "    -t, --temp-dir PATH             : store spilled tables on this filesystem.\n"
        << "    --no-auto-spill                 : keep automatic plotting in RAM. The output ring\n"
        << "                                      shrinks to fit unless --drain-slots fixes its size.\n"
        << "                                      With --max-host-ram 1GiB, a single k28 member\n"
        << "                                      can use slower Tiny replay with 1 GiB VRAM.\n"
        << "                                      Other layouts can still spill with a RAM limit.\n"
        << "    --auto-spill                    : allow automatic use of temporary storage.\n"
        << "    --no-quiet, --no-verbose        : reset the corresponding output setting.\n";
    if (all || grouped) out
        << "\n  Dashboard and grouped construction options for plot and batch\n"
        << "  --tui / --no-tui          open the live dashboard or keep ordinary output\n"
        << group_grow::dashboard_plot_views_help << group_grow::dashboard_appearance_help
        << "  --backend auto|cpu|gpu    choose a producer for grouped jobs\n"
        << "  --device ID               local GPU index or PCI address\n"
        << "  -j, --workers N           shared plotting CPU budget for grouped jobs\n"
        << "  --batch-members N         maximum members generated per construction batch\n"
        << "  --capacity-bytes N        output capacity for a group file\n"
        << "  --leave-free SIZE         space to keep free (--headroom-bytes is an alias)\n"
        << pos2gpu::scratch_limit_help << pos2gpu::construction_help << pos2gpu::construction_io_help
        << pos2gpu::shared_compute_help;
    if (!all) out << "  --config FILE             load command settings\n";
    if (all) out
        << "  " << prog << " verify <plotfile> [--trials N] [--full] [-d|--devices SPEC]\n"
        << "  " << prog << " verify DIR --recursive [--incremental DIR] [--idle-only] [--json] [--full] [--trials N]\n"
        << "    Sample quality chains for N random challenges (default 100).\n"
        << "    --full searches for proof candidates on eligible GPUs by default, with CPU fallback.\n"
        << "    Proof reconstruction and validation finish on the CPU.\n"
        << "    -d, --devices SPEC selects cpu, gpu, all, GPU indices or PCI addresses for --full.\n"
        << "    A sample that misses any member is inconclusive. Increase --trials and retry.\n"
        << "    --progress / --no-progress overrides automatic terminal progress.\n"
        << "    --progress-json sends framed progress records to stderr.\n"
        << "  " << prog << " parity-check [--dir PATH]\n"
        << "    Run every *_parity and *_test binary in PATH and summarize\n"
        << "    PASS/FAIL.\n"
        << "    Default PATH is ./build/tools/parity. Build the tests with\n"
        << "    `cmake --build <build-dir>` first. Useful for post-refactor\n"
        << "    regression screening.\n"
        << "  " << prog << " doctor [DIR...] [--replot] [--live [--inspect]] [-c POOL_ADDRESS] [--json]\n"
        << "    Check the local setup and the drives fill would select without starting a job.\n"
        << "    Use --live to check local Chia services and configured compute pools.\n\n"
        << "  " << prog << " devices\n"
        << "    List visible GPUs and host CPU nodes with their capacity.\n"
        << "    Add -v for backend and GPU sort details. Use the listed IDs with\n"
        << "    --devices, for example --devices 0,cpu0.\n"
        << "  " << prog << " completions <bash|zsh|fish>\n"
        << "    Print a shell completion script to stdout.\n"
        << "\n"
        << "  Reusable options:\n"
        << "    -V, --version  print the version and source revision. Add --json for build capabilities.\n"
        << "    --config FILE  load settings from named command sections. Default:\n"
#ifdef _WIN32
        << "                   %APPDATA%/xchplot2/config.toml\n"
#else
        << "                   $XDG_CONFIG_HOME/xchplot2/config.toml or ~/.config/xchplot2/config.toml\n"
#endif
        << "    @FILE          insert whitespace-separated arguments (no shell quoting).\n"
        << "\n"
        << "  test-mode positional args:\n"
        << "    <k>            : even integer in [" << pos2gpu::plot_format::smallest_k << ", "
        << pos2gpu::plot_format::largest_k << "]\n"
        << "    <group_id_hex>  : 64 hex characters\n"
        << "    [strength]     : optional, defaults to 2\n"
        << "    [plot_index]   : optional, defaults to 0\n"
        << "    [collection]   : optional, defaults to 0\n"
        << "    [verbose]      : optional, 0/1, default 0\n"
        << "  test-mode flags:\n"
        << "        --raw         : write a temporary raw member for group assembly\n"
        << "    -o, --out DIR      : output directory, defaults to .\n"
        << "    -m, --memo HEX     : memo bytes (hex); required for farmable plots\n"
        << "    -N, --out-name NAME: override output filename (basename only)\n"
        << "    -G, --gpu-all      : run the full GPU pipeline\n"
        << "    -P, --profile      : print phase timings with --gpu-all\n"
        << "\n";
    out << "  Plotting resource and diagnostic options:\n"
        << pos2gpu::plot_runtime_help
        << "  Single-member plot, batch, and bench options:\n"
        << pos2gpu::batch_tuning_help;
}

void print_command_help(char const* program, std::string_view command, std::ostream& out = std::cout, bool complete = false)
{
    auto const prog = pos2gpu::shell_program(program);
    out << "Usage: " << prog << ' ' << command;
    if (command == "completions") {
        out << " <bash|zsh|fish>\nWrite the completion script for the selected shell to standard output.\n";
        return;
    }
    if (command == "plot")
        out << " -f FARMER_KEY (-c POOL_ADDRESS | --pool-ph HEX) [OPTIONS]\n"
            "Create plots and save a resumable job. The default is one k" << pos2gpu::plot_format::farming_k
            << " file. Other sizes are for testing.\n"
            "  -f, --farmer-pk HEX   farmer public key\n"
            "  -c, --pool-contract-address ADDRESS  v2 Plot NFT pool contract address\n"
            "                        Confirm current.version is 2 with chia plotnft inspect -i ID\n"
            "  --pool-ph HEX         v2 Plot NFT p2_singleton_puzzle_hash (optional 0x prefix)\n"
            "  -p, --pool-pk HEX     OG pool public key for legacy tests only\n"
            "  -n, --num N           number of output files\n"
            "  --group-members N     members per file (default 1)\n"
            "  -o, --out DIR         output directory (default current directory)\n"
            "  -d, --devices SPEC    cpu, gpu, all, gpuN or pci:DOMAIN:BUS:DEVICE.FUNCTION\n"
            "  -M, --max-host-ram N  host RAM budget (for example, 14G)\n"
            "  -r, --resume          continue a saved job\n"
            "  --manifest FILE       choose the saved job file\n";
    else if (command == "batch")
        out << " MANIFEST [OPTIONS]\n"
            "Run or resume a saved plotting job.\n"
            "  -r, --resume          preserve completed plots and recover unfinished work\n"
            "  -d, --devices SPEC    cpu, gpu, all, gpuN or pci:DOMAIN:BUS:DEVICE.FUNCTION\n"
            "  -M, --max-host-ram N  host RAM budget (for example, 14G)\n"
            "                        'min' runs one CPU worker at its lowest allowance with -d cpu\n";
    else if (command == "bench")
        out << " [OPTIONS]\n"
            "Measure plotting throughput using disposable synthetic plots.\n"
            "  -k N                 test size, default " << pos2gpu::plot_format::farming_k
            << "; only k=" << pos2gpu::plot_format::farming_k << " represents farming\n"
            "  -n N                 measured queue allowance per worker, default 10\n"
            "  --warmup N           warmup plots per worker, default 1\n"
            "  -d, --devices SPEC   cpu, gpu, all, gpuN or pci:DOMAIN:BUS:DEVICE.FUNCTION\n"
            "  -M, --max-host-ram N host RAM budget (default automatic)\n"
            "                       use 'min' with -d cpu for one low-memory worker\n"
            "  -o, --out DIR        benchmark output directory\n"
            "  --keep               retain benchmark files\n"
            "  --compute-only       also measure a RAM-backed pass when available\n"
            "  --json               machine-readable measurements on stdout\n";
    else if (command == "test")
        out << " K GROUP_ID [STRENGTH] [INDEX] [COLLECTION] [VERBOSE] [OPTIONS]\n"
            "Low-level test harness; use plot or fill for farming.\n"
            "  -o, --out DIR        output directory\n"
            "  -m, --memo HEX       caller-supplied memo\n"
            "  -N, --out-name NAME  output filename\n"
            "  --raw               write a temporary group member\n"
            "  -G, --gpu-all       run all phases on the GPU\n"
            "  -P, --profile       print phase timings with --gpu-all\n";
    else if (command == "verify")
        out << " [OPTIONS] [--] FILE\n"
            "       " << prog << " verify --recursive [OPTIONS] [--] DIR\n"
            "Sample quality chains. A result is inconclusive if the sample misses any member.\n"
            "  --recursive         check .gplot files under DIR and report duplicate plot identities\n"
            "  --incremental DIR   reuse checks and detect missing members since the last complete scan\n"
            "                      in an existing private cache directory\n"
            "  --no-incremental    run fresh challenges even if a cache is configured\n"
            "  --idle-only         wait for idle hardware before each new check in a recursive scan (CPU by default)\n"
            "  --no-idle-only      run without waiting for idle hardware\n"
            "  --progress / --no-progress  report trials and members sampled (automatic on a terminal)\n"
            "  --json              emit a machine-readable verification report\n"
            "  -n, --trials N      random challenges, default 100\n"
            "  --full              reconstruct and validate full proofs\n"
            "  -d, --devices SPEC  search for proof candidates on cpu, gpu, all, gpuN or pci:DOMAIN:BUS:DEVICE.FUNCTION\n"
            "                      combine selectors with commas. Default for --full is eligible GPUs with CPU fallback.\n";
    else if (command == "doctor")
        out << " [OPTIONS] [--] [DIR...]\nShow this build's plot format and check the host, directories, Chia and compute setup.\n"
            "  --replot             require a readable Chia configuration and executable\n"
            "  --live               check the local harvester, farmer, PoS2 solver, pools and workers\n"
            "                       compare loaded paths with .plot and .gplot files below each DIR\n"
#ifdef __linux__
            "                       read NVMe health for listed drives if smartctl and access are available\n"
            "                       estimate write amplification with nvme-cli on supported drives\n"
#endif
            "  --inspect            with --live and DIR, compare plot headers to Chia's inventory\n"
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
            "  --compute-directory DIR  inspect a different pool configuration\n"
#endif
            "  --chia-root DIR      choose the Chia configuration root\n"
            "  --chia-executable FILE  choose the installed Chia CLI\n"
            "  -c, --pool-contract-address ADDRESS  check address format and, with --live, the farmer's Plot NFT and version\n"
            "  --json               print checks in machine-readable form\n";
    else if (command == "devices")
        out << " [OPTIONS]\nList selectable GPUs and CPU nodes.\n"
            "  --json               list identifiers and memory readings in machine-readable form\n";
    else if (command == "parity-check")
        out << " [OPTIONS]\nRun available parity and host tests; failures include their output.\n"
            "  --dir PATH          test binary directory, default ./build/tools/parity\n";
    if (command == "plot" || command == "batch" || command == "test" || command == "bench")
        out << pos2gpu::plot_format_warning;
    out << (command == "doctor"
        ? "  -v, --verbose       list every discrepancy instead of three examples per type\n"
        : "  -v, --verbose       show diagnostics and detailed measurements\n")
        << "  -q, --quiet         suppress informational output and keep results and errors\n";
    if (command == "plot" || command == "batch")
        out << "  --tui                     open the live dashboard immediately. During plotting, Enter opens it and q hides it\n"
            << group_grow::dashboard_plot_views_help << group_grow::dashboard_appearance_help;
    if (command == "plot" || command == "batch" || command == "bench")
        out << "  --progress / --no-progress  override automatic terminal progress\n";
    out << "  --config FILE       load command settings\n";
    if (complete && command == "verify")
        out << "  --no-recursive      verify one file without a directory scan\n"
               "  --no-full           check quality chains only\n";
    if (complete && command == "doctor")
        out << "  --no-replot         run ordinary plotting checks\n"
               "  --no-live           skip queries to running services\n"
               "  --no-inspect        skip the plot header comparison\n";
    if (complete && command == "test")
        out << pos2gpu::plot_runtime_help
            << "  --host-guard on|off       check pinned allocations with guard regions\n"
               "  --no-raw, --no-gpu-all, --no-profile  reset the corresponding test option\n";
    if (complete && (command == "doctor" || command == "verify"))
        out << "  --no-json           use the text report\n";
    if (complete) out << "  --no-quiet, --no-verbose  reset the corresponding output setting\n";
    if (!complete) out << "Use " << prog << ' ' << command
        << " --help-all for the complete reference.\n";
}

bool command_help(char const* prog, std::string_view command, std::string_view option)
{
    if (option == "--help" || option == "-h") { print_command_help(prog, command); return true; }
    if (option == "--help-all") {
        if (command == "plot" || command == "batch" || command == "bench") print_usage(prog, std::cout, command);
        else print_command_help(prog, command, std::cout, true);
        return true;
    }
    return false;
}

bool has_command_help(std::string_view command)
{
    return command == "plot" || command == "batch" || command == "bench" || command == "test" ||
        command == "doctor" || command == "verify" || command == "devices" || command == "parity-check" || command == "completions";
}

bool known_config_section(std::string_view section)
{
    if (!section.starts_with("compute."))
        return section == "defaults" || section == "compute" ||
            has_command_help(section) || pos2gpu::is_group_command(section);

    section.remove_prefix(std::string_view("compute.").size());
    static constexpr std::string_view compute_scopes[] = {
        "create", "invite", "join", "leave", "plotting", "plotting.add-pool", "plotting.remove-pool",
        "discover", "approve", "deny", "configure", "firewall", "status", "pause", "drain", "resume",
        "service", "members", "revoke", "renew-request", "renew-sign", "renew-import",
        "policy-export", "policy-import", "broker", "worker"
    };
    return std::find(std::begin(compute_scopes), std::end(compute_scopes), section) != std::end(compute_scopes);
}

bool parse_hex_bytes(std::string const& s, std::vector<uint8_t>& out)
{
    if (s.size() % 2 != 0) return false;
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.clear();
    out.reserve(s.size() / 2);
    for (size_t i = 0; i < s.size(); i += 2) {
        int hi = val(s[i]);
        int lo = val(s[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return true;
}

bool parse_hex(std::string const& s, std::array<uint8_t, 32>& out)
{
    if (s.size() != 64) return false;
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        int hi = val(s[2*i]);
        int lo = val(s[2*i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

// --cpu-workers N: how many CPU plots run concurrently ON EACH SELECTED CPU NODE.
//
// Per node, not per host, so it means the same thing on a 1-socket box as on a
// 4-socket one — and on the 1-socket box (every rig this was tuned on) per-node
// and per-host are the same number, so nothing about it has changed.
//
// Accepts a count or a keyword:
//   auto        — plan for the queue and RAM grant. The default WHEN the
//                 CPU is selected; the CPU itself is opt-in (`--devices cpu`,
//                 `--devices all`, or `--cpu`).
//   max         — as many as fit in RAM, capped at the core count.
//   off / none / 0 — no CPU workers, whatever --devices asked for.
//   N           — up to N per node, within the host RAM and CPU quota.
//
// Naming any count but zero is itself a request for the CPU: `--cpu-workers 4`
// on its own means the CPU is in, on every node. Zero means it is out — that is
// the one way a count speaks to selection, and it is what `--no-cpu` used to be.
//
// N is an ASK, not a promise: run_batch caps it at what host RAM actually holds
// using the native table layout and reports any reduction.
//
// Returns false on malformed input (caller prints usage + exits 1).
bool parse_cpu_workers_arg(std::string const& s, pos2gpu::BatchOptions& opts)
{
    // Selecting the CPU here, rather than in the --devices parser, is what lets
    // the two flags commute — see BatchOptions::cpu_opt_in.
    auto opt_in = [&](int n) { opts.cpu_workers = n; opts.cpu_opt_in = true; return true; };

    if (s == "auto")               return opt_in(pos2gpu::kCpuWorkersAuto);
    if (s == "max")                return opt_in(pos2gpu::kCpuWorkersMax);
    if (s == "off" || s == "none") { opts.cpu_workers = 0; return true; }

    char* endp = nullptr;
    errno = 0;
    long const v = std::strtol(s.c_str(), &endp, 10);
    if (endp == s.c_str() || endp != s.c_str() + s.size() || errno == ERANGE || v < 0 || v > 64) {
        std::cerr << "Error: --cpu-workers expects an integer in [0, 64], or "
                     "'auto' / 'max' / 'off' (got '" << s << "')\n";
        return false;
    }
    // Assign, don't max: this is the explicit, specific flag. `--cpu-workers 0`
    // means "no, actually, none" and must not resolve to the auto default — nor
    // opt the CPU in, which is why it does not go through opt_in().
    if (v == 0) { opts.cpu_workers = 0; return true; }
    return opt_in(static_cast<int>(v));
}


void check_saved_plot_keys(std::vector<pos2gpu::BatchEntry> const& entries)
{
    for (auto const& entry : entries) {
        pos2gpu::check_plot_cancelled();
        if (entry.raw || !pos2_keygen_matches_memo(entry.memo.data(), entry.memo.size(), uint8_t(entry.strength), entry.group_id.data()))
            throw std::invalid_argument("saved farming memo does not match its plot group; restore the original job manifest");
    }
}

constexpr double kGiBBytes = 1024.0 * 1024.0 * 1024.0;
constexpr double kTibBytes = kGiBBytes * 1024.0;

std::string format_duration_dh(double seconds)
{
    if (seconds < 0.0) seconds = 0.0;
    // long long, not int: a slow rig with a big --target-size overflows a 32-bit
    // seconds count (k=18 at ~5.6e-7 TiB/s and --target-size 2000 is ~3.5e9 s),
    // and the signed overflow printed "-24855d -20h".
    long long const total_s = static_cast<long long>(
        std::min(seconds, 9.0e15));
    long long const d = total_s / 86400;
    int const h = static_cast<int>((total_s % 86400) / 3600);
    int const m = static_cast<int>((total_s % 3600) / 60);
    int const s = static_cast<int>(total_s % 60);
    char buf[48];
    if (d > 0) {
        std::snprintf(buf, sizeof(buf), "%lldd %dh", d, h);
    } else if (h > 0) {
        // Carry the minutes. Truncating to whole hours threw away up to 59 of
        // them against a base of one, so a 1 h 53 m disk fill printed as "~1h" —
        // off by 47%, and wrong in the flattering direction on exactly the
        // single-GPU rigs where the fill is 1-2 h.
        std::snprintf(buf, sizeof(buf), "%dh%02dm", h, m);
    } else if (m > 0) {
        std::snprintf(buf, sizeof(buf), "%dm%02ds", m, s);
    } else {
        std::snprintf(buf, sizeof(buf), "%ds", s);
    }
    return buf;
}

// Render one worker's share of a sized batch as "gpu0 43, cpu#1 6".
std::string format_split(std::vector<pos2gpu::WorkerSplit> const& split,
                         std::vector<std::string> const& names)
{
    std::string out;
    for (auto const& w : split) {
        if (!out.empty()) out += ", ";
        // worker_index, never the position in `split` — see WorkerSplit.
        out += (w.worker_index < names.size() ? names[w.worker_index]
                                              : pos2gpu::device_label(w.device_id));
        out += " " + std::to_string(w.plots);
    }
    return out;
}

// The batch sizes that leave nobody waiting on a peer. Shared by bench and the
// plot/batch run summary so the two give the same advice in the same words.
//
// `device_ids` is the FULL worker list, including any the model dropped for
// want of a rate: worker_labels() numbers repeats by position in it.
void print_batch_sizing(char const* prefix,
                        pos2gpu::OptimalBatch const& opt,
                        std::vector<int> const& device_ids)
{
    if (!opt.valid) return;

    auto const names = pos2gpu::worker_labels(device_ids);
    auto const& w = opt.workable;

    // Matched workers land together at one plot apiece — there is no trade-off
    // to explain and no second number to offer.
    if (opt.coincide) {
        std::fprintf(stderr,
            "%s   optimal batch: multiples of %zu — %s — every worker lands "
            "together\n",
            prefix, w.plots, format_split(w.split, names).c_str());
    } else {
        std::fprintf(stderr,
            "%s   optimal batch: multiples of %zu — %s — every worker lands "
            "within %.2f s (%.1f%% idle)\n",
            prefix, w.plots, format_split(w.split, names).c_str(),
            w.spread_seconds, 100.0 * w.idle_fraction);
        if (opt.exact.valid) {
            // Worth a second line because the workable size's error is a
            // FRACTION: double the batch and you double the seconds wasted. The
            // exact size is the one that stays tight however many you run.
            //
            // Quote the percentage, not the seconds. The two sizes are different
            // batches, so their absolute waits are not comparable — a 2-plot
            // batch idling 0.01 s and an 83-plot batch idling 0.01 s look
            // identical spelled that way, and the second is 40x the better deal.
            // The fraction is the part that holds still.
            std::fprintf(stderr,
                "%s     for a near-exact landing use multiples of %zu — %s — "
                "%.2f%% idle\n",
                prefix, opt.exact.plots,
                format_split(opt.exact.split, names).c_str(),
                100.0 * opt.exact.idle_fraction);
        }
    }

    if (opt.workers_unrated > 0) {
        std::fprintf(stderr,
            "%s     (%zu worker%s had no rate yet and %s left out of this — run "
            "more plots to size around %s)\n",
            prefix, opt.workers_unrated, opt.workers_unrated == 1 ? "" : "s",
            opt.workers_unrated == 1 ? "was" : "were",
            opt.workers_unrated == 1 ? "it" : "them");
    }
}

// Why a worker has no rate, in the operator's terms. Read off WorkerStats::why
// rather than assumed: both printers used to hardcode "too few plots", which is
// the wrong reason — and the wrong advice — for a worker excluded by the window
// rather than by its plot count.
char const* unmeasured_reason(pos2gpu::Unmeasured why)
{
    switch (why) {
        case pos2gpu::Unmeasured::NoPlots:
            return "no plots finished";
        case pos2gpu::Unmeasured::AllWarmup:
            return "none survived the warmup drop";
        case pos2gpu::Unmeasured::AllPastWindow:
            return "every plot landed after a peer ran dry";
        case pos2gpu::Unmeasured::Degenerate:
            return "measurement window collapsed";
        case pos2gpu::Unmeasured::No:
            break;
    }
    return "no rate";
}

// Per-worker rates for a plot/batch run, plus the sizing advice they imply.
//
// The live progress block shows the same rates while the run is going, but it
// only exists on a TTY — a run redirected to a log never saw it, and that is
// exactly the run someone reads afterwards to decide how to size the next one.
//
// warmup=0 + WholeRun: unlike bench, this reports the run that actually
// happened rather than a steady-state estimate, so no plot is excluded.
// compute_bench_stats still anchors on work_start_seconds, keeping device init
// and pool construction — which are not per-plot costs — out of the rates.
//
// WholeRun is load-bearing, not a nicety. Under the bench's FullQueue window a
// batch of 4 plots across 4 workers reported three of them as unmeasurable and
// printed no sizing at all: every worker finished exactly one plot, the window
// shut at the earliest of those four completions, and the other three landed
// 0.3 s past it. See RateWindow in bench_stats.hpp.
void print_run_workers(char const* prefix, pos2gpu::BatchResult const& res)
{
    if (res.workers.size() < 2) return;  // nothing to compare or balance

    auto const stats = pos2gpu::compute_bench_stats(
        res.workers, 0, pos2gpu::RateWindow::WholeRun);
    if (!stats.valid) return;

    std::vector<int> ids;
    ids.reserve(res.workers.size());
    for (auto const& w : res.workers) ids.push_back(w.device_id);
    auto const names = pos2gpu::worker_labels(ids);

    std::fprintf(stderr, "%s per-worker:\n", prefix);
    std::vector<double> rates(stats.workers.size(), 0.0);
    for (std::size_t i = 0; i < stats.workers.size(); ++i) {
        auto const& w = stats.workers[i];
        char const* name = i < names.size() ? names[i].c_str() : "?";
        if (!w.measured) {
            // WholeRun clips nothing, so in practice this is a worker still on
            // its first plot when the batch ended.
            std::fprintf(stderr, "%s   %-5s %s\n",
                         prefix, name, unmeasured_reason(w.why));
            continue;
        }
        rates[i] = w.s_per_plot;
        char tail[80] = {0};
        if (w.idle_tail_seconds >= 0.05) {
            std::snprintf(tail, sizeof(tail), " — then idle %.1f s waiting on a peer",
                          w.idle_tail_seconds);
        }
        std::fprintf(stderr, "%s   %-5s %zu plot%s — %.2f s/plot%s\n",
                     prefix, name, w.plots_total, w.plots_total == 1 ? "" : "s",
                     w.s_per_plot, tail);
    }

    print_batch_sizing(prefix, pos2gpu::pick_batch_sizing(rates, ids), ids);
}

void print_run_summary(char const* prefix, pos2gpu::BatchResult const& res, bool verbose, bool grouped,
                       std::optional<int> collection = {})
{
    double const per = res.plots_written
        ? res.total_wall_seconds / double(res.plots_written) : 0.0;
    char const* unit = grouped ? "file" : "plot";
    std::cerr << prefix << " wrote " << res.plots_written << ' ' << unit << (res.plots_written == 1 ? " in " : "s in ")
              << res.total_wall_seconds << " s";
    if (res.plots_written) std::cerr << " (" << per << " s/" << unit << ')';
    if (res.plots_skipped) std::cerr << "; skipped " << res.plots_skipped;
    if (res.plots_failed)  std::cerr << "; failed "  << res.plots_failed;
    if (res.bytes_written > 0 && res.total_wall_seconds > 0.0) {
        double const gib = static_cast<double>(res.bytes_written) / kGiBBytes;
        std::cerr << "; " << gib << " GiB";
        if (!res.all_bytes_new) std::cerr << " published including inherited members";
        else {
            double const tib_per_hour =
                (static_cast<double>(res.bytes_written) / kTibBytes) /
                (res.total_wall_seconds / 3600.0);
            std::cerr << " written (" << tib_per_hour << " TiB/hour effective)";
        }
    }
    if (collection) std::cerr << "; collection " << *collection;
    std::cerr << "\n";
    // After the aggregate, never beside it: the s/plot above is the batch's,
    // and a per-worker name next to a batch number is the confusion the
    // progress prefix already had to be fixed for (see BatchPlotter's
    // progress_prefix).
    std::cerr.flush();
    if (verbose) print_run_workers(prefix, res);
}

int batch_exit_code(pos2gpu::BatchResult const& res, std::size_t requested)
{
    if (res.plots_failed) return 3;
    return res.plots_written + res.plots_skipped < requested ? 4 : 0;
}

// Grouped jobs also accept --backend and --device. Keep the last --devices
// in its original position among those options, including when resuming.
struct PlotDeviceSelection
{
    std::string value;
    size_t group_position = 0;
};

// The saved manifest holds the identities of an unseeded job. A fresh plot
// command could generate different ones, especially after a quiet failure.
struct PlotJobRecovery
{
    char const* program;
    char const* command;
    pos2gpu::BatchOptions& opts;
    PlotDeviceSelection const& devices;
    std::vector<std::string> const& group_options;
    std::string const& config;
    std::map<std::string, std::string> const& runtime_options;
    std::filesystem::path manifest{};
    struct Counts { size_t requested = 0, confirmed = 0; };
    std::map<int, Counts> collections{};

    void track_groups(std::vector<pos2gpu::BatchEntry> const& entries)
    {
        for (auto const& entry : entries) ++collections[entry.collection].requested;
        // The group controller calls on_plot_ready for complete new files and
        // verified existing files, including when a later member fails.
        opts.on_plot_ready = [this, ready = std::move(opts.on_plot_ready)](pos2gpu::BatchEntry const& entry) {
            ++collections.at(entry.collection).confirmed;
            if (ready) ready(entry);
        };
    }

    std::optional<int> single_collection() const
    {
        if (collections.size() == 1) return collections.begin()->first;
        return {};
    }

    void print(bool gpu_unavailable = false, std::exception const* failure = nullptr) const
    {
        if (manifest.empty()) return;
        bool const grouped = !collections.empty();
        bool const cpu = !grouped && gpu_unavailable;
        for (auto const& [collection, count] : collections)
            std::cerr << '[' << command << "] Collection " << collection << ": confirmed " << count.confirmed << " of "
                      << count.requested << " requested group file" << (count.requested == 1 ? "" : "s") << " complete in this run.\n";
        auto const* index = dynamic_cast<pos2gpu::GroupIndexLimit const*>(failure);
        if (index && index->final_size) {
            std::cerr << '[' << command << "] Choose a different group size for this file in a new job. "
                         "Use a fresh output directory and keep completed groups. The saved manifest is "
                      << pos2gpu::shell_path(manifest) << ".\n";
            return;
        }
        if (index && index->retry_batch) {
            std::cerr << '[' << command << "] To try a larger batch within the RAM limit, run ";
        } else if (dynamic_cast<group_grow::file_io::CheckpointIdentityError const*>(failure)) {
            std::cerr << '[' << command << "] To regenerate the affected group, copy its row from " << pos2gpu::shell_path(manifest)
                      << " to a new private manifest. Set its output directory to the absolute path of a new empty directory, keep the other fields, "
                         "and run batch on that manifest without --resume.\n";
            std::cerr << '[' << command << "] If the original file identities are available again, return to the original working directory and run ";
        } else if (dynamic_cast<group_grow::ScratchWriteLimit const*>(failure)) {
            std::cerr << '[' << command << "] Resume after increasing --scratch-write-limit in this command: ";
        } else {
            std::cerr << '[' << command << "] " << (cpu ? "To resume this job on the CPU, run " : "To resume this job, run ");
        }
        std::cerr << pos2gpu::shell_program(program) << " batch --resume";
        auto print_group_options = [&](size_t first, size_t end) {
            for (size_t i = first; i < end; i += 2) {
                if (index && index->retry_batch && group_options[i] == "--batch-members") continue;
                std::cerr << ' ' << group_options[i] << ' ' << pos2gpu::shell_argument(group_options[i + 1]);
            }
        };
        if (grouped) print_group_options(0, devices.group_position);
        if (cpu) std::cerr << " --devices cpu";
        else if (!devices.value.empty()) std::cerr << " --devices " << pos2gpu::shell_argument(devices.value);
        // A retry reads [batch] even after a failed plot. Keep its defaults
        // from switching a single-member job to a pipeline or the group tier.
        if (!grouped && !config.empty()) {
            if (cpu || pos2gpu::resolve_batch_strategy(opts) == pos2gpu::BatchStrategy::WorkQueue)
                std::cerr << " --strategy work-queue";
            if (cpu || !runtime_options.contains("--tier")) std::cerr << " --tier auto";
#ifndef XCHPLOT2_NATIVE_CUDA
            if (cpu || (opts.cpu_selected() && !runtime_options.contains("--sycl-cpu-test")))
                std::cerr << " --sycl-cpu-test off";
#endif
        }
        if ((cpu && !opts.cpu_workers) ||
            (opts.cpu_workers == pos2gpu::kCpuWorkersAuto && (cpu || (!grouped && opts.cpu_selected()))))
            std::cerr << " --cpu-workers auto";
        else if (opts.cpu_workers != pos2gpu::kCpuWorkersAuto)
            std::cerr << " --cpu-workers " << (opts.cpu_workers == pos2gpu::kCpuWorkersMax ? "max" : std::to_string(opts.cpu_workers));
        else if (!cpu && opts.cpu_opt_in) std::cerr << " --cpu";
        if (opts.has_max_host_ram) std::cerr << " --max-host-ram " << (opts.max_host_ram ? std::to_string(opts.max_host_ram) : "min");
        auto const& runtime = pos2gpu::plot_runtime_options();
        if (!config.empty()) std::cerr << " --config " << pos2gpu::shell_argument(config);
        // Preserve the effective values including explicit "off", "auto"
        // and zero overrides. A CPU retry only needs the host protections.
        for (auto const& [flag, value] : runtime_options)
            if (!cpu || flag == "--reserve-ram" || flag == "--host-guard")
                std::cerr << ' ' << flag << ' ' << pos2gpu::shell_argument(value);
        if (grouped) {
            print_group_options(devices.group_position, group_options.size());
            if (index && index->retry_batch) std::cerr << " --batch-members " << index->retry_batch;
        } else if (!cpu) {
            if (!runtime.temp_directory.empty())
                std::cerr << " --temp-dir " << pos2gpu::shell_path(group_grow::file_io::native_path(runtime.temp_directory));
            if (!opts.auto_host_ram_spill) std::cerr << " --no-auto-spill";
        }
        std::cerr << " -- " << pos2gpu::shell_path(manifest) << '\n';
    }
};

// Allocate a private directory on the roomiest writable RAM filesystem.
std::string prepare_tmpfs_scratch(std::uintmax_t bytes)
{
    namespace io = group_grow::file_io;
    std::error_code ec;
    std::vector<std::filesystem::path> dirs;
#ifdef _WIN32
    dirs.push_back(std::filesystem::temp_directory_path(ec));
#else
    if (auto const* runtime = std::getenv("XDG_RUNTIME_DIR")) dirs.emplace_back(runtime);
    dirs.emplace_back("/dev/shm");
#endif
    std::vector<std::pair<std::uintmax_t, std::string>> candidates;
    for (auto const& dir : dirs) {
        if (dir.empty()) continue;
        auto const path = io::path_text(dir);
        if (!pos2gpu::TempFile::dir_is_ram_backed(path)) continue;
        auto const available = pos2gpu::TempFile::free_space(path, ec);
        if (!ec && available >= bytes) candidates.emplace_back(available, path);
    }
    std::sort(candidates.rbegin(), candidates.rend());
    for (auto const& candidate : candidates) {
#ifdef _WIN32
        std::array<uint8_t, 32> id;
        pos2gpu::read_random_bytes(id.data(), id.size());
        auto dir = io::native_path(candidate.second) / ("xchplot2-bench-" + pos2gpu::plot_id_hex(id));
        if (std::filesystem::create_directory(pos2gpu::private_storage_path(dir, true), ec)) return io::path_text(dir);
#else
        auto dir = (std::filesystem::path(candidate.second) / "xchplot2-bench-XXXXXX").string();
        if (::mkdtemp(dir.data())) return dir;
#endif
    }
    return {};
}

struct BenchFile {
    std::filesystem::path path;
    std::optional<pos2gpu::PublishedPlotFile> published;
    bool ready = false;
};

struct BenchMeasurement {
    pos2gpu::BatchResult result;
    std::map<std::string, BenchFile> files;
    std::vector<std::uint64_t> plot_sizes;
    pos2gpu::BenchStats stats;   // per-worker + aggregate; see bench_stats.hpp
    double rate_tib_s = 0.0;
    double s_per_plot = 0.0;
    double gib_per_plot = 0.0;
    double size_gib_min = 0.0;
    double size_gib_max = 0.0;
};

// warmup_per_worker, NOT a global count. This used to take `warmup * workers`
// and drop that many plots off the front of the merged timeline, which is only
// the same thing when every worker runs at the same speed. On a GPU+CPU rig it
// dropped the GPU's first two plots and kept the CPU's cold-start one.
void analyze_bench_run(BenchMeasurement& out, std::size_t warmup_per_worker)
{
    auto const& res = out.result;
    if (out.plot_sizes.size() != res.plots_written) {
        throw std::runtime_error(
            "bench internal error: path count != plots_written");
    }

    std::uint64_t const tally_bytes = [&] {
        std::uint64_t sum = 0;
        for (auto s : out.plot_sizes) sum += s;
        return sum;
    }();
    if (tally_bytes != res.bytes_written) {
        std::fprintf(stderr,
            "[bench] WARNING: writer byte tally (%llu) != file_size sum "
            "(%llu) — unexpected write path\n",
            static_cast<unsigned long long>(res.bytes_written),
            static_cast<unsigned long long>(tally_bytes));
    }

    // Throughput comes from the per-worker timelines, never from the merged
    // completion list: a work-queue gives no worker a predictable share, so
    // once the lists are merged there is no way to tell a worker's cold plot
    // from a peer's steady one, nor to see the drain tail where a worker that
    // has emptied the queue sits idle while a slower peer finishes. Both of
    // those land inside the measured window if you average the merged gaps.
    out.stats = pos2gpu::compute_bench_stats(res.workers, warmup_per_worker);
    if (!out.stats.valid) {
        throw std::runtime_error(
            "bench: no worker finished a measurable plot after its own warmup "
            "exclusion (increase -n or reduce --warmup)");
    }
    out.s_per_plot = out.stats.s_per_plot;

    out.size_gib_min = static_cast<double>(out.plot_sizes.front()) / kGiBBytes;
    out.size_gib_max = out.size_gib_min;
    std::uint64_t size_sum = 0;
    for (auto s : out.plot_sizes) {
        double const gib = static_cast<double>(s) / kGiBBytes;
        out.size_gib_min = std::min(out.size_gib_min, gib);
        out.size_gib_max = std::max(out.size_gib_max, gib);
        size_sum += s;
    }
    out.gib_per_plot = static_cast<double>(size_sum) /
        (kGiBBytes * static_cast<double>(out.plot_sizes.size()));

    // Publication callbacks identify each file, while the measurement window
    // uses each worker's timestamps. Use the mean size of all published
    // plots at this k for both GiB/plot and the throughput estimate.
    double const mean_plot_bytes =
        static_cast<double>(size_sum) / double(out.plot_sizes.size());

    // Derive the rate from the aggregate s/plot rather than recomputing it from
    // a wall span, so every figure the bench prints (s/plot, GiB/plot, TiB/s,
    // TiB/day, disk-fill ETA) descends from one number and none can disagree
    // with the others. For a single worker this is identically the old
    // bytes x N / wall — same value, same digits.
    out.rate_tib_s = out.s_per_plot > 0.0
        ? (mean_plot_bytes / kTibBytes) / out.s_per_plot
        : 0.0;
}

// JSON is opt-in on stdout; the human report remains on stderr.
using pos2gpu::write_json_text;

std::vector<int> bench_worker_devices(pos2gpu::BenchStats const& stats)
{
    std::vector<int> ids;
    ids.reserve(stats.workers.size());
    for (auto const& w : stats.workers) ids.push_back(w.device_id);
    return ids;
}

std::vector<std::string> bench_worker_labels(BenchMeasurement const& m)
{
    auto labels = pos2gpu::worker_labels(bench_worker_devices(m.stats));
    for (std::size_t i = 0; i < m.result.workers.size(); ++i) {
        auto const& devices = m.result.workers[i].team_devices;
        if (devices.empty()) continue;
        labels[i].clear();
        for (int id : devices) {
            if (!labels[i].empty()) labels[i] += ',';
            labels[i] += pos2gpu::device_label(id);
        }
    }
    return labels;
}

void write_bench_json_pass(std::ostream& out, BenchMeasurement const& m,
                           std::string const& label)
{
    out << "{\"label\":";
    write_json_text(out, label);
    out << ",\"wall_seconds\":" << m.result.total_wall_seconds
        << ",\"plots_written\":" << m.result.plots_written
        << ",\"s_per_plot\":" << m.s_per_plot
        << ",\"gib_per_plot\":" << m.gib_per_plot
        << ",\"size_gib_min\":" << m.size_gib_min
        << ",\"size_gib_max\":" << m.size_gib_max
        << ",\"tib_per_second\":" << m.rate_tib_s
        << ",\"window_begin_seconds\":" << m.stats.window_begin
        << ",\"window_end_seconds\":" << m.stats.window_end
        << ",\"plots_measured\":" << m.stats.plots_measured
        << ",\"workers_unmeasured\":" << m.stats.workers_unmeasured;
    auto const& model = m.stats.model;
    if (model.baseline > 0) {
        out << ",\"modeled_seconds_per_plot\":{\"baseline\":" << model.baseline
            << ",\"double_generation\":" << model.generation
            << ",\"double_export_sort\":" << model.sort
            << ",\"double_compression\":" << model.compression
            << ",\"double_publication\":" << model.publication << '}';
    }
    out << ",\"workers\":[";
    auto const labels = bench_worker_labels(m);
    for (std::size_t i = 0; i < m.stats.workers.size(); ++i) {
        auto const& w = m.stats.workers[i];
        auto const& worker = m.result.workers[i];
        if (i) out << ',';
        out << "{\"device\":";
        write_json_text(out, labels[i]);
        if (!worker.team_devices.empty()) {
            out << ",\"strategy\":";
            write_json_text(out, worker.team_strategy);
        }
        out << ",\"pipeline\":";
        write_json_text(out, worker.pipeline);
        out << ",\"plots_total\":" << w.plots_total
            << ",\"warmup_dropped\":" << w.warmup_dropped
            << ",\"past_window\":" << w.past_window
            << ",\"plots_measured\":" << w.plots_measured
            << ",\"measured\":" << (w.measured ? "true" : "false")
            << ",\"s_per_plot\":" << w.s_per_plot
            << ",\"interval_min_seconds\":" << w.interval_min
            << ",\"interval_max_seconds\":" << w.interval_max
            << ",\"interval_stddev_seconds\":" << w.interval_stddev;
        if (w.service_floor > 0) {
            auto const& t = w.stages;
            out << ",\"stage_seconds_per_plot\":{\"generation\":" << t.generation
                << ",\"export_sort\":" << t.sort << ",\"compression\":" << t.compression
                << ",\"publication\":" << t.publication << ",\"output_slot_wait\":" << t.slot_wait
                << ",\"transfer_wait\":" << t.transfer_wait
                << ",\"writer\":" << t.writer() << ",\"modeled_minimum\":" << w.service_floor << '}';
        }
        out << '}';
    }
    out << "]}";
}

std::string bench_rate_note(pos2gpu::BenchStats const& stats)
{
    if (!stats.workers_unmeasured) return {};
    auto const total = stats.workers.size();
    return "  [rate from " + std::to_string(total - stats.workers_unmeasured) +
        " of " + std::to_string(total) + " workers]";
}

void print_bench_measurement(char const* label,
                           BenchMeasurement const& m,
                           int k,
                           bool verbose,
                           char const* suffix = nullptr)
{
    double const tib_hour = m.rate_tib_s * 3600.0;
    double const tib_day  = tib_hour * 24.0;
    double const tib_month = tib_day * 30.0;
    // %.3g, not %.6f. The README's own smoke test (-k 18) runs at ~5.6e-7 TiB/s,
    // which %.6f rounds to a printed "0.000000" — a zero rate — while the three
    // fields beside it (already %.3g) carry three real digits off the same
    // number. One line, contradicting itself. At k=28 both spellings agree.
    if (verbose) std::fprintf(stderr,
        "[bench] %s: %.3g TiB/s | %.3g TiB/hour | %.3g TiB/day | %.3g TiB/month (30d)",
        label, m.rate_tib_s, tib_hour, tib_day, tib_month);
    else std::fprintf(stderr, "[bench] %s: %.3g TiB/hour", label, tib_hour);
    if (suffix && suffix[0]) std::fprintf(stderr, "  [%s]", suffix);
    std::fprintf(stderr, "%s\n", bench_rate_note(m.stats).c_str());
    if (!verbose) return;
    auto const labels = bench_worker_labels(m);
    for (std::size_t i = 0; i < m.stats.workers.size(); ++i) {
        auto const& w = m.stats.workers[i];
        auto const& worker = m.result.workers[i];
        if (!worker.team_devices.empty())
            std::fprintf(stderr, "[bench]   %s strategy: %s\n", labels[i].c_str(), worker.team_strategy.c_str());
        if (!worker.pipeline.empty())
            std::fprintf(stderr, "[bench]   %s pipeline: %s\n", labels[i].c_str(), worker.pipeline.c_str());
        if (!w.service_floor) continue;
        auto const& t = w.stages;
        const bool sequential = worker.synchronous();
        std::fprintf(stderr, "[bench]   %s per plot   generate %.4f s   writer %.4f s   %s\n",
            labels[i].c_str(), t.generation, t.writer(), sequential ? "sequential" :
            t.generation > t.writer() ? "generation takes longer" :
            t.generation < t.writer() ? "writer takes longer" : "equal times");
        std::fprintf(stderr, "[bench]     writer   sort %.4f s   compress %.4f s   publish %.4f s\n",
            t.sort, t.compression, t.publication);
        if (!sequential) std::fprintf(stderr,
            "[bench]     output slot wait %.4f s   writer waiting for transfer %.4f s\n"
            "[bench]     with full overlap %.4f s/plot (estimate)\n",
            t.slot_wait, t.transfer_wait, w.service_floor);
    }
    auto const& model = m.stats.model;
    if (model.baseline > 0) {
        std::fprintf(stderr,
            "[bench]   All workers at current stage speeds (estimate)   %.4f s/plot\n"
            "[bench]   At twice the speed of one stage (s/plot)   generate %.4f   sort %.4f   compress %.4f   publish %.4f\n",
            model.baseline, model.generation, model.sort, model.compression, model.publication);
    }
}

// Per-worker breakdown. On a work-queue this is the only honest view of a
// multi-device run: the plot counts show how unevenly the queue actually split,
// each worker's σ is the real per-plot spread (the merged timeline's gaps are
// an interleaving artifact), and the aggregate steady-state is the SUM of the
// rates printed here.
void print_bench_workers(pos2gpu::BenchStats const& stats,
                         std::size_t warmup_per_worker,
                         std::size_t queue_len,
                         std::size_t worker_count,
                         bool verbose, bool quiet)
{
    auto advice = [&](pos2gpu::WorkerStats const& w) {
        auto const n = w.suggested_num(warmup_per_worker, queue_len, worker_count);
        return n ? "Try -n " + std::to_string(n) : std::string("Benchmark this worker separately");
    };

    if (!quiet) std::fprintf(stderr, "[bench] per-worker steady-state:\n");
    // Same naming rule the batch's log prefixes use, from the same function, so
    // the two can be read side by side. It matters here: with --cpu-workers 4
    // every one of these lines would otherwise be called "cpu", and the block's
    // whole purpose is telling workers apart.
    auto const worker_devices = bench_worker_devices(stats);
    auto const names = pos2gpu::worker_labels(worker_devices);

    for (std::size_t wi = 0; wi < stats.workers.size(); ++wi) {
        auto const& w = stats.workers[wi];
        std::string const& name = names[wi];
        if (!w.measured) {
            std::fprintf(stderr,
                "[bench]   %-5s %zu plot%s finished — %s. Excluded from the aggregate. %s.\n",
                name.c_str(), w.plots_total, w.plots_total == 1 ? "" : "s",
                unmeasured_reason(w.why), advice(w).c_str());
            continue;
        }
        char dropped[64] = {0};
        if (w.past_window > 0) {
            std::snprintf(dropped, sizeof(dropped), ", %zu past window",
                          w.past_window);
        }
        char tail[96] = {0};
        if (w.idle_tail_seconds >= 0.05) {
            std::snprintf(tail, sizeof(tail),
                          " — then idle %.1f s while a peer drained the queue",
                          w.idle_tail_seconds);
        }
        // "interval", not "plot time". A GPU worker is a producer/consumer
        // pipeline over a depth-1 queue, so what we stamp is when a plot lands
        // on disk, not how long it took to make. Starve the consumer (a CPU
        // co-worker eating every core), then free it, and it retires a staged
        // plot in ~1 s — a real run showed "min 1.01" on a GPU that cannot
        // produce a plot in under 6.6 s. The mean is exact regardless (the
        // intervals tile the window by construction); the spread is a contention
        // signal, and a bare "min" invited reading it as a 1-second plot.
        if (verbose) std::fprintf(stderr,
            "[bench]   %-5s %zu plots (%zu warmup, %zu measured%s) — "
            "%.2f s/plot (interval min %.2f / max %.2f, σ %.2f)%s\n",
            name.c_str(), w.plots_total, w.warmup_dropped, w.plots_measured,
            dropped, w.s_per_plot, w.interval_min, w.interval_max,
            w.interval_stddev, tail);
        else if (!quiet) std::fprintf(stderr, "[bench]   %-5s %.2f s/plot (%zu measured plots)\n",
            name.c_str(), w.s_per_plot, w.plots_measured);
        if (w.plots_measured < pos2gpu::WorkerStats::minimum_samples) {
            std::fprintf(stderr,
                "[bench]   WARNING: %s measured on only %zu plot%s. "
                "Its rate may skew the aggregate. %s.\n",
                name.c_str(), w.plots_measured,
                w.plots_measured == 1 ? "" : "s", advice(w).c_str());
        }
    }
    if (verbose) std::fprintf(stderr,
        "[bench]   steady window: %.1f s → %.1f s (%.1f s) — "
        "the aggregate below is the sum of measured worker rates\n",
        stats.window_begin, stats.window_end,
        stats.window_end - stats.window_begin);

    // The rates above are exactly what sizing a batch needs, and a bench run is
    // where someone has just measured them. An unmeasured worker's s_per_plot is
    // 0, which pick_batch_sizing reads as "no rate" and drops.
    std::vector<double> rates;
    rates.reserve(stats.workers.size());
    for (auto const& w : stats.workers) rates.push_back(w.s_per_plot);
    if (verbose) print_batch_sizing("[bench]", pos2gpu::pick_batch_sizing(rates, worker_devices), worker_devices);
}

pos2gpu::BenchmarkOutput benchmark_output(std::string const& directory, int k, bool keep, size_t plots_per_worker)
{
    namespace io = group_grow::file_io;
    // Batch preflight creates missing directories after worker selection.
    std::error_code error;
    auto path = std::filesystem::absolute(io::native_path(directory.empty() ? "." : directory), error);
    while (!error && !std::filesystem::exists(path, error) && path.has_relative_path())
        path = path.parent_path();
    if (error || !pos2gpu::TempFile::dir_is_ram_backed(io::path_text(path))) return {plots_per_worker};
    // Single k28 outputs average about 0.94 GiB. Budget a full 32 bits
    // per fragment, also covering the smaller supported plot sizes.
    pos2gpu::BenchmarkOutput output{plots_per_worker, uint64_t{4} << k, keep};
    auto const space = pos2gpu::TempFile::free_space(io::path_text(path), error);
    if (!error) {
        auto const files = space / output.ram_per_file;
        output.writer_limit = std::max<size_t>(1, files / (keep ? plots_per_worker : 1));
    }
    return output;
}

std::vector<pos2gpu::BatchEntry> build_bench_entries(
    int k, int strength, bool testnet, int count, std::string const& out_dir)
{
    std::vector<pos2gpu::BatchEntry> entries;
    entries.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count && !pos2gpu::cancel_requested(); ++i) {
        pos2gpu::BatchEntry e;
        e.k = k;
        e.strength = strength;
        e.plot_index = 0;
        e.collection = 0;
        e.testnet = testnet;
        pos2gpu::read_random_bytes(e.group_id.data(), e.group_id.size());
        e.plot_id = pos2gpu::plot_id_for_group(e.group_id, 0, 0);
        e.out_dir = out_dir;
        e.out_name = "bench-" + pos2gpu::plot_id_hex(e.group_id) + ".gplot";
        entries.push_back(std::move(e));
    }
    return entries;
}

bool finish_bench_file(BenchFile& file, bool keep)
{
    namespace io = group_grow::file_io;
    if (!file.published) return true;
    auto const path = io::path_text(file.path);
    io::Stat current{};
#ifdef _WIN32
    pos2gpu::PublishedPlotFile::Handle removal;
    if (file.published->guarded_file && !(keep && file.ready)) {
        // Deny another write or rename while checking and removing this original object.
        HANDLE guard = ::ReOpenFile(file.published->guarded_file.get(), GENERIC_READ | DELETE, FILE_SHARE_READ, 0);
        if (guard == INVALID_HANDLE_VALUE) {
            auto const error = std::system_category().message(int(::GetLastError()));
            if (io::inspect_link(file.path, &current, io::FileUse::ordinary) && errno == ENOENT) {
                file.published.reset();
                return true;
            }
            std::fprintf(stderr, "[bench] cannot reserve %s for removal: %s\n", path.c_str(), error.c_str());
            return false;
        }
        removal.reset(guard);
    }
#endif
    if (io::inspect_link(file.path, &current, io::FileUse::ordinary)) {
        if (errno == ENOENT) { file.published.reset(); return true; }
        std::fprintf(stderr, "[bench] cannot inspect %s: %s\n", path.c_str(), std::strerror(errno));
    } else if (!file.published->matches(current)) {
        std::fprintf(stderr, "[bench] preserving changed output: %s\n", path.c_str());
    } else if (keep && file.ready) {
        std::fprintf(stderr, "[bench] kept %s\n", path.c_str());
        return true;
    } else {
        std::error_code error;
#ifdef _WIN32
        if (removal) {
            FILE_DISPOSITION_INFO disposition{TRUE};
            if (!::SetFileInformationByHandle(removal.get(), FileDispositionInfo, &disposition, sizeof(disposition)))
                error = {int(::GetLastError()), std::system_category()};
        } else
#endif
            std::filesystem::remove(pos2gpu::private_storage_path(file.path), error);
        if (!error) { file.published.reset(); return true; }
        std::fprintf(stderr, "[bench] cannot remove %s: %s\n", path.c_str(), error.message().c_str());
    }
    return false;
}

bool finish_bench_files(BenchMeasurement& pass, bool keep)
{
    bool ok = true;
    for (auto& [name, file] : pass.files)
        if (!finish_bench_file(file, keep)) ok = false;
    if (ok) pass.files.clear();
    return ok;
}

bool run_bench_pass(
    BenchMeasurement& pass, int k, int strength, bool testnet, int count,
    std::string const& out_dir,
    pos2gpu::BatchOptions const& opts,
    std::size_t warmup_plots, bool keep_files, std::size_t workers)
{
    auto entries = build_bench_entries(k, strength, testnet, count, out_dir);
    pos2gpu::BatchOptions run_opts = opts;
    run_opts.skip_existing = false;
    run_opts.continue_on_error = false;
    run_opts.benchmark_output = benchmark_output(out_dir, k, keep_files, opts.benchmark_output.plots_per_worker);
    if (!keep_files) run_opts.temporary_output_writers = workers;
    pass.plot_sizes.reserve(entries.size());
    namespace io = group_grow::file_io;
    for (auto const& entry : entries)
        pass.files.emplace(entry.out_name, BenchFile{io::native_path(entry.out_dir) / io::native_path(entry.out_name), {}, false});
    std::mutex paths_mutex;
    run_opts.on_plot_visible = [&](pos2gpu::BatchEntry const& entry, pos2gpu::PublishedPlotFile file) {
        std::lock_guard lock(paths_mutex);
        pass.files.at(entry.out_name).published = std::move(file);
    };
    run_opts.on_plot_ready = [&](pos2gpu::BatchEntry const& entry) {
        std::lock_guard lock(paths_mutex);
        auto& file = pass.files.at(entry.out_name);
        if (!file.published) throw std::runtime_error("benchmark writer did not identify its published output");
        // The completion timestamp has already been recorded. Keep its native
        // byte count and release the exact durable object when retention is off.
        file.ready = true;
        pass.plot_sizes.push_back(static_cast<std::uint64_t>(file.published->info.st_size));
        if (!keep_files && !finish_bench_file(file, false))
            throw std::runtime_error("cannot release benchmark output " + io::path_text(file.path));
    };
    pass.result = pos2gpu::run_batch(entries, run_opts);
    if (pass.result.plots_failed || pass.result.plots_written != static_cast<std::size_t>(count)) {
        if (pass.result.plots_failed || !pos2gpu::cancel_requested())
            throw std::runtime_error("bench plotting pass failed");
        std::cerr << "[bench] interrupted after " << pass.result.plots_written << " of " << count << " plots\n";
        return false;
    }
    analyze_bench_run(pass, warmup_plots);
    return true;
}

// Expand `@argfile` tokens in argv. The convention is: any argv
// element starting with `@` is replaced by the whitespace-tokenised
// contents of the named file. Lines starting with `#` are ignored.
// Tilde expansion: a leading `~/` becomes $HOME/.
//
// Example ~/.xchplot2:
//     # default farmer public key + v2 Plot NFT + output dir
//     --farmer-pk 0a1b2c... (96 hex)
//     --pool-contract-address txch1abc...
//     --out /mnt/plots
//     --tier minimal
//
// Then: `xchplot2 plot @~/.xchplot2 --num 10`
std::vector<std::string> expand_argfiles(int argc, char* argv[])
{
    std::vector<std::string> out;
    out.reserve(argc);
    char const* home = std::getenv("HOME");
#ifdef _WIN32
    if (!home) home = std::getenv("USERPROFILE");
#endif
    auto resolve_path = [&](std::string p) -> std::string {
        if (home && p.size() >= 2 && p[0] == '~' && p[1] == '/') {
            return std::string(home) + p.substr(1);
        }
        return p;
    };
    bool group = argc > 1 && pos2gpu::is_group_command(argv[1]);
    bool literal = false;
    bool path_list = false;
    unsigned values = 0;
    auto append = [&](std::string token) {
        if (path_list && !token.starts_with('-')) {}
        else if (values) --values;
        else if (!literal) {
            path_list = group && pos2gpu::group_path_list_option(token);
            if (token == "--") literal = true;
            else if (group && !path_list) values = pos2gpu::group_option_values(token);
        }
        out.push_back(std::move(token));
        if (out.size() == 2) group = pos2gpu::is_group_command(out[1]);
    };
    for (int i = 0; i < argc; ++i) {
        std::string tok = argv[i];
        if (i == 0) { out.push_back(std::move(tok)); continue; }
        if (literal || values || (path_list && !tok.starts_with('-')) || tok.size() < 2 || tok[0] != '@') {
            append(std::move(tok));
            continue;
        }
        auto const path = resolve_path(tok.substr(1));
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open argument file '" + path + "'");
        std::string line;
        bool first = true;
        while (std::getline(in, line)) {
            if (first && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
            first = false;
            if (line.find('\0') != line.npos) throw std::runtime_error("unexpected NUL in argument file '" + path + "'");
            if (auto h = line.find('#'); h != std::string::npos) line = line.substr(0, h);
            std::istringstream is(line);
            std::string word;
            while (is >> word) append(std::move(word));
        }
        if (in.bad() || !in.eof()) throw std::runtime_error("cannot read argument file '" + path + "'");
    }
    return out;
}

bool group_value_option(std::string_view option)
{
    static constexpr std::string_view options[] = {
        "--backend", "--device", "--workers", "-j", "--batch-members",
        "--capacity-bytes", "--headroom-bytes", "--leave-free", "--temp-capacity-bytes", "--scratch-write-limit", "--destination-temp",
        "--construction", "--member-storage", "--window-bytes", "--checkpoint-bytes",
        "--io-overlap", "--generation-overlap", "--cache-release"
    };
    return option == "--compute" || option.starts_with("--compute-") || option.starts_with("--offer-") ||
        std::find(std::begin(options), std::end(options), option) != std::end(options);
}

// Automatic offers and explicit defaults must preserve single-member manifest semantics.
std::string group_executor_options(std::vector<std::string> const& options)
{
    std::map<std::string_view, std::string_view> effective;
    for (size_t i = 0; i < options.size(); i += 2) effective[options[i]] = options[i + 1];
    std::string names;
    for (auto const& [key, value] : effective) {
        if (key == "--compute" || key == "--compute-directory" || key == "--temp-dir" || key == "-t" ||
            (key == "--compute-local" && value == "on") || (key == "--offer-backend" && value == "auto")) continue;
        uint64_t bytes = 0;
        if ((key == "--offer-ram" || key == "--offer-vram") &&
            pos2gpu::parse_byte_size(std::string(value), bytes, false) && !bytes) continue;
        if ((key == "--offer-cpus" || key == "--offer-slots") && !value.empty() && value.find_first_not_of('0') == value.npos) continue;
        if (!names.empty()) names += ", ";
        names += key;
    }
    return names;
}

void check_ordinary_job_options(std::string_view tier, std::vector<std::string> const& options)
{
    if (tier == "pool")
        throw std::invalid_argument("--tier pool requires a grouped manifest. Use --tier auto for this single-member job");
    if (auto names = group_executor_options(options); !names.empty())
        throw std::invalid_argument("This manifest contains single-member plots. Remove " + names +
            " and the associated values. These options require a grouped manifest");
}

std::vector<std::string> group_arguments(std::vector<std::string> const& input)
{
    std::vector<std::string> result;
    for (size_t i = 0; i < input.size(); ++i) {
        auto key = input[i];
        if (key == "--") {
            result.insert(result.end(), input.begin() + i, input.end());
            break;
        }
        if (pos2gpu::group_path_list_option(key)) {
            result.push_back(key);
            while (i + 1 < input.size() && !input[i + 1].starts_with('-')) result.push_back(input[++i]);
            continue;
        }
        if (key == "--relocate" || key == "--harvester-log") {
            if (i + 2 >= input.size()) throw std::invalid_argument(key == "--relocate" ?
                "--relocate requires OLD and NEW paths" : "--harvester-log requires DIR and FILE");
            result.insert(result.end(), {key, input[i + 1], input[i + 2]});
            i += 2;
            continue;
        }
        if (key == "--max-host-ram" || key == "-M" || key == "--leave-free" ||
            (key.starts_with("--") && key.ends_with("-bytes")) ||
            key == "--offer-ram" || key == "--offer-vram" || key == "--compute-codec-ram") {
            if (++i == input.size()) throw std::invalid_argument(key + " requires a size");
            if ((key == "--compute-codec-ram" || key == "--checkpoint-bytes") && input[i] == "auto") {
                result.insert(result.end(), {key, "auto"}); continue;
            }
            uint64_t bytes = 0;
            bool const budget = key == "--max-host-ram" || key == "-M";
            if (!pos2gpu::parse_byte_size(input[i], bytes, budget))
                throw std::invalid_argument(key + " requires a byte count or a size such as 8G");
            if (budget && !bytes)
                throw std::invalid_argument(key + " requires a positive size such as 8G or 512M; group construction does not spill to min");
            result.insert(result.end(), {key, std::to_string(bytes)});
            continue;
        }
        result.push_back(key);
        // Copy option values verbatim. A path or credential named like an
        // option must never be interpreted as a second option here.
        if (pos2gpu::group_option_values(key) && i + 1 < input.size()) result.push_back(input[++i]);
    }
    return result;
}

bool group_commands_available()
{
#ifdef XCHPLOT2_GROUP_COMMANDS
    return true;
#else
    std::cerr << "Error: this build does not include grouped construction and shared compute\n";
    return false;
#endif
}

#ifdef XCHPLOT2_DESKTOP_COMMANDS
// Keep watching the node while a person types. Leave line editing and
// Ctrl+C to the foreground terminal. Never consume piped input here.
bool desktop_line_ready()
{
#ifdef _WIN32
    auto const input = ::GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode{}, count{};
    INPUT_RECORD records[256];
    if (!::GetConsoleMode(input, &mode) || !(mode & ENABLE_LINE_INPUT) ||
        !::PeekConsoleInputW(input, records, 256, &count)) return false;
    for (DWORD i = 0; i < count; ++i) {
        auto const& event = records[i];
        if (event.EventType == KEY_EVENT && event.Event.KeyEvent.bKeyDown &&
            event.Event.KeyEvent.wVirtualKeyCode == VK_RETURN) return true;
    }
    return false;
#else
    pollfd input{STDIN_FILENO, POLLIN, 0};
    return ::tcgetpgrp(STDIN_FILENO) == ::getpgrp() &&
        ::poll(&input, 1, 0) > 0 && (input.revents & POLLIN);
#endif
}

uint64_t desktop_available(char const* folder)
{
    try {
        if (folder) return std::filesystem::space(group_grow::file_io::native_path(folder)).available;
        auto const bound = group_grow::profile_detail::memory_bound();
        return bound.observed ? bound.available : 0;
    } catch (...) { return 0; }
}

bool desktop_text(std::string const& text, char* out, size_t cap)
{
    if (text.size() >= cap) return false;
    std::copy(text.begin(), text.end(), out);
    out[text.size()] = 0;
    return true;
}

bool desktop_path(char const* profile, bool create, char* out, size_t cap)
{
    try {
        auto const path = profile ? group_grow::farm_metadata_detail::account_state_directory(
            std::filesystem::path("market") / profile, create) : group_grow::profile_detail::find_chia_executable();
        return desktop_text(group_grow::file_io::path_text(path), out, cap);
    } catch (std::exception const& e) {
        std::cerr << "[market] " << e.what() << '\n';
        return false;
    }
}

size_t desktop_shell_path(char const* value, char* out, size_t cap)
{
    try {
        auto const path = std::filesystem::absolute(group_grow::file_io::native_path(value));
        auto const text = pos2gpu::shell_path(path);
        if (out && !desktop_text(text, out, cap)) return 0;
        return text.size() + 1;
    } catch (...) { return 0; }
}

bool market_directory_id(char const* folder, char const* expected, char* out, size_t cap)
{
    try {
        auto const id = group_grow::farm_metadata_detail::native_directory_identity(group_grow::file_io::native_path(folder));
        if (expected) return group_grow::farm_metadata_detail::same_directory_identity(expected, id);
        return desktop_text(id, out, cap);
    } catch (std::exception const& e) {
        std::cerr << "[market] " << e.what() << '\n';
        return false;
    }
}

bool market_running_fill(char const* folder, pos2gpu::FillOwnerInfo* out)
{
#ifdef XCHPLOT2_GROUP_COMMANDS
    try {
        *out = pos2gpu::running_fill(group_grow::file_io::native_path(folder), 256ull << 20);
        return true;
    } catch (std::exception const& e) {
        std::cerr << "[market] " << e.what() << '\n';
    }
#else
    (void)folder; (void)out;
#endif
    return false;
}

void* market_lan_start(MarketLanOptions const* input)
{
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
    try {
        group_grow::pool::DiscoveryOptions options;
        options.market_network = input->network;
        if (*input->interface_name) options.interfaces.emplace_back(input->interface_name);
        if (input->port) {
            options.role = "market";
            options.pool_id = input->pin;
            options.node_id = options.pool_id.substr(0, 32);
            options.name = input->name;
            options.listeners.push_back({input->host, input->port, {}});
        }
        auto lan = std::make_unique<group_grow::pool::ComputeDiscovery>(std::move(options));
        if (lan->status() == "LAN discovery active") return lan.release();
    } catch (std::exception const& e) {
        std::cerr << "[market] " << e.what() << '\n';
    }
#else
    (void)input;
#endif
    return nullptr;
}

size_t market_lan_read(void* handle, MarketLanEntry* entries, size_t capacity)
{
    size_t count = 0;
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
    try {
        for (auto const& service : static_cast<group_grow::pool::ComputeDiscovery*>(handle)->services()) {
            if (count == capacity) break;
            if (service.role != "market") continue;
            auto& entry = entries[count];
            if (!desktop_text(service.name, entry.name, sizeof(entry.name)) ||
                !desktop_text(service.endpoint.host, entry.host, sizeof(entry.host)) ||
                !desktop_text(service.pool_id, entry.pin, sizeof(entry.pin))) continue;
            entry.port = service.endpoint.port;
            ++count;
        }
    } catch (std::exception const& e) {
        std::cerr << "[market] " << e.what() << '\n';
    }
#else
    (void)handle; (void)entries; (void)capacity;
#endif
    return count;
}

void market_lan_stop(void* handle)
{
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
    delete static_cast<group_grow::pool::ComputeDiscovery*>(handle);
#else
    (void)handle;
#endif
}

bool market_plot_name(uint8_t const* id, uint8_t k, uint8_t strength, uint8_t collection,
                      uint16_t members, uint64_t timestamp, char* out, size_t cap)
{
    try {
        std::array<uint8_t, 32> group{};
        std::copy_n(id, group.size(), group.begin());
        auto const name = members > 1 || collection
            ? pos2gpu::group_plot_basename(group, strength, collection, members, std::time_t(timestamp))
            : pos2gpu::singleton_plot_basename(group, k, 0);
        return desktop_text(name, out, cap);
    } catch (...) { return false; }
}

uint64_t market_file_bytes(uint8_t k, uint8_t strength, uint16_t members)
{
    try {
        group_grow::FarmingConfig config;
        config.k = k;
        config.strength = strength;
        return uint64_t(std::ceil(group_grow::farming_detail::member_bytes(config) * members +
            group_grow::farming_detail::group_overhead(config)));
    } catch (...) { return 0; }
}

// The buyer needs room for the order. The provider keeps only one file
// until the buyer acknowledges it. Share sizing and placement with plan
// and batch instead of maintaining separate hardware rules in the market.
bool check_market_resources(char const* folder, char const* devices, char const* ram, char const* vram,
                            char const* format, uint8_t k, uint8_t strength, uint16_t members, uint32_t files)
{
    try {
        if (!format || pos2gpu::plot_format::current != format)
            throw std::runtime_error("This plotter cannot produce the market's plot format. Use a compatible build for this network.");
        pos2gpu::validate_plot_parameters(k, strength);
        long double const bytes = market_file_bytes(k, strength, members);
        if (!bytes) throw std::runtime_error("cannot estimate plot file size");
        auto const path = group_grow::file_io::native_path(folder);
        auto const available = std::filesystem::space(path).available;
        if (available < bytes * files + (16u << 20))
            throw std::runtime_error("Estimated output needs " + std::to_string(uint64_t(std::ceil(bytes * files / (1u << 20)))) +
                " MiB plus a 16 MiB reserve. " + folder + " has " + std::to_string(available >> 20) +
                " MiB free. Free space there" + (devices ? " or choose another temporary folder with --temp-dir." : "."));
        if (!devices) return true;
        pos2gpu::BatchOptions opts;
        if (!pos2gpu::parse_devices_arg(devices, opts))
            throw std::invalid_argument("invalid --devices selection. Try cpu or a GPU from " + pos2gpu::shell_program() + " devices");
        if (ram) {
            opts.has_max_host_ram = true;
            if (!pos2gpu::parse_byte_size(ram, opts.max_host_ram, true))
                throw std::invalid_argument("--max-host-ram expects a size such as 4GiB or min");
            if (members > 1 && !opts.max_host_ram)
                throw std::invalid_argument("group construction requires a positive --max-host-ram size. Use min only for single-member files");
        }
        auto& runtime = pos2gpu::plot_runtime_options();
        runtime.temp_directory = folder;
        if (vram) pos2gpu::set_plot_runtime_option("--max-vram", vram, runtime);
        std::string note;
        std::vector<std::string> rejected;
        auto const workers = pos2gpu::resolve_batch_devices(opts, k, strength, &note, &rejected, true);
        for (auto const& reason : rejected) std::cerr << "[market] " << reason << '\n';
        if (workers.empty()) throw std::runtime_error(note.empty() ? "no selected device is available. Try --devices cpu" : note);
        return true;
    } catch (std::exception const& e) {
        std::cerr << "[market] " << e.what() << '\n';
        return false;
    }
}
#endif

} // namespace

extern "C" int xchplot2_main(int argc, char* argv[])
{
#ifdef XCHPLOT2_GROUP_COMMANDS
    pos2gpu::install_farm_output_checks();
    auto const command_started = std::chrono::steady_clock::now();
#endif
    pos2gpu::plot_runtime_options() = {};
    pos2gpu::plot_runtime_options().program = argv[0];
    pos2gpu::install_cancel_signal_handlers();
#ifdef XCHPLOT2_DESKTOP_COMMANDS
    // A practice run, a phone check or a paid order must never inherit farm destinations,
    // credentials or default compute pool from the plotter's configuration.
    if (argc > 1 && (std::string_view(argv[1]) == "phone" || std::string_view(argv[1]) == "practice" ||
                     std::string_view(argv[1]) == "market")) {
#ifdef XCHPLOT2_GROUP_COMMANDS
        constexpr bool groups = true;
        constexpr auto browser = run_browser_worker;
#else
        constexpr bool groups = false;
        constexpr auto browser = nullptr;
#endif
        DesktopHost const host{[] { return pos2gpu::cancel_requested(); }, desktop_available, desktop_path,
            market_plot_name, check_market_resources, market_directory_id, desktop_line_ready, market_file_bytes, market_running_fill,
            market_lan_start, market_lan_read, market_lan_stop, desktop_shell_path, browser, [] { return XCHPLOT2_VERSION; }};
        auto const program = pos2gpu::shell_program(argv[0]);
        return xchplot2_desktop_command(argc - 1, argv + 1, program.c_str(), groups, &host);
    }
#endif
    // Direct help must remain available when a saved config needs repair.
    // Inspect only the first option here; command parsers handle later options
    // without mistaking their values or literal filenames for help requests.
    if (argc > 1 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h" ||
        std::string_view(argv[1]) == "--help-all")) {
        if (std::string_view(argv[1]) == "--help-all") print_usage(argv[0], std::cout);
        else print_commands(argv[0], std::cout);
        return 0;
    }
    if (argc > 2) {
        std::string_view const command = argv[1];
        if (has_command_help(command) && command_help(argv[0], command, argv[2])) return 0;
    }

    // Layer 1: TOML-subset config from `--config PATH` or
    // `~/.config/xchplot2/config.toml`. Schema:
    //   pre-header / [defaults] keys applied to every subcommand, in that order
    //   [batch] / [plot] / ...  per-subcommand overrides
    // Each key/value becomes a CLI flag and is injected into argv
    // BETWEEN the user's positional args and their flags so the
    // existing per-subcommand parsers see the same positional shape
    // and user-provided flags take precedence (last-wins).
    std::string config_path;
    int strip_argc = argc;
    std::vector<char*> argv_stripped;
    {
        argv_stripped.reserve(argc);
        bool group = argc > 1 && pos2gpu::is_group_command(argv[1]);
        bool literal = false;
        unsigned values = 0;
        for (int i = 0; i < argc; ++i) {
            std::string a = argv[i];
            if (values) --values;
            else if (!literal) {
                if (a == "--config") {
                    if (i + 1 >= argc || !*argv[i + 1]) {
                        std::cerr << "Error: --config requires a file path\n"; return 1;
                    }
                    config_path = argv[++i];
                    continue;
                }
                if (a == "--") literal = true;
                else if (group && i >= 2) values = pos2gpu::group_option_values(a);
            }
            argv_stripped.push_back(argv[i]);
            if (argv_stripped.size() == 2) group = pos2gpu::is_group_command(a);
        }
        strip_argc = static_cast<int>(argv_stripped.size());
    }
    if (strip_argc > 1 && (std::string_view(argv_stripped[1]) == "--version" || std::string_view(argv_stripped[1]) == "-V")) {
        if (strip_argc == 3 && std::string_view(argv_stripped[2]) == "--json") {
            // Inspect an extracted build without opening a driver or reading the
            // user's configuration. Both desktop packages use the same CLI name.
            std::cout << "{\"version\":"; write_json_text(std::cout, XCHPLOT2_VERSION);
            std::cout << ",\"revision\":"; write_json_text(std::cout, XCHPLOT2_REVISION);
            std::cout << ",\"gpu_build\":"; write_json_text(std::cout, pos2gpu::gpu_build);
            std::cout << ",\"tiers\":";
#ifdef XCHPLOT2_GROUP_COMMANDS
            write_json_text(std::cout, std::string(group_grow::gpu_tier_names));
            std::cout << ",\"group_commands\":true}\n";
#else
            write_json_text(std::cout, std::string(group_grow::streaming_tier_names));
            std::cout << ",\"group_commands\":false}\n";
#endif
            return 0;
        }
        std::cout << "xchplot2 " << XCHPLOT2_VERSION << " (" << XCHPLOT2_REVISION << ")\n";
        return 0;
    }
    auto help_at = [&](int i) {
        if (i >= strip_argc) return false;
        std::string_view const token = argv_stripped[i];
        return token == "--help" || token == "-h" || token == "--help-all";
    };
    // Previously installed workers and isolated GPU children use their saved launch arguments.
    bool const private_worker = strip_argc >= 4 && std::string_view(argv_stripped[1]) == "compute" &&
        std::string_view(argv_stripped[2]) == "worker" &&
        ((strip_argc == 5 && std::string_view(argv_stripped[3]) == "--directory") ||
         (strip_argc == 6 && std::string_view(argv_stripped[3]) == "--gpu-recovery-worker"));
    int first_option = 2;
    if (strip_argc > 2 && std::string_view(argv_stripped[1]) == "compute" &&
        !std::string_view(argv_stripped[2]).starts_with('-')) {
        first_option = 3;
        if (strip_argc > 3 && (std::string_view(argv_stripped[2]) == "service" ||
            std::string_view(argv_stripped[2]) == "plotting") &&
            !std::string_view(argv_stripped[3]).starts_with('-')) first_option = 4;
    }
    auto const requested_config = config_path;
    if (private_worker || help_at(1) || help_at(first_option)) {
        config_path.clear();
    } else if (config_path.empty()) {
        auto const base = pos2gpu::user_config_directory();
        if (!base.empty()) {
            auto const path = base / "config.toml";
            std::error_code error;
            auto const status = std::filesystem::symlink_status(path, error);
            if (error && error != std::errc::no_such_file_or_directory) {
                std::cerr << "Error: checking " << path << ": " << error.message() << "\n";
                return 1;
            }
            if (std::filesystem::exists(status)) config_path = path.string();
        }
    }
    std::vector<std::string> expanded;
    try {
        expanded = expand_argfiles(strip_argc, argv_stripped.data());
    } catch (std::exception const& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    std::vector<std::string> config_tokens;
    pos2gpu::GroupCommandDefaults group_defaults;
    size_t chia_paths_layer = 0, reader_layer = 0;
    if (!config_path.empty()) {
        std::map<std::string, std::vector<pos2gpu::config_detail::Argument>> configured;
        std::map<std::string, std::optional<uint64_t>> delete_ahead;
        try {
            auto cfg = pos2gpu::ConfigFile::load(config_path);
            for (auto const& section : cfg.all_sections())
                if (!known_config_section(section))
                    throw std::invalid_argument(config_path + ": unknown configuration section [" + section +
                        "]; use [defaults] or a command section such as [fill]");
            auto read_section = [&](std::string const& section) {
                for (auto const& [key, value] : cfg.section_view(section)) {
                    try {
                        auto argument = pos2gpu::config_detail::argument(cfg, section, key, value);
                        if (pos2gpu::replot_delete_ahead_option(argument.flag)) {
                            if (delete_ahead.contains(section)) throw std::invalid_argument("set replot-delete-ahead only once per section");
                            delete_ahead[section] = pos2gpu::replot_delete_ahead_limit(argument.flag, *argument.value);
                            continue;
                        }
                        configured[section].push_back(std::move(argument));
                    } catch (std::exception const& error) {
                        throw std::invalid_argument(config_path + ": " + (section.empty() ? "top-level" : "[" + section + "]") +
                            " " + key + ": " + error.what());
                    }
                }
                // A table has no option order. An inventory left in the
                // same table must not switch a disabled migration back on.
                auto& options = configured[section];
                auto disabled = std::find_if(options.begin(), options.end(), [](auto const& arg) { return arg.flag == "--no-replot"; });
                if (disabled != options.end()) std::rotate(disabled, std::next(disabled), options.end());
            };
            read_section("");
            for (auto const& section : cfg.all_sections()) read_section(section);
        } catch (std::exception const& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            return 1;
        }
        std::vector<std::string> sections{"", "defaults"};
        if (expanded.size() >= 2) sections.push_back(expanded[1]);
        bool pool_command = false, enrollment = false, picker = false, explicit_selector = false;
        auto selects_pool = [&](std::string_view flag) {
            return flag == "pool" || (enrollment && (flag == "invitation" || flag == "broker"));
        };
        if (expanded.size() >= 3 && expanded[1] == "compute") {
            auto const& command = expanded[2];
            sections.push_back("compute." + command);
            size_t position = 3;
            std::string_view action;
            if (command == "plotting" && expanded.size() > position && !expanded[position].starts_with('-')) {
                action = expanded[position++];
                sections.push_back("compute.plotting." + std::string(action));
            }
            enrollment = command == "join" || action == "add-pool";
            picker = enrollment || action == "remove-pool";
            pool_command = picker || command == "configure" || command == "leave" || command == "status" ||
                command == "pause" || command == "drain" || command == "resume";
            while (pool_command && position < expanded.size()) {
                std::string_view key = expanded[position++];
                if ((picker && !key.starts_with('-')) || (key.starts_with("--") && selects_pool(key.substr(2)))) {
                    explicit_selector = true;
                    break;
                }
                if (picker && (key == "--tui" || key == "--no-tui")) explicit_selector = key == "--tui";
                if (key != "--background" && key != "--no-background" && key != "--no-discovery")
                    position += pos2gpu::group_option_values(key);
            }
        }
        // These controls can start an idle writer. Inherit the fill's
        // exclusions without bringing along its destinations or credentials.
        if (sections.back() == "resume" || sections.back() == "retire")
            for (auto const& argument : configured["fill"])
                if (argument.flag == "--exclude-destination") configured[sections.back()].push_back(argument);
        if (sections.back() == "resume") {
            // A policy-only resume can release a live migration. Retain the
            // same protections as fill without inheriting a fresh action.
            pos2gpu::FarmOptionScope policy("fill");
            for (auto const* section : {"", "defaults", "fill"}) {
                for (auto const& argument : configured[section]) {
                    policy.select(argument.flag);
                    if (!argument.flag.starts_with("--replot-") || !argument.value) continue;
                    if (argument.flag == "--replot-source-root")
                        std::erase_if(group_defaults.resume_checks, [](auto const& check) { return check.first == "--replot-source-root"; });
                    group_defaults.resume_checks.emplace_back(argument.flag, *argument.value);
                }
            }
            group_defaults.replot_disabled = policy.replot_disabled;
        }
        for (auto const& section : sections)
            if (section != sections.back())
                std::erase_if(configured[section], [&](auto const& argument) {
                    return !pos2gpu::config_detail::accepts(sections.back(), argument);
                });
        auto pool_selector = [&](pos2gpu::config_detail::Argument const& argument) {
            return (picker && argument.flag == "--tui") || selects_pool(std::string_view(argument.flag).substr(2));
        };
        std::optional<std::string> selector_section;
        if (pool_command && !explicit_selector)
            for (auto const& section : sections)
                for (auto const& argument : configured[section])
                    if (pool_selector(argument)) selector_section = section;
        std::optional<pos2gpu::FarmOptionScope> farm_scope;
        // Resolve additive farm choices before opening any path list. A
        // command can select a job and independently narrow an action or
        // the roots eligible for retirement within that job.
        enum class Selection { job, destination, source, other };
        auto farm_selection = [&](std::string_view key) {
            if (key == "--destination") return Selection::destination;
            if (key == "--replot-source-root") return Selection::source;
            if (key.empty() || key == "--manifest" || key == "--from-plan" || key == "-F" ||
                key == "--paths-from" || key == "--paths0-from" || key == "--discover-drives" ||
                key == "--mounts-under" || key == "--relocate") return Selection::job;
            // A replot needs its reader inventory even when the operator
            // supplies additional destination directories.
            if (!farm_scope->replot && (key == "--discover-farm" || key == "--farm-config"))
                return Selection::job;
            return Selection::other;
        };
        std::map<Selection, std::string_view> farm_sections;
        bool explicit_farm_mode = false;
        auto const& command = sections.back();
        std::map<std::string_view, size_t> selections;
        std::optional<size_t> local_only;
        auto select = [&](size_t layer, std::string_view key, std::string_view value) {
            if (key == "--chia-root" || key == "--chia-executable") chia_paths_layer = layer;
            if (key == "--harvester" || key == "--pace" || key == "--no-replot") reader_layer = layer;
            auto name = pos2gpu::config_detail::selection(key, command);
            if (name.empty()) return;
            selections[name] = layer;
            if (name == "compute") {
                if (value == "off") local_only = layer;
                else local_only.reset();
            }
        };
        if (pos2gpu::is_group_command(command)) farm_scope.emplace(command);
        auto const changes_membership = [](std::string_view key) {
            return key == "--extend" || key == "--update" || key == "--cancel-update" || key == "--relocate";
        };
        auto const creates_action = [&](std::string_view key) {
            return key == "--resume" || key == "--replot" || changes_membership(key) ||
                key == "--allow-missing" || key == "--resource-setting";
        };
        bool inherit_action = false;
        for (size_t layer = 0; layer < sections.size(); ++layer) {
            for (auto const& argument : configured[sections[layer]]) {
                if (farm_scope) {
                    farm_scope->select(argument.flag);
                    inherit_action |= creates_action(argument.flag) || argument.flag == "--replot-inventory" ||
                        argument.flag == "--replot-objective";
                }
                select(layer, argument.flag, argument.value ? std::string_view(*argument.value) : std::string_view{});
            }
        }
        pos2gpu::FarmOptionScope requested(command);
        std::set<std::string_view> requested_keys;
        std::string_view first_path;
        bool saved_plan = false, resuming = false, repair = false, membership = false;
        for (size_t i = 2; i < expanded.size(); ++i) {
            std::string_view const key = expanded[i];
            if (key == "--") {
                if (i + 1 < expanded.size()) {
                    requested_keys.insert("");
                    if (first_path.empty()) first_path = expanded[i + 1];
                }
                break;
            }
            if (key.starts_with('-'))
                select(sections.size(), key, i + 1 < expanded.size() ? std::string_view(expanded[i + 1]) : std::string_view{});
            if (farm_scope) {
                requested_keys.insert(key.starts_with('-') ? key : "");
                if (!key.starts_with('-') && first_path.empty()) first_path = key;
                requested.select(key);
                farm_scope->select(key);
                if (pos2gpu::group_path_list_option(key)) {
                    while (i + 1 < expanded.size() && !expanded[i + 1].starts_with('-')) ++i;
                } else i += pos2gpu::group_option_values(key);
            } else i += pos2gpu::config_detail::option_values(key, command);
        }
        if (farm_scope) {
            explicit_farm_mode = requested.status || requested.action || requested.inspection();
            if (explicit_farm_mode) {
                requested.live = farm_scope->live;
                farm_scope = requested;
            }
            // A saved review supplies its own action. An explicit --replot
            // still gives a positional file its legacy inventory meaning.
            if ((command == "plan" || command == "fill") && !explicit_farm_mode && !requested.replot) {
                repair = requested_keys.contains("--repair-only") || requested_keys.contains("--repair-damaged");
                membership = std::any_of(requested_keys.begin(), requested_keys.end(), changes_membership);
                resuming = repair || membership || requested_keys.contains("--resume") ||
                    requested_keys.contains("-r") || requested_keys.contains("--manifest");
                saved_plan = requested_keys.contains("--from-plan") || requested_keys.contains("-F");
                if (!saved_plan && inherit_action && !first_path.empty()) {
                    try {
                        auto const path = group_grow::file_io::native_path(std::string(first_path));
                        if (std::filesystem::is_regular_file(path)) {
                            saved_plan = !farm_scope->replot;
                            if (!saved_plan) {
                                auto const header = group_grow::farm::inventory_detail::saved_plan_header(path);
                                saved_plan = header.starts_with("ordinary-group-farming-preview-v") ||
                                             header.starts_with("ordinary-group-replot-");
                            }
                        }
                    } catch (std::exception const& e) {
                        std::cerr << '[' << command << "] Cannot check " << first_path << ": " << e.what() << '\n';
                        return 2;
                    }
                }
                if (saved_plan || resuming) farm_scope->replot = false;
            }
            std::optional<std::string_view> configured_review;
            for (auto const& section : sections) {
                // A resume can release a live migration. Look up its deletion
                // ceiling in [fill] without inheriting the fill's destinations.
                if (!farm_scope->inspection() && !farm_scope->status &&
                    (command == "plan" || command == "fill" || command == "resume")) {
                    auto const cap = delete_ahead.find(section == "resume" ? "fill" : section);
                    if (cap != delete_ahead.end()) group_defaults.replot_delete_ahead = cap->second;
                }
                for (auto const& argument : configured[section]) {
                    if (argument.flag == "--from-plan" || argument.flag == "-F") configured_review = section;
                    if (auto const selection = farm_selection(argument.flag); selection != Selection::other)
                        farm_sections[selection] = section;
                }
            }
            for (auto const key : requested_keys) farm_sections.erase(farm_selection(key));
            if (auto it = farm_sections.find(Selection::job); it != farm_sections.end() && configured_review == it->second)
                saved_plan = true;
        }
        // A higher-priority pool selection replaces the earlier ID, invitation or picker.
        for (size_t layer = 0; layer < sections.size(); ++layer) {
            auto const& section = sections[layer];
            for (auto const& argument : configured[section]) {
                if (pool_command && section != selector_section && pool_selector(argument)) continue;
                if (auto name = pos2gpu::config_detail::selection(argument.flag, command);
                    !name.empty() && selections.at(name) != layer) continue;
                if (local_only && layer < *local_only && pos2gpu::config_detail::connection_option(argument.flag))
                    continue;
                if (farm_scope) {
                    // Keep exclusions, deletion ceilings and explicit refusals.
                    // Only inherited requests for another action are displaced.
                    if (saved_plan && creates_action(argument.flag)) continue;
                    if ((repair || membership) && changes_membership(argument.flag)) continue;
                    if (membership && argument.flag == "--allow-missing") continue;
                    if ((repair || membership) && (argument.flag == "--alternative" || argument.flag == "--upgrade-job" ||
                        argument.flag == "--revalidate")) continue;
                    if ((saved_plan || resuming) && (argument.flag == "--discover-farm" || argument.flag == "--farm-config" ||
                        argument.flag == "--replot" || argument.flag == "--resource-setting" || argument.flag == "--save-profile")) continue;
                    if (!farm_scope->status && (argument.flag == "--watch" || argument.flag == "--inspect" ||
                        argument.flag == "--live" || argument.flag == "--timeout-ms")) continue;
                    if (farm_scope->replot_disabled && (argument.flag.starts_with("--replot-") ||
                        (!farm_scope->inventory && (argument.flag == "--farm-adapter" ||
                        argument.flag == "--farm-adapter-timeout-ms" || argument.flag == "--resource-setting")))) continue;
                    if ((saved_plan || resuming) && argument.flag == "--replot-inventory") {
                        group_defaults.replay_inventory = *argument.value;
                        continue;
                    }
                    if ((saved_plan || !farm_scope->replot) && argument.flag == "--replot-objective") {
                        if (!farm_scope->status && !farm_scope->inspection() && *argument.value == "continuity")
                            group_defaults.replot_delete_ahead = 0;
                        continue;
                    }
                    if (auto const selection = farm_selection(argument.flag); selection != Selection::other) {
                        auto const found = farm_sections.find(selection);
                        if (found == farm_sections.end() || found->second != section) continue;
                    }
                    if ((argument.flag == "--compare" || argument.flag == "--no-compare") &&
                        (farm_scope->status || farm_scope->inspection() || farm_scope->replot)) continue;
                    if (auto mode = farm_scope->configured_mode(argument.flag)) {
                        if (explicit_farm_mode || !*mode) continue;
                    } else if (farm_scope->restriction(argument.flag)) continue;
                    if (argument.flag == "--save-plan") {
                        group_defaults.save_plan = *argument.value;
                        continue;
                    }
                }
                config_tokens.push_back(argument.flag);
                if (argument.value) config_tokens.push_back(*argument.value);
            }
        }
    }

    if (!config_tokens.empty()) {
        auto where = std::find_if(expanded.begin() + std::min<size_t>(2, expanded.size()), expanded.end(),
            [](auto const& argument) { return argument.size() > 1 && argument.starts_with('-'); });
        expanded.insert(where, config_tokens.begin(), config_tokens.end());
    }
    std::vector<char*> argv_owned;
    argv_owned.reserve(expanded.size());
    for (auto& s : expanded) argv_owned.push_back(s.data());
    argc = static_cast<int>(argv_owned.size());
    argv = argv_owned.data();

    if (argc < 2) {
        print_commands(argv[0]);
        return 1;
    }

    std::string mode = argv[1];

    if (mode == "--help" || mode == "-h" || mode == "--help-all") {
        if (mode == "--help-all") print_usage(argv[0], std::cout);
        else print_commands(argv[0], std::cout);
        return 0;
    }
    if (pos2gpu::is_group_command(mode)) {
        if (!group_commands_available()) return 1;
#ifdef XCHPLOT2_GROUP_COMMANDS
        try {
            group_defaults.config_path = requested_config;
            group_defaults.inherited_chia_paths = reader_layer > chia_paths_layer;
            return pos2gpu::run_group_command(argv[0], mode, group_arguments({expanded.begin() + 2, expanded.end()}), command_started,
                group_defaults);
        } catch (std::exception const& error) {
            std::cerr << '[' << mode << "] " << error.what() << '\n'; return 1;
        }
#endif
    }
    if (mode == "compute") {
        bool help = false;
        for (int i = 2; i < argc; ++i) {
            std::string_view const option = argv[i];
            if (option == "--help" || option == "-h" || option == "--help-all") { help = true; break; }
            if (option != "--verbose" && option != "-v" && option != "--no-verbose" &&
                option != "--quiet" && option != "-q" && option != "--no-quiet") break;
        }
        if (argc < 3 || help) {
            auto const program = pos2gpu::shell_program(argv[0]);
            std::cout << "Usage: " << program << " compute COMMAND [OPTIONS]\n"
                      << "  create     Create a pool and start its broker on this machine\n"
                      << "  invite     Create a private invitation for another machine\n"
                      << "  join       Lend this machine to a pool. Add --background to keep lending at login\n"
                      << "  leave      Finish accepted work and stop lending\n"
                      << "  plotting add-pool / remove-pool  Choose which pools supply workers to your plots\n"
                      << "  discover   List nearby and saved pools, or choose a pool ID with --tui\n"
                      << "  approve / deny  Review membership requests on the signing broker\n"
                      << "  configure  Save resource, network and dedicated broker defaults\n"
                      << "  firewall   Print firewall commands for permitted peers\n"
                      << "  status     Show live workers, plotting jobs and tasks. Add --tui to watch a worker\n"
                      << "  pause / drain / resume  Control this machine's running worker\n"
                      << "  service    Manage a background worker or broker\n"
                      << "  members / revoke  Inspect or revoke pool membership\n"
                      << "  renew-request / renew-sign / renew-import  Rotate a node's credentials\n"
                      << "  policy-export / policy-import  Synchronize signed membership offline\n"
                      << "  broker  Schedule shared compute tasks for plotting jobs\n"
                      << "Use " << program << " compute COMMAND --help for connection and resource options.\n";
            return argc < 3 ? 1 : 0;
        }
        if (!group_commands_available()) return 1;
#ifdef XCHPLOT2_GROUP_COMMANDS
        try {
            std::vector<std::string> values(expanded.begin() + 2, expanded.end());
            std::vector<char*> arguments; for (auto& value : values) arguments.push_back(value.data());
            if (values.front() == "broker") return pos2gpu::run_compute_broker(int(arguments.size()), arguments.data());
            // Older generated services and isolated GPU children use the original process entry.
            if (values.front() == "join" || values.front() == "leave" || private_worker)
                return pos2gpu::run_compute_worker(int(arguments.size()), arguments.data(), argv[0]);
            if (values.front() == "service") return pos2gpu::run_compute_service(int(arguments.size()), arguments.data());
            if (values.front() == "firewall") return pos2gpu::run_compute_firewall(int(arguments.size()), arguments.data());
            if (values.front() == "discover") return pos2gpu::run_compute_discover(int(arguments.size()), arguments.data());
            if (values.front() == "approve" || values.front() == "deny") return pos2gpu::run_compute_approval(int(arguments.size()), arguments.data());
            if (values.front() == "status" || values.front() == "pause" || values.front() == "drain" || values.front() == "resume")
                return pos2gpu::run_compute_status(int(arguments.size()), arguments.data());
            if (values.front() == "members" || values.front() == "revoke" || values.front().starts_with("renew-") || values.front().starts_with("policy-"))
                return pos2gpu::run_compute_membership(int(arguments.size()), arguments.data());
            return pos2gpu::run_compute_pool_command(int(arguments.size()), arguments.data());
        } catch (std::exception const& error) { std::cerr << "compute: " << error.what() << '\n'; return 1; }
#endif
        return 1;
    }

    if (mode == "doctor") {
        try {
            return pos2gpu::doctor::run(std::span<std::string const>(expanded).subspan(2),
                [&](std::string_view option) { return command_help(argv[0], mode, option); });
        } catch (std::exception const& e) {
            std::cerr << "[doctor] " << e.what() << '\n'; return 1;
        }
    }
    if (mode == "devices") {
        bool verbose = false, quiet = false, json = false;
        for (int i = 2; i < argc; ++i) {
            std::string_view const option = argv[i];
            if (command_help(argv[0], mode, option)) return 0;
            if (option == "--verbose" || option == "-v") verbose = true;
            else if (option == "--no-verbose") verbose = false;
            else if (option == "--quiet" || option == "-q") quiet = true;
            else if (option == "--no-quiet") quiet = false;
            else if (option == "--json") json = true;
            else if (option == "--no-json") json = false;
            else { std::cerr << "Error: unknown argument: " << option << '\n'; return 1; }
        }
        if (quiet && verbose) {
            std::cerr << "Error: -q/--quiet and -v/--verbose are mutually exclusive\n"; return 1;
        }
        if (verbose && !json) std::printf("GPU build: %s\n", pos2gpu::gpu_build);
        // Use the same GPU ordinals and CPU nodes as --devices.
        auto devices = pos2gpu::list_gpu_devices();
        auto const cpu_nodes = pos2gpu::available_numa_nodes();
        if (json) {
            auto const memory = group_grow::profile_detail::memory_bound();
            std::cout << "{\"gpu_build\":"; write_json_text(std::cout, pos2gpu::gpu_build);
            std::cout << ",\"host_bytes\":" << (memory.observed ? std::to_string(memory.capacity) : "null")
                      << ",\"free_host_bytes\":" << (memory.observed ? std::to_string(memory.available) : "null")
                      << ",\"devices\":[";
            bool comma = false;
            for (auto const& d : devices) {
                if (comma) std::cout << ',';
                comma = true;
                std::cout << "{\"kind\":\"gpu\",\"id\":"; write_json_text(std::cout, pos2gpu::device_label(int(d.id)));
                std::cout << ",\"name\":"; write_json_text(std::cout, d.name);
                std::cout << ",\"physical\":"; write_json_text(std::cout, d.physical_identity);
                std::cout << ",\"backend\":"; write_json_text(std::cout, d.backend);
                std::cout << ",\"vram_bytes\":" << d.vram_bytes
                          << ",\"free_bytes\":" << (d.free_memory_bytes ? std::to_string(*d.free_memory_bytes) : "null")
                          << ",\"unified\":" << (d.host_unified_memory ? (*d.host_unified_memory ? "true" : "false") : "null")
                          << ",\"automatic\":" << (d.auto_dispatchable ? "true" : "false") << ",\"error\":";
                write_json_text(std::cout, d.plotting_error);
                std::cout << '}';
            }
            for (auto const& node : cpu_nodes) {
                if (comma) std::cout << ',';
                comma = true;
                std::cout << "{\"kind\":\"cpu\",\"backend\":\"native\",\"id\":";
                write_json_text(std::cout, pos2gpu::device_label(pos2gpu::cpu_device_id(node.node_id)));
                std::cout << ",\"node\":" << node.node_id << ",\"threads\":"
                          << (node.cpus.empty() ? pos2gpu::available_cpu_threads() : node.cpus.size()) << '}';
            }
            std::cout << "]}\n";
            return 0;
        }
        // "1 CPU" was hard-coded, which a multi-socket host makes a lie — it
        // gets one selectable row per node, and the header has to count them.
        if (!quiet) std::printf("Visible devices (%zu GPU + %zu CPU node%s):\n",
                    devices.size(), cpu_nodes.size(),
                    cpu_nodes.size() == 1 ? "" : "s");
        for (auto const& d : devices) {
            std::size_t vram_mb =
                static_cast<std::size_t>(d.vram_bytes / (1024ull * 1024ull));
#ifdef XCHPLOT2_NATIVE_CUDA
            constexpr char sort_hint[] = "CUB";
#else
#ifdef XCHPLOT2_HAVE_CUB
            char const* sort_hint = d.is_cuda_backend ? "CUB" : "SYCL";
#else
            char const* sort_hint = "SYCL";
#endif
#endif
            // One tag column shared with the CPU rows below, wide enough for the
            // longest tag either side prints ("[cpu0]"). The old hard-coded
            // "[%zu]   " also silently shunted the name column right on any host
            // with a two-digit GPU id.
            std::string const tag = "[" + std::to_string(d.id) + "]";
            // A tiny iGPU is still targetable by explicit index, but auto
            // dispatch (--devices gpu/all, zero-config) skips it — say so.
            char const* auto_note = d.requires_explicit_index ? "  (integrated Intel Level Zero requires an explicit index. Select CPU for production)" :
                !d.free_memory_bytes ? "  (no matching free-memory counter for plotting)" :
                d.auto_dispatchable ? "" : "  (auto-dispatch skips this — explicit --devices only)";
            char const* memory_label = "VRAM";
            if (d.host_unified_memory.value_or(false))
                memory_label = d.backend == "metal" ? "unified GPU working set" : "shared GPU memory";
            std::printf("  %-7s%-32s %5zu MiB %s", tag.c_str(), d.name.c_str(), vram_mb, memory_label);
            if (!quiet) std::printf("  --devices %s", pos2gpu::device_label(int(d.id)).c_str());
            if (verbose) std::printf("  backend=%s CUs=%u sort:%s physical=%s", d.backend.c_str(), d.cu_count, sort_hint,
                d.physical_identity.empty() ? "unknown" : d.physical_identity.c_str());
            else if (!quiet && devices.size() > 1 && !d.physical_identity.empty()) std::printf("  %s", d.physical_identity.c_str());
            if (verbose && d.free_memory_bytes)
                std::printf("  free=%zu MiB", std::size_t(*d.free_memory_bytes >> 20));
            if (d.plotting_error.empty()) std::printf("%s\n", auto_note);
            else std::printf("  (%s)\n", d.plotting_error.c_str());
        }
        // One row per CPU node, because those are the ids --devices accepts.
        // The CPU probe returns 0 when it cannot determine the count
        // (rare), in which case print "?".
        unsigned const threads = pos2gpu::available_cpu_threads();
        for (auto const& node : cpu_nodes) {
            // An empty cpu list means the kernel had no NUMA sysfs and
            // available_numa_nodes synthesised a node meaning "the machine" — so the
            // machine's thread count is the honest answer. (A single-socket host
            // with CONFIG_NUMA does list its cpus, and lands here with the same
            // number by a different route.)
            std::size_t const node_threads =
                node.cpus.empty() ? threads : node.cpus.size();
            std::string const tag = "[" + pos2gpu::device_label(
                pos2gpu::cpu_device_id(node.node_id)) + "]";
            std::string const name = cpu_nodes.size() > 1
                ? "Host CPU plotter (NUMA node " + std::to_string(node.node_id) + ")"
                : std::string("Host CPU plotter");
            if (node_threads == 0) {
                std::printf("  %-7s%-32s ? threads", tag.c_str(), name.c_str());
            } else {
                std::printf("  %-7s%-32s %zu threads", tag.c_str(), name.c_str(), node_threads);
            }
            if (verbose) std::printf("  backend=native");
            std::printf("\n");
        }
        if (devices.empty() && !quiet) {
            std::printf("\nNo GPU devices visible. CPU plotting remains available; use -v for driver diagnostics.\n");
        }
        if (devices.empty() && verbose) {
#ifdef XCHPLOT2_NATIVE_CUDA
            auto const inventory = pos2gpu::list_cuda_devices();
            if (!inventory.error.empty()) std::printf("CUDA driver: %s\n", inventory.error.c_str());
            std::printf("Check the NVIDIA driver and CUDA_VISIBLE_DEVICES. Use --devices cpu for CPU plotting.\n");
#else
            std::printf("\nNo GPU devices visible to AdaptiveCpp / SYCL.\n"
#ifdef _WIN32
                        "Check your Intel, AMD, or NVIDIA graphics driver in Device Manager,\n"
                        "keep the complete release bin directory together, and check\n"
                        "ACPP_VISIBILITY_MASK. GPU toolkits are not required by the release.\n"
#else
                        "Check rocminfo / nvidia-smi, ACPP_VISIBILITY_MASK, and that the\n"
                        "relevant SYCL backend was built into AdaptiveCpp.\n"
#endif
                        "The CPU plotter is always available via `--devices cpu` or `--cpu`.\n");
#endif
        } else if (verbose) {
            std::printf("\nUse `--devices gpu0` (or bare `0`) for the current index,\n"
                        "     `--devices pci:DOMAIN:BUS:DEVICE.FUNCTION` to select the same PCI slot,\n"
                        "     `--devices gpu` for every plottable GPU (tiny iGPUs skipped),\n"
                        "     `--devices cpu` for every CPU node (opt-in),\n"
                        "     `--devices cpu0` for one CPU node,\n"
                        "     `--devices all` for every GPU + every CPU node,\n"
                        "  or any comma combination (e.g. `0,2,cpu`).\n"
                        "--devices names DEVICES; `--cpu-workers N` sets how many\n"
                        "plots run on each CPU node.\n");
        }
        if (!quiet && !verbose) std::printf("Use --devices with a listed ID, gpu, cpu, or all on plotting commands.\n");
        if (!quiet && devices.size() > 1) std::printf("System monitors can number GPUs differently. Match the model or PCI address.\n");
        return 0;
    }

    if (mode == "bench") {
        int k = pos2gpu::plot_format::farming_k;
        int strength = 2;
        int measured = 10;
        int warmup = 1;
        bool keep = false;
        bool json = false;
        bool compute_only = false;
        bool testnet = false;
        std::string out_dir = ".";
        std::string devices_requested;
        double target_size_tib = -1.0;
        pos2gpu::BatchOptions opts{};
        int progress_tri = -1;

        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (command_help(argv[0], mode, a)) return 0;
            if (pos2gpu::plot_runtime_option(a)) { if (!read_runtime_option(i, argc, argv)) return 1; continue; }
            auto need = [&](int more) -> bool {
                if (i + more >= argc) {
                    std::cerr << "Error: " << a << " requires " << more << " arg(s)\n";
                    return false;
                }
                return true;
            };
            if      ((a == "--k" || a == "-k") && need(1)) { if (!parse_integer_arg(argv[++i], k, a)) return 1; }
            else if ((a == "--strength" || a == "-s") && need(1)) { if (!parse_integer_arg(argv[++i], strength, a)) return 1; }
            else if ((a == "--num" || a == "-n") && need(1)) { if (!parse_integer_arg(argv[++i], measured, a)) return 1; }
            else if (a == "--warmup" && need(1)) { if (!parse_integer_arg(argv[++i], warmup, a)) return 1; }
            else if ((a == "--out" || a == "-o") && need(1)) out_dir = argv[++i];
            else if (a == "--json") json = true;
            else if (a == "--no-json") json = false;
            else if (a == "--keep") keep = true;
            else if (a == "--no-keep") keep = false;
            else if (a == "--compute-only") compute_only = true;
            else if (a == "--no-compute-only") compute_only = false;
            else if (a == "--quiet" || a == "-q") opts.quiet = true;
            else if (a == "--no-quiet") opts.quiet = false;
            else if (a == "--testnet" || a == "-T") {
                std::cerr << "Error: Omit --testnet or -T. The current plot format already works on testnet11.\n";
                return 1;
            }
            else if (a == "--no-testnet") testnet = false;
            else if (a == "--target-size" && need(1)) {
                std::string const value = argv[++i];
                char* end = nullptr;
                errno = 0;
                target_size_tib = std::strtod(value.c_str(), &end);
                if (end == value.c_str() || end != value.c_str() + value.size() ||
                    errno == ERANGE || !std::isfinite(target_size_tib) || target_size_tib <= 0.0) {
                    std::cerr << "Error: --target-size must be > 0 TiB\n";
                    return 1;
                }
            }
            else if (a == "-v" || a == "--verbose") opts.verbose = true;
            else if (a == "--no-verbose") opts.verbose = false;
            else if (a == "--progress") progress_tri = 1;
            else if (a == "--no-progress") progress_tri = 0;
            // CPU is opt-in. --cpu asks for it on every node without naming
            // --devices; it says nothing about HOW MANY, so it never disturbs an
            // explicit --cpu-workers N in either direction.
            else if (a == "--cpu") { opts.cpu_opt_in = true; if (opts.cpu_workers == 0) opts.cpu_workers = pos2gpu::kCpuWorkersAuto; }
            else if (a == "--no-cpu") { opts.cpu_opt_in = false; opts.cpu_workers = 0; }
            else if (a == "--cpu-workers" && need(1)) {
                if (!parse_cpu_workers_arg(argv[++i], opts)) return 1;
            }
            else if (a == "--shard-plot") opts.shard_plot = true;
            else if (a == "--no-shard-plot") opts.shard_plot = false;
            else if (a == "--pipeline-plot") opts.pipeline_plot = true;
            else if (a == "--no-pipeline-plot") opts.pipeline_plot = false;
            else if (a == "--tier" && need(1)) {
                std::string t = argv[++i];
                if (t == "pool" || !group_grow::valid_gpu_tier(t)) {
                    std::cerr << "Error: --tier expects " << pos2gpu::gpu_tier_help(group_grow::streaming_tier_names) << "\n";
                    return 1;
                }
                opts.streaming_tier = (t == "auto") ? "" : t;
            }
            else if ((a == "--max-host-ram" || a == "-M") && need(1)) {
                std::uint64_t b = 0;
                if (!pos2gpu::parse_byte_size(argv[++i], b, true)) {
                    std::cerr << "Error: --max-host-ram expects a size like "
                                 "8G / 8192M / <bytes>, or 'min' (got '"
                              << argv[i] << "')\n";
                    return 1;
                }
                opts.has_max_host_ram = true;
                opts.max_host_ram     = b;
            }
            else if ((a == "--temp-dir" || a == "-t") && need(1)) {
                pos2gpu::plot_runtime_options().temp_directory = argv[++i];
            }
            else if (a == "--auto-spill") opts.auto_host_ram_spill = true;
            else if (a == "--no-auto-spill") {
                opts.auto_host_ram_spill = false;
            }
            else if ((a == "--devices" || a == "-d") && need(1)) {
                if (!pos2gpu::parse_devices_arg(argv[++i], opts)) {
                    std::cerr << "Error: invalid --devices value\n";
                    return 1;
                }
                devices_requested = argv[i];
            }
            else {
                std::cerr << "Error: unknown argument: " << a << "\n";
                print_command_help(argv[0], mode, std::cerr);
                return 1;
            }
        }

        if (!check_plot_parameters(k, strength)) return 1;
        if (measured < 1) {
            std::cerr << "Error: -n must be >= 1\n";
            return 1;
        }
        if (warmup < 0) {
            std::cerr << "Error: --warmup must be >= 0\n";
            return 1;
        }
        if (opts.quiet && opts.verbose) {
            std::cerr << "Error: -q/--quiet and -v/--verbose are mutually exclusive\n"; return 1;
        }
        opts.progress = resolve_progress(progress_tri, opts.quiet);
        opts.measure_stages = opts.verbose || json;
        std::cerr << "[bench] " << pos2gpu::plot_format_warning;

        std::size_t worker_count;
        try {
            opts.benchmark_output = benchmark_output(out_dir, k, keep, std::size_t(warmup) + std::size_t(measured));
            if (!opts.pci_device_tiers.empty()) pos2gpu::bind_batch_pci_devices(opts, pos2gpu::list_gpu_devices());
            worker_count = pos2gpu::batch_worker_count(opts, k, strength);
        } catch (std::exception const& e) {
            std::cerr << "[bench] FAILED: " << e.what() << '\n';
            return 2;
        }
        // Per worker, not a global total: each worker has its own cold-start
        // plot to exclude. The queue size is still sized off the worker count.
        std::size_t const warmup_per_worker = static_cast<std::size_t>(warmup);
        if (worker_count == 0 || worker_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            measured > std::numeric_limits<int>::max() / static_cast<int>(worker_count) - warmup) {
            std::cerr << "Error: benchmark queue size exceeds the supported range\n";
            return 1;
        }
        int const plot_count = (warmup + measured) * static_cast<int>(worker_count);

        // A later interruption or failure must also account for completed
        // plots from the current pass and any earlier pass.
        BenchMeasurement e2e{};
        BenchMeasurement compute{};
        std::string      tmpfs_scratch;  // per-run dir to remove, if we made one

        // Both passes' plots, and the tmpfs dir we minted for the second, on every
        // exit path. Deleting the e2e output before measuring free space is also
        // load-bearing: the disk-fill estimate must not be reduced by the bench's
        // own just-written output.
        auto sweep = [&] {
            // The tmpfs scratch goes even under --keep. Those plots are a second
            // copy of the same synthetic set, written to RAM only so the pass
            // could be timed without a disk; "keeping" them means pinning 10-30
            // GiB of RAM until reboot, which is not what anyone means by --keep.
            // The e2e set on the real disk is the one worth keeping.
            bool ok = finish_bench_files(e2e, keep);
            if (!finish_bench_files(compute, keep && tmpfs_scratch.empty())) ok = false;
            if (!tmpfs_scratch.empty()) {
                std::error_code ec;
                std::filesystem::remove(pos2gpu::private_storage_path(group_grow::file_io::native_path(tmpfs_scratch)), ec);
                if (ec) {
                    std::fprintf(stderr, "[bench] cannot remove %s: %s\n", tmpfs_scratch.c_str(), ec.message().c_str());
                    ok = false;
                } else {
                    if (keep && compute.result.plots_written)
                        std::fprintf(stderr, "[bench] note: %zu compute-only plot(s) not kept — they "
                            "were written to RAM and would have held it until reboot\n", compute.result.plots_written);
                    tmpfs_scratch.clear();
                }
            }
            return ok;
        };

        try {
            if (!opts.quiet) {
                if (opts.verbose)
                    std::fprintf(stderr, "[bench] %s build, k%d strength %d. Times include writing individual plots, "
                                         "without group assembly.\n", pos2gpu::gpu_build, k, strength);
                if (worker_count == 1) {
                    std::fprintf(stderr,
                        "[bench] warmup: %d plot/worker (excluded). measured: %d plots/worker.\n",
                        warmup, measured);
                } else {
                    // Say what -n actually does. It is neither a run total (the
                    // queue holds worker_count times more than that) nor a
                    // per-worker share (nobody hands out shares) — it sizes the
                    // queue, and the queue then pays out by speed.
                    std::fprintf(stderr,
                        "[bench] warmup: %d plot/worker (excluded). queue: %d plots "
                        "for %zu workers.\n", warmup, plot_count, worker_count);
                    if (opts.verbose) std::fprintf(stderr,
                        "[bench]   -n %d sizes the queue at (%d warmup + %d) x %zu "
                        "workers; the work-queue then hands each plot to whoever is "
                        "free, so a fast worker takes more than %d and a slow one "
                        "fewer — see the split below.\n",
                        measured, warmup, measured, worker_count, measured);
                }
            }

            if (!run_bench_pass(e2e, k, strength, testnet, plot_count, out_dir, opts, warmup_per_worker, keep, worker_count)) {
                return sweep() ? 4 : 2;
            }

            std::size_t const ran = e2e.stats.workers.size();
            if (ran > 1) {
                print_bench_workers(e2e.stats, warmup_per_worker,
                                    static_cast<std::size_t>(plot_count),
                                    worker_count, opts.verbose, opts.quiet);
            }

            auto const rate_note = bench_rate_note(e2e.stats);
            std::fprintf(stderr,
                "[bench] steady-state: %.3f s/plot, %.3f GiB/plot (k=%d, %zu worker%s)%s\n",
                e2e.s_per_plot, e2e.gib_per_plot, k, ran,
                ran == 1 ? "" : "s", rate_note.c_str());
            if (k != pos2gpu::plot_format::farming_k)
                std::fprintf(stderr, "[bench] k=%d is test-only; use k=%u for farming measurements\n", k, pos2gpu::plot_format::farming_k);

            if (opts.verbose && ran == 1) {
                auto const& w = e2e.stats.workers.front();
                std::fprintf(stderr,
                    "[bench]   per-plot spread: size %.3f GiB (min %.3f / max %.3f), "
                    "interval %.2f s (min %.2f / max %.2f, σ %.2f)\n",
                    e2e.gib_per_plot, e2e.size_gib_min, e2e.size_gib_max,
                    w.s_per_plot, w.interval_min, w.interval_max,
                    w.interval_stddev);
            } else if (opts.verbose) {
                // No aggregate interval spread here: the gap between successive
                // completions across workers is short when two finish together
                // and long across a slow worker's plot, so it measures the
                // interleaving, not the plotter. The per-worker σ above is the
                // real spread. Size spread is still meaningful.
                std::fprintf(stderr,
                    "[bench]   per-plot spread: size %.3f GiB (min %.3f / max %.3f)\n",
                    e2e.gib_per_plot, e2e.size_gib_min, e2e.size_gib_max);
            }

            print_bench_measurement("end-to-end", e2e, k, opts.verbose);

            std::string compute_label;
            if (compute_only) {
                // Each worker releases its output after recording its completion
                // and size. Size the RAM pass from the largest observed file.
                auto const largest = *std::max_element(e2e.plot_sizes.begin(), e2e.plot_sizes.end());
                auto const live_bytes = largest > std::numeric_limits<std::uintmax_t>::max() / worker_count
                    ? std::numeric_limits<std::uintmax_t>::max() : largest * worker_count;
                std::string compute_dir = prepare_tmpfs_scratch(live_bytes);
                if (compute_dir.empty()) {
                    compute_dir = out_dir;
                    compute_label = "compute+cache";
                    std::cerr << "[bench] The RAM pass needs " << live_bytes
                              << " bytes of writable RAM-backed storage, so compute+cache uses " << compute_dir << '\n';
                } else {
#ifdef _WIN32
                    compute_label = "ramdisk";
#else
                    compute_label = "tmpfs";
#endif
                    tmpfs_scratch = compute_dir;  // remove the dir, not just its plots
                }
                // Avoid measuring a change of GPU tier as disk overhead.
                pos2gpu::BatchOptions compute_opts = opts;
                if (auto tier = pos2gpu::bench_repeat_tier(e2e.result.workers); !tier.empty()) {
                    compute_opts.streaming_tier = tier;
                    compute_opts.per_device_tier.clear();
                    compute_opts.all_gpus_tier.clear();
                }
                if (!run_bench_pass(compute, k, strength, testnet, plot_count, compute_dir, compute_opts, warmup_per_worker,
                                    keep && tmpfs_scratch.empty(), worker_count)) {
                    return sweep() ? 4 : 2;
                }
                print_bench_measurement("compute-only", compute, k, opts.verbose,
                                        compute_label.c_str());

                if (tmpfs_scratch.empty() || pos2gpu::TempFile::dir_is_ram_backed(out_dir)) {
                    std::fprintf(stderr, "[bench]   disk overhead unavailable: a disk pass and a RAM pass are required\n");
                } else if (!pos2gpu::matching_bench_pipelines(e2e.result.workers, compute.result.workers) ||
                           e2e.stats.workers_unmeasured || compute.stats.workers_unmeasured) {
                    std::fprintf(stderr, "[bench]   disk overhead unavailable: both passes need matching, measured workers and pipelines\n");
                } else if (e2e.s_per_plot > 0.0 && compute.s_per_plot > 0.0) {
                    // From the two s/plot figures directly, NOT from the two
                    // rates. rate = mean_plot_bytes / s_per_plot, and the passes
                    // mint fresh random plot_ids, so a rate ratio carries a
                    // stray (B_e2e / B_compute) size factor. Disk overhead is a
                    // few percent, so even a sub-percent size difference is a
                    // large relative error in it — large enough to flip the sign.
                    double const overhead_pct =
                        100.0 * (1.0 - compute.s_per_plot / e2e.s_per_plot);
                    // A negative "overhead" is not a disk that gives time back:
                    // it means the two passes differ by more than the effect being
                    // measured. Printing "~-2.3%" invited reading it as a result.
                    if (overhead_pct >= 0.0) {
                        std::fprintf(stderr,
                            "[bench]   disk overhead: ~%.1f%% of steady-state time per plot\n",
                            overhead_pct);
                    } else {
                        std::fprintf(stderr,
                            "[bench]   disk overhead: none measurable — the "
                            "in-RAM pass came out %.1f%% slower, so run-to-run "
                            "noise here exceeds the disk's cost\n",
                            -overhead_pct);
                    }
                }
            }

            // Delete before measuring free space so the fill estimate
            // isn't reduced by the bench's own just-written output.
            if (!sweep()) return 2;

            double fill_tib = target_size_tib;
            if (fill_tib <= 0.0) {
                // The plots have already been measured and cleaned up. A missing
                // capacity reading only prevents the free-space estimate.
                std::error_code error;
                fill_tib = static_cast<double>(pos2gpu::TempFile::free_space(out_dir, error)) / kTibBytes;
                if (error) std::cerr << "[bench] Cannot estimate write time for " << out_dir
                                     << ". Free space unavailable (" << error.message() << ").\n";
            }
            if (e2e.rate_tib_s > 0.0 && fill_tib > 0.0) {
                double const fill_s = fill_tib / e2e.rate_tib_s;
                std::fprintf(stderr,
                    "[bench] %s: %.3g TiB %s — estimated write time ~%s (%s rate)%s\n",
                    out_dir.c_str(),
                    fill_tib,
                    target_size_tib > 0.0 ? "target" : "free",
                    format_duration_dh(fill_s).c_str(), k == pos2gpu::plot_format::farming_k ? "end-to-end" : "test-size",
                    rate_note.c_str());
            }
            if (json) {
                std::ostringstream report;
                report.precision(std::numeric_limits<double>::max_digits10);
                report << "{\"version\":";
#ifdef XCHPLOT2_VERSION
                write_json_text(report, XCHPLOT2_VERSION);
#else
                write_json_text(report, "unknown");
#endif
                report << ",\"gpu_build\":";
                write_json_text(report, pos2gpu::gpu_build);
                report << ",\"plot_format\":";
                write_json_text(report, pos2gpu::plot_format::current);
                report << ",\"k\":" << k << ",\"strength\":" << strength
                       << ",\"testnet\":" << (testnet ? "true" : "false")
                       << ",\"warmup_per_worker\":" << warmup
                       << ",\"num\":" << measured << ",\"queue_plots\":" << plot_count
                       << ",\"output_directory\":";
                write_json_text(report, out_dir);
                // Preserve per-device overrides before resolving PCI addresses
                // or pinning a streaming tier for the second pass.
                report << ",\"devices_requested\":";
                write_json_text(report, devices_requested);
                report << ",\"requested_tier\":";
                write_json_text(report, opts.streaming_tier.empty() ? "auto" : opts.streaming_tier);
                report << ",\"max_host_ram_bytes\":";
                if (opts.has_max_host_ram) report << opts.max_host_ram;
                else report << "null";
                report << ",\"max_vram_bytes\":";
                if (auto const limit = pos2gpu::plot_runtime_options().max_vram) report << limit;
                else report << "null";
                report << ",\"auto_host_ram_spill\":" << (opts.auto_host_ram_spill ? "true" : "false")
                       << ",\"passes\":[";
                write_bench_json_pass(report, e2e, "end-to-end");
                if (compute_only) {
                    report << ',';
                    write_bench_json_pass(report, compute, compute_label);
                }
                report << "]}\n";
                std::cout << report.str();
            }
            return 0;
        } catch (std::exception const& e) {
            std::cerr << "[bench] FAILED: " << e.what() << "\n";
            sweep();
            return 2;
        }
    }

    if (mode == "batch") {
        if (argc < 3) { print_command_help(argv[0], mode, std::cerr); return 1; }
        std::string manifest;
        PlotDeviceSelection devices;
        std::map<std::string, std::string> recovery_runtime;
        pos2gpu::BatchOptions opts{};
        std::vector<std::string> group_options;
        PlotJobRecovery recovery{argv[0], "batch", opts, devices, group_options, config_path, recovery_runtime};
        opts.tui = DashboardStart::on_request;
        std::string single_member_tuning;
        std::string_view compute_mode = "auto";
        bool literal = false;
        int progress_tri = -1;  // -1 auto (TTY), 0 off, 1 on
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (!literal && a == "--") { literal = true; continue; }
            if (!literal && command_help(argv[0], mode, a)) return 0;
            if (!literal && pos2gpu::plot_runtime_option(a)) {
                if (!pos2gpu::group_runtime_option(a)) single_member_tuning = a;
                if (!read_runtime_option(i, argc, argv)) return 1;
                recovery_runtime[a] = argv[i];
                continue;
            }
            if (literal || !a.starts_with('-')) {
                if (!manifest.empty()) { std::cerr << "Error: unexpected argument: " << a << '\n'; return 1; }
                manifest = a; continue;
            }
            if (a == "--tui" || a == "--no-tui") opts.tui = a == "--tui" ? DashboardStart::open : DashboardStart::off;
            else if (group_grow::DashboardAppearanceOptions::accepts(a)) {
                if (!read_dashboard_option(opts.appearance, i, argc, argv)) return 1;
            }
            else if (group_value_option(a)) {
                if (i + 1 == argc) { std::cerr << "Error: " << a << " requires a value\n"; return 1; }
                if (a == "--compute") compute_mode = argv[i + 1];
                group_options.insert(group_options.end(), {a, argv[++i]});
            }
            else if (a == "-v" || a == "--verbose")        opts.verbose = true;
            else if (a == "--no-verbose")                  opts.verbose = false;
            else if (a == "-q" || a == "--quiet")          opts.quiet = true;
            else if (a == "--no-quiet")                    opts.quiet = false;
            else if (a == "--progress-json")               opts.progress_json = true;
            else if (a == "--progress")                    progress_tri = 1;
            else if (a == "--no-progress")                 progress_tri = 0;
            else if (a == "--skip-existing"
                  || a == "--resume" || a == "-r")         opts.skip_existing = true;
            else if (a == "--no-skip-existing"
                  || a == "--no-resume")                   opts.skip_existing = false;
            else if (a == "--continue-on-error")           opts.continue_on_error = true;
            else if (a == "--no-continue-on-error")        opts.continue_on_error = false;
            else if (a == "--cpu")                         { opts.cpu_opt_in = true; if (opts.cpu_workers == 0) opts.cpu_workers = pos2gpu::kCpuWorkersAuto; }
            else if (a == "--no-cpu") { opts.cpu_opt_in = false; opts.cpu_workers = 0; }
            else if (a == "--cpu-workers" && i + 1 < argc) {
                if (!parse_cpu_workers_arg(argv[++i], opts)) return 1;
            }
            else if (a == "--shard-plot")                  opts.shard_plot = true;
            else if (a == "--no-shard-plot")               opts.shard_plot = false;
            else if (a == "--pipeline-plot")               opts.pipeline_plot = true;
            else if (a == "--no-pipeline-plot")            opts.pipeline_plot = false;
            else if (a == "--pipeline-depth" && i + 1 < argc) {
                int d = 0;
                if (!parse_integer_arg(argv[++i], d, a)) return 1;
                if (d < 1) { std::cerr << "Error: --pipeline-depth must be >= 1\n"; return 1; }
                opts.pipeline_depth = d;
            }
            else if (a == "--strategy" && i + 1 < argc) {
                std::string const s = argv[++i];
                if      (s == "auto")          opts.strategy = pos2gpu::BatchStrategy::Auto;
                else if (s == "work-queue" ||
                         s == "workqueue")     opts.strategy = pos2gpu::BatchStrategy::WorkQueue;
                else if (s == "pipeline" ||
                         s == "pipeline-plot") opts.strategy = pos2gpu::BatchStrategy::PipelinePlot;
                else if (s == "shard" ||
                         s == "shard-plot")    opts.strategy = pos2gpu::BatchStrategy::ShardPlot;
                else {
                    std::cerr << "Error: --strategy expects auto|work-queue|"
                                 "pipeline|shard (got '" << s << "')\n";
                    return 1;
                }
            }
            else if (a == "--pipeline-stage-tiers" && i + 1 < argc) {
                try { opts.pipeline_tiers = pos2gpu::parse_pipeline_tiers(argv[++i]); }
                catch (std::invalid_argument const& error) { std::cerr << "Error: " << error.what() << '\n'; return 1; }
            }
            else if (a == "--host-bounce")                 opts.prefer_peer_copy = false;
            else if (a == "--no-host-bounce") opts.prefer_peer_copy = true;
            else if (a == "--tier" && i + 1 < argc) {
                std::string t = argv[++i];
                if (!group_grow::valid_gpu_tier(t)) {
                    std::cerr << "Error: --tier expects " << pos2gpu::gpu_tier_help() << " (got '"
                              << t << "'). Use pool for grouped plotting.\n";
                    return 1;
                }
                recovery_runtime[a] = t;
                opts.streaming_tier = (t == "auto") ? "" : t;
            }
            else if ((a == "--max-host-ram" || a == "-M") && i + 1 < argc) {
                std::uint64_t b = 0;
                if (!pos2gpu::parse_byte_size(argv[++i], b, true)) {
                    std::cerr << "Error: --max-host-ram expects a size like "
                                 "8G / 8192M / <bytes>, or 'min' (got '"
                              << argv[i] << "')\n";
                    return 1;
                }
                opts.has_max_host_ram = true;
                opts.max_host_ram     = b;
            }
            else if ((a == "--temp-dir" || a == "-t") && i + 1 < argc) {
                group_options.insert(group_options.end(), {a, argv[++i]});
                pos2gpu::plot_runtime_options().temp_directory = argv[i];
            }
            else if (a == "--auto-spill") opts.auto_host_ram_spill = true;
            else if (a == "--no-auto-spill") {
                opts.auto_host_ram_spill = false;
            }
            else if ((a == "--devices" || a == "-d") && i + 1 < argc) {
                if (!pos2gpu::parse_devices_arg(argv[++i], opts)) {
                    std::cerr << "Error: --devices expects cpu, gpu, all, or a list of GPU indices, CPU nodes or PCI addresses "
                                 "(got '" << argv[i] << "')\n";
                    return 1;
                }
                devices = {argv[i], group_options.size()};
            }
            else {
                std::cerr << "Error: unknown argument: " << a << "\n";
                print_command_help(argv[0], mode, std::cerr);
                return 1;
            }
        }
        if (opts.quiet && opts.verbose) {
            std::cerr << "Error: -q/--quiet and -v/--verbose are mutually "
                         "exclusive\n";
            return 1;
        }
        if (manifest.empty()) { print_command_help(argv[0], mode, std::cerr); return 1; }
        if (opts.tui == DashboardStart::open && progress_tri == 0) { std::cerr << "Choose --tui or --no-progress.\n"; return 1; }
        if (opts.progress_json && (opts.tui == DashboardStart::open || progress_tri >= 0)) {
            std::cerr << "Use --progress-json separately from --progress, --no-progress and --tui.\n"; return 1;
        }
        if (opts.progress_json) enable_progress_json(opts);
        else opts.progress = opts.tui == DashboardStart::open || resolve_progress(progress_tri, opts.quiet);
        if (opts.tui == DashboardStart::on_request && (!opts.progress || opts.quiet)) opts.tui = DashboardStart::off;
        try {
            bool saved_plot_job = false;
            auto entries = pos2gpu::parse_manifest(manifest, &saved_plot_job);
            if (saved_plot_job) check_saved_plot_keys(entries);
            std::cerr << "[batch] " << pos2gpu::plot_format_warning;
            // The public memo starts with a 32-byte contract or a 48-byte OG key.
            if (std::any_of(entries.begin(), entries.end(), [](auto const& e) { return e.memo.size() == 48 + 48 + 32; }))
                std::cerr << pos2gpu::og_plot_notice;
            if (std::any_of(entries.begin(), entries.end(), [](auto const& e) { return e.memo.size() == 32 + 48 + 32; }))
                std::cerr << pos2gpu::plot_nft_notice;

            bool const grouped = std::any_of(entries.begin(), entries.end(), [](auto const& e) { return e.grouped; });
            auto prepare_batch = [&] {
                recovery.manifest = group_grow::file_io::absolute_path(group_grow::file_io::native_path(manifest));
#ifdef XCHPLOT2_GROUP_COMMANDS
                if (grouped) recovery.track_groups(entries);
                pos2gpu::locate_saved_plot_outputs(entries, opts);
#endif
                if (!opts.quiet)
                    std::cerr << "[batch] " << entries.size() << (entries.size() == 1 ? " plot" : " plots") << " queued\n";
            };
            pos2gpu::BatchResult res;
            if (grouped) {
                if (!single_member_tuning.empty()) throw std::invalid_argument(single_member_tuning + " requires a single-member batch");
                if (!group_commands_available()) return 1;
#ifdef XCHPLOT2_GROUP_COMMANDS
                auto grouped_options = pos2gpu::group_batch_options(opts, group_arguments(group_options), devices.group_position);
                grouped_options.command = "batch";
                grouped_options.command_started = command_started;
                prepare_batch();
                res = pos2gpu::run_group_batch(entries, opts, std::move(grouped_options));
#endif
            } else {
                if (compute_mode != "auto" && compute_mode != "off")
                    throw std::invalid_argument("--compute requires auto or off");
                check_ordinary_job_options(opts.streaming_tier, group_options);
                prepare_batch();
                res = pos2gpu::run_batch(entries, opts);
            }
            if (!opts.quiet) print_run_summary("[batch]", res, opts.verbose, grouped, recovery.single_collection());
            auto const status = batch_exit_code(res, entries.size());
            if (status) recovery.print(res.gpu_admission_failed || !res.lost_gpu_devices.empty());
            return status;
        } catch (pos2gpu::PlotInterrupted const& e) {
            std::cerr << "[batch] " << e.what() << "\n";
            recovery.print();
            return 4;
        } catch (std::exception const& e) {
            std::cerr << "[batch] FAILED: " << e.what() << "\n";
            recovery.print(pos2gpu::batch_gpu_unavailable(e), &e);
            return 2;
        }
    }

    if (mode == "verify") {
        std::string plotfile;
        std::string cache;
        bool recursive = false, json = false, idle_only = false;
        int progress = -1;
        size_t trials = 100;
        bool full = false, verbose = false, quiet = false, literal = false;
        pos2gpu::BatchOptions selection;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (!literal && a == "--") { literal = true; continue; }
            if (!literal && command_help(argv[0], mode, a)) return 0;
            if (!literal && (a == "--trials" || a == "-n") && i + 1 < argc) {
                long v = 0;
                if (!parse_integer_arg(argv[++i], v, a)) return 1;
                if (v <= 0) {
                    std::cerr << "Error: --trials must be > 0\n";
                    return 1;
                }
                trials = static_cast<size_t>(v);
            } else if (!literal && (a == "--devices" || a == "-d")) {
                if (i + 1 >= argc || !pos2gpu::parse_verify_devices_arg(argv[++i], selection)) {
                    std::cerr << "Error: verify --devices expects cpu, gpu, all, GPU indices or PCI addresses. "
                                 "Combine selectors with commas.\n";
                    return 1;
                }
            } else if (!literal && a == "--recursive") recursive = true;
            else if (!literal && a == "--no-recursive") { recursive = idle_only = false; cache.clear(); }
            else if (!literal && a == "--idle-only") idle_only = true;
            else if (!literal && a == "--no-idle-only") idle_only = false;
            else if (!literal && a == "--progress") progress = 1;
            else if (!literal && a == "--no-progress") progress = 0;
            else if (!literal && a == "--no-incremental") cache.clear();
            else if (!literal && a == "--json") json = true;
            else if (!literal && a == "--no-json") json = false;
            else if (!literal && a == "--incremental") {
                if (++i >= argc || !*argv[i]) {
                    std::cerr << "Error: --incremental requires an existing cache directory\n"; return 1;
                }
                cache = argv[i];
            } else if (!literal && a == "--full") full = true;
            else if (!literal && a == "--no-full") full = false;
            else if (!literal && (a == "--verbose" || a == "-v")) verbose = true;
            else if (!literal && a == "--no-verbose") verbose = false;
            else if (!literal && (a == "--quiet" || a == "-q")) quiet = true;
            else if (!literal && a == "--no-quiet") quiet = false;
            else if ((literal || !a.starts_with('-')) && plotfile.empty()) plotfile = a;
            else {
                std::cerr << "Error: unknown argument: " << a << "\n";
                print_command_help(argv[0], mode, std::cerr);
                return 1;
            }
        }
        if (plotfile.empty()) { print_command_help(argv[0], mode, std::cerr); return 1; }
        if (!recursive && idle_only) {
            std::cerr << "Error: verify --idle-only requires --recursive\n"; return 1;
        }
        if (!recursive && !cache.empty()) {
            std::cerr << "Error: verify --incremental requires --recursive\n"; return 1;
        }
        if (quiet && verbose) {
            std::cerr << "Error: -q/--quiet and -v/--verbose are mutually exclusive\n"; return 1;
        }
        bool const gpu_selected = selection.use_all_devices || !selection.device_ids.empty() ||
            !selection.pci_device_tiers.empty();
        if (!full && gpu_selected) {
            std::cerr << "Error: GPU selection requires --full. Quality-chain sampling uses the CPU.\n";
            return 1;
        }
        auto const report_error = [&](char const* status, std::exception const& error, int code) {
            if (json) {
                std::cout << "{\"status\":\"" << status << "\",\"detail\":";
                pos2gpu::write_json_text(std::cout, error.what());
                std::cout << "}\n";
            }
            std::cerr << "[verify] " << (code == 4 ? "INCONCLUSIVE: " : "FAILED: ") << error.what() << '\n';
            return code;
        };
        try {
            std::vector<std::string> adapters;
            auto select_devices = [&] {
                if (full && ((!selection.devices_specified && !idle_only) || gpu_selected))
                    return resolve_verify_gpus(selection, adapters);
                return pos2gpu::VerifyDevices{};
            };
            pos2gpu::verification::SampleOutput const output{verbose, resolve_progress(progress, quiet), resolve_progress(-1, false)};
            if (recursive) {
                auto prepare = [&](pos2gpu::VerifyDevices& devices, pos2gpu::verification::IdleProbe& idle) {
                    devices = select_devices();
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
                    if (idle_only) idle = group_grow::local_idle_probe(adapters);
#else
                    (void)idle;
                    if (idle_only) return false;
#endif
                    return true;
                };
                return pos2gpu::verification::directory(group_grow::file_io::native_path(plotfile),
                    group_grow::file_io::native_path(cache), trials, full, quiet, output, json, prepare);
            }
            auto const res = output.check(plotfile, trials, full, select_devices());
            if (json) {
                std::cout << "{\"trials\":" << res.trials << ",\"challenges_with_proof\":" << res.challenges_with_proof
                          << ",\"quality_chains\":" << res.proofs_found << ",\"full_proofs_validated\":" << res.full_proofs_validated
                          << ",\"member_count\":" << res.member_count << ",\"min_full_proofs_per_member\":" << res.min_full_proofs_per_member
                          << ",\"members_sampled\":" << res.members_sampled
                          << ",\"status\":\"" << (res.trials != trials ? "interrupted" :
                              res.covers_group(full) ? "verified" : "inconclusive") << "\"}\n";
            }
            if (res.trials != trials) {
                std::cerr << "[verify] interrupted after " << res.trials << " of " << trials << " trials\n";
                return 4;
            }
            if (!quiet) {
                std::cerr << "[verify] " << res.trials << (res.trials == 1 ? " trial, " : " trials, ")
                          << res.challenges_with_proof << " with >=1 quality chain, " << res.proofs_found
                          << (res.proofs_found == 1 ? " quality chain total\n" : " quality chains total\n");
                if (res.member_count > 1 && res.covers_group(full))
                    std::cerr << "[verify] " << res.members_sampled << " of " << res.member_count << " members sampled\n";
            }
            if (!res.covers_group(full)) {
                std::cerr << "[verify] " << pos2gpu::verification::incomplete_sample(res) << '\n';
                return 4;
            }
            if (full) std::cerr << "[verify] " << res.full_proofs_validated << " full proofs validated\n";
            std::cerr << (full ? "[verify] OK (full proof validation)\n"
                              : "[verify] OK (quality-chain sample; use --full to solve and validate)\n");
            return 0;
        } catch (pos2gpu::VerifyUnsupportedFormat const& e) {
            return report_error("unsupported-format", e, 4);
        } catch (pos2gpu::VerifyResourcesUnavailable const& e) {
            return report_error("resource-unavailable", e, 4);
        } catch (pos2gpu::VerifyDeviceError const& e) {
            return report_error("device-unavailable", e, 2);
        } catch (std::exception const& e) {
            return report_error("failed", e, 2);
        }
    }

    if (mode == "parity-check") {
        std::string dir = "./build/tools/parity";
        bool verbose = false, quiet = false;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (command_help(argv[0], mode, a)) return 0;
            if ((a == "--dir" || a == "-d") && i + 1 < argc) {
                dir = argv[++i];
            } else if (a == "--verbose" || a == "-v") verbose = true;
            else if (a == "--no-verbose") verbose = false;
            else if (a == "--quiet" || a == "-q") quiet = true;
            else if (a == "--no-quiet") quiet = false;
            else {
                std::cerr << "Error: unknown argument: " << a << "\n";
                print_command_help(argv[0], mode, std::cerr);
                return 1;
            }
        }
        if (quiet && verbose) {
            std::cerr << "Error: -q/--quiet and -v/--verbose are mutually exclusive\n"; return 1;
        }

        // In a CMake build directory, consider only this configuration’s outputs.
        // An arbitrary directory still uses the established suffix discovery.
        //
        // `_test` is not decoration. The suffix used to be `_parity` alone,
        // which quietly excluded every host test — the whole host-RAM spill
        // suite among them. This command is what a user runs to answer "is
        // this build good?", and it answered without executing a line of the
        // spill path. A test runner that silently skips tests is worse than no
        // test runner, because it is believed. CI covers these via
        // scripts/test/host-tests.sh; this is the interactive half.
        auto has_suffix = [](std::string const& s, char const* suf) {
            size_t const n = std::strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        auto const manifest_path = std::filesystem::path(dir) / "parity-tools.txt";
        std::error_code ec;
        auto const manifest_status = std::filesystem::symlink_status(manifest_path, ec);
        bool const missing_manifest = manifest_status.type() == std::filesystem::file_type::not_found ||
            ec == std::errc::no_such_file_or_directory;
        std::vector<std::string> names;
        if (!missing_manifest) {
            auto invalid_manifest = [&] {
                std::cerr << "Error: cannot read parity manifest " << manifest_path
                          << ". Check that it is a readable regular file.\n";
                return 2;
            };
            if (ec || !std::filesystem::is_regular_file(manifest_path, ec)) return invalid_manifest();
            std::ifstream manifest(manifest_path);
            if (!manifest) return invalid_manifest();
            for (std::string name; std::getline(manifest, name);) names.push_back(std::move(name));
            if (manifest.bad() || !manifest.eof()) return invalid_manifest();
            std::sort(names.begin(), names.end());
        }
        std::vector<std::filesystem::path> tests;
        if (std::filesystem::is_directory(dir, ec)) {
            for (auto const& entry :
                 std::filesystem::directory_iterator(dir, ec))
            {
                auto name = entry.path().filename().string();
                if (!missing_manifest && !std::binary_search(names.begin(), names.end(), name)) continue;
#ifdef _WIN32
                if (entry.path().extension() != ".exe") continue;
                name = entry.path().stem().string();
#endif
                if ((has_suffix(name, "_parity") || has_suffix(name, "_test"))
                    && entry.is_regular_file(ec)) {
                    tests.push_back(entry.path());
                }
            }
        }
        if (tests.empty()) {
            std::cerr << "No `*_parity` / `*_test` binaries found under " << dir << ".\n"
                         "Build them first:\n"
                         "  cmake -B build -S . -DCMAKE_BUILD_TYPE=Release\n"
                         "  cmake --build build --parallel\n"
                         "Then re-run from the repo root, or pass --dir <path>.\n";
            return 2;
        }
        std::sort(tests.begin(), tests.end());

        int pass = 0, fail = 0;
        if (!quiet) std::cerr << "==> parity + host tests (" << tests.size() << " found in "
                  << dir << ")\n";
        for (auto const& test : tests) {
            auto const name = test.filename().string();
            // tmpfile creates a private, exclusively opened log; paths never
            // pass through a shell, even when they contain spaces/metacharacters.
            auto close_log = [](std::FILE* f) { std::fclose(f); };
            std::unique_ptr<std::FILE, decltype(close_log)> log(std::tmpfile(), close_log);
            if (!log) { std::perror("parity log"); return 1; }
            auto const t0 = std::chrono::steady_clock::now();
            int const rc = run_parity_test(test, log.get());
            auto const ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
            if (rc == 0) {
                if (verbose) std::fprintf(stderr, "  PASS  %-32s  (%.1f ms)\n", name.c_str(), ms);
                else if (!quiet) std::fprintf(stderr, "  PASS  %s\n", name.c_str());
                if (verbose) {
                    std::rewind(log.get());
                    char output[4096];
                    while (auto n = std::fread(output, 1, sizeof(output), log.get()))
                        std::fwrite(output, 1, n, stderr);
                }
                ++pass;
            } else {
                std::fprintf(stderr,
                             "  FAIL  %-32s  (exit %d)\n", name.c_str(), rc);
                std::rewind(log.get());
                char output[4096];
                while (auto n = std::fread(output, 1, sizeof(output), log.get()))
                    std::fwrite(output, 1, n, stderr);
                ++fail;
            }
        }
        std::fprintf(stderr, "\n==> %d passed, %d failed\n", pass, fail);
        return fail > 0 ? 1 : 0;
    }

    if (mode == "plot") {
        // Standalone farmable-plot path: derive plot_id + memo internally.
        int k = pos2gpu::plot_format::farming_k;
        int strength = 2;
        int num = 1;
        int group_members = 1;
        std::vector<std::string> group_options;
        std::string single_member_tuning;
        int plot_index_base = 0;
        int collection = 0;
        bool collection_given = false;
        std::optional<std::string> collection_set;
        bool testnet = false;
        bool verbose = false;
        bool skip_existing = false;
        bool continue_on_error = false;
        std::string out_dir = ".";
        std::string farmer_pk_hex, pool_pk_hex, pool_ph_hex, pool_addr;
        std::string seed_hex;
        std::string manifest_path;
        std::vector<int> plot_device_ids;
        std::map<std::string, std::string> plot_pci_device_tiers;
        PlotDeviceSelection devices;
        std::map<std::string, std::string> recovery_runtime;
        bool plot_use_all_devices = false;
        bool plot_devices_specified = false;
        int  plot_cpu_workers     = pos2gpu::kCpuWorkersAuto;  // count, once selected
        bool plot_cpu_opt_in      = false;   // --cpu / --cpu-workers N; CPU is opt-in
        std::vector<int> plot_cpu_node_ids;  // --devices cpu0,cpu1
        bool plot_use_all_cpu_nodes = false; // --devices cpu / all
        bool plot_shard_plot      = false;
        auto plot_tui = DashboardStart::on_request;
        group_grow::DashboardAppearanceOptions plot_appearance;
        bool plot_progress_json = false;
        int  plot_progress_tri    = -1;  // -1 auto (TTY), 0 off, 1 on
        bool plot_quiet           = false;
        bool plot_pipeline_plot   = false;
        int  plot_pipeline_depth  = 2;
        pos2gpu::BatchStrategy plot_strategy = pos2gpu::BatchStrategy::Auto;
        bool plot_prefer_peer_copy = true;  // default flipped — Peer is faster on every tested topology; --host-bounce opts back to the explicit two-bounce path.
        std::string plot_streaming_tier;
        std::map<int, std::string> plot_per_device_tier;
        std::string plot_all_gpus_tier;
        bool          plot_has_max_host_ram = false;
        std::uint64_t plot_max_host_ram     = 0;
        bool          plot_no_auto_spill    = false;
        std::vector<pos2gpu::PipelineStageTier> plot_pipeline_tiers;

        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (command_help(argv[0], mode, a)) return 0;
            if (pos2gpu::plot_runtime_option(a)) {
                if (!pos2gpu::group_runtime_option(a)) single_member_tuning = a;
                if (!read_runtime_option(i, argc, argv)) return 1;
                recovery_runtime[a] = argv[i];
                continue;
            }
            auto need = [&](int more) -> bool {
                if (i + more >= argc) {
                    std::cerr << "Error: " << a << " requires " << more << " arg(s)\n";
                    return false;
                }
                return true;
            };
            if (a == "--group-members" && need(1)) {
                if (!parse_integer_arg(argv[++i], group_members, a)) return 1;
            }
            else if (group_value_option(a) && need(1)) {
                group_options.insert(group_options.end(), {a, argv[++i]});
            }
            else if ((a == "--k"          || a == "-k") && need(1)) { if (!parse_integer_arg(argv[++i], k, a)) return 1; }
            else if ((a == "--num"        || a == "-n") && need(1)) { if (!parse_integer_arg(argv[++i], num, a)) return 1; }
            else if ((a == "--strength"   || a == "-s") && need(1)) { if (!parse_integer_arg(argv[++i], strength, a)) return 1; }
            else if ((a == "--out"        || a == "-o") && need(1)) out_dir  = argv[++i];
            else if ((a == "--farmer-pk"  || a == "-f") && need(1)) farmer_pk_hex = argv[++i];
            else if ((a == "--pool-pk"    || a == "-p") && need(1)) pool_pk_hex   = argv[++i];
            else if  (a == "--pool-ph"                  && need(1)) pool_ph_hex   = pos2gpu::pool_puzzle_hash_hex(argv[++i]);
            else if ((a == "--pool-contract-address" || a == "-c") && need(1)) pool_addr = argv[++i];
            else if ((a == "--plot-index" || a == "-i") && need(1)) { if (!parse_integer_arg(argv[++i], plot_index_base, a)) return 1; }
            else if ((a == "--collection" || a == "-g") && need(1)) {
                if (!parse_integer_arg(argv[++i], collection, a)) return 1;
                collection_given = true;
            }
            else if (a == "--collection-set" && need(1)) collection_set = argv[++i];
            else if ((a == "--seed"       || a == "-S") && need(1)) seed_hex        = argv[++i];
            else if  (a == "--manifest" && need(1)) manifest_path = argv[++i];
            else if (a == "--testnet" || a == "-T") {
                std::cerr << "Error: Omit --testnet or -T. The current plot format already works on testnet11.\n";
                return 1;
            }
            else if  (a == "--no-testnet")              testnet = false;
            else if  (a == "-v" || a == "--verbose")    verbose = true;
            else if  (a == "--no-verbose")              verbose = false;
            else if  (a == "-q" || a == "--quiet")      plot_quiet = true;
            else if  (a == "--no-quiet")                plot_quiet = false;
            else if  (a == "--tui" || a == "--no-tui")  plot_tui = a == "--tui" ? DashboardStart::open : DashboardStart::off;
            else if (group_grow::DashboardAppearanceOptions::accepts(a)) {
                if (!read_dashboard_option(plot_appearance, i, argc, argv)) return 1;
            }
            else if  (a == "--progress-json")           plot_progress_json = true;
            else if  (a == "--progress")                plot_progress_tri = 1;
            else if  (a == "--no-progress")             plot_progress_tri = 0;
            else if  (a == "--skip-existing"
                   || a == "--resume" || a == "-r")     skip_existing = true;
            else if  (a == "--no-skip-existing"
                   || a == "--no-resume")               skip_existing = false;
            else if  (a == "--continue-on-error")       continue_on_error = true;
            else if  (a == "--no-continue-on-error")    continue_on_error = false;
            else if  (a == "--cpu") { plot_cpu_opt_in = true; if (plot_cpu_workers == 0) plot_cpu_workers = pos2gpu::kCpuWorkersAuto; }
            else if (a == "--no-cpu") { plot_cpu_opt_in = false; plot_cpu_workers = 0; }
            else if  (a == "--cpu-workers" && need(1)) {
                pos2gpu::BatchOptions tmp;
                if (!parse_cpu_workers_arg(argv[++i], tmp)) return 1;
                plot_cpu_workers = tmp.cpu_workers;
                // Naming a count is a request for the CPU — carry that, or
                // `plot --cpu-workers 4` would set a count for a CPU it never
                // selected and plot on the GPU alone.
                plot_cpu_opt_in |= tmp.cpu_opt_in;
            }
            else if  (a == "--shard-plot")              plot_shard_plot = true;
            else if  (a == "--no-shard-plot")           plot_shard_plot = false;
            else if  (a == "--pipeline-plot")           plot_pipeline_plot = true;
            else if  (a == "--no-pipeline-plot")        plot_pipeline_plot = false;
            else if  (a == "--pipeline-depth" && need(1)) {
                int d = 0;
                if (!parse_integer_arg(argv[++i], d, a)) return 1;
                if (d < 1) { std::cerr << "Error: --pipeline-depth must be >= 1\n"; return 1; }
                plot_pipeline_depth = d;
            }
            else if  (a == "--strategy" && need(1)) {
                std::string const s = argv[++i];
                if      (s == "auto")          plot_strategy = pos2gpu::BatchStrategy::Auto;
                else if (s == "work-queue" ||
                         s == "workqueue")     plot_strategy = pos2gpu::BatchStrategy::WorkQueue;
                else if (s == "pipeline" ||
                         s == "pipeline-plot") plot_strategy = pos2gpu::BatchStrategy::PipelinePlot;
                else if (s == "shard" ||
                         s == "shard-plot")    plot_strategy = pos2gpu::BatchStrategy::ShardPlot;
                else {
                    std::cerr << "Error: --strategy expects auto|work-queue|"
                                 "pipeline|shard (got '" << s << "')\n";
                    return 1;
                }
            }
            else if  (a == "--pipeline-stage-tiers" && need(1)) {
                try { plot_pipeline_tiers = pos2gpu::parse_pipeline_tiers(argv[++i]); }
                catch (std::invalid_argument const& error) { std::cerr << "Error: " << error.what() << '\n'; return 1; }
            }
            else if  (a == "--host-bounce")             plot_prefer_peer_copy = false;
            else if (a == "--no-host-bounce") plot_prefer_peer_copy = true;
            else if  (a == "--tier" && need(1)) {
                std::string t = argv[++i];
                if (!group_grow::valid_gpu_tier(t)) {
                    std::cerr << "Error: --tier expects " << pos2gpu::gpu_tier_help() << " (got '"
                              << t << "'). Use pool for grouped plotting.\n";
                    return 1;
                }
                recovery_runtime[a] = t;
                plot_streaming_tier = (t == "auto") ? "" : t;
            }
            else if ((a == "--max-host-ram" || a == "-M") && need(1)) {
                std::uint64_t b = 0;
                if (!pos2gpu::parse_byte_size(argv[++i], b, true)) {
                    std::cerr << "Error: --max-host-ram expects a size like "
                                 "8G / 8192M / <bytes>, or 'min' (got '"
                              << argv[i] << "')\n";
                    return 1;
                }
                plot_has_max_host_ram = true;
                plot_max_host_ram     = b;
            }
            else if ((a == "--temp-dir" || a == "-t") && need(1)) {
                group_options.insert(group_options.end(), {a, argv[++i]});
                pos2gpu::plot_runtime_options().temp_directory = argv[i];
            }
            else if  (a == "--auto-spill") plot_no_auto_spill = false;
            else if  (a == "--no-auto-spill") {
                plot_no_auto_spill = true;
            }
            else if ((a == "--devices" || a == "-d") && need(1)) {
                pos2gpu::BatchOptions tmp;
                if (!pos2gpu::parse_devices_arg(argv[++i], tmp)) {
                    std::cerr << "Error: --devices expects 'all', 'gpu', 'cpu', "
                                 "'gpu<n>', 'cpu<n>', 'pci:DOMAIN:BUS:DEVICE.FUNCTION', or a comma-separated list "
                                 "of device ids (got '" << argv[i] << "')\n";
                    return 1;
                }
                devices = {argv[i], group_options.size()};
                plot_device_ids       = std::move(tmp.device_ids);
                plot_pci_device_tiers = std::move(tmp.pci_device_tiers);
                plot_use_all_devices  = tmp.use_all_devices;
                plot_devices_specified = true;
                // The CPU SELECTION is --devices' to replace; the count is not,
                // so plot_cpu_workers is untouched here. plot_cpu_opt_in is also
                // untouched — it belongs to --cpu / --cpu-workers, and letting a
                // later --devices clear it would make those flags order-dependent.
                plot_cpu_node_ids       = std::move(tmp.cpu_node_ids);
                plot_use_all_cpu_nodes  = tmp.use_all_cpu_nodes;
                plot_per_device_tier  = std::move(tmp.per_device_tier);
                plot_all_gpus_tier    = std::move(tmp.all_gpus_tier);
            }
            else {
                std::cerr << "Error: unknown argument: " << a << "\n";
                print_command_help(argv[0], mode, std::cerr);
                return 1;
            }
        }

        if (!check_plot_parameters(k, strength)) return 1;
        std::string compute = "auto", requested_owner;
        std::filesystem::path compute_directory;
        for (size_t i = 0; i + 1 < group_options.size(); i += 2) {
            if (group_options[i] == "--compute") compute = group_options[i + 1];
            if (group_options[i] == "--compute-owner-id") requested_owner = group_options[i + 1];
            if (group_options[i] == "--compute-directory")
                compute_directory = std::filesystem::path(reinterpret_cast<char8_t const*>(group_options[i + 1].c_str()));
        }
        if (compute != "auto" && compute != "off") {
            std::cerr << "compute: --compute requires auto or off\n"; return 1;
        }
        if (group_members < 1 || group_members > 65535) {
            std::cerr << "Error: --group-members must be in [1, 65535]; use fill for automatic group sizing\n";
            return 1;
        }
        if (plot_quiet && verbose) {
            std::cerr << "Error: -q/--quiet and -v/--verbose are mutually "
                         "exclusive\n";
            return 1;
        }
        // Exactly one pool source.
        int const pool_specs = int(!pool_pk_hex.empty())
                             + int(!pool_ph_hex.empty())
                             + int(!pool_addr.empty());
        if (farmer_pk_hex.empty()) {
            std::cerr << "Error: " << pos2gpu::missing_farmer_key(pool_specs != 0) << '\n';
            return 1;
        }
        if (pool_specs == 0) {
            std::cerr << "Error: " << pos2gpu::missing_plot_nft << '\n';
            return 1;
        }
        if (pool_specs > 1) {
            std::cerr << "Error: --pool-pk, --pool-ph, and --pool-contract-address "
                         "are mutually exclusive (saw " << pool_specs << ")\n";
            return 1;
        }
        if (num < 1) {
            std::cerr << "Error: --num must be >= 1\n";
            return 1;
        }
        if (plot_index_base != 0) {
            std::cerr << "Error: ordinary groups start at --plot-index 0; use --group-members to choose membership\n";
            return 1;
        }
        if (collection < 0 || collection > 0xFF) {
            std::cerr << "Error: --collection must be in [0, 255]\n";
            return 1;
        }
        if (collection_set && (num > 256 || !manifest_path.empty() || !seed_hex.empty())) {
            std::cerr << "Error: --collection-set manages its own keys and manifests. Omit --seed and --manifest and request at most 256 files.\n";
            return 1;
        }

        std::vector<uint8_t> farmer_pk;
        if (!parse_hex_bytes(farmer_pk_hex, farmer_pk) || farmer_pk.size() != 48) {
            std::cerr << "Error: --farmer-pk must be 96 hex chars (48 bytes)\n";
            return 1;
        }

        std::vector<uint8_t> pool_key;
        int pool_kind = POS2_POOL_PH; // default unused; set in branches below
        if (!pool_pk_hex.empty()) {
            if (!parse_hex_bytes(pool_pk_hex, pool_key) || pool_key.size() != 48) {
                std::cerr << "Error: --pool-pk must be 96 hex chars (48 bytes)\n";
                return 1;
            }
            pool_kind = POS2_POOL_PK;
        } else if (!pool_ph_hex.empty()) {
            if (!parse_hex_bytes(pool_ph_hex, pool_key) || pool_key.size() != 32) {
                std::cerr << "Error: --pool-ph must be 64 hex chars (32 bytes, optional 0x prefix). "
                             "Use the v2 Plot NFT's p2_singleton_puzzle_hash.\n";
                return 1;
            }
            pool_kind = POS2_POOL_PH;
        } else {
            // --pool-contract-address (bech32m); decode via Rust shim.
            pool_key.assign(32, 0);
            int rc = pos2_keygen_decode_address(pool_addr.c_str(), pool_key.data());
            if (rc != POS2_OK) {
                std::cerr << "Error: --pool-contract-address invalid (rc=" << rc
                          << "; expected xch1.../txch1...). Use the v2 Plot NFT's Pool contract address from chia plotnft show.\n";
                return 1;
            }
            pool_kind = POS2_POOL_PH;
        }

        // Optional reproducible-build base seed.
        std::array<uint8_t, 32> base_seed{};
        bool have_base_seed = false;
        if (!seed_hex.empty()) {
            if (!parse_hex(seed_hex, base_seed)) {
                std::cerr << "Error: --seed must be 64 hex chars\n";
                return 1;
            }
            have_base_seed = true;
        }

        pos2gpu::BatchOptions opts{};
        std::cerr << "[plot] " << pos2gpu::plot_format_warning;
        std::cerr << (pool_kind == POS2_POOL_PH ? pos2gpu::plot_nft_notice : pos2gpu::og_plot_notice);
        PlotJobRecovery recovery{argv[0], "plot", opts, devices, group_options, config_path, recovery_runtime};
        try {
            opts.verbose           = verbose;
            opts.skip_existing     = skip_existing;
            opts.continue_on_error = continue_on_error;
            opts.device_ids        = plot_device_ids;
            opts.pci_device_tiers  = plot_pci_device_tiers;
            opts.use_all_devices   = plot_use_all_devices;
            opts.devices_specified = plot_devices_specified;
            opts.cpu_workers       = plot_cpu_workers;
            opts.cpu_node_ids      = plot_cpu_node_ids;
            opts.use_all_cpu_nodes = plot_use_all_cpu_nodes;
            opts.cpu_opt_in        = plot_cpu_opt_in;
            opts.shard_plot        = plot_shard_plot;
            opts.pipeline_plot          = plot_pipeline_plot;
            opts.pipeline_depth         = plot_pipeline_depth;
            opts.strategy               = plot_strategy;
            opts.pipeline_tiers         = plot_pipeline_tiers;
            opts.prefer_peer_copy  = plot_prefer_peer_copy;
            opts.streaming_tier    = plot_streaming_tier;
            opts.per_device_tier   = plot_per_device_tier;
            opts.all_gpus_tier     = plot_all_gpus_tier;
            if (plot_no_auto_spill) opts.auto_host_ram_spill = false;
            opts.has_max_host_ram  = plot_has_max_host_ram;
            opts.max_host_ram      = plot_max_host_ram;
            opts.quiet             = plot_quiet;
            if (plot_tui == DashboardStart::open && plot_progress_tri == 0) throw std::invalid_argument("choose --tui or --no-progress");
            opts.tui = plot_tui;
            opts.appearance = plot_appearance;
            if (plot_progress_json && (plot_tui == DashboardStart::open || plot_progress_tri >= 0))
                throw std::invalid_argument("use --progress-json separately from --progress, --no-progress and --tui");
            if (plot_progress_json) enable_progress_json(opts);
            else opts.progress = plot_tui == DashboardStart::open || resolve_progress(plot_progress_tri, plot_quiet);
            if (opts.tui == DashboardStart::on_request && (!opts.progress || plot_quiet)) opts.tui = DashboardStart::off;

            namespace io = group_grow::file_io;
            auto const output_directory = io::normalized_absolute(io::native_path(out_dir));
            out_dir = io::path_text(output_directory);
#ifdef XCHPLOT2_GROUP_COMMANDS
            pos2gpu::check_group_output_directory(output_directory);
            if (!manifest_path.empty())
                pos2gpu::check_group_output_path(io::absolute_path(io::native_path(manifest_path)));
#endif
            auto memo_prefix = pool_key;
            memo_prefix.insert(memo_prefix.end(), farmer_pk.begin(), farmer_pk.end());
            std::optional<pos2gpu::PlotCollectionSet> series;
            if (collection_set) {
                auto validate = [&](pos2gpu::PlotCollectionSet const& set) {
                    auto const& anchor = set.anchor;
                    if (!anchor) return;
                    check_saved_plot_keys({*anchor});
                    if (anchor->k != k || anchor->strength != strength || anchor->memo.size() != memo_prefix.size() + 32 ||
                        !std::equal(memo_prefix.begin(), memo_prefix.end(), anchor->memo.begin()))
                        throw std::invalid_argument("this collection set already uses different keys, k or strength. Use the original settings or another --collection-set name");
#ifdef XCHPLOT2_GROUP_COMMANDS
                    pos2gpu::check_collection_outputs(set, output_directory, opts);
#endif
                };
                series = pos2gpu::open_plot_collection_set(*collection_set, skip_existing, validate);
                for (auto const& restored : series->restored)
                    std::cerr << "[plot] Restored missing job manifest from the collection reservation: "
                              << io::path_text(restored) << '\n';
                if (!collection_given) collection = series->next;
                if (!skip_existing) {
                    auto free_range = [&] {
                        for (int i = 0; i < num; ++i) if (series->used[(collection + i) % 256]) return false;
                        return true;
                    };
                    if (!collection_given)
                        for (int i = 0; i < 256 && !free_range(); ++i) collection = (collection + 1) % 256;
                    if (!free_range())
                        throw std::invalid_argument("collection indices already reserved. Use --resume for the last job, omit --collection to find free indices, or choose a new --collection-set name");
                }
                manifest_path = io::path_text(series->manifest);
                if (!plot_quiet)
                    std::cerr << "[plot] Collection set " << *collection_set << " shares one group ID. Starting index " << collection
                              << ", " << num << " file(s). Filters below 8 bits can match multiple indices.\n";
            } else if (!plot_quiet && (collection_given || num > 1)) {
                std::cerr << "[plot] Independent group IDs can pass together. For one drive, use fill or plot --collection-set NAME.\n";
            }
            auto const publication_time = std::time(nullptr);
            auto index_for = [&](int i) { return series ? (collection + i) % 256 : collection; };
            auto set_output = [&](pos2gpu::BatchEntry& e, int i) {
                e.collection = index_for(i);
                e.plot_id = pos2gpu::plot_id_for_group(e.group_id, 0, uint8_t(e.collection));
                e.out_dir = out_dir;
                e.out_name = e.grouped || e.collection
                    ? pos2gpu::group_plot_basename(e.group_id, e.strength, e.collection, e.group_members, publication_time)
                    : pos2gpu::singleton_plot_basename(e.group_id, e.k, e.plot_index);
            };
            auto derive_entry = [&](int i, std::array<uint8_t, 32> const& base, bool grouped) {
                pos2gpu::check_plot_cancelled();
                if (series && series->anchor) {
                    auto e = *series->anchor;
                    e.grouped = grouped;
                    e.group_members = group_members;
                    set_output(e, i);
                    return e;
                }
                uint8_t seed[32];
                if (have_base_seed) {
                    int rc = pos2_keygen_derive_subseed(
                        base.data(),
                        static_cast<uint64_t>(i),
                        seed);
                    if (rc != POS2_OK) throw std::runtime_error("subseed derivation failed (rc=" + std::to_string(rc) + ")");
                } else {
                    pos2gpu::read_random_bytes(seed, sizeof(seed));
                }

                uint8_t group_id[32];
                std::vector<uint8_t> memo(pool_kind == POS2_POOL_PH ? POS2_CONTRACT_MEMO_BYTES : POS2_POOL_KEY_MEMO_BYTES);
                size_t memo_len = memo.size();
                int rc = pos2_keygen_derive_group(
                    seed, sizeof(seed), farmer_pk.data(), pool_key.data(), pool_kind,
                    static_cast<uint8_t>(strength), group_id, memo.data(), &memo_len);
                if (rc != POS2_OK) throw std::runtime_error("pos2_keygen_derive_group failed (rc=" + std::to_string(rc) + ")");
                memo.resize(memo_len);

                pos2gpu::BatchEntry e;
                e.k          = k;
                e.strength   = strength;
                e.plot_index = 0;
                e.grouped = grouped;
                e.group_members = group_members;
                e.testnet    = testnet;
                std::copy(group_id, group_id + 32, e.group_id.begin());
                e.memo       = std::move(memo);
                set_output(e, i);
                if (series) series->anchor = e;
                return e;
            };
#ifdef XCHPLOT2_GROUP_COMMANDS
            std::string enrollment_owner;
            std::optional<bool> has_plotting_pool;
            auto enrolled = [&] {
                if (!has_plotting_pool)
                    has_plotting_pool = pos2gpu::saved_compute_available(compute_directory, &enrollment_owner, false);
                return *has_plotting_pool;
            };
#endif
            auto const destination = io::resolved_path(output_directory);
            bool unknown_seed_owner = false;
            auto matches_request = [&](std::vector<pos2gpu::BatchEntry> const& job, std::optional<std::string> const& saved_owner) {
                if (job.size() != static_cast<size_t>(num)) return false;
                int index = 0;
                for (auto const& e : job) {
                    pos2gpu::check_plot_cancelled();
                    if (e.k != k || e.strength != strength || e.testnet != testnet || e.raw || e.plot_index != 0 ||
                        e.grouped != job.front().grouped || e.group_members != group_members || e.collection != index_for(index++) ||
                        (series && e.group_id != series->anchor->group_id) ||
                        io::resolved_path(io::native_path(e.out_dir)) != destination || e.memo.size() != memo_prefix.size() + 32 ||
                        !std::equal(memo_prefix.begin(), memo_prefix.end(), e.memo.begin())) return false;
                }
                if (saved_owner && !saved_owner->empty() && !requested_owner.empty() && requested_owner != *saved_owner)
                    return false;
                if (!have_base_seed) return true;
                auto matches_seed = [&](std::array<uint8_t, 32> const& seed) {
                    for (size_t i = 0; i < job.size(); ++i) {
                        auto const expected = derive_entry(int(i), seed, job[i].grouped);
                        if (!i && expected.group_id != job[i].group_id) return false;
                        if (expected.group_id != job[i].group_id || expected.memo != job[i].memo || expected.plot_id != job[i].plot_id)
                            throw std::invalid_argument("saved entries do not match the requested seed; restore the original job manifest");
                    }
                    return true;
                };
                if (!saved_owner || saved_owner->empty()) {
                    if ((!job.front().grouped || requested_owner.empty()) && matches_seed(base_seed)) return true;
                    if (saved_owner) return false;
                }
#ifdef XCHPLOT2_GROUP_COMMANDS
                if (!job.front().grouped) return false;
                auto owner = saved_owner.value_or(requested_owner);
                if (owner.empty()) { enrolled(); owner = enrollment_owner; }
                if (!owner.empty() && matches_seed(pos2gpu::compute_owner_seed(base_seed, owner))) return true;
                // Older grouped manifests did not record their storage owner.
                // A changed enrollment cannot distinguish one from a different seed.
                if (!saved_owner && requested_owner.empty()) unknown_seed_owner = true;
#endif
                return false;
            };
            auto job_path = io::native_path(manifest_path);
            std::vector<pos2gpu::BatchEntry> entries;
            std::optional<std::string> seed_owner;
            if (skip_existing) {
                if (!job_path.empty() && (!have_base_seed || std::filesystem::exists(pos2gpu::private_storage_path(job_path)))) {
                    entries = pos2gpu::parse_manifest(io::path_text(job_path), nullptr, &seed_owner);
                    if (!matches_request(entries, seed_owner))
                        throw std::invalid_argument("manifest does not match the requested keys, seed, plot parameters, or output directory");
                } else if (job_path.empty() && std::filesystem::exists(pos2gpu::private_storage_path(output_directory))) {
                    auto find_saved_job = [&](std::filesystem::path const& directory) {
                      pos2gpu::for_each_private_entry(directory, [&](auto const& filename) {
                        pos2gpu::check_plot_cancelled();
                        auto const name = io::path_text(filename);
                        if (!name.starts_with("xchplot2-job-") || !name.ends_with(".tsv")) return;
                        auto const file = directory / filename;
                        std::optional<std::string> owner;
                        std::vector<pos2gpu::BatchEntry> candidate;
                        try { candidate = pos2gpu::read_owned_plot_job(file, owner); }
                        catch (pos2gpu::PlotInterrupted const&) { throw; }
                        catch (std::exception const& error) {
                            throw std::runtime_error(std::string(error.what()) +
                                "\n[plot] To resume a different job, add --manifest FILE or run batch FILE --resume.");
                        }
                        if (candidate.empty() || !matches_request(candidate, owner)) return;
                        if (!entries.empty())
                            throw std::invalid_argument("multiple matching jobs; select --manifest FILE or run batch FILE --resume");
                        entries = std::move(candidate);
                        job_path = file;
                        seed_owner = std::move(owner);
                      });
                    };
                    find_saved_job(output_directory);
                    auto const state = pos2gpu::private_plot_job_directory(output_directory, false);
                    if (!state.empty()) find_saved_job(state);
                }
                if (entries.empty() && (!have_base_seed || unknown_seed_owner))
                    throw std::invalid_argument("no saved job matches this request; restore the original manifest and use --manifest FILE, or start a new job without --resume");
            }
            bool const recovered = !entries.empty();
            bool group_requested;
            if (recovered) {
                if (!have_base_seed) check_saved_plot_keys(entries);
                group_requested = entries.front().grouped;
                if (!group_requested) check_ordinary_job_options(plot_streaming_tier, group_options);
            } else {
                // The member count describes the output. Only new jobs choose an executor.
                group_requested = group_members > 1 || plot_streaming_tier == "pool" || !group_executor_options(group_options).empty();
#ifdef XCHPLOT2_GROUP_COMMANDS
                if (!group_requested && compute != "off") group_requested = enrolled();
#endif
            }
            if (group_requested && !single_member_tuning.empty()) {
                std::cerr << "Error: " << single_member_tuning << " requires single-member plotting\n";
                return 1;
            }
            if (group_requested && !group_commands_available()) return 1;
            pos2gpu::GroupOptions parsed_group_options;
#ifdef XCHPLOT2_GROUP_COMMANDS
            if (group_requested) {
                parsed_group_options = pos2gpu::group_batch_options(opts, group_arguments(group_options), devices.group_position);
                parsed_group_options.command_started = command_started;
                if (!recovered) seed_owner.emplace();
                if (have_base_seed && !recovered) {
                    seed_owner = parsed_group_options.seed_owner.value_or(
                        parsed_group_options.pool_broker.empty() ? "" : parsed_group_options.pool_owner);
                    if (!seed_owner->empty()) base_seed = pos2gpu::compute_owner_seed(base_seed, *seed_owner);
                }
            }
#endif
            pos2gpu::check_plot_cancelled();
            std::filesystem::create_directories(pos2gpu::private_storage_path(output_directory, true));
            entries.reserve(static_cast<size_t>(num));
            for (int i = 0; !recovered && i < num; ++i) {
                entries.push_back(derive_entry(i, base_seed, group_requested));
                if (verbose) {
                    std::cerr << "[plot] prepared " << (i + 1) << "/" << num
                              << " " << entries.back().out_name << "\n";
                }
            }
            pos2gpu::check_plot_cancelled();
            if (job_path.empty())
                job_path = output_directory / ("xchplot2-job-" + pos2gpu::plot_id_hex(entries.front().plot_id)
                    + "-k" + std::to_string(k) + "-n" + std::to_string(num)
                    + (group_requested ? "-m" + std::to_string(group_members) : "") + (testnet ? "-testnet" : "") + ".tsv");
            bool saved_locators;
            auto save_job = [&] {
                saved_locators = recovered;
                // A seeded repeat can cross a publication minute or predate the
                // current naming convention. Retain its original private locators.
                if (!saved_locators && have_base_seed && std::filesystem::exists(pos2gpu::private_storage_path(job_path))) {
                    std::optional<std::string> owner;
                    auto saved = pos2gpu::read_owned_plot_job(job_path, owner);
                    if (std::equal(entries.begin(), entries.end(), saved.begin(), saved.end(), [](auto expected, auto const& previous) {
                        expected.out_name = previous.out_name;
                        return expected == previous;
                    })) {
                        entries = std::move(saved);
                        saved_locators = true;
                    }
                }
#ifdef XCHPLOT2_GROUP_COMMANDS
                // A rebuilt job should record the verified publication, even
                // when the predicted timestamp or the filename has changed.
                if (!saved_locators) pos2gpu::locate_saved_plot_outputs(entries, opts);
#endif
                pos2gpu::write_manifest(io::path_text(job_path), entries, seed_owner, series && !recovered);
            };
            try { save_job(); }
            catch (pos2gpu::PrivateStorageUnavailable const& error) {
                if (series)
                    throw std::runtime_error(std::string(error.what()) + ". Keep the whole collection set in " +
                        io::path_text(job_path.parent_path()) + " on storage that enforces owner-only permissions, then retry");
                if (!manifest_path.empty() || recovered)
                    throw std::runtime_error("cannot protect the private job manifest at " + io::path_text(job_path) +
                        ". Select an owner-only location with --manifest FILE, or omit --manifest for a new job to use the default location");
                job_path = pos2gpu::private_plot_job_directory(output_directory, true) / job_path.filename();
                save_job();
            }
            if (!plot_quiet)
                std::cerr << "[plot] " << (recovered ? "resuming" : "saved")
                          << " job: " << io::path_text(job_path)
                          << " (reuse with batch FILE --resume)\n";
            recovery.manifest = io::absolute_path(job_path);
            if (group_grow::DashboardTerminal::available(opts.tui)) opts.dashboard = std::make_shared<group_grow::DashboardTerminal>(false,
                group_grow::DashboardTerminal::PoolPicker::Dashboard, group_grow::resolve_dashboard_appearance(opts.appearance), opts.tui);
            std::mutex output_mutex;
            opts.on_plot_ready = [&](pos2gpu::BatchEntry const& entry) {
                auto path = io::path_text(io::native_path(entry.out_dir) / io::native_path(entry.out_name));
                if (opts.dashboard) opts.dashboard->output_path(path);
                else {
                    std::lock_guard lock(output_mutex);
                    std::cout << path << '\n' << std::flush;
                }
            };
            pos2gpu::BatchResult res;
#ifdef XCHPLOT2_GROUP_COMMANDS
            if (group_requested) recovery.track_groups(entries);
#endif
            pos2gpu::check_plot_cancelled();
#ifdef XCHPLOT2_GROUP_COMMANDS
            // An intact manifest retains its original locators on disk.
            if (saved_locators) pos2gpu::locate_saved_plot_outputs(entries, opts);
            if (group_requested) res = pos2gpu::run_group_batch(entries, opts, std::move(parsed_group_options));
            else
#endif
                res = pos2gpu::run_batch(entries, opts);
            if (opts.dashboard) opts.dashboard->suspend();
            if (!plot_quiet) print_run_summary("[plot]", res, verbose, group_requested, recovery.single_collection());
            auto const status = batch_exit_code(res, entries.size());
            if (status) recovery.print(res.gpu_admission_failed || !res.lost_gpu_devices.empty());
            return status;
        } catch (pos2gpu::PlotInterrupted const& e) {
            if (opts.dashboard) opts.dashboard->suspend();
            std::cerr << "[plot] " << e.what() << "\n";
            recovery.print();
            return 4;
        } catch (std::exception const& e) {
            if (opts.dashboard) opts.dashboard->suspend();
            std::cerr << "[plot] FAILED: " << e.what() << "\n";
            recovery.print(pos2gpu::batch_gpu_unavailable(e), &e);
            return 2;
        }
    }

    if (mode == "completions") {
        // Shell completion script generator.
        // MSVC limits each string literal to 16,380 bytes.
        //   xchplot2 completions bash | source /dev/stdin
        //   xchplot2 completions zsh  > _xchplot2 + add to fpath
        //   xchplot2 completions fish > ~/.config/fish/completions/xchplot2.fish
        if (argc < 3) {
            print_command_help(argv[0], mode, std::cerr);
            return 1;
        }
        if (command_help(argv[0], mode, argv[2])) return 0;
        std::string const shell = argv[2];
        std::ostringstream completion;
        // Reuse the command's config rules, adding aliases and CLI-only
        // options. Plan and fill also accept the web view with --status.
        auto command_flags = [](std::string_view command) {
            std::string flags = "-h --help --help-all --config -q -v";
            if (command == "bench") flags += " -k -s -n -o -d -M -t";
            if (command == "plan" || command == "fill")
                flags += " -F -r -k -s -g -f -p -c -S -d -M -t -j --repair-only --repair-damaged --web --no-web --web-dir";
            if (command == "status" || pos2gpu::config_detail::has_word(pos2gpu::config_detail::farm_control, command))
                flags += command == "retire" ? " -M" : " -M -F";
            if (command == "compute.join") flags += " --no-discovery";
            for (auto const& rule : pos2gpu::config_detail::rules) {
                if (!pos2gpu::config_detail::applies(rule.sections, command)) continue;
                std::istringstream names{std::string(rule.names)};
                for (std::string name; names >> name;) {
                    if (name == "testnet" || name == "reclaim-before-bytes") continue;
                    if ((command == "retire" && name == "from-plan") || (command == "status" && name == "status")) continue;
                    flags += " --" + name;
                    if (rule.type == pos2gpu::config_detail::Value::flag) flags += " --no-" + name;
                }
            }
            return flags;
        };
        if (shell == "bash") {
#ifdef XCHPLOT2_NATIVE_CUDA
            constexpr char sycl_switch[] = "", sycl_option[] = "";
#else
            constexpr char sycl_switch[] = "|--sycl-cpu-test", sycl_option[] = " --sycl-cpu-test";
#endif
            completion << R"(# bash completion for xchplot2 — source this from ~/.bashrc:
#     source <(xchplot2 completions bash)
_xchplot2() {
    local cur prev words cword path
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    local subcmds="doctor plan plot fill status pause drain resume retire grow compute practice phone market batch bench test devices verify parity-check completions"
    local tiers=")" << group_grow::streaming_tier_names << R"("
    case "${COMP_WORDS[1]}" in
        plot|batch|plan|fill|grow) tiers+=" pool" ;;
        compute) [[ "${COMP_WORDS[2]}" == join ]] && tiers+=" pool" ;;
    esac
    local devices_tokens="all gpu cpu 0 1 2 3"
    case "${COMP_WORDS[1]}" in
        verify|market|bench|plan|fill) devices_tokens+=" gpu0 gpu1 gpu2 gpu3" ;;
    esac
    if [[ "${COMP_WORDS[1]}" == plan || "${COMP_WORDS[1]}" == fill || "${COMP_WORDS[1]}" == status || "${COMP_WORDS[1]}" == pause || "${COMP_WORDS[1]}" == drain || "${COMP_WORDS[1]}" == resume || "${COMP_WORDS[1]}" == retire ]]; then
        local i option paths="" values=0 literal=0
        for ((i=2; i<COMP_CWORD; ++i)); do
            if [[ -n "$paths" && "${COMP_WORDS[i]}" != -* ]]; then
                continue
            elif ((values)); then
                ((--values))
            else
                paths=""
                option="${COMP_WORDS[i]}"
                case "${COMP_WORDS[i]}" in
                    --) literal=1; break ;;
                    --relocate|--harvester-log) values=2 ;;
                    --temp-dirs|--exclude-destination|--farm-config) paths="$option" ;;
                    --replot|--no-replot|--discover-farm|--no-discover-farm|--directory-only|--no-directory-only) ;;
                    --policy-only|--no-policy-only|--upgrade-job|--no-upgrade-job) ;;
                    -r|--resume|--no-resume|--plan-only|--no-plan-only|--compare|--no-compare|--metadata-only|--no-metadata-only|--assess-jobs|--no-assess-jobs|--inventory|--no-inventory|--status|--no-status|--watch|--no-watch|--web|--no-web|--tui|--no-tui|--inspect|--no-inspect|--live|--no-live|--revalidate|--no-revalidate|--calibrate|--no-calibrate|--extend|--no-extend|--update|--no-update|--cancel-update|--no-cancel-update|--allow-missing|--no-allow-missing|--repair-only|--json|--no-json|-q|--quiet|--no-quiet|-v|--verbose|--no-verbose|--progress|--no-progress|-h|--help|--help-all) ;;
                    -*) values=1 ;;
                esac
            fi
        done
        if ((literal)); then
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -f -- "$cur")
            return 0
        fi
        if [[ -n "$paths" && "$cur" != -* ]]; then
            local kind=-d
            [[ "$paths" == --farm-config ]] && kind=-f
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen "$kind" -- "$cur")
            return 0
        fi
        if ((values)) && [[ "$option" == --relocate || "$option" == --harvester-log ]]; then
            local kind=-d
            [[ "$option" == --harvester-log && "$values" == 1 ]] && kind=-f
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen "$kind" -- "$cur")
            return 0
        fi
    fi
    case "${prev}" in
        --tier)            COMPREPLY=( $(compgen -W "${tiers}" -- "$cur") ); return 0 ;;
        -d|--devices)      COMPREPLY=( $(compgen -W "${devices_tokens}" -- "$cur") ); return 0 ;;
        --cpu-workers)
            case "${COMP_WORDS[1]}" in
                plot|batch|bench) COMPREPLY=( $(compgen -W "auto max off" -- "$cur") ) ;;
            esac
            return 0 ;;
        --pace) COMPREPLY=( $(compgen -W "unlimited transition" -- "$cur") ); return 0 ;;
        --scratch-write-limit) COMPREPLY=( $(compgen -W "0 unlimited" -- "$cur") ); return 0 ;;
        --compute|--replot-delete-ahead) COMPREPLY=( $(compgen -W "auto off" -- "$cur") ); return 0 ;;
        --farming-objective) COMPREPLY=( $(compgen -W "auto idle latency energy" -- "$cur") ); return 0 ;;
        --replot-objective) COMPREPLY=( $(compgen -W "balanced continuity fastest efficient" -- "$cur") ); return 0 ;;
        --tui-layout) COMPREPLY=( $(compgen -W "instrument explorer" -- "$cur") ); return 0 ;;
        --tui-theme) COMPREPLY=( $(compgen -W "auto mint amber light terminal mono" -- "$cur") ); return 0 ;;
        --compute-output) COMPREPLY=( $(compgen -W "auto packed encoded" -- "$cur") ); return 0 ;;
        --compute-writers) COMPREPLY=( $(compgen -W "auto" -- "$cur") ); return 0 ;;
        --compute-local|--discovery|--pairing|--io-overlap|--cache-release) COMPREPLY=( $(compgen -W "on off" -- "$cur") ); return 0 ;;
        --broker-policy|--join-policy) COMPREPLY=( $(compgen -W "open approve code invite" -- "$cur") ); return 0 ;;
        --backend|--offer-backend) COMPREPLY=( $(compgen -W "auto cpu gpu" -- "$cur") ); return 0 ;;
        --construction)    COMPREPLY=( $(compgen -W "auto incremental staged merged external" -- "$cur") ); return 0 ;;
        --checkpoint-bytes) COMPREPLY=( $(compgen -W "auto" -- "$cur") ); return 0 ;;
        --alternative)     COMPREPLY=( $(compgen -W "memory eligible-groups deadline cpu-cores lookup-workers capacity" -- "$cur") ); return 0 ;;
        --replot-verification) COMPREPLY=( $(compgen -W "structural sampled strict" -- "$cur") ); return 0 ;;
        --replot-confirmation) COMPREPLY=( $(compgen -W "directory file" -- "$cur") ); return 0 ;;
        -o|--out|-t|--temp-dir|--web-dir|--incremental|--relocate|--discover-drives|--mounts-under|--destination|--chia-root|--directory|--compute-directory|--replot-source-root|--replot-exclude-root)
            local kind=-d
            [[ "${COMP_WORDS[1]}" == market && "$prev" == --directory ]] && kind=-f
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen "$kind" -- "$cur")
            return 0 ;;
        -M|--max-host-ram|--leave-free|--headroom-bytes|-j|--workers|--farm-adapter-timeout-ms|--replot-proof-first-groups|--replot-proof-every-groups) return 0 ;;
        --harvester)
            if [[ "${COMP_WORDS[1]}" == compute ]]; then
                COMPREPLY=( $(compgen -W "local" -- "$cur") )
                return 0
            fi
            COMPREPLY=( $(compgen -W "local off" -- "$cur") )
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -f -- "$cur")
            return 0 ;;
        --farm-adapter) COMPREPLY=( $(compgen -W "chia gigahorse drchia" -- "$cur") ); return 0 ;;
        --invitation|--manifest|--repair-damaged|--save-plan|-F|--from-plan|--replot-inventory|--save-profile|--chia-executable|--paths-from|--paths0-from|--config|--out-name|--dir|--ca|--cert|--key|--tls-ca|--tls-cert|--tls-key|--compute-ca|--compute-cert|--compute-key)
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -f -- "$cur")
            return 0 ;;
        -f|--farmer-pk|-p|--pool-pk|--pool-ph|-c|--seed|-S|--collection-set) return 0 ;;
        compute)           COMPREPLY=( $(compgen -W "create invite join leave plotting discover approve deny configure firewall members revoke renew-request renew-sign renew-import policy-export policy-import status pause drain resume service broker" -- "$cur") ); return 0 ;;
        plotting)          if [[ "${COMP_WORDS[1]}" == compute ]]; then COMPREPLY=( $(compgen -W "add-pool remove-pool" -- "$cur") ); return 0; fi ;;
        service)           if [[ "${COMP_WORDS[1]}" == compute ]]; then COMPREPLY=( $(compgen -W "install start stop restart status remove print" -- "$cur") ); return 0; fi ;;
        --lend-when)       COMPREPLY=( $(compgen -W "available idle" -- "$cur") ); return 0 ;;
        --firewall)        COMPREPLY=( $(compgen -W "firewalld ufw windows" -- "$cur") ); return 0 ;;
        --phase-timing|--gpu-trace|--check-vram|--adaptive-cpu|--host-guard|--allow-ram-temp|--pipeline-peer-copy)" << sycl_switch << R"() COMPREPLY=( $(compgen -W "on off" -- "$cur") ); return 0 ;;
        --role)            if [[ "${COMP_WORDS[2]}" == firewall ]]; then COMPREPLY=( $(compgen -W "worker broker both" -- "$cur") ); else COMPREPLY=( $(compgen -W "worker broker" -- "$cur") ); fi; return 0 ;;
        completions)       COMPREPLY=( $(compgen -W "bash zsh fish" -- "$cur") ); return 0 ;;
    esac
    if [ $COMP_CWORD -eq 1 ]; then
        COMPREPLY=( $(compgen -W "${subcmds} --version -V --help -h" -- "$cur") )
        return 0
    fi
    if [[ "${COMP_WORDS[1]}" == market ]]; then
        local i=2 choice="" options="--help --network --profile --chia-root --chia-executable"
        while (( i < COMP_CWORD )); do
            case "${COMP_WORDS[i]}" in
                --profile|--network|--chia-root|--chia-executable) ((i+=2)) ;;
                --*=*) ((i+=1)) ;;
                *) choice="${COMP_WORDS[i]}"; break ;;
            esac
        done
        case "$choice" in
            "") options+=" demo estimate earn find check save forget room hire status resume cancel settle refund undo pool offers" ;;
            demo) options+=" --direct" ;;
            estimate) options+=" --seconds-per-member --sample --file-bytes --watts --kwh-price --idle-watts --cost-per-hour --cost-per-gb --margin --upload-mbps --wait-seconds --asset-value --price --asset --group-members --strength --devices --max-host-ram --max-vram --temp-dir" ;;
            earn) options+=" --check --continuous --price --payout --asset --pool --public --relay-only --max-members --group-members --strength --allow-wallet --auto-settle --devices --max-host-ram --max-vram --temp-dir --listen --advertise" ;;
            find) options+=" --public --saved-only --directory --discovery --interface" ;;
            save) options+=" --directory" ;;
            check|offers) options+=" --public" ;;
            hire) options+=" --public --relay-only --budget --max-price --max-fee --asset --provider --payment --fill --members --temp-dir --groups --group-members --collection --strength --deadline --preview --out --farmer-pk --pool-contract-address --refund" ;;
            status) options+=" --chain" ;;
            resume) options+=" --link" ;;
            cancel) options+=" --link --provider" ;;
            settle|refund|undo) options+=" --submit --coin --fee" ;;
            pool) options+=" --public --peer --relay-limit --listen --advertise --discovery --name --interface" ;;
        esac
        case "$prev" in
            --network) options="testnet11 simulator" ;;
            --discovery) options="on off" ;;
            --relay-limit) options="0 unlimited" ;;
            --payment) options="escrow wallet" ;;
            --fee) options="auto fast standard economy" ;;
            --asset) options="XCH" ;;
            --fill|--chia-executable)
                local kind=-d
                [[ "$prev" == --chia-executable ]] && kind=-f
                while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen "$kind" -- "$cur")
                return 0 ;;
        esac
        COMPREPLY=( $(compgen -W "$options" -- "$cur") )
        return 0
    fi
    if [[ "${COMP_WORDS[1]}" == practice ]]; then
        if [[ "$prev" == --keep ]]; then
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -f -- "$cur")
        else
            COMPREPLY=( $(compgen -W "--keep --help" -- "$cur") )
        fi
        return 0
    fi
    if [[ "${COMP_WORDS[1]}" == phone ]]; then
        if [[ "$prev" == --apk ]]; then
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -f -- "$cur")
        else
            COMPREPLY=( $(compgen -W "--address --port --broker --apk --help" -- "$cur") )
        fi
        return 0
    fi
    if [[ "${COMP_WORDS[1]}" == doctor ]]; then
        if [[ "$cur" == -* ]]; then
            COMPREPLY=( $(compgen -W "--replot --no-replot --live --no-live --inspect --no-inspect --compute-directory -c --pool-contract-address --chia-root --chia-executable --json --no-json --config -h --help --help-all -q --quiet --no-quiet -v --verbose --no-verbose" -- "$cur") )
        else
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -d -- "$cur")
        fi
        return 0
    fi
    if [[ "${COMP_WORDS[1]}" == verify ]]; then
        if [[ "$cur" == -* ]]; then
            COMPREPLY=( $(compgen -W "--trials -n --full --no-full --recursive --no-recursive --incremental --no-incremental --idle-only --no-idle-only --progress --no-progress --json --no-json -d --devices -v --verbose --no-verbose -q --quiet --no-quiet --config -h --help --help-all" -- "$cur") )
        elif [[ "$prev" != --trials && "$prev" != -n ]]; then
            while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -f -- "$cur")
        fi
        return 0
    fi
    if [[ "$cur" == -* ]]; then
        local flags=""
        case "${COMP_WORDS[1]}" in
            plan) flags=")" << command_flags("plan") << R"(" ;;
            fill) flags=")" << command_flags("fill") << R"(" ;;
            status) flags=")" << command_flags("status") << R"(" ;;
            pause|drain) flags=")" << command_flags("pause") << R"(" ;;
            resume) flags=")" << command_flags("resume") << R"(" ;;
            retire) flags=")" << command_flags("retire") << R"(" ;;
            bench) flags=")" << command_flags("bench") << R"(" ;;
            compute) [[ "${COMP_WORDS[2]}" == join ]] && flags=")" << command_flags("compute.join") << R"(" ;;
        esac
        if [[ -n "$flags" ]]; then
            COMPREPLY=( $(compgen -W "$flags" -- "$cur") )
            return 0
        fi
        COMPREPLY=( $(compgen -W "-v --verbose --no-verbose -q --quiet --no-quiet --tui --no-tui --tui-layout --tui-theme --progress --no-progress --cpu --cpu-workers --tier --devices --shard-plot --pipeline-plot --host-bounce --skip-existing --resume --manifest --config --strategy --pipeline-depth --pipeline-stage-tiers --max-vram --vram-margin --phase-timing --gpu-trace --check-vram --reserve-ram --adaptive-cpu --host-guard --drain-slots --spill-io-threads --allow-ram-temp --pipeline-peer-copy)" << sycl_option << R"( --lend-when --max-host-ram --temp-dir --auto-spill --no-auto-spill --continue-on-error --warmup --keep --compute-only --target-size --json --trials --full --no-full --k --num --strength --plot-index --collection --collection-set --out --farmer-pk --pool-pk --pool-ph --pool-contract-address --seed --raw --no-raw --memo --out-name --profile --no-profile --gpu-all --no-gpu-all --dir --compute --compute-directory --compute-local --directory --invitation --pool --background --no-background --no-start --pairing --broker-policy --join-policy --name --interface --discovery --role --worker --limit --max-brokers --broker-port --worker-port --firewall --from --zone --ca --cert --key --generation-threads --max-task-bytes --max-window-chunks --max-batch-members --task-timeout-ms --tls-timeout-ms --group-members --plan-only --alternative --upgrade-job --no-upgrade-job --policy-only --no-policy-only --metadata-only --no-metadata-only --compare --no-compare --assess-jobs --no-assess-jobs --inventory --no-inventory --status --no-status --watch --no-watch --web --no-web --web-dir --inspect --no-inspect --live --no-live --destination --revalidate --no-revalidate --replot --no-replot --replot-inventory --replot-confirmation --discover-farm --no-discover-farm --farm-config --exclude-destination --temp-dirs --replot-verification --replot-proof-first-groups --replot-proof-every-groups --replot-source-root --replot-exclude-root --replot-max-source-files --replot-max-source-bytes --replot-objective --replot-delete-ahead --farm-adapter --farm-adapter-timeout-ms --calibrate --no-calibrate --calibration-samples --calibration-timeout-ms --calibration-memory-bytes --save-plan -F --from-plan --save-profile --resource-setting --harvester --harvester-log --chia-root --chia-executable --help-all --paths-from --paths0-from --discover-drives --mounts-under --extend --update --cancel-update --allow-missing --repair-only --repair-damaged --relocate --construction --backend --device --workers --batch-members --max-members --max-groups --max-total-members --capacity-bytes --leave-free --headroom-bytes --destination-temp --temp-capacity-bytes --scratch-write-limit --member-storage --window-bytes --checkpoint-bytes --io-overlap --generation-overlap --cache-release --farming-reader --farming-objective --farming-standby-seconds --farming-wake-ms --farming-cores --farming-lookup-workers --farming-memory-bytes --farming-index-cache-bytes --farming-filter-bits --farming-future-filter-bits --farming-deadline-ms --farming-chain-us-per-member --farming-index-ns-per-entry --farming-cpu-work-weight --farming-io-work-weight --farming-max-eligible-groups --compute-broker --compute-owner-id --compute-ca --compute-cert --compute-key --compute-inflight --compute-output --compute-writers --compute-codec-ram --compute-timeout-ms --compute-socket-timeout-ms --compute-frame-bytes --compute-listen --compute-advertise --offer-ram --offer-cpus --offer-vram --offer-slots --offer-backend --listen --advertise --broker --tls-ca --tls-cert --tls-key --timeout-ms --lease-ms --worker-ms --control-threads --max-connections --idle-ms --owner-share --max-workers --max-owners --max-tasks --max-frame-bytes -k -n -s -f -p -c -o -i -g -S -d -t -M -r -j --help" -- "$cur") )
        return 0
    fi
    if [[ "${COMP_WORDS[1]}" == plan || "${COMP_WORDS[1]}" == fill || "${COMP_WORDS[1]}" == status || "${COMP_WORDS[1]}" == pause || "${COMP_WORDS[1]}" == drain || "${COMP_WORDS[1]}" == resume || "${COMP_WORDS[1]}" == retire ]]; then
        while IFS= read -r path; do COMPREPLY+=("$path"); done < <(compgen -f -- "$cur")
    fi
}
complete -F _xchplot2 xchplot2
)";
        } else if (shell == "zsh") {
            completion << R"zsh(#compdef xchplot2
_xchplot2() {
    local -a subcmds
    local state
    local tiers=")zsh" << group_grow::streaming_tier_names << R"zsh("
    case "${words[2]}" in
        plot|batch|plan|fill|grow) tiers+=" pool" ;;
        compute) [[ "${words[3]}" == join ]] && tiers+=" pool" ;;
    esac
    local positional='1:command:'
    subcmds=(practice:"Make and check a test plot offline" phone:"Connect a phone" market:"Trade plotting work with test coins" doctor:"Check the plotting setup" plan:"Preview farming layout" fill:"Fill destination drives" status:"Inspect farm progress" pause:"Pause at a safe checkpoint" drain:"Finish started files, then stop" resume:"Continue paused or drained work" retire:"Detach destinations, keep plots" grow:"Extend an existing group" compute:"Share compute" batch:"Run a manifest of plots" plot:"Single-plot farmable mode" bench:"Measure plotting throughput" test:"Single test plot" devices:"List available GPU/CPU" verify:"Verify a plot file" parity-check:"Run parity tests" completions:"Emit shell completion script")
    if (( CURRENT == 2 )); then
        _arguments '-V[Print version and source revision]' '--version[Print version and source revision]' \
            '-h[Show help]' '--help[Show help]' '1:subcommand:->command'
        if [[ "$state" == command ]]; then _describe 'subcommand' subcmds; fi
        return
    fi
    if [[ "${words[2]}" == compute && $CURRENT -eq 3 ]]; then
        _values 'compute command' create invite join leave plotting discover approve deny configure firewall members revoke renew-request renew-sign renew-import policy-export policy-import status pause drain resume service broker
        return
    fi
    if [[ "${words[2]}" == compute && "${words[3]}" == plotting && $CURRENT -eq 4 ]]; then
        _values 'plotting command' add-pool remove-pool
        return
    fi
    if [[ "${words[2]}" == compute && "${words[3]}" == service && $CURRENT -eq 4 ]]; then
        _values 'service command' install start stop restart status remove print
        return
    fi
    if [[ "${words[2]}" == market ]]; then
        local -a market_options
        local choice
        market_options=('--profile[Local profile]:name:' '--network[Test network]:network:(testnet11 simulator)'
            '--chia-root[Chia root]:directory:_directories' '--chia-executable[Chia CLI]:file:_files' '--help[Show help]')
        local i=3
        while (( i < CURRENT )); do
            case "${words[i]}" in
                --profile|--network|--chia-root|--chia-executable) ((i+=2)) ;;
                --*=*) ((i+=1)) ;;
                *) choice="${words[i]}"; break ;;
            esac
        done
        case "$choice" in
            "") market_options+=('*:command:(demo estimate earn find check save forget room hire status resume cancel settle refund undo pool offers)') ;;
            demo) market_options+=('--direct[Use a direct connection]') ;;
            estimate) market_options+=('--seconds-per-member:seconds:' '--sample[Time one temporary file]' '--file-bytes:bytes:'
                '--watts:watts:' '--kwh-price:cost:' '--idle-watts:watts:' '--cost-per-hour:cost:' '--cost-per-gb:cost:'
                '--margin:percent:' '--upload-mbps:Mbps:' '--wait-seconds:seconds:' '--asset-value:value:') ;;
            earn) market_options+=('--check[Check hardware without offering]' '--continuous[Keep serving prepaid orders]' '--payout:address:'
                '--pool:pool or room:' '--max-members:members:' '--allow-wallet' '--auto-settle') ;;
            find) market_options+=('--saved-only[Browse saved names offline]' '*--directory:source:_files') ;;
            save) market_options+=('--directory:source:_files') ;;
            hire) market_options+=('--budget:total:' '--max-price:price:' '--max-fee:TXCH:' '--provider:key:' '--payment:payment:(escrow wallet)'
                '--fill:running fill:_directories' '--members:members:' {-t,--temp-dir}':temporary directory:_directories'
                {-n,--groups}':files:' '--collection:index:' '--deadline:duration:' '--preview'
                {-o,--out}':folder:_directories' {-f,--farmer-pk}':key:' {-c,--pool-contract-address}':address:' '--refund:address:') ;;
            status) market_options+=('--chain[Check payments]') ;;
            resume) market_options+=('--link:updated invitation:') ;;
            cancel) market_options+=('--provider[Stop a provider order]' '--link:updated invitation:') ;;
            settle|refund|undo) market_options+=('--submit[Submit a test payment]' '--coin:coin ID:' '--fee:fee:(auto fast standard economy)') ;;
            pool) market_options+=('--public[Accept anyone with this link]' '*--peer:public pool:'
                '--relay-limit:monthly size:' '--name:LAN name:') ;;
        esac
        if [[ $choice == find || $choice == check || $choice == earn || $choice == hire || $choice == offers ]]; then
            market_options+=('--public[Use live community pools]')
        fi
        if [[ $choice == earn || $choice == hire ]]; then
            market_options+=('--relay-only[Skip direct transfers]')
        fi
        if [[ $choice == pool || $choice == find ]]; then
            market_options+=('--discovery:LAN discovery:(on off)' '--interface:network interface:')
        fi
        if [[ $choice == earn || $choice == estimate ]]; then
            market_options+=('--price:price:' {-d,--devices}':device:(cpu gpu gpu0 gpu1)' {-M,--max-host-ram}':RAM:'
                '--max-vram:VRAM:' {-t,--temp-dir}':directory:_directories')
        fi
        if [[ $choice == earn || $choice == hire || $choice == estimate ]]; then
            market_options+=('--asset:XCH or CAT ID:' '--group-members:members per file:' {-s,--strength}':strength:')
        fi
        if [[ $choice == earn || $choice == pool ]]; then
            market_options+=('--listen:address:' '--advertise:address:')
        fi
        _arguments '*:argument:' "${market_options[@]}"
        return
    fi
    if [[ "${words[2]}" == practice ]]; then
        _arguments '--keep[Save the practice plot]:new .gplot file:_files' '--help[Show help]'
        return
    fi
    if [[ "${words[2]}" == phone ]]; then
        _arguments '--address[Private address]:address:' '--port[Page port]:port:' \
            '--broker[Existing compute pool]:address:' '--apk[Test APK]:file:_files' '--help[Show help]'
        return
    fi
    if [[ "${words[2]}" == doctor ]]; then
        _arguments '--no-replot[Skip the local Chia requirement]' '--no-live[Skip live checks]' '--no-json[Text report]' \
            {-q,--quiet}'[Only warnings and errors]' '--no-quiet[Show all checks]' {-v,--verbose}'[List all paths]' '--no-verbose[Limit examples]' \
            '--replot[Require local Chia]' '--live[Check services, plot paths and available drive health]' '--json[Report JSON]' \
            '--inspect[Compare plot headers with live inventory]' '--no-inspect[Skip plot headers]' \
            '--compute-directory[Inspect a different pool configuration]:directory:_directories' \
            '--chia-root[Chia root]:directory:_directories' '--chia-executable[Chia executable]:file:_files' \
            '-c[Check a contract address]:address:' '--pool-contract-address[Check a contract address]:address:' \
            '--config[Configuration file]:file:_files' '--help[Show help]' '*:directory:_directories'
        return
    fi
    if [[ "${words[2]}" == verify ]]; then
        _arguments '--trials[Random challenges]:count:' '-n[Random challenges]:count:' \
            '--recursive[Verify .gplot files below a directory]' '--no-recursive[Verify one file]' \
            '--idle-only[Wait for idle hardware]' '--no-idle-only[Check without waiting]' \
            '--progress[Report trials and member coverage]' '--no-progress[Hide live progress]' \
            '--incremental[Reuse checks in a cache directory]:directory:_directories' '--no-incremental[Run fresh challenges]' '--json[Verification results]' '--no-json[Text report]' \
            '--full[Validate full proofs]' '--no-full[Quality-chain sample]' \
            '-d[Full proof candidate search devices]:spec:(all gpu cpu 0 1 2 3 gpu0 gpu1 gpu2 gpu3)' \
            '--devices[Full proof candidate search devices]:spec:(all gpu cpu 0 1 2 3 gpu0 gpu1 gpu2 gpu3)' \
            '-v[Additional verification details]' '--verbose[Additional verification details]' '--no-verbose[Concise output]' \
            '-q[Suppress informational output]' '--quiet[Suppress informational output]' '--no-quiet[Show informational output]' \
            '-h[Show help]' '--help[Show help]' '--help-all[Show the complete reference]' \
            '--config[Configuration file]:file:_files' '2:plot file:_files'
        return
    fi
    if [[ "${words[2]}" == plan || "${words[2]}" == fill || "${words[2]}" == status || "${words[2]}" == pause || "${words[2]}" == drain || "${words[2]}" == resume || "${words[2]}" == retire ]]; then
        positional='*:destination directory or saved plan:_files'
    fi
    local -a specs
    local flags=""
    local harvester="--harvester[Intended harvester]:harvester: _alternative 'mode\:local monitoring\:(local off)' 'profile\:profile file\:_files'"
    case "${words[2]}" in
        plan) flags=")zsh" << command_flags("plan") << R"zsh(" ;;
        fill) flags=")zsh" << command_flags("fill") << R"zsh(" ;;
        status) flags=")zsh" << command_flags("status") << R"zsh(" ;;
        pause|drain) flags=")zsh" << command_flags("pause") << R"zsh(" ;;
        resume) flags=")zsh" << command_flags("resume") << R"zsh(" ;;
        retire) flags=")zsh" << command_flags("retire") << R"zsh(" ;;
        bench) flags=")zsh" << command_flags("bench") << R"zsh(" ;;
        compute)
            positional='2:compute command:'
            if [[ "${words[3]}" == join ]]; then
                flags=")zsh" << command_flags("compute.join") << R"zsh("
                positional='3:invitation:_files'
                harvester='--harvester[Observe the worker-local harvester]:harvester:(local)'
                specs+=('--no-discovery[Disable LAN discovery]')
            fi ;;
    esac
    if [[ "${words[2]}" == plan || "${words[2]}" == fill ]]; then
        specs+=('--directory-only[Use each positional directory itself]'
                '--no-directory-only[Discover mounted drives beneath positional directories]'
                '--no-resume[Stop if a destination already belongs to a saved job]')
    fi
    if [[ "${words[2]}" == fill ]]; then
        specs+=('--pace[Space out new groups]:rate, duration or UTC deadline:(unlimited transition)')
    fi
    specs+=( \
        '--compute[Shared compute]:mode:(auto off)' \
        '--compute-directory[Saved compute setup directory]:directory:_path_files -/' \
        '--compute-local[Use this machine for local generation]:mode:(on off)' \
        '--pool[Select a compute pool by ID or unique prefix]:id:' \
        '--background[Keep lending at login]' '--no-background[Lend in the foreground]' '--no-start[Create pool without starting a persistent broker]' \
        '--pairing[Accept broker pairing requests]:setting:(on off)' \
        '--broker-policy[Broker enrollment minimum]:policy:(open approve code invite)' \
        '--join-policy[Joining machine enrollment minimum]:policy:(open approve code invite)' \
        '--invitation[Use a private invitation]:invitation:_files' \
        '--directory[Saved compute setup directory]:directory:_path_files -/' \
        '--role[Compute service or firewall role]:role:(worker broker both)' \
        '--worker[Worker status or control endpoint]:address:' \
        '--limit[Rows per broker status section]:count:' \
        '--max-brokers[Worker broker registration limit]:count:' \
        '--broker-port[Saved dedicated broker port]:port:' \
        '--worker-port[Saved worker listener port]:port:' \
        '--lend-when[When to lend resources]:when:(available idle)' \
        '--max-vram[Local GPU memory cap]:size:' \
        '--vram-margin[GPU headroom]:size:' \
        '--drain-slots[Pinned output slot count]:slots:(0 1 2 3)' \
        '--spill-io-threads[Spill I/O threads]:count:' \
        '--reserve-ram[Host RAM to reserve]:size:' \
        '--phase-timing[Phase timing]:switch:(on off)' \
        '--gpu-trace[Gpu trace]:switch:(on off)' \
        '--check-vram[Check vram]:switch:(on off)' \
        '--adaptive-cpu[Adaptive cpu]:switch:(on off)' \
        '--host-guard[Host guard]:switch:(on off)' \
        '--allow-ram-temp[Allow ram temp]:switch:(on off)' \
        '--pipeline-peer-copy[Pipeline peer copy]:switch:(on off)' \
)zsh"
#ifndef XCHPLOT2_NATIVE_CUDA
                      << R"zsh(        '--sycl-cpu-test[Sycl cpu test]:switch:(on off)' \
)zsh"
#endif
                      << R"zsh(        '--firewall[Firewall command syntax]:firewall:(firewalld ufw windows)' \
        '*--from[Permitted firewall peer or subnet]:address:' \
        '--zone[Firewalld LAN zone]:zone:' \
        '--name[Machine display name]:value:' \
        '--interface[Sharing network interface]:value:' \
        '--discovery[LAN discovery]:mode:(on off)' \
        '--ca[Trusted worker CA]:value:' \
        '--cert[Worker certificate]:value:' \
        '--key[Worker private key]:value:' \
        '--generation-threads[CPU threads per generation task]:value:' \
        '--max-task-bytes[Codec and generation scratch limit in bytes]:value:' \
        '--max-window-chunks[Maximum chunks per codec task]:value:' \
        '--max-batch-members[Maximum members per generation task]:value:' \
        '--task-timeout-ms[Task timeout in milliseconds]:value:' \
        '--tls-timeout-ms[TLS operation timeout in milliseconds]:value:' \
        '--group-members[Members per file]:value:' \
        '--plan-only[Preview without writing]' \
        '--compare[Compare construction and hardware limits]' '--no-compare[Omit comparisons]' \
        '--metadata-only[Inspect saved plan metadata without live checks]' \
        '--no-metadata-only[Restore live plan checks]' \
        '--assess-jobs[Check saved plans together against one harvester budget]' \
        '--inventory[Inspect explicit existing farm roots]' \
        '--no-inventory[Restore ordinary plan mode]' \
        '--replot[Replace eligible old plots; plan previews, fill executes]' \
        '--no-replot[Use ordinary plotting]' \
        '--replot-inventory[Optional saved inventory]:file:_files' \
        '--replot-objective[Replot priority]:objective:(balanced continuity fastest efficient)' \
        '--replot-confirmation[Farming acknowledgement scope]:scope:(directory file)' \
        '--discover-farm[Include configured farm directories]' \
        '--no-discover-farm[Use supplied destinations]' \
        '*--farm-config[Additional reader roots or configuration files]:path:_files' \
        '*--exclude-destination[Directories protected from output, scratch and retirement]:directory:_files -/' \
        '*--temp-dirs[Temporary directories, separated by spaces]:directory:_files -/' \
        '--replot-verification[Structural checks, plus proof samples for selected or all groups]:mode:(structural sampled strict)' \
        '--replot-proof-first-groups[Proof-check the first N groups with the sampled policy]:count:' \
        '--replot-proof-every-groups[Proof-check every Nth group across destinations with the sampled policy; 0 disables]:count:' \
        '--status[Inspect saved farm progress]' \
        '--tui-layout[Dashboard layout]:layout:(instrument explorer)' '--tui-theme[Dashboard colors]:theme:(auto mint amber light terminal mono)' \
        '--tui[Open interactive dashboard]' '--no-tui[Use ordinary output]' '--web[Watch a private local HTML page]' '--web-dir[Write the status page under this private directory]:directory:_directories' '--no-web[Disable the browser view]' '--watch[Refresh status until interrupted]' '--no-watch[Print status once]' \
        '--inspect[Scan outputs and check recovery checkpoints]' '--no-inspect[Read saved status]' \
        '--live[Query shared compute and migration service readiness]' '--no-live[Use saved status only]' \
        '*--destination[Saved destination to control]:directory:_files -/' \
        '--policy-only[Save the control setting without starting an idle job]' \
        '--no-policy-only[Apply the normal job startup policy]' \
        '--revalidate[Review updated migration resources or verification policy]' \
        '*--replot-source-root[Exact inventory root to select]:dir:_files -/' \
        '*--replot-exclude-root[Exact inventory root to protect]:dir:_files -/' \
        '--replot-max-source-files[Maximum selected old files]:count:' \
        '--replot-max-source-bytes[Maximum selected allocated old-file bytes]:size:' \
        '--farm-adapter[Installed native farm adapter]:adapter:(chia gigahorse drchia)' \
        '--farm-adapter-timeout-ms[Inventory or migration adapter operation deadline]:milliseconds:' \
        '--replot-delete-ahead[Delete old plots ahead of ready replacements]:auto, off or size:(auto off)' \
        '--no-assess-jobs[Restore ordinary plan mode]' \
        '--calibrate[Measure explicitly supplied plot files]' \
        '--no-calibrate[Disable reader calibration]' \
        '--calibration-samples[Quality lookups per plot]:count:' \
        '--calibration-timeout-ms[Reader worker deadline]:milliseconds:' \
        '--calibration-memory-bytes[Reader worker memory limit]:size:' \
        '--paths-from[Literal destination list]:file:_files' \
        '--paths0-from[NUL-delimited destination list]:file:_files' \
        '*--discover-drives[Discover mounted storage below a directory]:directory:_files -/' \
        '*--mounts-under[Alias for discover-drives]:directory:_files -/' \
        '--extend[Add destinations or refresh farm capacity]' \
        '--update[Revise future farm policy]' \
        '--cancel-update[Cancel a queued farm update]' \
        '--allow-missing[Resume available destinations]' \
        '--repair-damaged[Preserve and rebuild one damaged group with missing groups]:file:_files' \
        '--repair-only[Rebuild only missing groups in a saved fill]' \
        '--relocate[Move a saved destination]:old directory:_files -/:new directory:_files -/' \
        '*--harvester-log[Bind forwarded lookups to a fill destination]:destination:_files -/:log:_files' \
)zsh"
                      << R"zsh(        '--construction[Group construction method]:value:' \
        '--backend[CPU/GPU plot generation]:value:' \
        '--device[GPU device]:value:' \
        '-j[Shared plotting CPU budget]:count:' '--workers[Shared plotting CPU budget]:count:' \
        '--batch-members[Construction batch limit]:value:' \
        '--max-members[Maximum total file membership]:value:' \
        '--max-groups[File limit per directory]:value:' \
        '--max-total-members[Member limit per directory]:value:' \
        '--capacity-bytes[Output capacity]:value:' \
        '--leave-free[Space to leave free; binary unit suffixes accepted]:size:' \
        '--headroom-bytes[Alias for leave-free]:size:' \
        '--destination-temp[Allow temporary files on destinations]:value:' \
        '--temp-capacity-bytes[Temporary storage limit per filesystem]:value:' \
        '--scratch-write-limit[Limit external scratch writes per run or rolling 24 hours]:size or size/day:(0 unlimited)' \
        '--member-storage[Temporary member storage format]:value:' \
        '--window-bytes[I/O window size in bytes]:value:' \
        '--checkpoint-bytes[Bytes between recovery checkpoints (default auto)]:size:(auto)' \
        '--io-overlap[I/O overlap]:value:' \
        '--generation-overlap[Overlap generation with construction]:value:' \
        '--cache-release[Release clean file cache]:value:' \
        '--save-plan[Save a plan without private plot keys]:file:_files' \
        '--alternative[Review assessed resource choices, or capacity alone]:names:(memory eligible-groups deadline cpu-cores lookup-workers capacity)' \
        '--upgrade-job[Review additional space for recovery records on a stopped job]' \
        '-F[Use a saved plan]:file:_files' '--from-plan[Use a saved plan]:file:_files' \
        '--save-profile[Export reusable harvester or migration setup]:file:_files' \
        '*--resource-setting[Declare a remaining inventory/replot bound by stable ID]:setting:' \
        {-h,--help}'[Show help]' '--help-all[Show the complete reference]' \
        "$harvester" \
        '--chia-root[Local Chia configuration root]:directory:_files -/' \
        '--chia-executable[Installed Chia CLI]:file:_files' \
        '--farming-reader[Final reader profile]:value:' \
        '--farming-objective[Layout objective]:value:(auto idle latency energy)' \
        '--farming-standby-seconds[Modeled HDD standby timer]:seconds:' \
        '--farming-wake-ms[HDD wake delay at lookup]:ms:' \
        '--farming-cores[Harvester CPU core limit]:value:' \
        '--farming-lookup-workers[Concurrent harvester lookups]:value:' \
        '--farming-memory-bytes[Reader RAM limit in bytes]:value:' \
        '--farming-index-cache-bytes[Reader index cache in bytes]:value:' \
        '--farming-filter-bits[Current filter]:value:' \
        '--farming-future-filter-bits[Future filter]:value:' \
        '--farming-deadline-ms[Response deadline in milliseconds]:value:' \
        '--farming-chain-us-per-member[CPU cost per member in microseconds]:value:' \
        '--farming-index-ns-per-entry[Index decode cost per entry in nanoseconds]:value:' \
        '--farming-cpu-work-weight[CPU work weight]:value:' \
        '--farming-io-work-weight[I/O work weight]:value:' \
        '--farming-max-eligible-groups[Eligible groups per resource]:value:' \
        '--compute-broker[Broker address]:value:' \
        '--compute-owner-id[Stable plotting job owner ID]:value:' \
        '--compute-ca[Trusted compute CA]:value:' \
        '--compute-cert[Compute certificate]:value:' \
        '--compute-key[Compute private key]:value:' \
        '--compute-output[Preferred worker output]:format:(auto packed encoded)' \
        '--compute-writers[Active pooled HDD destinations]:count:' \
        '--compute-inflight[Task concurrency ceiling]:value:' \
        '--compute-codec-ram[Remote codec RAM]:value:' \
        '--compute-timeout-ms[Task timeout in milliseconds]:value:' \
        '--compute-socket-timeout-ms[Socket timeout in milliseconds]:value:' \
        '--compute-frame-bytes[Maximum network message size in bytes]:value:' \
        '--compute-listen[Local worker listener]:value:' \
        '--compute-advertise[Local worker address]:value:' \
        '--offer-ram[Local shared RAM]:value:' \
        '--offer-cpus[Local shared CPU]:value:' \
        '--offer-vram[Local shared VRAM]:value:' \
        '--offer-slots[Local task slots]:value:' \
        '--offer-backend[Local CPU/GPU plot generation]:backend:(auto cpu gpu)' \
        '--listen[Listener address and port]:value:' \
        '--advertise[Address and port reachable by plotting hosts]:value:' \
        '--broker[Broker address and port]:value:' \
        '--tls-ca[Trusted certificate authority file]:value:' \
        '--tls-cert[Service certificate file]:value:' \
        '--tls-key[Service private key file]:value:' \
        '--timeout-ms[Query or connection timeout in milliseconds]:value:' \
        '--lease-ms[Renewable task assignment duration in milliseconds]:value:' \
        '--worker-ms[Worker registration expiry in milliseconds]:value:' \
        '--control-threads[Concurrent broker request handlers]:value:' \
        '--max-connections[Maximum active and idle control connections]:value:' \
        '--idle-ms[Idle connection timeout in milliseconds]:value:' \
        '--owner-share[Relative scheduling share as owner-ID\:weight]:value:' \
        '--max-workers[Maximum registered workers]:value:' \
        '--max-owners[Maximum plotting job owners]:value:' \
        '--max-tasks[Maximum queued, active and recent task records]:value:' \
        '--max-frame-bytes[Maximum network message size in bytes]:value:' \
        "--tier[GPU plotting tier]:tier:($tiers)" \
        {-d,--devices}'[Device selector]:spec:(all gpu cpu 0 1 2 3 gpu0 gpu1 gpu2 gpu3)' \
        '--progress[Force aggregate progress line on]' \
        '--no-progress[Force aggregate progress line off]' \
        '-v[Verbose]' '--verbose[Verbose]' '--no-verbose[Concise output]' \
        '-q[Quiet — suppress info-level output]' '--quiet[Quiet — suppress info-level output]' '--no-quiet[Show informational output]' \
        '-r[Resume a saved job]' '--resume[Resume a saved job]' \
        '--cpu[Add CPU worker]' \
        '--cpu-workers[CPU plots to run concurrently: auto|max|N|off (default auto, RAM-gated)]:count:(auto max off)' \
        '--shard-plot[Single-plot multi-GPU]' \
        '--pipeline-plot[Pipeline-parallel multi-stage]' \
        '--collection-set[Coordinate files across plot runs]:name:' \
        '--manifest[Saved job]:file:_files' \
        '--config[Configuration file]:file:_files' \
        '--strategy[Batch strategy]:strategy:(auto work-queue pipeline shard)' \
        '--pipeline-depth[Pipeline depth]:count:' \
        '--pipeline-stage-tiers[Pipeline stage tiers]:tiers:' \
        '-M[Host RAM budget]:size:' '--max-host-ram[Host RAM budget]:size:' \
        '-t[Spill directory]:dir:_files -/' '--temp-dir[Spill directory]:dir:_files -/' \
        '--auto-spill[Allow automatic spill]' '--no-auto-spill[Refuse automatic spill]' \
        '--warmup[Warmup plots per worker]:count:' \
        '--keep[Retain benchmark plots]' '--compute-only[Add RAM-backed pass]' \
        '--target-size[Target size in TiB]:size:' '--json[Print machine-readable JSON on stdout]' \
        {-k,--k}'[Plot size]:k:' {-n,--num}'[Plot count]:count:' {-s,--strength}'[Strength]:strength:' \
        {-f,--farmer-pk}'[Farmer public key]:hex:' {-p,--pool-pk}'[OG pool public key for legacy tests only]:hex:' \
        '--pool-ph[v2 Plot NFT contract puzzle hash]:hex:' {-c,--pool-contract-address}'[v2 Plot NFT pool contract address]:address:' \
        '-i[Plot index]:index:' '-g[Collection number]:collection:' '--collection[Collection number]:collection:' {-S,--seed}'[Seed]:hex:' \
        '--raw[Temporary raw group member (test only)]' '--no-raw[Write a group file]' \
        {-G,--gpu-all}'[Run the GPU test pipeline]' '--no-gpu-all[Run the CPU test pipeline]' \
        {-P,--profile}'[Print GPU phase timings]' '--no-profile[Disable GPU phase timings]' \
        {-o,--out}'[Output dir]:dir:_files -/' )
    if [[ -n "$flags" ]]; then
        local -a selected
        local spec name
        for spec in "${specs[@]}"; do
            name=${spec%%\[*}
            [[ " $flags " == *" ${name#\*} "* ]] && selected+=("$spec")
        done
        specs=("${selected[@]}")
    fi
    _arguments "${specs[@]}" "$positional"
}
_xchplot2 "$@"
)zsh";
        } else if (shell == "fish") {
            completion << R"(# fish completion for xchplot2 — install at:
#     ~/.config/fish/completions/xchplot2.fish
complete -c xchplot2 -f
complete -c xchplot2 -n '__fish_use_subcommand' -s V -l version -d 'Print version and source revision'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'plan' -d 'Preview farming layout'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'fill' -d 'Fill destination drives'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'status' -d 'Inspect farm progress'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'pause' -d 'Pause at a safe checkpoint'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'drain' -d 'Finish started files, then stop'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'resume' -d 'Continue paused or drained work'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'retire' -d 'Detach destinations, keep plots'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'grow' -d 'Extend an existing group'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'compute' -d 'Share compute'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'market' -d 'Trade plotting work with test coins'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and not __fish_seen_subcommand_from demo estimate earn find check save forget room hire status resume cancel settle refund undo pool offers' -a 'demo estimate earn find check save forget room hire status resume cancel settle refund undo pool offers'
complete -c xchplot2 -n '__fish_seen_subcommand_from market' -l profile -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market' -l network -x -a 'testnet11 simulator'
complete -c xchplot2 -n '__fish_seen_subcommand_from market' -l chia-root -r -a '(__fish_complete_directories)'
complete -c xchplot2 -n '__fish_seen_subcommand_from market' -l chia-executable -r -F
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from demo' -l direct
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn' -l check
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn' -l continuous
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l sample
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l seconds-per-member -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l file-bytes -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l watts -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l kwh-price -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l idle-watts -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l cost-per-hour -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l cost-per-gb -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l margin -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l upload-mbps -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l wait-seconds -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate' -l asset-value -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn' -l price -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn' -l payout -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn hire' -l asset -x -a XCH
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn' -l pool -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn' -l max-members -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn hire' -l group-members -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn hire' -s s -l strength -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn' -l allow-wallet
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn' -l auto-settle
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn' -s d -l devices -x -a 'cpu gpu gpu0 gpu1'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn' -s M -l max-host-ram -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn' -l max-vram -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from estimate earn hire' -s t -l temp-dir -r -a '(__fish_complete_directories)'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn pool' -l listen -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn pool' -l advertise -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l budget -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l fill -r -a '(__fish_complete_directories)'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l members -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l max-price -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l max-fee -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l provider -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l payment -x -a 'escrow wallet'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -s n -l groups -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l collection -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l deadline -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l preview
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -s o -l out -r -a '(__fish_complete_directories)'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -s f -l farmer-pk -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -s c -l pool-contract-address -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from hire' -l refund -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from status' -l chain
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from resume cancel' -l link -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from cancel' -l provider
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from settle refund undo' -l submit
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from settle refund undo' -l coin -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from settle refund undo' -l fee -x -a 'auto fast standard economy'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from pool find check offers earn hire' -l public
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from earn hire' -l relay-only
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from find' -l saved-only
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from save find' -l directory -r -F
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from pool find' -l discovery -x -a 'on off'
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from pool find' -l interface -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from pool' -l name -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from pool' -l peer -x
complete -c xchplot2 -n '__fish_seen_subcommand_from market; and __fish_seen_subcommand_from pool' -l relay-limit -x -a '0 unlimited'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'practice' -d 'Make and check a test plot offline'
complete -c xchplot2 -n '__fish_seen_subcommand_from practice' -l keep -r -d 'Save the practice plot'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'phone' -d 'Connect a phone for practice or pool work'
complete -c xchplot2 -n '__fish_seen_subcommand_from phone' -l address -x -d 'Private address'
complete -c xchplot2 -n '__fish_seen_subcommand_from phone' -l port -x -d 'Page port'
complete -c xchplot2 -n '__fish_seen_subcommand_from phone' -l broker -x -d 'Existing compute pool'
complete -c xchplot2 -n '__fish_seen_subcommand_from phone' -l apk -r -d 'Test APK'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and not __fish_seen_subcommand_from create invite join leave plotting discover approve deny configure firewall members revoke renew-request renew-sign renew-import policy-export policy-import status pause drain resume service broker' -a 'create invite join leave plotting discover approve deny configure firewall members revoke renew-request renew-sign renew-import policy-export policy-import status pause drain resume service broker'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute -x -a 'auto off' -d 'Shared compute auto or off'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-directory -r -d 'Saved compute setup directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-local -x -a 'on off' -d 'Use this machine for local generation'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from service; and not __fish_seen_subcommand_from install start stop restart status remove print' -a 'install start stop restart status remove print'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from plotting; and not __fish_seen_subcommand_from add-pool remove-pool' -a 'add-pool remove-pool'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join' -l background -d 'Keep lending at login'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join' -l no-background -d 'Lend in the foreground'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join' -l no-discovery -d 'Disable LAN discovery'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from create' -l no-start -d 'Create the pool without starting a persistent broker'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from service' -l role -r -a 'worker broker' -d 'Background service role'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from status pause drain resume' -l worker -r -d 'Worker status or control endpoint'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from status pause drain resume' -l limit -r -d 'Rows per broker status section'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l max-brokers -r -d 'Worker broker registration limit'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from create configure' -l broker-port -r -d 'Saved dedicated broker port'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l worker-port -r -d 'Saved worker listener port'
complete -c xchplot2 -n '__fish_seen_subcommand_from create configure join' -l lend-when -r -a 'available idle' -d 'When to lend resources'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test join' -l max-vram -r -d 'Local GPU memory cap'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test join' -l vram-margin -r -d 'GPU headroom'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l drain-slots -r -a '0 1 2 3' -d 'Pinned output slot count'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l spill-io-threads -r -d 'Spill I/O threads'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l reserve-ram -r -d 'Host RAM to reserve'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test join broker' -l phase-timing -r -a 'on off' -d 'Phase timing'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test join' -l gpu-trace -r -a 'on off' -d 'Gpu trace'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l check-vram -r -a 'on off' -d 'Check vram'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l adaptive-cpu -r -a 'on off' -d 'Adaptive cpu'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l host-guard -r -a 'on off' -d 'Host guard'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l allow-ram-temp -r -a 'on off' -d 'Allow ram temp'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l pipeline-peer-copy -r -a 'on off' -d 'Pipeline peer copy'
)"
#ifndef XCHPLOT2_NATIVE_CUDA
                      << R"(complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l sycl-cpu-test -r -a 'on off' -d 'Sycl cpu test'
)"
#endif
                      << R"(complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from firewall' -l firewall -r -a 'firewalld ufw windows' -d 'Firewall command syntax'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from firewall' -l from -r -d 'Permitted peer or subnet'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from firewall' -l zone -r -d 'Firewalld LAN zone'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from firewall' -l role -r -a 'broker worker both' -d 'Inbound listener roles'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from setup join worker status pause drain resume' -l pool -r -d 'Select a pool by ID or unique prefix'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from discover' -l json -d 'Print the pool list as JSON'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join discover add-pool remove-pool status; and not __fish_seen_subcommand_from service' -l tui-layout -x -a 'instrument explorer' -d 'Dashboard layout'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join discover add-pool remove-pool status; and not __fish_seen_subcommand_from service' -l tui-theme -x -a 'auto mint amber light terminal mono' -d 'Dashboard colors'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from status; and not __fish_seen_subcommand_from service' -l tui -d 'Watch a running worker'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from status; and not __fish_seen_subcommand_from service' -l no-tui -d 'Print worker status once'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join discover add-pool remove-pool' -l tui -d 'Choose a compute pool interactively'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join discover add-pool remove-pool' -l no-tui -d 'Disable the pool picker'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l pairing -r -a 'on off' -d 'Accept broker pairing requests'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from create broker configure' -l broker-policy -r -a 'open approve code invite' -d 'Broker enrollment minimum'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from create join configure add-pool' -l join-policy -r -a 'open approve code invite' -d 'Joining machine enrollment minimum'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join add-pool' -l invitation -r -F -d 'Use a private invitation'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join' -l harvester -x -a local -d 'Observe the worker-local harvester'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join' -l chia-root -r -a '(__fish_complete_directories)' -d 'Worker-local Chia configuration root'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from join' -l farming-deadline-ms -r -d 'Worker lookup deadline in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l directory -x -a '(__fish_complete_directories)' -d 'Saved compute setup directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l name -r -d 'Machine display name'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l interface -r -d 'Sharing network interface'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l discovery -x -a 'on off' -d 'LAN discovery on or off'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l ca -r -d 'Trusted worker CA'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l cert -r -d 'Worker certificate'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l key -r -d 'Worker private key'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l generation-threads -r -d 'CPU threads per generation task'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l max-task-bytes -r -d 'Codec and generation scratch limit in bytes'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l max-window-chunks -r -d 'Maximum chunks per codec task'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l max-batch-members -r -d 'Maximum members per generation task'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l task-timeout-ms -r -d 'Task timeout in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l tls-timeout-ms -r -d 'TLS operation timeout in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l group-members -r -d 'Members per file'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l plan-only -d 'Preview without writing'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l farm-adapter -r -a 'chia gigahorse drchia' -d 'Installed native farm adapter'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l farm-adapter-timeout-ms -r -d 'Inventory or migration adapter operation deadline'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan' -l inventory -d 'Inspect explicit farm roots'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan' -l alternative -r -a 'memory eligible-groups deadline cpu-cores lookup-workers capacity' -d 'Review assessed resource choices, or capacity alone'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan' -l upgrade-job -d 'Review additional space for recovery records on a stopped job'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot -d 'Replace eligible old plots; plan previews, fill executes'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l no-replot -d 'Use ordinary plotting'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-inventory -r -F -d 'Optional saved inventory'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-objective -x -a 'balanced continuity fastest efficient' -d 'Replot priority'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan' -l compare -d 'Compare construction and hardware limits'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l scratch-write-limit -x -a '0 unlimited' -d 'External scratch writes per run or rolling 24 hours (SIZE/day)'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan' -l no-compare -d 'Omit comparisons'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-confirmation -r -a 'directory file' -d 'Farming acknowledgement scope'
)"
                      << R"(complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l discover-farm -d 'Include configured farm directories'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l no-discover-farm -d 'Use supplied destinations'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l farm-config -r -F -d 'Additional reader roots or configuration files'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill resume retire; and not __fish_seen_subcommand_from compute market' -l exclude-destination -r -a '(__fish_complete_directories)' -d 'Directories protected from output, scratch and retirement'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow' -l temp-dirs -r -a '(__fish_complete_directories)' -d 'Temporary directories, separated by spaces'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-verification -r -a 'structural sampled strict' -d 'Structural checks, plus proof samples for selected or all groups'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-proof-first-groups -r -d 'Proof-check the first N groups with the sampled policy'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-proof-every-groups -r -d 'Proof-check every Nth group across destinations with the sampled policy; 0 disables'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l status -d 'Inspect saved farm progress'
complete -c xchplot2 -n '__fish_seen_subcommand_from status plan fill; and not __fish_seen_subcommand_from compute market' -l watch -d 'Refresh status until interrupted'
complete -c xchplot2 -n '__fish_seen_subcommand_from status plan fill; and not __fish_seen_subcommand_from compute market' -l web -d 'Watch a private local HTML page'
complete -c xchplot2 -n '__fish_seen_subcommand_from status plan fill; and not __fish_seen_subcommand_from compute market' -l no-web -d 'Disable the browser view'
complete -c xchplot2 -n '__fish_seen_subcommand_from status plan fill; and not __fish_seen_subcommand_from compute market' -l web-dir -r -a '(__fish_complete_directories)' -d 'Create the status page under this private directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from status plan fill; and not __fish_seen_subcommand_from compute market' -l inspect -d 'Scan outputs and check recovery checkpoints'
complete -c xchplot2 -n '__fish_seen_subcommand_from status plan fill; and not __fish_seen_subcommand_from compute market' -l live -d 'Query shared compute and migration service readiness'
complete -c xchplot2 -n '__fish_seen_subcommand_from status plan fill; and not __fish_seen_subcommand_from compute market' -l timeout-ms -r -d 'Total live query time in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from pause drain resume retire; and not __fish_seen_subcommand_from compute market' -l destination -r -a '(__fish_complete_directories)' -d 'Saved destination to control'
complete -c xchplot2 -n '__fish_seen_subcommand_from pause drain resume retire; and not __fish_seen_subcommand_from compute market' -l policy-only -d 'Save the control setting without starting an idle job'
complete -c xchplot2 -n '__fish_seen_subcommand_from pause drain resume retire; and not __fish_seen_subcommand_from compute market' -l no-policy-only -d 'Apply the normal job startup policy'
complete -c xchplot2 -n '__fish_seen_subcommand_from pause drain resume; and not __fish_seen_subcommand_from compute market' -s F -l from-plan -r -F -d 'Use the saved replot review'
complete -c xchplot2 -n '__fish_seen_subcommand_from status pause drain resume retire; and not __fish_seen_subcommand_from compute market' -s M -l max-host-ram -x -d 'Host RAM budget'
complete -c xchplot2 -n '__fish_seen_subcommand_from status pause drain resume retire; and not __fish_seen_subcommand_from compute market' -l json -d 'Machine-readable output'
complete -c xchplot2 -n '__fish_seen_subcommand_from status pause drain resume retire; and not __fish_seen_subcommand_from compute market' -l manifest -r -F -d 'Saved farming job'
complete -c xchplot2 -n '__fish_seen_subcommand_from status pause drain resume retire; and not __fish_seen_subcommand_from compute market' -a '(__fish_complete_path)' -d 'Saved job directory or plan'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan' -l revalidate -d 'Review updated migration resources or verification policy'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-source-root -r -a '(__fish_complete_directories)' -d 'Exact inventory root to select'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-exclude-root -r -a '(__fish_complete_directories)' -d 'Exact inventory root to protect'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-max-source-files -r -d 'Maximum selected old files'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-max-source-bytes -r -d 'Maximum selected allocated old-file bytes'
complete -c xchplot2 -n '__fish_seen_subcommand_from fill' -l pace -x -a 'unlimited transition' -d 'Space out new groups by rate, duration or UTC deadline'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l replot-delete-ahead -x -a 'auto off' -d 'Delete old plots ahead of ready replacements (auto, off or size)'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l save-plan -r -F -d 'Save a plan without private plot keys'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill status; and not __fish_seen_subcommand_from compute market' -s F -l from-plan -r -F -d 'Use a saved plan'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan' -l save-profile -r -F -d 'Export reusable harvester or migration setup'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l resource-setting -r -d 'Declare an inventory/replot bound by stable ID'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test doctor verify devices parity-check compute' -s h -l help -d 'Show help'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test doctor verify devices parity-check compute' -l help-all -d 'Full command reference'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l harvester -r -F -a 'local off' -d 'Monitor locally, turn off monitoring or load a profile'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l harvester-log -r -a '(__fish_complete_directories)' -d 'Bind forwarded lookups to a destination directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l chia-root -r -a '(__fish_complete_directories)' -d 'Local Chia configuration root'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l chia-executable -r -F -d 'Installed Chia CLI'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l paths-from -r -d 'Literal destination list'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l paths0-from -r -d 'NUL-delimited destination list'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l directory-only -d 'Use each positional directory itself'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l no-directory-only -d 'Discover mounted drives beneath positional directories'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l no-resume -d 'Stop if a destination already belongs to a saved job'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l discover-drives -r -a '(__fish_complete_directories)' -d 'Discover mounted storage below a directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l mounts-under -r -a '(__fish_complete_directories)' -d 'Alias for discover-drives'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l extend -d 'Add destinations or refresh farm capacity'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l update -d 'Revise future farm policy'
complete -c xchplot2 -n '__fish_seen_subcommand_from fill' -l cancel-update -d 'Cancel a queued farm update'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l allow-missing -d 'Resume available destinations'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l repair-only -d 'Rebuild only missing groups in a saved fill'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l repair-damaged -r -d 'Preserve and rebuild one damaged group with missing groups'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l relocate -r -d 'Old and new destination directories'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -a '(__fish_complete_path)' -d 'Destination directory or saved plan'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l construction -r -d 'Group construction method'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l backend -r -d 'CPU/GPU plot generation'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l device -r -d 'GPU device'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -s j -l workers -r -d 'Shared plotting CPU budget'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l batch-members -r -d 'Construction batch limit'
complete -c xchplot2 -n '__fish_seen_subcommand_from grow' -l max-members -r -d 'Maximum total file membership'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l max-groups -r -d 'File limit per directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l max-total-members -r -d 'Member limit per directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l capacity-bytes -r -d 'Output capacity'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l leave-free -r -d 'Space to leave free; binary unit suffixes accepted'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l headroom-bytes -r -d 'Alias for leave-free'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l destination-temp -r -d 'Allow temporary files on destinations'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l temp-capacity-bytes -r -d 'Temporary storage limit per filesystem'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l member-storage -r -d 'Temporary member storage format'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l window-bytes -r -d 'I/O window size in bytes'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l checkpoint-bytes -r -a 'auto' -d 'Bytes between recovery checkpoints (default auto)'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l io-overlap -r -d 'I/O overlap'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l generation-overlap -r -d 'Overlap generation with construction'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l cache-release -r -d 'Release clean file cache'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-reader -r -d 'Final reader profile'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-objective -r -a 'auto idle latency energy' -d 'Layout objective'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-standby-seconds -r -d 'Modeled HDD standby timer'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-wake-ms -r -d 'HDD wake delay at lookup'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-cores -r -d 'Harvester CPU core limit'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-lookup-workers -r -d 'Concurrent harvester lookups'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-memory-bytes -r -d 'Reader RAM limit in bytes'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-index-cache-bytes -r -d 'Reader index cache in bytes'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-filter-bits -r -d 'Current filter'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-future-filter-bits -r -d 'Future filter'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-deadline-ms -r -d 'Response deadline in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-chain-us-per-member -r -d 'CPU cost per member in microseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-index-ns-per-entry -r -d 'Index decode cost per entry in nanoseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-cpu-work-weight -r -d 'CPU work weight'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-io-work-weight -r -d 'I/O work weight'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l farming-max-eligible-groups -r -d 'Eligible groups per resource'
)"
                      << R"(complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-broker -r -d 'Broker address'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-owner-id -r -d 'Stable plotting job owner ID'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-ca -r -d 'Trusted compute CA'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-cert -r -d 'Compute certificate'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-key -r -d 'Compute private key'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-output -r -a 'auto packed encoded' -d 'Preferred worker output'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-writers -r -d 'Active pooled HDD destinations'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-inflight -r -d 'Task concurrency ceiling'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-codec-ram -r -d 'Remote codec RAM'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-timeout-ms -r -d 'Task timeout in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-socket-timeout-ms -r -d 'Socket timeout in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-frame-bytes -r -d 'Maximum network message size in bytes'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-listen -r -d 'Local worker listener'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -l compute-advertise -r -d 'Local worker address'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch compute' -l offer-ram -r -d 'Local shared RAM'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch compute' -l offer-cpus -r -d 'Local shared CPU'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch compute' -l offer-vram -r -d 'Local shared VRAM'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch compute' -l offer-slots -r -d 'Local task slots'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch compute' -l offer-backend -x -a 'auto cpu gpu' -d 'Local CPU/GPU plot generation'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l listen -r -d 'Listener address and port'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l advertise -r -d 'Address and port reachable by plotting hosts'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l broker -r -d 'Broker address and port'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l tls-ca -r -d 'Trusted certificate authority file'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l tls-cert -r -d 'Service certificate file'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l tls-key -r -d 'Service private key file'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l device -r -d 'GPU index or PCI address'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from discover status pause drain resume broker' -l timeout-ms -r -d 'Query or connection timeout in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l lease-ms -r -d 'Renewable task assignment duration in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l worker-ms -r -d 'Worker registration expiry in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l control-threads -r -d 'Concurrent broker request handlers'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l max-connections -r -d 'Maximum active and idle control connections'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l idle-ms -r -d 'Idle connection timeout in milliseconds'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l owner-share -r -d 'Relative scheduling share as owner-ID:weight'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l max-workers -r -d 'Maximum registered workers'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l max-owners -r -d 'Maximum plotting job owners'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute; and __fish_seen_subcommand_from broker' -l max-tasks -r -d 'Maximum queued, active and recent task records'
complete -c xchplot2 -n '__fish_seen_subcommand_from compute' -l max-frame-bytes -r -d 'Maximum network message size in bytes'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'batch'         -d 'Run a manifest of plots'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'plot'          -d 'Single-plot farmable mode'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'bench'         -d 'Measure plotting throughput'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'test'          -d 'Single test plot'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'verify'        -d 'Verify a plot file'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'doctor' -d 'Check the plotting setup'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l no-replot -d 'Skip the local Chia requirement'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l no-live -d 'Skip live checks'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l inspect -d 'Compare plot headers with live inventory'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l compute-directory -r -a '(__fish_complete_directories)'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l no-inspect -d 'Skip plot headers'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l no-json -d 'Text report'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l live -d 'Check services, plot paths and available drive health'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l replot -d 'Require local Chia'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l json -d 'Report JSON'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l chia-root -r -a '(__fish_complete_directories)'
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -l chia-executable -r -F
complete -c xchplot2 -n '__fish_seen_subcommand_from doctor' -s c -l pool-contract-address -x
complete -c xchplot2 -n '__fish_use_subcommand' -a 'devices'       -d 'List available GPU/CPU'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'parity-check'  -d 'Run parity tests'
complete -c xchplot2 -n '__fish_use_subcommand' -a 'completions'   -d 'Emit shell completion script'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch bench join' -l tier      -x -a ')" << group_grow::streaming_tier_names << R"('  -d 'Streaming tier'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch plan fill grow join' -l tier -x -a pool -d 'Grouped GPU pool'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch bench' -s d -l devices -x -a 'all gpu cpu 0 1 2 3 gpu0 gpu1 gpu2 gpu3' -d 'Device selector'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill' -l manifest  -r -d 'Saved job'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow status batch plot; and not __fish_seen_subcommand_from compute market' -l tui-layout -x -a 'instrument explorer' -d 'Dashboard layout'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow status batch plot; and not __fish_seen_subcommand_from compute market' -l tui-theme -x -a 'auto mint amber light terminal mono' -d 'Dashboard colors'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow status batch plot; and not __fish_seen_subcommand_from compute market' -l tui -d 'Open the terminal dashboard'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow status batch plot; and not __fish_seen_subcommand_from compute market' -l no-tui -d 'Use ordinary output'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch bench' -l progress  -d 'Force aggregate progress line on'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch bench' -l no-progress -d 'Force aggregate progress line off'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test doctor verify devices parity-check compute' -s v -l verbose -d 'Verbose'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test doctor verify devices parity-check compute' -l no-verbose -d 'Concise output'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test doctor verify devices parity-check compute' -s q -l quiet -d 'Quiet — suppress info-level output'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill grow plot batch bench test doctor verify devices parity-check compute' -l no-quiet -d 'Show informational output'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l cpu-workers -x -a 'auto max off' -d 'CPU workers per node'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l cpu       -d 'Add CPU worker'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l shard-plot     -d 'Single-plot multi-GPU (experimental)'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l pipeline-plot  -d 'Pipeline-parallel multi-stage'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot bench test' -s o -l out -r -a '(__fish_complete_directories)' -d 'Output dir'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow bench' -s k -l k -x -d 'Plot size'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow bench' -s s -l strength -x -d 'Strength'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow' -s f -l farmer-pk -x -d 'Farmer public key'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow' -s p -l pool-pk -x -d 'OG pool public key for legacy tests only'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow' -s c -l pool-contract-address -x -d 'v2 Plot NFT pool contract address'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot' -s i -l plot-index -x -d 'Plot index'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot' -l collection-set -x -d 'Coordinate files across plot runs'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow' -s g -l collection -x -d 'Collection number'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow' -s S -l seed -x -d 'Seed'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot bench' -s n -l num -x -d 'Plot count'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow' -l pool-ph -x -d 'v2 Plot NFT contract puzzle hash'
complete -c xchplot2 -n '__fish_seen_subcommand_from test' -l raw -d 'Temporary raw group member'
complete -c xchplot2 -n '__fish_seen_subcommand_from test' -l no-raw -d 'Write a group file'
complete -c xchplot2 -n '__fish_seen_subcommand_from test' -s G -l gpu-all -d 'Run the GPU test pipeline'
complete -c xchplot2 -n '__fish_seen_subcommand_from test' -l no-gpu-all -d 'Run the CPU test pipeline'
complete -c xchplot2 -n '__fish_seen_subcommand_from test' -s P -l profile -d 'Print GPU phase timings'
complete -c xchplot2 -n '__fish_seen_subcommand_from test' -l no-profile -d 'Disable GPU phase timings'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch' -s r -l resume -d 'Resume a saved job'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch' -l skip-existing -d 'Skip completed plots'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch' -l continue-on-error -d 'Continue after plot errors'
complete -c xchplot2 -n 'not __fish_seen_subcommand_from phone practice market' -l config -r -d 'Configuration file'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch bench' -s M -l max-host-ram -x -d 'Host RAM budget'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan plot fill grow batch bench' -s t -l temp-dir -r -d 'Spill directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l auto-spill -d 'Allow automatic spill'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch bench' -l no-auto-spill -d 'Refuse automatic spill'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch' -l strategy -x -a 'auto work-queue pipeline shard' -d 'Batch strategy'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch' -l pipeline-depth -x -d 'Pipeline depth'
complete -c xchplot2 -n '__fish_seen_subcommand_from plot batch' -l pipeline-stage-tiers -x -d 'Pipeline stage tiers'
complete -c xchplot2 -n '__fish_seen_subcommand_from bench' -l warmup -x -d 'Warmup plots per worker'
complete -c xchplot2 -n '__fish_seen_subcommand_from bench' -l keep -d 'Retain benchmark plots'
complete -c xchplot2 -n '__fish_seen_subcommand_from bench' -l compute-only -d 'Add RAM-backed pass'
complete -c xchplot2 -n '__fish_seen_subcommand_from bench' -l target-size -x -d 'Target size in TiB'
complete -c xchplot2 -n '__fish_seen_subcommand_from bench' -l json -d 'Benchmark JSON on stdout'
complete -c xchplot2 -n '__fish_seen_subcommand_from plan fill' -l json -d 'Machine-readable output'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -s n -l trials -x -d 'Random challenges'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l full -d 'Validate full proofs'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l recursive -d 'Check .gplot files under a directory'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l no-recursive -d 'Verify one file'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l idle-only -d 'Wait for idle hardware'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l no-idle-only -d 'Check without waiting'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l progress -d 'Report trials and member coverage'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l no-progress -d 'Hide live progress'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l incremental -r -a '(__fish_complete_directories)' -d 'Directory for cached results'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l no-incremental -d 'Run fresh challenges'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l json -d 'Emit verification results as JSON'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l no-json -d 'Text report'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -l no-full -d 'Quality-chain sample'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -s d -l devices -x -a 'all gpu cpu 0 1 2 3 gpu0 gpu1 gpu2 gpu3' -d 'Full proof candidate search devices'
complete -c xchplot2 -n '__fish_seen_subcommand_from verify' -F
complete -c xchplot2 -n "__fish_seen_subcommand_from completions" -a 'bash zsh fish'
)";
        } else {
            std::cerr << "Error: unknown shell '" << shell
                      << "' (expect bash, zsh, or fish)\n";
            return 1;
        }
        // Keep both the command and its shell function distinct for side-by-side
        // installs. Never interpolate an arbitrary executable name into shell code.
        auto const executable = std::filesystem::path(argv[0]).filename();
        auto script = std::move(completion).str();
        if (executable == "xchplot2-cuda" || executable == "xchplot2-cuda.exe") {
            constexpr std::string_view original = "xchplot2", installed = "xchplot2-cuda";
            for (size_t pos = 0; (pos = script.find(original, pos)) != std::string::npos; pos += installed.size())
                script.replace(pos, original.size(), installed);
        }
        std::cout << script;
        return 0;
    }

    if (mode != "test") {
        std::cerr << "Unknown command. Choose a command below or use --help-all.\n";
        print_commands(argv[0]);
        return 1;
    }

    pos2gpu::GpuPlotOptions opts{};
    std::string output_dir = ".";
    std::optional<bool> verbose_flag;
    bool quiet = false, literal = false;

    // Strip flags from argv into a positional vector.
    std::vector<std::string> pos;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (literal) { pos.push_back(a); continue; }
        if (pos2gpu::group_runtime_option(a) || a == "--host-guard") { if (!read_runtime_option(i, argc, argv)) return 1; continue; }
        if (a == "--") { literal = true; continue; }
        if (command_help(argv[0], mode, a)) return 0;
        if (a == "--verbose" || a == "-v") { verbose_flag = true; continue; }
        if (a == "--no-verbose") { verbose_flag = false; continue; }
        if (a == "--quiet" || a == "-q") { quiet = true; continue; }
        if (a == "--no-quiet") { quiet = false; continue; }
        if (a == "--testnet" || a == "-T") {
            std::cerr << "Error: Omit --testnet or -T. The current plot format already works on testnet11.\n";
            return 1;
        }
        else if (a == "--no-testnet") opts.testnet = false;
        else if (a == "--raw" || a == "--no-raw") opts.raw = a == "--raw";
        else if (a == "--gpu-all" || a == "-G" || a == "--no-gpu-all") opts.gpu = a != "--no-gpu-all";
        else if (a == "--profile" || a == "-P" || a == "--no-profile") opts.profile = a != "--no-profile";
        else if ((a == "--out"       || a == "-o") && i + 1 < argc) {
            output_dir = argv[++i];
        }
        else if ((a == "--memo"      || a == "-m") && i + 1 < argc) {
            std::string memo_hex = argv[++i];
            if (!parse_hex_bytes(memo_hex, opts.memo)) {
                std::cerr << "Error: --memo must be even-length hex\n";
                return 1;
            }
        }
        else if ((a == "--out-name"  || a == "-N") && i + 1 < argc) {
            opts.out_name = argv[++i];
        }
        else if (a.starts_with("--")) {
            std::cerr << "Error: unknown test option: " << a << "\n";
            print_command_help(argv[0], mode, std::cerr);
            return 1;
        } else {
            pos.push_back(a);
        }
    }

    if (pos.size() < 2) {
        print_command_help(argv[0], mode, std::cerr);
        return 1;
    }
    if (pos.size() > 6) {
        std::cerr << "Error: unexpected argument: " << pos[6] << '\n'; return 1;
    }
    if (opts.profile && !opts.gpu) {
        std::cerr << "Error: --profile requires --gpu-all\n"; return 1;
    }

    if (!parse_integer_arg(pos[0], opts.k, "k")) return 1;
    if (!parse_hex(pos[1], opts.group_id)) {
        std::cerr << "Error: group_id must be 64 hex characters\n";
        return 1;
    }
    if (pos.size() >= 3 && !parse_integer_arg(pos[2], opts.strength, "strength")) return 1;
    if (!check_plot_parameters(opts.k, opts.strength)) return 1;
    if (pos.size() >= 4 && !parse_integer_arg(pos[3], opts.plot_index, "plot_index")) return 1;
    if (pos.size() >= 5 && !parse_integer_arg(pos[4], opts.collection, "collection")) return 1;
    if (pos.size() >= 6) {
        int verbose = 0;
        if (!parse_integer_arg(pos[5], verbose, "verbose")) return 1;
        opts.verbose = verbose != 0;
    }
    if (verbose_flag) opts.verbose = *verbose_flag;
    if (quiet && opts.verbose) {
        std::cerr << "Error: -q/--quiet and -v/--verbose are mutually exclusive\n"; return 1;
    }

    if (opts.plot_index < 0 || opts.plot_index > 65535 ||
        opts.collection < 0 || opts.collection > 255 || (!opts.raw && opts.plot_index != 0)) {
        std::cerr << "Error: group files require index 0; raw member indices must be 0..65535 and collection 0..255\n";
        return 1;
    }
    opts.plot_id = pos2gpu::plot_id_for_group(opts.group_id, uint16_t(opts.plot_index), uint8_t(opts.collection));

    try {
        std::cerr << "[test] " << pos2gpu::plot_format_warning;
        std::string out = pos2gpu::plot_to_file(opts, output_dir);
        std::cout << "Wrote: " << out << "\n";
    } catch (pos2gpu::PlotInterrupted const&) {
        return 4;
    } catch (std::exception const& e) {
        std::cerr << "Plotting failed: " << e.what() << "\n";
        return 2;
    }

    return 0;
}
