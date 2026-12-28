#include "host/PlotParameters.hpp"
#include "host/ShellArgument.hpp"
#include "runtime_options.hpp"
#include "group_commands.hpp"
#include "pace_options.hpp"
#include "device_options.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/GroupComputeSettings.hpp"
#include "host/GroupGpu.hpp"
#include "host/ComputeNetwork.hpp"
#include "host/GroupFarmFile.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"
#ifdef XCHPLOT2_GROUP_COMMANDS
#include "host/NumaTopology.hpp"
#include "gpu/DeviceIds.hpp"
#endif
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
#include "gpu/GpuDeviceList.hpp"
#endif
#include <algorithm>
#include <climits>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {
namespace fs = std::filesystem;
constexpr uint64_t mib = 1024 * 1024;
void require(bool condition, std::string const& message)
{ if (!condition) throw std::runtime_error(message); }
uint64_t number(char const* text, std::string const& option)
{
    std::string value(text);
    require(!value.empty() && value.find_first_not_of("0123456789") == value.npos, option + " requires a nonnegative integer");
    try { return std::stoull(value); }
    catch (std::out_of_range const&) { throw std::runtime_error(option + " exceeds the maximum integer value (18446744073709551615)"); }
}
uint64_t sum(uint64_t a, uint64_t b)
{ require(b <= UINT64_MAX - a, "byte count overflow"); return a + b; }
uint64_t product(uint64_t a, uint64_t b)
{ require(!b || a <= UINT64_MAX / b, "byte count overflow"); return a * b; }
void resolve_group_devices(pos2gpu::GroupOptions& result)
{
    if (result.devices.empty())
    {
        require(result.automatic_local_compute || !result.device_set, "--compute-local off conflicts with selected local devices");
        return;
    }
    pos2gpu::BatchOptions selection;
    require(pos2gpu::parse_devices_arg(result.devices, selection), "invalid --devices selection");
    bool const selects_gpu = selection.use_all_devices || !selection.device_ids.empty() || !selection.pci_device_tiers.empty();
    result.backend = selection.cpu_selected() ? (selects_gpu ? "auto" : "cpu") : "gpu";
    result.backend_set = true;
    result.local_device_backend = result.backend;
    // Backend-wide selectors also describe remote-only work on a machine
    // with no matching local GPU, or with several NUMA nodes.
    if (!result.automatic_local_compute && result.compute_mode != "off")
    {
        require(selection.device_ids.empty() && selection.pci_device_tiers.empty() && selection.cpu_node_ids.empty(), "--compute-local off conflicts with selected local devices");
        result.device_set = false;
        return;
    }
    // A single explicit GPU keeps the existing deferred admission: saved
    // plans and publication-only recovery need not initialize that device.
    if (!selection.use_all_devices && !selection.cpu_selected() && selection.device_ids.empty() && selection.pci_device_tiers.size() == 1)
    {
        auto const& [pci, tier] = *selection.pci_device_tiers.begin();
        result.device_pci = pci;
        if (!tier.empty()) result.tier = tier;
        return;
    }
    if (!selection.use_all_devices && !selection.cpu_selected() && selection.device_ids.size() == 1 && selection.pci_device_tiers.empty())
    {
        result.device = uint64_t(selection.device_ids.front());
        if (auto const tier = selection.per_device_tier.find(int(result.device)); tier != selection.per_device_tier.end()) result.tier = tier->second;
        return;
    }
#ifdef XCHPLOT2_GROUP_COMMANDS
    // An unrestricted set follows the same discovery and admission rules as
    // the default. Keep explicit GPU, PCI and NUMA selections binding.
    if (selection.use_all_devices && selection.use_all_cpu_nodes &&
        selection.device_ids.empty() && selection.pci_device_tiers.empty())
    {
        result.device_set = false;
#if !defined(GROW_GPU_BACKEND) || !GROW_GPU_BACKEND
        result.local_device_backend = "cpu";
#endif
        if (!selection.all_gpus_tier.empty()) result.tier = selection.all_gpus_tier;
        return;
    }
    std::vector<pos2gpu::GroupLocalDevice> devices;
    bool const cpu_nodes_explicit = !selection.cpu_node_ids.empty();
    auto gpu_ids = selection.device_ids;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    if (selects_gpu)
    {
        auto const available = pos2gpu::list_gpu_devices();
        if (!selection.pci_device_tiers.empty())
        {
            pos2gpu::bind_batch_pci_devices(selection, available);
            gpu_ids = selection.device_ids;
        }
        if (selection.use_all_devices)
            for (auto const& device : available)
                if (device.auto_dispatchable) gpu_ids.push_back(int(device.id));
        std::sort(gpu_ids.begin(), gpu_ids.end());
        gpu_ids.erase(std::unique(gpu_ids.begin(), gpu_ids.end()), gpu_ids.end());
        std::set<std::string> physical;
        for (int id : gpu_ids)
        {
            auto const found = std::find_if(available.begin(), available.end(), [&](auto const& value) { return value.id == size_t(id); });
            if (found == available.end())
                throw std::runtime_error("Selected GPU " + pos2gpu::device_label(id) + " is unavailable. Run " +
                    pos2gpu::shell_program() + " devices -v and update --devices.");
            require(found->physical_identity.empty() || physical.insert(found->physical_identity).second,
                "selected GPU devices share one physical allocation; select one device per physical GPU");
        }
    }
#else
    require(gpu_ids.empty() && selection.pci_device_tiers.empty(), "selected GPU is unavailable in this build");
#endif
    for (int id : gpu_ids)
    {
        auto const tier = selection.per_device_tier.find(id);
        devices.push_back({id, tier != selection.per_device_tier.end() ? tier->second :
            selection.all_gpus_tier.empty() ? result.tier : selection.all_gpus_tier, {}});
    }
    if (selection.cpu_selected())
    {
        auto const nodes = pos2gpu::available_numa_nodes();
        if (selection.use_all_cpu_nodes)
            for (auto const& node : nodes) devices.push_back({pos2gpu::cpu_device_id(node.node_id), "auto", node.cpus});
        else for (int id : selection.cpu_node_ids)
        {
            auto const found = std::find_if(nodes.begin(), nodes.end(), [&](auto const& node) { return node.node_id == id; });
            require(found != nodes.end(), "selected CPU node is unavailable: cpu" + std::to_string(id));
            devices.push_back({pos2gpu::cpu_device_id(id), "auto", found->cpus});
        }
    }
    require(devices.size() <= 1024, "too many selected local producers");
    bool const cpu = std::any_of(devices.begin(), devices.end(), [](auto const& value) { return pos2gpu::is_cpu_device(value.device); });
    bool const gpu = std::any_of(devices.begin(), devices.end(), [](auto const& value) { return !pos2gpu::is_cpu_device(value.device); });
    result.local_device_backend = cpu && gpu ? "auto" : cpu ? "cpu" : gpu ? "gpu" : "";
    // With no eligible local GPU, pool setup must still use automatic
    // dispatch rules. A default or superseded index is not a selection.
    result.device_set = gpu;
    if (devices.size() == 1 && !cpu_nodes_explicit)
    {
        if (gpu) { result.device = uint64_t(devices.front().device); result.tier = devices.front().tier; }
    }
    else result.local_devices = std::move(devices);
#else
    require(selection.pci_device_tiers.empty() && !selection.use_all_devices && selection.device_ids.size() <= 1 && selection.cpu_node_ids.empty() &&
        !(selection.cpu_selected() && !selection.device_ids.empty()), "multiple local producers require the installed xchplot2 command");
    if (!selection.device_ids.empty())
    {
        result.device = uint64_t(selection.device_ids.front());
        if (auto const tier = selection.per_device_tier.find(int(result.device)); tier != selection.per_device_tier.end()) result.tier = tier->second;
    }
#endif
}
void load_harvester_profile(pos2gpu::GroupOptions& result, bool migration = false)
{
    if (result.farming_detect_local)
    {
        // Ordinary previews already contain the reviewed reader budgets,
        // including any selected alternatives. Keep the local installation
        // for monitoring without replacing those budgets with fresh defaults.
        if (!migration && !result.from_plan.empty()) return;
        group_grow::ChiaDetectionOptions options;
        options.root = result.chia_root; options.executable = result.chia_executable;
        options.discover_chia = result.farm_adapter == "chia";
        options.max_memory_bytes = std::min(result.max_ram / 8, uint64_t(256 * mib));
        if (result.farming_lookup_workers) options.lookup_workers = unsigned(*result.farming_lookup_workers);
        result.farming_profile = std::make_shared<group_grow::FarmingProfile>(group_grow::detect_farming_profile(options));
    }
    else if (!result.farming_profile_path.empty())
    {
        std::ifstream input(result.farming_profile_path, std::ios::binary);
        require(input.is_open(), "cannot open farming profile: " + result.farming_profile_path.string());
        if (migration)
        {
            {
                using namespace group_grow::profile_detail;
                auto const memory = result.max_ram / 8;
                auto const document = JsonReader(read_text(input, memory / 4), memory, memory / 512).read_native();
                (void)apply_group_compute_settings(result, document);
            }
            input.clear(); input.seekg(0);
            auto profile = group_grow::read_replot_farming_profile(input, result.max_ram / 8);
            if (profile) result.farming_profile = std::make_shared<group_grow::FarmingProfile>(std::move(*profile));
            return;
        }
        result.farming_profile = std::make_shared<group_grow::FarmingProfile>(
            group_grow::read_farming_profile(input, std::min(result.max_ram / 8, uint64_t(256 * mib))));
    }
}
void validate_harvester_options(pos2gpu::GroupOptions const& result)
{
    require(!result.farming_reader || group_grow::farming_reader(*result.farming_reader),
        "--farming-reader requires stateless, cached or sparse");
    require(!result.farming_objective || group_grow::farming_objective(*result.farming_objective),
        "--farming-objective requires auto, idle, latency or energy");
    require(result.farming_standby_seconds.value_or(0) <= UINT32_MAX, "--farming-standby-seconds exceeds the supported range");
    require(result.farming_wake_ms.value_or(0) <= UINT32_MAX, "--farming-wake-ms exceeds the supported range");
    require(!result.farming_cpu_work_weight || *result.farming_cpu_work_weight > 0, "--farming-cpu-work-weight must be greater than zero");
    require(!result.farming_io_work_weight || *result.farming_io_work_weight > 0, "--farming-io-work-weight must be greater than zero");
    require(!result.farming_max_eligible_groups || *result.farming_max_eligible_groups > 0,
        "--farming-max-eligible-groups must be greater than zero");
    require(!result.farming_cores || (*result.farming_cores > 0 && *result.farming_cores <= 1024), "--farming-cores must be between 1 and 1024");
    require(!result.farming_lookup_workers || (*result.farming_lookup_workers > 0 && *result.farming_lookup_workers <= 1024),
        "--farming-lookup-workers must be between 1 and 1024");
    require(!result.farming_memory || *result.farming_memory > 0, "--farming-memory-bytes must be greater than zero bytes");
    require(!result.farming_filter_bits || *result.farming_filter_bits <= 13, "--farming-filter-bits must be between 0 and 13");
    require(!result.farming_future_filter_bits || *result.farming_future_filter_bits <= 13, "--farming-future-filter-bits must be between 0 and 13");
    require(!result.farming_chain_us || *result.farming_chain_us > 0, "--farming-chain-us-per-member must be greater than zero microseconds");
    require(!result.farming_deadline_ms || *result.farming_deadline_ms > 0, "--farming-deadline-ms must be greater than zero milliseconds");
}
void reference_help(char const* program)
{
    std::cout <<
        "Ordinary PoS2 group construction reference runner\n"
        "Usage: " << group_grow::file_io::path_text(
            fs::path(reinterpret_cast<char8_t const*>(program)).filename()) << " TARGET [OPTIONS]\n"
        "      --destination FILE|DIR  additional key-derived destination; repeat for more drives\n"
        "  -t, --temp-dir DIR        temporary plotting storage; repeat for more devices\n"
        "  --destination-temp off|on|ssd|hdd  allow temporary files on destinations\n"
        "                            default on without --temp-dir; otherwise off\n"
        "                            on: any destination; ssd/hdd: only known drives of that type\n"
        "  --temp-capacity-bytes N    aggregate scratch cap per filesystem; default available space\n"
        "  --group-id HEX --memo HEX  identity for a new group (memo may be empty)\n"
        "  --group-members auto|N    maximum members per file (default auto, based on drive and harvester)\n"
        "  --plan-only               preview directory farming layout without writing files\n"
        "  --farming-reader stateless|cached|sparse  model the harvester (default stateless)\n"
        "  --farming-objective auto|idle|latency|energy  k28 plan and fill default to auto\n"
        "  --farming-standby-seconds N  model an HDD idle timer (default 900, 0 disables)\n"
        "  --farming-wake-ms N       HDD wake delay left at lookup (default 0)\n"
        "  --farming-cpu-work-weight N  positive relative CPU-active work weight; default 1\n"
        "  --farming-io-work-weight N  positive relative I/O-active work weight; default 1\n"
        "  --farming-max-eligible-groups N  cap groups per drive per signage point (k28 prefers one)\n"
        "  --farming-cores N         final harvester CPU budget; independent of plotting host\n"
        "  --farming-lookup-workers N  final synchronous reader concurrency\n"
        "  --farming-memory-bytes N  final reader working-memory budget\n"
        "  --farming-index-cache-bytes N  final harvester index-cache budget\n"
        "  --farming-filter-bits N    current effective farming filter\n"
        "  --farming-future-filter-bits N  future effective farming filter\n"
        "  --farming-deadline-ms N    hard modeled quality-response deadline\n"
        "  --farming-chain-us-per-member N  final per-member decode/chaining/reader CPU cost\n"
        "  --farming-index-ns-per-entry N  final per-core index-decode cost\n"
        "  -f, --farmer-pk HEX        farmer public key for key-derived destinations\n"
        "  -p, --pool-pk HEX          OG pool public key for legacy tests only\n"
        "  --pool-ph HEX             v2 Plot NFT p2_singleton_puzzle_hash (optional 0x prefix)\n"
        "  -c, --pool-contract-address ADDRESS  v2 Plot NFT pool contract address\n"
        "  -S, --seed HEX             base seed (required for rollover/additional destinations)\n"
        "  --k EVEN                  " << pos2gpu::plot_format::smallest_k << ".." << pos2gpu::plot_format::largest_k
        << ", default " << pos2gpu::plot_format::farming_k << "\n"
        "  --strength N              default 2\n"
        "  -g, --collection N        collection number, default 0\n"
        "  -r, --resume              continue/recover an existing destination\n"
        "  --capacity-bytes N        logical destination cap; default filesystem capacity\n"
        "  --headroom-bytes N        filesystem bytes left free, default 67108864\n"
        "  -M, --max-host-ram N           modeled app buffer budget in bytes, default available RAM\n"
        "  --window-bytes N          fixed I/O window; default auto up to 16777216\n"
        "  -j, --workers N           shared plotting CPU budget, default available CPU count\n"
        "  --batch-members N         maximum additions per rewrite, default fits available RAM\n"
        "  --max-members N           stop at this total membership, default 65535\n"
        "  --max-groups N            per-directory rollover file limit; default fills capacity\n"
        "  --max-total-members N     per-directory total member limit; default fills capacity\n"
        "  --backend cpu|gpu|auto    producer selection (GPU needs a GPU-enabled build)\n"
        "  --device ID               GPU index or pci:DOMAIN:BUS:DEVICE.FUNCTION\n"
        "  --tier T                  " << pos2gpu::gpu_tier_help() << ", default auto\n"
        "  --member-storage raw|compact  retained member representation, default compact\n"
        "  --construction auto|incremental|staged|merged|external  assembly method, default auto\n"
        "  --compute-output auto|packed|encoded  preferred pooled generation output\n"
        "  --compute-writers auto|N  active pooled HDD destinations, subject to admission\n"
        "  --checkpoint-bytes SIZE|auto  bytes between recovery checkpoints (default auto)\n"
        "  --io-overlap on|off        overlap encoding and file I/O, default on\n"
        "  --generation-overlap auto|on|off  overlap GPU/CPU work within admitted budgets, default auto\n"
        "  --cache-release on|off     release clean construction file cache, default on\n"
        "  --fixture-inputs PATH     internal raw-fixture manifest; disables CPU generation\n"
        "  --pool-broker HOST:PORT   shared authenticated network compute broker\n"
        "  --pool-owner-id ID        stable unique storage-owner identity and key namespace\n"
        "  --pool-ca FILE --pool-cert FILE --pool-key FILE  mutual TLS credentials\n"
        "  --pool-inflight N         adaptive member-task concurrency ceiling, default 64\n"
        "  --pool-timeout-ms N       bounded task deadline, default 3600000\n"
        "  --pool-socket-timeout-ms N  socket progress deadline, default 30000\n"
        "  --pool-frame-bytes N      bounded transport window, default 1048576\n"
        "  --pool-codec-ram auto|N    optional final codec partition, default auto; 0 disables\n"
        "  --pool-listen HOST:PORT --pool-advertise HOST:PORT  offer local compute to all owners\n"
        "  --offer-ram N             local worker partition within --max-host-ram, in bytes\n"
        "  --offer-cpus N            CPU threads this machine offers to the pool\n"
        "  --offer-vram N            GPU memory this machine offers, in bytes\n"
        "  --offer-slots N           concurrent local worker tasks, 0 selects the default\n"
        "  --offer-backend cpu|gpu|auto  local offered producer, default cpu\n"
        "  --help                    display this help\n"
        "Same-file methods keep construction state inside TARGET. External construction\n"
        "also requires its private checkpoint directory and temporary contributions. New destinations are\n"
        "created exclusively. Existing ordinary groups require --resume. A complete\n"
        "group may be continued with a larger cap. Rollover files start at index zero.\n"
        "Their published names include the group ID, strength, collection, member count and UTC time.\n"
        "The capacity cap covers all output files and active construction.\n"
        "File rollover resumes must reuse the same seed, keys and group parameters.\n"
        "Directory farming jobs save their seed, keys and destinations for --resume.\n"
        "The RAM budget models app buffers; physical memory qualification is separate.\n";
}
} // namespace

int pos2gpu::GroupOptions::gpu_device_id() const
{
    if (!protected_resources && !device_pci.empty())
    {
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        return gpu_at_pci(device_pci, list_gpu_devices());
#else
        throw std::runtime_error("PCI device selection requires a GPU-enabled build");
#endif
    }
    return device_set || protected_resources ? int(device) : -1;
}

void pos2gpu::configure_group_compute(GroupOptions& result, bool use_saved_pool)
{
#ifdef XCHPLOT2_GROUP_COMMANDS
    require(result.automatic_local_compute || (result.local_devices.empty() && result.producer_cpu_affinity.empty() &&
        result.replot_gpu_devices.empty()), "--compute-local off conflicts with selected local devices");
    if ((result.local_compute || !result.local_devices.empty()) && (result.replot || (!result.from_plan.empty() &&
        group_grow::farm::inventory_detail::is_replot_review(result.from_plan))))
    {
        // A directory resume can discover its private review after parsing.
        // Rebuild the original combined budget before applying the reviewed
        // single producer / authenticated local service allowance.
        restore_group_compute_request(result);
        for (auto& selected : result.local_devices)
        {
            if (is_cpu_device(selected.device))
                result.producer_cpu_affinity.insert(result.producer_cpu_affinity.end(), selected.cpu_affinity.begin(), selected.cpu_affinity.end());
            else result.replot_gpu_devices.push_back(std::move(selected));
        }
        // A fresh adaptive review starts with one of the nominated cards.
        // Existing reviews resolve the physical identity within the full list.
        if (!result.replot_gpu_devices.empty()) result.device = uint64_t(result.replot_gpu_devices.front().device);
        result.local_devices.clear();
    }
#endif
    if (result.compute_requested) return;
    group_grow::pool::validate_transport_limits(result.pool_socket_timeout_ms, result.pool_frame_bytes);
    require(result.pool_frame_bytes >= group_grow::pool::min_worker_frame_bytes && result.pool_frame_bytes <= 16 * mib,
        "network compute frame limit must be between 4096 bytes and 16 MiB");
    auto const& command = result.command;
    bool const farm_command = command == "fill" || command == "plan";
    auto const combined_ram = result.max_ram;
    result.compute_requested = static_cast<GroupComputeOptions const&>(result);
    result.compute_requested_backend = result.backend;
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (result.save_profile.empty() || !result.local_devices.empty() || result.replot) prepare_group_compute(result, use_saved_pool);
    if (result.local_compute && !result.workers) result.workers = std::clamp(group_grow::profile_detail::logical_cpus(), 1u, 1024u);
#endif
    if (result.pool_broker.empty() && !result.devices.empty() && result.automatic_local_compute)
    {
        // Only a local job is limited to the kinds found on this machine.
        // The request snapshot keeps the selector for pools attached later.
        if (result.local_device_backend.empty())
            throw std::runtime_error("No selected local devices are available. Run " +
                pos2gpu::shell_program() + " devices -v and update --devices.");
        result.backend = result.local_device_backend;
    }
    if (!result.pool_offer_slots) result.pool_offer_slots = 1;
    bool const pool_options = !result.pool_owner.empty() || !result.pool_ca.empty() || !result.pool_cert.empty() ||
        !result.pool_key.empty() || !result.pool_listen.empty() || !result.pool_advertise.empty() ||
        result.pool_offer_ram || result.pool_offer_cpus || result.pool_offer_vram || result.pool_codec_ram;
    require(!pool_options || !result.pool_broker.empty() || result.local_compute, command.empty() ? "network compute options require --pool-broker" : "network compute options require --compute-broker");
    if (!result.pool_broker.empty() || result.local_compute)
    {
        if (!result.backend_set) result.backend = "auto";
#if !defined(GROW_POOL_NETWORK) || !GROW_POOL_NETWORK
        require(false, "network compute is unavailable in this build");
#endif
        require(result.pool_broker.empty() || (!result.pool_owner.empty() && result.pool_owner.size() <= 128 &&
            !result.pool_ca.empty() && !result.pool_cert.empty() && !result.pool_key.empty()),
            command.empty() ? "network compute requires a stable --pool-owner-id and mutual TLS credentials" : "network compute requires a stable --compute-owner-id and mutual TLS credentials");
        require(result.fixtures.empty(), "network compute cannot use fixture inputs");
        require(result.pool_inflight && result.pool_inflight <= 1024 && result.pool_timeout_ms && result.pool_timeout_ms <= UINT_MAX,
            "invalid network compute concurrency or task deadline");
        require(result.window <= UINT32_MAX - result.pool_frame_bytes,
            "network codec source window exceeds the portable task bound");
        bool const offer = !result.pool_listen.empty() || !result.pool_advertise.empty() ||
            result.pool_offer_ram || result.pool_offer_cpus || result.pool_offer_vram;
        require(!offer || ((result.local_compute || result.automatic_compute || (!result.pool_listen.empty() && !result.pool_advertise.empty())) &&
            result.pool_offer_ram && result.pool_offer_cpus),
            "offering local compute requires listen, advertise, RAM and CPU grants");
        unsigned const workers = result.workers ? unsigned(result.workers) : std::max(1u, group_grow::profile_detail::logical_cpus());
        require(!offer || (result.pool_offer_cpus && result.pool_offer_cpus <= 1024 && result.pool_offer_slots && result.pool_offer_slots <= 1024),
            "local compute offer exceeds CPU or slot bounds");
        bool const shared = workers == 1 ? result.pool_offer_cpus == 1 : result.pool_offer_cpus < workers;
        bool const migration = offer && !shared && (result.replot || (farm_command && !result.from_plan.empty() &&
            group_grow::farm::inventory_detail::is_replot_review(result.from_plan)));
        require(!offer || shared || migration,
            "local compute offer must leave CPU capacity for receiving and storage");
        require(result.pool_offer_backend == "cpu" || result.pool_offer_backend == "gpu" || result.pool_offer_backend == "auto",
            "--offer-backend requires cpu, gpu or auto");
        require(!offer || result.local_compute || result.automatic_compute || result.pool_offer_backend == "cpu" || result.pool_offer_vram,
            "a local GPU offer requires --offer-vram");
        require(result.pool_offer_ram < result.max_ram && result.max_ram - result.pool_offer_ram >= 16 * mib,
            "local compute offer must leave at least 16 MiB for receiving and assembling plots; reduce the offered RAM or raise -M");
        // Reserve the complete service partition before owner construction
        // admission. Its own gate covers sessions, transport and retained GPU
        // state; it cannot consume construction's remaining headroom.
        result.max_ram -= result.pool_offer_ram;
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
        if (result.pool_codec_auto)
            result.pool_codec_ram = std::min({sum(product(result.window, 12),
                product(group_grow::pool::Channel::memory_bytes(uint32_t(result.pool_frame_bytes)), 2)),
                result.max_ram / 16, uint64_t(256 * mib), result.max_ram - 16 * mib});
#endif
        require(result.pool_codec_ram < result.max_ram && result.max_ram - result.pool_codec_ram >= 16 * mib,
            "remote codec partition leaves insufficient owner RAM");
        result.max_ram -= result.pool_codec_ram;
    }
    result.compute_reserved_ram = combined_ram - result.max_ram;
}

void pos2gpu::configure_group_reader_options(GroupOptions& result, bool migration)
{
    require((result.replot_source_roots.empty() && result.replot_exclude_roots.empty() &&
        !result.replot_max_source_files && !result.replot_max_source_bytes) || migration,
        "replot source selection requires --replot or a saved migration");
    require(!result.replot_confirmation || migration, "--replot-confirmation requires --replot or a saved migration");
    require(!result.replot_verification || migration, "migration verification policy requires --replot or a saved migration");
    require(!result.farm_adapter_set || migration, "--farm-adapter requires inventory, replot review or a saved migration plan");
    require(!result.farm_adapter_timeout_set || migration, "--farm-adapter-timeout-ms requires inventory, replot review or a saved migration plan");
    require(result.harvester_logs.empty() || !migration, "--harvester-log requires an ordinary fill or fill plan");
    // A directory can select a saved migration. Only discard lower-priority
    // Chia defaults once we know no local reader or pacing query needs them.
    if (!result.farming_detect_local && !migration && result.pace.kind != group_grow::FillPace::Kind::transition)
    {
        require(result.inherited_chia_paths || (result.chia_root.empty() && result.chia_executable.empty()),
            "--chia-root and --chia-executable require --harvester local, --pace transition or a migration");
        result.chia_root.clear(); result.chia_executable.clear();
        result.chia_root_set = result.chia_executable_set = false;
    }
    load_harvester_profile(result, migration);
    // An imported migration profile can supply compute settings, so resolve its
    // devices and budget only after choosing the applicable profile format.
    resolve_group_devices(result);
    if (result.save_profile.empty() || !result.local_devices.empty()) configure_group_compute(result);
    else { auto checked = result; configure_group_compute(checked); }
    result.deferred_reader_selection = false;
}
pos2gpu::GroupOptions pos2gpu::parse_group_options(int argc, char** argv, std::string_view command,
    GroupCommandDefaults const& defaults)
{
    FarmOptionScope scope(command);
    bool const action = scope.action;
    require(argc > 1 || command == "plan" || command == "fill" || command == "status" || action, "destination required; use --help");
    GroupOptions result;
    result.config_path = defaults.config_path;
    result.replot_delete_ahead_bytes = defaults.replot_delete_ahead;
    result.inherited_chia_paths = defaults.inherited_chia_paths;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    result.backend = "auto";
#endif
    result.command = command;
    result.fixed_collection = command.empty();
    using group_grow::DashboardStart;
    if (command == "fill" || command == "grow" || command == "plot") result.tui = DashboardStart::on_request;
    result.plan_only = command == "plan";
    result.resume = command == "grow";
    result.replot_status = command == "status";
    if (action) result.farm_action = command;
    bool literal = false;
    int progress = -1;
    bool status_timeout_set = false;
    std::optional<uint64_t> list_budget;
    uint64_t listed_bytes = 0;
    auto path = [](std::string const& value)
    { return group_grow::file_io::absolute_path(group_grow::file_io::native_path(value)); };
    auto replot_check = [&](std::string const& key, std::string const& value)
    {
        if (key == "--replot-inventory") result.replot_inventory = path(value);
        else if (key == "--replot-verification") result.replot_verification = value;
        else if (key == "--replot-confirmation") result.replot_confirmation = value;
        else if (key == "--replot-proof-first-groups") result.replot_proof_first_groups = number(value.c_str(), key);
        else if (key == "--replot-proof-every-groups") result.replot_proof_every_groups = number(value.c_str(), key);
        else if (key == "--replot-source-root" || key == "--replot-exclude-root")
        {
            require(!value.empty(), "empty replot source root selector");
            auto& roots = key == "--replot-source-root" ? result.replot_source_roots : result.replot_exclude_roots;
            roots.push_back(path(value));
        }
        else if (key == "--replot-max-source-files" || key == "--replot-max-source-bytes")
        {
            auto& limit = key == "--replot-max-source-files" ? result.replot_max_source_files : result.replot_max_source_bytes;
            limit = key == "--replot-max-source-files" ? number(value.c_str(), key) : compute_byte_size(value, key);
            require(limit, key + " must be positive");
        }
        else return false;
        return true;
    };
    auto destination = [&](std::string const& value, bool positional = true)
    {
        require(!value.empty(), "empty destination path");
        auto location = path(value);
        if (!positional)
        {
            listed_bytes = sum(listed_bytes, sum(3 * sizeof(fs::path),
                product(location.native().capacity() + 1, 2 * sizeof(fs::path::value_type))));
            require(listed_bytes < *list_budget, "destination list exceeds --max-host-ram");
        }
        // Retain the existing `--replot INVENTORY` spelling. New jobs can
        // omit the inventory; --replot-inventory selects one explicitly.
        if (result.replot && fs::is_regular_file(location))
        {
            require(positional && !result.directory_only, "expected a destination directory: " + value +
                ". To use a saved inventory, pass --replot-inventory FILE");
            require(result.replot_inventory.empty(), "supply only one replot inventory");
            result.replot_inventory = std::move(location); return;
        }
        if (positional && (command == "plan" || command == "fill" || command == "status" || action))
            result.positional_destination_indices.push_back(result.target.empty() ? 0 : result.destinations.size() + 1);
        if (result.target.empty()) result.target = std::move(location);
        else
        {
            require(command != "grow" && command != "plot", "unexpected destination " + value);
            result.destinations.push_back(std::move(location));
        }
    };
    // Validate inspection's narrow input scope before options such as path
    // lists or local harvester detection can read anything beyond its source.
    bool calibration_options = false, proof_worker = false, structure_worker = false, proof_options = false, proof_solves = false;
    for (int i = 1; i < argc; ++i)
    {
        std::string_view const key = argv[i];
        if (key == "--") break;
        scope.select(key);
        if ((key == "-M" || key == "--max-host-ram") && i + 1 < argc)
            list_budget = number(argv[i + 1], argv[i]);
        if (key == "--directory-only" || key == "--no-directory-only") result.directory_only = key == "--directory-only";
        if (key == "--replot" || key == "--replot-inventory" || key == "--no-replot")
        {
            result.replot_disabled = scope.replot_disabled;
            result.replot = scope.replot;
        }
        if (key == "--replot-proof-worker") proof_worker = true;
        if (key == "--replot-structure-worker") structure_worker = true;
        if (key == "--replot-proof-cpus" || key == "--replot-proof-solves" || key == "--replot-content-digest") proof_options = true;
        if (key == "--replot-proof-solves") proof_solves = true;
        if (key.starts_with("--calibration-")) calibration_options = true;
        i += int(group_option_values(key));
    }
    require(!action || !scope.status, "farm control and status are separate commands");
    if (scope.status || action)
        require(command == "plan" || command == "fill" || command == "status" || action, "farm status requires status, plan or fill");
    if (scope.inspection() || calibration_options || proof_worker || structure_worker || proof_options)
    {
        require(command == "plan", "saved metadata and joint assessment modes require plan");
        require(unsigned(scope.metadata_only) + unsigned(scope.assess_jobs) + unsigned(scope.calibrate) + unsigned(scope.inventory) == 1,
            "choose one of --metadata-only, --assess-jobs, --calibrate or --inventory");
        require(!calibration_options || scope.calibrate, "calibration controls require --calibrate");
        require(!(proof_worker && structure_worker), "choose one private migration verification worker");
        require(!(proof_worker || structure_worker) || (scope.calibrate && scope.calibration_worker), "private migration verification requires the capped calibration worker scope");
        require(!proof_options || proof_worker || structure_worker, "proof controls require the private migration verification worker");
        require(!proof_solves || proof_worker, "proof solve controls require the private proof worker");
#ifndef XCHPLOT2_GROUP_COMMANDS
        require(!scope.calibrate, "reader calibration requires the installed xchplot2 plan command");
#endif
    }
    if (scope.status || action || scope.inspection())
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string_view const key = argv[i];
            if (key == "--") break;
            if (!key.starts_with('-')) continue;
            if (auto const* reason = scope.restriction(key)) throw std::runtime_error(reason);
            auto const values = group_option_values(key);
            require(i + int(values) < argc, "missing value for " + std::string(key)); i += int(values);
        }
    }
    for (int i = 1; i < argc; ++i)
    {
        std::string key = argv[i];
        if (literal) { destination(key); continue; }
        if ((command == "fill" || command == "plan" || command == "grow" || command == "plot" || command == "batch" || command.empty()) &&
            group_runtime_option(key))
        {
            require(i + 1 < argc, "missing value for " + key);
            set_plot_runtime_option(key, argv[++i]);
            result.runtime_settings[key] = argv[i];
            continue;
        }
        if (key == "--") { literal = true; continue; }
        if (key.starts_with("--")) result.specified.insert(key);
        if (!command.empty() && key.starts_with("--compute-")) key.replace(2, 8, "pool-");
        if (key == "--help" && command.empty()) { reference_help(argv[0]); std::exit(0); }
        if (key == "--resume" || key == "-r") { result.resume = result.resume_set = true; continue; }
        if (key == "--plan-only") { result.plan_only = true; continue; }
        if (key == "--compare" || key == "--no-compare")
        {
            require(command == "plan" && !scope.status && !scope.inspection() && !result.replot,
                result.replot ? key + " is unavailable for replotting. Preview replacement and deletion timing with " +
                    pos2gpu::shell_program() + " plan DIR --replot." :
                key == "--no-compare" ? "Omit --no-compare. Only plan can request a hardware comparison." :
                "To compare resources without starting a fill, run " + pos2gpu::shell_program() + " plan DIR --compare.");
            result.compare = key == "--compare"; continue;
        }
        if (key == "--directory-only" || key == "--no-directory-only" || key == "--replot" || key == "--no-replot") continue;
        if (key == "--discover-farm" || key == "--no-discover-farm")
        { result.discover_farm = key == "--discover-farm"; result.discover_farm_set = true; continue; }
        if (key == "--metadata-only") { result.metadata_only = true; continue; }
        if (key == "--no-metadata-only") { result.metadata_only = false; continue; }
        if (key == "--assess-jobs") { result.assess_jobs = true; continue; }
        if (key == "--no-assess-jobs") { result.assess_jobs = false; continue; }
        if (key == "--inventory") { result.inventory = true; continue; }
        if (key == "--no-inventory") { result.inventory = false; continue; }
        if (key == "--status") { result.replot_status = true; continue; }
        if (key == "--no-status") { result.replot_status = command == "status"; continue; }
        if (key == "--tui" || key == "--no-tui") { result.tui = key == "--tui" ? DashboardStart::open : DashboardStart::off; continue; }
        if (key == "--progress-json") { result.progress_json = true; continue; }
        if (key == "--watch") { result.status_watch = true; continue; }
        if (key == "--no-watch") { result.status_watch = false; continue; }
        if (key == "--web" || key == "--no-web")
        {
            result.status_web = key == "--web";
            if (!result.status_web) result.status_web_directory.clear();
            continue;
        }
        if (key == "--inspect") { result.status_inspect = true; continue; }
        if (key == "--no-inspect") { result.status_inspect = false; continue; }
        if (key == "--live") { result.status_live = true; continue; }
        if (key == "--no-live") { result.status_live = false; continue; }
        if (key == "--revalidate") { result.replot_revalidate = true; continue; }
        if (key == "--no-revalidate") { result.replot_revalidate = false; continue; }
        if (key == "--calibrate") { result.calibrate = true; continue; }
        if (key == "--no-calibrate") { result.calibrate = false; continue; }
        if (key == "--calibration-worker") { result.calibration_worker = true; continue; }
        if (key == "--replot-proof-worker") { result.replot_proof_worker = true; continue; }
        if (key == "--replot-content-digest") { result.replot_content_check = true; continue; }
        if (key == "--replot-structure-worker") { result.replot_structure_worker = true; continue; }
        if (key == "--extend") { result.extend = true; continue; }
        if (key == "--update") { result.update = true; continue; }
        if (key == "--cancel-update") { result.cancel_update = true; continue; }
        if (key == "--policy-only") { result.policy_only = true; continue; }
        if (key == "--upgrade-job") { result.upgrade_job = true; continue; }
        if (key == "--allow-missing") { result.allow_missing = true; continue; }
        if (key == "--repair-only") { result.repair_only = true; continue; }
        if (!command.empty())
        {
            if (key == "--no-resume") { result.resume = command == "grow"; result.resume_set = true; continue; }
            if (key == "--no-plan-only") { result.plan_only = command == "plan"; continue; }
            if (key == "--no-extend") { result.extend = false; continue; }
            if (key == "--no-update") { result.update = false; continue; }
            if (key == "--no-cancel-update") { result.cancel_update = false; continue; }
            if (key == "--no-policy-only") { result.policy_only = false; continue; }
            if (key == "--no-upgrade-job") { result.upgrade_job = false; continue; }
            if (key == "--no-allow-missing") { result.allow_missing = false; continue; }
            if (key == "--json") { result.json = true; continue; }
            if (key == "--no-json") { result.json = false; continue; }
            if (key == "--quiet" || key == "-q") { result.quiet = true; continue; }
            if (key == "--no-quiet") { result.quiet = false; continue; }
            if (key == "--verbose" || key == "-v") { result.verbose = true; continue; }
            if (key == "--no-verbose") { result.verbose = false; continue; }
            if (key == "--progress") { progress = 1; continue; }
            if (key == "--no-progress") { progress = 0; continue; }
            require(key != "--fixture-inputs", "fixture input is only available in the reference test runner");
        }
        if (key.starts_with("-"))
        {
            if (group_path_list_option(key))
            {
                auto& paths = key == "--temp-dirs" ? result.temporary :
                    key == "--farm-config" ? result.farm_configs : result.excluded_destinations;
                size_t const before = paths.size();
                while (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with('-'))
                {
                    std::string const value = argv[++i];
                    require(!value.empty(), "invalid path list for " + key);
                    paths.push_back(path(value));
                }
                require(paths.size() > before, key + " requires one or more paths (use ./ for names starting with '-'); end the list with another option or --");
                continue;
            }
            require(i + 1 < argc, "missing value for " + key);
            std::string const value = argv[++i];
            if (replot_check(key, value)) continue;
            if (group_grow::DashboardAppearanceOptions::accepts(key)) result.appearance.set(key, value);
            else if (key == "--group-id") result.group = value;
            else if (key == "--if-scope")
            {
                require((command == "fill" || action) && result.expected_scope.empty() && value.size() == 64 &&
                    value.find_first_not_of("0123456789abcdef") == std::string::npos,
                    "--if-scope requires one lower-case scope digest from a fill preview or status");
                result.expected_scope = value;
            }
            else if (key == "--pace")
            {
                require(command == "fill", "--pace is a fill option");
                result.pace = parse_fill_pace(value);
            }
            else if (key == "--alternative")
            {
                require(!value.empty(), "--alternative requires explicit names");
                result.farming_alternative = value;
            }
            else if (key == "--manifest") result.manifest = path(value);
            else if (key == "--repair-damaged")
            {
                require(result.repair_damaged.empty() && !value.empty(),
                    "--repair-damaged needs one published file. Repair one damaged group at a time.");
                result.repair_damaged = path(value);
                result.repair_only = true;
            }
            else if (key == "--web-dir")
            {
                require(!value.empty(), "--web-dir needs an existing private directory");
                result.status_web_directory = path(value);
                result.status_web = true;
            }
            else if (key == "--destination" && !command.empty())
            {
                require(!value.empty(), "invalid destination selector");
                result.action_destinations.push_back(path(value));
            }
            else if (key == "--save-plan") result.save_plan = path(value);
            else if (key == "--from-plan" || key == "-F") result.from_plan = path(value);
            else if (key == "--farm-adapter") { result.farm_adapter = value; result.farm_adapter_set = true; }
            else if (key == "--farm-adapter-timeout-ms")
            { result.farm_adapter_timeout_ms = number(value.c_str(), argv[i - 1]); result.farm_adapter_timeout_set = true; }
            else if (key == "--replot-objective")
            {
                require(result.replot, key + " belongs in a fresh --replot job");
                require(value == "balanced" || value == "continuity" || value == "fastest" || value == "efficient",
                    "--replot-objective requires balanced, continuity, fastest or efficient");
                result.replot_objective = value;
            }
            else if (replot_delete_ahead_option(key))
            {
                require(result.replot, key + " belongs in a fresh --replot job");
                result.replot_delete_ahead_bytes = replot_delete_ahead_limit(key, value);
            }
            else if (key == "--save-profile") result.save_profile = path(value);
            else if (key == "--resource-setting")
            {
                require(!value.empty() && value.size() <= 4096, "invalid resource setting");
                result.farming_resource_settings.push_back(value);
            }
            else if (key == "--timeout-ms")
            { result.status_timeout_ms = number(value.c_str(), argv[i - 1]); status_timeout_set = true; }
            else if (key == "--calibration-samples") result.calibration_samples = number(value.c_str(), argv[i - 1]);
            else if (key == "--replot-proof-cpus") result.replot_proof_cpus = number(value.c_str(), argv[i - 1]);
            else if (key == "--replot-proof-solves") result.replot_proof_solves = number(value.c_str(), argv[i - 1]);
            else if (key == "--calibration-timeout-ms") result.calibration_timeout_ms = number(value.c_str(), argv[i - 1]);
            else if (key == "--calibration-memory-bytes") result.calibration_memory_bytes = number(value.c_str(), argv[i - 1]);
            else if (key == "--harvester")
            {
                require(!value.empty(), "--harvester requires local, off, or a profile file");
                result.farming_detect_local = value == "local";
                result.farming_observation_off = value == "off";
                result.farming_profile_path = result.farming_detect_local || result.farming_observation_off ? fs::path{} : path(value);
                result.farming_profile_set = !result.farming_observation_off;
            }
            else if (key == "--harvester-log")
            {
                require((command == "fill" || command == "plan") && !value.empty() && i + 1 < argc && *argv[i + 1],
                    "--harvester-log requires a fill destination and a forwarded log file");
                auto const& binding = result.harvester_logs.emplace_back(path(value), path(argv[++i]));
                group_grow::farm::inventory_detail::bounded_text(group_grow::file_io::path_text(binding.first));
                group_grow::farm::inventory_detail::bounded_text(group_grow::file_io::path_text(binding.second));
            }
            else if (key == "--chia-root")
            {
                require(!value.empty(), "--chia-root requires a directory");
                result.chia_root = group_grow::profile_detail::chia_root(group_grow::file_io::native_path(value));
                result.chia_root_set = true;
            }
            else if (key == "--chia-executable")
            {
                require(!value.empty(), "--chia-executable requires a file");
                // Pin the selected installation just as PATH discovery does. A
                // saved migration subsequently reopens that exact reader.
                result.chia_executable = group_grow::file_io::resolved_path(path(value));
                result.chia_executable_set = true;
            }
            else if (key == "--relocate")
            {
                require(i + 1 < argc, "--relocate requires OLD and NEW paths");
                result.relocations.emplace_back(path(value), path(argv[++i]));
            }
            else if (key == "--paths-from" || key == "--paths0-from")
            {
                std::ifstream file;
                if (value != "-") file.open(path(value), std::ios::binary);
                require(value == "-" || file.is_open(), "cannot open destination list: " + value);
                auto& input = value == "-" ? std::cin : file;
                bool const nul = key == "--paths0-from";
                if (!list_budget) list_budget = group_grow::profile_detail::available_memory();
                size_t count = 0;
                std::string line;
                auto take = [&]
                {
                    if (!nul && !line.empty() && line.back() == '\r') line.pop_back();
                    if (line.empty()) return;
                    require(line.find('\0') == line.npos, "NUL in a line-delimited destination list; use --paths0-from");
                    destination(line, false); ++count; line.clear();
                };
                for (char c; input.get(c);)
                {
                    if (c == (nul ? '\0' : '\n')) take();
                    else
                    {
                        require(line.size() < (*list_budget - listed_bytes) / 4, "destination list exceeds --max-host-ram");
                        line.push_back(c);
                    }
                }
                require(input.eof() && !input.bad(), "cannot read destination list: " + value);
                take();
                require(count, "destination list is empty: " + value);
            }
            else if (key == "--discover-drives" || key == "--mounts-under")
            {
                require(!value.empty(), "invalid mount discovery root");
                result.mounts_under.push_back(path(value));
            }
            else if ((key == "--compute" || key.starts_with("--pool-") || key.starts_with("--offer-")) && set_group_compute_setting(result, key, value)) {}
            else if (key == "--memo") result.memo = value;
            else if (key == "--farmer-pk" || key == "-f") result.farmer = value;
            else if (key == "--pool-pk" || key == "-p") result.pool_pk = value;
            else if (key == "--pool-ph") result.pool_ph = pool_puzzle_hash_hex(value);
            else if (key == "--pool-contract-address" || key == "-c") result.pool_address = value;
            else if (key == "--seed" || key == "-S") result.seed = value;
            else if (key == "--fixture-inputs") result.fixtures = fs::path(reinterpret_cast<char8_t const*>(value.c_str()));
            else if (key == "--temp-dir" || key == "-t")
            {
                result.temporary.push_back(path(value));
            }
            else if (key == "--temp-capacity-bytes")
            {
                result.temporary_capacity = number(value.c_str(), argv[i - 1]);
                require(result.temporary_capacity > 0, "--temp-capacity-bytes must be positive");
            }
            else if (key == "--scratch-write-limit")
            {
                uint64_t bytes = 0;
                bool daily = false;
                require(pos2gpu::parse_scratch_write_limit(value, bytes, daily),
                    "--scratch-write-limit requires a size such as 2TiB for this run, 2TiB/day for a rolling 24 hours or unlimited");
                result.scratch_unlimited = value == "unlimited";
                result.scratch_writes = result.scratch_unlimited ? nullptr : std::make_shared<group_grow::ScratchWriteBudget>(bytes, daily);
            }
            else if (key == "--destination-temp") { result.destination_temp = value; result.destination_temp_set = true; }
            else if (key == "--destination" && command.empty())
            {
                result.destinations.push_back(path(value));
            }
            else if (key == "--k" || key == "-k") { result.k = number(value.c_str(), argv[i - 1]); result.k_set = true; }
            else if (key == "--strength" || key == "-s") { result.strength = number(value.c_str(), argv[i - 1]); result.strength_set = true; }
            else if (key == "--collection" || key == "-g") { result.collection = number(value.c_str(), argv[i - 1]); result.collection_set = true; }
            else if (key == "--capacity-bytes")
            {
                result.capacity = number(value.c_str(), argv[i - 1]);
                result.capacity_set = true;
                require(result.capacity > 0, "--capacity-bytes must be positive");
            }
            else if (key == "--leave-free" || key == "--headroom-bytes") { result.headroom = number(value.c_str(), argv[i - 1]); result.headroom_set = true; }
            else if (key == "--max-host-ram" || key == "-M")
            { result.max_ram = result.max_ram_limit = number(value.c_str(), argv[i - 1]); result.max_ram_set = true; }
            else if (key == "--window-bytes") { result.window = number(value.c_str(), argv[i - 1]); result.window_set = true; }
            else if (key == "--workers" || key == "-j")
            { result.workers = number(value.c_str(), argv[i - 1]); result.workers_set = true; }
            else if (key == "--batch-members") result.batch = number(value.c_str(), argv[i - 1]);
            else if (key == "--max-members") result.max_members = number(value.c_str(), argv[i - 1]);
            else if (key == "--group-members")
            {
                result.group_members_set = true;
                result.group_auto = value == "auto";
                result.group_members = 0;
                if (!result.group_auto)
                {
                    result.group_members = number(value.c_str(), argv[i - 1]);
                    require(result.group_members > 0, "--group-members must be positive");
                }
            }
            else if (key == "--farming-reader") result.farming_reader = value;
            else if (key == "--farming-objective") result.farming_objective = value;
            else if (key == "--farming-standby-seconds") result.farming_standby_seconds = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-wake-ms") result.farming_wake_ms = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-cpu-work-weight") result.farming_cpu_work_weight = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-io-work-weight") result.farming_io_work_weight = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-max-eligible-groups") result.farming_max_eligible_groups = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-lookup-workers") result.farming_lookup_workers = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-memory-bytes") result.farming_memory = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-cores") result.farming_cores = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-index-cache-bytes") result.farming_index_cache = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-filter-bits") result.farming_filter_bits = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-future-filter-bits") result.farming_future_filter_bits = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-chain-us-per-member") result.farming_chain_us = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-index-ns-per-entry") result.farming_index_ns = number(value.c_str(), argv[i - 1]);
            else if (key == "--farming-deadline-ms") result.farming_deadline_ms = number(value.c_str(), argv[i - 1]);
            else if (key == "--max-groups") { result.max_groups = number(value.c_str(), argv[i - 1]); result.max_groups_set = true; }
            else if (key == "--max-total-members") { result.max_total_members = number(value.c_str(), argv[i - 1]); result.max_total_members_set = true; }
            else if (key == "--checkpoint-bytes")
            {
                result.checkpoint_set = value != "auto";
                result.checkpoint_bytes = result.checkpoint_set ? number(value.c_str(), argv[i - 1]) :
                    pos2gpu::GroupOptions::default_checkpoint_bytes;
            }
            else if (key == "--backend")
            {
                result.backend = value; result.backend_set = true;
                if (!result.devices.empty()) { result.device_set = false; result.devices.clear(); result.device_pci.clear(); }
            }
            else if (key == "--device")
            {
                result.devices.clear(); result.device_pci.clear(); result.device_set = true;
                if (value.starts_with("pci:"))
                {
                    result.device_pci = pci_identity(std::string_view(value).substr(4));
                    require(!result.device_pci.empty(), "--device expects an index or pci:DOMAIN:BUS:DEVICE.FUNCTION");
                }
                else result.device = number(value.c_str(), argv[i - 1]);
            }
            else if (key == "--devices" || key == "-d")
            {
                BatchOptions selection;
                require(parse_devices_arg(value, selection), "invalid --devices selection");
                result.devices = value; result.device_pci.clear();
                result.device_set = true;
            }
            else if (key == "--tier") result.tier = value;
            else if (key == "--member-storage") result.member_storage = value;
            else if (key == "--construction") result.construction = value;
            else if (key == "--io-overlap")
            {
                require(value == "on" || value == "off", "--io-overlap requires on or off");
                result.io_overlap = value == "on";
            }
            else if (key == "--generation-overlap")
            {
                require(value == "auto" || value == "on" || value == "off",
                        "--generation-overlap requires auto, on or off");
                result.generation_overlap = value != "off";
                result.generation_overlap_auto = value == "auto";
            }
            else if (key == "--cache-release")
            {
                require(value == "on" || value == "off", "--cache-release requires on or off");
                result.cache_release = value == "on";
            }
            else throw std::runtime_error("unknown option " + key);
        }
        else
        {
            destination(key);
        }
    }
    if (!result.max_ram_set)
    {
        result.max_ram = group_grow::profile_detail::available_memory();
        require(result.max_ram >= 16 * mib,
            "cannot determine an available RAM budget; retry when memory is available or set --max-host-ram");
    }
    bool const farm_command = command == "fill" || command == "plan";
    // Only an ordinary positional file can select a saved plan. Resolve the
    // shorthand before validating its selectors, just like --from-plan.
    if (farm_command && !scope.status && !scope.inspection() && !result.target.empty() && fs::is_regular_file(result.target))
    {
        require(result.from_plan.empty() && result.destinations.empty(),
            "supply a saved plan on its own, without destination directories");
        require(!result.directory_only && !result.positional_destination_indices.empty(),
            "expected a destination directory: " + group_grow::file_io::path_text(result.target) +
            ". To use a saved plan, pass --from-plan FILE");
        result.from_plan = std::move(result.target); result.target.clear();
    }
    if (result.plan_only && !result.repair_only && result.save_plan.empty() && !defaults.save_plan.empty() &&
        (result.from_plan.empty() || result.replot_revalidate))
        result.save_plan = path(defaults.save_plan);
    if (result.repair_only)
    {
        require(farm_command && (!result.resume_set || result.resume) && !result.replot &&
            !result.replot_revalidate && !result.inventory && !result.metadata_only && !result.assess_jobs &&
            !result.calibrate && !result.upgrade_job && result.farming_alternative.empty() && !result.update &&
            !result.extend && !result.cancel_update && result.relocations.empty() && result.from_plan.empty() &&
            result.save_plan.empty() && result.save_profile.empty(),
            "--repair-only requires plan or fill with a saved job directory or --manifest. Run updates and replotting separately");
        result.resume = result.resume_set = true;
    }
    require(!result.directory_only || farm_command, "--directory-only applies to plan or fill destinations");
    bool const open_dashboard = result.tui == DashboardStart::open;
    require(!open_dashboard || result.replot_status || command == "plan" || command == "fill" || command == "grow" || command == "plot",
        "--tui is available for planning, plotting or status");
    require(!result.progress_json || (!open_dashboard && !result.status_web && progress < 0),
        "use --progress-json separately from --progress, --no-progress, --web and --tui");
    require(!open_dashboard || progress != 0, "choose --tui or --no-progress");
    require((!result.status_watch && !result.status_inspect) || result.replot_status, "--watch and --inspect require status");
    require(!result.status_web || result.replot_status, "--web requires status");
    require(!result.status_web || (!open_dashboard && !result.json), "Use --web, --tui or --json separately for status");
    require(!result.status_live || result.replot_status, "--live requires status");
    require(!status_timeout_set || (result.replot_status && result.status_live), "--timeout-ms requires status --live");
    require(result.status_timeout_ms >= 100 && result.status_timeout_ms <= 3600000, "status timeout must be in 100..3600000 ms");
    require(result.farming_resource_settings.empty() || (farm_command && (result.inventory || result.replot) &&
        result.from_plan.empty() && !result.replot_status && !result.metadata_only && !result.assess_jobs && !result.calibrate),
        "--resource-setting requires plan --inventory or a fresh --replot job");
    require(result.action_destinations.empty() || action, "--destination requires pause, drain, resume or retire");
    require(!result.policy_only || action, "--policy-only requires pause, drain, resume or retire");
    bool const guided = !result.farming_alternative.empty() || result.upgrade_job;
    require(!guided || (command == "plan" && result.from_plan.empty() && !result.replot_status && !result.metadata_only &&
        !result.assess_jobs && !result.inventory && !result.calibrate && !result.replot && !result.replot_revalidate &&
        !result.policy_only && !result.update && !result.extend && !result.cancel_update && result.relocations.empty() &&
        (!result.target.empty() || !result.manifest.empty() || !result.mounts_under.empty())),
        "--alternative and --upgrade-job require an ordinary plan with destinations or --manifest");
    require(!result.upgrade_job || result.farming_alternative.empty(), "--alternative and --upgrade-job are mutually exclusive");
    if (!result.farming_alternative.empty()) farming_alternative_names(result.farming_alternative);
    require(result.mounts_under.empty() || (farm_command && result.from_plan.empty() && !result.inventory &&
        !result.metadata_only && !result.assess_jobs && !result.calibrate && !result.replot_status),
        "--discover-drives selects plan or fill destinations; omit saved previews and inspection modes");
    bool const farm_selection = farm_command && !result.metadata_only && !result.assess_jobs &&
        !result.calibrate && !result.replot_status;
    require((!result.discover_farm && result.farm_configs.empty()) ||
        (farm_selection && result.from_plan.empty() && result.manifest.empty() &&
            !result.extend && !result.update && !result.resume),
        "--discover-farm and --farm-config require a new plan or fill job");
    require(result.excluded_destinations.empty() || farm_selection || command == "resume" || command == "retire",
        "--exclude-destination requires plan, fill, resume or retire");
    if (command == "resume")
    {
        result.replot_disabled = defaults.replot_disabled;
        for (auto const& [key, value] : defaults.resume_checks)
        {
            if (key == "--replot-objective") result.replot_objective = value;
            else require(replot_check(key, value), "unknown migration constraint " + key);
        }
        if (result.replot_objective == "continuity") result.replot_delete_ahead_bytes = 0;
    }
    require(!result.replot_confirmation || *result.replot_confirmation == "directory" || *result.replot_confirmation == "file",
        "--replot-confirmation requires directory or file");
    require(!result.replot_verification || *result.replot_verification == "structural" || *result.replot_verification == "sampled" ||
        *result.replot_verification == "strict", "--replot-verification requires structural, sampled or strict");
    require(!(result.replot_proof_first_groups || result.replot_proof_every_groups) || result.replot_verification == "sampled",
        "migration proof group schedules require --replot-verification sampled");
    require(result.replot_verification != "sampled" || result.replot_proof_first_groups.value_or(1) || result.replot_proof_every_groups.value_or(0),
        "sampled migration verification requires a nonzero first or periodic group count");
    if (result.replot_status || action)
    {
        require(result.compute_mode == "auto" || result.compute_mode == "off", "--compute requires auto or off");
        require(result.farm_adapter == "chia" || result.farm_adapter == "gigahorse" || result.farm_adapter == "drchia",
            "--farm-adapter requires chia, gigahorse or drchia");
        require(result.destinations.empty() && (result.target.empty() || (result.from_plan.empty() && result.manifest.empty())) &&
            (result.from_plan.empty() || result.manifest.empty()), action ? "farm control requires one job selector" :
                "farm status requires one destination or saved plan");
        if (!result.target.empty() && fs::is_regular_file(result.target))
        {
            auto const magic = group_grow::farm::inventory_detail::saved_plan_header(result.target);
            if (magic.starts_with("ordinary-group-farming-v")) result.manifest = std::move(result.target);
            else result.from_plan = std::move(result.target);
            result.target.clear();
        }
        require(result.expected_scope.empty() || action, "--if-scope requires a control command");
        if (action && !result.from_plan.empty())
        {
            require(group_grow::farm::inventory_detail::is_replot_review(result.from_plan),
                "A plan preview cannot control a job. Select an existing job destination or its manifest.");
            require(command != "retire",
                "A reviewed replot keeps its original drives. Use pause with --destination DIR to stop work on a drive.");
        }
        require(result.max_ram >= 16 * mib, "--max-host-ram must be at least 16 MiB (16777216 bytes)");
        require(!result.quiet || !result.verbose, "--quiet and --verbose are mutually exclusive");
        result.plan_only = result.replot_status;
        result.resume = result.directory_farm = true; return result;
    }
    require(result.farm_adapter == "chia" || result.farm_adapter == "gigahorse" || result.farm_adapter == "drchia",
        "--farm-adapter requires chia, gigahorse or drchia");
    require(result.farm_adapter_timeout_ms && result.farm_adapter_timeout_ms <= 3600000,
        "--farm-adapter-timeout-ms must be in 1..3600000");
    if (result.inventory)
    {
        require(command == "plan" && !result.replot && (!result.target.empty() || result.discover_farm || !result.farm_configs.empty()),
            "plan --inventory requires farm roots or --discover-farm");
        require(result.max_ram >= 16 * mib, "--max-host-ram must be at least 16 MiB (16777216 bytes)");
        require(!result.quiet || !result.verbose, "--quiet and --verbose are mutually exclusive");
        result.directory_farm = true;
        return result;
    }
    if (result.replot_objective == "continuity")
    {
        require(!result.replot_delete_ahead_bytes.value_or(0),
            "continuity keeps old plots until replacement. Use --replot-delete-ahead off or choose a different --replot-objective");
        result.replot_delete_ahead_bytes = 0;
    }
    bool const needs_job = result.extend || result.update || result.cancel_update || !result.relocations.empty();
    require(!needs_job || !result.resume_set || result.resume,
        "--no-resume conflicts with --extend, --update, --cancel-update and --relocate. Omit --no-resume to work on the saved job");
    if (needs_job) result.resume = true;
    require(!result.replot || (farm_command &&
        result.from_plan.empty() && result.manifest.empty() && !result.resume && !result.allow_missing),
        "--replot requires plan or fill without an existing job selector");
    if (result.metadata_only || result.assess_jobs || result.calibrate)
    {
        if (result.assess_jobs || result.calibrate)
        {
            require(!result.target.empty(), "supply the saved PLAN files or calibration plot files explicitly");
            auto& inputs = result.assess_jobs ? result.assessment_plans : result.calibration_plots;
            inputs.reserve(result.destinations.size() + 1);
            inputs.push_back(std::move(result.target)); result.target.clear();
            for (auto& path : result.destinations) inputs.push_back(std::move(path));
            result.destinations.clear();
        }
        else if (!result.target.empty())
        {
            require(result.from_plan.empty() && result.manifest.empty() && result.destinations.empty(),
                "--metadata-only requires one saved PLAN or --manifest FILE");
            result.from_plan = std::move(result.target); result.target.clear();
        }
        require(result.assess_jobs || result.calibrate || (result.from_plan.empty() != result.manifest.empty()),
            "--metadata-only requires one saved PLAN or --manifest FILE");
        require(!result.quiet || !result.verbose, "--quiet and --verbose are mutually exclusive");
        require(result.max_ram >= 16 * mib, "--max-host-ram must be at least 16 MiB (16777216 bytes)");
        result.directory_farm = true;
        if (result.calibrate)
        {
            require(!result.replot_structure_worker || (result.replot_proof_cpus == 1 && result.calibration_samples == 1),
                "structural worker requires one CPU and one structural inspection");
            require(result.calibration_plots.size() <= 64 && result.calibration_samples && result.calibration_samples <= 1024 &&
                result.calibration_timeout_ms && result.calibration_timeout_ms <= UINT_MAX && result.calibration_memory_bytes,
                "invalid calibration plot count, sample count, timeout or worker-memory limit");
            require(!result.calibration_worker || (result.calibration_plots.size() == 1 && result.json),
                "calibration worker requires exactly one explicit plot and --json");
            require(result.calibration_worker || result.json || !result.save_profile.empty(),
                "calibration requires --json or --save-profile FILE");
            require(result.farming_detect_local || (result.chia_root.empty() && result.chia_executable.empty()),
                "--chia-root and --chia-executable require --harvester local");
            if (!result.calibration_worker)
            { validate_harvester_options(result); load_harvester_profile(result); }
        }
        return result;
    }
    // The same saved review can be selected by directory or file. On replay
    // check_saved_replot_request compares these constraints before any work.
    bool const saved_migration = farm_command && !result.from_plan.empty() &&
        group_grow::farm::inventory_detail::is_replot_review(result.from_plan);
    bool const migration = result.replot || saved_migration;
    if ((saved_migration || (result.resume && result.from_plan.empty())) &&
        result.replot_inventory.empty() && !defaults.replay_inventory.empty())
        result.replot_inventory = path(defaults.replay_inventory);
    std::sort(result.harvester_logs.begin(), result.harvester_logs.end());
    result.harvester_logs.erase(std::unique(result.harvester_logs.begin(), result.harvester_logs.end()), result.harvester_logs.end());
    require(result.expected_scope.empty() || (!result.plan_only && !result.replot),
        "--if-scope requires a reviewed fill. Start a reviewed migration with --from-plan.");
    require(!result.cancel_update || (command == "fill" && !result.update && !result.extend && result.from_plan.empty() &&
        result.relocations.empty() && !result.plan_only && !result.allow_missing),
        "--cancel-update requires fill with one existing job, without another action");
    bool const has_destination = !result.target.empty() || !result.mounts_under.empty() || result.discover_farm ||
        !result.farm_configs.empty() || result.replot || (farm_command &&
        (result.plan_only || result.resume || !result.manifest.empty() || !result.from_plan.empty()));
    if (!has_destination && command == "fill")
        throw std::invalid_argument("Choose a destination with " + pos2gpu::shell_program() +
            " fill DIR. To list candidate drives without plotting, run " + pos2gpu::shell_program() + " plan");
    require(has_destination, "destination required");
    require((!result.extend && !result.update && !result.allow_missing && result.manifest.empty() && result.relocations.empty()) || farm_command,
        "saved farming job options require plan or fill");
    require(!result.allow_missing || (result.resume && !result.extend && !result.update && result.relocations.empty()),
        "--allow-missing requires --resume without --extend, --update or --relocate");
    require((result.save_plan.empty() && result.from_plan.empty()) || farm_command,
        "saved previews require plan or fill");
    require(result.save_plan.empty() || result.plan_only,
        "--save-plan requires plan or fill --plan-only");
    require(result.save_plan.empty() || result.from_plan.empty() || result.replot_revalidate,
        "--save-plan and --from-plan cannot be combined");
    require(!result.replot_revalidate || (command == "plan" && saved_migration && !result.save_plan.empty() &&
        !result.farming_profile_path.empty() && !result.farming_detect_local),
        "revalidation requires plan --from-plan MIGRATION --harvester UPDATED_PROFILE --save-plan NEW");
    require(result.from_plan.empty() || (result.target.empty() && result.destinations.empty() &&
        result.manifest.empty() && result.relocations.empty() && !result.resume && !result.extend && !result.update && !result.allow_missing),
        "--from-plan supplies the saved destinations and action; omit other job selectors");
    require(result.save_profile.empty() || (command == "plan" && result.plan_only &&
        (!result.replot || result.save_plan.empty()) && result.from_plan.empty() && result.manifest.empty() &&
        result.relocations.empty() && !result.resume && !result.extend && !result.update && !result.allow_missing),
        "export a harvester profile with plan --save-profile FILE, without an existing job; migration setup cannot also save a reviewed plan");
    require((!result.farming_detect_local && !result.farming_observation_off && result.farming_profile_path.empty() &&
        result.chia_root.empty() && result.chia_executable.empty()) || farm_command,
        "harvester profiles require plan or fill");
    require(result.batch > 0 && result.batch <= 65535 && result.max_members > 0 &&
                result.max_members <= 65535, "member caps must be in 1..65535");
    require(result.workers <= 1024, "plotting CPU budget exceeds 1024");
    require(result.group_members <= 65535 && result.max_groups && result.max_total_members,
            "rollover group membership must fit in 1..65535 and limits must be positive");
    if (!result.target.empty()) result.target = group_grow::file_io::normalized_absolute(result.target);
    for (auto& destination : result.destinations) destination = group_grow::file_io::normalized_absolute(destination);
    bool const farming_options = result.farming_reader || result.farming_objective || result.farming_cpu_work_weight ||
        result.farming_io_work_weight || result.farming_max_eligible_groups || result.farming_cores || result.farming_lookup_workers ||
        result.farming_memory || result.farming_index_cache || result.farming_filter_bits || result.farming_future_filter_bits ||
        result.farming_deadline_ms || result.farming_chain_us || result.farming_index_ns ||
        result.farming_standby_seconds || result.farming_wake_ms;
    bool const directory_target = fs::is_directory(result.target);
    if (command == "grow")
        require(!directory_target && group_grow::publication::exists(result.target), "grow requires an existing group file; use plot to create files");
    require(command.empty() || !result.quiet || !result.verbose, "--quiet and --verbose are mutually exclusive");
    // Match plot/batch: an explicit progress choice wins; otherwise use stderr
    // TTY detection, with quiet suppressing the automatic progress display.
    if (result.progress_json) result.progress = false;
    else if (open_dashboard || progress >= 0) result.progress = open_dashboard || progress != 0;
#ifdef _WIN32
    else result.progress = !result.quiet && ::_isatty(::_fileno(stderr)) != 0;
#else
    else result.progress = !result.quiet && ::isatty(::fileno(stderr)) != 0;
#endif
    if (result.tui == DashboardStart::on_request && (result.quiet || !result.progress || result.plan_only || result.replot_status))
        result.tui = DashboardStart::off;
    result.directory_farm = farm_command || (directory_target &&
        (!result.group_members || !result.destinations.empty() || result.plan_only || farming_options));
    if (!result.directory_farm && result.resume && directory_target)
    {
        group_grow::FarmingMetadataDirectory metadata(fs::weakly_canonical(result.target));
        result.directory_farm = fs::exists(metadata.path / "grow-farm.plan") || fs::exists(metadata.path / "grow-farm.plan.next");
    }
    require(!result.group_auto || result.directory_farm, "--group-members auto requires a directory target");
    require(!result.group_members || !result.group_auto, "choose one --group-members value");
    require(!(result.group_members || result.directory_farm) || (result.max_members == 65535 && !result.group && !result.memo &&
                result.fixtures.empty()),
            "--group-members uses key-derived identities and --max-total-members, not single-file options");
    require(result.group_members || result.directory_farm || (result.max_groups == UINT64_MAX &&
                result.max_total_members == UINT64_MAX), "rollover limits require --group-members");
    require(result.destinations.empty() || ((!result.group_members || result.directory_farm) && result.fixtures.empty() && !result.group && !result.memo),
            "multiple destinations require matching file or directory targets and key-derived identities");
    require(!result.plan_only || result.directory_farm, "--plan-only requires a directory target");
    require(!farming_options || result.directory_farm, "farming profile options require automatic directory planning");
    validate_harvester_options(result);
    require(result.backend == "cpu" || result.backend == "gpu" || result.backend == "auto",
            "--backend requires cpu, gpu or auto");
    require(group_grow::valid_gpu_tier(result.tier), "--tier expects " + pos2gpu::gpu_tier_help());
    require(result.device <= INT_MAX, "--device must be between 0 and 2147483647");
    require(result.checkpoint_bytes > 0, "--checkpoint-bytes must be greater than zero bytes");
    require(result.member_storage == "raw" || result.member_storage == "compact",
            "--member-storage requires raw or compact");
    require(result.construction == "auto" || result.construction == "incremental" ||
            result.construction == "staged" || result.construction == "merged" || result.construction == "external",
            "--construction requires auto, incremental, staged, merged or external");
    if (!result.destination_temp_set) result.destination_temp = result.destination_temp_for(!result.temporary.empty());
    require(!result.scratch_writes || result.scratch_writes->limit || result.construction != "external",
        "--construction external requires a positive scratch write allowance. Use --construction auto or incremental for a zero allowance");
    require(result.destination_temp == "off" || result.destination_temp == "on" ||
        result.destination_temp == "ssd" || result.destination_temp == "hdd",
        "--destination-temp requires off, on, ssd or hdd");
    // A saved farm can still have checkpoint scratch to cap when the user
    // turns off all new scratch. Resolve the job in farming_arguments first.
    if (!result.directory_farm || migration || result.inventory) result.check_fresh_scratch_limit();
    require(result.directory_farm || result.construction != "external" || result.resume || !result.temporary.empty() || result.destination_temp != "off",
            "fresh external construction requires --temp-dir PATH or --destination-temp on");
    require(result.fixtures.empty() || result.backend != "gpu", "fixtures cannot use a GPU producer");
    require(result.window > 0, "--window-bytes must be greater than zero bytes");
    require(result.max_ram >= 16 * mib, "--max-host-ram must be at least 16 MiB (16777216 bytes)");
    pos2gpu::validate_plot_parameters(result.k.value_or(pos2gpu::plot_format::farming_k),
        result.strength.value_or(pos2gpu::plot_format::min_strength));
    require(!result.collection || *result.collection <= 255, "invalid collection number");
    // Cancelling a policy request does not start plotting or need a device.
    if (result.cancel_update) return result;
    // A destination can select either an ordinary fill or its private migration
    // review. The latter can also hand a completed job back to ordinary fill.
    result.deferred_reader_selection = farm_command && !result.replot && result.from_plan.empty() && result.manifest.empty() &&
        (directory_target || result.resume || !result.destinations.empty() || !result.mounts_under.empty() ||
            result.discover_farm || !result.farm_configs.empty()) &&
        (result.farm_adapter_set || result.farm_adapter_timeout_set || result.chia_root_set || result.chia_executable_set ||
            result.farming_profile_set || !result.harvester_logs.empty() || result.replot_confirmation || result.replot_verification ||
            !result.replot_source_roots.empty() || !result.replot_exclude_roots.empty() ||
            result.replot_max_source_files || result.replot_max_source_bytes);
    if (!result.deferred_reader_selection) configure_group_reader_options(result, migration);
    if (result.directory_farm && !farm_command)
    {
        result.target = fs::canonical(result.target);
        for (auto& destination : result.destinations) destination = fs::canonical(destination);
    }
    return result;
}
