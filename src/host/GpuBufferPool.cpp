// GpuBufferPool.cu — queries per-phase scratch sizes once and allocates
// worst-case-sized persistent buffers. Slice 13 migrated the device and
// pinned-host allocations from the cudaMalloc / cudaMallocHost family to
// sycl::malloc_device / sycl::malloc_host on the shared SYCL queue;
// cudaMemGetInfo is left as-is because it's a context-level query that
// works regardless of which runtime is doing the allocations (SYCL +
// CUDA host code share the same primary CUDA context).

#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/GpuCleanup.hpp"
#include "host/HostMemory.hpp"

#ifndef _WIN32
#include <dlfcn.h>   // runtime lookup of hipMemGetInfo on AMD — see device_memory_probe
#else
#include <windows.h>  // GlobalMemoryStatusEx — see host_memory_probe
#endif
#if __has_include(<level_zero/zes_api.h>)
#include <level_zero/zes_api.h>
#endif
#include "gpu/SyclDeviceList.hpp"
#include "gpu/Sort.cuh"
#include "gpu/SyclBackend.hpp"
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
#include "gpu/MetalMemory.hpp"
#endif
#include "host/PoolSizing.hpp"
#include "host/ResidentSizing.hpp"
#include "host/VramBudget.hpp"
#include "host/VramProbe.hpp"  // validate_sysman_reading — Level Zero probe sanity

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <cstdint>
#include <map>      // probe_target_for cache
#include <mutex>    // ditto — the VRAM watchdog polls it from its own thread
#include <vector>   // Level Zero Sysman handle lists
#include <stdexcept>
#include <string>
#include <thread>

namespace pos2gpu {

// Include exact bytes so a small request remains visible alongside MiB.
std::string fmt_alloc_bytes(size_t bytes)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%zu bytes (%.2f MiB)",
                  bytes, double(bytes) / (1024.0 * 1024.0));
    return std::string(buf);
}

DeviceMemInfo observed_device_memory()
{
    // Initialize the SYCL context before sampling its allocatable headroom.
    (void)sycl_backend::queue();
    DeviceMemInfo memory;
    if (!device_memory_probe(sycl_backend::current_device_id(), memory.free_bytes, memory.total_bytes))
        throw InsufficientVramError("Cannot query free device memory; refusing an unverified VRAM budget");
    memory.free_bytes = std::min(memory.free_bytes, memory.total_bytes);
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
    if (sycl_backend::queue().get_device().get_backend() == sycl::backend::metal) {
        auto const host = group_grow::profile_detail::memory_bound();
        if (!host.observed) throw InsufficientHostMemoryError("Cannot measure available unified RAM for Metal");
        auto const usable = host.available - std::min<uint64_t>(host.available, host_memory_reserve());
        memory.shared_bytes = std::min<uint64_t>(memory.free_bytes, usable);
    }
#endif
    return memory;
}

namespace {

std::shared_ptr<SysmanPoolRelease> sysman_pool_release_for(int device);

InsufficientVramError pool_allocation_error(size_t bytes, char const* what)
{
    InsufficientVramError error(
        std::string("sycl::malloc_device(") + what + ", " + fmt_alloc_bytes(bytes) + ") failed (out of device memory)" +
        (is_cpu_device(sycl_backend::current_device_id())
            ? ". The SYCL CPU worker allocates its device buffers in host RAM. Check available host memory."
            : ". Likely transient OOM — check for other GPU consumers, or set "
              "--max-vram lower if VRAM is shared with a display/compositor."));
    error.required_bytes = bytes;
    error.from_allocation = true;
    return error;
}

} // namespace

GpuBufferPool::Sizing GpuBufferPool::sizing(int k, bool testnet, int strength)
{
    if (testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    validate_plot_parameters(k, strength);
    sycl::queue& q = sycl_backend::queue();
    Sizing result;
    int const num_section_bits = (k < 28) ? 2 : (k - 26);
    result.total_xs = 1ULL << k;
    result.cap      = max_pairs_per_section(k, num_section_bits) * (1ULL << num_section_bits);

    // The entire pool has three radix columns and two pairs of metadata columns.
    result.storage_bytes = size_t(result.cap) * 3 * sizeof(uint32_t);
    result.pair_a_bytes = result.pair_b_bytes = size_t(result.cap) * sizeof(uint64_t);

    // Query the actual sort lengths; backends can change algorithms with size.
    size_t s_xs = 0;
    launch_sort_pairs_u32_u32(nullptr, s_xs, nullptr, nullptr, nullptr, nullptr,
                              result.total_xs, 0, k, q);
    size_t s_pairs = 0;
    launch_sort_pairs_u32_u32(
        nullptr, s_pairs,
        static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
        static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
        result.cap, 0, k, q);
    size_t s_keys = 0;
    launch_sort_keys_u64(
        nullptr, s_keys,
        static_cast<uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
        result.cap, 0, 2 * k, q);
    result.sort_scratch_bytes = std::max({s_xs, s_pairs, s_keys});

    // All seven columns are live during T2. A small-scratch radix backend
    // must still cover the match index that previously borrowed two columns.
    int const bucket_bits = num_section_bits + strength;
    uint64_t const buckets = uint64_t{1} << bucket_bits;
    if (match_index_bytes(buckets, 0) > result.sort_scratch_bytes) {
        int const bits = pooled_match_index_bits(k - bucket_bits, buckets, result.pair_b_bytes);
        result.sort_scratch_bytes = match_index_bytes(buckets, bits);
    }

    result.pinned_bytes = result.cap * sizeof(uint64_t);

    return result;
}

resident::Plan streaming_plan(int k, StreamingTier tier, int strength, uint64_t available,
                              resident::Preference preference, uint64_t required_saving)
{
    auto const wide = streaming_tier_peak_bytes(k, tier, strength);
    auto const margin = vram_safety_margin();
    using resident::Preference;
    if (k != 28) return {wide};
    auto const device = sycl_backend::queue().get_device();
    if (!supports_indexed_match_sort(device)) return {wide};
    if (preference == Preference::Automatic) {
        auto const backend = device.get_backend();
        bool const prefer = tier != StreamingTier::Plain &&
            (backend == sycl::backend::cuda || backend == sycl::backend::hip);
        preference = prefer ? Preference::Packed : Preference::Regular;
    }
    if (preference == Preference::Regular && vram_fits(available, wide, margin)) return {wide};
    auto const sort = resident::whole_table(tier) ? GpuBufferPool::sizing(k, false, strength).sort_scratch_bytes : 0;
    bool const stage_runs = device.get_backend() == sycl::backend::level_zero &&
        !device.get_info<sycl::info::device::host_unified_memory>();
    return resident::plan(k, tier, strength, wide, available, margin, sort, true, preference,
                          required_saving, stage_runs);
}

GpuBufferPool::Sizing GpuBufferPool::sizing_for_budget(int k, bool testnet, int strength, uint64_t available)
{
    auto result = sizing(k, testnet, strength);
    if (k == 28 && !vram_fits(available, result.device_bytes(), vram_safety_margin()) &&
        supports_indexed_match_sort(sycl_backend::queue().get_device()))
        size_resident_pool(result, strength);
    return result;
}

GpuBufferPool::GpuBufferPool(int k_, int strength_, bool testnet_, uint64_t max_device_bytes)
    : k(k_), strength(strength_), testnet(testnet_)
{
    validate_plot_parameters(k, strength);
    if (testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    sycl::queue& q = sycl_backend::queue();
    auto const sizes = sizing(k, testnet, strength);

    total_xs = sizes.total_xs;
    cap = sizes.cap;
    storage_bytes = sizes.storage_bytes;
    pair_a_bytes = sizes.pair_a_bytes;
    pair_b_bytes = sizes.pair_b_bytes;
    sort_scratch_bytes = sizes.sort_scratch_bytes;
    pinned_bytes = sizes.pinned_bytes;
    // Check VRAM before attempting allocation so we can give a useful
    // diagnostic instead of a generic allocation failure. The margin covers
    // GPU driver/context state, sort scratch, AES T-tables, and other small
    // runtime allocations.
    //
    // Uses observed_device_memory(), which on the NVIDIA path asks the driver via
    // cudaMemGetInfo. This gate used to approximate free_b == total_b ("SYCL
    // has no portable free-memory query"), which meant it compared the pool's
    // size against the card's *total* VRAM and ignored the CUDA context, the
    // display server, and every other process on the device — so it waved cards
    // into the pool path that could not hold it. It also meant
    // --max-vram, the knob for rehearsing a smaller card, had no
    // effect here at all.
    {
        size_t required_device =
            storage_bytes + pair_a_bytes + pair_b_bytes + sort_scratch_bytes + sizeof(uint64_t);
        // Shares vram_safety_margin() with the streaming picker; the two used to
        // disagree (256 here, 128 there) for no reason anyone recorded.
        //
        // The margin is NOT an allowance for the CUDA context: free_bytes comes
        // from cudaMemGetInfo, and observed_device_memory() builds the SYCL queue
        // before calling it, so the ~390 MiB context is already deducted. Nor is
        // it an allowance for unmodelled allocations — required_device is the
        // whole footprint, and the driver agrees to within 8 MiB. It is headroom
        // against *other tenants* on the card taking VRAM after this gate has
        // waved us through. See vram_safety_margin() for how sizing it against
        // the wrong quantity got it set to 512 and cost every card 384 MiB.
        size_t const margin = vram_safety_margin();
        auto const mem = observed_device_memory();
        if (q.get_device().get_backend() == sycl::backend::level_zero) {
            sysman_release_ = sysman_pool_release_for(sycl_backend::current_device_id());
            free_before_pool_ = mem.free_bytes;
        }
        auto const cap = plot_runtime_options().max_vram;
        size_t const total_b = cap ? std::min<uint64_t>(mem.total_bytes, cap) : mem.total_bytes;
        size_t free_b = std::min(mem.free_bytes, total_b);
        if (max_device_bytes) free_b = std::min<uint64_t>(free_b, max_device_bytes);
        if (k == 28 && !vram_fits(free_b, required_device, margin) && supports_indexed_match_sort(q.get_device())) {
            size_resident_pool(*this, strength);
            required_device = storage_bytes + pair_a_bytes + pair_b_bytes + sort_scratch_bytes + sizeof(uint64_t);
        }
        if (!vram_fits(free_b, required_device, margin)) {
            auto const needed = vram_peak_with_margin(required_device, margin);
            std::string message = "SYCL pool for k=" + std::to_string(k) + " strength=" +
                std::to_string(strength) + " needs " + fmt_alloc_bytes(needed) + " including the VRAM margin. ";
            if (free_b < mem.free_bytes)
                message += "The plotting limit is " + fmt_alloc_bytes(free_b) + ". ";
            message += is_cpu_device(sycl_backend::current_device_id()) ? "Host memory reports " : "The runtime reports ";
            message += fmt_alloc_bytes(mem.free_bytes) + " available of " + fmt_alloc_bytes(mem.total_bytes);
            InsufficientVramError e(message);
            e.required_bytes = needed;
            e.free_bytes     = free_b;
            e.total_bytes    = total_b;
            throw e;
        }
    }

    if (pos2gpu::plot_runtime_options().gpu_trace) {
        DeviceMemInfo const dbg_mem = query_device_memory();
        std::fprintf(stderr,
            "[pool] k=%d strength=%d cap=%llu total_xs=%llu "
            "total=%.2fGB free=%.2fGB\n",
            k, strength, (unsigned long long)cap, (unsigned long long)total_xs,
            dbg_mem.total_bytes/1e9, dbg_mem.free_bytes/1e9);
        std::fprintf(stderr,
            "[pool] sizes: storage=%.2fGB pair_a=%.2fGB pair_b=%.2fGB "
            "sort_scratch=%.2fGB pinned=%.2fGB\n",
            storage_bytes/1e9, pair_a_bytes/1e9, pair_b_bytes/1e9,
            sort_scratch_bytes/1e9, pinned_bytes/1e9);
    }

    // Streaming can recover a refusal during construction. Attribute the
    // driver's queued malloc error before any sibling dispatches it.
    auto allocate = [&](size_t bytes, char const* what) {
        auto* ptr = sycl_backend::try_allocation(q, sycl::usm::alloc::device,
            [&] { return sycl_backend::allocate_device(bytes, q); });
        if (!ptr) throw pool_allocation_error(bytes, what);
        return ptr;
    };
    try {
        d_storage      = allocate(storage_bytes,      "d_storage");
        // Xs only uses storage and B. Allocate A for T1 and release it
        // after the member's output handoff while its writer drains.
        d_pair_b       = allocate(pair_b_bytes,       "d_pair_b");
        d_sort_scratch = allocate(sort_scratch_bytes, "d_sort_scratch");
        d_counter      = static_cast<uint64_t*>(allocate(sizeof(uint64_t), "d_counter"));
        // The output handoff pins each host slot on first use.
    } catch (...) {
        release_allocations(true);
        throw;
    }
}

void* GpuBufferPool::ensure_pair_a()
{
    std::lock_guard<std::mutex> lk(pair_a_mu_);
    if (d_pair_a) return d_pair_a;
    sycl::queue& q = sycl_backend::queue();
    d_pair_a = sycl_backend::try_allocation(q, sycl::usm::alloc::device,
        [&] { return sycl_backend::allocate_device(pair_a_bytes, q); });
    if (!d_pair_a) {
        // Xs was already submitted. Surface any execution fault before
        // reporting the device allocation refusal.
        sycl_backend::finish_queue(q);
        check_gpu_output();
        throw pool_allocation_error(pair_a_bytes, "d_pair_a");
    }
    return d_pair_a;
}

void GpuBufferPool::release_pair_a()
{
    std::lock_guard<std::mutex> lk(pair_a_mu_);
    if (!d_pair_a) return;
    auto* owned = std::exchange(d_pair_a, nullptr);
    checked_gpu_free(pair_a_bytes, &GpuCleanupCharges::device, [&] { sycl::free(owned, sycl_backend::queue()); });
}

uint64_t* GpuBufferPool::ensure_pinned(int idx, bool optional)
{
    if (idx < 0 || idx >= kNumPinnedBuffers) {
        throw std::runtime_error("GpuBufferPool::ensure_pinned: idx out of range");
    }
    std::lock_guard<std::mutex> lk(pinned_mu_[idx]);
    if (h_pinned_t3[idx]) return h_pinned_t3[idx];
    sycl::queue& q = sycl_backend::queue();
    auto allocate = [&] {
        host_pinned_reserve_check(pinned_bytes, "h_pinned_t3");
        return sycl::malloc_host(pinned_bytes, q);
    };
    void* ptr;
    if (optional) {
        ptr = sycl_backend::try_allocation(q, sycl::usm::alloc::host, allocate);
    } else {
        std::shared_lock allocation(sycl_backend::allocation_mutex());
        ptr = allocate();
    }
    if (!ptr) throw InsufficientHostMemoryError("sycl::malloc_host(h_pinned_t3, " +
        fmt_alloc_bytes(pinned_bytes) + ") failed (out of host pinned memory)");
    h_pinned_t3[idx] = static_cast<uint64_t*>(ptr);
    return h_pinned_t3[idx];
}

void GpuBufferPool::release_pinned(int idx)
{
    if (idx < 0 || idx >= kNumPinnedBuffers)
        throw std::runtime_error("GpuBufferPool::release_pinned: idx out of range");
    std::lock_guard<std::mutex> lk(pinned_mu_[idx]);
    if (!h_pinned_t3[idx]) return;
    sycl::queue& q = sycl_backend::queue();
    sycl_backend::finish_queue(q);
    auto* owned = std::exchange(h_pinned_t3[idx], nullptr);
    checked_gpu_free(pinned_bytes, &GpuCleanupCharges::host, [&] { sycl::free(owned, q); });
}

GpuBufferPool::~GpuBufferPool() { release_allocations(); }

void GpuBufferPool::release_allocations(bool partial) noexcept
{
    bool const released_storage = d_storage != nullptr;
    auto release = [&](auto*& pointer, uint64_t bytes, auto kind) {
        if (auto* owned = std::exchange(pointer, nullptr))
            release_gpu_memory("GPU buffer pool", bytes, kind, [&] { sycl::free(owned, sycl_backend::queue()); }, partial);
    };
    release(d_storage, storage_bytes, &GpuCleanupCharges::device);
    release(d_pair_a, pair_a_bytes, &GpuCleanupCharges::device);
    release(d_pair_b, pair_b_bytes, &GpuCleanupCharges::device);
    release(d_sort_scratch, sort_scratch_bytes, &GpuCleanupCharges::device);
    release(d_counter, sizeof(uint64_t), &GpuCleanupCharges::device);
    if (sysman_release_ && released_storage) sysman_release_->released(free_before_pool_);
    for (auto& pointer : h_pinned_t3) release(pointer, pinned_bytes, &GpuCleanupCharges::host);
}

#ifdef XCHPLOT2_HAVE_CUB
// Defined in DeviceMemCuda.cu. XCHPLOT2_HAVE_CUB is set exactly when the
// nvcc-compiled TUs (POS2_GPU_CUDA_SRC) are linked, which is the condition we
// need here: "is the CUDA runtime available to call".
bool cuda_query_device_memory(int device_ordinal,
                              std::size_t& free_bytes,
                              std::size_t& total_bytes);
#endif

#ifdef XCHPLOT2_WINDOWS_HIP_BUDGET
std::optional<size_t> windows_hip_worker_budget(HMODULE runtime, int ordinal, size_t hip_free, size_t hip_total, size_t resident);
#endif

// AMD free-VRAM probe. Resolved at runtime rather than linked, deliberately:
// asking CMake for HIP would add a build-time dependency and a libamdhip64 link
// to every build, including the NVIDIA ones that will never call this. On a
// ROCm build AdaptiveCpp has already loaded the HIP runtime into the process,
// so the symbol is simply there; on any other build the lookup fails once.
//
// Using free_bytes = total_bytes would size the picker against VRAM the
// driver, the display server and everything
// else on the card have already taken — an 8 GB card reports 8192 MB free,
// picks plain (needs 7802), actually has ~7400, and OOMs mid-plot. Same bug the
// NVIDIA path had.
namespace {

auto runtime_symbol(void* handle, char const* name)
{
#ifdef _WIN32
    return ::GetProcAddress(static_cast<HMODULE>(handle), name);
#else
    return ::dlsym(handle, name);
#endif
}

// Free VRAM on Level Zero (Intel), via Sysman.
//
// AdaptiveCpp 25.10 exposes no free-memory query. Its global_mem_size is the
// allocation cap, which cannot account for context, display, or other users'
// allocations. Admission therefore requires a valid driver reading.
//
// SYSMAN, not the core API, is the only place free memory lives.
// zeDeviceGetMemoryProperties reports physical size and nothing about usage.
// zesMemoryGetState is the one that carries `free`.
//
// zesInit() rather than ZES_ENABLE_SYSMAN=1: the env var must be set before the
// L0 driver initialises, and by the time anything here runs the SYCL runtime
// has long since done that. zesInit is a separate sysman init with no such
// ordering constraint. A loader too old to export it leaves the probe
// unavailable, so admission fails closed.
//
// Memory-module calls use the Sysman ABI below. Matching the selected
// adapter also requires the SDK's core and Sysman PCI declarations. Builds
// without them leave this probe unavailable instead of guessing an ordinal.
namespace {

using ZeResult          = int;                      // ZE_RESULT_SUCCESS == 0
using ZesDriverHandle   = void*;
using ZesDeviceHandle   = void*;
using ZesMemHandle      = void*;

// zes_mem_state_t, zes_api.h. stype must be ZES_STRUCTURE_TYPE_MEM_STATE.
struct ZesMemState {
    std::uint32_t stype;
    void const*   pNext;
    std::uint32_t health;
    std::uint64_t free;
    std::uint64_t size;     // deprecated upstream: "can no longer track the
                            // allocatable memory reliably" — treated as a hint
                            // only, never as the total.
};
constexpr std::uint32_t kZesStructureTypeMemState = 0x1e;

// --gpu-trace on traces exactly where the probe gives up. There are
// six places it can decline (no loader, no zesInit symbol, zesInit failure, no
// sysman drivers/devices, no memory modules, validation reject) and they are
// indistinguishable from the outside — the only outward sign is a missing
// "vram: peak" line. Diagnosing that by guesswork costs a round trip per guess.
inline bool zes_debug()
{
    bool const on = pos2gpu::plot_runtime_options().gpu_trace;
    return on;
}

#define ZDBG(...)                                                             \
    do {                                                                      \
        if (zes_debug()) {                                                    \
            std::fprintf(stderr, "[vram-probe] ");                            \
            std::fprintf(stderr, __VA_ARGS__);                                \
            std::fprintf(stderr, "\n");                                       \
        }                                                                     \
    } while (0)

struct ZesApi {
    void* handle = nullptr;
    ZeResult (*init)(std::uint32_t)                                        = nullptr;
    ZeResult (*driver_get)(std::uint32_t*, ZesDriverHandle*)               = nullptr;
    ZeResult (*device_get)(ZesDriverHandle, std::uint32_t*, ZesDeviceHandle*) = nullptr;
    ZeResult (*enum_memory)(ZesDeviceHandle, std::uint32_t*, ZesMemHandle*)   = nullptr;
    ZeResult (*mem_state)(ZesMemHandle, ZesMemState*)                      = nullptr;
    bool     ready = false;
};

ZesApi const& zes_api()
{
    static ZesApi const api = [] {
        ZesApi a;
#ifdef _WIN32
        // Driver, adapter and module handles below are process-lifetime caches.
        HMODULE loader{};
        ::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, L"ze_loader.dll", &loader);
        a.handle = loader;
#else
        // Try the already-loaded image first: the SYCL runtime has L0 open
        // before we get here, so this succeeds even where the bare soname is
        // not on the search path (containers, non-standard prefixes).
        if (void* self = dlopen(nullptr, RTLD_LAZY | RTLD_LOCAL)) {
            if (dlsym(self, "zesInit")) {
                a.handle = self;
                ZDBG("using already-loaded Level Zero (zesInit found in image)");
            } else {
                dlclose(self);
            }
        }
        for (char const* soname : {"libze_loader.so.1", "libze_loader.so"}) {
            if (a.handle) break;
            a.handle = dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
            ZDBG("dlopen(%s) -> %s", soname, a.handle ? "ok" : dlerror());
        }
#endif
        if (!a.handle) { ZDBG("no Level Zero loader — probe unavailable"); return a; }
        auto sym = [&](char const* n) { return runtime_symbol(a.handle, n); };
        a.init        = reinterpret_cast<decltype(a.init)>(sym("zesInit"));
        a.driver_get  = reinterpret_cast<decltype(a.driver_get)>(sym("zesDriverGet"));
        a.device_get  = reinterpret_cast<decltype(a.device_get)>(sym("zesDeviceGet"));
        a.enum_memory = reinterpret_cast<decltype(a.enum_memory)>(
                            sym("zesDeviceEnumMemoryModules"));
        a.mem_state   = reinterpret_cast<decltype(a.mem_state)>(sym("zesMemoryGetState"));
        if (!a.init || !a.driver_get || !a.device_get || !a.enum_memory || !a.mem_state) {
            ZDBG("missing symbols: zesInit=%d zesDriverGet=%d zesDeviceGet=%d "
                 "zesDeviceEnumMemoryModules=%d zesMemoryGetState=%d "
                 "(loader too old for the sysman-init API?)",
                 a.init != nullptr, a.driver_get != nullptr, a.device_get != nullptr,
                 a.enum_memory != nullptr, a.mem_state != nullptr);
            return a;
        }
        int const rc = a.init(0);
        a.ready = (rc == 0);
        ZDBG("zesInit(0) -> 0x%x (%s)", unsigned(rc),
             a.ready ? "ok" : "failed — sysman may be unavailable or "
                              "restricted in this environment");
        return a;
    }();
    return api;
}

// Sysman devices in enumeration order, flattened across drivers. Cached: the
// VRAM watchdog polls every 20 ms and re-enumerating per tick would be absurd.
std::vector<ZesDeviceHandle> const& zes_devices()
{
    static std::vector<ZesDeviceHandle> const devs = [] {
        std::vector<ZesDeviceHandle> out;
        ZesApi const& api = zes_api();
        if (!api.ready) return out;
        std::uint32_t n_drv = 0;
        int const rc = api.driver_get(&n_drv, nullptr);
        ZDBG("zesDriverGet -> rc=0x%x drivers=%u", unsigned(rc), n_drv);
        if (rc != 0 || n_drv == 0) return out;
        std::vector<ZesDriverHandle> drivers(n_drv);
        if (api.driver_get(&n_drv, drivers.data()) != 0) return out;
        for (auto d : drivers) {
            std::uint32_t n_dev = 0;
            int const drc = api.device_get(d, &n_dev, nullptr);
            ZDBG("zesDeviceGet -> rc=0x%x devices=%u", unsigned(drc), n_dev);
            if (drc != 0 || n_dev == 0) continue;
            std::vector<ZesDeviceHandle> devs_of(n_dev);
            if (api.device_get(d, &n_dev, devs_of.data()) != 0) continue;
            out.insert(out.end(), devs_of.begin(), devs_of.end());
        }
        ZDBG("sysman devices total=%zu", out.size());
        return out;
    }();
    return devs;
}

// Sysman enumerates independently of AdaptiveCpp and its visibility mask.
int sysman_rank_for_pci(std::string const& pci)
{
#if __has_include(<level_zero/zes_api.h>)
    if (pci.empty()) return -1;
    static const auto by_pci = [] {
        std::map<std::string, int> ranks;
        auto const& api = zes_api();
        if (!api.ready) return ranks;
        auto const query = reinterpret_cast<decltype(&zesDevicePciGetProperties)>(
            runtime_symbol(api.handle, "zesDevicePciGetProperties"));
        if (!query) return ranks;
        auto const& devs = zes_devices();
        for (size_t i = 0; i < devs.size(); ++i) {
            zes_pci_properties_t p{};
            p.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;
            if (query(reinterpret_cast<zes_device_handle_t>(devs[i]), &p) != ZE_RESULT_SUCCESS) continue;
            auto address = gpu_pci_identity({p.address.domain, p.address.bus, p.address.device, p.address.function});
            auto [it, inserted] = ranks.emplace(address, int(i));
            if (!inserted) it->second = -1;
        }
        return ranks;
    }();
    if (auto it = by_pci.find(pci); it != by_pci.end()) return it->second;
#else
    (void)pci;
#endif
    return -1;
}

// Memory-module handles for one sysman device. Cached per rank, same reason.
std::vector<ZesMemHandle> const& zes_memory_modules(int rank)
{
    static std::mutex                                m;
    static std::map<int, std::vector<ZesMemHandle>>  cache;
    {
        std::lock_guard<std::mutex> lk(m);
        if (auto it = cache.find(rank); it != cache.end()) return it->second;
    }
    std::vector<ZesMemHandle> mods;
    ZesApi const& api = zes_api();
    auto const&   devs = zes_devices();
    if (api.ready && rank >= 0 && std::size_t(rank) < devs.size()) {
        std::uint32_t n = 0;
        int const rc = api.enum_memory(devs[std::size_t(rank)], &n, nullptr);
        ZDBG("zesDeviceEnumMemoryModules(rank=%d) -> rc=0x%x modules=%u",
             rank, unsigned(rc), n);
        if (rc == 0 && n > 0) {
            mods.resize(n);
            if (api.enum_memory(devs[std::size_t(rank)], &n, mods.data()) != 0)
                mods.clear();
        }
    } else {
        ZDBG("no sysman device for rank=%d (sysman devices=%zu, api ready=%d)",
             rank, devs.size(), int(api.ready));
    }
    std::lock_guard<std::mutex> lk(m);
    return cache.emplace(rank, std::move(mods)).first->second;
}

// Sums every memory module on the device — a multi-tile part reports one per
// tile. A partial reading cannot establish the device's free capacity.
bool ze_query_device_memory(int rank, size_t& free_bytes, size_t& total_bytes,
                            bool host_unified_memory)
{
    ZesApi const& api = zes_api();
    if (!api.ready) return false;
    auto const& mods = zes_memory_modules(rank);
    if (mods.empty()) return false;
    // Integrated modules expose the same host counters. Never add duplicate
    // system-memory readings as if they were independent device heaps.
    if (host_unified_memory && mods.size() != 1) return false;

    // Per-module logging fires once: the watchdog polls every 20 ms and this
    // is a diagnostic, not a trace.
    static std::atomic<bool> logged_modules{false};
    bool const log_now = zes_debug()
                       && !logged_modules.exchange(true, std::memory_order_relaxed);

    std::uint64_t f = 0, t = 0;
    for (auto h : mods) {
        ZesMemState st{};
        st.stype = kZesStructureTypeMemState;
        int const rc = api.mem_state(h, &st);
        if (log_now) {
            std::fprintf(stderr,
                "[vram-probe] zesMemoryGetState -> rc=0x%x free=%llu MiB "
                "size=%llu MiB\n", unsigned(rc),
                (unsigned long long)(st.free >> 20),
                (unsigned long long)(st.size >> 20));
        }
        if (rc != 0 || !st.size || st.free > st.size ||
            st.size > std::numeric_limits<uint64_t>::max() - t) return false;
        f += st.free;
        t += st.size;
    }
    free_bytes  = size_t(f);
    total_bytes = size_t(t);
    return true;
}

} // namespace

#ifdef _WIN32
HMODULE retained_hip_runtime()
{
    // A cold probe can release AdaptiveCpp's last device just after enumeration.
    // Own the runtime used for the cached entry points before that happens.
    struct Module {
        std::mutex mutex;
        HMODULE handle = nullptr;
        ~Module() { if (handle) ::FreeLibrary(handle); }
    };
    static Module module;
    std::lock_guard lock(module.mutex);
    if (!module.handle) {
        for (auto name : {L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll"}) {
            HMODULE handle;
            if (::GetModuleHandleExW(0, name, &handle)) { module.handle = handle; break; }
        }
    }
    return module.handle;
}
#endif

bool hip_query_device_memory(int device_ordinal,
                             size_t& free_bytes,
                             size_t& total_bytes)
{
#ifdef _WIN32
    void* const handle = retained_hip_runtime();
#else
    static void* const handle = [] () -> void* {
        // Already in-process? A ROCm build has it loaded before we get here.
        if (void* self = dlopen(nullptr, RTLD_LAZY | RTLD_LOCAL)) {
            if (dlsym(self, "hipMemGetInfo")) return self;
            dlclose(self);
        }
        for (char const* soname : {"libamdhip64.so", "libamdhip64.so.6",
                                   "libamdhip64.so.5"}) {
            if (void* h = dlopen(soname, RTLD_LAZY | RTLD_LOCAL)) return h;
        }
        return nullptr;
    }();
#endif
    if (!handle) return false;

    using HipMemoryProbe = RuntimeMemoryProbe<int>;
    static HipMemoryProbe const probe{
        reinterpret_cast<decltype(HipMemoryProbe::get_device)>(runtime_symbol(handle, "hipGetDevice")),
        reinterpret_cast<decltype(HipMemoryProbe::set_device)>(runtime_symbol(handle, "hipSetDevice")),
        reinterpret_cast<decltype(HipMemoryProbe::mem_get_info)>(runtime_symbol(handle, "hipMemGetInfo"))};
    return probe.read(device_ordinal, free_bytes, total_bytes);
}

} // namespace

// Host RAM. The CPU "device" IS the host, so its streaming tier has to be
// sized against host memory — asking a GPU runtime how much memory the CPU has
// is a category error.
//
namespace {
bool host_memory_probe(size_t& free_bytes, size_t& total_bytes)
{
    auto const memory = group_grow::profile_detail::memory_bound();
    free_bytes = memory.available;
    total_bytes = memory.capacity;
    return memory.observed;
}

}  // namespace

// Which vendor runtime, if any, owns the SYCL device behind `device_ordinal`,
// and that device's ordinal WITHIN that runtime.
//
// A mixed-vendor host forces this. Observed on an AMD APU (ROCm iGPU) plus a
// discrete Intel Arc: hipMemGetInfo answers whenever libamdhip64 is loaded, no
// matter which device SYCL is actually running on. With kDefaultGpuId the HIP
// probe never even calls hipSetDevice, so it reported the iGPU's system-RAM
// carve-out — 7.35 GiB — while the kernels ran on the Arc. The tier picker
// sized the Arc against that figure, refused the pool path it had room for,
// and dropped to plain streaming: 15.18 s/plot where the same card does 13.53.
// The VRAM watchdog then polled a device nothing was allocated on and reported
// a peak of 0, so the check that exists to catch exactly this was blind to it.
//
// That failure happened to be SAFE (under-reported memory only costs speed).
// The same bug over-reports whenever the iGPU's share of system RAM exceeds
// the discrete card's VRAM, and then the picker hands out a tier that cannot
// fit and the card OOMs mid-plot.
//
// The ordinal matters as much as the runtime: a SYCL device index has no
// relationship to a HIP or CUDA device index once the box has more than one
// vendor in it. SYCL index 1 here is the Arc, and HIP device 1 does not exist.
namespace {

enum class ProbeRuntime { None, Cuda, Hip, LevelZero, OpenCl, Metal };

struct ProbeTarget {
    ProbeRuntime  runtime = ProbeRuntime::None;
    int           ordinal = 0;   // index within that runtime, not the SYCL index
    std::uint64_t global_mem = 0;  // the device's own global_mem_size, for
                                   // sanity-checking whatever the runtime says
    std::optional<bool> host_unified_memory;
    std::shared_ptr<SysmanPoolRelease> sysman_release;
    std::optional<sycl::device> opencl;
    uint64_t metal_registry = 0;
};

ProbeTarget probe_target_for(int device_ordinal)
{
    // Cached: the watchdog calls this every 20 ms, and the answer cannot
    // change during a run. Resolving it repeatedly would also mean touching
    // SYCL device enumeration from the polling thread on every tick.
    static std::mutex             m;
    static std::map<int, ProbeTarget> cache;
    {
        std::lock_guard<std::mutex> lk(m);
        if (auto it = cache.find(device_ordinal); it != cache.end())
            return it->second;
    }

    ProbeTarget t;
    try {
        auto const devs = sycl_backend::usable_gpu_devices();
        std::size_t idx = 0;
        bool        found = false;
        if (device_ordinal >= 0) {
            idx   = static_cast<std::size_t>(device_ordinal);
            found = idx < devs.size();
        } else {
            int const chosen = sycl_backend::default_dispatch_index();
            if (chosen >= 0) { idx = size_t(chosen); found = idx < devs.size(); }
        }
        if (found) {
            auto const backend = devs[idx].get_backend();
            ProbeRuntime const rt =
                (backend == sycl::backend::cuda)       ? ProbeRuntime::Cuda
              : (backend == sycl::backend::hip)        ? ProbeRuntime::Hip
              : (backend == sycl::backend::level_zero) ? ProbeRuntime::LevelZero
              : (backend == sycl::backend::ocl)        ? ProbeRuntime::OpenCl
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
              : (backend == sycl::backend::metal)      ? ProbeRuntime::Metal
#endif
                                                       : ProbeRuntime::None;
            t.global_mem =
                devs[idx].get_info<sycl::info::device::global_mem_size>();
            if (rt == ProbeRuntime::LevelZero)
                t.host_unified_memory = devs[idx].get_info<sycl::info::device::host_unified_memory>();
            if (rt != ProbeRuntime::None) {
                int rank = 0;
                if (rt == ProbeRuntime::OpenCl) {
                    t.opencl = devs[idx];
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
                } else if (rt == ProbeRuntime::Metal) {
                    t.metal_registry = sycl_backend::metal_registry_id(devs[idx]);
                    t.host_unified_memory = devs[idx].get_info<sycl::info::device::host_unified_memory>();
#endif
                } else if (rt == ProbeRuntime::LevelZero) {
                    rank = sysman_rank_for_pci(gpu_physical_identity(int(idx)));
                    if (!t.host_unified_memory.value_or(true))
                        t.sysman_release = std::make_shared<SysmanPoolRelease>();
                } else {
                    // CUDA and HIP interop expose the native ordinal even when
                    // AdaptiveCpp visibility filters omit other devices.
                    rank = devs[idx].AdaptiveCpp_device_id().get_id();
                    if (rank < 0) return {};
#ifdef _WIN32
                    if (rt == ProbeRuntime::Hip && !retained_hip_runtime()) return {};
#endif
                    t.host_unified_memory = native_gpu_unified_memory(
                        sycl_backend::backend_name(backend), gpu_physical_identity(int(idx)));
                }
                t.runtime = rt;
                t.ordinal = rank;
            }
        }
    } catch (...) {
        // Device enumeration can throw on a half-broken driver. Returning
        // None leaves the probe unavailable, so admission fails closed.
    }

    if (t.runtime == ProbeRuntime::None) return t;
    std::lock_guard<std::mutex> lk(m);
    return cache.emplace(device_ordinal, t).first->second;
}

std::shared_ptr<SysmanPoolRelease> sysman_pool_release_for(int device)
{
    return probe_target_for(device).sysman_release;
}

} // namespace

static bool sysman_memory_reading(int rank, size_t cap, bool unified, bool physical_space,
                                  size_t& free_bytes, size_t& total_bytes)
{
    if (physical_space && unified) return false;
    std::optional<std::uint64_t> shared_host_total;
    if (unified) {
        // Sysman describes the physical adapter. Its counters can legitimately
        // exceed a process's cgroup limit on an integrated GPU.
        shared_host_total = group_grow::profile_detail::memory_bound(false).capacity;
    }
    if (rank < 0) return false;
    size_t free = 0, total = 0;
    VramReading reading;
    if (!ze_query_device_memory(rank, free, total, unified) ||
        !validate_sysman_reading(free, total, cap, reading, shared_host_total)) return false;
    free_bytes  = size_t(physical_space ? reading.free_physical : reading.free);
    total_bytes = size_t(physical_space ? reading.total_physical : reading.total);
    return true;
}

bool intel_pci_memory(std::string const& pci, size_t cap, bool unified, bool physical,
                      size_t& free, size_t& total)
{
    return sysman_memory_reading(sysman_rank_for_pci(pci), cap, unified, physical, free, total);
}

bool device_memory_probe(int device_ordinal,
                         size_t& free_bytes,
                         size_t& total_bytes,
                         bool    physical_space)
{
    // The CPU's host headroom admits work. Its fluctuations include all host
    // processes and the file cache, so they cannot measure a device peak.
    if (is_cpu_device(device_ordinal))
        return !physical_space && host_memory_probe(free_bytes, total_bytes);

    // Ask only the runtime that actually owns this device. Asking both and
    // taking the first answer is what let the AMD probe speak for an Intel
    // card; see probe_target_for().
    ProbeTarget const target = probe_target_for(device_ordinal);
    if (physical_space && !target.opencl && target.host_unified_memory.value_or(true)) return false;

#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
    if (target.runtime == ProbeRuntime::Metal) {
        if (physical_space || !target.host_unified_memory.value_or(false)) return false;
        auto const native = unified_metal_memory(target.metal_registry);
        auto const host = group_grow::profile_detail::memory_bound();
        uint64_t free = 0, total = 0;
        if (!native || !host.observed || !metal_memory_reading(host.available, host.capacity, target.global_mem,
            native->recommended, native->allocated, free, total)) return false;
        free_bytes = free; total_bytes = total;
        return true;
    }
#endif
#ifdef XCHPLOT2_HAVE_CUB
    if (target.runtime == ProbeRuntime::Cuda) {
        std::size_t f = 0;
        std::size_t t = 0;
        if (cuda_query_device_memory(target.ordinal, f, t)) {
            free_bytes  = f;
            total_bytes = t;
            return true;
        }
    }
#endif
    if (target.runtime == ProbeRuntime::Hip
        && hip_query_device_memory(target.ordinal, free_bytes, total_bytes)) {
        return true;
    }

    if (target.opencl)
        return sycl_backend::opencl_memory_probe(*target.opencl, free_bytes, total_bytes, physical_space);
    if (target.runtime == ProbeRuntime::LevelZero) {
        for (;;) {
            if (!sysman_memory_reading(target.ordinal, target.global_mem, *target.host_unified_memory,
                                       physical_space, free_bytes, total_bytes)) return false;
            // The physical peak sampler must see each live reading immediately.
            if (physical_space || !target.sysman_release || !target.sysman_release->recheck(free_bytes))
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
    }
    return false;
}

std::optional<size_t> worker_gpu_headroom(int device_ordinal, size_t resident, [[maybe_unused]] bool permit_runtime_only)
{
    size_t free = 0, total = 0;
    auto const target = probe_target_for(device_ordinal);
    if (target.opencl) {
        if (sycl_backend::plotting_error(*target.opencl)) return {};
        if (!sycl_backend::opencl_memory_probe(*target.opencl, free, total, false, resident)) return {};
    } else {
        if (!device_memory_probe(device_ordinal, free, total)) return {};
        free = std::min(free, total);
        free += std::min(resident, total - free);
    }
#ifdef _WIN32
    if (target.runtime == ProbeRuntime::Hip) {
#ifdef XCHPLOT2_WINDOWS_HIP_BUDGET
        auto const reading = windows_hip_worker_budget(retained_hip_runtime(), target.ordinal, free, total, resident);
        if (reading) free = *reading;
        else if (!permit_runtime_only) return {};
#else
        if (!permit_runtime_only) return {};
#endif
    }
#endif
    if (pos2gpu::plot_runtime_options().max_vram)
        free = std::min(free, size_t(pos2gpu::plot_runtime_options().max_vram));
    return free;
}

size_t vram_safety_margin()
{
    return pos2gpu::plot_runtime_options().vram_margin;
}

DeviceMemInfo query_device_memory()
{
    DeviceMemInfo info = observed_device_memory();
    if (pos2gpu::plot_runtime_options().max_vram) {
        size_t const cap = size_t(pos2gpu::plot_runtime_options().max_vram);
        info.free_bytes  = std::min(info.free_bytes,  cap);
        info.total_bytes = std::min(info.total_bytes, cap);
    }
    return info;
}

namespace {

// CUB's DeviceRadixSort temp_storage_bytes at k=28 with our key/val
// shape lands around 64-128 MB on sm_89; the streaming peak anchors
// below were measured with that overhead already live, so they
// implicitly budget for it. AdaptiveCpp's HIP backend routes the
// same `launch_sort_*` calls through a hand-rolled SYCL radix in
// SortSycl.cpp that uses ping-pong buffers sized to the input —
// multi-GiB at k=28, far exceeding what CUB's in-place radix needs.
// The streaming peak prediction has to add that excess so dispatch
// in BatchPlotter doesn't pick a tier whose "predicted peak" is
// several GiB short of the actual T1-sort live, the way an 8 GiB
// W5700 (gfx1010 → gfx1013 spoof) currently does.
//
// Baseline set at 256 MB at k=28 (a touch over CUB's typical scratch
// on sm_89 to keep headroom on NVIDIA cards near the threshold) and
// scaled by match capacity (including overflow), matching how CUB's actual
// DeviceRadixSort scratch grows. The returned adjustment is
// `max(0, runtime_sort_scratch - baseline)`, so NVIDIA hosts whose
// runtime scratch is at or below the baseline see no change in
// predicted peak.
inline size_t streaming_sort_scratch_adjustment(int k)
{
    if (k < 18 || k > 28 || (k & 1))
        throw std::invalid_argument("k must be even in [18, 28]");
    constexpr size_t cub_baseline_at_k28_bytes = 256ULL << 20;

    sycl::queue& q = sycl_backend::queue();
    int const num_section_bits = (k < 28) ? 2 : (k - 26);
    size_t const cap_for_k =
        max_pairs_per_section(k, num_section_bits) * (1ULL << num_section_bits);

    size_t s_pairs = 0;
    launch_sort_pairs_u32_u32(
        nullptr, s_pairs,
        static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
        static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
        cap_for_k, 0, k, q);
    size_t s_keys = 0;
    launch_sort_keys_u64(
        nullptr, s_keys,
        static_cast<uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
        cap_for_k, 0, 2 * k, q);
    size_t const actual = std::max(s_pairs, s_keys);

    size_t const baseline = (cub_baseline_at_k28_bytes >> 20) * cap_for_k
        / (match_phase_capacity(28, 2) >> 20);

    return (actual > baseline) ? (actual - baseline) : 0;
}

} // namespace

size_t streaming_tier_peak_bytes(int k, StreamingTier tier, int strength)
{
    return streaming_base_peak_bytes(k, tier, strength) + streaming_sort_scratch_adjustment(k);
}

size_t streaming_peak_bytes(int k, int strength)
{
    return streaming_tier_peak_bytes(k, StreamingTier::Compact, strength);
}

StreamingTier automatic_streaming_tier(int k, int strength, uint64_t free)
{
    return first_fitting_streaming_tier([&](StreamingTier tier) {
        return vram_fits(free, streaming_plan(k, tier, strength, free).peak, vram_safety_margin());
    });
}

size_t streaming_plain_peak_bytes(int k, int strength)
{
    return streaming_tier_peak_bytes(k, StreamingTier::Plain, strength);
}

size_t streaming_minimal_peak_bytes(int k, int strength)
{
    return streaming_tier_peak_bytes(k, StreamingTier::Minimal, strength);
}

size_t streaming_tiny_peak_bytes(int k, int strength)
{
    return streaming_tier_peak_bytes(k, StreamingTier::Tiny, strength);
}

size_t streaming_pinned_peak_bytes(int k, int strength)
{
    return streaming_tier_peak_bytes(k, StreamingTier::Pinned, strength);
}

namespace {

// Host bytes per cap entry, per tier. Table and provenance in the header.
//
// Derived by subtracting the fixed term from each measured peak RSS and
// dividing by cap(28) = 272,629,760:
//   plain   (7.35 - 1.27) GiB / cap = 24 B  — exactly the 3-slot D2H ring
//   compact (14.44 - 1.27)          = 52 B
//   minimal (18.52 - 1.27)          = 68 B  — gather-tiling holds h_t2_meta
//                                             live across T3 match
//   tiny    (21.48 - 1.27)          = 80 B
//
// Reconstructing gives 7.36 / 14.47 / 18.54 / 21.58 GiB — each within 0.11 GiB
// of its reading and every one on the high side, which is the safe direction
// for a gate.
//
// CALIBRATE AT n>=3, NOT n=1. Tiny is the only tier whose peak grows with batch
// depth: 19.56 GiB at n=1 against 21.48 at n=3, because the producer runs ahead
// of the file writer and tiny is the tier that also aliases the rotating D2H
// slots as device-visible working buffers. plain / compact / minimal measured
// identical at n=1 and n=3, so a single-plot calibration silently understates
// tiny alone — by 2 GiB, on the tier whose users have the least RAM to spare.
//
// The fixed term is what does not scale with cap: the CUDA/SYCL context, the
// binary, and the file writer's compressed-chunk heap. Keeping it separate
// matters at small k, where it dominates — a pure bytes-per-entry model would
// predict 81 MB for k=20 against an actual ~1.3 GiB, i.e. wrong in the unsafe
// direction for a gate.
constexpr size_t kHostFixedBytes = size_t(1300) << 20;

size_t streaming_host_bytes(int k, unsigned bytes_per_entry)
{
    int const num_section_bits = (k < 28) ? 2 : (k - 26);
    std::uint64_t const cap    = match_phase_capacity(k, num_section_bits);
    // PoS2 1.0 groups have 2^(k-6) chunks. Boundaries and lengths remain
    // live alongside compression, plus the compact GSZ index (at most 16 B/chunk).
    size_t const group_index_bytes = (size_t(1) << (k - 6)) * 32;
    return size_t(cap) * bytes_per_entry + kHostFixedBytes + group_index_bytes;
}

}  // namespace

size_t streaming_plain_host_bytes(int k)   { return streaming_host_bytes(k, 24); }
size_t streaming_compact_host_bytes(int k)
{
    // The original 52 B/entry parked all of T3 and allocated separate
    // staging for the T2 keys. Compact reuses the merged key slot.
    auto const cap = match_phase_capacity(k, k < 28 ? 2 : k - 26);
    return streaming_host_bytes(k, 48) - (cap - compact_t3_park_entries(cap)) * sizeof(uint64_t);
}
size_t streaming_minimal_host_bytes(int k, int strength)
{
    // Minimal copies the coarse T3 offsets to the host for section transfers.
    int const section_bits = k < 28 ? 2 : k - 26;
    return streaming_host_bytes(k, 68) + ((size_t{1} << strength) - 4) * (size_t{1} << section_bits) * sizeof(uint64_t);
}
size_t streaming_tiny_host_bytes(int k, int strength)
{
    return streaming_host_bytes(k, 80) + streaming_match_index_growth(k, strength);
}

size_t streaming_tier_host_bytes(int k, int strength, StreamingTier tier)
{
    switch (tier) {
    case StreamingTier::Plain: return streaming_plain_host_bytes(k);
    case StreamingTier::Compact: return streaming_compact_host_bytes(k);
    case StreamingTier::Minimal: return streaming_minimal_host_bytes(k, strength);
    case StreamingTier::Tiny:
    case StreamingTier::Pinned: return streaming_tiny_host_bytes(k, strength);
    }
    throw std::invalid_argument("unknown streaming tier");
}

size_t host_memory_reserve()
{
    return std::max<size_t>(size_t(512) << 20, pos2gpu::plot_runtime_options().reserve_ram);
}

void host_pinned_reserve_check(size_t bytes, char const* what)
{
    host_allocation_reserve_check(bytes, what, "pinned");
}

void host_allocation_reserve_check(size_t bytes, char const* what, char const* kind)
{
    size_t free_b = 0, total_b = 0;
    if (!host_memory_probe(free_b, total_b)) return;   // no probe → inert

    size_t const reserve = host_memory_reserve();
    if (reserve <= free_b && bytes <= free_b - reserve) return;

    auto const gib = [](size_t b) { return b / double(1ULL << 30); };
    char msg[768];
    std::snprintf(msg, sizeof(msg),
        "%s host allocation of %.2f GiB for %s would leave this machine "
        "under its %.2f GiB reserve — %.2f GiB available of %.2f GiB total. "
        "This is HOST memory, not VRAM: --tier bounds the device peak only, "
        "and a LOWER tier costs MORE host RAM, not less, so it will not help. "
        "The requirement is fixed for PoS2's k=28. Close what else is holding "
        "RAM, or plot on a host with more. "
        "(--reserve-ram overrides the reserve.)",
        kind, gib(bytes), what, gib(reserve), gib(free_b), gib(total_b));
    throw InsufficientHostMemoryError(msg);
}

} // namespace pos2gpu
