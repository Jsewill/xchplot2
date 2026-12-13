// vram_probe_test — validation of a Level Zero Sysman memory reading.
//
// The guarded code runs only on Intel hardware and parses a hand-declared ABI,
// so on a CUDA dev box every branch is unreachable and "it compiles" is the
// only feedback available. That is exactly how the first version shipped a
// bound that rejected every reading on the target card.
//
// The B580 case below is the real measurement from that host, so the specific
// mistake that cost a round trip cannot come back.
//
// No SYCL, CUDA, Level Zero, device or wall-clock delays.

#include "host/VramProbe.hpp"
#include "host/HostMemory.hpp"
#include "gpu/OpenClMemory.hpp"
#include <cstring>

#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

constexpr std::uint64_t MiB = 1024ull * 1024ull;

void check(bool ok, char const* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

void check_eq(std::uint64_t got, std::uint64_t want, char const* what)
{
    bool const ok = (got == want);
    std::printf("%s %s (got %llu MiB, want %llu MiB)\n", ok ? "PASS" : "FAIL",
                what, (unsigned long long)(got / MiB),
                (unsigned long long)(want / MiB));
    if (!ok) ++failures;
}

// ---- the measurement this was got wrong on ---------------------------------

void test_arc_b580_idle()
{
    // Intel Arc B580, idle, as reported by --gpu-trace on:
    //   sysman size 12216 MiB, sysman free 11688 MiB, global_mem_size 11605 MiB
    // Free EXCEEDS global_mem_size because sysman measures physical memory and
    // 611 MiB of the card is not allocatable. Bounding free by global_mem_size
    // rejected this — the ABI was right, the bound was wrong.
    pos2gpu::VramReading r;
    bool const ok = pos2gpu::validate_sysman_reading(
        11688 * MiB, 12216 * MiB, 11605 * MiB, r);
    check(ok, "B580 idle: accepted (free may exceed global_mem_size)");
    check_eq(r.free,  11605 * MiB, "B580 idle: free clamped to allocatable");
    check_eq(r.total, 11605 * MiB, "B580 idle: total is the allocatable figure");

    // A moment later the same card read 11610 MiB free — still above
    // global_mem_size, still legitimate.
    pos2gpu::VramReading r2;
    check(pos2gpu::validate_sysman_reading(11610 * MiB, 12216 * MiB,
                                           11605 * MiB, r2),
          "B580 second sample: accepted");
    check_eq(r2.free, 11605 * MiB, "B580 second sample: clamped");
}

// ---- allocatable vs physical: deltas must not use the clamped figure -------

void test_physical_space_for_deltas()
{
    // The VRAM watchdog measures peak = baseline_free - min_free. Both samples
    // go through the same transform, but the clamp SATURATES at the top, so an
    // idle baseline is clamped while a mid-plot sample is not — and the
    // difference silently shrinks by the physical-minus-allocatable gap.
    // Under-reporting is the unsafe direction for a check that exists to catch
    // a tier using more than it declared.
    pos2gpu::VramReading idle, busy;
    (void) pos2gpu::validate_sysman_reading(11688 * MiB, 12216 * MiB,
                                            11605 * MiB, idle);
    (void) pos2gpu::validate_sysman_reading(400 * MiB, 12216 * MiB,
                                            11605 * MiB, busy);

    check_eq(idle.free - busy.free, 11205 * MiB,
             "clamped delta UNDER-reports the peak");
    check_eq(idle.free_physical - busy.free_physical, 11288 * MiB,
             "physical delta is exact");
    check_eq((idle.free_physical - busy.free_physical)
                 - (idle.free - busy.free),
             83 * MiB, "the gap is exactly physical minus allocatable");

    // Raw values must be passed through untouched — that is the whole point.
    check_eq(idle.free_physical,  11688 * MiB, "raw free preserved");
    check_eq(idle.total_physical, 12216 * MiB, "raw total preserved");
}

// ---- the case the probe exists for -----------------------------------------

void test_pool_release()
{
    using namespace std::chrono_literals;
    pos2gpu::SysmanPoolRelease arc, other;
    auto const start = std::chrono::steady_clock::time_point{};
    check(!arc.recheck(6567 * MiB, start), "no delay before a pool has been released");
    arc.released(11605 * MiB, start);
    check(arc.recheck(6567 * MiB, start) && arc.recheck(9687 * MiB, start + 32ms),
          "B580 release can appear in more than one Sysman update");
    check(!other.recheck(6567 * MiB, start), "other devices do not wait");
    check(!arc.recheck(11605 * MiB, start + 64ms) && !arc.recheck(6567 * MiB, start + 65ms),
          "recovered memory ends the wait even if new work starts immediately");
    arc.released(9000 * MiB, start + 70ms);
    check(arc.recheck(300 * MiB, start + 71ms) && !arc.recheck(300 * MiB, start + 170ms),
          "new tenant can hold the memory without blocking admission indefinitely");
}

void test_tracks_real_usage()
{
    // Mid-plot, with the pool resident. This is the whole point: the number
    // must move, where global_mem_size alone never does.
    pos2gpu::VramReading r;
    check(pos2gpu::validate_sysman_reading(1200 * MiB, 12216 * MiB,
                                           11605 * MiB, r),
          "busy card: accepted");
    check_eq(r.free, 1200 * MiB, "busy card: free reported as measured");

    // Another tenant holding most of the card.
    pos2gpu::VramReading r2;
    check(pos2gpu::validate_sysman_reading(300 * MiB, 12216 * MiB,
                                           11605 * MiB, r2),
          "contended card: accepted");
    check_eq(r2.free, 300 * MiB, "contended card: no clamp when below cap");
}

// ---- misparse rejection ----------------------------------------------------
// A wrong struct offset is the failure mode with teeth: it yields a
// plausible-looking number that sends a tier past what the card has. These
// must degrade to "no probe", never to a value.

void test_rejects_misparse()
{
    pos2gpu::VramReading r;

    check(!pos2gpu::validate_sysman_reading(0, 0, 11605 * MiB, r),
          "reject: zero total");

    check(!pos2gpu::validate_sysman_reading(20000 * MiB, 12216 * MiB,
                                            11605 * MiB, r),
          "reject: free exceeds sysman's own total");

    // Field read from the wrong offset — lands orders of magnitude out.
    check(!pos2gpu::validate_sysman_reading(1 * MiB, 1ull << 50,
                                            11605 * MiB, r),
          "reject: total nowhere near the device figure (high)");
    check(!pos2gpu::validate_sysman_reading(1 * MiB, 8 * MiB,
                                            11605 * MiB, r),
          "reject: total nowhere near the device figure (low)");

    // A pointer misread as a length is the classic one.
    check(!pos2gpu::validate_sysman_reading(0x7feb87a08000ull, 0x7feb87a08000ull,
                                            11605 * MiB, r),
          "reject: pointer-shaped values");
}

// ---- tolerance boundaries --------------------------------------------------

void test_tolerance_window()
{
    pos2gpu::VramReading r;
    std::uint64_t const cap = 11605 * MiB;

    // Physical exceeding allocatable by 5% is the real-world case and must sit
    // comfortably inside the window, not near its edge.
    check(pos2gpu::validate_sysman_reading(cap, cap + cap / 20, cap, r),
          "tolerance: +5% physical accepted (the B580 case)");

    check(pos2gpu::validate_sysman_reading(cap / 2, cap * 2, cap, r),
          "tolerance: 2x total still accepted");
    check(!pos2gpu::validate_sysman_reading(cap / 2, cap * 2 + MiB, cap, r),
          "tolerance: beyond 2x rejected");
    check(pos2gpu::validate_sysman_reading(cap / 4, cap / 2, cap, r),
          "tolerance: half total still accepted");
    check(!pos2gpu::validate_sysman_reading(cap / 4, cap / 2 - MiB, cap, r),
          "tolerance: below half rejected");
}

// ---- unknown device figure -------------------------------------------------

void test_unknown_global_mem()
{
    // global_mem == 0 means the caller could not determine it. Sysman's own
    // figures are then all there is; taking them beats no probe at all.
    pos2gpu::VramReading r;
    check(pos2gpu::validate_sysman_reading(9000 * MiB, 12216 * MiB, 0, r),
          "unknown cap: accepted on sysman's own figures");
    check_eq(r.free,  9000 * MiB,  "unknown cap: free unclamped");
    check_eq(r.total, 12216 * MiB, "unknown cap: sysman total used");

    // Consistency is still required.
    check(!pos2gpu::validate_sysman_reading(20000 * MiB, 12216 * MiB, 0, r),
          "unknown cap: free > total still rejected");
}

void test_integrated_memory()
{
    // Synthetic shared-memory cases: available host RAM is independent of
    // the runtime's allocation cap and can move outside the discrete ratio.
    constexpr auto cap = 4 * 1024 * MiB, host = 32 * 1024 * MiB;
    pos2gpu::VramReading idle, busy;
    check(pos2gpu::validate_sysman_reading(8 * 1024 * MiB, 16 * 1024 * MiB,
                                          cap, idle, host), "integrated: host availability above device cap");
    check_eq(idle.free, cap, "integrated: free clamped to allocation cap");
    check_eq(idle.total, cap, "integrated: total remains allocation cap");
    check_eq(idle.free_physical, 8 * 1024 * MiB, "integrated: raw host free retained");
    check_eq(idle.total_physical, 16 * 1024 * MiB, "integrated: raw host availability retained");
    check(pos2gpu::validate_sysman_reading(256 * MiB, 512 * MiB, cap, busy, host),
          "integrated: host pressure below discrete ratio floor");
    check_eq(busy.free, 256 * MiB, "integrated: measured free retained under pressure");
    check(pos2gpu::validate_sysman_reading(0, 512 * MiB, cap, busy, host),
          "integrated: zero free is a valid pressure reading");
    check_eq(busy.free, 0, "integrated: zero free is not replaced by the device total");
    check(!pos2gpu::validate_sysman_reading(MiB, host + MiB, cap, busy, host),
          "integrated: reject availability beyond physical host RAM");
    check(!pos2gpu::validate_sysman_reading(2 * MiB, MiB, cap, busy, host),
          "integrated: reject free beyond availability");
    check(!pos2gpu::validate_sysman_reading(MiB, 2 * MiB, host + MiB, busy, host),
          "integrated: reject allocation cap beyond physical host RAM");
    check(!pos2gpu::validate_sysman_reading(MiB, 2 * MiB, 0, busy, host),
          "integrated: reject unknown allocation cap");
    check(!pos2gpu::validate_sysman_reading(MiB, 2 * MiB, cap, busy, 0),
          "integrated: missing host bound cannot select discrete validation");
    check(!pos2gpu::validate_sysman_reading(MiB, 0, cap, busy, host),
          "integrated: reject unavailable driver reading");
}

#if defined(CL_DEVICE_IL_VERSION) && defined(CL_DEVICE_GLOBAL_FREE_MEMORY_AMD)
struct MockOpenClDevice {
    char const* name;
    uint32_t unified;
    size_t free_kib;
    bool atomics = true;
    bool usm = true;
    bool spirv = true;
    cl_device_svm_capabilities svm = 0;
};
MockOpenClDevice opencl_devices[] = {{"GPU A", 0, 256}, {"GPU B", 0, 0}};

cl_int CL_API_CALL mock_platforms(cl_uint, cl_platform_id* result, cl_uint* count)
{
    if (count) *count = 1;
    if (result) *result = reinterpret_cast<cl_platform_id>(opencl_devices);
    return CL_SUCCESS;
}
cl_int CL_API_CALL mock_devices(cl_platform_id, cl_device_type, cl_uint, cl_device_id* result, cl_uint* count)
{
    if (count) *count = 2;
    if (result) {
        result[0] = reinterpret_cast<cl_device_id>(&opencl_devices[0]);
        result[1] = reinterpret_cast<cl_device_id>(&opencl_devices[1]);
    }
    return CL_SUCCESS;
}
cl_int CL_API_CALL mock_info(cl_device_id id, cl_device_info key, size_t size, void* value, size_t* bytes)
{
    auto const& dev = *reinterpret_cast<MockOpenClDevice const*>(id);
    auto copy = [&](void const* data, size_t n) {
        if (bytes) *bytes = n;
        if (!value) return CL_SUCCESS;
        if (n > size) return CL_INVALID_VALUE;
        std::memcpy(value, data, n);
        return CL_SUCCESS;
    };
    uint32_t const vendor = 0x1002, cus = 64;
    cl_ulong const total = MiB;
    std::string extensions = "cl_amd_device_attribute_query cl_khr_pci_bus_info";
    if (dev.atomics) extensions += " cl_khr_int64_base_atomics";
    if (dev.usm) extensions += " cl_intel_unified_shared_memory";
    char const* il = dev.spirv ? "SPIR-V_1.2" : "";
    size_t const free[] = {dev.free_kib, dev.free_kib / 2};
    switch (key) {
        case CL_DEVICE_NAME: return copy(dev.name, std::strlen(dev.name) + 1);
        case CL_DEVICE_VENDOR_ID: return copy(&vendor, sizeof(vendor));
        case CL_DEVICE_MAX_COMPUTE_UNITS: return copy(&cus, sizeof(cus));
        case CL_DEVICE_GLOBAL_MEM_SIZE: return copy(&total, sizeof(total));
        case CL_DEVICE_EXTENSIONS: return copy(extensions.c_str(), extensions.size() + 1);
        case CL_DEVICE_IL_VERSION: return copy(il, std::strlen(il) + 1);
        case CL_DEVICE_SVM_CAPABILITIES: return copy(&dev.svm, sizeof(dev.svm));
        case CL_DEVICE_HOST_UNIFIED_MEMORY: return copy(&dev.unified, sizeof(dev.unified));
#ifdef CL_DEVICE_PCI_BUS_INFO_KHR
        case CL_DEVICE_PCI_BUS_INFO_KHR: {
            std::array<unsigned, 4> const pci{0, 0x1b, 0, 0};
            return copy(pci.data(), sizeof(pci));
        }
#endif
        case CL_DEVICE_GLOBAL_FREE_MEMORY_AMD: return copy(free, sizeof(free));
        default: return CL_INVALID_VALUE;
    }
}
void test_opencl()
{
    auto probe = [] { return pos2gpu::match_opencl_device("GPU B", 0x1002, 64, MiB,
                                                          mock_platforms, mock_devices, mock_info); };
    auto cl = probe();
    size_t free = 1, total = 0;
    check(!cl.plotting_error && cl.memory(free, total, false) && !free && total == MiB,
          "OpenCL: selects the matching GPU and preserves its valid zero reading");
#ifdef CL_DEVICE_PCI_BUS_INFO_KHR
    check(cl.has_pci && cl.pci[1] == 0x1b, "OpenCL: reads the selected device PCI address");
#endif
    opencl_devices[1].atomics = false;
    check(probe().plotting_error, "OpenCL: unavailable 64-bit atomics prevent kernel admission");
    opencl_devices[1].atomics = true;
    opencl_devices[1].usm = false;
    check(probe().plotting_error, "OpenCL: missing Intel USM and system SVM prevent kernel admission");
    opencl_devices[1].svm = CL_DEVICE_SVM_FINE_GRAIN_SYSTEM;
    check(!probe().plotting_error, "OpenCL: fine-grained system SVM satisfies the allocator requirement");
    opencl_devices[1].usm = true;
    opencl_devices[1].spirv = false;
    check(probe().plotting_error, "OpenCL: missing SPIR-V prevents kernel admission");
    opencl_devices[1].spirv = true;
    opencl_devices[1].free_kib = 300;
    check(cl.memory(free, total, true) && free == 300 * 1024, "OpenCL: live, device-specific free KiB");
    opencl_devices[1].free_kib = 2048;
    check(!cl.memory(free, total, false), "OpenCL: invalid counter exceeds allocation capacity");
    opencl_devices[1].free_kib = 128;
    opencl_devices[1].unified = 1;
    check(probe().memory(free, total, false) && !probe().memory(free, total, true),
          "OpenCL: shared counter cannot measure a dedicated GPU peak");
    opencl_devices[0].name = opencl_devices[1].name;
    check(!probe().device, "OpenCL: ambiguous visible GPU fails closed");
}
#endif

void test_windows_hip_worker()
{
    using pos2gpu::windows_hip_worker_node;
    using pos2gpu::windows_hip_worker_headroom;
    check(windows_hip_worker_node(0, 1) == 0, "Windows HIP: absent mask on a verified single-node adapter");
    check(windows_hip_worker_node(2, 2) == 1, "Windows HIP: select the specified physical node");
    check(!windows_hip_worker_node(0, 0) && !windows_hip_worker_node(0, 2) &&
          !windows_hip_worker_node(3, 2) && !windows_hip_worker_node(4, 2),
          "Windows HIP: reject unknown, ambiguous and out-of-range nodes");
    check_eq(windows_hip_worker_headroom(12 * MiB, 11 * MiB, MiB, 12 * MiB, 5 * MiB), 7 * MiB,
             "Windows HIP: other processes consume dedicated memory");
    check_eq(windows_hip_worker_headroom(12 * MiB, 8 * MiB, 3 * MiB, 12 * MiB, MiB), 5 * MiB,
             "Windows HIP: honor this process's remaining operating-system budget");
    check_eq(windows_hip_worker_headroom(4 * MiB, 9 * MiB, MiB, 12 * MiB, MiB), 4 * MiB,
             "Windows HIP: honor a smaller runtime allowance");
    check_eq(windows_hip_worker_headroom(12 * MiB, 12 * MiB, 0, 12 * MiB, 11 * MiB, 6 * MiB), MiB,
             "Windows HIP: this process cannot reclaim another process's dedicated memory");
    check_eq(windows_hip_worker_headroom(12 * MiB, 12 * MiB, 2 * MiB, 12 * MiB, 11 * MiB, 6 * MiB), 3 * MiB,
             "Windows HIP: reusable allocations cannot exceed this process's WDDM usage");
    check_eq(windows_hip_worker_headroom(12 * MiB, 5 * MiB, 9 * MiB, 12 * MiB, 9 * MiB, 2 * MiB), 0,
             "Windows HIP: the process remains over budget after releasing its confirmed buffers");
    check(!windows_hip_worker_headroom(9, 3, 4, 9, 1) && !windows_hip_worker_headroom(9, 8, 4, 9, 10),
          "Windows HIP: oversubscription leaves zero headroom");
}

void test_runtime_device_selection()
{
    static int bound, get_error, fail_set, read_error, queries, switches;
    static size_t target_free, target_total;
    bound = get_error = read_error = queries = switches = 0;
    fail_set = -1;
    target_free = MiB; target_total = 2 * MiB;
    pos2gpu::RuntimeMemoryProbe<int> const probe{
        [](int* previous) { *previous = bound; return get_error; },
        [](int device) {
            ++switches;
            if (device == fail_set) return 1;
            bound = device;
            return 0;
        },
        [](size_t* free, size_t* total) {
            ++queries;
            *free = bound == 1 ? target_free : 7 * MiB;
            *total = bound == 1 ? target_total : 8 * MiB;
            return read_error;
        }};
    size_t free = 0, total = 0;
    check(probe.read(1, free, total) && free == target_free && total == target_total &&
          bound == 0 && queries == 1 && switches == 2, "CUDA/HIP: query the target and restore the caller's adapter");
    auto rejected = [&](pos2gpu::RuntimeMemoryProbe<int> api, int reads) {
        queries = 0;
        free = 11; total = 22;
        return !api.read(1, free, total) && free == 11 && total == 22 && queries == reads;
    };
    auto api = probe;
    api.get_device = nullptr;
    check(rejected(api, 0), "CUDA/HIP: missing device getter cannot establish the target");
    get_error = 1;
    check(rejected(probe, 0), "CUDA/HIP: failed device getter cannot credit the current adapter");
    get_error = 0; bound = -1;
    check(rejected(probe, 0), "CUDA/HIP: an invalid original ordinal cannot be restored");
    bound = 0;
    api = probe; api.set_device = nullptr;
    check(rejected(api, 0), "CUDA/HIP: missing device setter prevents a required switch");
    fail_set = 1;
    check(rejected(probe, 0), "CUDA/HIP: failed target switch cannot credit the current adapter");
    fail_set = 0;
    check(rejected(probe, 1), "CUDA/HIP: refuse a result if restoring the previous adapter failed");
    bound = 0; fail_set = -1; read_error = 1;
    check(rejected(probe, 1) && bound == 0, "CUDA/HIP: restore the caller's adapter after a failed query");
    read_error = 0; bound = 1; switches = 0; target_free = 0;
    check(api.read(1, free, total) && !free && total == target_total && !switches,
          "CUDA/HIP: the bound target needs no setter, including under full memory pressure");
    api = probe; api.mem_get_info = nullptr;
    check(rejected(api, 0), "CUDA/HIP: missing memory query");
    target_free = target_total + 1;
    check(rejected(probe, 1), "CUDA/HIP: free exceeds total");
    target_free = target_total = 0;
    check(rejected(probe, 1), "CUDA/HIP: invalid zero total");
}

} // namespace

int main()
{
    // Metal usage is charged once against its working set. Host free RAM
    // separately includes allocations from this process and other users.
    std::uint64_t free = 0, total = 0;
    check(pos2gpu::metal_memory_reading(12, 16, 10, 12, 3, free, total) && free == 7 && total == 10,
          "Metal budget includes existing buffers and the runtime ceiling");
    check(pos2gpu::metal_memory_reading(4, 16, 12, 10, 3, free, total) && free == 4 && total == 10,
          "Metal budget under host pressure does not subtract existing buffers twice");
    check(pos2gpu::metal_memory_reading(12, 16, 12, 10, 14, free, total) && !free,
          "Metal allocations above the recommendation leave zero headroom");
    check(!pos2gpu::metal_memory_reading(17, 16, 12, 10, 0, free, total) &&
          !pos2gpu::metal_memory_reading(0, 0, 12, 10, 0, free, total) &&
          !pos2gpu::metal_memory_reading(8, 16, 0, 10, 0, free, total) &&
          !pos2gpu::metal_memory_reading(8, 16, 10, 0, 0, free, total), "Metal budget needs valid readings");
    {
        using group_grow::profile_detail::darwin_mach_available_pages;
        // macOS 26.7.2 M1 VM before cache release. vm_stat reports free and
        // speculative separately, while Mach includes both in free_count.
        auto const pages = darwin_mach_available_pages(7702 + 12322, 1608, 181181, 0);
        check_eq(pages * (16 * 1024), 338 * MiB, "Mach headroom with an empty cleaned queue");
        check(darwin_mach_available_pages(100, 40, 250, 300) == 350 &&
              darwin_mach_available_pages(100, 400, 250, 300) == 500,
              "the cleaned count is bounded by the inactive count and can overlap purgeable pages");
    }
    test_arc_b580_idle();
    test_physical_space_for_deltas();
    test_pool_release();
    test_tracks_real_usage();
    test_rejects_misparse();
    test_tolerance_window();
    test_unknown_global_mem();
    test_integrated_memory();
    test_windows_hip_worker();
    test_runtime_device_selection();
#if defined(CL_DEVICE_IL_VERSION) && defined(CL_DEVICE_GLOBAL_FREE_MEMORY_AMD)
    test_opencl();
#endif

    if (failures) {
        std::printf("\n%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("\nAll VRAM probe validation checks passed.\n");
    return 0;
}
