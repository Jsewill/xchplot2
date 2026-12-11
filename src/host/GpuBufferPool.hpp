// The pool owns the device tables and pinned host slots used by
// run_gpu_pipeline(). Their sizes are fixed for the plot parameters.
// A published member's host slot can be reused by the next transfer.
//
// The pool has seven cap-wide uint32 columns (1,040 MiB each at k=28).
//   d_storage      — three columns for packed Xs, keys, xbits, metadata or fragments.
//   d_pair_a       — two columns for Xs sorting, unsorted metadata or T3 fragments.
//   d_pair_b       — two columns for radix outputs, sorted metadata or final fragments.
//   d_sort_scratch — reused for radix workspace and match indices.
//   d_counter      (8 B)      — reused uint64_t count output
//   h_pinned_t3[N] — final-fragment DMA targets. Each slot stays with
//                    its writer until the plot has finished publication.
//
// The pool gate reserves the configured VRAM margin outside this footprint.
// Optional D2H overlap needs an additional cap * sizeof(uint64_t). T1/T2/T3
// matching uses scratch that is idle in the corresponding phase.

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <optional>
#include <string>

namespace pos2gpu {

std::string fmt_alloc_bytes(size_t bytes);

// Typed exception for the "pool sizing exceeds available device VRAM"
// case. Callers that want to fall back to the streaming pipeline when
// the pool does not fit should catch this specifically rather than
// string-matching a generic std::runtime_error.
struct InsufficientVramError : std::runtime_error {
    using std::runtime_error::runtime_error;
    size_t required_bytes = 0;
    size_t free_bytes     = 0;
    size_t total_bytes    = 0;
};

// The streaming admission check rejected this member before any output. A
// caller may select another tier and re-admit its host memory before retrying.
struct StreamingAdmissionError : InsufficientVramError {
    using InsufficientVramError::InsufficientVramError;
    size_t available_bytes = 0; // After reusable memory and plotting limits.
};

// Device headroom retained for the runtime and other workloads (--vram-margin).
size_t vram_safety_margin();
struct DeviceMemInfo { size_t free_bytes = 0, total_bytes = 0; };
DeviceMemInfo query_device_memory();
std::optional<size_t> worker_gpu_headroom(int device, size_t resident = 0, bool permit_runtime_only = false);

// Modelled HOST-RAM peak of each streaming tier, in bytes.
//
// Host RAM moves OPPOSITE to VRAM here: the lower the tier, the more full-cap
// tables it parks in pinned host memory, so the card that is forced down the
// ladder is the one whose box can least afford it. Reaching for --tier tiny to
// "use less memory" therefore makes host memory worse, not better. Without a
// model the picker weighs VRAM only, and a small card on a modest host walks
// straight into the OOM killer with no diagnostic.
//
// | tier    | B/entry | k=28 modelled | k=28 measured |
// |---------|--------:|--------------:|--------------:|
// | plain   |      24 |     7.36 GiB  |     7.210     |
// | compact |      44 |    12.44 GiB  |    12.288     |
// | minimal |      48 |    13.46 GiB  |    13.304     |
// | tiny    |      52 |    14.47 GiB  |    14.361     |
//
// Measured on this branch, k=28, n=3, peak RSS from VmHWM, 2026-08-02. Every
// reconstruction lands 0.11-0.16 GiB ABOVE its reading, which is the safe
// direction for a gate.
//
// These are NOT the SYCL branch's constants and must never be copied from it.
// That branch measures 24/52/68/80 for the same four tiers — its tiny needs
// 21.45 GiB where this one needs 14.36. Taking its numbers would over-state
// this branch's tiny by 7 GiB and refuse hosts that plot fine.
//
// CALIBRATE AT n>=3, NOT n=1. Tiny is the only tier whose peak grows with batch
// depth, because the producer runs ahead of the file writer and tiny also
// aliases the rotating D2H slots as device-visible working buffers. A one-plot
// calibration understates exactly one tier, and it is the tier whose users have
// the least RAM to spare.
// Tiny's T2 match holds separate output metadata, match_info and xbits.
// Its per-bucket sort holds the partitioned metadata and row indices alongside
// the sorted xbits destination. These lifetimes still set the host requirement
// when the partition generates original row numbers on the GPU.
//
// The fixed term is what does not scale with cap: the CUDA context, the binary,
// and the file writer's compressed-chunk heap. Keeping it separate matters at
// small k, where it dominates — a pure per-entry model would predict tens of MB
// at k=20 against an actual ~1.3 GiB, i.e. wrong in the unsafe direction.
size_t streaming_plain_host_bytes(int k);
size_t streaming_compact_host_bytes(int k);
size_t streaming_minimal_host_bytes(int k);
size_t streaming_tiny_host_bytes(int k);

// Host RAM retained for other workloads when admitting a streaming tier.
size_t streaming_host_reserve();

struct GpuPoolSizing {
    // Derived sizes (for diagnostics / assertions).
    uint64_t total_xs           = 0;
    uint64_t cap                = 0;
    size_t   storage_bytes      = 0;
    size_t   pair_a_bytes       = 0;
    size_t   pair_b_bytes       = 0;
    size_t   sort_scratch_bytes = 0;
    size_t   pinned_bytes       = 0; // per pinned buffer

    size_t device_bytes() const { return storage_bytes + pair_a_bytes + pair_b_bytes + sort_scratch_bytes + sizeof(uint64_t); }
};

struct GpuBufferPool : GpuPoolSizing {
    using Sizing = GpuPoolSizing;
    static Sizing sizing(int k, bool testnet = false, int strength = 2);
    uint64_t* ensure_pinned(int slot);
    void release_pinned(int slot);
    // Checks device capacity and allocates device tables and the requested
    // initial host slots. A batch can pin additional slots at output handoff.
    GpuBufferPool(int k, int strength, bool testnet, uint64_t device_limit = 0,
                  int pinned_slots = kNumPinnedBuffers, bool allow_overlap = true);
    ~GpuBufferPool();

    GpuBufferPool(GpuBufferPool const&) = delete;
    GpuBufferPool& operator=(GpuBufferPool const&) = delete;

    // Configuration this pool was sized for — callers must match.
    int  k = 0;
    int  strength = 0;
    bool testnet = false;

    // Every device byte this pool holds. The pooled path allocates nothing at
    // runtime, so these two are its complete device footprint — which is what
    // makes them meaningful as a *declaration*: `bench`'s VRAM watchdog checks
    // the driver's observed peak against them, so an allocation someone adds to
    // run_gpu_pipeline later without accounting for it here gets caught instead
    // of silently OOMing whichever card was closest to the line.
    size_t   required_device_bytes = 0; // the five base buffers (what the gate checks)
    size_t   frags_dedicated_bytes = 0; // d_frags_dedicated, or 0 when overlap is off

    // Device buffers (void* because the same region serves multiple roles;
    // callers reinterpret_cast).
    void*     d_storage      = nullptr;
    void*     d_pair_a       = nullptr;
    void*     d_pair_b       = nullptr;
    void*     d_sort_scratch = nullptr;
    uint64_t* d_counter      = nullptr;

    // Upper bound for the final T3-fragment D2H ring. The automatic batch
    // pool grows it on demand when earlier slots are still being written.
    // Each pinned host slot is allocated on first use.
    static constexpr int kNumPinnedBuffers = 3;
    uint64_t* h_pinned_t3[kNumPinnedBuffers] = {};

    // Overlap the final D2H with the next plot when the caller enables it
    // and the additional buffer fits. Otherwise T3 reuses d_pair_b.
    void*     d_frags_dedicated = nullptr;
    bool      overlap_d2h       = false;
    // Opaque cudaEvent_t / cudaStream_t handles (void* so this header
    // stays CUDA-free for .cpp consumers). Owned by the pool; valid
    // only when overlap_d2h is true.
    void*     copy_stream       = nullptr; // cudaStream_t
    void*     e_t3_sorted       = nullptr; // cudaEvent_t
    void*     e_evacuated       = nullptr; // cudaEvent_t
    void*     e_d2h_done        = nullptr; // cudaEvent_t

private:
    void release_allocations(bool partial = false) noexcept;
};

} // namespace pos2gpu
