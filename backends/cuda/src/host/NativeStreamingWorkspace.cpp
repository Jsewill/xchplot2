#include "host/NativeStreamingWorkspace.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/PlotParameters.hpp"
#include "host/PoolSizing.hpp"
#include "host/ResidentSizing.hpp"

namespace pos2gpu {

HostRamSpillInputs native_streaming_host_inputs(int k, StreamingTier tier, unsigned slots,
                                               bool force_slots, int strength, pos2gpu::resident::Workspace packed)
{
    validate_plot_parameters(k, strength);
    HostRamSpillInputs inputs;
    switch (tier) {
    case StreamingTier::Plain:   inputs.host_required = streaming_plain_host_bytes(k); break;
    case StreamingTier::Compact: inputs.host_required = streaming_compact_host_bytes(k); break;
    case StreamingTier::Minimal: inputs.host_required = streaming_minimal_host_bytes(k); break;
    case StreamingTier::Tiny:    inputs.host_required = streaming_tiny_host_bytes(k); break;
    default: throw std::invalid_argument("Unsupported native CUDA streaming tier");
    }
    int const section_bits = k < 28 ? 2 : k - 26;
    if (tier == StreamingTier::Tiny) inputs.host_required += streaming_match_index_growth(k, strength);
    if (tier == StreamingTier::Minimal)
        inputs.host_required += ((uint64_t{1} << strength) - 4) * (uint64_t{1} << section_bits) * sizeof(uint64_t);
    inputs.cap_entries = match_phase_capacity(k, k < 28 ? 2 : k - 26);
    inputs.tier_compact = tier == StreamingTier::Compact;
    inputs.tier_minimal = tier == StreamingTier::Minimal;
    if (packed) {
        // Packed tables are addressed by kernels. They cannot be mapped
        // to temporary files, even with an explicit disk allowance.
        inputs.tier_minimal = inputs.tier_compact = false;
        inputs.host_required = streaming_plain_host_bytes(k) + resident::staging_bytes(tier, packed);
    }
    inputs.baseline_slots = GpuBufferPool::kNumPinnedBuffers;
    if (!slots || slots > unsigned(inputs.baseline_slots))
        throw std::invalid_argument("Invalid native CUDA output slot count");
    inputs.pinned_slots = static_cast<int>(slots);
    inputs.forced_slots = force_slots;
    return inputs;
}

NativeStreamingWorkspace::NativeStreamingWorkspace(int k, int strength, StreamingTier tier,
    HostRamSpillPlan const& spill, std::uint64_t device_limit, bool quiet, resident::Workspace packed_workspace)
{
    validate_plot_parameters(k, strength);
    auto const inputs = native_streaming_host_inputs(k, tier, 1, true, strength);
    auto const cap = inputs.cap_entries;
    scratch_.device_limit = device_limit;
    if (packed_workspace && (k != 28 || spill.disk_extent || spill.tables.any() ||
                             spill.mmap_h_meta || spill.mmap_h_t2_xbits))
        throw std::invalid_argument("Packed k28 tables must remain in memory");
    scratch_.packed_workspace = packed_workspace;
    scratch_.expected_peak_bytes = packed_workspace ? resident::device_bytes(tier, packed_workspace) :
        streaming_base_peak_bytes(k, tier, strength);
    scratch_.quiet = quiet;
    scratch_.spill = spill.tables;
    if ((spill.tables.any() && !inputs.tier_compact) ||
        ((spill.mmap_h_meta || spill.mmap_h_t2_xbits) && !inputs.tier_minimal))
        throw std::invalid_argument("Host storage plan does not match the native CUDA tier");
    if (tier == StreamingTier::Plain) return;
    // Only a resident CPU-accessible metadata table can hold ordered
    // fragment ranges without adding traffic to the spill file.
    scratch_.reuse_fragment_storage = k == 28 && !spill.mmap_h_meta &&
        (tier == StreamingTier::Minimal || tier == StreamingTier::Tiny);
    if (spill.mmap_h_meta) {
        mapped_meta_ = std::make_unique<TempFile>();
        scratch_.h_meta = static_cast<std::uint64_t*>(mapped_meta_->map(cap * sizeof(std::uint64_t)));
    } else if (!spill.tables.h_meta) {
        meta_ = NativePinnedBuffer<std::uint64_t>(cap - packed_workspace.device_meta_rows());
        scratch_.h_meta = meta_.get();
    }
    if (!packed_workspace && tier == StreamingTier::Minimal && !spill.mmap_h_t2_xbits) {
        // T3 reads these two columns on the GPU. Once uploaded, their
        // contiguous host storage holds the unsorted fragment stream.
        stage_meta_ = NativePinnedBuffer<std::uint64_t>(cap);
        scratch_.h_stage_meta = stage_meta_.get();
        scratch_.h_keys_merged = reinterpret_cast<std::uint32_t*>(stage_meta_.get());
        scratch_.h_t2_xbits = scratch_.h_keys_merged + cap;
    } else if (!(packed_workspace && tier == StreamingTier::Compact)) {
        if (!packed_workspace.device_keys()) {
            keys_ = NativePinnedBuffer<std::uint32_t>(packed_workspace ? packed_workspace.host_key_words() : cap);
            scratch_.h_keys_merged = keys_.get();
        }
        if (spill.mmap_h_t2_xbits) {
            mapped_xbits_ = std::make_unique<TempFile>();
            scratch_.h_t2_xbits = static_cast<std::uint32_t*>(mapped_xbits_->map(cap * sizeof(std::uint32_t)));
        } else if (!spill.tables.h_t2_xbits && packed_workspace.host_xbits()) {
            xbits_ = NativePinnedBuffer<std::uint32_t>(packed_workspace ? resident::aux_words : cap);
            scratch_.h_t2_xbits = xbits_.get();
        }
    }
    // Keep the same peak charge as per-call staging. No additional
    // columns are required for pending output slots.
    if (tier == StreamingTier::Tiny) {
        stage_meta_ = NativePinnedBuffer<std::uint64_t>(cap);
        scratch_.h_stage_meta = stage_meta_.get();
        if (!packed_workspace) {
            stage_keys_ = NativePinnedBuffer<std::uint32_t>(cap);
            scratch_.h_stage_keys = stage_keys_.get();
            stage_xbits_ = NativePinnedBuffer<std::uint32_t>(cap);
            scratch_.h_stage_xbits = stage_xbits_.get();
        }
    }
    // At k28 smaller output tiles leave room for the exact match
    // index within the same tier. A spilled T3 keeps two passes to
    // respect the park extent reserved by HostRamPolicy.
    scratch_.t2_tile_count = k == 28 ? 4 : 2;
    scratch_.t3_tile_count = k == 28 && !spill.tables.h_meta ? 4 : 2;
    if (tier == StreamingTier::Minimal || tier == StreamingTier::Tiny) {
        scratch_.t2_tile_count = minimal_t2_tile_count(k);
        scratch_.gather_tile_count = 4;
        scratch_.t3_input_slice_count = 1 << (k < 28 ? 2 : k - 26);
        scratch_.tiny_mode = tier == StreamingTier::Tiny;
    }
}

} // namespace pos2gpu
