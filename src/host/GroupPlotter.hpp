#pragma once

#include "host/BatchPlotter.hpp"
#include "host/GroupOptions.hpp"
#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace group_grow { struct LoadedPlot; }
namespace pos2gpu {

struct GroupIndexLimit : std::runtime_error
{
    GroupIndexLimit(std::string const& message, bool final_size, uint16_t retry_batch)
        : std::runtime_error(message), final_size(final_size), retry_batch(retry_batch) {}
    bool final_size;
    uint16_t retry_batch;
};

inline constexpr char const* missing_farmer_key(bool has_pool)
{
    return has_pool ?
        "Add -f FARMER_KEY with the farmer public key from 'chia keys show' on the wallet machine." :
        "Add -f FARMER_KEY -c POOL_ADDRESS. On the wallet machine, run 'chia keys show' for the farmer public key "
        "and 'chia plotnft show' for the v2 Plot NFT's pool contract address.";
}
inline constexpr char missing_plot_nft[] =
    "Add -c POOL_ADDRESS with the v2 Plot NFT's pool contract address from 'chia plotnft show' on the wallet machine, "
    "or use --pool-ph PUZZLE_HASH.";

// Shared storage and RAM admission for fixed manifests, growth and filling drives.
std::array<uint8_t, 32> compute_owner_seed(std::array<uint8_t, 32> const& seed,
                                           std::string_view owner);
int run_group(GroupOptions const& options);
// Only the local buyer reads this. Never put a seed, memo, path or payment
// address in the compute worker's request.
struct FillOwnerInfo
{
    std::array<uint8_t, 32> job{}, contract{};
    uint64_t pid = 0; // Zero only for a confirmed clean stop of the identified job.
    uint8_t k = 0, strength = 0;
};
FillOwnerInfo running_fill(std::filesystem::path const& path, uint64_t memory_limit);
// Inspect the destinations a plain positional fill would select, without
// creating a job, starting a broker or acquiring a writer lock.
struct FillStorageCheck
{
    std::filesystem::path path;
    std::string issue;
    bool skipped = false;
    std::string saved_job;
    bool needs_attention = false;
};
std::vector<FillStorageCheck> inspect_fill_storage(std::vector<std::filesystem::path> const& roots, uint64_t memory_limit);
// Compare a locally discovered file with a single harvester observation.
std::string inspect_loaded_plot(std::filesystem::path const& path, group_grow::LoadedPlot const& loaded);
#ifdef __linux__
// Return visible block devices for the same NVMe subsystems the scheduler accounts for.
std::vector<std::string> local_nvme_devices(std::filesystem::path const& directory);
#endif
// Check before a caller creates an auxiliary manifest in an output directory;
// the group writers repeat this check at their own mutation boundary.
void install_farm_output_checks();
void check_group_output_directory(std::filesystem::path const& directory);
void check_group_output_path(std::filesystem::path const& path);
void check_collection_outputs(PlotCollectionSet const& set, std::filesystem::path const& directory, BatchOptions const& options);
void locate_saved_plot_outputs(std::vector<BatchEntry>& entries, BatchOptions const& options);
BatchResult run_group_batch(std::vector<BatchEntry> const& entries,
                            BatchOptions const& options, GroupOptions group_options);

} // namespace pos2gpu
