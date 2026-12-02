#pragma once

#include "host/BatchPlotter.hpp"
#include "host/GroupOptions.hpp"
#include <filesystem>
#include <string_view>

namespace pos2gpu {

// Shared storage and RAM admission for fixed manifests, growth and filling drives.
std::array<uint8_t, 32> compute_owner_seed(std::array<uint8_t, 32> const& seed,
                                           std::string_view owner);
int run_group(GroupOptions const& options);
// Check before a caller creates an auxiliary manifest in an output directory;
// the group writers repeat this check at their own mutation boundary.
void install_farm_output_checks();
void check_group_output_directory(std::filesystem::path const& directory);
void check_group_output_path(std::filesystem::path const& path);
void locate_saved_plot_outputs(std::vector<BatchEntry>& entries, BatchOptions const& options);
BatchResult run_group_batch(std::vector<BatchEntry> const& entries,
                            BatchOptions const& options, GroupOptions group_options);

} // namespace pos2gpu
