#pragma once
#include "host/ComputeDiscovery.hpp"

namespace pos2gpu
{
struct ComputeOutputOptions;
std::string compute_machine_name();
void validate_compute_pool_selector(std::string_view);
std::vector<group_grow::pool::PoolIdentity> saved_compute_pools(std::filesystem::path const&);
group_grow::pool::PoolChoice pick_compute_pool(group_grow::pool::ComputeDiscovery*,
    std::span<group_grow::pool::PoolIdentity const>, group_grow::pool::PairingPolicy, std::string const& selector, bool list_only = false,
    bool include_saved = true);
int list_compute_pools(group_grow::pool::ComputeDefaults const&, std::span<group_grow::pool::PoolIdentity const>,
    ComputeOutputOptions const&, unsigned timeout_ms, bool json, bool tui, bool include_saved);
group_grow::pool::PoolIdentity pair_compute_machine(std::filesystem::path const& directory,
    group_grow::pool::ComputeDefaults const& defaults, std::string const& name,
    std::string const& purpose, std::string const& pool_selector = {}, bool tui = false);
int run_compute_approval(int argc, char** argv);
}
