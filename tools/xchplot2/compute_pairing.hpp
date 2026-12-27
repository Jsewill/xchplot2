#pragma once
#include "host/ComputeDiscovery.hpp"
#include "host/DashboardAppearance.hpp"
#include <stop_token>

namespace pos2gpu
{
struct ComputeOutputOptions;
std::string compute_shell_path(std::filesystem::path const&);
std::string compute_profile_options(std::filesystem::path const&);
group_grow::pool::ComputeDefaults configured_compute_defaults(group_grow::pool::ComputeDefaults,
    std::vector<std::pair<std::string, std::string>> const&);
int manage_compute_service(std::filesystem::path const&, std::string const& role, std::string const& action,
    ComputeOutputOptions const&, bool restart_installed = false);
int start_compute_service(std::filesystem::path const&, std::string const& role, std::string const& action,
    bool show_retry, std::function<int()> const& start, bool legacy_broker = false,
    group_grow::pool::PoolIdentity const* running_legacy = nullptr);
void validate_compute_pool_selector(std::string_view);
void verify_compute_broker(group_grow::pool::PoolIdentity const&, std::string const& route);
std::vector<group_grow::pool::PoolIdentity> saved_compute_pools(std::filesystem::path const&);
group_grow::pool::PoolIdentity selected_worker_pool(group_grow::pool::PoolIdentity const&, std::string const& selector);
group_grow::pool::PoolChoice pick_compute_pool(group_grow::pool::ComputeDiscovery*,
    std::span<group_grow::pool::PoolIdentity const>, group_grow::pool::PairingPolicy, std::string const& selector,
    group_grow::pool::PoolPicker, group_grow::DashboardAppearanceOptions& appearance, std::string options = {});
group_grow::pool::PoolIdentity pair_compute_machine(std::filesystem::path const& directory,
    group_grow::pool::ComputeDefaults const& defaults, std::string const& name,
    group_grow::pool::PoolPicker, std::string const& pool_selector, bool tui,
    group_grow::DashboardAppearanceOptions& appearance, std::stop_token stop = {}, std::function<void(std::string)> const& notice = {});
int run_compute_approval(int argc, char** argv);
}
