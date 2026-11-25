#pragma once
#include "host/ComputeIdentity.hpp"

namespace pos2gpu
{
std::string compute_machine_name();
group_grow::pool::PoolIdentity pair_compute_machine(std::filesystem::path const& directory,
    group_grow::pool::ComputeDefaults const& defaults, std::string const& name,
    std::string const& purpose, std::string const& pool_selector = {});
int run_compute_approval(int argc, char** argv);
}
