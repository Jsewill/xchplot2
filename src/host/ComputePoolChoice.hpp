#pragma once
#include <string>

namespace group_grow::pool
{
struct PoolChoice
{
    std::string id, name, endpoint, policy;
    bool enrolled = false, can_join = false, worker_default = false, plotting_source = false, fill_only = false;
    bool selectable() const { return enrolled || can_join; }
    bool operator==(PoolChoice const&) const = default;
};
}
