#pragma once
#include <optional>
#include <string>

namespace group_grow::pool
{
// Public display fields only. An advertisement describes enrollment on the
// observed broker; the lending machine still authenticates its chosen route.
struct JobPool
{
    static constexpr size_t limit = 16;
    std::string id, name, endpoint, policy;
    bool advertised = false;
    std::optional<bool> pairing;
    bool operator==(JobPool const&) const = default;
};
struct PoolChoice
{
    std::string id, name, endpoint, policy;
    bool enrolled = false, can_join = false, worker_default = false, plotting_source = false, fill_only = false;
    bool selectable() const { return enrolled || can_join; }
    bool operator==(PoolChoice const&) const = default;
};
}
