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
    std::string id, name, endpoint, join_policy, broker_policy;
    bool enrolled = false, can_join = false, worker_default = false, plotting_source = false, fill_only = false;
    bool advertised() const { return !broker_policy.empty(); }
    bool selectable() const { return enrolled || can_join; }
    char const* access_label() const
    {
        if (enrolled) return "Enrolled";
        if (!can_join) return "Invitation only";
        if (join_policy == "open") return "Open";
        if (join_policy == "approve") return "Needs approval";
        if (join_policy == "code") return "Needs code";
        return "Varies by broker";
    }
    std::string description() const
    {
        std::string text = access_label();
        if (worker_default) text += "  worker default";
        if (fill_only) text += "  ordinary fills only";
        else if (plotting_source) text += "  used for plotting";
        return text;
    }
    bool operator==(PoolChoice const&) const = default;
};
enum class PoolPicker { Dashboard, List, Lend, LendAtLogin, Plot, Remove };
}
