// Apply explicit farm options and compare them with a saved configuration before resuming.
#pragma once
#include "host/PlotParameters.hpp"
#include "host/GroupPlotterLimits.hpp"
#include "host/GroupHarvesterProfile.hpp"

namespace group_grow::controller
{
inline bool automatic_farming_lookups(Arguments const& args)
{
    return !args.farming_max_eligible_groups && args.farming_profile_path.empty() &&
        (!args.farming_profile || args.farming_profile->observation_only);
}

inline void restore_farming_collection(Arguments& args, FarmingConfig const& config)
{
    args.fixed_collection = config.collection_order == FarmingCollectionOrder::fixed;
    if (config.collection_order == FarmingCollectionOrder::automatic) args.collection.reset();
    else args.collection = config.collection_override;
}

// Keep the fields protected by a live update in step with those carried
// into a saved plan's start command. Zero is a valid explicit setting.
inline void visit_farming_overrides(Arguments const& args, auto&& emit)
{
    auto number = [&](char const* name, std::optional<uint64_t> const& value)
    { if (value) emit(name, std::to_string(*value)); };
    if (args.farming_reader) emit("farming-reader", *args.farming_reader);
    if (args.farming_objective) emit("farming-objective", *args.farming_objective);
    number("farming-cores", args.farming_cores);
    number("farming-lookup-workers", args.farming_lookup_workers);
    number("farming-memory-bytes", args.farming_memory);
    number("farming-index-cache-bytes", args.farming_index_cache);
    number("farming-filter-bits", args.farming_filter_bits);
    number("farming-future-filter-bits", args.farming_future_filter_bits);
    number("farming-deadline-ms", args.farming_deadline_ms);
    number("farming-chain-us-per-member", args.farming_chain_us);
    number("farming-standby-seconds", args.farming_standby_seconds);
    number("farming-wake-ms", args.farming_wake_ms);
    number("farming-index-ns-per-entry", args.farming_index_ns);
    number("farming-cpu-work-weight", args.farming_cpu_work_weight);
    number("farming-io-work-weight", args.farming_io_work_weight);
    number("farming-max-eligible-groups", args.farming_max_eligible_groups);
}

inline FarmingConfig farming_configuration(Arguments const& args)
{
    FarmingConfig config = args.farming_profile ? args.farming_profile->config : FarmingConfig{};
    config.k = uint8_t(args.k.value_or(pos2gpu::plot_format::farming_k)); config.strength = uint8_t(args.strength.value_or(2));
    config.group_members_override = uint16_t(args.group_members);
    using Order = FarmingCollectionOrder;
    config.collection_order = !args.collection ? Order::automatic : args.fixed_collection ? Order::fixed : Order::consecutive;
    config.collection_override = uint8_t(args.collection.value_or(0));
    if (args.farming_reader) config.reader = farming_reader(*args.farming_reader).value();
    if (args.farming_objective) config.objective = farming_objective(*args.farming_objective).value();
    else if (pos2gpu::plot_format::k28_layout(config.k) && (!args.farming_profile || args.farming_profile->observation_only) &&
        (args.command == "plan" || args.command == "fill"))
        config.objective = FarmingObjective::automatic;
    if (args.farming_standby_seconds) config.standby_seconds = uint32_t(*args.farming_standby_seconds);
    if (args.farming_wake_ms) config.wake_ms = uint32_t(*args.farming_wake_ms);
    if (args.farming_cpu_work_weight) config.cpu_work_weight = static_cast<long double>(*args.farming_cpu_work_weight);
    if (args.farming_io_work_weight) config.io_work_weight = static_cast<long double>(*args.farming_io_work_weight);
    if (args.farming_max_eligible_groups) config.max_eligible_families_per_resource = *args.farming_max_eligible_groups;
    if (args.farming_lookup_workers) config.lookup_workers = unsigned(*args.farming_lookup_workers);
    if (args.farming_memory) config.memory_bytes = *args.farming_memory;
    if (args.farming_cores) config.harvester_cores = unsigned(*args.farming_cores);
    if (args.farming_index_cache) config.index_cache_bytes = *args.farming_index_cache;
    if (args.farming_observed_filter && config.filter_bits == 255 && config.future_filter_bits == 255)
        std::tie(config.filter_bits, config.future_filter_bits) = *args.farming_observed_filter;
    if (args.farming_filter_bits) config.filter_bits = uint8_t(*args.farming_filter_bits);
    if (args.farming_future_filter_bits) config.future_filter_bits = uint8_t(*args.farming_future_filter_bits);
    if (args.farming_chain_us) config.chain_seconds_per_member = static_cast<long double>(*args.farming_chain_us) / 1000000;
    if (args.farming_index_ns) config.index_seconds_per_entry = static_cast<long double>(*args.farming_index_ns) / 1000000000;
    if (args.farming_deadline_ms) config.deadline_seconds = static_cast<long double>(*args.farming_deadline_ms) / 1000;
    if (args.farming_profile) validate_reader_calibration_scope(*args.farming_profile, config);
    return config;
}

inline void restore_observed_farming_policy(Arguments& args, FarmingConfig const& saved)
{
    if (!args.farming_profile || !args.farming_profile->observation_only) return;
    // Local detection can observe concurrency, but cannot tell which
    // index the harvester retains or how much memory it budgets for it.
    // Preserve those choices along with standby and the filter horizon.
    auto profile = std::make_shared<FarmingProfile>(*args.farming_profile);
    profile->observation_only = false;
    auto& config = profile->config;
    config.reader = saved.reader;
    config.index_cache_bytes = saved.index_cache_bytes;
    config.objective = saved.objective;
    config.max_eligible_families_per_resource = saved.max_eligible_families_per_resource;
    config.standby_seconds = saved.standby_seconds;
    config.wake_ms = saved.wake_ms;
    if (config.filter_bits == 255) config.filter_bits = saved.filter_bits;
    if (config.future_filter_bits == 255) config.future_filter_bits = saved.future_filter_bits;
    args.farming_profile = std::move(profile);
}

inline void farming_requested(Arguments const& args, FarmingConfig const& saved)
{
    require(!args.k || *args.k == saved.k, "--k differs from the saved farming plan");
    require(!args.strength || *args.strength == saved.strength, "--strength differs from the saved farming plan");
    require(!args.farming_reader || *args.farming_reader == farming_reader_name(saved.reader),
        "--farming-reader differs from the saved farming plan");
    require(!args.farming_objective || *args.farming_objective == farming_objective_name(saved.objective),
        "--farming-objective differs from the saved farming plan");
    require(!args.farming_standby_seconds || *args.farming_standby_seconds == saved.standby_seconds,
        "--farming-standby-seconds differs from the saved farming plan");
    require(!args.farming_wake_ms || *args.farming_wake_ms == saved.wake_ms,
        "--farming-wake-ms differs from the saved farming plan");
    require(!args.farming_cpu_work_weight || static_cast<long double>(*args.farming_cpu_work_weight) == saved.cpu_work_weight,
        "--farming-cpu-work-weight differs from the saved farming plan");
    require(!args.farming_io_work_weight || static_cast<long double>(*args.farming_io_work_weight) == saved.io_work_weight,
        "--farming-io-work-weight differs from the saved farming plan");
    require(!args.farming_max_eligible_groups || *args.farming_max_eligible_groups == saved.max_eligible_families_per_resource,
        "--farming-max-eligible-groups differs from the saved farming plan");
    require(!args.farming_cores || *args.farming_cores == saved.harvester_cores, "--farming-cores differs from the saved farming plan");
    require(!args.farming_lookup_workers || *args.farming_lookup_workers == saved.lookup_workers,
        "--farming-lookup-workers differs from the saved farming plan");
    require(!args.farming_memory || *args.farming_memory == saved.memory_bytes, "--farming-memory-bytes differs from the saved farming plan");
    require(!args.farming_index_cache || *args.farming_index_cache == saved.index_cache_bytes,
        "--farming-index-cache-bytes differs from the saved farming plan");
    require(!args.farming_filter_bits || *args.farming_filter_bits == farming_filter_bits(saved),
        "--farming-filter-bits differs from the saved farming plan");
    require(!args.farming_future_filter_bits || *args.farming_future_filter_bits == farming_filter_bits(saved, true),
        "--farming-future-filter-bits differs from the saved farming plan");
    require(!args.farming_chain_us || static_cast<long double>(*args.farming_chain_us) / 1000000 == saved.chain_seconds_per_member,
        "--farming-chain-us-per-member differs from the saved farming plan");
    require(!args.farming_index_ns || static_cast<long double>(*args.farming_index_ns) / 1000000000 == saved.index_seconds_per_entry,
        "--farming-index-ns-per-entry differs from the saved farming plan");
    require(!args.farming_deadline_ms || static_cast<long double>(*args.farming_deadline_ms) / 1000 == saved.deadline_seconds,
        "--farming-deadline-ms differs from the saved farming plan");
    require(!args.group_auto || !saved.group_members_override, "--group-members auto differs from the saved farming plan");
    require(!args.group_members || args.group_members == saved.group_members_override,
        "--group-members differs from the saved farming plan");
    require(!args.collection || (saved.collection_order != FarmingCollectionOrder::automatic && *args.collection == saved.collection_override),
        "--collection differs from the saved farming plan");
    if (args.farming_profile)
    {
        auto contextual = args;
        if (!contextual.k) contextual.k = saved.k;
        if (!contextual.strength) contextual.strength = saved.strength;
        auto requested = farming_configuration(contextual);
        auto expected = saved;
        requested.k = expected.k;
        requested.strength = expected.strength;
        requested.group_members_override = expected.group_members_override;
        requested.collection_slots_override = expected.collection_slots_override;
        requested.collection_order = expected.collection_order;
        requested.collection_override = expected.collection_override;
        // A fresh reader snapshot with no filter inputs must not replace the
        // horizon saved when the job was planned.
        if (requested.filter_bits == 255) requested.filter_bits = expected.filter_bits;
        if (requested.future_filter_bits == 255) requested.future_filter_bits = expected.future_filter_bits;
        requested.filter_bits = uint8_t(farming_filter_bits(requested));
        requested.future_filter_bits = uint8_t(farming_filter_bits(requested, true));
        expected.filter_bits = uint8_t(farming_filter_bits(expected));
        expected.future_filter_bits = uint8_t(farming_filter_bits(expected, true));
        require(requested == expected,
            "harvester profile differs from the saved farming plan; resume preserves the reviewed profile");
    }
}

inline FarmingProfile farming_profile(Arguments const& args, FarmingConfig const& config)
{
    auto profile = args.farming_profile ? *args.farming_profile : FarmingProfile{};
    profile.observation_only = false;
    profile.config = config;
    if (args.farming_observed_filter)
        profile.assumptions.emplace_back("The filter widths use the synced Chia node at planning time and its next scheduled reduction.");
    if (profile.source == "assumed" && (args.farming_reader || args.farming_objective || args.farming_cores ||
        args.farming_lookup_workers || args.farming_memory || args.farming_index_cache || args.farming_filter_bits ||
        args.farming_future_filter_bits || args.farming_deadline_ms || args.farming_chain_us || args.farming_index_ns ||
        args.farming_cpu_work_weight || args.farming_io_work_weight || args.farming_max_eligible_groups ||
        args.farming_standby_seconds || args.farming_wake_ms))
        profile.source = "explicit inputs with model assumptions";
    return profile;
}
} // namespace group_grow::controller
