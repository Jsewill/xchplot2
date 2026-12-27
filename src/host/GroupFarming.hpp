// Conditional farming-service model, independent of construction hardware.
// The certificate covers every modeled filter sequence, not unmeasured hardware.
#pragma once
#include "host/PlotParameters.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <compare>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace group_grow
{
inline constexpr char farming_model_identity[] = "group-farming-3";
inline constexpr char farming_standby_model_identity[] = "group-farming-7";
inline constexpr char farming_sparse_model_identity[] = "group-farming-8-sparse";
// Preserve the numeric values in existing plans.
enum class FarmingReader : uint8_t { stateless, cached, sparse };
inline char const* farming_reader_name(FarmingReader reader)
{
    switch (reader)
    {
    case FarmingReader::stateless: return "stateless";
    case FarmingReader::cached: return "cached";
    case FarmingReader::sparse: return "sparse";
    }
    throw std::runtime_error("invalid farming reader");
}
inline std::optional<FarmingReader> farming_reader(std::string_view value)
{
    for (auto reader : {FarmingReader::stateless, FarmingReader::cached, FarmingReader::sparse})
        if (value == farming_reader_name(reader)) return reader;
    return {};
}

// The sparse harvester in Chia-Network/pos2-chip#132 keeps two 64-bit
// positions per 4096 chunks, plus a final boundary. This describes the
// external harvester, independently of xchplot2's short-lived verifier.
inline constexpr uint64_t farming_sparse_stride = 4096;
inline uint64_t farming_index_bytes(FarmingReader reader, unsigned k)
{
    if (!pos2gpu::supported_plot_k(k)) throw std::runtime_error("invalid farming index size");
    auto const entries = pos2gpu::plot_format::chunk_count(k);
    return reader == FarmingReader::sparse ? 16 * (entries / farming_sparse_stride + 1) : entries * 8;
}
// The first two values are part of saved farming plans.
enum class FarmingObjective : uint8_t { energy, latency, automatic, idle };
inline char const* farming_objective_name(FarmingObjective objective)
{
    switch (objective)
    {
    case FarmingObjective::automatic: return "auto";
    case FarmingObjective::idle: return "idle";
    case FarmingObjective::energy: return "energy";
    case FarmingObjective::latency: return "latency";
    }
    throw std::runtime_error("invalid farming objective");
}
inline std::optional<FarmingObjective> farming_objective(std::string_view value)
{
    for (auto objective : {FarmingObjective::automatic, FarmingObjective::idle, FarmingObjective::energy, FarmingObjective::latency})
        if (value == farming_objective_name(objective)) return objective;
    return {};
}
enum class FarmingCollectionOrder : uint8_t { automatic, fixed, consecutive };
class FarmingResourceError : public std::runtime_error
{
public:
    bool const memory_budget;
    explicit FarmingResourceError(std::string const& message, bool memory = false) : std::runtime_error(message), memory_budget(memory) {}
};
struct FarmingConfig
{
    uint8_t k = pos2gpu::plot_format::farming_k, strength = 2, filter_bits = 255, future_filter_bits = 255;
    FarmingReader reader = FarmingReader::stateless;
    FarmingObjective objective = FarmingObjective::energy;
    unsigned harvester_cores = 4, lookup_workers = 4;
    uint64_t index_cache_bytes = 0, memory_bytes = 512ull * 1024 * 1024;
    uint64_t max_eligible_families_per_resource = 1;
    long double cpu_work_weight = 1, io_work_weight = 1;
    long double deadline_seconds = 8, challenge_seconds = 75.0L / 8;
    // Forecast only. A wake cost is the delay left after any early wake-up.
    uint32_t standby_seconds = 900, wake_ms = 0;
    uint16_t group_members_override = 0, collection_slots_override = 0;
    uint8_t collection_override = 0;
    FarmingCollectionOrder collection_order = FarmingCollectionOrder::automatic;
    // Declared service envelopes, not measured worst-case CPU/fragment costs.
    long double chain_seconds_per_member = 0.004L;
    long double index_seconds_per_entry = 0.00000005L;
    // GSZ uses at most one 64-bit codeword per entry. Capacity forecasting
    // separately retains the pre-existing expected two-byte shape.
    long double compressed_index_bytes_per_entry = 8;
    uint64_t lookup_memory_per_member = 4096;
    bool operator==(FarmingConfig const&) const = default;
};
inline bool farming_standby_policy(FarmingConfig const& config)
{
    return config.objective == FarmingObjective::automatic || config.objective == FarmingObjective::idle ||
        config.standby_seconds != FarmingConfig{}.standby_seconds || config.wake_ms;
}
struct FarmingDestination
{
    uint64_t capacity_bytes = 0, max_file_bytes = UINT64_MAX;
    uint64_t max_total_members = UINT64_MAX, max_groups = UINT64_MAX;
    uint64_t resource = UINT64_MAX;
    bool known_device = false, nonrotating = false;
    long double read_bytes_per_second = 0, read_latency_seconds = 0;
    unsigned read_concurrency = 0;
    bool opaque_backing = false; // The volume could be using any known reader's disks.
    auto operator<=>(FarmingDestination const&) const = default;
};
struct FarmingConstruction
{
    struct Lane
    {
        uint16_t max_members = UINT16_MAX;
        uint64_t receipt_bytes = 0, staging_bytes = 0;
        uint16_t first_members = UINT16_MAX;
        auto operator<=>(Lane const&) const = default;
    };
    std::span<Lane const> lanes;
    std::function<uint64_t(uint16_t)> file_bytes;
    bool separate_output = false;
};
struct FarmingMemberRange { uint16_t minimum, maximum; };
inline constexpr uint16_t default_k28_group_members = 72;
inline constexpr FarmingMemberRange default_k28_member_range{71, 73};
inline bool farming_hdd_sizing(FarmingDestination const& storage)
{ return !storage.known_device || !storage.nonrotating; }
inline bool farming_known_hdd(FarmingDestination const& storage)
{ return storage.known_device && !storage.nonrotating && !storage.opaque_backing; }
inline bool farming_idle_target(FarmingConfig const& config, FarmingDestination const& storage)
{
    return pos2gpu::plot_format::k28_layout(config.k) && config.collection_order == FarmingCollectionOrder::consecutive &&
        (config.objective == FarmingObjective::automatic || config.objective == FarmingObjective::idle) &&
        config.standby_seconds && farming_known_hdd(storage);
}
inline FarmingMemberRange farming_auto_member_range(FarmingDestination const& storage, std::optional<FarmingMemberRange> sampled)
{
    if (!farming_hdd_sizing(storage)) return {1, UINT16_MAX};
    return sampled && sampled->minimum < sampled->maximum ? *sampled : default_k28_member_range;
}
struct FarmingDrivePlan
{
    // Additions use a new identity schedule. Its family/collection interleave stays
    // fixed when directories join or move between physical resources.
    uint64_t schedule = 0;
    uint64_t total_members = 0, files = 0, families = 0, group_bytes = 0;
    uint16_t group_members = 0, collection_slots = 1;
    uint8_t collection_bits = 8, collection_base = 0;
    bool consecutive_collections = false;
    uint8_t collection_offset = 0; // Earlier file positions on this resource when a new cohort starts.
    bool fixed_members = false;
    uint64_t resource_rank = 0, resource_lanes = 1;
    uint16_t opening_members = 0;
    // Forecast counts only. A fixed cadence can leave a smaller terminal file
    // that live growth may fill as outer limits grow.
    uint16_t file_members(uint64_t ordinal) const
    {
        if (!files || ordinal >= files) return group_members;
        if (fixed_members) return uint16_t(std::min<uint64_t>(group_members, total_members - ordinal * group_members));
        if (opening_members && !ordinal) return opening_members;
        auto const count = files - bool(opening_members), total = total_members - opening_members;
        return uint16_t(total / count + (ordinal - bool(opening_members) < total % count));
    }
    template <class Visit> void member_runs(Visit visit) const
    {
        if (!files) return;
        if (fixed_members)
        {
            if (files > 1) visit(0, files - 1, group_members);
            visit(files - 1, files, file_members(files - 1)); return;
        }
        uint64_t const first = bool(opening_members);
        if (first) visit(0, 1, opening_members);
        auto const extra = (total_members - opening_members) % (files - first);
        if (extra) visit(first, first + extra, file_members(first));
        visit(first + extra, files, file_members(first + extra));
    }
    uint64_t prefix_members(uint64_t count) const
    {
        if (!count) return 0;
        if (count >= files) return total_members;
        if (fixed_members) return std::min(total_members, count * group_members);
        auto const total = total_members - opening_members, groups = files - bool(opening_members);
        count -= bool(opening_members);
        return opening_members + count * (total / groups) + std::min(count, total % groups);
    }
    uint64_t resource_file(uint64_t ordinal) const
    {
        if (!resource_lanes || resource_rank >= resource_lanes || !collection_slots ||
            ordinal > (UINT64_MAX - resource_rank) / resource_lanes)
            throw std::runtime_error("invalid farming file ordinal");
        return ordinal * resource_lanes + resource_rank;
    }
    uint64_t family(uint64_t ordinal) const { return resource_file(ordinal) / collection_slots; }
    // The saved family span includes gaps when lanes outnumber slots.
    uint64_t occupied_families(uint64_t count) const
    { return !count || resource_lanes >= collection_slots ? count : family(count - 1) + 1; }
    uint8_t collection(uint64_t ordinal) const
    {
        auto const position = resource_file(ordinal);
        if (consecutive_collections)
            return uint8_t(collection_base + collection_offset + uint8_t(position));
        unsigned value = unsigned(position % collection_slots), reversed = 0;
        for (unsigned bit = 0; bit < collection_bits; ++bit)
        { reversed = (reversed << 1) | (value & 1); value >>= 1; }
        return uint8_t(reversed ^ collection_base);
    }
    uint64_t collection_period() const
    {
        uint64_t const count = consecutive_collections ? 256 : collection_slots;
        return count / std::gcd(count, resource_lanes);
    }
    bool operator==(FarmingDrivePlan const&) const = default;
};
struct FarmingAssessment
{
    bool feasible = false;
    std::string reason;
    long double response_bound_seconds = 0;
    // Weighted CPU-active plus read-slot/device-active seconds per SP. This
    // normalized dynamic-work proxy excludes idle power and is not joules.
    long double dynamic_work_seconds_per_sp = 0, cpu_work_seconds_per_sp = 0, io_work_seconds_per_sp = 0;
    uint64_t max_eligible_families_per_resource = 0;
    uint64_t reader_memory_bytes = 0, planning_memory_bytes = 0;
};
// Evidence from one rejected layout, not a bound on the whole search.
struct FarmingLayoutLimit
{
    uint64_t members = 0;
    FarmingAssessment assessment;
    struct Reader
    {
        unsigned cores = 0, workers = 0;
        uint64_t memory_bytes = 0;
        long double response_seconds = 0;
    };
    std::optional<Reader> reader;
};
struct FarmingPlan : FarmingAssessment
{
    std::vector<FarmingDrivePlan> destinations;
    uint64_t index_bytes = 0;
    long double cpu_utilization = 0, worker_utilization = 0;
    uint64_t candidates_evaluated = 0;
    bool group_count_limited = false;
    // A live search can report its coverage. Replaying recorded assignments
    // does not run that search again.
    std::optional<bool> all_layout_combinations;
    std::optional<uint64_t> additional_members_upper_bound;
    uint64_t estimated_unused_bytes = 0, destinations_with_unused_space = 0;
    std::optional<FarmingLayoutLimit> larger_layout;

    long double expected_cpu_utilization(FarmingConfig const& config) const
    {
        return cpu_work_seconds_per_sp / (config.harvester_cores * config.challenge_seconds);
    }
    long double expected_worker_utilization(FarmingConfig const& config) const
    {
        return (cpu_work_seconds_per_sp + io_work_seconds_per_sp) / (config.lookup_workers * config.challenge_seconds);
    }
    void set_assessment(FarmingConfig const& config, FarmingAssessment assessment)
    {
        static_cast<FarmingAssessment&>(*this) = std::move(assessment);
        // Keep the serialized estimates in sync with the final grants. Older
        // manifests can still hold ratios calculated before grant expansion.
        cpu_utilization = expected_cpu_utilization(config);
        worker_utilization = expected_worker_utilization(config);
    }
};
struct FarmingRequirements
{
    uint64_t memory_bytes = 0, eligible_families_per_resource = 0;
    long double response_seconds = 0;
    bool memory_limited = false, eligible_limited = false, deadline_limited = false, cadence_limited = false, overflow = false;
};
enum class FarmingAdjustmentKind : uint8_t { memory, eligible_families, deadline, cpu_cores, lookup_workers };
struct FarmingAdjustment
{
    FarmingAdjustmentKind kind = FarmingAdjustmentKind::memory;
    FarmingConfig config;
    FarmingAssessment assessment;
    FarmingRequirements remaining;
};
struct FarmingAdjustments
{
    FarmingAssessment baseline;
    FarmingRequirements requirements;
    std::vector<FarmingAdjustment> alternatives;
    uint64_t evaluations = 0;
    bool search_limited = false;
};
struct FarmingCapacitySearch
{
    bool feasible = false, search_limited = false;
    uint64_t member_cap = 0, evaluations = 0;
};
// Feasibility is not monotone: crossing a complete-cache boundary or changing
// a file/family layout can make a smaller cap more expensive. Sample the whole
// interval before refining above the largest feasible observation, and retain
// periodic global probes rather than discarding an infeasible subinterval.
// The callback may return no observation when its wall-clock budget expires.
template<class Evaluate>
FarmingCapacitySearch farming_capacity_search(uint64_t lower, uint64_t upper, Evaluate evaluate,
    uint64_t maximum_evaluations = 64)
{
    if (lower > upper || maximum_evaluations < 2 || maximum_evaluations > 256)
        throw std::runtime_error("invalid bounded farming capacity search");
    struct Observation { uint64_t cap; bool feasible; };
    std::vector<Observation> observations; observations.reserve(size_t(maximum_evaluations));
    FarmingCapacitySearch result;
    auto observe = [&](uint64_t cap)
    {
        std::optional<bool> const feasible = evaluate(cap);
        if (!feasible) return false;
        observations.push_back({cap, *feasible}); ++result.evaluations;
        if (*feasible && (!result.feasible || cap > result.member_cap))
        { result.feasible = true; result.member_cap = cap; }
        return true;
    };
    bool running = observe(upper);
    if (result.feasible) return result;
    if (running && lower != upper) running = observe(lower);
    while (running && result.evaluations < maximum_evaluations)
    {
        std::sort(observations.begin(), observations.end(), [](auto const& a, auto const& b) { return a.cap < b.cap; });
        bool const global = !result.feasible || result.evaluations < maximum_evaluations / 2 || result.evaluations % 4 == 0;
        uint64_t first = 0, last = 0;
        auto select = [&](bool all)
        {
            for (size_t index = 1; index < observations.size(); ++index)
            {
                auto const left = observations[index - 1].cap, right = observations[index].cap;
                if (right - left <= 1 || (result.feasible && right <= result.member_cap)) continue;
                if (!all && left != result.member_cap) continue;
                if (right - left > last - first) { first = left; last = right; }
            }
        };
        select(global);
        if (last == first && !global) select(true);
        if (last == first) break;
        running = observe(first + (last - first) / 2);
    }
    std::sort(observations.begin(), observations.end(), [](auto const& a, auto const& b) { return a.cap < b.cap; });
    // Exhaustive coverage above the selected observation can prove that no
    // larger feasible cap exists in this integer interval. Otherwise report
    // the search limit, including an expired callback budget.
    uint64_t covered = result.feasible ? result.member_cap : lower;
    for (auto const& observation : observations) if (observation.cap >= covered)
    {
        if (observation.cap - covered > 1) result.search_limited = true;
        covered = observation.cap;
    }
    result.search_limited = result.search_limited || observations.empty() ||
        observations.front().cap > (result.feasible ? result.member_cap : lower) || covered < upper;
    return result;
}
inline char const* farming_adjustment_name(FarmingAdjustmentKind kind)
{
    switch (kind)
    {
    case FarmingAdjustmentKind::memory: return "memory";
    case FarmingAdjustmentKind::eligible_families: return "eligible-groups";
    case FarmingAdjustmentKind::deadline: return "deadline";
    case FarmingAdjustmentKind::cpu_cores: return "cpu-cores";
    case FarmingAdjustmentKind::lookup_workers: return "lookup-workers";
    }
    throw std::runtime_error("invalid farming alternative kind");
}
inline FarmingAdjustment const& farming_adjustment(FarmingAdjustments const& choices, std::string_view name)
{
    auto const selected = std::find_if(choices.alternatives.begin(), choices.alternatives.end(),
        [&](auto const& alternative) { return name == farming_adjustment_name(alternative.kind); });
    if (selected == choices.alternatives.end())
        throw std::runtime_error("selected farming alternative is unavailable for this assessment: " + std::string(name));
    return *selected;
}
inline FarmingRequirements farming_requirements(FarmingConfig const& config, FarmingAssessment const& assessment)
{
    return {assessment.reader_memory_bytes, assessment.max_eligible_families_per_resource, assessment.response_bound_seconds,
        assessment.reader_memory_bytes > config.memory_bytes,
        assessment.max_eligible_families_per_resource > config.max_eligible_families_per_resource,
        assessment.response_bound_seconds > config.deadline_seconds,
        assessment.response_bound_seconds > config.challenge_seconds,
        !std::isfinite(assessment.response_bound_seconds) || !std::isfinite(assessment.dynamic_work_seconds_per_sp)};
}
inline FarmingDestination farming_storage_profile(FarmingDestination value, bool nvme = false)
{
    if (!value.read_bytes_per_second) value.read_bytes_per_second = !value.known_device ?
        125000000.0L : !value.nonrotating ? 250000000.0L : nvme ? 1000000000.0L : 500000000.0L;
    if (!value.read_latency_seconds) value.read_latency_seconds = !value.known_device ?
        0.020L : !value.nonrotating ? 0.010L : nvme ? 0.001L : 0.0002L;
    if (!value.read_concurrency) value.read_concurrency = value.known_device && value.nonrotating ? 4 : 1;
    return value;
}
namespace farming_detail
{
// Bound candidate enumeration in one automatic search. Fixed layouts and
// complete saved farms are assessed against their actual event memory grant.
inline constexpr uint64_t maximum_files = 262144, maximum_candidates = 1048576;
inline void farming_require(bool condition, char const* message)
{ if (!condition) throw std::runtime_error(message); }
inline void resource_require(bool condition, char const* message)
{ if (!condition) throw FarmingResourceError(message); }
inline uint64_t ceiling(uint64_t value, uint64_t unit)
{ return value / unit + bool(value % unit); }
// Cover both ends of a large search and the neighboring layouts where a
// calibrated group, capacity constraint or publication cadence changes.
inline std::vector<uint64_t> sampled_counts(uint64_t maximum, std::initializer_list<uint64_t> anchors)
{
    std::vector<uint64_t> result;
    if (!maximum) return result;
    result.push_back(maximum);
    for (uint64_t n = 1; n <= maximum;)
    {
        result.push_back(n);
        if (n > maximum / 2) break;
        n *= 2;
    }
    for (auto n : anchors) if (n && n <= maximum)
    {
        if (n > 1) result.push_back(n - 1);
        result.push_back(n);
        if (n < maximum) result.push_back(n + 1);
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}
inline uint64_t size(long double value)
{
    farming_require(std::isfinite(value) && value >= 0 && value < static_cast<long double>(UINT64_MAX),
        "farming size estimate overflows");
    return uint64_t(std::ceil(value));
}
inline void add(uint64_t& target, uint64_t value)
{
    farming_require(value <= UINT64_MAX - target, "farming count overflows"); target += value;
}
inline uint64_t product(uint64_t count, uint64_t bytes)
{
    farming_require(!bytes || count <= UINT64_MAX / bytes, "farming size overflows");
    return count * bytes;
}
struct PlanningMemory
{
    uint64_t limit, used = 0, peak = 0;
    void add(uint64_t bytes)
    {
        if (bytes > limit - used) throw FarmingResourceError("farming planner needs " + std::to_string(bytes) +
            " additional bytes with " + std::to_string(used) + " bytes in use; declared planning memory budget is " +
            std::to_string(limit) + " bytes", true);
        used += bytes; peak = std::max(peak, used);
    }
};
struct PlanningReservation
{
    PlanningMemory& memory; uint64_t bytes;
    PlanningReservation(PlanningMemory& source, uint64_t amount) : memory(source), bytes(amount) { memory.add(bytes); }
    ~PlanningReservation() { memory.used -= bytes; }
};
inline unsigned filter(FarmingConfig const& config, bool future)
{
    unsigned const bits = future ? config.future_filter_bits : config.filter_bits;
    return bits == 255 ? std::min(13u, (future ? 8u : 9u) + config.strength - 2) : bits;
}
// Forecast k + 1.45 bits per fragment (20*k + 29 twentieths).
// Keep fifths of a byte for the exact integer test in shape(). This
// estimate is for planning only. The writer checks actual encoded sizes.
inline uint64_t chunk_fifths(FarmingConfig const& config)
{
    static_assert(pos2gpu::plot_format::proofs_per_chunk % 32 == 0);
    return pos2gpu::plot_format::proofs_per_chunk * (20ull * config.k + 29) / 32;
}
inline long double member_bytes(FarmingConfig const& config)
{ return pos2gpu::plot_format::chunk_count(config.k) * (chunk_fifths(config) / 5.0L); }
// Expected header and two-byte index entries for a complete group.
// This is independent of the harvester's resident index allocation.
inline uint64_t group_overhead(FarmingConfig const& config)
{ return 256 + 2 * pos2gpu::plot_format::chunk_count(config.k); }
inline long double lookup_chunk_bytes(FarmingConfig const& config)
{ return 4 * chunk_fifths(config) / 5.0L; }
inline uint64_t file_member_limit(FarmingConfig const& config, FarmingDestination const& destination)
{
    auto const overhead = group_overhead(config);
    if (destination.max_file_bytes <= overhead) return 0;
    auto const fit = std::floor((destination.max_file_bytes - overhead) / member_bytes(config));
    return uint64_t(std::min<long double>(config.group_members_override ? config.group_members_override : UINT16_MAX, fit));
}
template <class Fits>
inline uint64_t largest_fitting_extent(uint64_t high, Fits fits)
{
    uint64_t low = 0;
    while (low < high)
    {
        auto const middle = low + (high - low) / 2 + (high - low) % 2;
        if (fits(middle)) low = middle;
        else high = middle - 1;
    }
    return low;
}
// Price the first replacement separately when it must fit before the first
// old plot retires. The remaining files keep the ordinary balanced layout.
inline uint64_t construction_extent(FarmingConstruction const& construction, size_t lane,
    FarmingDestination const& destination, uint64_t files, uint16_t per_file, bool fixed)
{
    if (!files || !per_file) return 0;
    auto const& publication = construction.lanes[lane];
    auto const budget = destination.capacity_bytes - std::min(destination.capacity_bytes, publication.staging_bytes);
    auto high = std::min(destination.max_total_members, budget);
    if (files <= UINT64_MAX / per_file) high = std::min(high, files * per_file -
        (fixed ? 0 : per_file - std::min(per_file, publication.first_members)));
    return largest_fitting_extent(high, [&](uint64_t total)
    {
        auto const count = fixed ? ceiling(total, per_file) : files;
        if (total < count) return true; // there is no nonempty layout yet
        FarmingDrivePlan shape; shape.files = count; shape.total_members = total;
        shape.fixed_members = fixed; shape.group_members = per_file;
        if (!fixed && count > 1 && ceiling(total, count) > publication.first_members) shape.opening_members = publication.first_members;
        if (publication.receipt_bytes > budget / count) return false;
        uint64_t remaining = budget - count * publication.receipt_bytes, largest = 0;
        bool fits = true;
        shape.member_runs([&](uint64_t begin, uint64_t end, uint16_t members)
        {
            auto const bytes = construction.file_bytes(members); largest = std::max(largest, bytes);
            if (bytes > remaining / (end - begin)) fits = false;
            else remaining -= bytes * (end - begin);
        });
        return fits && (!construction.separate_output || largest <= remaining);
    });
}
inline bool shape(FarmingConfig const& config, unsigned members)
{
    if (!members) return true;
    // Rounding log2(root) switches at odd powers of two in root squared.
    auto const root = uint64_t(std::sqrt(357.0 * members));
    auto const rice = std::bit_width(root * root) / 2;
    // Express the modeled chunk and its integer center in fifths of a
    // byte. The quotient must fit in the remaining 64 - rice - 2 bits.
    auto const center = 5 * (60301ull * members / 256);
    auto const chunk = chunk_fifths(config) * members;
    auto const distance = chunk > center ? chunk - center : center - chunk;
    return distance < (5ull * (63 - rice) << rice);
}
inline void validate(FarmingConfig const& config, std::vector<FarmingDestination> const& destinations)
{
    farming_require(pos2gpu::supported_plot_parameters(config.k, config.strength), "invalid farming plot parameters");
    farming_require(filter(config, false) <= 13 && filter(config, true) <= 13 && config.harvester_cores &&
        config.harvester_cores <= 1024 && config.lookup_workers && config.lookup_workers <= 1024 && config.memory_bytes &&
        config.max_eligible_families_per_resource && config.deadline_seconds > 0 && std::isfinite(config.deadline_seconds) &&
        config.challenge_seconds > 0 && std::isfinite(config.challenge_seconds) && config.chain_seconds_per_member > 0 &&
        std::isfinite(config.chain_seconds_per_member) && config.index_seconds_per_entry >= 0 &&
        std::isfinite(config.index_seconds_per_entry) && config.compressed_index_bytes_per_entry > 0 &&
        std::isfinite(config.compressed_index_bytes_per_entry) && config.lookup_memory_per_member &&
        config.cpu_work_weight > 0 && std::isfinite(config.cpu_work_weight) && config.io_work_weight > 0 &&
        std::isfinite(config.io_work_weight), "invalid farming reader constraints");
    farming_require(config.reader <= FarmingReader::sparse, "invalid farming reader");
    farming_require(config.objective <= FarmingObjective::idle, "invalid farming objective");
    farming_require(config.standby_seconds || !config.wake_ms,
        "--farming-wake-ms needs a nonzero --farming-standby-seconds");
    unsigned const slots = 1u << std::min({8u, filter(config, false), filter(config, true)});
    farming_require(!config.collection_slots_override || config.collection_slots_override <= slots,
        "farming collection slots alias under a forecast filter");
    farming_require(config.collection_order != FarmingCollectionOrder::fixed || !config.collection_slots_override || config.collection_slots_override == 1,
        "fixed farming collection cannot rotate slots");
    for (auto const& destination : destinations)
        farming_require(std::isfinite(destination.read_bytes_per_second) && destination.read_bytes_per_second >= 0 &&
            std::isfinite(destination.read_latency_seconds) && destination.read_latency_seconds >= 0 &&
            destination.read_concurrency <= 1024, "invalid farming storage profile");
}
struct Resource
{
    FarmingDestination storage;
    uint64_t files = 0, members = 0, families = 0, family_members = 0;
    uint16_t largest = 0;
    struct Reads
    {
        uint64_t families = 0;
        uint16_t largest = 0;
        long double transfer = 0, read = 0, rate = std::numeric_limits<long double>::max(), latency = 0;
        unsigned queues = std::numeric_limits<unsigned>::max();
        void include(Reads const& other)
        {
            add(families, other.families); largest = std::max(largest, other.largest);
            transfer += other.transfer; read = std::max(read, other.read);
            rate = std::min(rate, other.rate); latency = std::max(latency, other.latency); queues = std::min(queues, other.queues);
        }
    } reads;
};
inline long double wake_delay(FarmingConfig const& config, Resource const& resource)
{
    return farming_hdd_sizing(resource.storage) || resource.storage.opaque_backing ?
        config.wake_ms / 1000.0L : 0;
}
// Each known device may encounter all hidden-volume requests. A request to a
// hidden volume may face any active device. Keep actual jobs and identity
// schedules separate so that two unrelated known disks never share a queue.
inline uint64_t reader_contention(std::vector<Resource>& resources)
{
    Resource::Reads all, hidden;
    uint64_t largest_known = 0;
    for (auto& resource : resources) if (resource.families)
    {
        auto& reads = resource.reads; reads.families = resource.families; reads.largest = resource.largest;
        reads.rate = resource.storage.read_bytes_per_second; reads.latency = resource.storage.read_latency_seconds;
        reads.queues = resource.storage.read_concurrency; all.include(reads);
        if (resource.storage.opaque_backing) hidden.include(reads);
        else largest_known = std::max(largest_known, resource.families);
    }
    if (hidden.families) for (auto& resource : resources) if (resource.families)
    {
        if (resource.storage.opaque_backing) resource.reads = all;
        else resource.reads.include(hidden);
    }
    add(largest_known, hidden.families); return largest_known;
}
struct Topology
{
    std::vector<size_t> resource;
    std::vector<size_t> ranks, lanes;
    std::vector<Resource> resources;
};
inline Topology topology(std::vector<FarmingDestination> const& destinations, size_t first_new = 0)
{
    Topology value;
    value.resource.resize(destinations.size()); value.ranks.resize(destinations.size()); value.lanes.resize(destinations.size());
    std::map<uint64_t, size_t> known;
    std::vector<size_t> counts;
    for (size_t lane = 0; lane < destinations.size(); ++lane)
    {
        auto index = value.resources.size();
        auto const id = destinations[lane].resource;
        if (id != UINT64_MAX) index = known.try_emplace(id, index).first->second;
        auto profile = farming_storage_profile(destinations[lane]);
        value.resource[lane] = index;
        if (index == value.resources.size()) { value.resources.push_back({profile}); counts.push_back(0); }
        else
        {
            auto& shared = value.resources[index].storage;
            shared.known_device &= profile.known_device;
            shared.nonrotating &= profile.nonrotating;
            shared.read_bytes_per_second = std::min(shared.read_bytes_per_second, profile.read_bytes_per_second);
            shared.read_latency_seconds = std::max(shared.read_latency_seconds, profile.read_latency_seconds);
            shared.read_concurrency = std::min(shared.read_concurrency, profile.read_concurrency);
            shared.opaque_backing |= profile.opaque_backing;
        }
        if (lane >= first_new) value.ranks[lane] = counts[index]++;
    }
    for (size_t lane = first_new; lane < destinations.size(); ++lane) value.lanes[lane] = counts[value.resource[lane]];
    return value;
}
struct AssessmentTopology
{
    Topology physical;
    std::vector<size_t> ranks, lanes;
    std::vector<size_t> first;
};
inline AssessmentTopology assessment_topology(Topology physical, std::vector<FarmingDrivePlan> const& layouts)
{
    AssessmentTopology value; value.physical = std::move(physical);
    value.ranks.resize(layouts.size()); value.lanes.resize(layouts.size()); value.first.resize(layouts.size());
    std::map<uint64_t, size_t> schedules;
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        auto first = schedules.try_emplace(layouts[lane].schedule, lane).first->second;
        value.first[lane] = first;
        value.ranks[lane] = value.lanes[first]++;
    }
    for (size_t lane = 0; lane < layouts.size(); ++lane) value.lanes[lane] = value.lanes[value.first[lane]];
    return value;
}
inline std::string service_amount(long double value)
{
    std::ostringstream out; out.precision(9); out << value; return out.str();
}
inline void certify(FarmingConfig const& config, std::vector<Resource> const& resources, FarmingAssessment& result)
{
    if (!std::isfinite(result.response_bound_seconds) || !std::isfinite(result.dynamic_work_seconds_per_sp))
        result.reason = "farming service certificate overflows";
    else if (result.max_eligible_families_per_resource > config.max_eligible_families_per_resource)
    {
        auto const resource = std::max_element(resources.begin(), resources.end(),
            [](Resource const& a, Resource const& b) { return a.families < b.families; });
        auto const identity = resource->storage.resource == UINT64_MAX ?
            "unidentified storage resource" : "storage resource " + std::to_string(resource->storage.resource);
        result.reason = (resource->families == result.max_eligible_families_per_resource ? identity :
            "storage with potentially shared backing") + " could need " + std::to_string(result.max_eligible_families_per_resource) +
            " group lookups at one signage point. The configured limit is " + std::to_string(config.max_eligible_families_per_resource) +
            ". Preview larger groups or review --farming-max-eligible-groups";
    }
    else if (result.reader_memory_bytes > config.memory_bytes)
        result.reason = "farming readers require " + std::to_string(result.reader_memory_bytes) +
            " bytes of working memory; declared budget is " + std::to_string(config.memory_bytes) + " bytes";
    else if (result.response_bound_seconds > config.deadline_seconds)
        result.reason = "farming response bound is " + service_amount(result.response_bound_seconds) +
            " seconds; declared response deadline is " + service_amount(config.deadline_seconds) + " seconds (" +
            std::to_string(config.harvester_cores) + " shared CPU cores, " + std::to_string(config.lookup_workers) + " lookup workers)";
    else if (result.response_bound_seconds > config.challenge_seconds)
        result.reason = "farming response bound is " + service_amount(result.response_bound_seconds) +
            " seconds; signage-point interval is " + service_amount(config.challenge_seconds) + " seconds";
    else result.feasible = true;
    if (config.wake_ms && result.response_bound_seconds > std::min(config.deadline_seconds, config.challenge_seconds) &&
        std::any_of(resources.begin(), resources.end(), [&](auto const& r) { return r.families && wake_delay(config, r); }))
        result.reason += ". Includes " + std::to_string(config.wake_ms) +
            " ms per HDD lookup for waking. Check whether the harvester can wake drives earlier or keep them awake.";
}
inline bool same_service(FarmingConfig const& a, FarmingConfig const& b)
{
    return a.k == b.k && filter(a, false) == filter(b, false) && filter(a, true) == filter(b, true) &&
        a.chain_seconds_per_member == b.chain_seconds_per_member && a.index_seconds_per_entry == b.index_seconds_per_entry &&
        a.compressed_index_bytes_per_entry == b.compressed_index_bytes_per_entry &&
        a.lookup_memory_per_member == b.lookup_memory_per_member;
}
// A legacy job can share a harvester with current jobs. Its single saved
// cost envelope applies only to that job, while its actual file parameters
// still determine valid group shapes and collection identities.
struct CohortServices
{
    std::span<FarmingConfig const> configs;
    std::span<FarmingConfig const* const> legacy;
    bool individual(size_t lane) const { return legacy.empty() || !legacy[lane]; }
    FarmingConfig const& cost(size_t lane) const { return individual(lane) ? configs[lane] : *legacy[lane]; }
};
// A recorded lane can issue at most one lookup per family. Keep a
// separate interval for each family so that different lanes and cohorts
// still meet at exactly the same boundaries in the service calculation.
inline uint64_t assessment_events(FarmingDrivePlan const& plan, uint64_t files, bool recorded)
{
    if (plan.resource_lanes > plan.collection_slots) return product(files, 2);
    if (!recorded) return plan.opening_members ? 6 : 4;
    return files ? product(plan.family(files - 1) + 1, 2) : 0;
}
template<class Emit>
inline void assessment_intervals(FarmingConfig const& config, FarmingDrivePlan const& plan,
    std::vector<uint16_t> const* extents, uint64_t& total, Emit emit)
{
    auto check = [&](uint16_t members)
    {
        farming_require(members && shape(config, members), "farming extent has an invalid modeled chunk shape");
    };
    auto interval = [&](uint64_t first, uint64_t last, uint16_t members)
    {
        if (first == last) return;
        check(members);
        auto const begin = plan.family(first), end = plan.family(last - 1);
        farming_require(end != UINT64_MAX, "farming family extent overflows");
        emit(begin, end + 1, members);
    };
    if (!extents)
    {
        if (plan.resource_lanes > plan.collection_slots)
            for (uint64_t file = 0; file < plan.files; ++file)
            {
                auto const members = plan.file_members(file);
                interval(file, file + 1, members); add(total, members);
            }
        else if (plan.files)
        {
            add(total, plan.total_members);
            plan.member_runs(interval);
        }
        return;
    }
    // All costs within one lane increase with the member count. Only
    // the largest group can set the family bound, but every group still
    // contributes to total work and must have an encodable shape.
    uint16_t previous = 0;
    for (uint64_t first = 0; first < extents->size();)
    {
        auto const position = plan.resource_file(first);
        auto const family = position / plan.collection_slots;
        auto const remaining = plan.collection_slots - 1 - position % plan.collection_slots;
        auto const count = std::min<uint64_t>(extents->size() - first, 1 + remaining / plan.resource_lanes);
        farming_require(family != UINT64_MAX, "farming family extent overflows");
        uint16_t largest = 0;
        for (auto members : std::span(*extents).subspan(first, count))
        {
            if (!members || members != previous) check(members);
            previous = members;
            largest = std::max(largest, members);
            add(total, members);
        }
        emit(family, family + 1, largest);
        first += count;
    }
}
struct ReaderCache
{
    long double bytes;
    bool warm;
};
inline ReaderCache reader_cache(FarmingConfig const& config, long double indexes)
{
    if (config.reader == FarmingReader::stateless) return {0, false};
    bool const sparse = config.reader == FarmingReader::sparse;
    // A sparse reader normally retains all checkpoints. A smaller declared
    // cache cannot guarantee hits for any particular eligible family.
    long double const bytes = sparse && !config.index_cache_bytes ? indexes :
        std::min(static_cast<long double>(config.index_cache_bytes), indexes);
    return {bytes, bytes >= indexes};
}
struct IndexService
{
    long double cpu, transfer, header, largest_read, temporary, compressed;
    unsigned reads;

    long double scratch(uint16_t members, FarmingConfig const& cost) const
    {
        // Budget simultaneous cold starts even when lookups are modeled warm.
        return temporary + std::max(compressed, static_cast<long double>(members) *
            cost.lookup_memory_per_member) + 1024 * 1024;
    }
};
inline IndexService index_service(FarmingReader reader, ReaderCache cache, FarmingConfig const& cost)
{
    long double const entries = pos2gpu::plot_format::chunk_count(cost.k);
    auto const compressed = entries * cost.compressed_index_bytes_per_entry;
    auto const cold = cache.warm ? 0.0L : compressed;
    auto const temporary = cache.warm ? 0 : farming_index_bytes(reader, cost.k);
    if (reader != FarmingReader::sparse)
        return {cache.warm ? 0 : entries * cost.index_seconds_per_entry, cold,
            cache.warm ? 0.0L : 306.0L, cold, static_cast<long double>(temporary), compressed, cache.warm ? 4u : 6u};

    // Four payload reads can need four distinct windows, except when the
    // whole index fits in one checkpoint interval. Allow a straddling byte.
    auto const windows = std::min(4u, unsigned(entries / farming_sparse_stride));
    auto const window = std::min(compressed, farming_sparse_stride * cost.compressed_index_bytes_per_entry + 1);
    auto const decoded = (cache.warm ? 0 : entries) + windows * farming_sparse_stride;
    // The sparse reader reopens the header even when warm. A cold lookup
    // first opens and scans the index to build the checkpoints.
    return {decoded * cost.index_seconds_per_entry, cold + windows * window,
        cache.warm ? 306.0L : 612.0L, std::max(cold, window), static_cast<long double>(temporary), compressed,
        windows + (cache.warm ? 5u : 7u)};
}
inline FarmingAssessment assess_cohorts(FarmingConfig const& config, std::vector<FarmingDestination> const& destinations,
    std::vector<FarmingDrivePlan> const& layouts, std::vector<std::vector<uint16_t>> const* extents,
    PlanningMemory& memory, AssessmentTopology const* prepared, CohortServices services)
{
    struct CohortEvent { uint64_t family, schedule; size_t resource, lane; uint16_t members; bool end; };
    struct Active { size_t lane; uint16_t members; uint64_t count; };
    struct Work
    {
        uint64_t files = 0, members = 0;
        IndexService index;
        long double chunk_per_member;
    };
    struct Demand
    {
        uint64_t count; size_t resource;
        long double cpu = 0, stage = 0, transfer = 0, read = 0, scratch = 0;
        unsigned reads = 0;
    };
    uint64_t event_count = 0;
    long double indexes = 0;
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        validate(services.configs[lane], {});
        uint64_t const count = extents ? (*extents)[lane].size() : layouts[lane].files;
        add(event_count, assessment_events(layouts[lane], count, extents != nullptr));
        indexes += static_cast<long double>(count) * farming_index_bytes(config.reader, services.cost(lane).k);
    }
    uint64_t bytes = 64 * 1024;
    add(bytes, product(event_count, sizeof(CohortEvent) + sizeof(Demand) + sizeof(Active)));
    add(bytes, product(destinations.size(), 1024)); PlanningReservation allocation(memory, bytes);
    AssessmentTopology local;
    if (!prepared) { local = assessment_topology(topology(destinations), layouts); prepared = &local; }
    auto resources = prepared->physical.resources;
    std::vector<Work> work(layouts.size());
    std::vector<CohortEvent> events; events.reserve(size_t(event_count));
    auto const cache = reader_cache(config, indexes);
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        auto const& plan = layouts[lane]; auto const& parameters = services.configs[lane];
        unsigned const collection_bits = std::min({8u, filter(parameters, false), filter(parameters, true)});
        farming_require(plan.resource_rank == prepared->ranks[lane] && plan.resource_lanes == prepared->lanes[lane] &&
            plan.collection_slots && plan.collection_slots <= (1u << collection_bits) && plan.collection_bits == collection_bits &&
            plan.collection_base == parameters.collection_override &&
            plan.consecutive_collections == (parameters.collection_order == FarmingCollectionOrder::consecutive) &&
            (plan.consecutive_collections || !plan.collection_offset) &&
            (parameters.collection_order != FarmingCollectionOrder::fixed || plan.collection_slots == 1) &&
            (!parameters.collection_slots_override || plan.collection_slots == parameters.collection_slots_override),
            "farming assessment layout aliases resource/collection identities");
        auto const& first = layouts[prepared->first[lane]];
        auto const& identity = services.configs[prepared->first[lane]];
        farming_require(!services.individual(lane) || (identity.k == parameters.k && identity.strength == parameters.strength),
            "farming identity schedule combines incompatible plot parameters");
        farming_require(first.collection_slots == plan.collection_slots && first.consecutive_collections == plan.consecutive_collections &&
            first.collection_offset == plan.collection_offset && (!services.individual(lane) ||
            (first.collection_bits == plan.collection_bits && first.collection_base == plan.collection_base)),
            "farming resource lanes use incompatible family schedules");
        auto const resource = prepared->physical.resource[lane];
        auto& item = work[lane];
        auto const& cost = services.cost(lane);
        item.index = index_service(config.reader, cache, cost);
        item.chunk_per_member = lookup_chunk_bytes(cost);
        item.files = extents ? (*extents)[lane].size() : plan.files;
        add(resources[resource].files, item.files);
        assessment_intervals(parameters, plan, extents ? &(*extents)[lane] : nullptr, item.members,
            [&](uint64_t begin, uint64_t end, uint16_t members)
            {
                events.push_back({begin, plan.schedule, resource, lane, members, false});
                events.push_back({end, plan.schedule, resource, lane, members, true});
            });
    }
    std::sort(events.begin(), events.end(), [](CohortEvent const& a, CohortEvent const& b)
    { return std::tie(a.resource, a.schedule, a.family, a.lane, a.members, a.end) <
        std::tie(b.resource, b.schedule, b.family, b.lane, b.members, b.end); });
    std::vector<Active> active; active.reserve(size_t(event_count / 2));
    std::vector<Demand> demands; demands.reserve(size_t(event_count));
    long double total_cpu = 0, largest_stage = 0;
    size_t position = 0;
    while (position < events.size())
    {
        auto const resource = events[position].resource; auto const schedule = events[position].schedule;
        active.clear();
        while (position < events.size() && events[position].resource == resource && events[position].schedule == schedule)
        {
            uint64_t const family = events[position].family;
            do
            {
                auto const event = events[position++];
                auto item = std::find_if(active.begin(), active.end(), [&](Active const& entry)
                    { return entry.lane == event.lane && entry.members == event.members; });
                if (item == active.end()) { active.push_back({event.lane, event.members, 0}); item = active.end() - 1; }
                if (event.end) { farming_require(item->count, "farming family sweep underflows"); --item->count; }
                else ++item->count;
            } while (position < events.size() && events[position].resource == resource &&
                events[position].schedule == schedule && events[position].family == family);
            std::erase_if(active, [](Active const& entry) { return !entry.count; });
            if (active.empty() || position == events.size() || events[position].resource != resource ||
                events[position].schedule != schedule) continue;
            Demand demand{events[position].family - family, resource};
            for (auto const& entry : active)
            {
                auto const& item = work[entry.lane]; auto const& parameters = services.cost(entry.lane);
                long double const chain = entry.members * parameters.chain_seconds_per_member;
                long double const chunks = entry.members * item.chunk_per_member;
                auto const& index = item.index;
                // A family contributes one eligible lookup. Different cohort
                // shapes can win different costs, so retain each component's
                // maximum within the family rather than across the farm.
                demand.reads = std::max(demand.reads, index.reads);
                demand.cpu = std::max(demand.cpu, index.cpu + chain);
                demand.stage = std::max({demand.stage, index.cpu, chain});
                demand.transfer = std::max(demand.transfer, index.transfer + index.header + chunks);
                demand.read = std::max({demand.read, index.largest_read, index.header, chunks / 4});
                demand.scratch = std::max(demand.scratch, index.scratch(entry.members, parameters));
            }
            add(resources[resource].families, demand.count);
            total_cpu += demand.count * demand.cpu; largest_stage = std::max(largest_stage, demand.stage);
            resources[resource].reads.transfer += demand.count * demand.transfer;
            resources[resource].reads.read = std::max(resources[resource].reads.read, demand.read);
            demands.push_back(demand);
        }
    }
    FarmingAssessment result;
    uint64_t jobs = 0;
    for (auto const& resource : resources) add(jobs, resource.families);
    result.max_eligible_families_per_resource = reader_contention(resources);
    if (!jobs) { result.feasible = true; result.planning_memory_bytes = memory.peak; return result; }
    unsigned const workers = unsigned(std::min<uint64_t>(config.lookup_workers, jobs));
    long double const cpu_wait = ((workers - 1) / config.harvester_cores) * largest_stage;
    long double total = 0, largest = 0;
    for (auto const& demand : demands)
    {
        auto const& device = resources[demand.resource].reads;
        auto const reads = demand.reads;
        uint64_t const outstanding = std::min<uint64_t>(workers, device.families);
        // FIFO waits cannot exceed either the outstanding-operation bound or
        // all other families' work in this finite signage-point batch.
        long double const cpu_interference = std::min(reads * cpu_wait, std::max(0.0L, total_cpu - demand.cpu));
        long double const io_interference = std::min(reads * (outstanding - 1) * device.read,
            std::max(0.0L, device.transfer - demand.transfer));
        long double const duration = wake_delay(config, resources[demand.resource]) + demand.cpu + cpu_interference +
            reads * ceiling(outstanding, device.queues) * device.latency +
            (demand.transfer + io_interference) / device.rate;
        total += demand.count * duration; largest = std::max(largest, duration);
    }
    result.response_bound_seconds = std::min(total / workers + (1 - 1.0L / workers) * largest,
        ceiling(jobs, workers) * largest);
    result.response_bound_seconds = std::nextafter(result.response_bound_seconds *
        (1 + 128 * (demands.size() + resources.size() + 1) * std::numeric_limits<long double>::epsilon()),
        std::numeric_limits<long double>::infinity());
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        auto const& item = work[lane]; auto const& parameters = services.cost(lane);
        auto const& storage = resources[prepared->physical.resource[lane]].storage;
        long double const eligibility = std::ldexp(1.0L, -int(std::min(filter(parameters, false), filter(parameters, true))));
        auto const& index = item.index;
        result.cpu_work_seconds_per_sp += eligibility * (item.members * parameters.chain_seconds_per_member + item.files * index.cpu);
        result.io_work_seconds_per_sp += eligibility * (item.files * (index.reads * storage.read_latency_seconds +
            (index.transfer + index.header) / storage.read_bytes_per_second) + item.members * item.chunk_per_member / storage.read_bytes_per_second);
    }
    result.dynamic_work_seconds_per_sp = config.cpu_work_weight * result.cpu_work_seconds_per_sp +
        config.io_work_weight * result.io_work_seconds_per_sp;
    // The common worker pool can hold only this many family lookups. Charge
    // their largest possible workspaces, plus the shared resident cache.
    std::sort(demands.begin(), demands.end(), [](Demand const& a, Demand const& b) { return a.scratch > b.scratch; });
    long double scratch = cache.bytes; uint64_t remaining = workers;
    for (auto const& demand : demands)
    {
        uint64_t const count = std::min(remaining, demand.count);
        scratch += count * demand.scratch; remaining -= count;
        if (!remaining) break;
    }
    result.reader_memory_bytes = size(scratch); result.planning_memory_bytes = memory.peak;
    certify(config, resources, result); return result;
}
struct Event { uint64_t family, schedule; size_t resource; uint16_t members; bool end; };
inline FarmingAssessment assess(FarmingConfig const& config, std::vector<FarmingDestination> const& destinations,
    std::vector<FarmingDrivePlan> const& layouts, std::vector<std::vector<uint16_t>> const* extents,
    PlanningMemory& memory, AssessmentTopology const* prepared = nullptr,
    std::span<FarmingConfig const> cohort_configs = {}, bool cohort_costs = true,
    std::span<FarmingConfig const* const> legacy_services = {})
{
    farming_require(layouts.size() == destinations.size() && (!extents || extents->size() == layouts.size()),
        "farming assessment lane count differs");
    farming_require(cohort_configs.empty() || cohort_configs.size() == layouts.size(), "farming cohort count differs");
    farming_require(legacy_services.empty() || legacy_services.size() == cohort_configs.size(), "legacy farming service count differs");
    CohortServices services{cohort_configs, legacy_services};
    if (cohort_costs)
        for (size_t lane = 0; lane < cohort_configs.size(); ++lane)
            if (!same_service(config, services.cost(lane)))
                return assess_cohorts(config, destinations, layouts, extents, memory, prepared, services);
    uint64_t event_count = 0, files = 0;
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        uint64_t const count = extents ? (*extents)[lane].size() : layouts[lane].files;
        add(files, count);
        if (layouts[lane].resource_lanes > 1)
            add(event_count, assessment_events(layouts[lane], count, extents != nullptr));
    }
    uint64_t bytes = 64 * 1024;
    add(bytes, product(event_count, sizeof(Event) + 8));
    add(bytes, product(destinations.size(), 512)); PlanningReservation allocation(memory, bytes);
    AssessmentTopology local;
    if (!prepared) { local = assessment_topology(topology(destinations), layouts); prepared = &local; }
    auto resources = prepared->physical.resources;
    std::vector<Event> events; events.reserve(size_t(event_count));
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        auto const& plan = layouts[lane];
        auto const& parameters = cohort_configs.empty() ? config : cohort_configs[lane];
        unsigned const collection_bits = std::min({8u, filter(parameters, false), filter(parameters, true)});
        // A saved identity schedule can now span several physical resources.
        farming_require(plan.resource_rank == prepared->ranks[lane] && plan.resource_lanes == prepared->lanes[lane] &&
            plan.collection_slots && plan.collection_slots <= (1u << collection_bits) && plan.collection_bits == collection_bits &&
            plan.collection_base == parameters.collection_override &&
            plan.consecutive_collections == (parameters.collection_order == FarmingCollectionOrder::consecutive) &&
            (plan.consecutive_collections || !plan.collection_offset) &&
            (parameters.collection_order != FarmingCollectionOrder::fixed || plan.collection_slots == 1) &&
            (!parameters.collection_slots_override || plan.collection_slots == parameters.collection_slots_override),
            "farming assessment layout aliases resource/collection identities");
        auto const& first = layouts[prepared->first[lane]];
        bool const individual = cohort_costs && !cohort_configs.empty() && services.individual(lane);
        if (individual)
        {
            auto const& identity = cohort_configs[prepared->first[lane]];
            farming_require(identity.k == parameters.k && identity.strength == parameters.strength,
                "farming identity schedule combines incompatible plot parameters");
        }
        farming_require(first.collection_slots == plan.collection_slots && first.consecutive_collections == plan.consecutive_collections &&
            first.collection_offset == plan.collection_offset && (!individual ||
            (first.collection_bits == plan.collection_bits && first.collection_base == plan.collection_base)),
            "farming resource lanes use incompatible family schedules");
        auto const resource_index = prepared->physical.resource[lane];
        auto& resource = resources[resource_index];
        uint64_t const count = extents ? (*extents)[lane].size() : plan.files;
        add(resource.files, count);
        uint64_t previous_end = 0;
        uint16_t previous_max = 0;
        assessment_intervals(parameters, plan, extents ? &(*extents)[lane] : nullptr, resource.members,
            [&](uint64_t begin, uint64_t end, uint16_t members)
            {
                resource.largest = std::max(resource.largest, members);
                if (plan.resource_lanes > 1)
                {
                    events.push_back({begin, plan.schedule, resource_index, members, false});
                    events.push_back({end, plan.schedule, resource_index, members, true});
                    return;
                }
                // An independent schedule is already ordered. Adjacent
                // member runs can share only the family at their boundary.
                if (begin < previous_end)
                {
                    if (members > previous_max) add(resource.family_members, members - previous_max);
                    previous_max = std::max(previous_max, members);
                    ++begin;
                }
                if (begin == end) return;
                add(resource.families, end - begin);
                add(resource.family_members, product(end - begin, members));
                previous_end = end;
                previous_max = members;
            });
    }
    std::sort(events.begin(), events.end(), [](Event const& a, Event const& b)
    { return std::tie(a.resource, a.schedule, a.family, a.members, a.end) < std::tie(b.resource, b.schedule, b.family, b.members, b.end); });
    std::vector<std::pair<uint16_t, uint64_t>> active; active.reserve(size_t(std::min<uint64_t>(event_count / 2, 65535)));
    size_t position = 0;
    while (position < events.size())
    {
        auto const resource = events[position].resource;
        auto const schedule = events[position].schedule;
        active.clear();
        while (position < events.size() && events[position].resource == resource && events[position].schedule == schedule)
        {
            uint64_t const family = events[position].family;
            do
            {
                auto const event = events[position++];
                auto item = std::find_if(active.begin(), active.end(), [&](auto const& entry) { return entry.first == event.members; });
                if (item == active.end()) { active.push_back({event.members, 0}); item = active.end() - 1; }
                if (event.end) { farming_require(item->second, "farming family sweep underflows"); --item->second; }
                else ++item->second;
            } while (position < events.size() && events[position].resource == resource &&
                events[position].schedule == schedule && events[position].family == family);
            std::erase_if(active, [](auto const& entry) { return !entry.second; });
            uint16_t largest = 0;
            for (auto const& entry : active) largest = std::max(largest, entry.first);
            if (largest && position < events.size() && events[position].resource == resource && events[position].schedule == schedule)
            {
                uint64_t const span = events[position].family - family;
                add(resources[resource].families, span);
                farming_require(span <= UINT64_MAX / largest, "farming family work overflows");
                add(resources[resource].family_members, span * largest);
            }
        }
    }
    FarmingAssessment result;
    uint64_t jobs = 0, largest_members = 0;
    for (auto const& resource : resources)
    {
        add(jobs, resource.families); largest_members = std::max<uint64_t>(largest_members, resource.largest);
    }
    result.max_eligible_families_per_resource = reader_contention(resources);
    if (!jobs) { result.feasible = true; result.planning_memory_bytes = memory.peak; return result; }
    auto const cache = reader_cache(config, static_cast<long double>(files) * farming_index_bytes(config.reader, config.k));
    auto const index = index_service(config.reader, cache, config);
    unsigned const reads = index.reads, cpu_stages = reads;
    long double const index_cpu = index.cpu, index_read = index.transfer, header_read = index.header;
    unsigned const workers = unsigned(std::min<uint64_t>(config.lookup_workers, jobs));
    result.reader_memory_bytes = size(cache.bytes + workers * index.scratch(uint16_t(largest_members), config));
    long double const cpu_stage = std::max(index_cpu, largest_members * config.chain_seconds_per_member);
    // FIFO CPU admission: at most workers-1 earlier outstanding operations.
    // Each occupies a core for at most cpu_stage. The last of these waves
    // leaves a core after floor((workers-1)/cores) waves; no wait when W<=C.
    long double const cpu_wait = ((workers - 1) / config.harvester_cores) * cpu_stage;
    long double total = 0, largest = 0;
    long double const chunk_per_member = lookup_chunk_bytes(config);
    long double const eligibility = std::ldexp(1.0L, -int(std::min(filter(config, false), filter(config, true))));
    for (auto const& resource : resources)
    {
        if (!resource.families) continue;
        auto const& storage = resource.storage;
        auto const& device = resource.reads;
        uint64_t const outstanding = std::min<uint64_t>(workers, device.families);
        // At most outstanding FIFO reads are pending on this device. Their
        // seeks take at most ceil(outstanding/concurrency) latency waves;
        // shared transfer bytes are charged serially. Future requests cannot
        // overtake the read being bounded.
        long double const chunk_max = chunk_per_member * device.largest;
        // A long request can meet replacement workers at each read stage.
        // Bound these independently, and also cap the interference by all
        // other families' complete transfer work in this finite SP batch.
        long double const interference = std::min(reads * (outstanding - 1) * std::max({index.largest_read, header_read, chunk_max / 4}),
            (device.families - 1) * (index_read + header_read + chunk_max));
        long double const fixed = wake_delay(config, resource) + index_cpu + cpu_stages * cpu_wait +
            reads * ceiling(outstanding, device.queues) * device.latency +
            (index_read + header_read + interference) / device.rate;
        long double const member = config.chain_seconds_per_member + chunk_per_member / device.rate;
        total += resource.families * fixed + resource.family_members * member;
        largest = std::max(largest, fixed + resource.largest * member);
        result.cpu_work_seconds_per_sp += eligibility * (resource.members * config.chain_seconds_per_member + resource.files * index_cpu);
        result.io_work_seconds_per_sp += eligibility * (resource.files * (reads * storage.read_latency_seconds + (index_read + header_read) / storage.read_bytes_per_second) +
            resource.members * chunk_per_member / storage.read_bytes_per_second);
    }
    // All eligible families can align at an SP. For bounded active durations
    // U, work-conserving W-worker list scheduling completes by either bound.
    // Requiring this batch to drain within cadence proves, by induction, that
    // no valid repeated/epoch-correlated filter sequence carries prior work.
    result.response_bound_seconds = std::min(total / workers + (1 - 1.0L / workers) * largest,
        ceiling(jobs, workers) * largest);
    // Outward allowance for the bounded positive floating-point arithmetic;
    // this is numerical rounding protection, not a hardware timing margin.
    result.response_bound_seconds = std::nextafter(result.response_bound_seconds *
        (1 + 128 * (resources.size() + 1) * std::numeric_limits<long double>::epsilon()),
        std::numeric_limits<long double>::infinity());
    result.dynamic_work_seconds_per_sp = config.cpu_work_weight * result.cpu_work_seconds_per_sp +
        config.io_work_weight * result.io_work_seconds_per_sp;
    result.planning_memory_bytes = memory.peak;
    certify(config, resources, result);
    return result;
}
// A short last file needs its entire header and index. Revisions retaining
// an established width must use the same boundary as a fresh layout.
inline uint64_t fixed_count(FarmingConfig const& config, FarmingDestination const& trial, uint16_t width)
{
    if (!width) return 0;
    uint64_t const overhead = group_overhead(config);
    long double const denominator = member_bytes(config) * width + overhead;
    uint64_t const full = uint64_t(std::min(static_cast<long double>(UINT64_MAX - 1), std::floor(trial.capacity_bytes / denominator)));
    auto count = std::min(trial.max_groups,
        full + bool(trial.capacity_bytes >= full * denominator + overhead + member_bytes(config)));
    if (trial.max_total_members != UINT64_MAX) count = std::min(count, ceiling(trial.max_total_members, width));
    return count;
}
inline FarmingDrivePlan candidate(FarmingConfig const& config, FarmingDestination const& destination,
    uint64_t files, uint16_t slots, uint64_t rank, uint64_t lanes, uint16_t max_file_members = UINT16_MAX,
    uint16_t first_members = UINT16_MAX)
{
    FarmingDrivePlan plan; plan.collection_slots = slots; plan.resource_rank = rank; plan.resource_lanes = lanes;
    plan.collection_bits = uint8_t(std::min({8u, filter(config, false), filter(config, true)})); plan.collection_base = config.collection_override;
    plan.consecutive_collections = config.collection_order == FarmingCollectionOrder::consecutive;
    long double const bytes = member_bytes(config), overhead = group_overhead(config);
    if (!files || files > destination.max_groups || files * overhead >= destination.capacity_bytes) return plan;
    uint64_t const per_file = std::min<uint64_t>(file_member_limit(config, destination), max_file_members);
    if (!per_file) return plan;
    uint64_t total = std::min(destination.max_total_members,
        uint64_t(std::min(static_cast<long double>(UINT64_MAX - 1), std::floor((destination.capacity_bytes - files * overhead) / bytes))));
    // Keep the extent constant across competing automatic layouts. Otherwise
    // a lower-work layout can win merely by leaving fillable space unused.
    auto const count_limit = config.group_members_override ? files : destination.max_groups;
    if (count_limit <= UINT64_MAX / per_file) total = std::min(total, count_limit * per_file);
    if (total < files || (config.group_members_override && ceiling(total, per_file) != files)) return plan;
    auto const opening = !config.group_members_override && files > 1 && ceiling(total, files) > first_members ? first_members : uint16_t(0);
    uint64_t const members = config.group_members_override ? per_file : ceiling(total - opening, files - bool(opening));
    if (members > per_file || !shape(config, unsigned(members))) return plan;
    // The chunk-size code changes at Rice parameter boundaries, so a smaller
    // balanced group or fixed terminal remainder need not be encodable merely
    // because the largest group is. Assess only candidates whose actual sizes fit.
    uint64_t const smaller = config.group_members_override ? total % members : (total - opening) / (files - bool(opening));
    if ((opening && !shape(config, opening)) || (smaller && smaller != members && !shape(config, unsigned(smaller)))) return plan;
    auto const group_bytes = size(members * bytes + overhead);
    if (group_bytes > destination.max_file_bytes) return plan;
    plan.group_bytes = group_bytes;
    plan.total_members = total; plan.files = files; plan.group_members = uint16_t(members); plan.opening_members = opening;
    plan.fixed_members = bool(config.group_members_override); plan.families = plan.family(files - 1) + 1;
    return plan;
}
// A fixed cadence and a balanced layout can forecast exactly the same
// files. Keep the incumbent's growth policy. Compare every other field,
// including the collection schedule and any opening or partial group.
inline bool same_forecast(FarmingDrivePlan proposed, FarmingDrivePlan const& current)
{
    if (proposed.fixed_members != current.fixed_members && proposed.files && !proposed.opening_members &&
        proposed.total_members / proposed.files == proposed.group_members && proposed.total_members % proposed.files == 0)
        proposed.fixed_members = current.fixed_members;
    return proposed == current;
}
inline bool better(FarmingConfig const& config, FarmingAssessment const& a, FarmingAssessment const& b)
{
    if (a.feasible != b.feasible) return a.feasible;
    if (!a.feasible)
    {
        if (a.response_bound_seconds != b.response_bound_seconds) return a.response_bound_seconds < b.response_bound_seconds;
        return a.dynamic_work_seconds_per_sp < b.dynamic_work_seconds_per_sp;
    }
    if (config.objective != FarmingObjective::latency)
    {
        if (a.dynamic_work_seconds_per_sp != b.dynamic_work_seconds_per_sp)
            return a.dynamic_work_seconds_per_sp < b.dynamic_work_seconds_per_sp;
        return a.response_bound_seconds < b.response_bound_seconds;
    }
    if (a.response_bound_seconds != b.response_bound_seconds) return a.response_bound_seconds < b.response_bound_seconds;
    return a.dynamic_work_seconds_per_sp < b.dynamic_work_seconds_per_sp;
}
template<class Evaluate, class Available, class Retain>
void lookup_parallelism(FarmingConfig const& config, uint64_t files, Evaluate evaluate, Available available, Retain retain)
{
    auto timely = [&](FarmingAssessment const& value)
    { return std::isfinite(value.response_bound_seconds) && value.response_bound_seconds <= std::min(config.deadline_seconds, config.challenge_seconds); };
    // At fixed worker count the FIFO CPU-wave bound is monotone in cores.
    // No core beyond the worker count can remove additional CPU admission wait.
    if (config.harvester_cores < config.lookup_workers && available())
    {
        auto proposed = config; proposed.harvester_cores = config.lookup_workers;
        auto assessed = evaluate(proposed);
        if (timely(assessed))
        {
            unsigned low = config.harvester_cores + 1, high = config.lookup_workers;
            while (low < high && available())
            {
                unsigned const middle = low + (high - low) / 2;
                auto trial = config; trial.harvester_cores = middle; auto checked = evaluate(trial);
                if (timely(checked)) { high = middle; proposed = trial; assessed = std::move(checked); }
                else low = middle + 1;
            }
            retain(FarmingAdjustmentKind::cpu_cores, proposed, std::move(assessed));
            return;
        }
    }
    // More workers can increase device/CPU interference and working memory.
    // Test each offered alternative with the same complete joint model. This
    // bounded search makes no minimality or impossibility claim when stopped.
    unsigned const worker_limit = unsigned(std::min<uint64_t>(1024, files));
    for (unsigned workers = config.lookup_workers + 1; workers <= worker_limit; ++workers)
    {
        if (!available()) break;
        auto proposed = config; proposed.lookup_workers = workers; auto assessed = evaluate(proposed);
        if (timely(assessed)) { retain(FarmingAdjustmentKind::lookup_workers, proposed, std::move(assessed)); break; }
        if (config.harvester_cores >= workers) continue;
        if (!available()) break;
        proposed.harvester_cores = workers; assessed = evaluate(proposed);
        if (timely(assessed)) { retain(FarmingAdjustmentKind::lookup_workers, proposed, std::move(assessed)); break; }
    }
}
inline uint64_t layout_members(std::vector<FarmingDrivePlan> const& layouts)
{
    uint64_t count = 0;
    for (auto const& layout : layouts) add(count, layout.total_members);
    return count;
}
template<class Evaluate>
std::optional<FarmingLayoutLimit::Reader> compare_reader(FarmingConfig const& config,
    FarmingAssessment const& baseline, std::vector<FarmingDrivePlan> const& layouts, Evaluate assess_layout)
{
    auto const requirements = farming_requirements(config, baseline);
    if (requirements.eligible_limited || requirements.overflow) return {};
    // Test the same file layout against the same deadline, filter and
    // storage. A faster harvester can need more RAM for concurrent reads.
    auto proposed = config;
    auto tested = baseline;
    if (requirements.deadline_limited || requirements.cadence_limited)
    {
        uint64_t files = 0;
        for (auto const& layout : layouts) add(files, layout.files);
        unsigned attempts = 0;
        lookup_parallelism(config, files,
            [&](FarmingConfig const& candidate) { ++attempts; return assess_layout(candidate); },
            [&] { return attempts < 32; },
            [&](FarmingAdjustmentKind, FarmingConfig const& candidate, FarmingAssessment assessment)
            { proposed = candidate; tested = std::move(assessment); });
    }
    if (tested.reader_memory_bytes > proposed.memory_bytes)
    {
        proposed.memory_bytes = tested.reader_memory_bytes;
        tested = assess_layout(proposed);
    }
    if (!tested.feasible) return {};
    return FarmingLayoutLimit::Reader{proposed.harvester_cores, proposed.lookup_workers, tested.reader_memory_bytes,
        tested.response_bound_seconds};
}
}
inline unsigned farming_filter_bits(FarmingConfig const& config, bool future = false)
{ return farming_detail::filter(config, future); }

// With consecutive collections, the sixteen signage point indices visit
// every low nibble. Count distinct *masked* upper nibbles per group ID.
// Different IDs hash independently. Even a nonstandard slot count repeats
// its alignment within sixteen IDs, so this never scans the plot files.
inline long double farming_quiet_fraction(FarmingDrivePlan const& plan, uint64_t positions, unsigned bits)
{
    if (!positions) return 1;
    if (bits <= 4) return 0;
    auto const bands = 1u << (bits - 4);
    unsigned const slots = plan.collection_slots;
    auto quiet = [&](unsigned family, unsigned count)
    {
        unsigned const offset = (plan.collection_base + plan.collection_offset + family * slots) % 16;
        auto const occupied = std::min({16u, bands, (offset + count + 15) / 16});
        return 1 - static_cast<long double>(occupied) / bands;
    };
    auto const full = positions / slots;
    unsigned const period = 16 / std::gcd(16u, slots);
    long double result = 1;
    if (full >= period)
    {
        for (unsigned i = 0; i < period; ++i) result *= quiet(i, slots);
        if (full >= 2 * period) result = std::pow(result, full / period);
    }
    for (unsigned i = 0; i < full % period; ++i) result *= quiet(i, slots);
    if (positions % slots) result *= quiet(unsigned(full % period), unsigned(positions % slots));
    return result;
}
struct FarmingIdleEstimate
{
    long double quiet = 0, standby = 0, starts_per_day = 0, mean_quiet_seconds = 0;
};
inline FarmingIdleEstimate farming_idle_estimate(FarmingConfig const& config, long double quiet)
{
    // Four successive 16-point windows share a challenge. Treat an active
    // challenge as busy throughout. Only count complete quiet intervals and
    // the part of the first sleeping interval left after the idle timer.
    FarmingIdleEstimate result;
    result.quiet = quiet;
    long double const period = 64 * config.challenge_seconds;
    if (quiet > 0 && quiet < 1) result.mean_quiet_seconds = period / (1 - quiet);
    if (!config.standby_seconds || quiet <= 0 || quiet >= 1) return result;
    long double const delay = config.standby_seconds / period;
    long double const asleep = std::pow(quiet, std::floor(delay) + 1);
    result.standby = asleep * (1 - (1 - quiet) * (delay - std::floor(delay)));
    result.starts_per_day = (86400 / period) * asleep * (1 - quiet);
    return result;
}

inline FarmingAssessment farming_assess(FarmingConfig const& config, std::vector<FarmingDestination> const& destinations,
    std::vector<FarmingDrivePlan> const& layouts, std::vector<std::vector<uint16_t>> const& file_members,
    uint64_t planning_memory_limit = 64ull * 1024 * 1024)
{
    farming_detail::validate(config, destinations);
    farming_detail::PlanningMemory memory{planning_memory_limit};
    return farming_detail::assess(config, destinations, layouts, &file_members, memory);
}
inline FarmingAdjustments farming_adjustments(FarmingConfig const& config, std::vector<FarmingDestination> const& destinations,
    std::vector<FarmingDrivePlan> const& layouts, std::vector<std::vector<uint16_t>> const& file_members,
    uint64_t planning_memory_limit = 64ull * 1024 * 1024, std::span<FarmingConfig const> cohort_configs = {},
    bool cohort_costs = true, unsigned maximum_evaluations = 32)
{
    using namespace farming_detail;
    validate(config, {});
    farming_require(maximum_evaluations && maximum_evaluations <= 1024, "invalid farming adjustment work bound");
    PlanningMemory memory{planning_memory_limit};
    memory.add(64 * 1024 + sizeof(FarmingAdjustment) * 5); memory.add(product(destinations.size(), 1024));
    auto const prepared = assessment_topology(topology(destinations), layouts);
    FarmingAdjustments result; result.alternatives.reserve(5);
    auto evaluate = [&](FarmingConfig const& proposed)
    {
        ++result.evaluations;
        return assess(proposed, destinations, layouts, &file_members, memory, &prepared, cohort_configs, cohort_costs);
    };
    auto available = [&]
    {
        if (result.evaluations < maximum_evaluations) return true;
        result.search_limited = true; return false;
    };
    auto retain = [&](FarmingAdjustmentKind kind, FarmingConfig proposed, FarmingAssessment assessment)
    {
        auto remaining = farming_requirements(proposed, assessment);
        result.alternatives.push_back({kind, std::move(proposed), std::move(assessment), remaining});
    };
    result.baseline = evaluate(config); result.requirements = farming_requirements(config, result.baseline);
    if (result.requirements.memory_limited && available())
    {
        auto proposed = config; proposed.memory_bytes = result.requirements.memory_bytes;
        auto assessed = evaluate(proposed);
        if (assessed.reader_memory_bytes <= proposed.memory_bytes) retain(FarmingAdjustmentKind::memory, proposed, std::move(assessed));
    }
    if (result.requirements.eligible_limited && available())
    {
        auto proposed = config; proposed.max_eligible_families_per_resource = result.requirements.eligible_families_per_resource;
        auto assessed = evaluate(proposed);
        if (assessed.max_eligible_families_per_resource <= proposed.max_eligible_families_per_resource)
            retain(FarmingAdjustmentKind::eligible_families, proposed, std::move(assessed));
    }
    if (result.requirements.deadline_limited && !result.requirements.overflow && available())
    {
        auto proposed = config; proposed.deadline_seconds = result.requirements.response_seconds;
        auto assessed = evaluate(proposed);
        if (assessed.response_bound_seconds <= proposed.deadline_seconds) retain(FarmingAdjustmentKind::deadline, proposed, std::move(assessed));
    }
    if ((!result.requirements.deadline_limited && !result.requirements.cadence_limited) || result.requirements.overflow) return result;
    uint64_t files = 0;
    for (auto const& lane : file_members) add(files, lane.size());
    lookup_parallelism(config, files, evaluate, available, retain);
    return result;
}
inline FarmingPlan farming_plan(FarmingConfig const& config, std::vector<FarmingDestination> const& destinations,
    uint64_t planning_memory_limit = 64ull * 1024 * 1024, std::span<FarmingDrivePlan const> frozen = {},
    FarmingConstruction const& construction = {}, std::optional<FarmingMemberRange> calibrated_members = {},
    bool compare_harvester = false)
{
    using namespace farming_detail;
    validate(config, destinations);
    farming_require(frozen.size() <= destinations.size(), "saved farming layout exceeds destination count");
    farming_require(construction.lanes.size() == destinations.size() || (construction.lanes.empty() && !construction.file_bytes),
        "construction limits differ from the destination count");
    bool const auto_k28 = pos2gpu::plot_format::k28_layout(config.k) && !config.group_members_override;
    farming_require(!auto_k28 || !calibrated_members ||
        (calibrated_members->minimum && calibrated_members->minimum <= calibrated_members->maximum),
        "invalid farming calibration member range");
    bool const sampled = calibrated_members && calibrated_members->minimum < calibrated_members->maximum;
    auto const publication = [&](size_t lane) { return construction.lanes.empty() ? FarmingConstruction::Lane{} : construction.lanes[lane]; };
    auto const file_limit = [&](size_t lane)
    {
        auto const& destination = destinations[lane];
        auto limit = uint16_t(std::min<uint64_t>(file_member_limit(config, destination), publication(lane).max_members));
        if (construction.file_bytes && destination.max_file_bytes != UINT64_MAX)
            limit = uint16_t(largest_fitting_extent(limit, [&](uint64_t members)
                { return construction.file_bytes(uint16_t(members)) <= destination.max_file_bytes; }));
        return limit;
    };
    PlanningMemory memory{planning_memory_limit};
    // The per-lane working allowance includes selected/seed/retained-original
    // layouts, the search's chosen layout and topology/sweep scratch.
    memory.add(64 * 1024); memory.add(product(destinations.size(), 1024));
    auto topology_value = topology(destinations, frozen.size());
    auto known_hdd = [&](size_t lane)
    {
        auto const& device = topology_value.resources[topology_value.resource[lane]].storage;
        return auto_k28 && config.collection_order == FarmingCollectionOrder::consecutive && farming_known_hdd(device);
    };
    auto idle_lane = [&](size_t lane)
    {
        auto const& device = topology_value.resources[topology_value.resource[lane]].storage;
        return auto_k28 && farming_idle_target(config, device) && std::max(filter(config, false), filter(config, true)) > 4;
    };
    auto policy_sizing = [&](size_t lane)
    {
        return !sampled && (idle_lane(lane) || (known_hdd(lane) &&
            (config.objective == FarmingObjective::energy || config.objective == FarmingObjective::latency)));
    };
    uint64_t schedule = 0;
    for (auto const& layout : frozen)
    {
        farming_require(layout.schedule < UINT64_MAX, "farming schedule exhausted");
        schedule = std::max(schedule, layout.schedule + 1);
    }
    unsigned const slots_limit = 1u << std::min({8u, filter(config, false), filter(config, true)});
    uint16_t const slots = config.collection_order == FarmingCollectionOrder::fixed ? 1 : config.collection_slots_override ? config.collection_slots_override : uint16_t(slots_limit);
    // More distinct metas can only merge mutually exclusive family demand;
    // expected work and memory are unchanged. The full nonalias schedule
    // therefore dominates smaller automatic schedules and leaves growth room.
    std::vector<std::shared_ptr<std::vector<FarmingDrivePlan>>> tables(destinations.size());
    std::vector<FarmingDrivePlan> selected(destinations.size());
    auto const by_files = [](auto const& a, auto const& b) { return a.files < b.files; };
    auto const search_key = [&](FarmingDrivePlan const& entry)
    {
        // Similar lanes can share a balanced count or a fixed cadence even
        // when their terminal files use different amounts of capacity.
        bool const cadence = auto_k28 && entry.fixed_members;
        return std::pair{cadence, cadence ? uint64_t(entry.group_members) : entry.files};
    };
    uint64_t generated = 0;
    bool sampled_tables = false;
    // Link equal independent tables while looking them up. Searching all
    // remaining lanes for each new table is quadratic on mixed farms.
    struct TableLanes { size_t first, last; };
    std::map<std::pair<FarmingDestination, FarmingConstruction::Lane>, TableLanes> table_by_destination;
    std::vector<size_t> next_equal(destinations.size(), destinations.size());
    for (size_t lane = 0; lane < destinations.size(); ++lane)
    {
        if (lane < frozen.size())
        {
            memory.add(sizeof(FarmingDrivePlan) + 128);
            tables[lane] = std::make_shared<std::vector<FarmingDrivePlan>>(1, frozen[lane]);
            selected[lane] = frozen[lane];
            continue;
        }
        size_t before = lane;
        if (topology_value.lanes[lane] == 1)
        {
            auto shape = destinations[lane]; shape.resource = UINT64_MAX;
            auto& group = table_by_destination.try_emplace(std::pair{shape, publication(lane)}, TableLanes{lane, lane}).first->second;
            before = group.first;
            if (before != lane) { next_equal[group.last] = lane; group.last = lane; }
        }
        farming_require(schedule <= UINT64_MAX - topology_value.resource[lane], "farming schedule exhausted");
        if (before != lane) tables[lane] = tables[before];
        else
        {
            auto destination = destinations[lane];
            auto const range = farming_auto_member_range(destination, calibrated_members);
            uint64_t maximum = destination.max_groups;
            if (topology_value.lanes[lane] > slots)
            {
                // Sparse interleaving assigns each local file a distinct
                // family, which need not start at family zero. Bound the
                // occupied count here; assessment checks the cross-lane union.
                maximum = std::min(maximum, config.max_eligible_families_per_resource);
            }
            else if (config.max_eligible_families_per_resource <= UINT64_MAX / slots)
            {
                uint64_t const positions = config.max_eligible_families_per_resource * slots;
                maximum = std::min(maximum, positions > topology_value.ranks[lane] ?
                    ceiling(positions - topology_value.ranks[lane], topology_value.lanes[lane]) : 0);
            }
            auto const available = std::min(destination.max_total_members,
                uint64_t(std::min(static_cast<long double>(UINT64_MAX - 1), std::floor(destination.capacity_bytes / member_bytes(config)))));
            maximum = std::min(maximum, available);
            // A construction limit can leave some capacity unused. Credit only
            // the members that fit the file count admitted on this resource.
            if (publication(lane).max_members != UINT16_MAX && !config.group_members_override) destination.max_groups = maximum;
            auto const per_file = file_limit(lane);
            auto width_limit = auto_k28 ? std::min(per_file, range.maximum) : per_file;
            // A 20 TB HDD needs more than 256 files at 73 members. Widen
            // only when the drive's non-aliasing schedule is the constraint.
            // An explicit file count or calibrated range still limits the job.
            bool const widen = auto_k28 && farming_hdd_sizing(destination) && !sampled &&
                config.collection_order != FarmingCollectionOrder::fixed && maximum && maximum < destinations[lane].max_groups &&
                maximum < ceiling(available, range.maximum);
            if (widen)
            {
                auto const opening = maximum > 1 && publication(lane).first_members < ceiling(available, maximum);
                auto const needed = ceiling(available - (opening ? publication(lane).first_members : 0), maximum - opening);
                width_limit = uint16_t(std::min<uint64_t>(per_file, needed));
            }
            // Wider files can put all the lookups for a disk into fewer
            // challenge windows. Respect measured ranges and every file,
            // construction and harvester limit, including the first grant.
            bool const wide = policy_sizing(lane);
            if (wide) width_limit = per_file;
            if (auto_k28 && (!farming_hdd_sizing(destination) || widen || wide))
            {
                // Even a fully cached group alone on an idle harvester pays
                // the serial member-chain cost. Round outwards at the deadline.
                auto const chain_limit = std::ceil(std::min(config.deadline_seconds, config.challenge_seconds) /
                    config.chain_seconds_per_member);
                width_limit = uint16_t(std::min<long double>(width_limit, std::max(1.0L, chain_limit)));
            }
            auto const cadences = auto_k28 && maximum ? std::min<uint64_t>({width_limit, publication(lane).first_members, available}) : 0;
            auto fixed = [&](FarmingConfig const& sizing, FarmingDestination trial, uint16_t width)
            {
                uint64_t count = 0;
                if (construction.file_bytes)
                {
                    trial.max_total_members = construction_extent(construction, lane, trial, trial.max_groups, width, true);
                    if (width) count = ceiling(trial.max_total_members, width);
                }
                else count = fixed_count(sizing, trial, width);
                return candidate(sizing, trial, count, slots, topology_value.ranks[lane], topology_value.lanes[lane], width);
            };
            auto const work_left = maximum_candidates - generated;
            auto const candidates_fit = (memory.limit - memory.used) / (2 * sizeof(FarmingDrivePlan));
            bool const sampled_lane = !config.group_members_override && (maximum > maximum_files ||
                maximum > work_left || cadences > work_left - maximum ||
                maximum >= candidates_fit || cadences >= candidates_fit - maximum);
            std::vector<uint64_t> counts, widths;
            if (sampled_lane)
            {
                sampled_tables = true;
                counts = sampled_counts(maximum, {fixed_count(config, destination, per_file), fixed_count(config, destination, width_limit),
                    fixed_count(config, destination, range.minimum), fixed_count(config, destination, range.maximum),
                    fixed_count(config, destination, default_k28_group_members), slots});
                widths = sampled_counts(cadences, {range.minimum, range.maximum, default_k28_group_members, width_limit});
            }
            PlanningReservation sample_memory(memory, (counts.capacity() + widths.capacity()) * sizeof(uint64_t));
            auto const table_limit = config.group_members_override ? 1 : sampled_lane ? uint64_t(counts.size()) : maximum;
            generated += std::min(work_left, table_limit);
            memory.add((table_limit + 1) * sizeof(FarmingDrivePlan) + 128);
            tables[lane] = std::make_shared<std::vector<FarmingDrivePlan>>(); auto& table = *tables[lane]; table.reserve(size_t(table_limit + 1));
            if (config.group_members_override)
            {
                auto value = fixed(config, destination, per_file);
                if (value.files) table.push_back(value);
            }
            else for (uint64_t i = 0; i < table_limit; ++i)
            {
                auto const count = sampled_lane ? counts[size_t(i)] : i + 1;
                auto trial = destination;
                if (construction.file_bytes) trial.max_total_members = construction_extent(construction, lane, destination, count, width_limit, false);
                auto value = candidate(config, trial, count, slots, topology_value.ranks[lane], topology_value.lanes[lane], per_file, publication(lane).first_members);
                if (value.files && value.group_members <= width_limit) table.push_back(value);
            }
            if (cadences)
            {
                // Preserve a full cadence when balancing every file would move
                // all groups out of range for the sake of one short tail.
                auto trial = destination; trial.max_groups = maximum;
                auto sizing = config;
                auto const choices = sampled_lane ? uint64_t(widths.size()) : cadences;
                for (uint64_t i = 0; i < choices; ++i)
                {
                    auto const width = sampled_lane ? widths[size_t(i)] : i + 1;
                    if (generated < maximum_candidates) ++generated;
                    sizing.group_members_override = uint16_t(width);
                    auto value = fixed(sizing, trial, uint16_t(width));
                    if (!value.files || value.total_members < width) continue;
                    if (table.size() == table.capacity())
                    {
                        auto const previous = table.capacity();
                        auto const capacity = std::min(previous * 2, size_t(table_limit + choices + 1));
                        memory.add(capacity * sizeof(FarmingDrivePlan)); table.reserve(capacity);
                        memory.used -= previous * sizeof(FarmingDrivePlan);
                    }
                    table.push_back(value);
                    // A storage-limited cadence keeps the same extent until
                    // the file count changes. In one family a wider cadence
                    // only raises the largest lookup and shortens its tail.
                    // Retain the first width on either side of the sampled floor.
                    if (!sampled_lane && (sampled || wide || !farming_hdd_sizing(destination)) && !construction.file_bytes &&
                        value.families == 1 && value.total_members < value.files * width)
                    {
                        auto const last = width < range.minimum ? std::min(cadences, uint64_t(range.minimum) - 1) : cadences;
                        i += largest_fitting_extent(last - width,
                            [&](uint64_t offset) { return fixed_count(config, trial, uint16_t(width + offset)) == value.files; });
                    }
                }
            }
            if (table.empty()) table.push_back(candidate(config, destination, 0, slots, topology_value.ranks[lane], topology_value.lanes[lane]));
            for (auto& value : table) value.schedule = schedule + topology_value.resource[lane];
        }
        auto const& table = *tables[lane];
        selected[lane] = auto_k28 ? *std::max_element(table.begin(), table.end(), by_files) : table.back();
        selected[lane].schedule = schedule + topology_value.resource[lane];
    }
    // Candidate file counts change, but their physical resources and saved
    // identity schedules stay fixed throughout the search.
    auto const assessment = assessment_topology(topology_value, selected);
    // Count each physical resource once. Interleaved folders can leave
    // holes in the schedule, so charge even unoccupied positions up to the
    // last file. Never assume independent quiet intervals for sibling paths.
    std::vector<size_t> idle_lanes;
    for (size_t lane = frozen.size(); lane < selected.size(); ++lane)
        if (idle_lane(lane)) idle_lanes.push_back(lane);
    std::vector<uint64_t> positions(topology_value.resources.size());
    auto const idle_score = [&](std::vector<FarmingDrivePlan> const& layouts)
    {
        for (auto lane : idle_lanes)
        {
            auto const& layout = layouts[lane];
            auto& extent = positions[topology_value.resource[lane]];
            if (layout.files) extent = std::max(extent, layout.resource_file(layout.files - 1) + 1);
        }
        long double standby = 0, starts = 0, quiet = 0;
        for (auto lane : idle_lanes)
        {
            auto& extent = positions[topology_value.resource[lane]];
            if (!extent) continue;
            for (auto bits : {filter(config, false), filter(config, true)})
            {
                auto const forecast = farming_idle_estimate(config, farming_quiet_fraction(layouts[lane], extent, bits));
                standby += forecast.standby;
                starts += forecast.starts_per_day;
                quiet += forecast.quiet;
            }
            extent = 0;
        }
        return std::tuple{standby, -starts, quiet};
    };
    using SizingCost = std::tuple<uint64_t, uint64_t, uint64_t>;
    auto const lane_sizing_cost = [&](size_t lane, FarmingDrivePlan const& layout) -> SizingCost
    {
        if (!farming_hdd_sizing(destinations[lane]) ||
            (policy_sizing(lane) && config.objective != FarmingObjective::automatic)) return {};
        auto const range = farming_auto_member_range(destinations[lane], calibrated_members);
        uint64_t smaller = 0, distance = 0;
        bool in_range = false, short_tail = false;
        layout.member_runs([&](uint64_t begin, uint64_t end, uint16_t members)
        {
            if (!begin && layout.opening_members) return;
            if (members < range.minimum)
            {
                short_tail = end == layout.files;
                add(smaller, (end - begin - short_tail) * members);
            }
            else
            {
                in_range = true;
                if (!sampled)
                    add(distance, (end - begin) * unsigned(std::abs(int(members) - default_k28_group_members)));
            }
        });
        return {in_range ? smaller : layout.total_members, in_range && short_tail, distance};
    };
    auto const sizing_cost = [&](std::vector<FarmingDrivePlan> const& layouts)
    {
        uint64_t outside = 0, tails = 0, distance = 0;
        for (size_t lane = frozen.size(); lane < layouts.size(); ++lane)
        {
            auto const [members, tail, delta] = lane_sizing_cost(lane, layouts[lane]);
            add(outside, members); add(tails, tail); add(distance, delta);
        }
        return std::tuple{outside, tails, distance};
    };
    // One more *estimated* member can come just from amortizing the index
    // differently. Rank equally full disks together, without crediting a
    // short layout, changing the actual member count or exceeding a limit.
    auto capacity_score = [&](size_t lane, FarmingDrivePlan const& layout)
    {
        if (!policy_sizing(lane) || construction.file_bytes || !layout.files) return layout.total_members;
        auto const bytes = member_bytes(config);
        long double const overhead = group_overhead(config);
        auto const& storage = destinations[lane];
        auto const available = std::floor(storage.capacity_bytes / bytes);
        if (layout.total_members * bytes + layout.files * overhead + bytes <= storage.capacity_bytes)
            return layout.total_members;
        return std::min(storage.max_total_members, uint64_t(available));
    };
    auto const response_reserve = std::min(config.deadline_seconds, config.challenge_seconds) / 2;
    // With at most one shared-ID lookup and adequate response headroom,
    // another nonempty layout can only tie the automatic priorities that
    // precede sizing. Use the same bound for individual and joint searches.
    auto sizing_first = [&](FarmingAssessment const& current)
    {
        if (config.objective != FarmingObjective::automatic) return idle_lanes.empty();
        return current.max_eligible_families_per_resource == 1 &&
            (idle_lanes.empty() || current.response_bound_seconds <= response_reserve);
    };
    // Compare certified capacity before layout preferences and reader work.
    auto prefer = [&](FarmingAssessment const& a, std::vector<FarmingDrivePlan> const& left,
        FarmingAssessment const& b, std::vector<FarmingDrivePlan> const& right)
    {
        if ((construction.file_bytes || auto_k28) && a.feasible && b.feasible)
        {
            uint64_t first = 0, second = 0;
            for (size_t lane = 0; lane < left.size(); ++lane)
            { add(first, capacity_score(lane, left[lane])); add(second, capacity_score(lane, right[lane])); }
            if (first != second) return first > second;
            if (auto_k28)
            {
                if (config.objective == FarmingObjective::automatic)
                {
                    // Use a second independent ID only if one cannot serve
                    // the same capacity. A shared ID with distinct masked
                    // indices needs at most one lookup per signage point.
                    if (a.max_eligible_families_per_resource != b.max_eligible_families_per_resource)
                        return a.max_eligible_families_per_resource < b.max_eligible_families_per_resource;
                    if (!idle_lanes.empty())
                    {
                        if ((a.response_bound_seconds > response_reserve || b.response_bound_seconds > response_reserve) &&
                            a.response_bound_seconds != b.response_bound_seconds)
                            return a.response_bound_seconds < b.response_bound_seconds;
                    }
                }
                auto const x = sizing_cost(left), y = sizing_cost(right);
                if (x != y) return x < y;
                if (!idle_lanes.empty())
                {
                    auto const first_score = idle_score(left), second_score = idle_score(right);
                    if (first_score != second_score) return first_score > second_score;
                }
                if (!idle_lanes.empty() && a.response_bound_seconds != b.response_bound_seconds)
                    return a.response_bound_seconds < b.response_bound_seconds;
            }
        }
        return better(config, a, b);
    };
    FarmingPlan result;
    auto best = assess(config, destinations, selected, nullptr, memory, &assessment); ++result.candidates_evaluated;
    bool comparison_limited = false;
    auto search = [&](std::vector<size_t> const& unit)
    {
        auto chosen = selected;
        bool improved = false;
        for (auto const& option : *tables[unit.front()])
        {
            if (result.candidates_evaluated == maximum_candidates) { comparison_limited = true; break; }
            if (unit.size() == 1)
            {
                auto const lane = unit.front();
                ++result.candidates_evaluated;
                // Only this lane changes. Against a feasible layout, a loss
                // on either leading objective cannot be offset by faster reads.
                auto const& current = chosen[lane];
                if (best.feasible && (construction.file_bytes || auto_k28))
                {
                    auto const capacity = capacity_score(lane, option), held = capacity_score(lane, current);
                    if (capacity < held) continue;
                    // A nonempty alternative cannot improve on one family.
                    // Within the automatic response reserve, sizing wins ties.
                    if (auto_k28 && option.files && sizing_first(best) && capacity == held &&
                        lane_sizing_cost(lane, option) > lane_sizing_cost(lane, current)) continue;
                }
                selected[lane] = option;
                selected[lane].schedule = schedule + topology_value.resource[lane];
                if (same_forecast(selected[lane], current)) continue;
            }
            else
            {
                // A complete match overwrites every lane in the unit. No
                // partial assignment is assessed or copied into the winner.
                bool matched = true;
                auto const key = search_key(option);
                for (auto lane : unit)
                {
                    // Equal drives share their candidate table. Only different
                    // capacities or policies need a lookup by count and width.
                    if (tables[lane] == tables[unit.front()]) selected[lane] = option;
                    else
                    {
                        auto const& table = *tables[lane];
                        auto found = std::lower_bound(table.begin(), table.end(), key,
                            [&](auto const& entry, auto const& value) { return search_key(entry) < value; });
                        if (found == table.end() || search_key(*found) != key) { matched = false; break; }
                        selected[lane] = *found;
                    }
                    selected[lane].schedule = schedule + topology_value.resource[lane];
                }
                if (!matched) continue;
                ++result.candidates_evaluated;
            }
            auto proposed = assess(config, destinations, selected, nullptr, memory, &assessment);
            if (prefer(proposed, selected, best, chosen)) { best = std::move(proposed); chosen = selected; improved = true; }
        }
        selected = std::move(chosen);
        return improved;
    };
    std::vector<size_t> independent;
    for (size_t lane = frozen.size(); lane < destinations.size(); ++lane)
        if (topology_value.lanes[lane] == 1 && tables[lane]->front().files) independent.push_back(lane);
    auto coordinates = [&]
    {
        bool improved;
        do
        {
            improved = false;
            for (size_t lane = frozen.size(); lane < destinations.size(); ++lane)
                if (tables[lane]->size() > 1 && search({lane})) improved = true;
        } while (improved);
    };
    // Match each lane's capacity forecast at a common file count. Small
    // capacity differences must not split a nearly identical fleet onto
    // a dominated coordinate-search plateau.
    // Keep fixed lanes in a common-count search when another lane has
    // alternatives. A unit with no alternatives is already assessed.
    auto variable_lane = [&](size_t lane) { return tables[lane]->size() > 1; };
    if (independent.size() > 1 && std::any_of(independent.begin(), independent.end(), variable_lane)) search(independent);
    std::vector<bool> swept(destinations.size());
    bool initial_improved = false, initial_coordinates = true;
    for (size_t lane = frozen.size(); lane < destinations.size(); ++lane)
        if (topology_value.lanes[lane] != 1) initial_coordinates = false;
    for (size_t first = frozen.size(); first < destinations.size(); ++first)
    {
        if (swept[first] || topology_value.lanes[first] != 1 || !variable_lane(first)) continue;
        std::vector<size_t> unit;
        for (size_t next = first; next < destinations.size(); next = next_equal[next])
        { unit.push_back(next); swept[next] = true; }
        if (unit.size() != 1) initial_coordinates = false;
        // A homogeneous fleet just completed this exact joint search.
        if (!initial_improved && unit.size() > 1 && unit == independent) continue;
        if (search(unit)) initial_improved = true;
    }
    // An unchanged sweep of singleton independent tables is already a
    // complete coordinate pass. Joint/shared-resource sweeps still need
    // the ordinary individual refinement.
    if (initial_improved || !initial_coordinates) coordinates();
    if (config.reader != FarmingReader::stateless && config.index_cache_bytes)
    {
        auto seed = selected; uint64_t files = 0;
        for (size_t lane = 0; lane < destinations.size(); ++lane)
        {
            if (lane >= frozen.size())
            {
                auto const& table = *tables[lane];
                seed[lane] = auto_k28 ? *std::min_element(table.begin(), table.end(), by_files) : table.front();
                seed[lane].schedule = schedule + topology_value.resource[lane];
            }
            add(files, seed[lane].files);
        }
        // Cold and fully cached layouts have a discontinuous service cost.
        // A descent from the minimum nonempty file counts can cross the warm
        // boundary that single-lane moves from a cold layout cannot reach.
        // This additional bounded descent does not establish a global optimum.
        if (seed != selected && files && static_cast<long double>(files) * farming_index_bytes(config.reader, config.k) <= config.index_cache_bytes &&
            result.candidates_evaluated < maximum_candidates)
        {
            auto original = selected; auto previous = best;
            selected = std::move(seed);
            best = assess(config, destinations, selected, nullptr, memory, &assessment); ++result.candidates_evaluated;
            coordinates();
            if (!prefer(best, selected, previous, original)) { selected = std::move(original); best = std::move(previous); }
        }
    }
    // Changing two drives together can win even after every individual move
    // loses, particularly at a shared reader-cache boundary. Check the full
    // product of the generated choices whenever it fits the work allowance.
    struct LaneBound { uint64_t members = 0; SizingCost sizing{}; };
    std::vector<LaneBound> bounds(tables.size());
    bool const rank_capacity = best.feasible && (construction.file_bytes || auto_k28);
    bool minimum_sizing = auto_k28 && rank_capacity && sizing_first(best);
    uint64_t allowed_loss = 0;
    for (size_t lane = frozen.size(); lane < tables.size() && rank_capacity; ++lane)
    {
        auto& bound = bounds[lane];
        for (auto const& option : *tables[lane])
        {
            auto const members = capacity_score(lane, option);
            if (members < bound.members) continue;
            auto const cost = auto_k28 ? lane_sizing_cost(lane, option) : SizingCost{};
            if (members > bound.members || cost < bound.sizing) bound = {members, cost};
        }
        add(allowed_loss, bound.members - capacity_score(lane, selected[lane]));
        if (minimum_sizing) minimum_sizing = lane_sizing_cost(lane, selected[lane]) == bound.sizing;
    }
    // A feasible incumbent at the independent capacity and sizing optima
    // makes every individually inferior choice irrelevant to the farm.
    auto competitive = [&](size_t lane, FarmingDrivePlan const& option)
    {
        auto const& bound = bounds[lane];
        return !rank_capacity || (bound.members - capacity_score(lane, option) <= allowed_loss &&
            (!minimum_sizing || allowed_loss || lane_sizing_cost(lane, option) == bound.sizing));
    };
    std::vector<size_t> variable;
    uint64_t combinations = 1;
    auto const available = (maximum_candidates - result.candidates_evaluated) / std::max<size_t>(1, destinations.size());
    for (size_t lane = frozen.size(); lane < tables.size(); ++lane)
    {
        auto const choices = uint64_t(std::count_if(tables[lane]->begin(), tables[lane]->end(),
            [&](auto const& option) { return competitive(lane, option); }));
        if (choices > 1)
        {
            variable.push_back(lane);
            combinations = combinations > available / choices ? available + 1 : combinations * choices;
        }
    }
    bool const single_drive = destinations.size() - frozen.size() <= 1 && !comparison_limited;
    result.all_layout_combinations = !sampled_tables && (single_drive || variable.empty() || combinations <= available);
    if (!single_drive && !variable.empty() && combinations <= available)
    {
        auto trial = selected;
        auto visit = [&](auto&& self, size_t depth) -> void
        {
            if (depth == variable.size())
            {
                auto proposed = assess(config, destinations, trial, nullptr, memory, &assessment);
                ++result.candidates_evaluated;
                if (prefer(proposed, trial, best, selected)) { best = std::move(proposed); selected = trial; }
                return;
            }
            auto const lane = variable[depth];
            for (auto const& option : *tables[lane])
            {
                if (!competitive(lane, option)) continue;
                trial[lane] = option;
                trial[lane].schedule = schedule + topology_value.resource[lane];
                self(self, depth + 1);
            }
        };
        try { visit(visit, 0); }
        catch (FarmingResourceError const&)
        {
            // A more expensive optional combination cannot invalidate a
            // previously assessed feasible layout under the same budget.
            if (!best.feasible) throw;
            result.all_layout_combinations = false;
        }
    }
    // Each retained lane is checked once more as the exact proposed forecast.
    best = assess(config, destinations, selected, nullptr, memory, &assessment);
    if (!*result.all_layout_combinations && rank_capacity && !sampled_tables)
    {
        uint64_t additional = 0;
        for (size_t lane = frozen.size(); lane < tables.size(); ++lane)
        {
            // The ranking score can round away index overhead. Only count
            // members that actually fit in a candidate layout.
            uint64_t maximum = selected[lane].total_members;
            for (auto const& layout : *tables[lane]) maximum = std::max(maximum, layout.total_members);
            add(additional, maximum - selected[lane].total_members);
        }
        result.additional_members_upper_bound = additional;
    }
    result.set_assessment(config, std::move(best));
    result.destinations = std::move(selected);
    result.index_bytes = farming_index_bytes(config.reader, config.k);
    // No empty layout may conceal a nonempty requested destination.
    for (size_t lane = 0; lane < destinations.size(); ++lane)
        if (!result.destinations[lane].files && destinations[lane].max_groups && destinations[lane].max_total_members &&
            destinations[lane].capacity_bytes >= member_bytes(config) + group_overhead(config))
        {
            result.feasible = false;
            if (!file_member_limit(config, destinations[lane]) ||
                (construction.file_bytes && construction.file_bytes(1) > destinations[lane].max_file_bytes)) {
                result.reason = "the destination's " + std::to_string(destinations[lane].max_file_bytes) +
                    "-byte file-size limit is too small for one k" + std::to_string(config.k) + " member";
                break;
            }
            result.reason = "no plot group fits the file size and simultaneous lookup limits. Check --group-members and --farming-max-eligible-groups";
        }
    if (result.feasible && frozen.empty() && !construction.file_bytes)
    {
        // Compare with the selected layout, not the search seed. An existing
        // file can grow even if there is no room or permission for a new one.
        std::vector<FarmingDrivePlan> larger;
        auto const member = member_bytes(config);
        long double const overhead = group_overhead(config);
        for (size_t lane = 0; lane < destinations.size(); ++lane)
        {
            auto const& storage = destinations[lane];
            auto const& held = result.destinations[lane];
            if (!held.files || held.total_members >= storage.max_total_members) continue;
            auto const left = storage.capacity_bytes - (held.total_members * member + held.files * overhead);
            if (left < member) continue;
            bool const another_file = held.files < storage.max_groups && left >= member + overhead;
            FarmingDrivePlan const* more = nullptr;
            if (auto_k28)
                for (auto const& option : *tables[lane])
                    if (option.total_members > held.total_members && (another_file || option.files <= held.files) &&
                        (!more || std::tie(option.files, option.total_members) > std::tie(more->files, more->total_members)))
                        more = &option;
            if (!another_file && !more) continue;
            ++result.destinations_with_unused_space;
            result.estimated_unused_bytes += std::min(UINT64_MAX - result.estimated_unused_bytes, uint64_t(left));
            if (more)
            {
                if (larger.empty()) larger = result.destinations;
                larger[lane] = *more;
                larger[lane].schedule = held.schedule;
            }
        }
        if (!larger.empty())
        {
            auto evaluate = [&](FarmingConfig const& candidate)
            { return assess(candidate, destinations, larger, nullptr, memory, &assessment); };
            try
            {
                auto rejected = evaluate(config);
                if (!rejected.feasible)
                {
                    result.larger_layout = FarmingLayoutLimit{layout_members(larger), std::move(rejected), {}};
                    if (compare_harvester)
                        result.larger_layout->reader = compare_reader(config, result.larger_layout->assessment, larger, evaluate);
                }
            }
            catch (FarmingResourceError const&)
            {
                // An optional example cannot invalidate the admitted layout.
            }
        }
    }
    result.planning_memory_bytes = memory.peak;
    if (auto_k28 && result.feasible)
        for (size_t lane = frozen.size(); lane < destinations.size(); ++lane)
        {
            auto const& layout = result.destinations[lane];
            auto const& storage = destinations[lane];
            auto const width = layout.group_members;
            if (!layout.files || width < std::min(file_limit(lane), farming_auto_member_range(storage, calibrated_members).maximum) ||
                layout.total_members != layout.files * width - (layout.opening_members ? width - layout.opening_members : 0) ||
                layout.total_members >= storage.max_total_members) continue;
            bool const family_full = (layout.resource_lanes > slots ? layout.files : layout.family(layout.files)) >= config.max_eligible_families_per_resource;
            if (layout.files != storage.max_groups && !family_full) continue;
            if (construction.file_bytes ? construction_extent(construction, lane, storage, layout.files + 1, width, false) > layout.total_members :
                (layout.files + 1) * static_cast<long double>(group_overhead(config)) + (layout.total_members + 1) * member_bytes(config) <= storage.capacity_bytes)
            { result.group_count_limited = true; break; }
        }
    return result;
}

// A new job without a declared reader limit starts with one lookup per
// resource. Preserve explicit budgets and saved grants. A wider search may
// recover capacity when the group size, file system or filter limits it.
inline FarmingPlan plan_farming_lookups(FarmingConfig& config, std::vector<FarmingDestination> const& destinations,
    bool automatic, uint64_t memory_limit, std::span<FarmingDrivePlan const> frozen = {},
    FarmingConstruction const& construction = {}, std::optional<FarmingMemberRange> sampled = {},
    bool compare_harvester = false)
{
    auto best = farming_plan(config, destinations, memory_limit, frozen, construction, sampled, compare_harvester);
    if (!automatic || !pos2gpu::plot_format::k28_layout(config.k) || !frozen.empty() || config.collection_order != FarmingCollectionOrder::consecutive)
        return best;
    auto trial = config;
    while (best.max_eligible_families_per_resource > trial.max_eligible_families_per_resource ||
           (best.feasible && best.group_count_limited &&
            best.max_eligible_families_per_resource == trial.max_eligible_families_per_resource))
    {
        // Fixed widths already tell us exactly how many lookups can coincide.
        // For flexible widths expand only while each step fits more members.
        auto& limit = trial.max_eligible_families_per_resource;
        if (best.max_eligible_families_per_resource > limit) limit = best.max_eligible_families_per_resource;
        else if (limit <= UINT64_MAX / 2) limit *= 2;
        else break;
        auto const retained = farming_detail::product(best.destinations.capacity(), sizeof(FarmingDrivePlan));
        if (retained >= memory_limit) break;
        FarmingPlan next;
        try { next = farming_plan(trial, destinations, memory_limit - retained, frozen, construction, sampled, compare_harvester); }
        catch (FarmingResourceError const&) { if (best.feasible) break; throw; }
        if (!next.feasible)
        {
            if (!best.feasible && !next.reason.empty())
                best.reason = "Allowing up to " + std::to_string(limit) +
                    " group lookups per storage resource would still exceed the farming limits. " + next.reason;
            break;
        }
        if (best.feasible && farming_detail::layout_members(next.destinations) <= farming_detail::layout_members(best.destinations)) break;
        next.planning_memory_bytes = std::max(best.planning_memory_bytes, next.planning_memory_bytes + retained);
        farming_detail::add(next.candidates_evaluated, best.candidates_evaluated);
        best = std::move(next);
        config.max_eligible_families_per_resource = std::max<uint64_t>(1, best.max_eligible_families_per_resource);
    }
    return best;
}
}
