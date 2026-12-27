#include "host/GroupFarming.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
using namespace group_grow;
void check(bool value, char const* message)
{
    if (!value)
    {
        throw std::runtime_error(message);
    }
}
template <class Error = std::runtime_error, class Function>
void rejects(Function function, char const* message)
{
    bool caught = false;
    try
    {
        function();
    }
    catch (Error const&)
    {
        caught = true;
    }
    check(caught, message);
}
FarmingDestination hdd(uint64_t capacity = 18000000000000ull)
{
    FarmingDestination value;
    value.capacity_bytes = capacity;
    value.known_device = true;
    return value;
}
std::vector<std::vector<uint16_t>> extents(std::vector<FarmingDrivePlan> const& plans)
{
    std::vector<std::vector<uint16_t>> result(plans.size());
    for (size_t lane = 0; lane < plans.size(); ++lane)
    {
        for (uint64_t file = 0; file < plans[lane].files; ++file)
        {
            result[lane].push_back(plans[lane].file_members(file));
        }
    }
    return result;
}
struct Job
{
    size_t lane;
    uint64_t file;
    unsigned members;
    long double arrival = 0;
    unsigned cpu_pattern = 4;
};
struct Observed
{
    long double tail = 0;
    uint64_t late = 0, members = 0;
};
// Independent scheduler: scan active readers for each completion. Cold readers
// read/parse the header, read/decode the index, then read/decode four chunks.
// Chunk CPU work is interleaved, including final chaining in its declared total.
// No policy family sweep or scheduling inequalities are reused here.
Observed simulate(FarmingConfig const& config, std::vector<FarmingDestination> const& destinations,
                  std::vector<Job> const& jobs, uint64_t files,
                  std::span<FarmingConfig const> configs = {}, std::span<uint64_t const> lane_files = {})
{
    struct Device
    {
        long double bandwidth, latency, transfer = 0;
        std::vector<long double> slots;
    };
    struct Running
    {
        size_t job;
        unsigned stage;
        long double time;
        uint64_t sequence;
    };
    std::vector<size_t> resources(destinations.size());
    std::vector<Device> devices;
    for (size_t lane = 0; lane < destinations.size(); ++lane)
    {
        size_t before = lane;
        for (size_t other = 0; other < lane; ++other)
        {
            if (destinations[lane].resource != UINT64_MAX &&
                destinations[lane].resource == destinations[other].resource)
            {
                before = other;
                break;
            }
        }
        auto const profile = farming_storage_profile(destinations[lane]);
        resources[lane] = before == lane ? devices.size() : resources[before];
        if (before == lane)
        {
            devices.push_back(
                {profile.read_bytes_per_second, profile.read_latency_seconds, 0,
                 std::vector<long double>(std::min(config.lookup_workers, profile.read_concurrency))});
        }
        else
        {
            auto& shared = devices[resources[lane]];
            shared.bandwidth = std::min(shared.bandwidth, profile.read_bytes_per_second);
            shared.latency = std::max(shared.latency, profile.read_latency_seconds);
            shared.slots.resize(std::min<size_t>(shared.slots.size(), profile.read_concurrency));
        }
    }
    long double indexes = files * std::ldexp(8.0L, config.k - 6);
    if (!configs.empty())
    {
        check(configs.size() == destinations.size() && configs.size() == lane_files.size(),
              "independent cohort reader count differs");
        indexes = 0;
        for (size_t lane = 0; lane < configs.size(); ++lane)
        {
            indexes += lane_files[lane] * std::ldexp(8.0L, configs[lane].k - 6);
        }
    }
    bool const warm = config.reader == FarmingReader::cached && indexes <= config.index_cache_bytes;
    std::vector<long double> cores(std::min(config.harvester_cores, config.lookup_workers));
    std::vector<Running> running;
    uint64_t sequence = 0;
    size_t next = 0;
    long double now = 0;
    auto schedule = [&](Running& active, unsigned stage)
    {
        auto const& job = jobs[active.job];
        auto const& parameters = configs.empty() ? config : configs[job.lane];
        long double const entries = std::ldexp(1.0L, parameters.k - 6);
        long double end;
        if (stage & 1)
        {
            long double cost;
            if (stage < 4)
            {
                cost = entries * parameters.index_seconds_per_entry * (stage == 1 ? 0.1L : 0.9L);
            }
            else
            {
                unsigned const chunk = (stage - 5) / 2;
                long double const share = job.cpu_pattern == 4       ? 0.25L
                                          : job.cpu_pattern == chunk ? 0.85L
                                                                     : 0.05L;
                cost = job.members * parameters.chain_seconds_per_member * share;
            }
            auto core = std::min_element(cores.begin(), cores.end());
            end = *core = std::max(now, *core) + cost;
        }
        else
        {
            long double const bytes = stage == 0   ? 306
                                      : stage == 2 ? entries * parameters.compressed_index_bytes_per_entry
                                                   : 64 * (parameters.k + 1.45L) / 8 * job.members;
            auto& device = devices[resources[job.lane]];
            auto slot = std::min_element(device.slots.begin(), device.slots.end());
            end = std::max(std::max(now, *slot) + device.latency, device.transfer) + bytes / device.bandwidth;
            *slot = device.transfer = end;
        }
        active.stage = stage;
        active.time = end;
        active.sequence = sequence++;
    };
    Observed result;
    while (next < jobs.size() || !running.empty())
    {
        while (running.size() < config.lookup_workers && next < jobs.size() && jobs[next].arrival <= now)
        {
            Running active{next++, 0, 0, 0};
            schedule(active, warm ? 4 : 0);
            running.push_back(active);
        }
        auto event =
            std::min_element(running.begin(), running.end(), [](Running const& a, Running const& b)
                             { return std::tie(a.time, a.sequence) < std::tie(b.time, b.sequence); });
        if (running.size() < config.lookup_workers && next < jobs.size() &&
            (event == running.end() || jobs[next].arrival < event->time))
        {
            now = jobs[next].arrival;
            continue;
        }
        check(event != running.end(), "independent readers deadlocked");
        now = event->time;
        if (event->stage < 11)
        {
            schedule(*event, event->stage + 1);
            continue;
        }
        auto const job = jobs[event->job];
        result.tail = std::max(result.tail, now - job.arrival);
        result.members += job.members;
        if (now - job.arrival > config.deadline_seconds)
        {
            result.late += job.members;
        }
        running.erase(event);
    }
    return result;
}
std::vector<Job> adversarial(std::vector<FarmingDestination> const& destinations,
                             std::vector<FarmingDrivePlan> const& layouts,
                             std::vector<std::vector<uint16_t>> const& counts)
{
    std::map<std::tuple<size_t, uint64_t, uint64_t>, Job> families;
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        size_t resource = lane;
        for (size_t other = 0; other < lane; ++other)
        {
            if (destinations[lane].resource != UINT64_MAX &&
                destinations[lane].resource == destinations[other].resource)
            {
                resource = other;
                break;
            }
        }
        for (size_t file = 0; file < counts[lane].size(); ++file)
        {
            auto key = std::make_tuple(resource, layouts[lane].schedule, layouts[lane].family(file));
            Job job{lane, file, counts[lane][file]};
            auto found = families.find(key);
            if (found == families.end() || found->second.members < job.members)
            {
                families[key] = job;
            }
        }
    }
    std::vector<Job> jobs;
    for (auto const& item : families)
    {
        jobs.push_back(item.second);
    }
    return jobs;
}
FarmingAssessment forecast(FarmingConfig const& config, std::vector<FarmingDestination> const& drives,
                           std::vector<FarmingDrivePlan> const& plans)
{
    farming_detail::PlanningMemory memory{64ull * 1024 * 1024};
    return farming_detail::assess(config, drives, plans, nullptr, memory);
}
FarmingAssessment forecast_cohorts(FarmingConfig const& config, std::vector<FarmingDestination> const& drives,
                                   std::vector<FarmingDrivePlan> const& plans, std::span<FarmingConfig const> configs,
                                   bool costs = true)
{
    farming_detail::PlanningMemory memory{64ull * 1024 * 1024};
    auto counts = extents(plans);
    return farming_detail::assess(config, drives, plans, &counts, memory, nullptr, configs, costs);
}
void test_layout_and_limits()
{
    FarmingDrivePlan p;
    p.total_members = 100;
    p.files = 6;
    p.group_members = 17;
    p.collection_slots = 4;
    check(p.file_members(4) == 16 && p.file_members(9) == 17, "forecast balance/extension target changed");
    check(p.collection(0) == 0 && p.collection(1) == 128 && p.family(4) == 1, "collection/family mapping changed");
    p.fixed_members = true;
    check(p.file_members(5) == 15, "fixed terminal forecast did not clip");
    p.resource_lanes = 2;
    auto q = p;
    q.resource_rank = 1;
    std::set<std::pair<uint64_t, uint8_t>> used;
    for (uint64_t file = 0; file < 9; ++file)
    {
        check(used.emplace(p.family(file), p.collection(file)).second, "left identity repeats");
        if (file < 4)
        {
            check(used.emplace(q.family(file), q.collection(file)).second, "shared identity repeats");
        }
    }
    rejects([&] { p.family(UINT64_MAX); }, "ordinal overflow accepted");
    for (unsigned bits = 0; bits <= 8; ++bits)
    {
        FarmingDrivePlan schedule;
        schedule.collection_bits = uint8_t(bits);
        schedule.collection_slots = uint16_t(1u << bits);
        std::set<unsigned> masked;
        for (unsigned slot = 0; slot < schedule.collection_slots; ++slot)
        {
            check(masked.insert(schedule.collection(slot) & ((1u << bits) - 1)).second,
                  "distinct metas alias after the forecast filter");
        }
        schedule.consecutive_collections = true;
        schedule.collection_base = 254;
        for (unsigned file = 0; file < 512; ++file)
            check(schedule.collection(file) == uint8_t(254 + file) && schedule.family(file) == file / schedule.collection_slots,
                "sequential collection wrap changed the number or reused a family slot");
    }
    FarmingConfig numbered;
    numbered.group_members_override = 1;
    numbered.collection_order = FarmingCollectionOrder::consecutive;
    numbered.collection_override = 1;
    auto first_disk = hdd(), second_disk = hdd();
    first_disk.resource = 0; second_disk.resource = 1;
    first_disk.max_groups = second_disk.max_groups = 50;
    auto separate = farming_plan(numbered, {first_disk, second_disk});
    check(separate.feasible && separate.destinations.size() == 2, "two-disk numbered plan was refused");
    for (auto const& disk : separate.destinations) {
        check(disk.files == 50 && disk.collection_period() == 256, "per-drive limit changed the numbered collection schedule");
        for (unsigned i = 0; i < 50; ++i) check(disk.collection(i) == i + 1, "a separate disk skipped a collection");
    }
    second_disk.resource = first_disk.resource;
    auto shared = farming_plan(numbered, {first_disk, second_disk});
    for (unsigned i = 0; i < 50; ++i)
        check(shared.destinations.at(0).collection(i) == 2*i+1 && shared.destinations.at(1).collection(i) == 2*i+2,
            "two directories on one disk received overlapping collections");
    FarmingConfig c;
    c.collection_slots_override = 16;
    c.future_filter_bits = 3;
    rejects([&] { farming_plan(c, {hdd()}); }, "future collection alias accepted");
    c = {};
    c.strength = 17;
    check(farming_filter_bits(c) == 13 && farming_filter_bits(c, true) == 13,
          "future strength/cap order changed");
    c = {};
    rejects<FarmingResourceError>([&] { farming_plan(c, {hdd()}, 1); }, "planning budget ignored");
    c.cpu_work_weight = 0;
    rejects([&] { farming_plan(c, {hdd()}); }, "zero work weight accepted");
    c = {};
    c.group_members_override = 2;
    auto fixed = farming_plan(c, {hdd()});
    check(!fixed.feasible && fixed.destinations[0].files > 256 &&
              fixed.max_eligible_families_per_resource > 1,
          "fixed size silently truncates requested fill");
    auto bounded = hdd();
    bounded.max_total_members = 10;
    auto limited = farming_plan(c, {bounded});
    check(limited.feasible && limited.destinations[0].total_members == 10, "explicit member limit ignored");
    bounded.max_total_members = UINT64_MAX;
    bounded.max_groups = 5;
    check(farming_plan(c, {bounded}).feasible, "explicit group limit ignored");
    c.group_members_override = 4;
    auto exact = farming_plan(c, {hdd(4957667840ull)});
    check(exact.feasible && exact.destinations[0].files == 2 && exact.destinations[0].total_members == 5,
          "exact terminal one-member capacity boundary was excluded");
    auto fat = hdd(16ull << 30);
    fat.max_file_bytes = UINT32_MAX;
    fat.max_groups = 2;
    fat.max_total_members = 16;
    auto wide = fat;
    wide.max_file_bytes = INT64_MAX;
    for (uint16_t limit : {0, 8}) {
        c.group_members_override = limit;
        auto plan = farming_plan(c, {fat, wide});
        auto const& narrow = plan.destinations[0];
        check(plan.feasible && narrow.files == 2 && narrow.total_members == 8 && narrow.group_bytes <= UINT32_MAX &&
                  plan.destinations[1].total_members == 16 && plan.destinations[1].group_bytes > UINT32_MAX,
              "a destination file-size limit lost usable space or restricted a different filesystem");
    }
    fat.max_file_bytes = 1024;
    auto too_small = farming_plan(c, {fat});
    check(!too_small.feasible && too_small.reason.find("1024-byte file-size limit") != std::string::npos,
          "a filesystem too small for one group did not report its file-size limit");
    c = {};
    auto empty = hdd(0);
    check(farming_plan(c, {empty}).feasible, "empty capacity is not harmless");

    auto drive = hdd();
    drive.max_total_members = 16;
    drive.max_groups = 4;
    FarmingConstruction::Lane const construction_limits[] = {{1}, {}};
    auto mixed = farming_plan(c, {drive, drive}, 64ull << 20, {}, {construction_limits});
    check(mixed.feasible && mixed.destinations[0].files == 4 && mixed.destinations[0].total_members == 4 &&
              mixed.destinations[1].total_members == 16 && mixed.destinations[1].group_members > 1,
          "a one-member writer bound changed the extent on a different destination or escaped the group limit");
    drive.max_total_members = drive.max_groups = 1024;
    auto reader_limited = farming_plan(c, {drive}, 64ull << 20, {}, {std::span(construction_limits, 1)});
    check(reader_limited.feasible && reader_limited.destinations[0].files == 256 && reader_limited.destinations[0].total_members == 256,
          "one-member construction did not respect the reader's collection and family limits");

    // A Rice boundary makes 92-member k18 groups exceed the modeled chunk
    // code even though 93-member groups fit. Both sizes occur in a balanced
    // fill; fixed layouts can encounter the same boundary in their last file.
    c.k = 18; c.harvester_cores = c.lookup_workers = 1;
    check(!farming_detail::shape(c, 92) && farming_detail::shape(c, 93),
          "chunk-code boundary fixture changed");
    auto large = hdd(uint64_t(farming_detail::member_bytes(c) * 20000));
    auto legal = farming_plan(c, {large});
    check(legal.feasible && legal.destinations[0].files &&
              farming_assess(c, {large}, legal.destinations, extents(legal.destinations)).feasible,
          "automatic layout failed to skip an unencodable balanced remainder");
    c.group_members_override = 93; large.max_total_members = 185;
    auto invalid_tail = farming_plan(c, {large});
    check(!invalid_tail.feasible && !invalid_tail.destinations[0].files,
          "fixed layout accepted an unencodable terminal remainder or silently truncated the fill");
    large.max_total_members = 182;
    auto valid_tail = farming_plan(c, {large});
    check(valid_tail.feasible && valid_tail.destinations[0].total_members == 182 &&
              farming_assess(c, {large}, valid_tail.destinations, extents(valid_tail.destinations)).feasible,
          "fixed layout rejected a legal terminal remainder at the chunk-code boundary");
    c.group_members_override = 2;
    for (unsigned k : {18, 28})
    {
        c.k = uint8_t(k);
        uint64_t const prorated = k == 18 ? 1924685 : 2977117364;
        uint64_t const exact = k == 18 ? 1928909 : 2981311796;
        for (auto capacity : {prorated - 1, prorated, exact - 1, exact, exact + 1})
        {
            auto const target = hdd(capacity);
            auto const files = farming_detail::fixed_count(c, target, 2);
            auto const suffix = farming_detail::candidate(c, target, files, 256, 0, 1);
            auto const fresh = farming_plan(c, {target});
            check(fresh.feasible && fresh.destinations.front() == suffix && files == (capacity < exact ? 1 : 2) &&
                suffix.total_members == (capacity < exact ? 2 : 3) && suffix.file_members(files - 1),
                "a fixed-width suffix charged only part of its last index or lost a fitting member");
            if (capacity < exact)
                check(!farming_detail::candidate(c, target, 2, 256, 0, 1).files,
                    "a fixed-width candidate accepted an empty terminal file");
        }
    }
}
void test_farming_idle()
{
    // Enumerate actual masked challenges, including wrap, a partial last
    // family and indices that alias only under a later filter.
    FarmingDrivePlan schedule;
    schedule.consecutive_collections = true;
    for (auto bits : {3u, 4u, 5u, 7u, 8u, 9u, 13u})
        for (auto start : {0, 1, 15, 254})
            for (auto slots : {7, 16, 31, 256})
            {
                schedule.collection_base = uint8_t(start);
                schedule.collection_offset = 1;
                schedule.collection_slots = uint16_t(slots);
                auto const mask = (1u << bits) - 1;
                long double expected = 1;
                for (unsigned family = 0; family < 18; ++family)
                {
                    std::set<unsigned> hashes;
                    unsigned const count = family == 17 ? slots / 2 : slots;
                    for (unsigned file = 0; file < count; ++file)
                        for (unsigned point = 0; point < 16; ++point)
                            hashes.insert((schedule.collection(family * slots + file) ^ point) & mask);
                    expected *= 1 - static_cast<long double>(hashes.size()) / (mask + 1);
                    auto const actual = farming_quiet_fraction(schedule, family * slots + count, bits);
                    check(std::abs(expected - actual) < 1e-14L, "idle forecast disagrees with the masked Chia filter");
                }
            }
    FarmingConfig c;
    c.collection_order = FarmingCollectionOrder::consecutive;
    c.filter_bits = c.future_filter_bits = 8;
    auto const timer = farming_idle_estimate(c, 0.5L);
    check(timer.mean_quiet_seconds == 1200 && timer.standby == 0.1875L && timer.starts_per_day == 18,
        "standby estimate treated correlated signage points as independent");
    auto const disk = hdd(20000000000000ull);
    auto choose = [&](FarmingObjective objective)
    {
        c.objective = objective;
        auto result = farming_plan(c, {disk});
        check(result.feasible && result.destinations.front().families == 1, "new policy exceeded the lookup limits");
        return result;
    };
    auto const latency = choose(FarmingObjective::latency);
    auto const energy = choose(FarmingObjective::energy);
    auto const idle = choose(FarmingObjective::idle);
    auto const automatic = choose(FarmingObjective::automatic);
    auto const& layout = automatic.destinations.front();
    check(layout.group_members == 80 && layout.files == 256 && idle.destinations.front().files == 16 &&
        farming_quiet_fraction(layout, layout.files, 8) == 0 &&
        latency.response_bound_seconds <= automatic.response_bound_seconds &&
        automatic.response_bound_seconds < c.deadline_seconds / 2 &&
        idle.response_bound_seconds > c.deadline_seconds / 2 &&
        energy.dynamic_work_seconds_per_sp < idle.dynamic_work_seconds_per_sp,
        "idle, automatic, latency and energy policies did not trade response time for quiet intervals or less work");
    auto const larger = farming_plan(c, {hdd(24000000000000ull)});
    check(larger.feasible && larger.response_bound_seconds < c.deadline_seconds / 2 &&
        larger.destinations.front().total_members > 24280, "index rounding consumed the automatic lookup reserve");
    auto const storage_limited = farming_plan(c, {disk}, 64ull << 20, {}, {}, FarmingMemberRange{71, 73});
    check(storage_limited.group_count_limited && storage_limited.destinations.front().group_members == 73,
        "idle policy exceeded the reader calibration");
    {
        auto adaptive = c;
        auto const measured = plan_farming_lookups(adaptive, {disk}, true, 64ull << 20, {}, {}, FarmingMemberRange{71, 73});
        check(measured.feasible && !measured.group_count_limited && adaptive.max_eligible_families_per_resource == 2 &&
            measured.destinations.front().group_members == 72 && measured.destinations.front().total_members > 20230,
            "calibrated widths lost capacity when two lookups fit");
        for (unsigned bits : {8u, 7u})
        {
            auto fixed = c;
            fixed.future_filter_bits = uint8_t(bits);
            fixed.group_members_override = 72;
            auto const peak = bits == 8 ? 2 : 3;
            auto const strict = plan_farming_lookups(fixed, {disk}, false, 64ull << 20);
            check(!strict.feasible && fixed.max_eligible_families_per_resource == 1,
                "changed an explicit lookup cap");
            auto const admitted = plan_farming_lookups(fixed, {disk}, true, 64ull << 20);
            check(admitted.feasible && fixed.max_eligible_families_per_resource == unsigned(peak) &&
                admitted.destinations.front().files == 282 && admitted.destinations.front().group_members == 72 &&
                admitted.max_eligible_families_per_resource == unsigned(peak), "automatic lookup budget did not match the filter");
            auto const& plan = admitted.destinations.front();
            auto const slots = 1u << bits;
            check(plan.family(slots - 1) != plan.family(slots) && plan.collection(slots) % slots == plan.collection(0),
                "reused a masked collection index with the same group ID");
            fixed.max_eligible_families_per_resource = 1;
            fixed.deadline_seconds = admitted.response_bound_seconds / 2;
            auto const too_slow = plan_farming_lookups(fixed, {disk}, true, 64ull << 20);
            check(!too_slow.feasible && too_slow.reason.find("deadline") != std::string::npos &&
                fixed.max_eligible_families_per_resource == 1, "relaxed an infeasible lookup budget");
        }
    }
    c.standby_seconds = 0;
    check(farming_plan(c, {disk}).destinations.front().group_members == 80, "disabled timer still optimized for standby");
    c.wake_ms = 1500;
    rejects([&]{ (void)farming_plan(c, {disk}); }, "accepted a wake penalty with standby disabled");
    c.standby_seconds = 900;
    auto const slower = farming_plan(c, {disk});
    check(slower.feasible && slower.response_bound_seconds >= automatic.response_bound_seconds + 1.499L,
        "automatic policy ignored wake latency");
    c.wake_ms = 0;
    auto const fleet = farming_plan(c, std::vector<FarmingDestination>(8, disk));
    check(fleet.feasible && fleet.response_bound_seconds <= c.deadline_seconds / 2 &&
        fleet.response_bound_seconds > automatic.response_bound_seconds, "automatic policy ignored simultaneous lookups on other drives");
    c.wake_ms = 1500;
    c.group_members_override = 128;
    auto const explicit_plan = farming_plan(c, {disk});
    auto const& fixed = explicit_plan.destinations.front();
    check(explicit_plan.feasible && fixed.group_members == 128 && farming_quiet_fraction(fixed, fixed.files, 8) == 0.375L,
        "idle planning changed an explicit width or its predicted activity");
    c.wake_ms = 8000;
    auto ssd = disk; ssd.nonrotating = true;
    check(!farming_plan(c, {disk}).feasible && farming_plan(c, {ssd}).feasible, "wake admission charged the wrong media");
    auto const counts = extents(explicit_plan.destinations);
    check(!farming_assess(c, {disk}, explicit_plan.destinations, counts).feasible, "live admission lost the wake cost");
    auto older = c; older.wake_ms = 0; older.index_seconds_per_entry *= 2;
    farming_detail::PlanningMemory memory{64ull << 20};
    auto const cohort = farming_detail::assess(c, {disk}, explicit_plan.destinations, &counts, memory, nullptr, std::span(&older, 1));
    check(!cohort.feasible && cohort.reason.find("8000 ms") != cohort.reason.npos, "cohort lookup omitted wake latency");
    c.wake_ms = 0; c.group_members_override = 0;
    auto unknown = disk; unknown.known_device = false;
    check(farming_plan(c, {unknown}).destinations.front().group_members == 80, "assumed standby for an unknown drive");
    auto const solid = farming_plan(c, {ssd});
    c.objective = FarmingObjective::idle;
    check(farming_plan(c, {ssd}).destinations == solid.destinations, "idle changed a solid-state layout");
    c.future_filter_bits = 4;
    auto const reduced = farming_plan(c, {disk});
    check(reduced.feasible && reduced.destinations.front().files == 16 &&
        !farming_quiet_fraction(reduced.destinations.front(), 16, 4), "narrow filter invented an idle period");
}
void test_automatic_sizing_priority()
{
    FarmingConfig config;
    config.objective = FarmingObjective::automatic;
    config.collection_order = FarmingCollectionOrder::consecutive;
    auto drive = hdd(); drive.max_total_members = 144;
    std::vector<FarmingDestination> drives(16, drive);
    auto const fleet = farming_plan(config, drives);
    auto const live = farming_assess(config, drives, fleet.destinations, extents(fleet.destinations));
    check(fleet.feasible && fleet.response_bound_seconds <= config.deadline_seconds / 2 &&
        live.response_bound_seconds == fleet.response_bound_seconds &&
        std::all_of(fleet.destinations.begin(), fleet.destinations.end(), [](auto const& layout)
        { return layout.files == 2 && layout.group_members == 72 && layout.total_members == 144; }),
        "automatic sizing lost the preferred width within the lookup reserve");

    auto balanced = fleet.destinations.front();
    balanced.fixed_members = false;
    auto fixed = balanced;
    fixed.fixed_members = true;
    check(farming_detail::same_forecast(fixed, balanced) && farming_detail::same_forecast(balanced, fixed) &&
        farming_detail::same_forecast(fixed, fixed), "a uniform forecast needs only one farm assessment");
    ++fixed.schedule;
    check(!farming_detail::same_forecast(fixed, balanced), "a different collection schedule needs its own assessment");
    --fixed.schedule;
    fixed.files = balanced.files = 3;
    fixed.total_members = balanced.total_members = 214;
    balanced.opening_members = 70;
    check(!farming_detail::same_forecast(balanced, fixed), "an opening group changed the forecast");
    balanced.opening_members = 0;
    check(!farming_detail::same_forecast(fixed, balanced) && !farming_detail::same_forecast(balanced, fixed),
        "a partial final group cannot stand in for balanced sizing");

    auto narrow = config; narrow.collection_slots_override = 1; narrow.max_eligible_families_per_resource = 2;
    auto const fewer = farming_plan(narrow, {drive});
    check(fewer.feasible && fewer.max_eligible_families_per_resource == 1 && fewer.destinations.front().group_members == 144,
        "automatic sizing preferred the nominal width over a single lookup");

    // Only two or three files fit every member at the sampled widths.
    // Put the response reserve between their bounds so the shorter groups win.
    drive.capacity_bytes = farming_detail::size(drive.max_total_members * farming_detail::member_bytes(config)) +
        3 * farming_detail::group_overhead(config);
    auto const nominal = farming_plan(config, {drive}, 64ull << 20, {}, {}, default_k28_member_range);
    auto const shorter = farming_assess(config, {drive}, nominal.destinations, {{48, 48, 48}});
    config.deadline_seconds = nominal.response_bound_seconds + shorter.response_bound_seconds;
    auto const timely = farming_plan(config, {drive}, 64ull << 20, {}, {}, default_k28_member_range);
    check(nominal.destinations.front().files == 2 && nominal.response_bound_seconds > config.deadline_seconds / 2 &&
        timely.feasible && timely.response_bound_seconds == shorter.response_bound_seconds &&
        timely.destinations.front().files == 3 && timely.destinations.front().total_members == 144,
        "automatic sizing discarded a shorter group needed for the lookup reserve");
}
void test_reader_capacity_comparison()
{
    FarmingConfig config;
    config.objective = FarmingObjective::automatic;
    config.collection_order = FarmingCollectionOrder::consecutive;
    std::vector<FarmingDestination> drives(64, hdd());
    for (size_t i = 0; i < drives.size(); ++i) drives[i].resource = i;
    auto const original = config;
    auto const baseline = farming_plan(config, drives);
    auto const compared = plan_farming_lookups(config, drives, true, 64ull << 20, {}, {}, {}, true);
    check(baseline.feasible && baseline.larger_layout && !baseline.larger_layout->reader &&
          compared.feasible && compared.larger_layout && compared.larger_layout->reader &&
          config == original && compared.destinations == baseline.destinations &&
          compared.response_bound_seconds == baseline.response_bound_seconds &&
          compared.candidates_evaluated == baseline.candidates_evaluated,
          "the reader example changed the selected layout or was not available on request");
    auto const& larger = *compared.larger_layout;
    auto const& example = *larger.reader;
    check(larger.members > farming_detail::layout_members(compared.destinations) &&
          larger.assessment.response_bound_seconds > config.deadline_seconds &&
          example.response_seconds <= config.deadline_seconds && example.workers > config.lookup_workers,
          "the comparison did not identify a real deadline constraint on the larger layout");
    auto alternative = config;
    alternative.harvester_cores = example.cores;
    alternative.lookup_workers = example.workers;
    alternative.memory_bytes = example.memory_bytes;
    auto const wider = farming_plan(alternative, drives);
    check(wider.feasible && farming_detail::layout_members(wider.destinations) >= larger.members,
          "a fresh plan with the suggested reader could not recover the modeled space");

    // Both layouts have one file. A limit on file count does not prevent
    // widening that file, even if the first candidate was the narrow one.
    config.future_filter_bits = 0;
    config.memory_bytes = 90ull << 20;
    config.lookup_memory_per_member = 40ull << 20;
    auto capped = hdd();
    capped.max_total_members = 4;
    capped.max_file_bytes = farming_detail::size(2 * farming_detail::member_bytes(config) + farming_detail::group_overhead(config));
    auto const single = plan_farming_lookups(config, {capped}, true, 64ull << 20, {}, {}, {}, true);
    check(single.feasible && single.destinations.front().total_members == 1 &&
          single.larger_layout && single.larger_layout->members == 2 && single.larger_layout->reader,
          "a wider file under the same group count was missing from the comparison");
    capped.max_total_members = 1;
    auto const limited = farming_plan(config, {capped});
    check(limited.feasible && !limited.larger_layout, "a member limit was attributed to the harvester");
}
void test_k28_automatic_members()
{
    FarmingConfig config;
    for (auto const [tb, expected] : {std::pair{20, 80}, {24, 95}, {32, 127}})
    {
        auto large = hdd(tb * 1000000000000ull);
        auto automatic = config;
        automatic.objective = FarmingObjective::latency;
        automatic.collection_order = FarmingCollectionOrder::consecutive;
        auto const plan = farming_plan(automatic, {large});
        auto const& layout = plan.destinations.at(0);
        check(plan.feasible && !plan.group_count_limited && layout.group_members == expected &&
            layout.families == 1 && layout.files <= 256 && layout.collection(1) == 1 &&
            layout.total_members * farming_detail::member_bytes(automatic) > large.capacity_bytes * 0.999L,
            "a large HDD lost capacity or admitted concurrent lookups instead of widening its groups");
        auto const sampled = farming_plan(automatic, {large}, 64ull << 20, {}, {}, FarmingMemberRange{71, 73});
        check(sampled.group_count_limited && sampled.destinations.at(0).group_members == 73,
            "the large-drive exception overrode the reader's sampled range");
        automatic.group_members_override = 72;
        auto const fixed = farming_plan(automatic, {large});
        check(fixed.destinations.at(0).group_members == 72, "a large HDD changed an explicit width");
    }
    {
        auto const large = hdd(32000000000000ull);
        auto narrow = config;
        narrow.objective = FarmingObjective::latency;
        narrow.collection_order = FarmingCollectionOrder::consecutive;
        narrow.filter_bits = 5;
        narrow.future_filter_bits = 4;
        auto const limited = farming_plan(narrow, {large});
        check(limited.feasible && limited.group_count_limited && limited.destinations.at(0).files == 16 &&
            limited.response_bound_seconds <= narrow.deadline_seconds,
            "the narrower forecast admitted too many files or exceeded the lookup deadline");
        narrow.strength = 3;
        narrow.filter_bits = 6;
        narrow.future_filter_bits = 5;
        auto const wider = farming_plan(narrow, {large});
        check(wider.feasible && !wider.group_count_limited && wider.destinations.at(0).files == 32 &&
            wider.destinations.at(0).total_members > limited.destinations.at(0).total_members &&
            wider.response_bound_seconds < limited.response_bound_seconds,
            "the planner did not use the extra distinct collections allowed by higher strength");
    }
    auto drive = hdd(512ull << 30);
    drive.max_total_members = 190;
    auto const partial = farming_plan(config, {drive});
    check(partial.feasible && extents(partial.destinations) == std::vector<std::vector<uint16_t>>{{72, 72, 46}},
          "an unmeasured k28 automatic layout did not keep two 72-member groups and its terminal remainder");
    auto const singleton_sample = farming_plan(config, {drive}, 64ull << 20, {}, {}, FarmingMemberRange{1, 1});
    check(singleton_sample.destinations == partial.destinations,
          "a calibration of one size changed the automatic width policy");
    auto flash = drive;
    flash.nonrotating = true;
    auto const ssd = farming_storage_profile(flash);
    auto const nvme = farming_storage_profile(flash, true);
    check(nvme.read_bytes_per_second > ssd.read_bytes_per_second && nvme.read_latency_seconds != ssd.read_latency_seconds &&
          farming_storage_profile(ssd, true) == ssd && farming_storage_profile(nvme) == nvme,
          "transport-specific defaults replaced the storage inputs retained by a saved plan");
    auto const mixed_media = farming_plan(config, {drive, nvme});
    check(mixed_media.feasible && extents(mixed_media.destinations) == std::vector<std::vector<uint16_t>>{{72, 72, 46}, {190}},
          "the HDD sizing preference restricted another drive in a mixed farm");
    auto limited = nvme; limited.capacity_bytes = 16ull << 30; limited.max_file_bytes = UINT32_MAX;
    limited.max_groups = 1;
    auto const one = farming_plan(config, {limited});
    limited.max_groups = 2;
    auto const two = farming_plan(config, {limited});
    check(one.feasible && one.group_count_limited && one.destinations.front().total_members == 4 &&
          two.feasible && two.group_count_limited && two.destinations.front().total_members == 8,
          "a file-size ceiling concealed unused storage behind a group-count limit");
    auto const mixed_sampled = farming_plan(config, {drive, nvme}, 64ull << 20, {}, {}, FarmingMemberRange{71, 73});
    check(mixed_sampled.feasible && mixed_sampled.destinations.back().group_members == 190,
          "the widths in a harvester calibration capped an unrelated solid-state destination");
    std::vector<FarmingDestination> fleet(12, nvme);
    for (size_t i = 0; i < fleet.size(); ++i) { fleet[i].resource = i; fleet[i].max_total_members = 16; }
    auto const bounded = farming_plan(config, fleet);
    check(bounded.feasible && bounded.all_layout_combinations == false && bounded.additional_members_upper_bound == 0,
          "bounded layout search did not recognize when every modeled member already fits");
    auto consecutive = config;
    consecutive.objective = FarmingObjective::automatic;
    consecutive.collection_order = FarmingCollectionOrder::consecutive;
    // The sixteenth member would leave no space for the file header.
    for (size_t i = 0; i < fleet.size(); ++i)
    {
        fleet[i] = hdd(farming_detail::size(16 * farming_detail::member_bytes(consecutive)));
        fleet[i].resource = i;
    }
    auto const full = farming_plan(consecutive, fleet);
    check(full.feasible && full.destinations.front().total_members == 15 && full.additional_members_upper_bound == 0,
          "the search reported space for members that would displace every plot's header");
    auto responsive = config;
    responsive.objective = FarmingObjective::latency;
    auto const lowest_latency = farming_plan(responsive, {ssd});
    check(lowest_latency.feasible && lowest_latency.destinations.front().group_members == 1 &&
          lowest_latency.destinations.front().total_members == flash.max_total_members,
          "a solid-state destination ignored its farming objective or sacrificed farmable capacity");
    auto fixed = config; fixed.group_members_override = partial.destinations.front().group_members;
    auto const replay = farming_detail::candidate(fixed, drive, 3, 256, 0, 1);
    check(replay == partial.destinations.front(), "the reviewed cadence did not replay through the saved layout format");
    drive.max_total_members = 145;
    auto const balanced = farming_plan(config, {drive});
    check(balanced.feasible && extents(balanced.destinations) == std::vector<std::vector<uint16_t>>{{73, 72}},
          "automatic k28 did not rebalance to avoid an extra short file");
    check(balanced.destinations.front() == farming_detail::candidate(config, drive, 2, 256, 0, 1),
          "the reviewed balanced layout did not replay through the saved layout format");

    drive.max_total_members = 120;
    auto const energy = farming_plan(config, {drive}, 64ull << 20, {}, {}, FarmingMemberRange{24, 40});
    config.objective = FarmingObjective::latency;
    auto const latency = farming_plan(config, {drive}, 64ull << 20, {}, {}, FarmingMemberRange{24, 40});
    check(energy.feasible && latency.feasible && extents(energy.destinations) == std::vector<std::vector<uint16_t>>{{40, 40, 40}} &&
          extents(latency.destinations) == std::vector<std::vector<uint16_t>>{{24, 24, 24, 24, 24}} &&
          energy.dynamic_work_seconds_per_sp < latency.dynamic_work_seconds_per_sp &&
          latency.response_bound_seconds < energy.response_bound_seconds,
          "the configured reader objective did not choose among calibrated k28 groups");

    config = {};
    drive.max_total_members = 500; drive.max_groups = 2;
    auto const capped = farming_plan(config, {drive});
    auto const calibrated = farming_plan(config, {drive}, 64ull << 20, {}, {}, FarmingMemberRange{50, 52});
    check(capped.feasible && capped.group_count_limited && extents(capped.destinations) == std::vector<std::vector<uint16_t>>{{73, 73}} &&
          calibrated.feasible && calibrated.group_count_limited && extents(calibrated.destinations) == std::vector<std::vector<uint16_t>>{{52, 52}},
          "the file cap either exceeded the selected range or lost feasible storage membership");
    auto family = drive; family.max_groups = UINT64_MAX;
    config.collection_order = group_grow::FarmingCollectionOrder::fixed;
    auto const one_family = farming_plan(config, {family});
    check(one_family.feasible && one_family.group_count_limited &&
          extents(one_family.destinations) == std::vector<std::vector<uint16_t>>{{73}},
          "the inherited family limit exceeded the automatic k28 range");
    config = {};
    config.group_members_override = 100;
    auto const explicit_width = farming_plan(config, {drive}, 64ull << 20, {}, {}, FarmingMemberRange{50, 52});
    check(explicit_width.feasible && !explicit_width.group_count_limited &&
          extents(explicit_width.destinations) == std::vector<std::vector<uint16_t>>{{100, 100}},
          "automatic sizing changed an explicit k28 group size");

    config = {};
    drive.max_total_members = 148; drive.max_groups = 3;
    FarmingConstruction::Lane opening[] = {{UINT16_MAX, 4096, 8192, 4}};
    auto const first = farming_plan(config, {drive}, 64ull << 20, {},
        {opening, [](uint16_t members) { return (uint64_t(members) << 30) + (8ull << 20); }},
        FarmingMemberRange{71, 72});
    check(first.feasible && first.destinations.front().opening_members == 4 &&
          extents(first.destinations) == std::vector<std::vector<uint16_t>>{{4, 72, 72}},
          "a tightly funded first file prevented ordinary calibrated suffix groups");

    drive.max_total_members = 500; drive.max_groups = 1;
    auto const single = farming_detail::candidate(config, drive, 1, 256, 0, 1, 48);
    config.deadline_seconds = farming_assess(config, {drive}, {single}, {{48}}).response_bound_seconds;
    auto const smaller = farming_plan(config, {drive}, 64ull << 20, {}, {}, FarmingMemberRange{71, 73});
    check(smaller.feasible && !smaller.group_count_limited && extents(smaller.destinations) == std::vector<std::vector<uint16_t>>{{48}},
          "a reader ceiling prevented an earlier feasible group below the sampled range");

    config = {};
    auto const frozen = explicit_width.destinations.front();
    auto old_drive = drive; old_drive.max_groups = 2;
    auto const extended = farming_plan(config, {old_drive, drive}, 64ull << 20, std::span(&frozen, 1), {}, FarmingMemberRange{50, 52});
    check(extended.feasible && extended.destinations.front() == frozen && extended.destinations[1].file_members(0) == 52,
          "the new automatic cap changed a saved assignment or failed to apply to a new one");

    auto capacity = [&](unsigned members, uint64_t resource, bool nonrotating = false)
    {
        auto destination = hdd(uint64_t(std::ceil(farming_detail::member_bytes(config) * members)) + (32ull << 20) + 4096);
        destination.resource = resource; destination.nonrotating = nonrotating;
        return destination;
    };
    std::vector<FarmingDestination> const drives{capacity(190, 7), capacity(145, 7), capacity(143, 8, true)};
    auto const mixed = farming_plan(config, drives);
    auto const counts = extents(mixed.destinations);
    auto const assessed = farming_assess(config, drives, mixed.destinations, counts);
    auto const& a = mixed.destinations[0]; auto const& b = mixed.destinations[1]; auto const& c = mixed.destinations[2];
    check(mixed.feasible && counts == std::vector<std::vector<uint16_t>>{{72, 72, 46}, {73, 72}, {143}} &&
          a.schedule == b.schedule && a.resource_lanes == 2 && b.resource_lanes == 2 &&
          a.resource_rank != b.resource_rank && c.schedule != a.schedule && c.resource_lanes == 1 &&
          assessed.feasible && assessed.max_eligible_families_per_resource == 1 &&
          assessed.response_bound_seconds == mixed.response_bound_seconds,
          "heterogeneous k28 volumes lost capacity, independent sizing or their shared family certificate");
}
void test_adversarial_scheduler()
{
    FarmingConfig c;
    c.deadline_seconds = c.challenge_seconds = 1000;
    c.chain_seconds_per_member = 0.03L;
    c.max_eligible_families_per_resource = 16;
    c.memory_bytes = 4000000000ull;
    auto a = hdd(100000000000ull);
    a.resource = 7;
    a.read_bytes_per_second = 100000000;
    a.read_latency_seconds = 0.02L;
    auto b = a;
    b.read_bytes_per_second = 150000000;
    b.read_latency_seconds = 0.01L;
    auto d = hdd(100000000000ull);
    d.resource = 8;
    d.nonrotating = true;
    std::vector<FarmingDestination> drives{a, b, d};
    std::vector<FarmingDrivePlan> layouts(3);
    for (size_t lane = 0; lane < 3; ++lane)
    {
        layouts[lane].collection_slots = 2;
        layouts[lane].collection_bits = 8;
        layouts[lane].resource_lanes = lane < 2 ? 2 : 1;
        layouts[lane].resource_rank = lane == 1 ? 1 : 0;
        layouts[lane].schedule = lane < 2 ? 0 : 1;
    }
    std::vector<std::vector<uint16_t>> counts{{240, 1, 2, 1, 3}, {1, 2, 1, 2, 1}, {4, 1, 5, 2}};
    // Multiple replacement families outnumber workers. Long and short CPU
    // requests alternate reads/decodes; both cache states and W>C are covered.
    for (auto reader : {FarmingReader::stateless, FarmingReader::cached})
    {
        for (unsigned workers : {1, 2, 4})
        {
            for (unsigned cores : {1, 2, 4})
            {
                c.reader = reader;
                c.lookup_workers = workers;
                c.harvester_cores = cores;
                c.index_cache_bytes = 4000000000ull;
                auto certificate = farming_assess(c, drives, layouts, counts);
                auto jobs = adversarial(drives, layouts, counts);
                for (unsigned order = 0; order < 12; ++order)
                {
                    std::rotate(jobs.begin(), jobs.begin() + 1, jobs.end());
                    if (order & 1)
                    {
                        std::reverse(jobs.begin(), jobs.end());
                    }
                    for (size_t j = 0; j < jobs.size(); ++j)
                    {
                        jobs[j].cpu_pattern = unsigned((j + order) % 5);
                    }
                    auto actual = simulate(c, drives, jobs, 14);
                    check(actual.tail <= certificate.response_bound_seconds,
                          "staged replacement adversary exceeds certificate");
                    if (certificate.feasible)
                    {
                        check(!actual.late, "admitted adversary is late");
                    }
                }
            }
        }
    }
    c = {};
    auto single = farming_plan(c, {hdd(10000000000ull)});
    auto one = extents(single.destinations);
    auto actual =
        simulate(c, {hdd(10000000000ull)}, adversarial({hdd(10000000000ull)}, single.destinations, one),
                 single.destinations[0].files);
    check(single.feasible && std::fabs(single.response_bound_seconds - actual.tail) < 0.000000001L,
          "single family has fabricated queue wait");
    c.deadline_seconds = c.challenge_seconds = 20;
    c.lookup_workers = c.harvester_cores = 2;
    std::vector<FarmingDestination> independent{a, d, hdd(), hdd()};
    std::vector<FarmingDrivePlan> simple(4);
    for (size_t lane = 0; lane < simple.size(); ++lane)
    {
        auto& layout = simple[lane];
        layout.collection_slots = 256;
        layout.collection_bits = 8;
        layout.schedule = lane;
    }
    std::vector<std::vector<uint16_t>> values{{1}, {20}, {3}, {8}};
    auto certificate = farming_assess(c, independent, simple, values);
    auto jobs = adversarial(independent, simple, values);
    do
    {
        check(simulate(c, independent, jobs, 4).tail <= certificate.response_bound_seconds,
              "exhaustive asymmetric admission order exceeds bound");
    } while (std::next_permutation(jobs.begin(), jobs.end(),
                                   [](Job const& x, Job const& y) { return x.lane < y.lane; }));
}
void test_filter_exclusion()
{
    FarmingConfig config;
    for (unsigned files : {1, 10, 36, 71})
    {
        auto layout = farming_detail::candidate(config, hdd(), files, 256, 0, 1);
        check(layout.files == files && layout.families == 1,
              "requested comparison shape lost its shared family");
        for (unsigned bits : {9, 8})
        {
            unsigned const mask = (1u << bits) - 1;
            for (unsigned phase = 0; phase <= mask; ++phase)
            {
                for (unsigned sp = 0; sp < 16; ++sp)
                {
                    unsigned eligible = 0;
                    for (unsigned file = 0; file < files; ++file)
                    {
                        eligible += phase == ((sp ^ layout.collection(file)) & mask);
                    }
                    check(eligible <= 1, "same-family file groups pass the same current/future filter");
                }
            }
        }
    }
}
void test_storage_profiles()
{
    FarmingConfig config;
    auto drive = hdd(20000000000ull);
    auto rotating = farming_plan(config, {drive});
    drive.nonrotating = true;
    auto solid = farming_plan(config, {drive});
    drive.known_device = drive.nonrotating = false;
    auto unknown = farming_plan(config, {drive});
    check(rotating.feasible && solid.feasible && unknown.feasible &&
              solid.response_bound_seconds <= rotating.response_bound_seconds &&
              rotating.response_bound_seconds <= unknown.response_bound_seconds,
          "storage profiles lost their conservative latency ordering");
    check(unknown.max_eligible_families_per_resource == 1,
          "unknown storage bypassed same-resource family exclusion");
}
void test_frozen_expansion()
{
    FarmingConfig config;
    config.k = 18; config.max_eligible_families_per_resource = 4;
    auto a = hdd(64000000), b = a, added = a;
    a.resource = 0; b.resource = 1; added.resource = 2;
    a.max_total_members = b.max_total_members = added.max_total_members = 4;
    auto original = farming_plan(config, {a, b});
    check(original.feasible, "initial expansion fixture is infeasible");
    auto extended = farming_plan(config, {a, b, added}, 64ull << 20, original.destinations);
    check(extended.feasible && extended.destinations[0] == original.destinations[0] &&
        extended.destinations[1] == original.destinations[1], "expansion changed a frozen farming assignment");
    check(extended.destinations[2].schedule > original.destinations[0].schedule &&
        extended.destinations[2].schedule > original.destinations[1].schedule &&
        extended.cpu_work_seconds_per_sp > original.cpu_work_seconds_per_sp,
        "expansion reused a family schedule or omitted existing farm demand");
    added.resource = a.resource;
    auto shared = farming_plan(config, {a, b, added}, 64ull << 20, original.destinations);
    check(shared.feasible && shared.max_eligible_families_per_resource == 2,
        "additional shared-device schedules were not charged independently");
    auto restricted = config; restricted.max_eligible_families_per_resource = 1;
    auto refused = farming_plan(restricted, {a, b, added}, 64ull << 20, original.destinations);
    check(!refused.feasible, "expansion bypassed the combined physical-resource limit");
    b.resource = a.resource;
    auto relocated = farming_assess(config, {a, b}, original.destinations, extents(original.destinations));
    check(relocated.feasible && relocated.max_eligible_families_per_resource == 2,
        "relocated independent families were merged when their disks began sharing I/O");
    auto jobs = adversarial({a, b}, original.destinations, extents(original.destinations));
    check(jobs.size() == 2 && simulate(config, {a, b}, jobs,
        original.destinations[0].files + original.destinations[1].files).tail <= relocated.response_bound_seconds,
        "relocated independent schedules escaped the physical-resource certificate");

    auto together = farming_plan(config, {a, b});
    b.resource = 1;
    auto split = farming_assess(config, {a, b}, together.destinations, extents(together.destinations));
    check(split.feasible && split.max_eligible_families_per_resource == 1 &&
        split.cpu_work_seconds_per_sp == together.cpu_work_seconds_per_sp,
        "relocation split changed the saved identity interleave or omitted existing work");
    auto after_split = farming_plan(config, {a, b, added}, 64ull << 20, together.destinations);
    check(after_split.feasible && after_split.destinations[0] == together.destinations[0] &&
        after_split.destinations[1] == together.destinations[1] &&
        after_split.max_eligible_families_per_resource == 2,
        "expansion after relocation changed frozen assignments or merged independent schedules");
    auto alias = together.destinations;
    alias[1].resource_rank = alias[0].resource_rank;
    rejects([&] { farming_assess(config, {a, b}, alias, extents(alias)); },
        "relocated schedule accepted repeated identity ranks");
    auto exhausted = farming_plan(config, {a}).destinations;
    exhausted[0].schedule = UINT64_MAX - 1;
    b.resource = a.resource; added.resource = 1;
    rejects([&] { farming_plan(config, {a, b, added}, 64ull << 20, exhausted); },
        "reused candidate table bypassed identity schedule exhaustion");
}
void test_chunk_shapes()
{
    FarmingConfig config;
    for (config.k = 18; config.k <= 28; config.k += 2)
    {
        auto const bytes = 8 * (config.k + 1.45L);
        check(farming_detail::member_bytes(config) == std::ldexp(bytes, config.k - 6),
              "forecast member size changed");
        check(farming_detail::lookup_chunk_bytes(config) == 4 * bytes, "forecast lookup size changed");
        for (unsigned members = 1; members <= UINT16_MAX; ++members)
        {
            auto const rice = std::round(std::log2(std::floor(std::sqrt(357.0L * members))));
            auto const center = std::floor(60301.0L * members / 256);
            auto const chunk = 8 * (config.k + 1.45L) * members;
            auto const bits = rice + std::floor(std::fabs(chunk - center) / std::ldexp(1.0L, int(rice))) + 2;
            check(farming_detail::shape(config, members) == (bits <= 64), "modeled chunk boundary changed");
        }
    }
}
void test_extent_admission()
{
    FarmingConfig c;
    auto drive = hdd(50000000000ull);
    auto plan = farming_plan(c, {drive});
    check(plan.feasible, "small farm not certifiable");
    auto counts = extents(plan.destinations);
    auto previous = farming_assess(c, {drive}, plan.destinations, counts);
    for (unsigned step = 0; step < 16; ++step)
    {
        counts[0].push_back(2);
        auto next = farming_assess(c, {drive}, plan.destinations, counts);
        check(next.response_bound_seconds >= previous.response_bound_seconds &&
                  next.dynamic_work_seconds_per_sp >= previous.dynamic_work_seconds_per_sp,
              "extent growth reduced demand");
        previous = next;
    }
    counts[0].resize(257, 2);
    auto exceeded = farming_assess(c, {drive}, plan.destinations, counts);
    check(!exceeded.feasible && exceeded.max_eligible_families_per_resource == 2,
          "extension escaped family admission");
    rejects<FarmingResourceError>([&] { farming_assess(c, {drive}, plan.destinations, counts, 1); },
                                  "live planner budget ignored");
    auto bad = plan.destinations;
    bad[0].collection_base = 1;
    rejects([&] { farming_assess(c, {drive}, bad, counts); }, "changed collection base accepted");
    auto second = drive;
    drive.resource = second.resource = 9;
    auto shared = farming_plan(c, {drive, second});
    auto shared_counts = extents(shared.destinations);
    bad = shared.destinations;
    bad[1].collection_slots = 128;
    rejects([&] { farming_assess(c, {drive, second}, bad, shared_counts); }, "shared schedules alias");
    rejects([&] { farming_plan(c, {drive, second}, 64ull << 20, bad); },
            "frozen shared schedules alias");
    c.reader = FarmingReader::cached;
    c.index_cache_bytes = 8ull * 32 * 1024 * 1024;
    c.memory_bytes = 4000000000ull;
    counts[0].resize(8, 2);
    auto warm = farming_assess(c, {hdd()}, plan.destinations, counts);
    counts[0].push_back(2);
    auto cold = farming_assess(c, {hdd()}, plan.destinations, counts);
    check(cold.response_bound_seconds >= warm.response_bound_seconds, "cache growth reduced bound");
    counts[0].resize(farming_detail::maximum_files + 1, 2);
    auto large = farming_assess(c, {hdd()}, plan.destinations, counts, 1024 * 1024);
    check(large.max_eligible_families_per_resource == 1025, "large extent lost its partial final family");
    bool bounded = false;
    try
    {
        farming_assess(c, {hdd()}, plan.destinations, counts, large.planning_memory_bytes - 1);
    }
    catch (FarmingResourceError const& error)
    {
        bounded = error.memory_budget;
    }
    check(bounded, "a complete large extent escaped its event memory grant");
    c.k = 18;
    farming_assess(c, {hdd()}, plan.destinations, {{93, 93, 93}});
    rejects([&] { farming_assess(c, {hdd()}, plan.destinations, {{93, 92, 93}}); },
            "a larger file in the same family hid an invalid chunk shape");
    c = {};
    c.deadline_seconds = 20;
    c.challenge_seconds = 0.1L;
    auto cadence = farming_assess(c, {hdd()}, plan.destinations, {{2}});
    check(!cadence.feasible && cadence.response_bound_seconds > c.challenge_seconds,
          "response deadline bypassed the no-carry cadence requirement");
    c = {};
    c.chain_seconds_per_member = std::numeric_limits<long double>::max() / 4;
    auto overflow = farming_assess(c, {hdd()}, plan.destinations, {{20}});
    check(!overflow.feasible && !overflow.reason.empty(), "nonfinite service work was admitted");
}
void test_planning_memory_boundaries()
{
    FarmingConfig config;
    config.k = 18;
    auto drive = hdd(64000000);
    drive.max_total_members = 4;
    drive.max_groups = 2;
    for (bool shared : {false, true})
    {
        std::vector<FarmingDestination> drives(16, drive);
        if (shared) for (auto& destination : drives) destination.resource = 7;
        auto original = farming_plan(config, drives);
        auto exact = farming_plan(config, drives, original.planning_memory_bytes);
        check(exact.destinations == original.destinations && exact.feasible == original.feasible &&
                  exact.response_bound_seconds == original.response_bound_seconds &&
                  exact.dynamic_work_seconds_per_sp == original.dynamic_work_seconds_per_sp &&
                  exact.candidates_evaluated == original.candidates_evaluated &&
                  exact.planning_memory_bytes == original.planning_memory_bytes,
              "exact planning memory budget changed the search");
        rejects<FarmingResourceError>([&] { farming_plan(config, drives, original.planning_memory_bytes - 1); },
                                      "planning memory boundary was bypassed");
        auto counts = extents(original.destinations);
        auto live = farming_assess(config, drives, original.destinations, counts);
        auto bounded = farming_assess(config, drives, original.destinations, counts, live.planning_memory_bytes);
        check(bounded.feasible == live.feasible && bounded.response_bound_seconds == live.response_bound_seconds &&
                  bounded.dynamic_work_seconds_per_sp == live.dynamic_work_seconds_per_sp &&
                  bounded.planning_memory_bytes == live.planning_memory_bytes,
              "exact assessment memory budget changed the certificate");
        rejects<FarmingResourceError>([&] {
            farming_assess(config, drives, original.destinations, counts, live.planning_memory_bytes - 1);
        }, "assessment memory boundary was bypassed");
    }
}
void test_cohort_costs()
{
    FarmingConfig shared;
    shared.lookup_workers = 2;
    auto small = shared;
    small.k = 18; small.strength = 4;
    small.chain_seconds_per_member = 0.001L;
    small.index_seconds_per_entry = 0.00000001L;
    small.compressed_index_bytes_per_entry = 2;
    small.lookup_memory_per_member = 512;
    std::vector<FarmingConfig> configs{shared, small, small, small};
    std::vector<FarmingDestination> drives(configs.size(), hdd(10000000000ull));
    std::vector<FarmingDrivePlan> plans;
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        drives[lane].max_total_members = 2; drives[lane].max_groups = 1; drives[lane].resource = lane;
        auto plan = farming_plan(configs[lane], {drives[lane]});
        check(plan.feasible && plan.destinations[0].files == 1, "cohort fixture is infeasible");
        plan.destinations[0].schedule = lane;
        plans.push_back(plan.destinations[0]);
    }
    auto mixed = forecast_cohorts(shared, drives, plans, configs);
    auto uniform_configs = std::vector<FarmingConfig>(configs.size(), shared);
    auto uniform = forecast_cohorts(shared, drives, plans, uniform_configs);
    auto counts = extents(plans);
    auto original = farming_assess(shared, drives, plans, counts);
    check(uniform.feasible == original.feasible && uniform.response_bound_seconds == original.response_bound_seconds &&
              uniform.dynamic_work_seconds_per_sp == original.dynamic_work_seconds_per_sp &&
              uniform.reader_memory_bytes == original.reader_memory_bytes &&
              uniform.planning_memory_bytes == original.planning_memory_bytes,
          "equal-shape cohorts changed the existing certificate");
    auto legacy = forecast_cohorts(shared, drives, plans, configs, false);
    check(legacy.response_bound_seconds == original.response_bound_seconds &&
              legacy.dynamic_work_seconds_per_sp == original.dynamic_work_seconds_per_sp &&
              legacy.reader_memory_bytes == original.reader_memory_bytes,
          "legacy cohort assessment changed its envelope costs");
    check(mixed.feasible && mixed.response_bound_seconds < uniform.response_bound_seconds &&
              mixed.cpu_work_seconds_per_sp < uniform.cpu_work_seconds_per_sp &&
              mixed.io_work_seconds_per_sp < uniform.io_work_seconds_per_sp &&
              mixed.reader_memory_bytes < uniform.reader_memory_bytes,
          "mixed shapes still pay the worst cohort costs throughout the farm");
    long double expected_cpu = 0, expected_io = 0;
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        auto one = forecast_cohorts(shared, {drives[lane]}, {plans[lane]}, std::span(configs).subspan(lane, 1));
        expected_cpu += one.cpu_work_seconds_per_sp; expected_io += one.io_work_seconds_per_sp;
    }
    check(mixed.cpu_work_seconds_per_sp == expected_cpu && mixed.io_work_seconds_per_sp == expected_io,
          "joint expected work changed an individual cohort's filter probability or service cost");
    farming_detail::PlanningMemory forecast_memory{64ull * 1024 * 1024};
    auto projected = farming_detail::assess(shared, drives, plans, nullptr, forecast_memory, nullptr, configs);
    check(projected.feasible == mixed.feasible && projected.response_bound_seconds == mixed.response_bound_seconds &&
              projected.dynamic_work_seconds_per_sp == mixed.dynamic_work_seconds_per_sp &&
              projected.reader_memory_bytes == mixed.reader_memory_bytes,
          "cohort forecast differs from the exact extent assessment");
    shared.memory_bytes = mixed.reader_memory_bytes;
    check(forecast_cohorts(shared, drives, plans, configs).feasible &&
              !forecast_cohorts(shared, drives, plans, uniform_configs).feasible,
          "mixed-shape memory advantage was not usable within the declared budget");
    --shared.memory_bytes;
    auto memory_failure = forecast_cohorts(shared, drives, plans, configs);
    check(!memory_failure.feasible && memory_failure.reason.find(std::to_string(mixed.reader_memory_bytes)) != std::string::npos &&
              memory_failure.reason.find(std::to_string(shared.memory_bytes)) != std::string::npos,
          "joint working-memory failure omitted its requirement or budget");
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        check(forecast_cohorts(shared, {drives[lane]}, {plans[lane]}, std::span(configs).subspan(lane, 1)).feasible,
              "joint memory fixture does not fit individually");
    }
    shared = {};
    shared.harvester_cores = shared.lookup_workers = 1;
    auto joint = forecast_cohorts(shared, drives, plans, configs);
    long double single = 0;
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        auto one = forecast_cohorts(shared, {drives[lane]}, {plans[lane]}, std::span(configs).subspan(lane, 1));
        single = std::max(single, one.response_bound_seconds);
    }
    check(joint.response_bound_seconds > single, "joint CPU/deadline fixture does not share worker demand");
    shared.deadline_seconds = (single + joint.response_bound_seconds) / 2;
    auto deadline_failure = forecast_cohorts(shared, drives, plans, configs);
    check(!deadline_failure.feasible && deadline_failure.reason.find("declared response deadline") != std::string::npos &&
              deadline_failure.reason.find(farming_detail::service_amount(shared.deadline_seconds)) != std::string::npos,
          "joint deadline failure omitted its declared limit");
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        check(forecast_cohorts(shared, {drives[lane]}, {plans[lane]}, std::span(configs).subspan(lane, 1)).feasible,
              "joint deadline fixture does not fit individually");
    }
    shared.deadline_seconds = 20;
    shared.challenge_seconds = (single + joint.response_bound_seconds) / 2;
    auto cadence_failure = forecast_cohorts(shared, drives, plans, configs);
    check(!cadence_failure.feasible && cadence_failure.reason.find("signage-point interval") != std::string::npos,
          "heterogeneous batch escaped the shared signage-point cadence");
    shared = {};
    for (auto& drive : drives) drive.resource = 9;
    auto family_failure = forecast_cohorts(shared, drives, plans, configs);
    check(!family_failure.feasible && family_failure.max_eligible_families_per_resource == configs.size() &&
              family_failure.reason.find("storage resource 9") != std::string::npos &&
              family_failure.reason.find(std::to_string(configs.size())) != std::string::npos,
          "independent cohorts escaped shared-resource family admission");
    shared.max_eligible_families_per_resource = configs.size();
    shared.reader = FarmingReader::cached;
    long double indexes = 0;
    for (auto const& parameters : configs) indexes += std::ldexp(8.0L, parameters.k - 6);
    shared.index_cache_bytes = farming_detail::size(indexes);
    auto warm = forecast_cohorts(shared, drives, plans, configs);
    auto envelope = forecast_cohorts(shared, drives, plans, uniform_configs);
    --shared.index_cache_bytes;
    auto cold = forecast_cohorts(shared, drives, plans, configs);
    check(warm.feasible && warm.response_bound_seconds < cold.response_bound_seconds &&
              warm.cpu_work_seconds_per_sp < cold.cpu_work_seconds_per_sp &&
              warm.cpu_work_seconds_per_sp < envelope.cpu_work_seconds_per_sp &&
              warm.reader_memory_bytes + shared.index_cache_bytes == cold.reader_memory_bytes,
          "shared cache did not use the cohorts' actual expanded index sizes");
    shared.reader = FarmingReader::sparse;
    shared.index_cache_bytes = 16400 + 3 * 32; // One k28 and three k18 files.
    auto const checkpoints = forecast_cohorts(shared, drives, plans, configs);
    --shared.index_cache_bytes;
    auto const evicted = forecast_cohorts(shared, drives, plans, configs);
    shared.index_cache_bytes = 0;
    auto const automatic = forecast_cohorts(shared, drives, plans, configs);
    check(checkpoints.feasible && checkpoints.reader_memory_bytes == automatic.reader_memory_bytes &&
              checkpoints.response_bound_seconds == automatic.response_bound_seconds &&
              checkpoints.reader_memory_bytes < warm.reader_memory_bytes &&
              checkpoints.cpu_work_seconds_per_sp > warm.cpu_work_seconds_per_sp &&
              checkpoints.io_work_seconds_per_sp > warm.io_work_seconds_per_sp &&
              checkpoints.response_bound_seconds < evicted.response_bound_seconds &&
              checkpoints.io_work_seconds_per_sp < evicted.io_work_seconds_per_sp,
          "sparse checkpoint budget did not account for mixed shapes or cold misses");
    // Different metas in one identity schedule remain mutually exclusive
    // when their declared service costs differ at the same plot parameters.
    drives.resize(2); plans.resize(2); configs.resize(2);
    configs[1].k = configs[0].k; configs[1].strength = configs[0].strength;
    for (size_t lane = 0; lane < plans.size(); ++lane)
    {
        plans[lane].schedule = 0; plans[lane].resource_rank = uint16_t(lane); plans[lane].resource_lanes = uint16_t(plans.size());
    }
    shared = {};
    auto exclusive = forecast_cohorts(shared, drives, plans, configs);
    check(exclusive.feasible && exclusive.max_eligible_families_per_resource == 1,
          "differently calibrated metas lost their family exclusion");
    configs[1].collection_override = plans[1].collection_base = 1;
    rejects([&] { forecast_cohorts(shared, drives, plans, configs); },
            "heterogeneous family schedules accepted incompatible collection identities");
    configs[1].collection_override = plans[1].collection_base = 0;
    configs[1].k = 26;
    rejects([&] { forecast_cohorts(shared, drives, plans, configs); },
            "cohort family exclusion accepted different k values in one identity schedule");
    configs[1].k = configs[0].k; configs[1].strength = 3;
    rejects([&] { forecast_cohorts(shared, drives, plans, configs); },
            "cohort family exclusion accepted different strengths in one identity schedule");
    // Explicit equal filters can make different strengths have identical
    // modeled service costs. The homogeneous fast path must reject that
    // identity mismatch as well as the heterogeneous cost path.
    shared.filter_bits = 9; shared.future_filter_bits = 8;
    configs = {shared, shared}; configs[1].strength = 3;
    rejects([&] { forecast_cohorts(shared, drives, plans, configs); },
            "equal service costs concealed incompatible strength identities");
}
void test_cohort_scheduler()
{
    FarmingConfig shared;
    shared.max_eligible_families_per_resource = 4;
    auto small = shared;
    small.k = 18; small.strength = 4;
    small.chain_seconds_per_member = 0.001L;
    small.index_seconds_per_entry = 0.00000001L;
    small.compressed_index_bytes_per_entry = 2;
    std::vector<FarmingConfig> configs{shared, small, small, small};
    std::vector<FarmingDestination> drives(configs.size(), hdd(10000000000ull));
    std::vector<FarmingDrivePlan> plans;
    std::vector<uint64_t> files(configs.size(), 1);
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        drives[lane].max_total_members = 2; drives[lane].max_groups = 1;
        auto plan = farming_plan(configs[lane], {drives[lane]});
        plan.destinations[0].schedule = lane;
        plans.push_back(plan.destinations[0]);
    }
    for (bool combined : {false, true})
    {
        for (size_t lane = 0; lane < drives.size(); ++lane) drives[lane].resource = combined ? 9 : lane;
        for (auto reader : {FarmingReader::stateless, FarmingReader::cached})
        {
            shared.reader = reader; shared.index_cache_bytes = 134217728;
            for (unsigned cores : {1u, 2u, 4u})
            {
                shared.harvester_cores = cores;
                for (unsigned workers : {1u, 2u, 4u})
                {
                    shared.lookup_workers = workers;
                    auto certificate = forecast_cohorts(shared, drives, plans, configs);
                    std::vector<size_t> order{0, 1, 2, 3};
                    do
                    {
                        for (unsigned pattern = 0; pattern <= 4; ++pattern)
                        {
                            std::vector<Job> jobs;
                            for (auto lane : order) jobs.push_back({lane, 0, 2, 0, unsigned((lane + pattern) % 5)});
                            auto actual = simulate(shared, drives, jobs, configs.size(), configs, files);
                            check(actual.tail <= certificate.response_bound_seconds,
                                  "mixed-shape independent scheduler exceeded the joint certificate");
                        }
                    } while (std::next_permutation(order.begin(), order.end()));
                }
            }
        }
    }
}
void test_cohort_replacement_scheduler()
{
    FarmingConfig shared;
    shared.deadline_seconds = shared.challenge_seconds = 1000000;
    shared.max_eligible_families_per_resource = 1000000;
    shared.memory_bytes = 4000000000ull;
    std::vector<FarmingConfig> configs(4, shared);
    configs[0].chain_seconds_per_member = 0.08L;
    configs[0].index_seconds_per_entry = 0.00000001L;
    configs[0].compressed_index_bytes_per_entry = 2;
    configs[0].lookup_memory_per_member = 65536;
    configs[1].chain_seconds_per_member = 0.00001L;
    configs[1].index_seconds_per_entry = 0.000004L;
    configs[2].strength = 4;
    configs[2].chain_seconds_per_member = 0.000001L;
    configs[2].index_seconds_per_entry = 0;
    configs[2].compressed_index_bytes_per_entry = 0.5L;
    configs[3].k = 18; configs[3].strength = 5;
    configs[3].chain_seconds_per_member = 0.0001L;
    configs[3].index_seconds_per_entry = 0.00000001L;
    configs[3].compressed_index_bytes_per_entry = 2;
    std::vector<FarmingDestination> drives(4, hdd());
    drives[0].resource = drives[1].resource = drives[3].resource = 9;
    drives[2].resource = 10;
    drives[0].read_bytes_per_second = 250000; drives[0].read_latency_seconds = 0.02L; drives[0].read_concurrency = 1;
    drives[1].read_bytes_per_second = 500000; drives[1].read_latency_seconds = 0.005L; drives[1].read_concurrency = 4;
    drives[2].read_bytes_per_second = 50000; drives[2].read_latency_seconds = 0.001L; drives[2].read_concurrency = 2;
    drives[3].read_bytes_per_second = 200000; drives[3].read_latency_seconds = 0.04L; drives[3].read_concurrency = 2;
    std::vector<std::vector<uint16_t>> counts{{240, 1, 2, 1, 3}, {1, 32, 1, 24},
                                             {72, 1, 48, 2, 96, 3}, {2, 1, 2, 2, 1, 2, 1, 2, 2}};
    std::vector<FarmingDrivePlan> plans(4);
    std::vector<uint64_t> files;
    std::map<std::tuple<uint64_t, uint64_t, uint64_t>, std::vector<Job>> choices;
    for (size_t lane = 0; lane < plans.size(); ++lane)
    {
        auto& plan = plans[lane];
        plan.schedule = lane < 2 ? 0 : lane - 1;
        plan.resource_rank = lane == 1 ? 1 : 0; plan.resource_lanes = lane < 2 ? 2 : 1;
        plan.collection_slots = lane == 3 ? 4 : 2;
        files.push_back(counts[lane].size());
        for (size_t file = 0; file < counts[lane].size(); ++file)
        {
            choices[{drives[lane].resource, plan.schedule, plan.family(file)}].push_back({lane, file, counts[lane][file]});
        }
    }
    // Each selection chooses one possible eligible collection per family. Both
    // overlapping lanes, asymmetric independent families, replacement jobs,
    // admission orders and interleaved chunk CPU patterns vary independently.
    for (auto reader : {FarmingReader::stateless, FarmingReader::cached})
    {
        shared.reader = reader; shared.index_cache_bytes = 4000000000ull;
        for (unsigned cores : {1u, 2u, 4u})
        {
            shared.harvester_cores = cores;
            for (unsigned workers : {1u, 2u, 4u, 8u})
            {
                shared.lookup_workers = workers;
                farming_detail::PlanningMemory memory{64ull * 1024 * 1024};
                auto certificate = farming_detail::assess(shared, drives, plans, &counts, memory, nullptr, configs);
                check(certificate.feasible, "asymmetric cohort scheduler fixture is infeasible");
                for (unsigned selection = 0; selection < 64; ++selection)
                {
                    std::vector<Job> jobs; size_t family = 0;
                    for (auto const& item : choices)
                    {
                        auto const& alternatives = item.second;
                        jobs.push_back(alternatives[(selection >> (family++ % 5)) % alternatives.size()]);
                    }
                    std::rotate(jobs.begin(), jobs.begin() + selection % jobs.size(), jobs.end());
                    if (selection & 1) std::reverse(jobs.begin(), jobs.end());
                    for (unsigned pattern = 0; pattern <= 4; ++pattern)
                    {
                        for (size_t job = 0; job < jobs.size(); ++job)
                            jobs[job].cpu_pattern = unsigned((job + selection + pattern) % 5);
                        auto actual = simulate(shared, drives, jobs, 0, configs, files);
                        check(!actual.late && actual.tail <= certificate.response_bound_seconds,
                              "asymmetric mixed-shape replacement scheduler exceeded its certificate");
                    }
                }
            }
        }
    }
}
void test_large_cohort_assessment()
{
    FarmingConfig shared;
    shared.harvester_cores = shared.lookup_workers = 16;
    shared.memory_bytes = 4000000000ull;
    shared.max_eligible_families_per_resource = 1000000;
    shared.deadline_seconds = shared.challenge_seconds = 1000000;
    std::vector<FarmingDestination> drives(1024, hdd());
    std::vector<FarmingDrivePlan> plans(drives.size());
    std::vector<FarmingConfig> configs(drives.size(), shared);
    std::vector<std::vector<uint16_t>> counts(drives.size());
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        auto const cohort = lane / 8;
        auto const shape = (cohort + cohort / 64) % 4;
        drives[lane].resource = cohort % 64;
        auto& plan = plans[lane];
        plan.schedule = cohort; plan.resource_rank = uint16_t(lane % 8); plan.resource_lanes = 8; plan.collection_slots = 256;
        configs[lane].k = uint8_t(28 - 2 * shape);
        configs[lane].strength = uint8_t(2 + shape);
        configs[lane].chain_seconds_per_member /= 1 + lane % 4;
        for (unsigned file = 0; file < 128; ++file) counts[lane].push_back(uint16_t(1 + (file + lane) % 128));
    }
    auto start = std::chrono::steady_clock::now();
    farming_detail::PlanningMemory memory{64ull << 20};
    auto original = farming_detail::assess(shared, drives, plans, &counts, memory, nullptr, configs);
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    check(original.feasible && original.planning_memory_bytes <= memory.limit,
          "large multi-cohort assessment exceeded the existing planning budget");
    farming_detail::PlanningMemory exact_memory{original.planning_memory_bytes};
    auto exact = farming_detail::assess(shared, drives, plans, &counts, exact_memory, nullptr, configs);
    check(exact.feasible && exact.response_bound_seconds == original.response_bound_seconds &&
              exact.planning_memory_bytes == original.planning_memory_bytes,
          "exact large-cohort planning memory changed the certificate");
    rejects<FarmingResourceError>([&]
    {
        farming_detail::PlanningMemory short_memory{original.planning_memory_bytes - 1};
        farming_detail::assess(shared, drives, plans, &counts, short_memory, nullptr, configs);
    }, "large-cohort assessment bypassed its declared planning budget");
    for (auto& lane : counts)
        for (size_t file = 0; file < lane.size(); file += 2) std::swap(lane[file], lane[file + 1]);
    farming_detail::PlanningMemory reordered_memory{64ull << 20};
    auto reordered = farming_detail::assess(shared, drives, plans, &counts, reordered_memory, nullptr, configs);
    check(reordered.feasible && reordered.response_bound_seconds == original.response_bound_seconds &&
              reordered.dynamic_work_seconds_per_sp == original.dynamic_work_seconds_per_sp &&
              reordered.reader_memory_bytes == original.reader_memory_bytes &&
              reordered.max_eligible_families_per_resource == original.max_eligible_families_per_resource,
          "large cohort lane/member churn changed an unchanged family demand");
    start = std::chrono::steady_clock::now();
    farming_detail::PlanningMemory legacy_memory{64ull << 20};
    auto legacy = farming_detail::assess(shared, drives, plans, &counts, legacy_memory, nullptr, configs, false);
    auto legacy_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    check(legacy.feasible && legacy.max_eligible_families_per_resource == original.max_eligible_families_per_resource,
          "large cohort assessment changed the legacy physical family union");
    std::cout << "large_cohort_assessment planning_bytes=" << original.planning_memory_bytes << " elapsed_ms=" << elapsed
              << " legacy_planning_bytes=" << legacy.planning_memory_bytes << " legacy_elapsed_ms=" << legacy_elapsed << '\n';
}
void test_numerical_adjustments()
{
    FarmingConfig shared; shared.lookup_workers = 2; shared.harvester_cores = 1;
    auto small = shared; small.k = 18; small.strength = 4;
    small.chain_seconds_per_member = 0.001L; small.index_seconds_per_entry = 0.00000001L;
    small.compressed_index_bytes_per_entry = 2; small.lookup_memory_per_member = 512;
    std::vector<FarmingConfig> configs{shared, small, small, small}; auto const original_configs = configs;
    std::vector<FarmingDestination> drives(4, hdd());
    std::vector<FarmingDrivePlan> plans(4);
    std::vector<std::vector<uint16_t>> counts(4, {2});
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        drives[lane].resource = 9; plans[lane].schedule = lane; plans[lane].collection_slots = 256;
    }
    shared.memory_bytes = 1; shared.deadline_seconds = 0.001L; shared.challenge_seconds = 0.002L;
    auto original = shared;
    auto suggestions = farming_adjustments(shared, drives, plans, counts, 64ull << 20, configs, true, 8);
    auto const& need = suggestions.requirements;
    check(need.memory_limited && need.eligible_limited && need.deadline_limited && need.cadence_limited && !need.overflow &&
              suggestions.evaluations <= 8 && configs == original_configs && shared == original,
          "numerical diagnostics lost a joint constraint, exceeded work or modified declared inputs");
    bool memory = false, eligible = false, deadline = false;
    for (auto const& alternative : suggestions.alternatives)
    {
        auto const& selected = farming_adjustment(suggestions, farming_adjustment_name(alternative.kind));
        check(&selected == &alternative, "named alternative did not retain its complete assessed setting");
        farming_detail::PlanningMemory scratch{64ull << 20};
        auto actual = farming_detail::assess(alternative.config, drives, plans, &counts, scratch, nullptr, configs);
        check(actual.feasible == alternative.assessment.feasible && actual.response_bound_seconds == alternative.assessment.response_bound_seconds &&
                  actual.reader_memory_bytes == alternative.assessment.reader_memory_bytes &&
                  actual.dynamic_work_seconds_per_sp == alternative.assessment.dynamic_work_seconds_per_sp,
              "offered alternative differs from the same full joint assessment");
        auto unchanged = alternative.config;
        unchanged.memory_bytes = shared.memory_bytes; unchanged.max_eligible_families_per_resource = shared.max_eligible_families_per_resource;
        unchanged.deadline_seconds = shared.deadline_seconds; unchanged.harvester_cores = shared.harvester_cores;
        unchanged.lookup_workers = shared.lookup_workers;
        check(unchanged == shared, "budget advice changed a cohort service envelope, cache or plot identity");
        if (alternative.kind == FarmingAdjustmentKind::memory)
        {
            memory = true;
            check(alternative.config.memory_bytes == need.memory_bytes && !alternative.remaining.memory_limited &&
                      alternative.remaining.eligible_limited && alternative.remaining.deadline_limited && !actual.feasible,
                  "memory advice hid remaining family/deadline failures or used an arbitrary budget");
        }
        else if (alternative.kind == FarmingAdjustmentKind::eligible_families)
        {
            eligible = true;
            check(alternative.config.max_eligible_families_per_resource == need.eligible_families_per_resource &&
                      !alternative.remaining.eligible_limited && alternative.remaining.memory_limited && !actual.feasible,
                  "family advice hid remaining memory failure or exceeded the needed limit");
        }
        else if (alternative.kind == FarmingAdjustmentKind::deadline)
        {
            deadline = true;
            check(alternative.config.deadline_seconds == need.response_seconds && !alternative.remaining.deadline_limited &&
                      alternative.remaining.cadence_limited && !actual.feasible,
                  "deadline advice incorrectly certified an undrainable signage-point batch");
        }
    }
    check(memory && eligible && deadline, "numerical diagnostics omitted an exact required budget");
    rejects([&] { farming_adjustment(suggestions, "unknown"); }, "unknown named farming alternative was accepted");
    auto limited = farming_adjustments(shared, drives, plans, counts, 64ull << 20, configs, true, 1);
    check(limited.evaluations == 1 && limited.search_limited && limited.alternatives.empty() &&
              limited.baseline.response_bound_seconds == suggestions.baseline.response_bound_seconds,
          "bounded diagnostic search hid its exhaustion or changed the baseline");
    rejects([&] { farming_adjustment(limited, "memory"); }, "unassessed named farming alternative was accepted");
    rejects<FarmingResourceError>([&] { farming_adjustments(shared, drives, plans, counts, 1, configs); },
                                  "diagnostic alternatives ignored their planning-memory budget");
    shared = {}; shared.memory_bytes = 4000000000ull;
    shared.harvester_cores = 1; shared.lookup_workers = 4;
    for (size_t lane = 0; lane < drives.size(); ++lane) drives[lane].resource = lane;
    auto assess = [&](FarmingConfig const& proposed)
    {
        farming_detail::PlanningMemory scratch{64ull << 20};
        return farming_detail::assess(proposed, drives, plans, &counts, scratch, nullptr, configs);
    };
    auto slow = assess(shared); auto parallel = shared; parallel.harvester_cores = parallel.lookup_workers;
    auto fast = assess(parallel);
    check(fast.response_bound_seconds < slow.response_bound_seconds, "core adjustment fixture has no CPU interference");
    shared.deadline_seconds = (slow.response_bound_seconds + fast.response_bound_seconds) / 2;
    auto cores = farming_adjustments(shared, drives, plans, counts, 64ull << 20, configs);
    auto core_choice = std::find_if(cores.alternatives.begin(), cores.alternatives.end(),
        [](FarmingAdjustment const& value) { return value.kind == FarmingAdjustmentKind::cpu_cores; });
    check(core_choice != cores.alternatives.end() && core_choice->assessment.feasible && core_choice->config.lookup_workers == shared.lookup_workers &&
              core_choice->config.harvester_cores > shared.harvester_cores && assess(core_choice->config).feasible,
          "numerical core proposal did not pass the complete joint certificate");
    shared.harvester_cores = shared.lookup_workers = 1; shared.deadline_seconds = 8;
    slow = assess(shared); parallel = shared; parallel.harvester_cores = parallel.lookup_workers = 4; fast = assess(parallel);
    check(fast.response_bound_seconds < slow.response_bound_seconds, "worker adjustment fixture has no queue delay");
    shared.deadline_seconds = (slow.response_bound_seconds + fast.response_bound_seconds) / 2;
    auto workers = farming_adjustments(shared, drives, plans, counts, 64ull << 20, configs);
    auto worker_choice = std::find_if(workers.alternatives.begin(), workers.alternatives.end(),
        [](FarmingAdjustment const& value) { return value.kind == FarmingAdjustmentKind::lookup_workers; });
    check(worker_choice != workers.alternatives.end() && worker_choice->assessment.feasible && worker_choice->config.lookup_workers > shared.lookup_workers &&
              assess(worker_choice->config).feasible && configs == original_configs,
          "numerical worker proposal failed joint assessment or mutated old cohort parameters");
}
void test_large_frozen_expansion()
{
    FarmingConfig config;
    config.k = 18;
    config.group_members_override = 2;
    config.harvester_cores = config.lookup_workers = 1024;
    config.memory_bytes = 4000000000ull;
    config.max_eligible_families_per_resource = 16;
    auto drive = hdd(64000000);
    drive.max_total_members = 2;
    drive.max_groups = 1;
    std::vector<FarmingDestination> original_drives(512, drive), drives(1024, drive);
    auto original = farming_plan(config, original_drives);
    for (size_t lane = 0; lane < drives.size(); ++lane) drives[lane].resource = lane % 64;
    auto expanded = farming_plan(config, drives, 64ull << 20, original.destinations);
    check(original.feasible && expanded.feasible && expanded.destinations.size() == drives.size() &&
              std::equal(original.destinations.begin(), original.destinations.end(), expanded.destinations.begin()),
          "large expansion changed its frozen assignments");
    auto counts = extents(expanded.destinations);
    auto live = farming_assess(config, drives, expanded.destinations, counts);
    check(live.feasible && live.response_bound_seconds == expanded.response_bound_seconds &&
              live.cpu_work_seconds_per_sp == expanded.cpu_work_seconds_per_sp &&
              live.io_work_seconds_per_sp == expanded.io_work_seconds_per_sp &&
              live.max_eligible_families_per_resource == expanded.max_eligible_families_per_resource,
          "large relocated expansion differs from its live certificate");
}
void test_explicit_family_tradeoff()
{
    FarmingConfig config;
    config.filter_bits = config.future_filter_bits = 2;
    config.reader = FarmingReader::cached;
    config.index_cache_bytes = config.memory_bytes = 4000000000ull;
    config.objective = FarmingObjective::latency;
    auto drive = hdd(20000000000ull);
    drive.nonrotating = true;
    auto exclusive = farming_plan(config, {drive});
    config.max_eligible_families_per_resource = 4;
    auto parallel = farming_plan(config, {drive});
    check(exclusive.feasible && parallel.feasible && exclusive.max_eligible_families_per_resource == 1 &&
              parallel.max_eligible_families_per_resource > 1 &&
              parallel.response_bound_seconds < exclusive.response_bound_seconds,
          "explicit family concurrency did not produce an admissible latency tradeoff");
    auto counts = extents(parallel.destinations);
    auto jobs = adversarial({drive}, parallel.destinations, counts);
    auto actual = simulate(config, {drive}, jobs, parallel.destinations[0].files);
    check(!actual.late && actual.tail <= parallel.response_bound_seconds,
          "explicit family concurrency escaped the hard deadline");
    config.io_work_weight = 7;
    auto weighted = farming_plan(config, {drive});
    check(weighted.dynamic_work_seconds_per_sp ==
              weighted.cpu_work_seconds_per_sp + config.io_work_weight * weighted.io_work_seconds_per_sp,
          "reported work proxy ignored its explicit relative weight");
    // More directory lanes than collection slots require sparse-family accounting.
    config = {};
    config.collection_slots_override = 1;
    config.max_eligible_families_per_resource = 8;
    config.memory_bytes = 4000000000ull;
    std::vector<FarmingDestination> drives(3, hdd());
    std::vector<FarmingDrivePlan> layouts(3);
    std::vector<std::vector<uint16_t>> sparse{{2, 2}, {2}, {1, 1, 1}};
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        drives[lane].resource = 7;
        auto& layout = layouts[lane];
        layout.resource_lanes = 3;
        layout.resource_rank = uint16_t(lane);
        layout.collection_slots = 1;
        layout.collection_bits = 8;
        layout.files = sparse[lane].size();
        layout.group_members = sparse[lane][0];
        for (auto members : sparse[lane])
        {
            layout.total_members += members;
        }
    }
    auto live = farming_assess(config, drives, layouts, sparse);
    auto projected = forecast(config, drives, layouts);
    check(live.max_eligible_families_per_resource == 6 &&
              live.response_bound_seconds == projected.response_bound_seconds,
          "sparse interleaved family accounting invented or omitted work");
}
void test_sparse_automatic_search()
{
    for (uint8_t bits : {0, 1})
    {
        FarmingConfig config;
        config.filter_bits = config.future_filter_bits = bits;
        std::vector<FarmingDestination> drives(3, hdd(0));
        for (auto& drive : drives)
        {
            drive.resource = 7;
        }
        drives[2].capacity_bytes = 2000000000ull;
        auto selected = farming_plan(config, drives);
        check(selected.feasible && selected.destinations[2].files == 1 &&
                  selected.destinations[2].family(0) > 0 &&
                  selected.destinations[2].occupied_families(1) == 1 &&
                  selected.max_eligible_families_per_resource == 1,
              "sparse high-rank lane was pruned by its family ordinal");
        auto live = farming_assess(config, drives, selected.destinations, extents(selected.destinations));
        check(live.feasible && live.max_eligible_families_per_resource == 1,
              "sparse automatic forecast differs from its occupied-family certificate");
        drives[1].capacity_bytes = 2000000000ull;
        auto shared = farming_plan(config, drives);
        check(!shared.feasible && shared.max_eligible_families_per_resource == 2,
              "sparse automatic pruning bypassed the cross-lane family limit");
    }
}
void test_small_exhaustive()
{
    FarmingConfig c;
    c.filter_bits = c.future_filter_bits = 2;
    c.harvester_cores = c.lookup_workers = 2;
    c.deadline_seconds = 0.51L;
    auto drive = hdd(28000000000ull);
    std::vector<FarmingDestination> drives{drive, drive};
    for (auto objective : {FarmingObjective::energy, FarmingObjective::latency})
    {
        c.objective = objective;
        auto selected = farming_plan(c, drives);
        for (unsigned first = 1; first <= 4; ++first)
        {
            for (unsigned second = 1; second <= 4; ++second)
            {
                auto a = farming_detail::candidate(c, drives[0], first, 4, 0, 1),
                     b = farming_detail::candidate(c, drives[1], second, 4, 0, 1);
                b.schedule = 1;
                check(!farming_detail::better(c, forecast(c, drives, {a, b}), selected),
                      "small exhaustive assignment dominates search");
            }
        }
        drives[0].capacity_bytes -= 4096;
        drives[1].capacity_bytes = 19000000000ull;
        selected = farming_plan(c, drives);
        for (unsigned first = 1; first <= 4; ++first)
        {
            for (unsigned second = 1; second <= 4; ++second)
            {
                auto a = farming_detail::candidate(c, drives[0], first, 4, 0, 1),
                     b = farming_detail::candidate(c, drives[1], second, 4, 0, 1);
                b.schedule = 1;
                check(!farming_detail::better(c, forecast(c, drives, {a, b}), selected),
                      "mixed exhaustive assignment dominates search");
            }
        }
        drives[0] = drive;
        drives[1] = drive;
    }
}
void test_sparse_reader()
{
    FarmingConfig config;
    config.group_members_override = 16;
    auto drive = hdd(90000000000ull);
    drive.max_total_members = 32;
    auto const cold = farming_plan(config, {drive});
    config.reader = FarmingReader::sparse;
    auto const sparse = farming_plan(config, {drive});
    check(sparse.feasible && sparse.destinations[0].files == 2 && sparse.index_bytes == 16400 &&
              sparse.reader_memory_bytes < cold.reader_memory_bytes &&
              sparse.cpu_work_seconds_per_sp < cold.cpu_work_seconds_per_sp &&
              sparse.io_work_seconds_per_sp < cold.io_work_seconds_per_sp,
          "sparse reader failed to model a warm k28 checkpoint cache");
    auto tiny = config;
    tiny.k = 18;
    auto const one = farming_detail::index_service(tiny.reader, {32, true}, tiny);
    check(one.reads == 6 && one.transfer == 4096 * tiny.compressed_index_bytes_per_entry,
          "four challenges sharing a single index window were charged four reads");
    config.index_cache_bytes = 2 * sparse.index_bytes;
    auto const fit = farming_assess(config, {drive}, sparse.destinations, extents(sparse.destinations));
    --config.index_cache_bytes;
    auto const miss = farming_assess(config, {drive}, sparse.destinations, extents(sparse.destinations));
    check(fit.response_bound_seconds == sparse.response_bound_seconds &&
              fit.reader_memory_bytes == sparse.reader_memory_bytes &&
              miss.cpu_work_seconds_per_sp > cold.cpu_work_seconds_per_sp &&
              miss.io_work_seconds_per_sp > cold.io_work_seconds_per_sp,
          "sparse reader ignored checkpoint reloading or extra window reads");
}
void test_joint_cache_assignment()
{
    FarmingConfig config;
    config.filter_bits = config.future_filter_bits = 3;
    config.reader = FarmingReader::cached;
    config.index_cache_bytes = 192ull << 20; // Six k28 indexes fit.
    config.harvester_cores = 3; config.lookup_workers = 2;
    config.deadline_seconds = 0.344L;
    config.objective = FarmingObjective::latency;
    std::vector<FarmingDestination> drives;
    auto add = [&](unsigned members, unsigned files, long double latency, long double bandwidth)
    {
        auto drive = hdd((members + 4) * 1100000000ull);
        drive.nonrotating = !drives.empty();
        drive.resource = drives.size();
        drive.max_total_members = members; drive.max_groups = files;
        drive.read_latency_seconds = latency; drive.read_bytes_per_second = bandwidth;
        drives.push_back(drive);
    };
    add(4, 3, 0.024L, 533000000); add(40, 4, 0.018L, 489000000); add(20, 2, 0.021L, 225000000);
    auto const selected = farming_plan(config, drives, 64ull << 20, {}, {}, FarmingMemberRange{1, 64});
    check(selected.feasible && selected.all_layout_combinations == true &&
          selected.destinations[0].files == 1 && selected.destinations[1].files == 3 && selected.destinations[2].files == 2,
          "joint layout search missed the cache allocation that an individual-drive move cannot reach");
    auto limited = config;
    limited.memory_bytes = config.index_cache_bytes + config.lookup_workers * (selected.index_bytes + (1ull << 20));
    check(selected.reader_memory_bytes == limited.memory_bytes &&
          farming_assess(limited, drives, selected.destinations, extents(selected.destinations)).feasible,
          "a fully cached reader lost the concurrent compressed-index loading peak");
    --limited.memory_bytes;
    check(!farming_assess(limited, drives, selected.destinations, extents(selected.destinations)).feasible,
          "a warm lookup estimate bypassed the cache startup memory bound");

    // Each disk has one identity family. File order cannot change this
    // family's largest activation. Enumerate all partitions of its members
    // independently of the production layout generator and search.
    std::vector<std::vector<uint16_t>> counts(drives.size());
    auto enumerate = [&](auto&& self, size_t lane, unsigned remaining, unsigned smallest) -> void
    {
        if (!remaining)
        {
            if (lane + 1 < drives.size()) self(self, lane + 1, unsigned(drives[lane + 1].max_total_members), 1);
            else check(!farming_detail::better(config, farming_assess(config, drives, selected.destinations, counts), selected),
                       "an independent full-capacity file partition beats the selected layout");
            return;
        }
        if (counts[lane].size() == drives[lane].max_groups) return;
        for (unsigned width = smallest; width <= remaining; ++width)
        {
            counts[lane].push_back(uint16_t(width));
            self(self, lane, remaining - width, width);
            counts[lane].pop_back();
        }
    };
    enumerate(enumerate, 0, unsigned(drives[0].max_total_members), 1);
}
void test_cached_search_boundary()
{
    FarmingConfig config;
    config.reader = FarmingReader::cached;
    config.index_cache_bytes = 134217728;
    config.harvester_cores = 2; config.lookup_workers = 5;
    config.deadline_seconds = config.challenge_seconds = 1;
    config.chain_seconds_per_member = 0.008L;
    std::vector<FarmingDestination> drives(3);
    auto storage = [&](size_t lane, uint64_t bytes, long double latency, long double bandwidth)
    {
        auto& drive = drives[lane]; drive.capacity_bytes = bytes; drive.resource = lane; drive.known_device = true;
        drive.read_latency_seconds = latency; drive.read_bytes_per_second = bandwidth;
    };
    storage(0, 11000000000ull, 0.022L, 230000000);
    storage(1, 4000000000ull, 0.014L, 110000000);
    storage(2, 48000000000ull, 0.001L, 160000000);
    for (auto objective : {FarmingObjective::energy, FarmingObjective::latency})
    {
        config.objective = objective;
        auto selected = farming_plan(config, drives);
        check(selected.feasible && selected.destinations[0].files == 1 && selected.destinations[1].files == 1 &&
                  selected.destinations[2].files == 2,
              "cached search missed the feasible heterogeneous warm layout");
        auto live = farming_assess(config, drives, selected.destinations, extents(selected.destinations));
        check(live.feasible && live.response_bound_seconds == selected.response_bound_seconds,
              "cached extra descent differs from the exact final certificate");
        auto frozen = selected.destinations.front();
        auto with_empty = drives; with_empty.push_back(hdd(0));
        auto expanded = farming_plan(config, with_empty, 64ull * 1024 * 1024, std::span(&frozen, 1));
        check(expanded.feasible && expanded.destinations.front() == frozen && !expanded.destinations.back().files,
              "cached extra descent changed a frozen schedule or populated an empty destination");
        --config.index_cache_bytes;
        check(!farming_plan(config, drives).feasible, "partial cache was treated as a complete warm layout");
        ++config.index_cache_bytes;
        auto shared = drives; shared[1].resource = shared[0].resource;
        auto together = farming_plan(config, shared);
        auto checked = farming_assess(config, shared, together.destinations, extents(together.destinations));
        check(together.feasible == checked.feasible && together.response_bound_seconds == checked.response_bound_seconds &&
                  together.destinations[0].resource_lanes == 2 && together.destinations[1].resource_rank == 1,
              "cached descent changed shared-resource schedule or assessment semantics");
        config.index_cache_bytes = 0;
        auto cold = farming_plan(config, drives);
        config.reader = FarmingReader::stateless;
        auto stateless = farming_plan(config, drives);
        check(cold.destinations == stateless.destinations && cold.candidates_evaluated == stateless.candidates_evaluated,
              "a cache that cannot fit minimum counts added a redundant descent");
        config.reader = FarmingReader::cached; config.index_cache_bytes = 134217728;
    }
    config = {}; config.group_members_override = 2;
    auto bounded = hdd(10000000000ull); bounded.max_total_members = 2;
    auto single = farming_plan(config, {bounded});
    check(single.feasible && single.candidates_evaluated == 1,
          "a fixed layout repeated its initial assessment");
    std::vector<FarmingDestination> fixed(256, bounded);
    for (size_t i = 0; i < fixed.size(); ++i) fixed[i].resource = i;
    config.harvester_cores = config.lookup_workers = 64;
    config.memory_bytes = 8ull << 30;
    auto fleet = farming_plan(config, fixed);
    check(fleet.feasible && fleet.candidates_evaluated == 1 && fleet.all_layout_combinations == true &&
              std::all_of(fleet.destinations.begin(), fleet.destinations.end(), [](auto const& layout)
              { return layout.total_members == 2 && layout.files == 1; }),
          "fixed drives were reassessed or had their layout changed");

    // Two ordinary HDDs once repeated the common-count pass and then
    // tested the full product, even with a one-lookup layout in reserve.
    config = {}; config.objective = FarmingObjective::automatic;
    config.collection_order = FarmingCollectionOrder::consecutive;
    auto primary = hdd(), peer = hdd(); primary.resource = 0; peer.resource = 1;
    auto const alone = farming_plan(config, {primary});
    auto const pair = farming_plan(config, {primary, peer});
    check(pair.feasible && pair.all_layout_combinations == true &&
          pair.max_eligible_families_per_resource == 1 &&
          pair.candidates_evaluated < 2 * alone.candidates_evaluated - 1 &&
          extents(pair.destinations) == extents({alone.destinations.front(), alone.destinations.front()}) &&
          pair.destinations[0].schedule != pair.destinations[1].schedule,
          "equal automatic HDDs repeated a joint pass or lost their independent placement");
}
void test_independent_schedule()
{
    FarmingConfig config;
    config.max_eligible_families_per_resource = 10;
    auto drive = hdd();
    drive.resource = 7;
    FarmingDrivePlan plan;
    // Short opening, full groups and a shorter run can all meet in
    // the same family, or straddle the end of different families.
    plan.files = 9; plan.total_members = 2 + 8 * 71 + 2; plan.opening_members = 2; plan.group_members = 72;
    for (uint16_t slots : {1, 2, 3, 4, 8, 9})
    {
        plan.collection_slots = slots;
        auto single = forecast(config, {drive}, {plan});
        auto counts = extents({plan});
        auto recorded = farming_assess(config, {drive}, {plan}, counts);
        // An empty second lane with twice the slots forces the shared
        // schedule sweep while preserving every occupied family.
        auto shared = plan;
        shared.collection_slots *= 2; shared.resource_lanes = 2;
        auto empty = shared;
        empty.resource_rank = 1;
        counts.emplace_back();
        auto swept = farming_assess(config, {drive, drive}, {shared, empty}, counts);
        for (auto const* assessment : {&single, &recorded})
            check(assessment->feasible == swept.feasible &&
                      assessment->max_eligible_families_per_resource == swept.max_eligible_families_per_resource &&
                      assessment->response_bound_seconds == swept.response_bound_seconds &&
                      assessment->dynamic_work_seconds_per_sp == swept.dynamic_work_seconds_per_sp &&
                      assessment->reader_memory_bytes == swept.reader_memory_bytes,
                  "independent schedule differs from a shared family sweep");
    }
}
void test_extent_member_churn()
{
    FarmingConfig config;
    config.collection_slots_override = 4; config.memory_bytes = 4000000000ull;
    config.max_eligible_families_per_resource = 1000000;
    config.deadline_seconds = config.challenge_seconds = 1000000;
    std::vector<FarmingDestination> drives(2, hdd());
    std::vector<FarmingDrivePlan> layouts(2);
    std::vector<std::vector<uint16_t>> counts(2);
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    {
        drives[lane].resource = 7;
        layouts[lane].resource_rank = uint16_t(lane); layouts[lane].resource_lanes = 2; layouts[lane].collection_slots = 4;
        for (unsigned file = 0; file < 4096; ++file) counts[lane].push_back(uint16_t(file + 1));
    }
    auto original = farming_assess(config, drives, layouts, counts);
    // Reorder only mutually exclusive files within each family. A brute
    // family map remains unchanged while adjacent sweep boundaries repeatedly
    // expire one member size and introduce another.
    for (auto& lane : counts)
        for (size_t first = 0; first < lane.size(); first += 2) std::swap(lane[first], lane[first + 1]);
    auto reordered = farming_assess(config, drives, layouts, counts);
    check(original.feasible && reordered.feasible && original.response_bound_seconds == reordered.response_bound_seconds &&
              original.dynamic_work_seconds_per_sp == reordered.dynamic_work_seconds_per_sp &&
              original.reader_memory_bytes == reordered.reader_memory_bytes &&
              original.max_eligible_families_per_resource == reordered.max_eligible_families_per_resource,
          "member-size churn changed the family-union certificate");
    // The same member size can finish and restart at one family boundary.
    for (auto& lane : counts) std::fill(lane.begin(), lane.end(), 2);
    auto repeated = farming_assess(config, drives, layouts, counts);
    check(repeated.feasible && repeated.max_eligible_families_per_resource == original.max_eligible_families_per_resource,
          "same-family starts and ends lost a live member-size entry");
}
void test_cached_comparison_bound()
{
    FarmingConfig config; config.k = 26; config.objective = FarmingObjective::latency;
    config.harvester_cores = config.lookup_workers = 1;
    config.max_eligible_families_per_resource = 1024;
    config.memory_bytes = 4000000000ull;
    config.deadline_seconds = config.challenge_seconds = 1000000;
    auto drive = hdd(1000000000000000ull);
    drive.max_groups = drive.max_total_members = 262144;
    auto small = hdd(30000000000ull); small.max_groups = small.max_total_members = 128;
    auto cold = farming_plan(config, {drive, small});
    config.reader = FarmingReader::cached; config.index_cache_bytes = 536870912;
    auto cached = farming_plan(config, {drive, small});
    check(cold.feasible && cached.feasible && cached.candidates_evaluated == farming_detail::maximum_candidates &&
              !farming_detail::better(config, cold, cached),
          "optional cache descent exceeded its comparison budget or discarded a certified baseline");
}
void test_large_automatic_layout()
{
    FarmingConfig config; config.k = 26;
    config.max_eligible_families_per_resource = 4096;
    config.deadline_seconds = config.challenge_seconds = 1000000;
    constexpr uint64_t files = 300000;
    auto const one = farming_detail::size(farming_detail::member_bytes(config) + std::ldexp(2.0L, config.k - 6) + 256);
    auto drive = hdd(one * files);
    drive.max_file_bytes = one;
    drive.max_groups = drive.max_total_members = files;
    auto plan = farming_plan(config, {drive});
    check(plan.feasible && plan.destinations.front().files == files && plan.destinations.front().total_members == files &&
          plan.all_layout_combinations == false && !plan.additional_members_upper_bound,
          "large automatic layouts must remain eligible and report the coverage of their search");
}
void test_fleet()
{
    FarmingConfig c; c.k = 26;
    auto drive = hdd(5900000000000ull);
    std::vector<FarmingDestination> drives(60, drive);
    auto failed = farming_plan(c, drives);
    check(!failed.feasible && !failed.reason.empty() && failed.response_bound_seconds > c.deadline_seconds &&
              failed.max_eligible_families_per_resource == 1,
          "default infeasible fleet admitted");
    auto jobs = adversarial(drives, failed.destinations, extents(failed.destinations));
    check(simulate(c, drives, jobs, failed.destinations[0].files * 60).late,
          "default adversary produced no late work");
    c.harvester_cores = c.lookup_workers = 6;
    auto start = std::chrono::steady_clock::now();
    auto energy = farming_plan(c, drives);
    auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start)
            .count();
    c.objective = FarmingObjective::latency;
    auto latency = farming_plan(c, drives);
    check(energy.feasible && latency.feasible &&
              energy.dynamic_work_seconds_per_sp < latency.dynamic_work_seconds_per_sp &&
              energy.response_bound_seconds > latency.response_bound_seconds,
          "objectives lack admissible work/latency tradeoff");
    for (auto const& layout : energy.destinations)
    {
        check(layout.collection_slots == 256 && layout.families == 1, "default lost mutual exclusion");
    }
    std::ostream& record = std::cout;
    record << std::setprecision(18);
    for (auto objective : {FarmingObjective::energy, FarmingObjective::latency})
    {
        c.objective = objective;
        auto const& selected = objective == FarmingObjective::energy ? energy : latency;
        for (unsigned files = 1; files <= 256; ++files)
        {
            auto option = farming_detail::candidate(c, drive, files, 256, 0, 1);
            if (!option.files) continue;
            check(option.files == files, "balanced file-count neighbor changed the requested geometry");
            std::vector<FarmingDrivePlan> options(drives.size(), option);
            for (size_t lane = 0; lane < options.size(); ++lane) options[lane].schedule = lane;
            check(!farming_detail::better(c, forecast(c, drives, options),
                                          selected),
                  "homogeneous exhaustive count dominates search");
        }
        auto counts = extents(selected.destinations);
        auto live = farming_assess(c, drives, selected.destinations, counts);
        check(live.feasible && live.response_bound_seconds <= selected.response_bound_seconds,
              "live extents differ from forecast bound");
        auto adversary = adversarial(drives, selected.destinations, counts);
        Observed actual;
        for (unsigned order = 0; order < 4; ++order)
        {
            std::reverse(adversary.begin(), adversary.end());
            actual = simulate(c, drives, adversary, selected.destinations[0].files * 60);
            check(!actual.late && actual.tail <= selected.response_bound_seconds,
                  "certified fleet adversary is late");
        }
        std::vector<Job> repeated;
        for (unsigned sp = 0; sp < 32; ++sp)
        {
            for (auto job : adversary)
            {
                job.arrival = sp * c.challenge_seconds;
                repeated.push_back(job);
            }
        }
        check(!simulate(c, drives, repeated, selected.destinations[0].files * 60).late,
              "certified batches carry late work");
        record << "objective=" << (objective == FarmingObjective::energy ? "energy" : "latency")
               << " cores=6 workers=6 files=" << selected.destinations[0].files
               << " group=" << selected.destinations[0].group_members
               << " collection_slots=" << selected.destinations[0].collection_slots
               << " max_eligible=" << selected.max_eligible_families_per_resource
               << " bound_s=" << selected.response_bound_seconds
               << " work=" << selected.dynamic_work_seconds_per_sp
               << " cpu_work=" << selected.cpu_work_seconds_per_sp
               << " io_work=" << selected.io_work_seconds_per_sp << " independent_tail_s=" << actual.tail
               << " independent_late=" << actual.late << " candidates=" << selected.candidates_evaluated
               << " planning_bytes=" << selected.planning_memory_bytes << " elapsed_ms=" << elapsed << '\n';
    }
    c.objective = FarmingObjective::energy;
    auto almost = drives;
    almost[0].capacity_bytes -= 4096;
    auto mixed = farming_plan(c, almost);
    for (unsigned files = 1; files <= 256; ++files)
    {
        std::vector<FarmingDrivePlan> options;
        for (auto const& d : almost)
        {
            options.push_back(farming_detail::candidate(c, d, files, 256, 0, 1));
            check(!options.back().files || options.back().files == files, "heterogeneous neighbor changed the requested geometry");
            options.back().schedule = options.size() - 1;
        }
        if (std::any_of(options.begin(), options.end(), [](auto const& option) { return !option.files; })) continue;
        check(!farming_detail::better(c, forecast(c, almost, options), mixed),
              "manifest asymmetry lost a uniform better layout");
    }
    record << "default_cores=4 workers=4 feasible=" << failed.feasible
           << " bound_s=" << failed.response_bound_seconds << " reason=" << failed.reason << '\n';
    std::cout << "fleet exhaustive/certificate/objective checks passed; elapsed_ms=" << elapsed << '\n';
}
void test_capacity_refinement()
{
    std::set<uint64_t> observed;
    auto boundary = farming_capacity_search(1, 1000, [&](uint64_t cap)
    { check(observed.insert(cap).second, "capacity search reassessed an unchanged cap"); return cap <= 731; });
    check(boundary.feasible && boundary.member_cap == 731 && boundary.evaluations <= 64,
          "capacity search lost the near-boundary feasible extent");
    observed.clear();
    auto islands = farming_capacity_search(40, 1000, [&](uint64_t cap)
    {
        check(cap >= 40 && cap <= 1000, "capacity search exceeded its committed or requested limits");
        observed.insert(cap);
        return cap <= 81 || (cap >= 697 && cap <= 719);
    });
    check(islands.feasible && islands.member_cap == 719 && islands.search_limited && observed.contains(40),
          "nonmonotone capacity search stopped at the first feasible island or claimed an optimum");
    auto exhaustive = farming_capacity_search(40, 47, [](uint64_t cap) { return cap == 45; });
    check(exhaustive.feasible && exhaustive.member_cap == 45 && !exhaustive.search_limited,
          "small nonmonotone capacity interval was not exhausted above the selected cap");
    unsigned calls = 0;
    auto interrupted = farming_capacity_search(40, 1000, [&](uint64_t cap) -> std::optional<bool>
    { if (++calls > 3) return {}; return cap == 40; });
    check(interrupted.feasible && interrupted.member_cap == 40 && interrupted.evaluations == 3 && interrupted.search_limited,
          "capacity wall-clock exhaustion discarded a feasible committed-prefix candidate");
    auto none = farming_capacity_search(40, 47, [](uint64_t) { return false; });
    check(!none.feasible && !none.search_limited, "exhaustive failed capacity search hid its coverage");
    rejects([&] { farming_capacity_search(41, 40, [](uint64_t) { return true; }); },
            "capacity search accepted a lower bound beyond the requested extent");

    FarmingConfig shared; shared.k = 18; shared.reader = FarmingReader::cached;
    shared.harvester_cores = shared.lookup_workers = 2;
    shared.max_eligible_families_per_resource = 2; shared.index_cache_bytes = 262144;
    auto old = shared; old.k = 20; old.strength = 3;
    std::vector<FarmingConfig> const configs{old, shared}; auto const original = configs;
    std::vector<FarmingDestination> drives(2, hdd());
    std::vector<FarmingDrivePlan> layouts(2);
    for (size_t lane = 0; lane < layouts.size(); ++lane)
    { drives[lane].resource = 7; layouts[lane].schedule = lane; layouts[lane].collection_slots = 256; }
    auto assess = [&](uint64_t cap)
    {
        std::vector<std::vector<uint16_t>> counts{{4}, std::vector<uint16_t>(size_t(cap / 4), 4)};
        if (cap % 4) counts[1].push_back(uint16_t(cap % 4));
        farming_detail::PlanningMemory memory{64ull << 20};
        return farming_detail::assess(shared, drives, layouts, &counts, memory, nullptr, configs);
    };
    auto const warm = assess(16), cold = assess(17);
    check(warm.response_bound_seconds < cold.response_bound_seconds,
          "mixed-cohort capacity fixture lost its complete-cache transition");
    shared.deadline_seconds = (warm.response_bound_seconds + cold.response_bound_seconds) / 2;
    auto cached = farming_capacity_search(4, 128, [&](uint64_t cap) { return assess(cap).feasible; });
    check(cached.feasible && cached.member_cap == 16 && assess(cached.member_cap).feasible && configs == original,
          "capacity refinement changed committed cohort costs or missed their cache boundary");
}
void test_wide_resource_schedule()
{
    auto drive = hdd(); drive.resource = 7; drive.max_groups = drive.max_total_members = 1;
    std::vector<FarmingDestination> drives(size_t(UINT16_MAX) + 2, drive);
    auto const physical = farming_detail::topology(drives);
    auto const lane = drives.size() - 1;
    auto config = FarmingConfig{}; config.group_members_override = 1;
    auto layout = farming_detail::candidate(config, drive, 1, 256, physical.ranks[lane], physical.lanes[lane]);
    check(physical.resources.size() == 1 && layout.files == 1 && layout.resource_file(0) == lane &&
        layout.resource_file(1) == drives.size() + lane, "a large shared resource wrapped its identity schedule");
    rejects([&] { (void)layout.resource_file(UINT64_MAX); }, "a large resource accepted an overflowing ordinal");
}
int main()
{
    try
    {
        test_layout_and_limits();
        test_farming_idle();
        test_automatic_sizing_priority();
        test_reader_capacity_comparison();
        test_k28_automatic_members();
        test_adversarial_scheduler();
        test_filter_exclusion();
        test_storage_profiles();
        test_frozen_expansion();
        test_chunk_shapes();
        test_extent_admission();
        test_planning_memory_boundaries();
        test_cohort_costs();
        test_cohort_scheduler();
        test_cohort_replacement_scheduler();
        test_large_cohort_assessment();
        test_numerical_adjustments();
        test_capacity_refinement();
        test_large_frozen_expansion();
        test_wide_resource_schedule();
        test_small_exhaustive();
        test_sparse_reader();
        test_joint_cache_assignment();
        test_cached_search_boundary();
        test_cached_comparison_bound();
        test_large_automatic_layout();
        test_independent_schedule();
        test_extent_member_churn();
        test_explicit_family_tradeoff();
        test_sparse_automatic_search();
        test_fleet();
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "farming policy tests passed\n";
    return 0;
}
