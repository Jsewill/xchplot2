// Private directory farming jobs. Progress remains in each group's durable
// construction protocol; replicated job revisions retain keys and assignments.
#pragma once
#include "host/GroupEngine.hpp"
#include "host/GroupFarming.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/PlotParameters.hpp"
#include <memory>
// Only the shared durability, checksum and file-stamp primitives are used.
// The unrelated stream checkpoint functions still require their build macro.
#ifndef STREAM_IDENTITY
#define STREAM_IDENTITY GROW_IDENTITY
#define GROW_FARM_STREAM_IDENTITY
#endif
#include "host/GroupCheckpoint.hpp"
#ifdef GROW_FARM_STREAM_IDENTITY
#undef STREAM_IDENTITY
#undef GROW_FARM_STREAM_IDENTITY
#endif

namespace group_grow
{
// Bump this when owner/base-seed derivation, family/collection identity schedules or
// the Rust group-key derivation changes. Construction checkpoints have separate
// format, algorithm and native-layout guards; legacy records retain GROW_IDENTITY.
inline constexpr char farming_key_derivation_identity[] = "directory-farming-keys-1";
inline constexpr char farming_cohort_model_identity[] = "group-farming-4";
inline constexpr char farming_current_model_identity[] = "group-farming-5";
inline constexpr char farming_cohort_key_identity[] = "directory-farming-keys-2";
inline constexpr char farming_consecutive_key_identity[] = "directory-farming-keys-1-consecutive";
inline constexpr char farming_consecutive_cohort_key_identity[] = "directory-farming-keys-2-consecutive";
enum class FarmingStateLoad { recovery, metadata_only };
class LegacyFarmingPlanBuildError : public std::runtime_error
{
public:
    std::string const producer_build;
    explicit LegacyFarmingPlanBuildError(std::string source) :
        std::runtime_error("farming plan requires its original grow build; plan --metadata-only can inspect its saved metadata"),
        producer_build(std::move(source)) {}
};
inline constexpr size_t farming_profile_metadata_bytes = 65536;
inline void check_farming_state_size(uint64_t bytes, uint64_t memory_limit)
{ require(bytes < memory_limit / 16, "saved farming plan exceeds --max-host-ram"); }
struct FarmingCohort
{
    uint64_t first_file = 0;
    FarmingConfig config;
    FarmingDrivePlan layout;
    uint64_t identity_resources = 1, identity_resource = 0, identity_epoch = 0;
    bool operator==(FarmingCohort const&) const = default;
};
struct FarmingDirectory
{
    std::string directory, filesystem;
    uint64_t capacity_bytes = 0, resource = 0;
    FarmingDrivePlan layout;
    FarmingDestination storage;
    std::string directory_identity;
    uint64_t identity_resources = 1, identity_resource = 0, identity_epoch = 0;
    // Initial forecasts retain the identity schedule. Live capacity admission
    // records exact targets separately, sealing them before publication.
    std::vector<uint16_t> extents;
    uint64_t sealed_files = 0;
    std::string fill_stop;
    // Earlier cohorts end at the following cohort's first file. The current
    // layout starts at layout_first; extents retain absolute file ordinals.
    uint64_t layout_first = 0, policy_files = 0;
    std::vector<FarmingCohort> cohorts;
    std::string control = "active";
    // Membership and obligations differ: a disconnected former writer may
    // still consume its approved grant. Detaching it never refunds that grant.
    std::string membership = "member";
    uint64_t detached_at = 0;
    uint64_t detached_source_revision = 0;
    std::string detached_source_digest;
    bool detached_acknowledged = false;
    bool detached_reclaimed = false;
    std::vector<uint16_t> grant_extents;
    std::optional<FarmingConfig> grant_config;
    // An unfinished external checkpoint can name a former location of
    // either its destination or another member providing scratch.
    std::string checkpoint_directory;
    std::string const& construction_root() const
    { return checkpoint_directory.empty() ? directory : checkpoint_directory; }
    void bind_directory(std::string path, std::string identity, bool keep_checkpoints)
    {
        if (!keep_checkpoints || path == construction_root()) checkpoint_directory.clear();
        else if (checkpoint_directory.empty()) checkpoint_directory = std::move(directory);
        directory = std::move(path); directory_identity = std::move(identity);
    }
    bool operator==(FarmingDirectory const&) const = default;
};
struct FarmingScratchPolicy
{
    std::string destination_temp = "off";
    uint64_t capacity = 0;
    // Explicit roots retain their native identity independently of the media
    // filter applied to the job's already bound destination directories.
    std::vector<std::pair<std::string, std::string>> directories;
    bool operator==(FarmingScratchPolicy const&) const = default;
};
struct FarmingState
{
    unsigned version = 6;
    // Schemas 3–13 have an implicit, immutable format. Keep their original
    // bytes on resume, including when a policy is revised or relocated.
    std::string plot_format;
    std::string_view format() const
    { return plot_format.empty() ? pos2gpu::plot_format::pos2_1_0 : std::string_view(plot_format); }
    bool supported_format() const { return format() == pos2gpu::plot_format::current; }
    std::string format_guidance() const
    {
        return "This job needs plot format " + std::string(format()) + ". This build produces " +
            std::string(pos2gpu::plot_format::current) + ". Keep the saved files together and use a matching build to resume.";
    }
    // Preserve the creating build as provenance and in every revision digest.
    // Schema/model/key derivation and numeric representation define v6 plan
    // compatibility independently.
    std::string producer_build = GROW_IDENTITY;
    FarmingConfig config;
    uint8_t identity_k = pos2gpu::plot_format::farming_k, identity_strength = 2;
    // Identifies the durable live request incorporated by this policy revision.
    std::string applied_update;
    uint64_t policy_revision = 0;
    std::string control = "active";
    uint64_t request_floor = 0;
    uint64_t manifest_reserved_bytes = 0;
    uint64_t update_reserved_bytes = 0, progress_reserved_bytes = 0;
    uint64_t owner_reserved_bytes = 0;
    // Once scratch can be delegated outside the durable output quotas,
    // disconnected recovery must retain those possibly outstanding grants.
    bool shared_scratch_possible = false;
    FarmingScratchPolicy scratch;
    // New storage cannot be proven separate from an unavailable retired
    // resource. Fold service costs conservatively without changing key lanes.
    bool conservative_storage_topology = false;
    std::string fingerprint;
    FarmingPlan estimate;
    std::vector<FarmingDirectory> directories;
    std::string job_id, parent_digest;
    uint64_t revision = 1;
    std::string seed, seed_owner, farmer, pool;
    bool pool_public_key = false;
    bool fixed_extent = false;
    bool capacity_fill = false;
    std::optional<FarmingProfileMetadata> profile_metadata;
    // Earlier revisions retain their original public JSON and canonical bytes.
    std::string profile_json;
    uint64_t capacity = 0, headroom = 64 * 1024 * 1024;
    uint64_t max_groups = UINT64_MAX, max_total_members = UINT64_MAX;
    // Retained policy ancestry authenticates a former member's old replica
    // when it returns after more than one independently published revision.
    std::vector<std::pair<uint64_t, std::string>> ancestors;
};
// Schema 11 retains the original policy layout (including fixed migration
// schedules) and identifies the additional read contention of opaque backing.
// A historical policy with ordinary storage keeps its original bytes.
inline constexpr std::string_view farming_storage_schema_prefix = "ordinary-group-farming-v11-policy-";
inline constexpr std::string_view farming_collection_schema_prefix = "ordinary-group-farming-v12-policy-";
inline constexpr std::string_view farming_standby_schema_prefix = "ordinary-group-farming-v13-policy-";
inline constexpr std::string_view farming_format_schema_prefix = "ordinary-group-farming-v14 ";
inline constexpr std::string_view farming_schema_prefix = "ordinary-group-farming-v";
template<class Predicate>
inline bool farming_uses_policy(FarmingState const& state, Predicate matches)
{
    if (matches(state.config)) return true;
    for (auto const& d : state.directories)
    {
        if (d.grant_config && matches(*d.grant_config)) return true;
        for (auto const& cohort : d.cohorts)
            if (matches(cohort.config)) return true;
    }
    return false;
}
inline bool farming_standby_policy(FarmingState const& state)
{
    return farming_uses_policy(state, [](FarmingConfig const& c) { return farming_standby_policy(c); });
}
inline bool farming_opaque_storage(FarmingState const& state)
{
    return std::any_of(state.directories.begin(), state.directories.end(), [](auto const& d) { return d.storage.opaque_backing; });
}
inline bool farming_consecutive_collections(FarmingState const& state)
{
    auto const order = FarmingCollectionOrder::consecutive;
    if (state.config.collection_order == order) return true;
    for (auto const& d : state.directories) {
        if (d.layout.consecutive_collections || (d.grant_config && d.grant_config->collection_order == order)) return true;
        for (auto const& cohort : d.cohorts)
            if (cohort.layout.consecutive_collections || cohort.config.collection_order == order) return true;
    }
    return false;
}
inline unsigned farming_state_schema(FarmingState const& state)
{
    if (!state.plot_format.empty()) return 14;
    return farming_standby_policy(state) ? 13 : farming_consecutive_collections(state) ? 12 : farming_opaque_storage(state) ? 11 : state.version;
}
inline char const* farming_state_model(unsigned policy, bool opaque, bool consecutive, bool standby = false)
{
    if (standby) return farming_standby_model_identity;
    if (consecutive) {
        if (opaque) return policy >= 8 ? "group-farming-6-consecutive" : policy >= 7 ? "group-farming-4-partial-consecutive" : "group-farming-3-partial-consecutive";
        return policy >= 8 ? "group-farming-5-consecutive" : policy >= 7 ? "group-farming-4-consecutive" : "group-farming-3-consecutive";
    }
    if (opaque) return policy >= 8 ? "group-farming-6" : policy >= 7 ? "group-farming-4-partial" : "group-farming-3-partial";
    return policy >= 8 ? farming_current_model_identity : policy >= 7 ? farming_cohort_model_identity : farming_model_identity;
}
inline char const* farming_state_model(FarmingState const& state)
{
    if (farming_uses_policy(state, [](FarmingConfig const& c) { return c.reader == FarmingReader::sparse; }))
        return farming_sparse_model_identity;
    return farming_state_model(state.version, farming_opaque_storage(state), farming_consecutive_collections(state), farming_standby_policy(state));
}
inline bool farming_control_valid(std::string_view value)
{ return value == "active" || value == "paused" || value == "draining" || value == "retired"; }
inline char const* farming_state_keys(unsigned policy, bool consecutive)
{
    if (consecutive) return policy >= 7 ? farming_consecutive_cohort_key_identity : farming_consecutive_key_identity;
    return policy >= 7 ? farming_cohort_key_identity : farming_key_derivation_identity;
}
inline char const* farming_state_keys(FarmingState const& state)
{ return farming_state_keys(state.version, farming_consecutive_collections(state)); }
inline bool farming_member(FarmingDirectory const& directory)
{ return directory.membership == "member"; }
inline bool farming_reclaimed_tombstone(FarmingDirectory const& directory)
{ return !farming_member(directory) && directory.detached_acknowledged && directory.detached_reclaimed; }
inline std::vector<uint16_t> const& farming_grants(FarmingState const& state, FarmingDirectory const& directory)
{ return state.version >= 9 ? directory.grant_extents : directory.extents; }
inline FarmingCohort farming_cohort(FarmingState const& state, FarmingDirectory const& d, uint64_t ordinal)
{
    if (ordinal >= d.layout_first)
        return {d.layout_first, d.grant_config.value_or(state.config), d.layout,
            d.identity_resources, d.identity_resource, d.identity_epoch};
    auto at = std::upper_bound(d.cohorts.begin(), d.cohorts.end(), ordinal,
        [](uint64_t file, FarmingCohort const& cohort) { return file < cohort.first_file; });
    if (at != d.cohorts.begin()) return *std::prev(at);
    throw std::runtime_error("saved farming cohort does not cover its file ordinal");
}
inline uint64_t farming_layout_files(FarmingDirectory const& d)
{ return grow_add(d.layout_first, d.layout.files); }
// Retained files keep their original k after the user updates a job. The
// admission check may include more files than the initial size forecast.
template<class FileCount>
uint64_t farming_index_total(FarmingState const& state, FileCount lane_files)
{
    uint64_t bytes = 0;
    auto count = [&](uint64_t files, FarmingConfig const& shape)
    {
        auto const per_file = farming_index_bytes(state.config.reader, shape.k);
        bytes = grow_add(bytes, farming_detail::product(files, per_file));
    };
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
    {
        auto const& d = state.directories[lane];
        auto end = lane_files(lane);
        if (end > d.layout_first)
        {
            count(end - d.layout_first, d.grant_config ? *d.grant_config : state.config);
            end = d.layout_first;
        }
        for (auto it = d.cohorts.rbegin(); it != d.cohorts.rend(); ++it)
        {
            if (end <= it->first_file) continue;
            count(end - it->first_file, it->config);
            end = it->first_file;
        }
    }
    return bytes;
}
inline uint64_t farming_layout_index_bytes(FarmingState const& state)
{
    return farming_index_total(state, [&](size_t lane) { return farming_layout_files(state.directories[lane]); });
}
inline uint64_t farming_layout_families(FarmingDirectory const& d)
{
    uint64_t result = d.layout.occupied_families(d.layout.files), end = d.layout_first;
    for (auto it = d.cohorts.rbegin(); it != d.cohorts.rend(); ++it)
    {
        result = grow_add(result, it->layout.occupied_families(end - it->first_file));
        end = it->first_file;
    }
    return result;
}
inline uint64_t farming_layout_members(FarmingDirectory const& d)
{
    uint64_t result = d.layout.total_members;
    for (size_t i = 0; i < std::min<uint64_t>(d.layout_first, d.extents.size()); ++i)
        result = grow_add(result, d.extents[i]);
    return result;
}
inline bool same_farming_assignment(FarmingState const& before, FarmingDirectory const& a,
    FarmingState const& after, FarmingDirectory const& b, uint64_t ordinal)
{
    auto const x = farming_cohort(before, a, ordinal), y = farming_cohort(after, b, ordinal);
    return x.config.k == y.config.k && x.config.strength == y.config.strength &&
        x.identity_resources == y.identity_resources && x.identity_resource == y.identity_resource &&
        x.identity_epoch == y.identity_epoch &&
        x.layout.family(ordinal - x.first_file) == y.layout.family(ordinal - y.first_file) &&
        x.layout.collection(ordinal - x.first_file) == y.layout.collection(ordinal - y.first_file);
}
inline bool valid_farming_checkpoint_roots(FarmingState const& before, FarmingState const& after)
{
    if (after.directories.size() < before.directories.size()) return false;
    // A relocation can retain its own former root. New destinations have
    // no checkpoints to inherit, even when added during a relocation.
    for (size_t lane = 0; lane < after.directories.size(); ++lane)
    {
        auto const& root = after.directories[lane].checkpoint_directory;
        if (!root.empty() && (lane >= before.directories.size() || root != before.directories[lane].construction_root())) return false;
    }
    return true;
}
inline bool valid_farming_policy_revision(FarmingState const& before, FarmingState const& after)
{
    if (after.version < 7 || after.version > 10 || after.version < before.version ||
        after.policy_revision != after.revision || after.policy_revision <= before.policy_revision ||
        !before.capacity_fill || !after.capacity_fill || !after.fixed_extent ||
        !valid_farming_checkpoint_roots(before, after) || before.producer_build != after.producer_build ||
        before.plot_format != after.plot_format ||
        after.identity_k != (before.version >= 7 ? before.identity_k : before.config.k) ||
        after.identity_strength != (before.version >= 7 ? before.identity_strength : before.config.strength) ||
        (before.shared_scratch_possible && !after.shared_scratch_possible) ||
        (before.conservative_storage_topology && !after.conservative_storage_topology)) return false;
    for (size_t lane = 0; lane < before.directories.size(); ++lane)
    {
        auto const& a = before.directories[lane]; auto const& b = after.directories[lane];
        if ((farming_reclaimed_tombstone(a) && a != b) ||
            (b.detached_reclaimed && !a.detached_reclaimed &&
                (before.version < 9 || !a.detached_acknowledged || farming_member(a)))) return false;
        if (after.version >= 9 && farming_member(a) && !farming_member(b) && b.detached_acknowledged) return false;
        // An absent member's outstanding allocation is not reclaimable by a
        // policy change. Its native owner, identity and service costs remain.
        if (before.version >= 9 && !farming_member(a) &&
            (farming_member(b) || (a.detached_acknowledged && !b.detached_acknowledged) ||
             a.detached_at != b.detached_at || a.directory != b.directory ||
             a.detached_source_revision != b.detached_source_revision || a.detached_source_digest != b.detached_source_digest ||
             a.directory_identity != b.directory_identity || a.filesystem != b.filesystem || a.resource != b.resource)) return false;
        if (before.version >= 9 && !farming_member(a) && !a.detached_acknowledged &&
            (a.capacity_bytes != b.capacity_bytes || a.storage != b.storage || a.layout != b.layout ||
             a.layout_first != b.layout_first || a.cohorts != b.cohorts || a.identity_resources != b.identity_resources ||
             a.identity_resource != b.identity_resource || a.identity_epoch != b.identity_epoch ||
             a.grant_extents != b.grant_extents || a.grant_config != b.grant_config)) return false;
        auto const& source_grants = farming_grants(before, a);
        if (b.policy_files < a.sealed_files || b.policy_files > source_grants.size() || b.policy_files > b.extents.size() ||
            (after.version < 8 ? a.sealed_files != b.sealed_files :
                (b.sealed_files < a.sealed_files || b.sealed_files > b.policy_files))) return false;
        for (uint64_t file = 0; file < b.policy_files; ++file)
        {
            bool const newly_sealed = after.version >= 8 && file >= a.sealed_files && file < b.sealed_files;
            bool const delegated = before.version >= 9 && file >= a.sealed_files;
            if (!b.extents[size_t(file)] || (delegated ? b.extents[size_t(file)] > source_grants[size_t(file)] :
                newly_sealed ? b.extents[size_t(file)] > a.extents[size_t(file)] :
                a.extents[size_t(file)] != b.extents[size_t(file)]) || !same_farming_assignment(before, a, after, b, file)) return false;
        }
    }
    return true;
}
template<class AddCohort>
inline FarmingConfig farming_assessment_cohorts(FarmingState const& state,
    std::span<std::vector<uint16_t> const> members, AddCohort add)
{
    require(members.size() == state.directories.size(), "farming assessment destination count differs");
    auto envelope = state.config;
    envelope.filter_bits = uint8_t(farming_filter_bits(state.config));
    envelope.future_filter_bits = uint8_t(farming_filter_bits(state.config, true));
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
    {
        auto const& d = state.directories[lane];
        for (size_t i = 0; i <= d.cohorts.size(); ++i)
        {
            auto cohort = i < d.cohorts.size() ? d.cohorts[i] : farming_cohort(state, d, d.layout_first);
            auto const first = std::min<uint64_t>(cohort.first_file, members[lane].size());
            auto const last = std::min<uint64_t>(i < d.cohorts.size() ?
                (i + 1 < d.cohorts.size() ? d.cohorts[i + 1].first_file : d.layout_first) : members[lane].size(), members[lane].size());
            // All cohorts share the current harvester and filter assumptions.
            // Legacy revisions retain their global worst-case service envelope;
            // current revisions assess each cohort's own service costs together.
            cohort.config.filter_bits = state.config.filter_bits;
            cohort.config.future_filter_bits = state.config.future_filter_bits;
            if (state.version < 8 && last > first)
            {
                envelope.k = std::max(envelope.k, cohort.config.k);
                envelope.filter_bits = std::min(envelope.filter_bits, uint8_t(farming_filter_bits(cohort.config)));
                envelope.future_filter_bits = std::min(envelope.future_filter_bits, uint8_t(farming_filter_bits(cohort.config, true)));
                envelope.chain_seconds_per_member = std::max(envelope.chain_seconds_per_member, cohort.config.chain_seconds_per_member);
                envelope.index_seconds_per_entry = std::max(envelope.index_seconds_per_entry, cohort.config.index_seconds_per_entry);
                envelope.compressed_index_bytes_per_entry = std::max(envelope.compressed_index_bytes_per_entry, cohort.config.compressed_index_bytes_per_entry);
                envelope.lookup_memory_per_member = std::max(envelope.lookup_memory_per_member, cohort.config.lookup_memory_per_member);
            }
            add(lane, cohort, std::span(members[lane]).subspan(size_t(first), size_t(last - first)));
        }
    }
    farming_detail::validate(envelope, {});
    return envelope;
}
inline FarmingAssessment farming_assess_state(FarmingState const& state,
    std::vector<std::vector<uint16_t>> const& members, uint64_t memory_limit, FarmingAdjustments* adjustments = nullptr,
    std::span<FarmingDestination const> observed = {})
{
    require(observed.empty() || observed.size() == state.directories.size(), "invalid current farming storage observations");
    farming_detail::PlanningMemory memory{memory_limit};
    uint64_t rows = state.directories.size();
    for (auto const& d : state.directories) farming_detail::add(rows, d.cohorts.size());
    memory.add(farming_detail::product(rows, (sizeof(FarmingConfig) + sizeof(FarmingDrivePlan) + sizeof(FarmingDestination) + sizeof(std::vector<uint16_t>)) * 2));
    for (auto const& lane : members) memory.add(lane.size() * sizeof(uint16_t));
    std::vector<FarmingConfig> configs; configs.reserve(rows);
    std::vector<FarmingDrivePlan> layouts; layouts.reserve(rows);
    std::vector<FarmingDestination> destinations; destinations.reserve(rows);
    std::vector<std::vector<uint16_t>> extents; extents.reserve(rows);
    auto const envelope = farming_assessment_cohorts(state, members, [&](size_t lane, FarmingCohort const& cohort, auto files)
    {
        configs.push_back(cohort.config); layouts.push_back(cohort.layout);
        destinations.push_back(observed.empty() ? state.directories[lane].storage : observed[lane]);
        if (state.version >= 9 && state.conservative_storage_topology) destinations.back().resource = 0;
        extents.emplace_back(files.begin(), files.end());
    });
    if (adjustments)
    {
        *adjustments = farming_adjustments(envelope, destinations, layouts, extents, memory.limit - memory.used, configs, state.version >= 8);
        return adjustments->baseline;
    }
    return farming_detail::assess(envelope, destinations, layouts, &extents, memory, nullptr, configs, state.version >= 8);
}
inline bool same_farming_profile_metadata(FarmingState const& before, FarmingState const& after)
{ return before.profile_metadata == after.profile_metadata && before.profile_json == after.profile_json; }
inline std::string farming_profile_metadata_text(FarmingProfileMetadata const& profile, unsigned version = 5)
{
    require(version >= 6 || !profile.reader_calibration, "scoped reader calibration requires farming plan v6");
    uint64_t bytes = 0;
    auto string = [&](std::string const& value) { bytes = grow_add(bytes, value.size()); };
    string(profile.source); string(profile.captured_at); string(profile.chia_version); string(profile.host_name);
    string(profile.config_status); string(profile.inventory_status);
    if (profile.reader_calibration)
    {
        validate_reader_calibration_scope(*profile.reader_calibration); string(profile.reader_calibration->method);
        string(profile.reader_calibration->host_name); string(profile.reader_calibration->captured_at);
    }
    for (auto const& assumption : profile.assumptions) string(assumption);
    require(bytes <= farming_profile_metadata_bytes && profile.assumptions.size() <= 64,
        "saved farming profile metadata exceeds its bound");
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<long double>::max_digits10);
    out << std::quoted(profile.source) << ' ' << std::quoted(profile.captured_at) << ' '
        << std::quoted(profile.chia_version) << ' ' << std::quoted(profile.host_name) << '\n'
        << std::quoted(profile.config_status) << ' ' << std::quoted(profile.inventory_status) << '\n'
        << profile.detected_logical_cpus << ' ' << profile.detected_available_memory_bytes << ' '
        << profile.inventory_available << ' ' << profile.inventory_v1_files << ' ' << profile.inventory_v2_files << ' '
        << profile.inventory_v2_members << ' ' << profile.inventory_failed_files << ' ' << profile.inventory_no_key_files << '\n'
        << profile.assumptions.size();
    for (auto const& assumption : profile.assumptions) out << ' ' << std::quoted(assumption);
    out << '\n';
    if (version >= 6)
    {
        // The scope tag also versions this record inside queued updates.
        // Preserve exact legacy bytes (0 absent, 1 original scope). Older
        // readers reject later tags before consuming new fields.
        unsigned const tag = !profile.reader_calibration ? 0 : !profile.reader_calibration->storage.empty() ? 3 :
            profile.reader_calibration->sampled_min_members ? 2 : 1;
        out << tag;
        if (profile.reader_calibration)
        {
            auto const& scope = *profile.reader_calibration;
            out << ' ' << unsigned(scope.k) << ' ' << unsigned(scope.strength) << ' ' << unsigned(scope.reader)
                << ' ' << std::quoted(scope.method) << ' ' << scope.margin
                << ' ' << std::quoted(scope.host_name) << ' ' << std::quoted(scope.captured_at);
            if (tag >= 2) out << ' ' << scope.sampled_min_members << ' ' << scope.sampled_max_members;
            if (tag == 3)
            {
                out << ' ' << scope.storage.size();
                for (auto const& sample : scope.storage)
                    out << ' ' << std::quoted(sample.device_key) << ' ' << sample.read_bytes_per_second << ' '
                        << sample.access_ns << ' ' << sample.concurrency;
            }
        }
        out << '\n';
    }
    auto text = out.str();
    require(text.size() <= farming_profile_metadata_bytes, "saved farming profile metadata exceeds its bound");
    return text;
}
inline FarmingProfileMetadata farming_profile_metadata_read(std::istream& in, unsigned version = 5)
{
    FarmingProfileMetadata profile;
    size_t count = 0;
    in >> std::quoted(profile.source) >> std::quoted(profile.captured_at) >> std::quoted(profile.chia_version)
        >> std::quoted(profile.host_name) >> std::quoted(profile.config_status) >> std::quoted(profile.inventory_status)
        >> profile.detected_logical_cpus >> profile.detected_available_memory_bytes >> profile.inventory_available
        >> profile.inventory_v1_files >> profile.inventory_v2_files >> profile.inventory_v2_members
        >> profile.inventory_failed_files >> profile.inventory_no_key_files >> count;
    require(in && count <= 64, "invalid saved farming profile metadata");
    profile.assumptions.clear(); profile.assumptions.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        std::string assumption; in >> std::quoted(assumption);
        require(bool(in), "incomplete saved farming profile metadata");
        profile.assumptions.push_back(std::move(assumption));
    }
    if (version >= 6)
    {
        unsigned calibrated = 0; in >> calibrated;
        require(in && calibrated <= 3, "invalid saved reader calibration version");
        if (calibrated)
        {
            ReaderCalibrationScope scope; unsigned k = 0, strength = 0, reader = 0;
            in >> k >> strength >> reader >> std::quoted(scope.method) >> scope.margin
                >> std::quoted(scope.host_name) >> std::quoted(scope.captured_at);
            if (calibrated >= 2)
            {
                unsigned low = 0, high = 0; in >> low >> high;
                require(in && low && low <= high && high <= UINT16_MAX, "invalid saved calibration membership range");
                scope.sampled_min_members = uint16_t(low); scope.sampled_max_members = uint16_t(high);
            }
            if (calibrated == 3)
            {
                unsigned count = 0; in >> count;
                require(in && count && count <= 64, "invalid saved storage calibration count");
                scope.storage.resize(count);
                for (auto& sample : scope.storage)
                    in >> std::quoted(sample.device_key) >> sample.read_bytes_per_second >> sample.access_ns >> sample.concurrency;
            }
            require(in && k <= UINT8_MAX && strength <= UINT8_MAX && reader <= unsigned(FarmingReader::sparse),
                "invalid saved reader calibration scope");
            scope.k = uint8_t(k); scope.strength = uint8_t(strength); scope.reader = FarmingReader(reader);
            validate_reader_calibration_scope(scope); profile.reader_calibration = std::move(scope);
        }
    }
    (void)farming_profile_metadata_text(profile, version);
    return profile;
}
inline void set_farming_state_profile(FarmingState& state, FarmingProfile const& profile)
{
    require(state.version >= 5 && profile.config == state.config,
        "saved farming profile differs from its configuration");
    profile_detail::validate(profile.config);
    validate_reader_calibration_scope(profile, state.config);
    (void)farming_profile_metadata_text(profile, state.version);
    state.profile_metadata = profile;
    state.profile_json.clear();
}
inline std::optional<FarmingProfile> farming_state_profile(FarmingState const& state,
    uint64_t memory_limit = profile_detail::parsing_memory_bytes)
{
    if (state.version < 5)
    {
        if (state.profile_json.empty()) return std::nullopt;
        std::istringstream in(state.profile_json);
        auto profile = read_farming_profile(in, memory_limit);
        require(!profile.reader_calibration, "scoped reader calibration requires farming plan v6");
        return profile;
    }
    if (!state.profile_metadata) return std::nullopt;
    require(state.version >= 6 || !state.profile_metadata->reader_calibration,
        "scoped reader calibration requires farming plan v6");
    require(farming_profile_metadata_memory(*state.profile_metadata) < memory_limit,
        "saved farming profile metadata exceeds its parsing memory budget");
    FarmingProfile profile;
    static_cast<FarmingProfileMetadata&>(profile) = *state.profile_metadata;
    profile.config = state.config;
    profile_detail::validate(profile.config);
    validate_reader_calibration_scope(profile, profile.config);
    return profile;
}
inline void initialize_farming_extents(FarmingState& state, size_t first = 0, uint64_t memory_limit = profile_detail::parsing_memory_bytes)
{
    if (!state.capacity_fill) return;
    for (size_t lane = first; lane < state.directories.size(); ++lane)
    {
        auto& d = state.directories[lane];
        auto const bytes = farming_detail::product(d.layout.files, sizeof(uint16_t));
        require(bytes <= memory_limit && d.layout.files <= d.extents.max_size(), "farming extents exceed their memory grant");
        memory_limit -= bytes;
        d.extents.clear(); d.extents.reserve(size_t(d.layout.files));
        for (uint64_t file = 0; file < d.layout.files; ++file) d.extents.push_back(d.layout.file_members(file));
        d.sealed_files = 0; d.fill_stop.clear();
    }
}
inline uint64_t farming_extent_memory(FarmingState const& state)
{
    uint64_t bytes = grow_add(state.profile_json.capacity(), state.producer_build.capacity());
    if (state.profile_metadata) bytes = grow_add(bytes, farming_profile_metadata_memory(*state.profile_metadata));
    for (auto const& d : state.directories)
    {
        bytes = grow_add(bytes, d.checkpoint_directory.capacity() + 1);
        bytes = grow_add(bytes, grow_add((d.extents.capacity() + d.grant_extents.capacity()) * sizeof(uint16_t),
            grow_add(d.cohorts.capacity() * sizeof(FarmingCohort),
                grow_add(d.fill_stop.capacity(), grow_add(d.membership.capacity(), d.detached_source_digest.capacity())))));
    }
    for (auto const& [revision, digest] : state.ancestors)
        bytes = grow_add(bytes, grow_add(sizeof(std::pair<uint64_t, std::string>), digest.capacity()));
    for (auto const& [path, identity] : state.scratch.directories)
        bytes = grow_add(bytes, sizeof(std::pair<std::string, std::string>) + path.capacity() + identity.capacity());
    return bytes;
}
inline uint64_t farming_revision_margin(FarmingState const& state)
{
    // Every lane can seal its current extent and record its terminal reason,
    // including decimal count growth, after the last successful admission.
    return state.version >= 9 ? grow_add(256, farming_detail::product(state.directories.size(), 192)) :
        grow_add(128, farming_detail::product(state.directories.size(), 64));
}
inline bool farming_revision_fits(FarmingState const& state, uint64_t bytes)
{
    uint64_t const auxiliary = state.version >= 8 ? grow_add(grow_add(state.update_reserved_bytes, state.progress_reserved_bytes),
        state.version >= 9 ? state.owner_reserved_bytes : 0) : 0;
    if (auxiliary > state.manifest_reserved_bytes) return false;
    uint64_t const capacity = (state.manifest_reserved_bytes - auxiliary) / (state.version == 7 ? 4 : 2);
    return bytes <= capacity && farming_revision_margin(state) <= capacity - bytes;
}
inline bool valid_farming_extent_revision(FarmingState const& before, FarmingState const& after)
{
    if (before.capacity_fill != after.capacity_fill || before.version != after.version ||
        !valid_farming_checkpoint_roots(before, after) ||
        before.producer_build != after.producer_build || before.plot_format != after.plot_format ||
        !same_farming_profile_metadata(before, after) ||
        (before.version >= 7 && (before.identity_k != after.identity_k || before.identity_strength != after.identity_strength)) ||
        before.applied_update != after.applied_update || before.policy_revision != after.policy_revision ||
        before.control != after.control || before.request_floor != after.request_floor ||
        before.update_reserved_bytes != after.update_reserved_bytes || before.progress_reserved_bytes != after.progress_reserved_bytes ||
        before.owner_reserved_bytes != after.owner_reserved_bytes ||
        before.shared_scratch_possible != after.shared_scratch_possible || before.scratch != after.scratch ||
        before.conservative_storage_topology != after.conservative_storage_topology) return false;
    for (size_t lane = 0; lane < before.directories.size(); ++lane)
    {
        auto const& a = before.directories[lane]; auto const& b = after.directories[lane];
        if (farming_reclaimed_tombstone(a) && a != b) return false;
        // Since v8 a relocation requires a policy revision. Ordinary
        // extent progress cannot retire a saved checkpoint binding.
        if (before.version >= 8 && a.checkpoint_directory != b.checkpoint_directory) return false;
        if (a.cohorts != b.cohorts || a.layout_first != b.layout_first || a.policy_files != b.policy_files ||
            a.control != b.control || a.membership != b.membership || a.detached_at != b.detached_at ||
            a.detached_source_revision != b.detached_source_revision || a.detached_source_digest != b.detached_source_digest ||
            a.detached_acknowledged != b.detached_acknowledged ||
            a.detached_reclaimed != b.detached_reclaimed ||
            a.grant_extents != b.grant_extents || a.grant_config != b.grant_config) return false;
        if (b.sealed_files < a.sealed_files || (before.version < 8 && b.sealed_files > a.sealed_files + 1) ||
            b.extents.size() < a.sealed_files || b.extents.size() > a.extents.size() + 1 ||
            (!a.fill_stop.empty() && (a.fill_stop != b.fill_stop || a.extents != b.extents))) return false;
        bool const stopped = !b.fill_stop.empty();
        if (stopped && b.sealed_files != b.extents.size()) return false;
        if (b.extents.size() < a.extents.size() && b.fill_stop != "capacity" && !(before.version >= 8 &&
            (b.fill_stop == "farming-limit" || b.fill_stop == "group-limit" || b.fill_stop == "total-member-limit" ||
             b.fill_stop == "metadata-capacity"))) return false;
        if (b.extents.size() > a.extents.size() && (a.sealed_files != a.extents.size() || b.extents.back() != 1)) return false;
        for (size_t file = 0; file < a.extents.size(); ++file)
        {
            if (file < a.sealed_files && a.extents[file] != b.extents[file]) return false;
            if (file >= b.extents.size()) continue;
            if (a.extents[file] == b.extents[file]) continue;
            if (file != a.sealed_files && !(before.version >= 8 && file < b.sealed_files)) return false;
            if (b.extents[file] > a.extents[file])
            {
                if (file + 1 < farming_layout_files(a) || b.sealed_files != a.sealed_files ||
                    unsigned(b.extents[file]) != unsigned(a.extents[file]) + 1) return false;
            }
            else if (before.version < 8 ? b.sealed_files != a.sealed_files + 1 : file >= b.sealed_files) return false;
        }
    }
    return true;
}
inline void farming_config_write(std::ostream& out, FarmingConfig const& c, bool allow_consecutive, bool standby)
{
    require(standby || !farming_standby_policy(c), "unsupported saved farming standby policy");
    require(c.collection_order <= (allow_consecutive ? FarmingCollectionOrder::consecutive : FarmingCollectionOrder::fixed),
        "unsupported saved farming collection order");
    out << unsigned(c.k) << ' ' << unsigned(c.strength) << ' ' << unsigned(c.filter_bits) << ' '
        << unsigned(c.future_filter_bits) << ' ' << unsigned(c.reader) << ' ' << unsigned(c.objective) << ' '
        << c.harvester_cores << ' ' << c.lookup_workers << ' '
        << c.index_cache_bytes << ' ' << c.memory_bytes << ' ' << c.deadline_seconds << ' '
        << c.challenge_seconds << ' ' << c.group_members_override << ' ' << c.collection_slots_override << ' '
        << unsigned(c.collection_override) << ' ' << unsigned(c.collection_order) << ' ' << c.chain_seconds_per_member << ' '
        << c.index_seconds_per_entry << ' ' << c.compressed_index_bytes_per_entry << ' ' << c.lookup_memory_per_member << ' '
        << c.cpu_work_weight << ' ' << c.io_work_weight << ' ' << c.max_eligible_families_per_resource;
    if (standby) out << ' ' << c.standby_seconds << ' ' << c.wake_ms;
    out << '\n';
}
inline void farming_config_write(std::ostream& out, FarmingConfig const& c)
{ farming_config_write(out, c, true, farming_standby_policy(c)); }
inline FarmingConfig farming_config_read(std::istream& in, bool allow_consecutive = false, bool standby = false)
{
    FarmingConfig c;
    unsigned k, strength, filter, future, reader, objective, members, slots, collection, order;
    in >> k >> strength >> filter >> future >> reader >> objective >> c.harvester_cores >> c.lookup_workers >> c.index_cache_bytes >>
        c.memory_bytes >> c.deadline_seconds >> c.challenge_seconds >> members >> slots >> collection >> order >> c.chain_seconds_per_member >> c.index_seconds_per_entry >>
        c.compressed_index_bytes_per_entry >> c.lookup_memory_per_member >> c.cpu_work_weight >> c.io_work_weight >>
        c.max_eligible_families_per_resource;
    if (standby) in >> c.standby_seconds >> c.wake_ms;
    require(in && k <= 255 && strength <= 255 && filter <= 255 && future <= 255 && reader <= unsigned(FarmingReader::sparse) &&
        objective <= unsigned(standby ? FarmingObjective::idle : FarmingObjective::latency) && (c.standby_seconds || !c.wake_ms) &&
        members <= 65535 && slots <= 256 && collection <= 255 &&
        order <= unsigned(allow_consecutive ? FarmingCollectionOrder::consecutive : FarmingCollectionOrder::fixed) &&
        c.harvester_cores && c.lookup_workers && c.lookup_workers <= 1024 && c.memory_bytes &&
        c.cpu_work_weight > 0 && std::isfinite(c.cpu_work_weight) && c.io_work_weight > 0 && std::isfinite(c.io_work_weight) &&
        c.max_eligible_families_per_resource &&
        c.deadline_seconds > 0 && c.challenge_seconds > 0, "invalid saved farming profile");
    c.k = uint8_t(k); c.strength = uint8_t(strength); c.filter_bits = uint8_t(filter);
    c.future_filter_bits = uint8_t(future); c.reader = FarmingReader(reader); c.objective = FarmingObjective(objective);
    c.group_members_override = uint16_t(members); c.collection_slots_override = uint16_t(slots);
    c.collection_override = uint8_t(collection); c.collection_order = FarmingCollectionOrder(order);
    return c;
}
inline void farming_collection_layout_write(std::ostream& out, FarmingDrivePlan const& plan, bool extended)
{
    require((extended || !plan.consecutive_collections) && (plan.consecutive_collections || !plan.collection_offset),
        "invalid saved farming collection schedule");
    if (extended) out << ' ' << plan.consecutive_collections << ' ' << unsigned(plan.collection_offset);
}
inline void farming_collection_layout_read(std::istream& in, FarmingDrivePlan& plan, bool extended)
{
    if (!extended) return;
    unsigned offset = 0; in >> plan.consecutive_collections >> offset;
    require(in && offset <= UINT8_MAX && (plan.consecutive_collections || !offset), "invalid saved farming collection schedule");
    plan.collection_offset = uint8_t(offset);
}
// Storage defaults and overrides contain only the fields previously repeated
// in every directory. Its physical resource remains the directory's resource.
inline constexpr unsigned farming_storage_fields = 511;
inline unsigned farming_storage_overrides(FarmingDestination const& value, FarmingDestination const& defaults)
{
    return unsigned(value.known_device != defaults.known_device) |
        (unsigned(value.nonrotating != defaults.nonrotating) << 1) |
        (unsigned(value.read_bytes_per_second != defaults.read_bytes_per_second) << 2) |
        (unsigned(value.read_latency_seconds != defaults.read_latency_seconds) << 3) |
        (unsigned(value.read_concurrency != defaults.read_concurrency) << 4) |
        (unsigned(value.capacity_bytes != defaults.capacity_bytes) << 5) |
        (unsigned(value.max_file_bytes != defaults.max_file_bytes) << 6) |
        (unsigned(value.max_total_members != defaults.max_total_members) << 7) |
        (unsigned(value.max_groups != defaults.max_groups) << 8) |
        (unsigned(value.opaque_backing != defaults.opaque_backing) << 9);
}
inline void farming_storage_write(std::ostream& out, FarmingDestination const& value, unsigned mask)
{
    out << mask;
    if (mask & 1) out << ' ' << value.known_device;
    if (mask & 2) out << ' ' << value.nonrotating;
    if (mask & 4) out << ' ' << value.read_bytes_per_second;
    if (mask & 8) out << ' ' << value.read_latency_seconds;
    if (mask & 16) out << ' ' << value.read_concurrency;
    if (mask & 32) out << ' ' << value.capacity_bytes;
    if (mask & 64) out << ' ' << value.max_file_bytes;
    if (mask & 128) out << ' ' << value.max_total_members;
    if (mask & 256) out << ' ' << value.max_groups;
    if (mask & 512) out << ' ' << value.opaque_backing;
    out << '\n';
}
inline FarmingDestination farming_storage_read(std::istream& in, FarmingDestination value = {}, bool complete = false, bool opaque = false)
{
    unsigned mask = 0; in >> mask;
    require(in && mask <= (farming_storage_fields | (opaque ? 512u : 0u)) && (!complete || (mask & farming_storage_fields) == farming_storage_fields),
        "invalid saved farming storage overrides");
    if (mask & 1) in >> value.known_device;
    if (mask & 2) in >> value.nonrotating;
    if (mask & 4) in >> value.read_bytes_per_second;
    if (mask & 8) in >> value.read_latency_seconds;
    if (mask & 16) in >> value.read_concurrency;
    if (mask & 32) in >> value.capacity_bytes;
    if (mask & 64) in >> value.max_file_bytes;
    if (mask & 128) in >> value.max_total_members;
    if (mask & 256) in >> value.max_groups;
    if (mask & 512) in >> value.opaque_backing;
    require(bool(in), "incomplete saved farming storage overrides");
    return value;
}
inline bool farming_checkpoint_roots(FarmingState const& state)
{
    return std::any_of(state.directories.begin(), state.directories.end(),
        [](auto const& d) { return !d.checkpoint_directory.empty(); });
}
inline std::string farming_state_text(FarmingState const& state, bool keyless = false,
    std::span<std::filesystem::path const> preview_paths = {})
{
    require(preview_paths.empty() || (keyless && preview_paths.size() == state.directories.size()),
        "invalid destination bindings for farming preview");
    require(state.version >= 3 && state.version <= 10, "unsupported saved farming plan version");
    require(state.profile_json.size() <= farming_profile_metadata_bytes,
        "saved farming profile metadata exceeds its bound");
    require(state.version < 5 || state.profile_json.empty(), "saved farming profile duplicates its configuration");
    if (state.profile_metadata)
    {
        require(state.version >= 6 || !state.profile_metadata->reader_calibration,
            "scoped reader calibration requires farming plan v6");
        validate_reader_calibration_scope(*state.profile_metadata, state.config);
    }
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<long double>::max_digits10);
    bool const opening = std::any_of(state.directories.begin(), state.directories.end(), [](auto const& d) { return d.layout.opening_members; });
    require(!opening || (state.version == 6 && state.fixed_extent && !state.capacity_fill && !state.config.group_members_override),
        "a smaller first group requires an automatic, fixed migration assignment");
    bool const opaque = farming_opaque_storage(state);
    bool const consecutive = farming_consecutive_collections(state);
    bool const standby = farming_standby_policy(state);
    require(!consecutive || state.version >= 6, "consecutive collection schedules require a compatible farming plan");
    auto const prefix = standby ? farming_standby_schema_prefix : consecutive ? farming_collection_schema_prefix :
        opaque ? farming_storage_schema_prefix : farming_schema_prefix;
    if (state.plot_format.empty()) out << prefix;
    else out << farming_format_schema_prefix << state.plot_format << ' ' << prefix.substr(farming_schema_prefix.size());
    bool const checkpoints = farming_checkpoint_roots(state);
    out << state.version << (opening ? "-opening" : "") << (standby && consecutive ? "-consecutive" : "")
        << ((standby || consecutive) && opaque ? "-opaque" : "") << (checkpoints ? "-checkpoint-roots" : "") << '\n'
        << std::quoted(state.producer_build) << '\n' << std::quoted(farming_state_model(state)) << '\n';
    if (state.version >= 6) out << std::quoted(farming_state_keys(state.version, consecutive)) << ' '
        << std::numeric_limits<long double>::radix << ' ' << std::numeric_limits<long double>::digits << ' '
        << std::numeric_limits<long double>::max_exponent << '\n';
    out << std::quoted(keyless ? std::string(64, '0') : state.fingerprint) << '\n';
    out << std::quoted(state.job_id) << ' ' << state.revision << ' ' << std::quoted(state.parent_digest) << '\n'
        << std::quoted(keyless ? std::string(64, '0') : state.seed) << ' ' << std::quoted(keyless ? std::string{} : state.seed_owner)
        << ' ' << std::quoted(keyless ? std::string(96, '0') : state.farmer) << ' '
        << std::quoted(keyless ? std::string(state.pool_public_key ? 96 : 64, '0') : state.pool)
        << ' ' << state.pool_public_key << ' ' << state.fixed_extent << '\n'
        << state.capacity << ' ' << state.headroom << ' ' << state.max_groups << ' ' << state.max_total_members << '\n';
    if (state.version == 4) out << state.capacity_fill << ' ' << std::quoted(state.profile_json) << '\n';
    if (state.version >= 5)
    {
        out << state.capacity_fill << ' ' << state.profile_metadata.has_value() << '\n';
        if (state.profile_metadata) out << farming_profile_metadata_text(*state.profile_metadata, state.version);
    }
    out << state.manifest_reserved_bytes << '\n';
    farming_config_write(out, state.config, consecutive, standby);
    if (state.version >= 7) out << unsigned(state.identity_k) << ' ' << unsigned(state.identity_strength) << ' '
        << std::quoted(state.applied_update) << ' ' << state.policy_revision << '\n';
    if (state.version >= 8) out << std::quoted(state.control) << ' ' << state.request_floor << ' '
        << state.update_reserved_bytes << ' ' << state.progress_reserved_bytes << '\n';
    if (state.version >= 9)
    {
        out << state.owner_reserved_bytes << ' ' << state.shared_scratch_possible << ' ' << state.conservative_storage_topology << '\n';
        out << state.ancestors.size() << '\n';
        for (auto const& [revision, digest] : state.ancestors) out << revision << ' ' << std::quoted(digest) << '\n';
    }
    if (state.version >= 10)
    {
        out << std::quoted(state.scratch.destination_temp) << ' ' << state.scratch.capacity << ' ' << state.scratch.directories.size() << '\n';
        for (auto const& [path, identity] : state.scratch.directories) out << std::quoted(path) << ' ' << std::quoted(identity) << '\n';
    }
    auto const& e = state.estimate;
    out << e.feasible << ' ' << e.index_bytes << ' ' << e.reader_memory_bytes << ' ' << e.planning_memory_bytes << ' '
        << e.candidates_evaluated << ' ' << e.cpu_utilization << ' ' << e.worker_utilization << '\n'
        << std::quoted(e.reason) << ' ' << e.response_bound_seconds << ' ' << e.dynamic_work_seconds_per_sp << ' '
        << e.cpu_work_seconds_per_sp << ' ' << e.io_work_seconds_per_sp << ' '
        << e.max_eligible_families_per_resource << '\n' << state.directories.size() << '\n';
    FarmingDestination const defaults = state.directories.empty() ? FarmingDestination{} : state.directories.front().storage;
    if (state.version >= 5 || opaque) farming_storage_write(out, defaults, farming_storage_fields | (defaults.opaque_backing ? 512u : 0u));
    for (size_t i = 0; i < state.directories.size(); ++i)
    {
        auto const& d = state.directories[i];
        auto const& p = d.layout;
        if (preview_paths.empty()) out << std::quoted(d.directory);
        else out << std::quoted(file_io::path_text(preview_paths[i]));
        if (checkpoints) out << ' ' << std::quoted(d.checkpoint_directory);
        out << ' ' << std::quoted(d.filesystem) << ' ' << d.capacity_bytes << ' ' << d.resource << '\n'
            << std::quoted(d.directory_identity) << ' ' << d.identity_resources << ' ' << d.identity_resource << ' '
            << d.identity_epoch << ' ' << p.schedule << '\n'
            << p.total_members << ' ' << p.files << ' ' << p.families << ' ' << p.group_bytes << ' '
            << p.group_members << ' ' << p.collection_slots << ' ' << unsigned(p.collection_bits) << ' '
            << unsigned(p.collection_base) << ' ' << p.fixed_members << ' ' << p.resource_rank << ' ' << p.resource_lanes;
        if (opening) out << ' ' << p.opening_members;
        farming_collection_layout_write(out, p, consecutive);
        out << '\n';
        if (state.version >= 5 || opaque) farming_storage_write(out, d.storage, farming_storage_overrides(d.storage, defaults));
        else out << d.storage.known_device << ' ' << d.storage.nonrotating << ' ' << d.storage.read_bytes_per_second << ' '
            << d.storage.read_latency_seconds << ' ' << d.storage.read_concurrency << '\n'
            << d.storage.capacity_bytes << ' ' << d.storage.max_file_bytes << ' ' << d.storage.max_total_members << ' '
            << d.storage.max_groups << '\n';
        if (state.version >= 4)
        {
            size_t runs = 0;
            for (size_t file = 0; file < d.extents.size(); ++file)
                if (!file || d.extents[file] != d.extents[file - 1]) ++runs;
            out << d.sealed_files << ' ' << std::quoted(d.fill_stop) << ' ' << d.extents.size() << ' ' << runs;
            for (size_t first = 0; first < d.extents.size();)
            {
                size_t last = first + 1;
                while (last < d.extents.size() && d.extents[last] == d.extents[first]) ++last;
                out << ' ' << d.extents[first] << ' ' << last - first; first = last;
            }
            out << '\n';
        }
        if (state.version >= 7)
        {
            out << d.layout_first << ' ' << d.policy_files << ' ' << d.cohorts.size() << '\n';
            for (auto const& cohort : d.cohorts)
            {
                out << cohort.first_file << ' ' << cohort.identity_resources << ' ' << cohort.identity_resource << ' '
                    << cohort.identity_epoch << '\n';
                farming_config_write(out, cohort.config, consecutive, standby);
                auto const& p = cohort.layout;
                out << p.schedule << ' ' << p.total_members << ' ' << p.files << ' ' << p.families << ' ' << p.group_bytes << ' '
                    << p.group_members << ' ' << p.collection_slots << ' ' << unsigned(p.collection_bits) << ' ' << unsigned(p.collection_base) << ' '
                    << p.fixed_members << ' ' << p.resource_rank << ' ' << p.resource_lanes;
                farming_collection_layout_write(out, p, consecutive);
                out << '\n';
            }
        }
        if (state.version >= 8) out << std::quoted(d.control) << '\n';
        if (state.version >= 9)
        {
            out << std::quoted(d.membership) << ' ' << d.detached_at << ' ' << d.detached_source_revision << ' '
                << std::quoted(d.detached_source_digest) << ' ' << d.detached_acknowledged << ' ' << d.detached_reclaimed << ' '
                << d.grant_config.has_value() << '\n';
            if (d.grant_config) farming_config_write(out, *d.grant_config, consecutive, standby);
            size_t runs = 0;
            for (size_t file = 0; file < d.grant_extents.size(); ++file)
                if (!file || d.grant_extents[file] != d.grant_extents[file - 1]) ++runs;
            out << d.grant_extents.size() << ' ' << runs;
            for (size_t first = 0; first < d.grant_extents.size();)
            {
                size_t last = first + 1;
                while (last < d.grant_extents.size() && d.grant_extents[last] == d.grant_extents[first]) ++last;
                out << ' ' << d.grant_extents[first] << ' ' << last - first; first = last;
            }
            out << '\n';
        }
    }
    return out.str();
}
inline std::filesystem::path stage_farming_state(std::filesystem::path const& path, std::string const& contents, bool failpoints = true)
{
    auto const pending = file_io::native_path(file_io::path_text(path) + ".next");
    require(!std::filesystem::exists(pending), "pending farming revision must be recovered first");
    stream_state::atomic_save(pending, contents, false);
    if (failpoints) grow_failpoint("farm-plan-before-publication");
    return pending;
}
inline std::filesystem::path stage_farming_state(std::filesystem::path const& path, FarmingState const& state)
{
    auto contents = farming_state_text(state);
    auto const digest = stream_state::digest(contents);
    contents += digest + '\n';
    return stage_farming_state(path, contents);
}
inline void rename_farming_record(std::filesystem::path const& pending, std::filesystem::path const& path, bool replace)
{
    if (!file_io::rename_file(pending, path, replace)) return;
    int const error = errno;
    if (!replace && (error == EINVAL || error == ENOSYS || error == ENOTSUP || error == EOPNOTSUPP))
        throw std::filesystem::filesystem_error("this saved farming journal needs atomic exclusive rename; "
            "preserve the plan and its .next files and restore its record filesystem with exclusive rename support", path,
            {error, std::generic_category()});
    throw std::filesystem::filesystem_error("publish farming record", path, {error, std::generic_category()});
}
inline void publish_farming_state(std::filesystem::path const& pending, std::filesystem::path const& path, bool replace)
{
    // The controller holds all member directory locks, checks the parent
    // revision, and stages every copy before replacing any published copy.
    rename_farming_record(pending, path, replace);
    stream_state::sync_path(path.parent_path(), true);
    grow_failpoint("farm-plan-published");
}
struct FarmingStateFile
{
    std::string body, digest;
    stream_state::Stamp stamp;
};
// Keep at most one verified copy during discovery. Every path is read and
// stamped independently. Only byte-identical records can share a checksum.
class FarmingStateReader
{
    FarmingStateFile last_;
    bool repeated_ = false;
public:
    bool repeated() const { return repeated_; }
    static constexpr std::string_view recovery_help = "Preserve the damaged record and restore a matching copy from backup.";
    FarmingStateFile const& read(std::filesystem::path const& path, uint64_t memory_limit,
        stream_state::Stamp const& stamp, std::string_view checksum_help = recovery_help)
    {
        check_farming_state_size(stamp.bytes, memory_limit);
        auto contents = stream_state::read_exact(path, stamp.bytes);
        auto corrupt = [&](char const* reason)
        { return std::runtime_error(std::string(reason) + " in saved farming record: " + file_io::path_text(path) + ". " + std::string(checksum_help)); };
        if (contents.size() < 65 || contents.back() != '\n') throw corrupt("invalid checksum");
        auto digest = contents.substr(contents.size() - 65, 64);
        contents.resize(contents.size() - 65);
        bool const repeated = digest == last_.digest && contents == last_.body;
        if (!repeated && digest != stream_state::digest(contents))
            throw corrupt("checksum mismatch");
        require(stream_state::stamp(path) == stamp, "saved farming record changed while loading: " + file_io::path_text(path));
        repeated_ = repeated;
        last_ = {std::move(contents), std::move(digest), stamp};
        return last_;
    }
    FarmingStateFile take() { return std::exchange(last_, {}); }
};
inline FarmingStateFile read_farming_state(std::filesystem::path const& path, uint64_t memory_limit,
    std::string_view checksum_help = FarmingStateReader::recovery_help)
{
    FarmingStateReader reader;
    reader.read(path, memory_limit, stream_state::stamp(path), checksum_help);
    return reader.take();
}
inline FarmingState parse_farming_state(std::string const& body, uint64_t memory_limit = profile_detail::parsing_memory_bytes,
    FarmingStateLoad mode = FarmingStateLoad::recovery)
{
    require(body.size() < memory_limit / 4, "saved farming state exceeds its parsing memory budget");
    std::istringstream in(body);
    std::string version, build, model;
    std::getline(in, version); in >> std::quoted(build);
    FarmingState state;
    if (version.starts_with(farming_format_schema_prefix))
    {
        const size_t start = farming_format_schema_prefix.size(), end = version.find(' ', start);
        require(end != std::string::npos && end > start && end - start <= 32, "invalid saved plot format");
        state.plot_format = version.substr(start, end - start);
        require(state.plot_format.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-") == std::string::npos,
            "invalid saved plot format");
        version.replace(0, end + 1, farming_schema_prefix);
    }
    if (mode != FarmingStateLoad::metadata_only && !state.supported_format())
        throw std::runtime_error(state.format_guidance() + " Inspect a saved plan or replot review with plan --metadata-only.");
    constexpr std::string_view checkpoint_suffix = "-checkpoint-roots";
    bool const checkpoints = version.ends_with(checkpoint_suffix);
    if (checkpoints) version.resize(version.size() - checkpoint_suffix.size());
    bool const standby = version.starts_with(farming_standby_schema_prefix);
    bool const collection_schema = version.starts_with(farming_collection_schema_prefix);
    constexpr std::string_view opaque_suffix = "-opaque";
    bool const opaque = (standby || collection_schema) ? version.ends_with(opaque_suffix) : version.starts_with(farming_storage_schema_prefix);
    if ((standby || collection_schema) && opaque) version.resize(version.size() - opaque_suffix.size());
    constexpr std::string_view consecutive_suffix = "-consecutive";
    bool const consecutive = standby ? version.ends_with(consecutive_suffix) : collection_schema;
    if (standby && consecutive) version.resize(version.size() - consecutive_suffix.size());
    if (standby || consecutive || opaque)
        version.replace(0, (standby ? farming_standby_schema_prefix : consecutive ? farming_collection_schema_prefix :
            farming_storage_schema_prefix).size(), "ordinary-group-farming-v");
    bool const opening = version == "ordinary-group-farming-v6-opening";
    require(version == "ordinary-group-farming-v3" || version == "ordinary-group-farming-v4" ||
        version == "ordinary-group-farming-v5" || version == "ordinary-group-farming-v6" || version == "ordinary-group-farming-v7" ||
        version == "ordinary-group-farming-v8" || version == "ordinary-group-farming-v9" || version == "ordinary-group-farming-v10" || opening,
        "unsupported saved farming plan version");
    state.version = version == "ordinary-group-farming-v3" ? 3 : version == "ordinary-group-farming-v4" ? 4 :
        version == "ordinary-group-farming-v5" ? 5 : version == "ordinary-group-farming-v6" || opening ? 6 :
        version == "ordinary-group-farming-v7" ? 7 : version == "ordinary-group-farming-v8" ? 8 :
        version == "ordinary-group-farming-v9" ? 9 : 10;
    require(!build.empty() && build.size() <= 128, "invalid saved farming producer build");
    require(state.plot_format.empty() || state.version >= 6, "unsupported farming policy for the saved plot format");
    require(!consecutive || state.version >= 6, "unsupported farming collection policy version");
    if (state.version < 6 && mode != FarmingStateLoad::metadata_only && build != GROW_IDENTITY)
        throw LegacyFarmingPlanBuildError(build);
    state.producer_build = std::move(build);
    in >> std::quoted(model);
    require(model == farming_sparse_model_identity || model == farming_state_model(state.version, opaque, consecutive, standby),
        "saved farming model differs from this build");
    if (state.version >= 6)
    {
        std::string keys; int radix = 0, digits = 0, exponent = 0;
        in >> std::quoted(keys);
        require(in && keys == farming_state_keys(state.version, consecutive), "saved farming key derivation differs from this build");
        in >> radix >> digits >> exponent;
        require(in && radix == std::numeric_limits<long double>::radix && digits == std::numeric_limits<long double>::digits &&
            exponent == std::numeric_limits<long double>::max_exponent,
            "saved farming numeric representation is unsupported by this build; values were not loaded");
    }
    in >> std::quoted(state.fingerprint) >> std::quoted(state.job_id) >> state.revision >> std::quoted(state.parent_digest)
        >> std::quoted(state.seed) >> std::quoted(state.seed_owner) >> std::quoted(state.farmer) >> std::quoted(state.pool)
        >> state.pool_public_key >> state.fixed_extent >> state.capacity >> state.headroom >> state.max_groups >> state.max_total_members;
    if (state.version == 4)
    {
        in >> state.capacity_fill >> std::quoted(state.profile_json);
        require(in && state.profile_json.size() <= farming_profile_metadata_bytes, "saved farming profile metadata exceeds its bound");
    }
    if (state.version >= 5)
    {
        bool metadata = false; in >> state.capacity_fill >> metadata;
        require(bool(in), "invalid saved farming profile metadata");
        if (metadata) state.profile_metadata = farming_profile_metadata_read(in, state.version);
    }
    in >> state.manifest_reserved_bytes;
    auto encoded = [](std::string const& value, size_t bytes)
    { return value.size() == bytes * 2 && value.find_first_not_of("0123456789abcdefABCDEF") == value.npos; };
    require(in && encoded(state.job_id, 32) && encoded(state.fingerprint, 32) && state.revision &&
        (state.revision == 1 ? state.parent_digest.empty() : encoded(state.parent_digest, 32)) &&
        encoded(state.seed, 32) && encoded(state.farmer, 48) && encoded(state.pool, state.pool_public_key ? 48 : 32) &&
        state.seed_owner.size() <= 128 && state.max_groups && state.max_total_members && (!state.capacity_fill || state.fixed_extent),
        "invalid saved farming identity or limits");
    state.config = farming_config_read(in, consecutive, standby);
    state.identity_k = state.config.k; state.identity_strength = state.config.strength;
    if (state.version >= 7)
    {
        unsigned k = 0, strength = 0;
        in >> k >> strength >> std::quoted(state.applied_update) >> state.policy_revision;
        require(in && pos2gpu::supported_plot_parameters(k, strength) &&
            (state.applied_update.empty() || encoded(state.applied_update, 32)) && state.capacity_fill &&
            state.policy_revision && state.policy_revision <= state.revision,
            "invalid saved farming policy identity");
        state.identity_k = uint8_t(k); state.identity_strength = uint8_t(strength);
    }
    if (state.version >= 8)
    {
        in >> std::quoted(state.control) >> state.request_floor >> state.update_reserved_bytes >> state.progress_reserved_bytes;
        require(in && farming_control_valid(state.control) && state.update_reserved_bytes <= state.manifest_reserved_bytes &&
            state.progress_reserved_bytes <= state.manifest_reserved_bytes - state.update_reserved_bytes,
            "invalid saved farming job control or metadata reservation");
    }
    uint64_t metadata_memory = 0;
    if (state.version >= 9)
    {
        size_t count = 0; in >> state.owner_reserved_bytes >> state.shared_scratch_possible >> state.conservative_storage_topology >> count;
        require(in && state.owner_reserved_bytes <= state.manifest_reserved_bytes -
            state.update_reserved_bytes - state.progress_reserved_bytes,
            "invalid saved farming owner metadata reservation");
        require(in && count <= 1 && count * (sizeof(std::pair<uint64_t, std::string>) + 64) < memory_limit / 4,
            "saved farming ancestry exceeds its work or memory bound");
        state.ancestors.reserve(count);
        for (size_t i = 0; i < count; ++i)
        {
            uint64_t revision = 0; std::string digest; in >> revision >> std::quoted(digest);
            require(in && revision && revision < state.revision && encoded(digest, 32) &&
                (!i || revision > state.ancestors.back().first), "invalid saved farming ancestry");
            metadata_memory = grow_add(metadata_memory, grow_add(sizeof(std::pair<uint64_t, std::string>), digest.capacity()));
            state.ancestors.emplace_back(revision, std::move(digest));
        }
        require(state.revision == 1 || (!state.ancestors.empty() && state.ancestors.back().first == state.revision - 1 &&
            state.ancestors.back().second == state.parent_digest), "saved farming ancestry omits its direct parent");
    }
    if (state.version >= 10)
    {
        auto& policy = state.scratch;
        size_t count = 0; in >> std::quoted(policy.destination_temp) >> policy.capacity >> count;
        require(in && (policy.destination_temp == "off" || policy.destination_temp == "on" ||
            policy.destination_temp == "ssd" || policy.destination_temp == "hdd") &&
            count <= uint64_t(in.rdbuf()->in_avail()) && count < memory_limit / sizeof(decltype(policy.directories)::value_type) &&
            (state.shared_scratch_possible || (!count && policy.destination_temp == "off")),
            "invalid saved farming scratch policy");
        for (size_t i = 0; i < count; ++i)
        {
            std::string path, identity; in >> std::quoted(path) >> std::quoted(identity);
            auto const native = file_io::native_path(path);
            require(in && native.is_absolute() && native.lexically_normal() == native && path.find('\0') == path.npos &&
                !identity.empty() && identity.size() <= 256, "invalid saved farming scratch directory");
            metadata_memory = grow_add(metadata_memory, 3 * sizeof(decltype(policy.directories)::value_type));
            require(metadata_memory < memory_limit / 4, "saved farming scratch directory list exceeds its memory budget");
            policy.directories.emplace_back(std::move(path), std::move(identity));
        }
    }
    if (state.profile_metadata) validate_reader_calibration_scope(*state.profile_metadata, state.config);
    auto& e = state.estimate;
    auto real = [&]
    {
        std::string value; in >> value; size_t used = 0;
        auto const result = std::stold(value, &used);
        require(used == value.size(), "invalid saved farming estimate"); return result;
    };
    in >> e.feasible >> e.index_bytes >> e.reader_memory_bytes >> e.planning_memory_bytes >> e.candidates_evaluated;
    e.cpu_utilization = real(); e.worker_utilization = real();
    in >> std::quoted(e.reason); e.response_bound_seconds = real(); e.dynamic_work_seconds_per_sp = real();
    e.cpu_work_seconds_per_sp = real(); e.io_work_seconds_per_sp = real();
    in >> e.max_eligible_families_per_resource;
    size_t count = 0; in >> count;
    require(in && count && count <= uint64_t(in.rdbuf()->in_avail()), "invalid saved farming destination count");
    uint64_t expanded = grow_add(metadata_memory,
        grow_add(sizeof(FarmingState), grow_add(body.size() * 4,
            farming_detail::product(count, 3 * (sizeof(FarmingDirectory) + sizeof(FarmingDrivePlan))))));
    if (state.profile_metadata) expanded = grow_add(expanded, farming_profile_metadata_memory(*state.profile_metadata));
    require(expanded < memory_limit, "saved farming state exceeds its parsing memory budget");
    FarmingDestination const defaults = state.version >= 5 || opaque ? farming_storage_read(in, {}, true, opaque) : FarmingDestination{};
    for (size_t lane = 0; lane < count; ++lane)
    {
        FarmingDirectory d;
        auto& p = d.layout; unsigned members, slots, bits, collection; uint64_t rank, lanes;
        in >> std::quoted(d.directory);
        if (checkpoints)
        {
            in >> std::quoted(d.checkpoint_directory);
            require(in && (d.checkpoint_directory.empty() ||
                file_io::is_absolute_path(file_io::native_path(d.checkpoint_directory))),
                "invalid saved farming checkpoint root");
        }
        in >> std::quoted(d.filesystem) >> d.capacity_bytes >> d.resource >>
            std::quoted(d.directory_identity) >> d.identity_resources >> d.identity_resource >> d.identity_epoch >> p.schedule >>
            p.total_members >> p.files >> p.families >> p.group_bytes >> members >> slots >> bits >> collection >> p.fixed_members >> rank >> lanes;
        if (opening)
        {
            unsigned first = 0; in >> first;
            require(in && state.fixed_extent && !state.capacity_fill && !state.config.group_members_override &&
                (!first || (!p.fixed_members && first < members && p.files > 1 &&
                 p.total_members >= first && p.total_members - first >= p.files - 1 &&
                 farming_detail::ceiling(p.total_members - first, p.files - 1) == members)), "invalid saved first migration group");
            // This format carries an opening column for every destination.
            if (p.fixed_members)
                require(members && members <= UINT16_MAX && p.files &&
                    farming_detail::ceiling(p.total_members, members) == p.files,
                    "invalid saved fixed migration cadence");
            p.opening_members = uint16_t(first);
        }
        farming_collection_layout_read(in, p, consecutive);
        if (state.version >= 5 || opaque) d.storage = farming_storage_read(in, defaults, false, opaque);
        else in >> d.storage.known_device >> d.storage.nonrotating >>
            d.storage.read_bytes_per_second >> d.storage.read_latency_seconds >> d.storage.read_concurrency >>
            d.storage.capacity_bytes >> d.storage.max_file_bytes >> d.storage.max_total_members >> d.storage.max_groups;
        require(in && !d.directory.empty() && members <= 65535 && slots && slots <= 256 &&
            bits <= 8 && collection <= 255 && d.resource < count && lanes && lanes <= count && rank < lanes &&
            !d.directory_identity.empty() && d.identity_resources && d.identity_resources <= count &&
            d.identity_resource < d.identity_resources && d.identity_epoch < state.revision &&
            ((p.files && p.total_members && p.families) || (!p.files && !p.total_members && !p.families)),
            "invalid saved farming layout");
        p.group_members = uint16_t(members); p.collection_slots = uint16_t(slots);
        p.collection_bits = uint8_t(bits); p.collection_base = uint8_t(collection); p.resource_rank = rank; p.resource_lanes = lanes;
        d.storage.resource = d.resource;
        if (state.version >= 4)
        {
            size_t files = 0, runs = 0; in >> d.sealed_files >> std::quoted(d.fill_stop) >> files >> runs;
            require(in && runs <= uint64_t(in.rdbuf()->in_avail()) &&
                (state.version >= 8 || files <= state.max_groups) && runs <= files &&
                bool(runs) == bool(files) &&
                d.sealed_files <= files && (state.capacity_fill || (!files && !d.sealed_files && d.fill_stop.empty())) &&
                (d.fill_stop.empty() || d.fill_stop == "capacity" || d.fill_stop == "farming-limit" ||
                 d.fill_stop == "group-limit" || d.fill_stop == "total-member-limit" || d.fill_stop == "metadata-capacity"),
                "invalid saved farming extents");
            uint64_t const extent_bytes = farming_detail::product(files, 3 * sizeof(uint16_t));
            require(extent_bytes <= memory_limit - expanded, "saved farming extents exceed their parsing memory budget");
            expanded = grow_add(expanded, extent_bytes);
            uint64_t total = 0;
            for (size_t run = 0; run < runs; ++run)
            {
                unsigned extent = 0; size_t length = 0; in >> extent >> length;
                require(in && extent && extent <= UINT16_MAX &&
                    (state.version >= 7 || !state.config.group_members_override || extent <= state.config.group_members_override) && length &&
                    length <= files - d.extents.size(),
                    "invalid saved farming member extent");
                for (size_t member = 0; member < length; ++member)
                {
                    auto const file = d.extents.size();
                    require(state.version >= 7 || file + 1 >= p.files || extent == p.file_members(file) ||
                        (!d.fill_stop.empty() && file + 1 == files && extent < p.file_members(file)),
                        "saved farming extent changed an initial assignment");
                    d.extents.push_back(uint16_t(extent)); farming_detail::add(total, extent);
                }
            }
            require(d.extents.size() == files && (state.version >= 8 || total <= state.max_total_members),
                "saved farming extents exceed their total member limit");
            require(!state.capacity_fill || (!d.fill_stop.empty() ? d.sealed_files == files : state.version >= 7 || files >= p.files),
                "saved farming extent omitted an initial assignment");
        }
        if (state.version >= 7)
        {
            size_t cohorts = 0;
            in >> d.layout_first >> d.policy_files >> cohorts;
            require(in && cohorts <= uint64_t(in.rdbuf()->in_avail()) && d.layout_first <= d.policy_files && d.policy_files <= d.extents.size() &&
                (cohorts != 0 || d.layout_first == 0) &&
                (state.version >= 9 || !d.fill_stop.empty() || farming_layout_files(d) <= d.extents.size()),
                "invalid saved farming cohort boundaries");
            auto const bytes = farming_detail::product(cohorts, 3 * sizeof(FarmingCohort));
            require(bytes < memory_limit - expanded, "saved farming cohorts exceed their parsing memory budget");
            expanded = grow_add(expanded, bytes);
            for (size_t i = 0; i < cohorts; ++i)
            {
                FarmingCohort cohort;
                in >> cohort.first_file >> cohort.identity_resources >> cohort.identity_resource >> cohort.identity_epoch;
                cohort.config = farming_config_read(in, consecutive, standby);
                auto& p = cohort.layout;
                in >> p.schedule >> p.total_members >> p.files >> p.families >> p.group_bytes >> members >> slots >> bits >> collection
                    >> p.fixed_members >> rank >> lanes;
                farming_collection_layout_read(in, p, consecutive);
                require(in && members <= UINT16_MAX && slots && slots <= 256 && bits <= 8 && collection <= 255 && lanes && lanes <= count && rank < lanes &&
                    cohort.identity_resources && cohort.identity_resources <= count && cohort.identity_resource < cohort.identity_resources &&
                    cohort.identity_epoch < state.revision && cohort.first_file <= d.layout_first &&
                    (!i ? cohort.first_file == 0 : cohort.first_file >= d.cohorts.back().first_file),
                    "invalid saved farming cohort identity");
                p.group_members = uint16_t(members); p.collection_slots = uint16_t(slots); p.collection_bits = uint8_t(bits);
                p.collection_base = uint8_t(collection); p.resource_rank = rank; p.resource_lanes = lanes;
                farming_detail::validate(cohort.config, {});
                d.cohorts.push_back(std::move(cohort));
            }
            if (state.version < 9)
                for (uint64_t file = d.policy_files; file < d.extents.size(); ++file)
                    require(!state.config.group_members_override || d.extents[size_t(file)] <= state.config.group_members_override,
                        "future farming extent exceeds its revised group limit");
        }
        if (state.version >= 8)
        {
            in >> std::quoted(d.control);
            require(in && farming_control_valid(d.control), "invalid saved farming destination control");
        }
        if (state.version >= 9)
        {
            bool config = false; in >> std::quoted(d.membership) >> d.detached_at >> d.detached_source_revision
                >> std::quoted(d.detached_source_digest) >> d.detached_acknowledged >> d.detached_reclaimed >> config;
            require(in && (d.membership == "member" ? !d.detached_at && !d.detached_source_revision &&
                d.detached_source_digest.empty() && !d.detached_acknowledged && !d.detached_reclaimed :
                d.membership == "detached" && d.detached_at && d.detached_at <= state.revision &&
                d.detached_source_revision && d.detached_source_revision < d.detached_at && encoded(d.detached_source_digest, 32)) && config,
                "invalid saved farming membership or allocation configuration");
            require(!d.detached_reclaimed || d.detached_acknowledged, "saved farming reclamation lacks its retirement acknowledgement");
            require(!farming_member(d) || !d.fill_stop.empty() || farming_layout_files(d) <= d.extents.size(),
                "saved farming extent omitted an initial assignment");
            d.grant_config = farming_config_read(in, consecutive, standby); farming_detail::validate(*d.grant_config, {});
            size_t files = 0, runs = 0; in >> files >> runs;
            require(in && runs <= uint64_t(in.rdbuf()->in_avail()) && files >= d.extents.size() && runs <= files &&
                bool(files) == bool(runs), "invalid saved farming allocation grants");
            auto const bytes = farming_detail::product(files, 3 * sizeof(uint16_t));
            require(bytes <= memory_limit - expanded, "saved farming grants exceed their parsing memory budget");
            expanded = grow_add(expanded, bytes);
            for (size_t run = 0; run < runs; ++run)
            {
                unsigned extent = 0; size_t length = 0; in >> extent >> length;
                require(in && extent && extent <= UINT16_MAX && length && length <= files - d.grant_extents.size(),
                    "invalid saved farming member grant");
                d.grant_extents.insert(d.grant_extents.end(), length, uint16_t(extent));
            }
            require(d.grant_extents.size() == files, "incomplete saved farming allocation grants");
            for (size_t file = 0; file < d.grant_extents.size(); ++file)
            {
                if (file < d.extents.size()) require(d.extents[file] <= d.grant_extents[file],
                    "saved farming extent exceeds its independent allocation grant");
                require(file < d.policy_files || !d.grant_config->group_members_override ||
                    d.grant_extents[file] <= d.grant_config->group_members_override,
                    "future farming allocation exceeds its group limit");
            }
        }
        if (consecutive && (p.files || d.extents.size() > d.layout_first || d.grant_extents.size() > d.layout_first)) {
            auto const& config = d.grant_config ? *d.grant_config : state.config;
            require(p.consecutive_collections == (config.collection_order == FarmingCollectionOrder::consecutive),
                "saved farming layout differs from its collection order");
        }
        if (consecutive)
            for (auto const& cohort : d.cohorts)
                require(cohort.layout.consecutive_collections == (cohort.config.collection_order == FarmingCollectionOrder::consecutive),
                    "saved farming cohort differs from its collection order");
        state.estimate.destinations.push_back(p);
        state.directories.push_back(std::move(d));
    }
    require(!opening || std::any_of(state.directories.begin(), state.directories.end(), [](auto const& d) { return d.layout.opening_members; }),
        "saved first-group layout omitted its first assignment");
    require(opaque == farming_opaque_storage(state), "saved farming storage schema differs from its directory profiles");
    require(checkpoints == farming_checkpoint_roots(state), "saved farming schema differs from its checkpoint bindings");
    require(consecutive == farming_consecutive_collections(state), "saved farming schema differs from its collection schedules");
    require(model == farming_state_model(state), "saved farming model differs from its reader");
    require(standby == farming_standby_policy(state), "saved farming schema differs from its standby policy");
    in >> std::ws; require(in.eof(), "unexpected saved farming plan data");
    return state;
}
inline FarmingState load_farming_state(std::filesystem::path const& path, uint64_t memory_limit,
    FarmingStateLoad mode = FarmingStateLoad::recovery)
{
    auto const file = read_farming_state(path, memory_limit);
    auto state = parse_farming_state(file.body, memory_limit, mode);
    require(stream_state::stamp(path) == file.stamp, "farming plan changed while loading");
    return state;
}
// A plan is replicated across the farm. During one pass keep just the
// previous decoded plan. Never reuse a path's stamp or allocated block count.
class FarmingPlanReader
{
    FarmingStateReader files_;
    std::unique_ptr<FarmingState> previous_;
    uint64_t memory_;
public:
    explicit FarmingPlanReader(uint64_t memory) : memory_(memory) {}
    FarmingState const& read(std::filesystem::path const& path, stream_state::Stamp const& stamp)
    {
        auto const& file = files_.read(path, memory_, stamp);
        if (!previous_ || !files_.repeated())
        {
            previous_.reset();
            previous_ = std::make_unique<FarmingState>(parse_farming_state(file.body, memory_));
        }
        require(stream_state::stamp(path) == stamp, "farming plan changed while loading");
        return *previous_;
    }
    FarmingState const& read(std::filesystem::path const& path)
    { return read(path, stream_state::stamp(path)); }
};
} // namespace group_grow
