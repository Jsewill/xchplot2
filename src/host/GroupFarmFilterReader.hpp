#pragma once
#include "host/GroupFarmAdapters.hpp"
#include "host/GroupFarmSignage.hpp"
#include "host/GroupFarmFilterSchedule.hpp"
#include <condition_variable>

namespace group_grow::farm
{
namespace filter_reader_detail
{
using Clock = std::chrono::steady_clock;
using adapter_detail::Json;
using inventory_detail::require;
inline FarmingHash hash(Json const& field)
{
    auto const bytes = group_tools::hex(profile_detail::hex_string(field, 32));
    FarmingHash result{}; std::copy(bytes.begin(), bytes.end(), result.begin()); return result;
}
struct Catalog
{
    adapter_detail::ServiceConnection peer;
    std::string reader;
    long double generation = 0;
    uint64_t files = 0;
    std::vector<FarmingFilterPlot> plots;
};
struct Snapshot
{
    FarmingFilterAnchor anchor;
    std::shared_ptr<Catalog const> catalog;
    std::shared_ptr<FarmingFilterVolumes const> volumes;
    Clock::time_point expires{};
    std::vector<std::pair<std::filesystem::path, stream_state::Stamp>> bindings;
};
inline void check_bindings(Snapshot const& snapshot)
{
    for (auto const& [path, stamp] : snapshot.bindings)
        require(stream_state::stamp(path) == stamp, "selected Chia configuration or executable changed");
}
inline uint64_t path_memory(std::filesystem::path const& path)
{
    // Some implementations retain a native spelling, component objects and
    // their strings. Allow for growth of each underlying allocation.
    using Path = std::filesystem::path;
    using namespace resource_detail;
    return multiply(4, add(multiply(path.native().capacity() + 1, sizeof(Path::value_type)),
        multiply(size_t(std::distance(path.begin(), path.end())) + 1, sizeof(Path))));
}
inline std::shared_ptr<Catalog const> refresh_catalog(adapter_detail::Session& session, HarvesterAdapterOptions const& options,
    std::shared_ptr<Catalog const> const& cached)
{
    using namespace adapter_detail;
    using inventory_detail::required_field;
    ServiceConnection peer;
    if (cached && cached->reader == session.reader_identity()) peer = cached->peer;
    else
    {
        auto const harvester = service_connections(session, AdapterOperation::harvester_connections);
        auto const farmer = service_connections(session, AdapterOperation::farmer_connections);
        peer = bound_service_pair(options, harvester, farmer, 2, 3, "harvester", true).second;
    }
    auto receiver = [&] {
        auto summary = session.rpc(AdapterOperation::farmer_harvesters_summary);
        auto const& row = selected_harvester_receiver(session, summary, peer);
        return std::pair{completed_receiver_sync(row, true, "harvester synchronization is incomplete"), inventory_detail::integer(row, "plots")};
    };
    auto const [generation, files] = receiver();
    if (cached && cached->reader == session.reader_identity() && cached->peer == peer && cached->generation == generation && cached->files == files)
        return cached;
    auto result = std::make_shared<Catalog>(); result->reader = session.reader_identity();
    result->peer = peer; result->generation = generation; result->files = files;
    // V2 has null compression_level even when size contains k. The RPC reads the
    // selected farmer receiver's completed view, including an empty V2 catalog.
    // Limit the retained total before requesting the remaining pages.
    uint32_t const page_size = uint32_t(std::clamp<uint64_t>(options.limits.max_output_bytes / 4096, 1, 1024));
    auto finish = [&] {
        require(receiver() == std::pair{generation, files}, "harvester catalog refreshed during observation");
        return result;
    };
    uint64_t total = 0, path_bytes = 0, pages = files ? 1 : 0;
    std::string previous_name;
    auto const retained_limit = options.limits.memory_bytes / 6 - options.limits.memory_bytes / 64; // Leave room for verified volume bindings.
    for (uint32_t page = 0; page < pages; ++page)
    {
        auto response = session.rpc(AdapterOperation::farmer_filter_plots, page, peer.node, page_size);
        auto const count = inventory_detail::integer(response, "total_count");
        require(count <= files && (!page || count == total) &&
            hex_string(required_field(response, "node_id"), 32) == peer.node && inventory_detail::integer(response, "page") == page,
            "farmer plot page exceeds its grant or changed receiver");
        if (!page)
        {
            // Remember that this completed generation exceeds the grant. Its
            // count alone cannot establish eligibility; do not page it again.
            if (count > options.limits.max_files || count > UINT32_MAX || count > retained_limit / sizeof(FarmingFilterPlot)) return finish();
            result->plots.reserve(size_t(count));
        }
        total = count; pages = std::max<uint64_t>(1, (total + page_size - 1) / page_size);
        require(inventory_detail::integer(response, "page_count") == pages && page < pages, "inconsistent farmer plot page count");
        auto const& plots = required_field(response, "plots");
        require(plots.kind == Json::array && plots.items.size() == std::min<uint64_t>(page_size, total - uint64_t(page) * page_size),
            "incomplete farmer plot page");
        for (auto const& row : plots.items)
        {
            session.running(); auto const& filename = required_field(row, "filename"); auto const& text = profile_detail::text(filename);
            inventory_detail::bounded_text(text); auto path = file_io::native_path(text);
            require(file_io::is_absolute_path(path) && path.lexically_normal().native() == path.native() && previous_name < text,
                "harvester returned a duplicate, out-of-order or non-normalized plot filename");
            previous_name = text;
            auto const metadata = profile_detail::native_v2_metadata(row);
            path_bytes = resource_detail::add(path_bytes, path_memory(path));
            if (path_bytes > retained_limit - count * sizeof(FarmingFilterPlot))
            { std::vector<FarmingFilterPlot>{}.swap(result->plots); return finish(); }
            result->plots.push_back({std::move(path), hash(required_field(row, "group_plot_id")), metadata.strength, metadata.collection,
                inventory_detail::integer(row, "file_size"), inventory_detail::integer(row, "time_modified"), metadata.k, metadata.members});
        }
    }
    return finish();
}
inline std::optional<FarmingSlotChallenges> slot_challenges(adapter_detail::Session& session,
    FarmingFilterAnchor const& a, FarmingHash const& slot)
{
    using inventory_detail::required_field;
    // In later windows the node already supplied n-1. During the first
    // window it supplied n-2, so ask for the boundary of this exact slot.
    if (a.index >= a.window_size) return FarmingSlotChallenges{a.challenge, slot};
    try
    {
        auto const recent = session.rpc(AdapterOperation::full_node_recent_slot, 0, group_tools::hex(slot));
        if (inventory_detail::boolean(recent, "reverted") || inventory_detail::integer(recent, "signage_point_index") != 0 ||
            hash(required_field(recent, "filter_challenge")) != a.challenge) return {};
        auto const& chain = required_field(required_field(recent, "eos"), "challenge_chain");
        auto const& vdf = required_field(chain, "challenge_chain_end_of_slot_vdf");
        return FarmingSlotChallenges{hash(required_field(vdf, "challenge")), slot};
    }
    catch (std::runtime_error const&)
    {
        session.unchanged(); // Cancellation, timeout and changed bindings still invalidate the observation.
        return {};
    }
}
inline Snapshot read(HarvesterAdapterOptions const& options, FarmingSignagePoint const& point,
    std::shared_ptr<Catalog const>& cached, std::shared_ptr<FarmingFilterVolumes const> const& previous = {},
    bool cached_only = false, FarmingFilterScope const* scope = nullptr)
{
    using namespace std::chrono;
    using namespace adapter_detail;
    using inventory_detail::required_field;
    Snapshot result;
    auto bind = [&](std::filesystem::path const& path) { result.bindings.emplace_back(path, stream_state::stamp(path)); };
    bind(options.executable); bind(options.root / "config/config.yaml");
    for (auto const& [name, binding] : options.services)
        if (binding.root != options.root) bind(binding.root / "config/config.yaml");
    Session session(options);
    try { result.catalog = refresh_catalog(session, options, cached); }
    catch (...) { cached.reset(); throw; }
    check_bindings(result); cached = result.catalog;
    if (cached->plots.empty()) return result;
    if (options.services.contains("full_node"))
    {
        auto const farmer = service_connections(session, AdapterOperation::farmer_connections);
        auto const node = service_connections(session, AdapterOperation::full_node_connections);
        (void)bound_service_pair(options, farmer, node, 3, 1, "full_node");
    }
    FarmingFilterAnchor& a = result.anchor;
    LiveNetworkProjection schedule;
    uint64_t slot_blocks = 0;
    {
        auto response = session.rpc(AdapterOperation::full_node_constants);
        auto const& constants = required_field(response, "constants");
        read_v2_constants(constants, schedule);
        auto get = [&](char const* key) { return inventory_detail::integer(constants, key); };
        auto const total = get("NUM_SPS_SUB_SLOT"), window = get("FILTER_WINDOW_SIZE"), target = get("SUB_SLOT_TIME_TARGET");
        auto const cap = get("MAX_EFFECTIVE_PLOT_FILTER_BITS"); slot_blocks = get("MAX_SUB_SLOT_BLOCKS");
        require(total == point.total && point.index && point.index < total && total <= UINT8_MAX && window > 1 && window <= total &&
            target && target <= UINT16_MAX && cap <= 32 && slot_blocks && slot_blocks <= UINT32_MAX,
            "unsupported live signage-point filter constants");
        a.index = point.index; a.total = point.total; a.window_size = uint32_t(window); a.at = point.at;
        a.period = duration_cast<nanoseconds>(seconds(target)) / int64_t(total);
        a.k = uint8_t(schedule.plot_size); a.min_strength = uint8_t(schedule.min_strength); a.max_effective_bits = uint8_t(cap);
    }
    FarmingHash slot{};
    std::string infusion;
    {
        auto const farmer = session.rpc(AdapterOperation::farmer_signage, 0, point.sp_hash);
        auto const& sp = required_field(farmer, "signage_point");
        require(inventory_detail::integer(sp, "signage_point_index") == point.index &&
            hex_string(required_field(sp, "challenge_chain_sp"), 32) == point.sp_hash &&
            hex_string(required_field(sp, "reward_chain_sp"), 32) == point.reward_chain_sp, "farmer signage point differs from its log anchor");
        slot = hash(required_field(sp, "challenge_hash"));
    }
    {
        auto recent = session.rpc(AdapterOperation::full_node_recent_signage, 0, point.sp_hash);
        auto const& sp = required_field(recent, "signage_point");
        require(!inventory_detail::boolean(recent, "reverted") && inventory_detail::integer(recent, "signage_point_index") == a.index &&
            hash(required_field(required_field(sp, "cc_vdf"), "challenge")) == slot,
            "full node and farmer disagree on the signage point or sub-slot");
        infusion = hex_string(required_field(required_field(sp, "rc_vdf"), "challenge"), 32);
        a.challenge = hash(required_field(recent, "filter_challenge"));
        auto const received = service_time(recent, "time_received", true);
        auto const now = Clock::now();
        auto const age = duration<long double>(system_clock::now().time_since_epoch()).count() - received;
        require(age >= 0 && age <= duration<long double>(a.period * 2).count() && point.at <= now && now - point.at <= a.period * 2,
            "stale signage-point observation");
        a.at = std::min(point.at, now - duration_cast<Clock::duration>(duration<long double>(age)));
    }
    {
        auto const response = session.rpc(AdapterOperation::full_node_state);
        auto const& peak = synced_peak(response, "full node is not synced");
        auto const height = inventory_detail::integer(peak, "height");
        auto contains_point = [&](Json const& block) {
            if (hex_string(required_field(block, "reward_infusion_new_challenge"), 32) == infusion) return true;
            auto const& slots = required_field(block, "finished_challenge_slot_hashes");
            require(slots.kind == Json::array || slots.kind == Json::null, "invalid finished sub-slots in block record");
            return std::any_of(slots.items.begin(), slots.items.end(), [&](auto const& item) { return hash(item) == slot; });
        };
        auto const last_tx = transaction_height(peak, height); auto lower_tx = last_tx;
        if (!contains_point(peak))
        {
            // The node's recent-point cache can include older sub-slots.
            // Bind the point to this peak or its actual parent before
            // using the current height to project the next filter.
            require(height, "no predecessor for the signage-point chain anchor");
            auto previous = session.rpc(AdapterOperation::full_node_block_record, uint32_t(height - 1));
            auto const& block = required_field(previous, "block_record");
            require(inventory_detail::integer(block, "height") == height - 1 &&
                hex_string(required_field(block, "header_hash"), 32) == hex_string(required_field(peak, "prev_hash"), 32) &&
                contains_point(block), "signage point does not identify the current sub-slot or a recent reward infusion");
            lower_tx = transaction_height(block, height - 1);
        }
        // The farmer's public signage point omits pre-SP transaction height.
        // Omit estimates near activation and filter reductions, including room
        // for the previous and following sub-slots at the consensus block cap.
        auto const margin = 2 * slot_blocks;
        require(lower_tx <= last_tx && lower_tx >= margin && lower_tx - margin >= schedule.hard_fork2_height &&
            height + margin <= UINT32_MAX, "ambiguous signage-point transaction height");
        a.base_bits = base_plot_filter_bits(schedule, last_tx);
        require(base_plot_filter_bits(schedule, lower_tx - margin) == a.base_bits && base_plot_filter_bits(schedule, height + margin) == a.base_bits &&
            schedule.max_strength >= a.base_bits + a.min_strength, "plot filter schedule is changing at this point");
        a.max_strength = uint8_t(schedule.max_strength - a.base_bits);
        // Do not project across a possible filter change in either following
        // sub-slot. Keep the shorter observation if that margin is uncertain.
        auto const horizon = height + 3 * slot_blocks;
        if (a.total % a.window_size == 0 && horizon <= UINT32_MAX && base_plot_filter_bits(schedule, horizon) == a.base_bits)
            a.slots = slot_challenges(session, a, slot);
    }
    session.unchanged(); check_bindings(result);
    auto check = [&] { session.running(); };
    auto const space = FarmingFilterVolumes::reader_namespace(options.root);
    result.volumes = FarmingFilterVolumes::capture(cached, cached->plots, space, options.limits.memory_bytes / 64,
        check, cached_only, previous, scope, &a);
    result.expires = a.at + a.period * (std::min(a.total, (a.index / a.window_size + 1) * a.window_size) - a.index);
    require(Clock::now() < result.expires, "confirmed signage window expired during observation");
    return result;
}
} // namespace filter_reader_detail

// One bounded background snapshot per observed filter window. The caller
// charges the entire grant while this reader is alive. Log monitoring and
// ongoing lookup protection continue independently of authenticated RPC.
class FarmingFilterReader
{
    using Clock = std::chrono::steady_clock;
    using Snapshot = filter_reader_detail::Snapshot;
    HarvesterAdapterOptions options_;
    mutable std::mutex mutex_;
    std::condition_variable_any wake_;
    std::optional<FarmingSignagePoint> latest_, request_;
    std::optional<Snapshot> snapshot_;
    Clock::time_point retry_after_{};
    uint64_t generation_ = 0;
    uint32_t window_ = 0;
    bool requested_ = false, refreshing_ = false;
    std::shared_ptr<filter_reader_detail::Catalog const> cached_;
    std::shared_ptr<FarmingFilterVolumes const> volumes_;
    std::shared_ptr<FarmingFilterScope const> scope_;
    bool cached_only_ = false;
    std::jthread worker_; // joins before inputs and synchronization objects are released
    explicit FarmingFilterReader(HarvesterAdapterOptions options) : options_(std::move(options)) {}
    void clear_locked()
    { ++generation_; latest_.reset(); request_.reset(); snapshot_.reset(); requested_ = false; }
    void run(std::stop_token stop)
    {
        for (;;)
        {
            std::unique_lock lock(mutex_);
            if (!wake_.wait(lock, stop, [&] { return request_.has_value(); })) return;
            lock.unlock(); refresh_pending(stop);
        }
    }
public:
    static std::unique_ptr<FarmingFilterReader> start(HarvesterAdapterOptions options, uint64_t grant, bool background = true,
        std::shared_ptr<FarmingFilterScope const> scope = {}) try
    {
        if (options.kind != HarvesterAdapterKind::chia || !options.root.is_absolute() || !options.executable.is_absolute()) return {};
        options.services.erase("solver"); // This read-only observation only uses the harvester, farmer and full node.
        options.retirement = nullptr; options.revalidation = nullptr;
        auto local = [&](std::string const& host, std::string const& rpc) {
            return (host.empty() || host == profile_detail::host_name()) &&
                (rpc.empty() || rpc == "localhost" || !adapter_detail::loopback_peer(rpc).empty());
        };
        if (!local(options.host, options.rpc_host)) return {};
        using filter_reader_detail::path_memory;
        using namespace resource_detail;
        uint64_t paths = add(path_memory(options.root), path_memory(options.executable));
        for (auto const* s : {&options.host, &options.rpc_host, &options.harvester, &options.solver}) paths = add(paths, s->capacity());
        for (auto const& [name, binding] : options.services)
        {
            if ((name != "harvester" && name != "farmer" && name != "full_node") || !local(binding.host, binding.rpc_host)) return {};
            paths = add(paths, add(path_memory(binding.root), name.capacity()));
            for (auto const* s : {&binding.host, &binding.rpc_host, &binding.node_id, &binding.farmer_node_id}) paths = add(paths, s->capacity());
        }
        // The idle reader holds one catalog (at most one eighth of the grant)
        // plus options, bindings and the latest point. Active refresh may
        // overlap two catalogs and one bounded adapter Session.
        uint64_t const fixed = add(add(65536, multiply(4, paths)), scope ? scope->memory_bytes() : 0);
        uint64_t const thread_bytes = background ? 8 << 20 : 0;
        if (fixed > grant / 4 || grant - fixed <= thread_bytes) return {};
        auto const available = grant - fixed - thread_bytes;
        auto& limits = options.limits;
        limits.memory_bytes = std::min(limits.memory_bytes, available - available / 4);
        if (limits.memory_bytes < (32 << 20)) return {};
        limits.max_output_bytes = std::min(limits.max_output_bytes, limits.memory_bytes / 64);
        limits.max_files = std::min(limits.max_files, limits.memory_bytes / (6 * sizeof(FarmingFilterPlot)));
        if (!limits.max_files || !limits.max_output_bytes) return {};
        if (!background) limits.timeout_ms = std::min<uint64_t>(limits.timeout_ms, 5000);
        inventory_detail::validate_limits(limits);
        options.background_health = true;
        auto result = std::unique_ptr<FarmingFilterReader>(new FarmingFilterReader(std::move(options)));
        result->cached_only_ = !background;
        result->scope_ = std::move(scope);
        if (background) result->worker_ = std::jthread([reader = result.get()](std::stop_token stop) { reader->run(stop); });
        return result;
    }
    catch (std::exception const&) { return {}; }
    // External health supervision calls this on its single admitted lane.
    // No pending point means no work or waiting. A changed generation cancels
    // in-flight bounded RPC before a replacement point can publish a catalog.
    void refresh_pending(std::stop_token stop, std::function<void()> const& poll = {})
    {
        std::unique_lock lock(mutex_);
        if (!request_ || refreshing_ || stop.stop_requested()) return;
        refreshing_ = true; auto const generation = generation_; auto point = std::move(*request_); request_.reset();
        auto cache = cached_; auto volumes = volumes_; lock.unlock();
        std::optional<Snapshot> confirmed;
        try
        {
            auto options = options_;
            options.limits.cancelled = [&, cancelled = options.limits.cancelled] {
                if (stop.stop_requested() || (cancelled && cancelled())) return true;
                if (poll) poll();
                std::lock_guard guard(mutex_); return generation != generation_;
            };
            confirmed = filter_reader_detail::read(options, point, cache, volumes, cached_only_, scope_.get());
        }
        catch (std::exception const&) {} // An unknown forecast conveys no spare capacity.
        lock.lock(); refreshing_ = false;
        if (generation != generation_ || !latest_ || stop.stop_requested()) return;
        cached_ = std::move(cache);
        if (confirmed) volumes_ = confirmed->volumes;
        if (!confirmed || !confirmed->anchor.window_size)
        {
            if (!window_ || (cached_ && cached_->plots.empty())) requested_ = false;
            if (cached_ && cached_->plots.empty()) retry_after_ = Clock::now() + std::chrono::minutes(1);
            return;
        }
        auto& a = confirmed->anchor; window_ = a.window_size;
        if (latest_->total != a.total || latest_->index < a.index || latest_->index / window_ != a.index / window_)
        { requested_ = false; return; }
        if (latest_->index != a.index) { a.index = latest_->index; a.at = latest_->at; }
        snapshot_ = std::move(confirmed);
    }
    void invalidate()
    { std::lock_guard lock(mutex_); clear_locked(); }
    void observe(FarmingSignagePoint const& point)
    {
        auto const now = Clock::now(); std::lock_guard lock(mutex_);
        if (point.at > now || now - point.at > std::chrono::seconds(30) || !point.index || point.index >= point.total || point.total > UINT8_MAX)
        { clear_locked(); return; }
        if (latest_ && (point.total != latest_->total || point.at <= latest_->at || point.index != latest_->index + 1))
        {
            bool const duplicate = point.total == latest_->total && point.index == latest_->index;
            clear_locked(); if (duplicate) return;
        }
        if (latest_ && window_ && latest_->index / window_ != point.index / window_) clear_locked();
        latest_ = point;
        if (snapshot_)
        {
            auto& a = snapshot_->anchor;
            if (point.at - a.at > a.period * 2 || now >= snapshot_->expires) { clear_locked(); return; }
            a.index = point.index; a.at = point.at; return;
        }
        if (!requested_ && now >= retry_after_)
        {
            // Reserve discovery work before releasing the mutex. This also
            // limits retries on log rotation, discontinuities and failed RPCs.
            retry_after_ = now + std::chrono::seconds(30);
            request_ = point; requested_ = true; wake_.notify_one();
        }
    }
    template<class Visit> bool visit(Visit&& visit, Clock::time_point now = Clock::now())
    {
        std::lock_guard lock(mutex_);
        if (!snapshot_ || now < snapshot_->anchor.at || now >= snapshot_->expires ||
            now - snapshot_->anchor.at > snapshot_->anchor.period * 2) return false;
        if (snapshot_->volumes && snapshot_->volumes->mounts_changed()) { clear_locked(); return false; }
        try { filter_reader_detail::check_bindings(*snapshot_); }
        catch (std::exception const&) { clear_locked(); return false; }
        auto const plots = std::span<FarmingFilterPlot const>(snapshot_->catalog->plots);
        if constexpr (std::is_invocable_v<Visit, FarmingFilterAnchor const&, decltype(plots), decltype(volumes_) const&>)
            visit(snapshot_->anchor, plots, snapshot_->volumes);
        else visit(snapshot_->anchor, plots);
        return true;
    }
};
} // namespace group_grow::farm
