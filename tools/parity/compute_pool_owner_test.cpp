// Like grow-merge-test, exercise the actual controller producer in this TU.
#include "host/GroupPlotter.cpp"
#include "host/GroupDashboardFeed.hpp"
#include "compute_pool_fixture.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeThreads.hpp"
#include "../xchplot2/compute_broker_dashboard.hpp"
#ifdef _WIN32
#include <process.h>
#endif

using namespace group_grow;
using group_tools::require;
namespace fs = std::filesystem;
std::vector<uint64_t> worker_original_reference(uint8_t, uint8_t, std::array<uint8_t, 32> const&);

namespace
{
struct RunningBroker
{
    pool::BrokerServer server;
    std::atomic<bool> stop{false};
    std::thread thread;
    explicit RunningBroker(pool::BrokerOptions options)
        : server(std::move(options)), thread([this] { server.serve(stop); }) {}
    ~RunningBroker() { stop.store(true); thread.join(); }
};
struct Directory
{
    fs::path path;
    Directory()
    {
        // External input needs real disk scratch. CTest runs in its build
        // directory, matching the existing construction fixtures.
#ifdef _WIN32
        for (unsigned attempt = 0; attempt < 32; ++attempt)
        {
            path = fs::current_path() / ("grow-pool-owner-" + pool::random_token());
            if (!file_io::make_directory(path)) return;
            require(errno == EEXIST, "cannot create private owner test scratch");
        }
        throw std::runtime_error("cannot create unique owner test scratch");
#else
        std::string name = (fs::current_path() / "grow-pool-owner-XXXXXX").string();
        require(::mkdtemp(name.data()), "cannot create owner test scratch"); path = name;
#endif
    }
    ~Directory() { std::error_code error; fs::remove_all(path, error); }
};
std::vector<uint8_t> contents(fs::path const& path)
{ auto in = group_tools::input(path.string()); return {std::istreambuf_iterator<char>(in), {}}; }

// Queue one real successor after source preparation. The standalone timing
// run uses the normal speculative probe. The publication test requests a
// complete comparison over the real connection with a known busy-owner cost.
struct PrefetchEncoder final : RemoteEncoder
{
    std::shared_ptr<PoolRemoteEncoder> remote;
    std::function<std::future<void>()> prefetch;
    std::future<void> pending;
    bool queued = false;
    uint64_t local_queue_ns;
    PrefetchEncoder(std::shared_ptr<PoolRemoteEncoder> provider, std::function<std::future<void>()> start,
        uint64_t queue_ns)
        : remote(std::move(provider)), prefetch(std::move(start)), local_queue_ns(queue_ns) {}
    ~PrefetchEncoder() { if (pending.valid()) pending.wait(); }
    std::optional<RemoteEncodedWindow> encode(uint8_t k, std::span<ChunkInput const> chunks, bool summaries) override
    {
        auto result = remote->encode(k, chunks, summaries);
        if (!result && !queued && !chunks.empty() && !chunks.front().contributions.empty())
        { pending = prefetch(); queued = true; }
        return result;
    }
    void observe_local(uint8_t k, std::span<ChunkInput const> chunks,
        std::span<uint64_t const> sizes, std::span<EncodedBlock const> blocks, uint64_t elapsed) override
    {
        if (local_queue_ns)
            remote->compare_local(k, chunks, sizes, blocks, std::max(elapsed, local_queue_ns), local_queue_ns);
        else remote->observe_local(k, chunks, sizes, blocks, elapsed);
    }
    void join() { if (pending.valid()) pending.get(); }
};

void optional_successor_failures()
{
    using grow_controller_test::receive_optional_successor;
    auto const rejected = [](auto error, std::string_view expected)
    {
        std::string_view failure;
        auto const received = receive_optional_successor([&]() -> size_t { throw error; }, &failure);
        require(!received && failure == expected, "optional receive lost its failure category or accepted a partial result");
    };
    rejected(WorkerTaskTimeout("expired"), "deadline_expired");
    rejected(WorkerAdmissionRejected("admission"), "admission_rejected");
    rejected(WorkerTaskDeclined{}, "declined");
    rejected(WorkerPublicationChanged{}, "publication_changed");
    rejected(WorkerGenerationFailed("generation"), "generation_failed");
    rejected(WorkerResourcesUnavailable("no worker"), "resources_unavailable");
    rejected(pool::UnsupportedResources("resources"), "unsupported_resources");
    rejected(pool::TransientTransport("link"), "transport");
    rejected(pool::StaleLease("lease"), "stale_lease");
    std::string_view failure;
    require(receive_optional_successor([] { return 3; }, &failure) == 3 && failure.empty(),
        "optional receive changed a completed result");
    require(!receive_optional_successor([]() -> size_t { throw WorkerTaskDeclined(); }),
        "optional receive without diagnostics lost its ordinary fallback");
    bool interrupted = false;
    try { receive_optional_successor([]() -> size_t { throw ConstructionInterrupted{}; }, &failure); }
    catch (ConstructionInterrupted const&) { interrupted = true; }
    require(interrupted && failure.empty(), "optional receive converted owner interruption into a worker failure");
}

void failed_successor_publication(grow_controller_test::Arguments args, fs::path const& root,
    WorkerService& original, WorkerConfig replacement)
{
    using namespace grow_controller_test;
    // Withdraw the original worker if the next signed grant arrives before
    // publication. Later foreground work must use the still-admitted worker.
    WorkerService survivor(replacement);
    args.target = root / "refused-successor"; fs::create_directory(args.target);
    args.command = "fill"; args.directory_farm = true; args.construction = "incremental";
    args.temporary.clear(); args.temporary_capacity = 0; args.destination_temp = "off";
    args.k = 22; args.workers = 2; args.window = args.checkpoint_bytes = uint64_t(64) << 10;
    args.max_members = args.batch = args.group_members = 1; args.max_total_members = args.max_groups = 2;
    args.capacity = uint64_t(256) << 20; args.headroom = 0; args.farming_detect_local = false;
    args.farming_max_eligible_groups = 16; args.pool_output = "packed"; args.pool_codec_ram = 0;
    args.pool_owner = "failed-successor";
    auto const destination = args.target;
    auto published = [&](fs::path const& directory, uint64_t ordinal) -> fs::path
    {
        auto const state = load_farming_state(farming_metadata_path(directory, "grow-farm.plan", false), args.max_ram);
        auto const identity = farming_identity(saved_farming_keys(state), state, state.directories.front(), ordinal);
        auto const plot = GroupOutputIndex(directory, args.max_ram / 8).find(initial_identity(identity));
        return plot ? plot->path : fs::path{};
    };
    auto const worker = original.status().identity;
    std::atomic<unsigned> selected{0}, before_publication{0}, after_publication{0};
    args.compute_admit_task = [&](WorkerTaskAdmission const& admission)
    {
        auto const attempt = ++selected;
        if (attempt == 1) return;
        if (!published(destination, 0).empty())
        {
            // A short predecessor write can finish before a speculative grant.
            auto const expected = before_publication ? survivor.status().identity : worker;
            require(admission.worker.identity == expected, "successor used an unexpected foreground executor");
            ++after_publication;
            return;
        }
        ++before_publication;
        original.control(WorkerControl::Pause); survivor.start();
        // A local pause reaches the broker on the worker's next heartbeat.
        // Finish the handoff before allowing the foreground lease request.
        pool::BrokerClient broker(replacement.broker, replacement.tls);
        auto const until = std::chrono::steady_clock::now() + std::chrono::milliseconds(args.pool_timeout_ms);
        for (;;)
        {
            auto const page = broker.status({});
            if (std::ranges::any_of(page.worker_records, [&](auto const& row) {
                return row.identity == worker && row.admission == pool::WorkerAdmission::Paused;
            })) break;
            require(std::chrono::steady_clock::now() < until, "broker did not observe the original worker's pause");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        throw WorkerAdmissionRejected("declined provisional executor");
    };
    require(run_farming(args) == 0 && before_publication <= 1 && after_publication == 1 &&
        selected == 2 + before_publication,
        "successor admission lost its predecessor or skipped the surviving executor");
    args.compute_admit_task = {}; args.generation_overlap = false;
    args.target = root / "ordinary-successor"; fs::create_directory(args.target);
    require(run_farming(args) == 0, "ordinary successor reference failed");
    for (unsigned i = 0; i < 2; ++i)
        require(contents(published(destination, i)) == contents(published(args.target, i)),
            "a failed speculative receipt changed the canonical published prefix");

    args.target = root / "bounded-successor"; fs::create_directory(args.target);
    args.temporary = {root / "bounded-scratch"}; fs::create_directory(args.temporary.front());
    args.construction = "auto"; args.generation_overlap = true;
    args.scratch_writes = std::make_shared<group_grow::ScratchWriteBudget>(0);
    require(run_farming(args) == 0 && args.scratch_writes->writes().empty(),
        "a speculative successor required scratch despite the zero write limit");
    for (unsigned i = 0; i < 2; ++i)
        require(contents(published(destination, i)) == contents(published(args.target, i)),
            "a scratch write limit changed a published member");

    WorkerCancellation expired; expired.deadline = std::chrono::steady_clock::now();
    require(!receive_optional_successor([&] { expired.check(); return 1; }), "optional receipt retained an expired task");
    require(!receive_optional_successor([]() -> size_t { throw WorkerGenerationFailed("signed device failure"); }),
        "an optional signed generation failure stopped ordinary admission");
    require(!hybrid_successor_members(3, 100, {}) && !hybrid_successor_members(3, 100, 101) &&
        hybrid_successor_members(3, 100, 100) == 1 && hybrid_successor_members(3, 100, 46) == 2 &&
        hybrid_successor_members(3, 100, 32) == 3, "hybrid prefetch did not limit its ordered prefix to the complete delivery window");
    bool interrupted = false, invalid = false;
    try { receive_optional_successor([]() -> size_t { throw Interrupted{}; }); }
    catch (Interrupted const&) { interrupted = true; }
    try { receive_optional_successor([]() -> size_t { throw std::logic_error("invalid receipt"); }); }
    catch (std::logic_error const&) { invalid = true; }
    require(interrupted && invalid, "optional receipt suppressed cancellation or a permanent validation failure");

    using File = std::pair<uint64_t, uint64_t>;
    require(future_input_file(2, 4, 100, 20, 90, 10) == File{2, 100} &&
        future_input_file(2, 4, 100, 20, 90, 12) == File{3, 120} &&
        future_input_file(2, 4, 100, 20, 90, {}) == File{4, 140} &&
        !future_input_file(2, 4, 100, 20, 90, 51) && !future_input_file(2, 4, 100, 20, 90, UINT64_MAX),
        "future packed selection did not match a complete delivery to the earliest funded writer");
    require(!future_input_file(2, 2, 100, 20, 100, 1) &&
        future_input_file(2, 4, 100, 20, 100, 25) == File{4, 140},
        "a writer with no time left delayed its next file or blocked an independent later delivery");
    std::array<uint64_t, 2> const two_ready{3, 5};
    require(future_input_file(2, 8, 100, 20, 90, 55, two_ready) == File{7, 160},
        "funded ready files delayed the next receive or duplicated an ordinal");
    std::array<uint64_t, 3> const three_ready{3, 5, 7};
    require(!future_input_file(2, 7, 100, 20, 90, 55, three_ready) &&
        future_input_file(2, 8, 100, 20, 90, 55, three_ready) == File{8, 160},
        "a sealed group lent its ordinary service time to a late receive");
    std::array<uint64_t, 3> const sealed_suffix{3, 5, 8};
    std::array<uint64_t, 2> const all_ready{2, 3};
    require(future_input_file(2, 8, 100, 20, 90, {}, sealed_suffix) == File{7, 160} &&
        !future_input_file(2, 3, 100, 20, 90, {}, all_ready), "an exploratory receive took an already sealed file");
    require(future_input_memory_fits(20, 50, 30, 100, 80) && future_input_memory_fits(30, 40, 30, 100, 70) &&
        !future_input_memory_fits(45, 40, 30, 100, 70) && !future_input_memory_fits(30, 40, 30, 100, 69) &&
        !future_input_memory_fits(101, 0, 0, 100, {}),
        "sealed buffer accounting lost the receive release or spent the ordinary fallback");
    require(staged_fresh_prefix_fits(2, 5, 100, 25) && !staged_fresh_prefix_fits(2, 5, 99, 25) &&
        !staged_fresh_prefix_fits(2, 1, 100, 25), "ready outputs ignored intervening or retired writer rows");
    FarmingState state; state.version = 9; state.capacity_fill = true; state.directories.resize(1);
    auto& cohort = state.directories.front();
    cohort.extents = {3, 3, 3, 3}; cohort.grant_extents = {3, 3, 3, 3, 3, 3};
    auto const staged_revision = state.revision;
    require(staged_fresh_admitted(state, 0, staged_revision, 2, 3) && staged_fresh_admitted(state, 0, staged_revision, 3, 3),
        "multiple admitted completed inputs lost their farm identity");
    ++state.revision;
    require(!staged_fresh_admitted(state, 0, staged_revision, 2, 3), "a farm revision did not withdraw a retained input");
    --state.revision;
    require(future_input_extent_count(state, 0, 0, 3, 5) == 3 &&
        future_input_extent_count(state, 0, 0, 3, 1) == 1,
        "future selection used an allocation allowance without an admitted extent or exceeded aggregate room");
    cohort.layout_first = 1;
    cohort.identity_epoch = 2;
    require(!future_input_extent_count(state, 0, 0, 3, 5) && future_input_extent_count(state, 0, 1, 3, 5) == 2,
        "future selection crossed a cohort boundary with equal member counts");
    cohort.grant_extents.back() = 1;
    cohort.grant_extents[3] = 2;
    require(future_input_extent_count(state, 0, 1, 3, 5) == 1, "future selection skipped a narrower persisted grant");
    require(!staged_fresh_admitted(state, 0, staged_revision, 0, 3) && !staged_fresh_admitted(state, 0, staged_revision, 3, 3),
        "cohort or quota cancellation kept a staged input available");
}

void completed_worker_output_forecast()
{
    using namespace grow_controller_test;
    Directory directory;
#ifdef _WIN32
    auto const* original = ::_wgetenv(L"LOCALAPPDATA");
    auto set_base = [](wchar_t const* path) { return ::_wputenv_s(L"LOCALAPPDATA", path ? path : L""); };
#else
    auto const* original = std::getenv("XDG_CACHE_HOME");
    auto set_base = [](char const* path) { return path ? ::setenv("XDG_CACHE_HOME", path, 1) : ::unsetenv("XDG_CACHE_HOME"); };
#endif
    auto const saved = original ? std::optional<fs::path>(original) : std::nullopt;
    require(!set_base(directory.path.c_str()), "could not isolate the fill history");
    auto plan = [&](char const* output)
    {
        Arguments args; args.plan_only = true; args.construction = "incremental";
        args.pool_output = output; args.pool_broker = "127.0.0.1:1";
        FarmingRun run; run.state.fixed_extent = run.state.estimate.feasible = true;
        auto& drive = run.state.directories.emplace_back();
        drive.directory = file_io::path_text(directory.path);
        drive.layout.files = 1; drive.layout.total_members = drive.layout.group_members = 2;
        run.available = {1}; run.lanes.resize(1);
        forecast_farming_fill(run, args);
        return run.performance;
    };
    // The worker supplied two packed members after the encoded request.
    auto fill = plan("encoded"); fill.published("incremental"); fill.finished = true;
    fill.packed = 2;
    group_grow::ScratchWriteBudget budget(UINT64_MAX);
    DashboardJob::Progress publication{};
    publication.first_fresh = publication.fresh = 2;
    publication.files = publication.delivery_routes = 1;
    publication.first_seconds = publication.last_seconds = publication.elapsed_seconds = 8;
    fill.completed("incremental", publication, budget);
    auto const packed = plan("auto").forecast;
    require(packed.worker_outputs[0].samples == 1 && packed.worker_outputs[0].fast == 4 &&
        !packed.worker_outputs[1].samples && std::string_view(packed.source) == "unmeasured" &&
        !packed.seconds && !packed.low && !packed.high,
        "packed fallback counted as encoded evidence or predicted a two-form range");

    fill.packed = 0; fill.contributions = 2; fill.fresh_groups = 1;
    publication.first_seconds = publication.last_seconds = publication.elapsed_seconds = 4;
    fill.completed("incremental", publication, budget);
    auto const both = plan("auto").forecast;
    require(both.worker_outputs[0].samples == 1 && both.worker_outputs[0].fast == 4 &&
        both.worker_outputs[1].samples == 1 && both.worker_outputs[1].fast == 2 &&
        std::string_view(both.source) == "observed-worker-output-range" &&
        both.seconds == 6 && both.low == 4 && both.high == 8,
        "automatic forecast missed the observed packed and encoded completion times");
    require(!set_base(saved ? saved->c_str() : nullptr), "could not restore the cache location");
}

void concurrent_writer_publication(grow_controller_test::Arguments args, fs::path const& root, WorkerConfig alternate, bool measured)
{
    using namespace grow_controller_test;
    WorkerService peer(alternate); peer.start();
    args.command = "fill"; args.directory_farm = true; args.construction = "incremental";
    args.temporary.clear(); args.temporary_capacity = 0; args.destination_temp = "off";
    args.pool_owner = "concurrent-whole-file"; args.pool_output = "auto"; args.pool_codec_ram = 0;
    args.workers = args.pool_inflight = 4; args.headroom = 0; args.farming_max_eligible_groups = 16;
    args.max_groups = 1; args.max_members = args.batch = args.group_members = args.max_total_members = 3;
    args.capacity = uint64_t(256) << 20; args.json = true; args.quiet = true;
    args.dashboard_job = std::make_shared<DashboardJob>();
    std::array<FixtureDrive, 4> const drives{{{"disk-a"}, {"disk-b"}, {"disk-c"}, {"disk-d"}}};
    struct Fixture
    {
        std::ostringstream report;
        std::streambuf* previous = std::cout.rdbuf(report.rdbuf());
        ~Fixture() { fixture_drives = {}; std::cout.rdbuf(previous); }
    } fixture;
    fixture_drives = drives;
    for (auto const& drive : drives)
    {
        auto path = root / drive.id; fs::create_directory(path);
        if (&drive == drives.data()) args.target = path; else args.destinations.push_back(path);
    }
    std::mutex receipts; std::condition_variable changed;
    bool early_whole = false, waiting = false, overlap = false; unsigned assignments = 0;
    std::string first_worker;
    args.compute_admit_task = [&](WorkerTaskAdmission const& work)
    {
        if (work.task.kind == pool::Kind::Pack) return;
        std::unique_lock lock(receipts);
        ++assignments;
        if (work.task.generation_output != pool::GenerationOutput::Fresh) return;
        early_whole |= assignments < drives.size();
        if (measured && first_worker.empty())
        {
            first_worker = work.worker.identity; waiting = true;
            changed.wait_for(lock, std::chrono::seconds(3), [&] { return overlap; }); waiting = false;
        }
        else if (waiting && work.worker.identity != first_worker) { overlap = true; changed.notify_all(); }
    };
    if (!measured) require(run_farming(args) == 0, "four-writer automatic fill failed");
    else
    {
        auto job = farming_arguments(args); Keys keys(args); auto farm = farming_run(args, &keys, job);
        forecast_farming_fill(*farm, args);
        auto& performance = farm->performance; auto probe_args = args; probe_args.pool_owner += "-observer";
        Backend observer; observer.initialize(probe_args, farm->identity(keys, 0, 0), 0, false);
        auto const offer = observer.acquire_pool_client()->generation_capacity(*args.k, *args.strength);
        require(offer.roster && offer.roster->complete && offer.roster->routes.size() == 2, "expected two enrolled workers for measured output");
        performance.observe_pool(offer);
        require(performance.observed_workers && !performance.workers.empty(), "could not bind the whole-fill observations to the live workers");
        // Seed deterministic completed times in a fixture-private cache. The
        // controller invalidates its preference if the roster changes at dispatch.
        using Cache = FillPerformance::Cache;
        auto const directory = root / "history"; auto const key = performance.output_key(performance.workers);
        { Cache cache(directory, Cache::Kind::Fill); for (unsigned i = 0; i < 2; ++i)
            { cache.completed(key, false, 800 + i); cache.completed(key, true, 200 + i); } }
        Cache cache(directory, Cache::Kind::Fill, Cache::Access::read_only);
        performance.output_preference = FillPerformance::cheaper_second(cache.evidence(key, false), cache.evidence(key, true));
        require(performance.preferred_pool_output("incremental") == true, "comparable complete fills did not favor Fresh");
        require(multiple_destinations(args, &keys, farm.get()) == 0 && overlap,
            "matched whole-fill evidence serialized two independently funded whole groups");
    }
    // Fill emits both its farming plan and its completed construction metrics.
    std::istringstream records(fixture.report.str()); std::string metrics;
    while (std::getline(records, metrics) && !metrics.starts_with("{\"mode\":")) {}
    require(metrics.starts_with("{\"mode\":"), "four-writer fill did not report completion metrics");
    auto const report = profile_detail::JsonReader(metrics).read();
    auto integer = [&](char const* name)
    { auto const* field = profile_detail::field(report, name); require(field, "missing four-writer fill metric"); return profile_detail::integer(*field); };
    require(early_whole, "one-pass fill did not attempt an early whole group");
    if (measured) require(integer("pool_fresh_groups") >= 2, "concurrent confirmed routes did not publish their whole groups");
    else require(integer("pool_packed_members") && integer("pool_packed_members") +
        integer("pool_fresh_groups") * args.group_members == drives.size() * args.group_members,
        "a cold whole-group trial held up ordinary writers or lost an assigned member");
    require(integer("generated_members") == drives.size() * args.group_members &&
        integer("peak_modeled_bytes") <= args.max_ram, "one-pass fill missed members or exceeded its host budget");
    auto const state = load_farming_state(farming_metadata_path(args.target, "grow-farm.plan", false), args.max_ram);
    require(state.directories.size() == drives.size(), "four-writer fill changed its planned destinations");
    Keys keys(args); Config cfg; cfg.capacity_bytes = args.capacity; cfg.memory_limit_bytes = args.max_ram; cfg.workers = 1;
    cfg.window_bytes = args.window; cfg.checkpoint_bytes = args.checkpoint_bytes; cfg.codec_bytes = uint64_t(8) << 20;
    worker_detail::CpuLimit limit(1);
    DashboardFrame frame; args.dashboard_job->fill(frame, true);
    auto const& decisions = frame.rows[DashboardFrame::decisions];
    for (auto const& lane : state.directories)
    {
        auto const requested = farming_identity(keys, state, lane, 0);
        auto const directory = file_io::native_path(lane.directory);
        auto const actual = GroupOutputIndex(directory, args.max_ram / 8).find(initial_identity(requested));
        require(actual.has_value(), "published group for the assigned lane is missing");
        require(std::any_of(decisions.begin(), decisions.end(), [&](auto const& row)
            { return row.value == "Published" && row.detail.ends_with("   " + file_io::path_text(actual->path)); }),
            "the fill dashboard announcement did not name the published group found at its assigned destination");
        std::vector<std::vector<uint64_t>> raw;
        for (uint16_t i = 0; i < args.group_members; ++i)
            raw.push_back(worker_original_reference(requested.params.get_k(), requested.params.get_strength(),
                requested.params.get_plot_params_for_index(i).get_plot_id().data()));
        auto const final = root / (directory.filename().string() + ".canonical");
        Engine reference(final.string(), cfg, false, initial_identity(requested)); reference.confirm_identity();
        require(reference.append(Members(raw)).accepted && contents(final) == contents(actual->path), "multi-writer fill changed canonical group bytes");
    }
}

void terminal_private_singleton(grow_controller_test::Arguments args, fs::path const& root)
{
    using namespace grow_controller_test;
    args.construction = "incremental"; args.destination_temp = "off";
    args.temporary.clear(); args.temporary_capacity = 0;
    args.workers = args.pool_inflight = 2; args.headroom = args.pool_codec_ram = 0;
    args.pool_codec_auto = false;
    args.max_members = args.batch = args.group_members = args.max_groups = args.max_total_members = 1;
    args.local_compute = true; args.pool_offer_cpus = 1; args.pool_offer_ram = uint64_t(256) << 20;
    args.local_devices = {{pos2gpu::cpu_device_id(0), "auto", {}}};
    args.seed_owner = "terminal-private-singleton"; args.json = args.quiet = true;

    struct Guard
    {
        std::ostringstream report;
        std::streambuf* previous = std::cout.rdbuf(report.rdbuf());
        ~Guard() { fixture_ready_gpu_singleton = nullptr; fixture_private_resources = {}; fixture_drives = {}; std::cout.rdbuf(previous); }
    };
    enum class Paid { none, fresh, packed };
    auto const run = [&](std::string label, bool farm, std::string format, bool ready_gpu, Paid paid = Paid::none, bool prefilled = false)
    {
        auto options = args;
        options.pool_owner = "terminal-" + label; options.pool_output = std::move(format);
        options.target = root / label;
        Guard guard;
        fixture_private_resources = pool_test::fixed_resources({1, 1, options.pool_offer_ram, 0});
        if (ready_gpu)
        {
            if (paid == Paid::packed)
                fixture_ready_gpu_singleton = +[]() -> std::optional<std::chrono::nanoseconds> { return std::chrono::seconds(60); };
            else
                fixture_ready_gpu_singleton = +[]() -> std::optional<std::chrono::nanoseconds> { return std::chrono::nanoseconds(0); };
        }
        std::array const drives{FixtureDrive{"terminal-ssd", true}};
        fs::path published;
        unsigned publications = 0;
        std::atomic<unsigned> fresh_requests{0};
        options.compute_admit_task = [&](WorkerTaskAdmission const& work)
        {
            if (work.task.generation_output == pool::GenerationOutput::Fresh) ++fresh_requests;
        };
        options.on_output = [&](fs::path const& path, uint16_t members, uint64_t, bool existing)
        {
            require(!existing && members == 1 && !publication::pending(path), "terminal singleton published incomplete output");
            published = path; ++publications;
        };
        uint64_t local = 0, packed = 0, fresh = 0, packed_tasks = 0, fresh_tasks = 0;
        if (farm)
        {
            fs::create_directory(options.target);
            options.command = "fill"; options.directory_farm = true;
            fixture_drives = drives;
            require(run_farming(options) == 0 && publications == 1, "terminal singleton fill did not publish exactly once");
            std::istringstream records(guard.report.str()); std::string line;
            while (std::getline(records, line) && !line.starts_with("{\"mode\":")) {}
            require(line.starts_with("{\"mode\":"), "terminal singleton fill omitted metrics");
            auto const metrics = profile_detail::JsonReader(line).read();
            auto integer = [&](char const* key)
            {
                auto const* field = profile_detail::field(metrics, key);
                require(field, "missing " + std::string(key) + " in " + label + " metrics");
                return profile_detail::integer(*field);
            };
            local = integer("pool_local_direct_tasks");
            packed = integer("pool_packed_members"); fresh = integer("pool_fresh_groups");
            packed_tasks = integer("pool_completed_generation_tasks"); fresh_tasks = integer("pool_completed_contribution_tasks");
            require(integer("generated_members") == 1 && integer("members") == 1,
                "terminal singleton fill generated or published duplicate members");
        }
        else
        {
            options.target.replace_extension(".gplot");
            auto const requested = Keys(options).derive(0);
            auto backend = std::make_unique<Backend>();
            WorkerStats before;
            if (paid != Paid::none)
            {
                backend->cpu_scheduler = std::make_shared<CodecScheduler>(unsigned(options.workers));
                backend->initialize(options, requested, 0, false);
            }
            if (paid == Paid::packed)
            {
                auto const client = backend->acquire_pool_client();
                auto const id = requested.params.get_plot_params_for_index(1).get_plot_id().data();
                // Measure a real remote Packed receipt without giving this
                // calibration request to the eligible private test device.
                (void)client->generate(18, 2, id, [](auto const&, uint64_t) {}, {}, {}, {}, {},
                    std::chrono::steady_clock::now() + std::chrono::seconds(5));
                auto capacity = client->generation_capacity(18, 2, false);
                auto const until = std::chrono::steady_clock::now() + std::chrono::milliseconds(options.pool_timeout_ms);
                while (!Backend::available_fresh_worker(capacity, 1))
                {
                    require(std::chrono::steady_clock::now() < until, "calibration worker did not reoffer its slot");
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    capacity = client->generation_capacity(18, 2, false);
                }
                require(client->publication_trial_ns(18, 2, pool::GenerationOutput::Packed, 1, false, capacity).value_or(0) > 0,
                    "terminal singleton missed its authenticated Packed receipt");
                PoolPublicationHistory::Shape const shape{18, 2, 1, {capacity.slots, capacity.roster}};
                Producer producer{requested, nullptr, *backend, options, options.max_ram, 0};
                std::shared_ptr<WorkerPrivateSingleton> reservation;
                // Check the format chooser's reservation before ordinary placement can take a private fallback.
                require(backend->prefer_terminal_packed(requested, 0, backend->single_publications, shape, {},
                        producer.terminal_receive_bytes(0), reservation) && !reservation,
                    "measured Packed worker lost to a terminal private reservation");
                before = client->stats();
                require(before.completed_generation == 1 && !before.local_tasks, "Packed calibration did not use the broker");
            }
            if (paid == Paid::fresh)
            {
                auto const capacity = backend->acquire_pool_client()->generation_capacity(18, 2);
                require(capacity.roster && capacity.roster->complete && capacity.slots == 2,
                    "terminal singleton comparison lacks its live private and broker routes");
                PoolPublicationHistory::Shape const shape{18, 2, 1, {capacity.slots, capacity.roster}};
                auto& timed = backend->single_publications;
                require(timed.begin(shape, {1, false, true}, 1), "could not enroll Packed publication evidence");
                timed.publish(1, 20'000'001, true);
                require(timed.begin(shape, {1, true, true}, 20'000'002), "could not enroll Fresh publication evidence");
                timed.publish(1, 30'000'002, true);
            }
            GroupPrefetch inherited;
            if (prefilled)
            {
                auto const plot = requested.params.get_plot_params_for_index(0).get_plot_id().data();
                inherited.capacity = 1; inherited.identity = requested;
                inherited.members.emplace_back(worker_original_reference(18, 2, plot));
            }
            auto const result = run_group(options, options.target, nullptr, requested, 1, options.capacity, 0, backend,
                nullptr, {}, {}, prefilled ? &inherited : nullptr);
            require(result.members == 1 && result.generated_members == unsigned(!prefilled) && !publication::pending(options.target),
                "ordinary terminal singleton did not generate and seal one member");
            auto const stats = backend->acquire_pool_client()->stats();
            local = stats.local_tasks - before.local_tasks; packed = backend->pool_members.load(); fresh = backend->pool_fresh_groups.load();
            packed_tasks = stats.completed_generation - before.completed_generation;
            fresh_tasks = stats.completed_contributions - before.completed_contributions;
            published = options.target;
        }
        bool const expect_fresh = options.pool_output == "encoded" || (options.pool_output == "auto" && (!ready_gpu || paid == Paid::fresh));
        bool const reserved_private = !prefilled && options.pool_output == "auto" && ready_gpu && paid == Paid::none;
        require(packed == unsigned(!prefilled && !expect_fresh) && packed_tasks == packed && fresh == unsigned(!prefilled && expect_fresh) &&
            fresh_tasks == fresh && fresh_requests.load() == fresh && local <= packed &&
            (!reserved_private || local == 1),
            "terminal singleton output or task count changed for " + label + " (Packed " + std::to_string(packed) +
            ", Fresh " + std::to_string(fresh) + ", Fresh requests " + std::to_string(fresh_requests.load()) +
            ", private " + std::to_string(local) + ")");
        return contents(published);
    };
    for (bool farm : {false, true})
    {
        std::string const scope = farm ? "farm" : "file";
        auto const packed = run(scope + "-private-cold", farm, "auto", true);
        require(packed == run(scope + "-forced-packed", farm, "packed", true) &&
            packed == run(scope + "-forced-fresh", farm, "encoded", true) &&
            packed == run(scope + "-private-cpu-only", farm, "auto", false),
            "terminal singleton format changed the canonical output for " + scope);
        if (!farm)
            require(packed == run("file-measured-faster-fresh", false, "auto", true, Paid::fresh) &&
                packed == run("file-measured-faster-packed", false, "auto", true, Paid::packed) &&
                packed == run("file-inherited", false, "auto", true, Paid::none, true),
                "a measured or inherited terminal singleton changed the canonical output");
    }
}

void ssd_writer_publication(grow_controller_test::Arguments args, fs::path const& root, WorkerConfig alternate)
{
    using namespace grow_controller_test;
    using Output = pool::GenerationOutput;
    WorkerService peer(alternate);
    args.command = "fill"; args.directory_farm = true; args.construction = "incremental";
    args.temporary.clear(); args.temporary_capacity = 0; args.destination_temp = "off";
    args.workers = args.pool_inflight = 2; args.headroom = args.pool_codec_ram = 0;
    args.max_members = args.batch = args.group_members = 2; args.farming_max_eligible_groups = 16;
    args.seed_owner = "ssd-publication"; args.json = args.quiet = true;

    struct Grant { Output output; uint64_t members; std::string worker; size_t published; };
    struct Series
    {
        std::vector<Grant> grants;
        std::vector<fs::path> plots;
        uint64_t packed = 0, packed_tasks = 0, fresh = 0;
        std::string counts;
    };
    auto fill = [&](std::string_view name, std::string_view format, uint64_t groups = 3, bool alias = false,
                    FixtureDrive drive = {"ssd", true}, bool join_after_first = false)
    {
        auto options = args;
        options.target = root / std::string(name); fs::create_directory(options.target);
        if (alias)
        {
            auto const path = root / "ssd-alias-peer";
            fs::create_directory(path);
            options.destinations.push_back(path);
        }
        options.pool_owner = std::string(name); options.pool_output = format;
        options.max_groups = groups;
        options.max_total_members = options.max_groups * options.group_members;

        std::array<FixtureDrive, 2> const drives{drive, drive};
        struct Fixture
        {
            std::ostringstream report;
            std::streambuf* previous = std::cout.rdbuf(report.rdbuf());
            ~Fixture() { fixture_drives = {}; std::cout.rdbuf(previous); }
        } fixture;
        fixture_drives = std::span(drives).first(alias ? 2 : 1);
        Series series;
        std::mutex grants;
        std::atomic<size_t> published{0};
        options.compute_admit_task = [&](WorkerTaskAdmission const& work)
        {
            if (work.task.kind == pool::Kind::Pack) return;
            bool hold = false;
            {
                std::lock_guard lock(grants);
                hold = groups > 1 && !alias && format == "auto" && series.grants.empty() && work.task.generation_output == Output::Packed;
                series.grants.push_back({work.task.generation_output, work.task.work_units, work.worker.identity, published.load()});
            }
            // Keep the first measured publication long enough that two more
            // groups can justify a whole-group trial within one task deadline.
            if (hold) std::this_thread::sleep_for(std::chrono::milliseconds(options.pool_timeout_ms / 2 + 1));
        };
        options.on_output = [&](fs::path const& path, uint16_t members, uint64_t, bool existing)
        {
            require(!existing && members == options.group_members && !publication::pending(path),
                "SSD fill did not publish a complete group");
            series.plots.push_back(path);
            if (++published == 1 && join_after_first)
            {
                peer.start();
                auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
                while (!peer.status().healthy_brokers && std::chrono::steady_clock::now() < until)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                require(peer.status().healthy_brokers, "the second worker did not enroll after the first SSD publication");
                // The next route lookup has to see the new cohort, even on a fast fixture.
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            }
        };
        auto const label = std::string(name);
        require(run_farming(options) == 0, "publication fixture failed for " + label);
        std::istringstream records(fixture.report.str()); std::string metrics;
        while (std::getline(records, metrics) && !metrics.starts_with("{\"mode\":")) {}
        require(metrics.starts_with("{\"mode\":"), "fill did not report completion metrics for " + label);
        auto const report = profile_detail::JsonReader(metrics).read();
        auto integer = [&](char const* key)
        {
            auto const* field = profile_detail::field(report, key);
            require(field, "missing " + std::string(key) + " in " + label + " metrics");
            return profile_detail::integer(*field);
        };
        auto const writers = integer("writer_groups"), members = integer("members"), generated = integer("generated_members");
        auto const contributions = integer("pool_contribution_members");
        series.packed = integer("pool_packed_members"); series.packed_tasks = integer("pool_completed_generation_tasks");
        series.fresh = integer("pool_fresh_groups");
        uint64_t const files = options.max_groups * (alias ? 2 : 1);
        std::ostringstream counts;
        counts << label << " writers=" << writers << " files=" << series.plots.size() << " expected_files=" << files
            << " members=" << members << " generated=" << generated << " packed=" << series.packed
            << " packed_tasks=" << series.packed_tasks << " contributions=" << contributions << " fresh_groups=" << series.fresh
            << " failed_tasks=" << integer("pool_failed_tasks") << " grants=";
        for (auto const& grant : series.grants)
            counts << ' ' << (grant.output == Output::Packed ? "packed" : grant.output == Output::Fresh ? "fresh" : "contributions")
                << '/' << grant.members << '@' << grant.worker.substr(0, 8) << " after=" << grant.published;
        series.counts = counts.str();
        // Pre-Work admissions can be declined or reoffered. Only validated
        // delivery and durable publication count toward the member totals.
        require(writers == 1 && series.plots.size() == files && integer("groups") == files &&
            members == files * options.group_members && generated == members && series.packed + contributions == members &&
            contributions == series.fresh * options.group_members, "inconsistent fill totals for " + series.counts);
        return series;
    };
    auto const packed_singletons = [](Series const& series)
    {
        return series.packed == 2 && series.packed_tasks == 2 && !series.fresh && std::ranges::all_of(series.grants, [](auto const& grant)
            { return grant.output == Output::Packed && grant.members == 1; });
    };
    auto const joined = fill("ssd-hot-join", "auto", 2, false, {"ssd", true}, true);
    require(joined.fresh == 2 && !joined.packed && joined.grants.size() == 2 && joined.grants[0].published == 0 &&
        joined.grants[1].published == 1 && joined.grants[0].worker == joined.grants[1].worker,
        "a new worker discarded the published Fresh route for " + joined.counts);
    auto const single = fill("ssd-single", "auto", 1);
    require(packed_singletons(single), "a cold single SSD group did not deliver two packed singletons for " + single.counts);
    auto const unknown = fill("unknown-single", "auto", 1, false, {});
    require(packed_singletons(unknown) && contents(unknown.plots.front()) == contents(single.plots.front()),
        "unclassified storage changed the initial packed work or canonical publication for " + unknown.counts);
    auto const automatic = fill("ssd-auto", "auto");
    require(automatic.grants.size() >= 3 && automatic.fresh &&
        automatic.grants[0].output == Output::Packed && automatic.grants[0].members == 1 &&
        automatic.grants[1].output == Output::Packed && automatic.grants[1].members == 1 &&
        automatic.grants[0].worker != automatic.grants[1].worker &&
        std::ranges::any_of(automatic.grants, [&](auto const& grant)
            { return grant.published == 1 && grant.output == Output::Fresh && grant.members == args.group_members; }),
        "SSD fill missed split packed generation or its next whole-group comparison for " + automatic.counts);
    require(contents(single.plots.front()) == contents(automatic.plots.front()) &&
        contents(joined.plots.front()) == contents(single.plots.front()),
        "a cold single SSD group changed canonical publication");
    for (bool encoded : {false, true})
    {
        auto const fixed = encoded ? fill("ssd-encoded", "encoded") : fill("ssd-packed", "packed");
        require((encoded ? !fixed.packed : !fixed.fresh) && std::ranges::all_of(fixed.grants, [&](auto const& grant)
            { return grant.output == (encoded ? Output::Fresh : Output::Packed); }),
            "SSD fill ignored its fixed output format for " + fixed.counts);
        for (size_t i = 0; i < fixed.plots.size(); ++i)
            require(contents(fixed.plots[i]) == contents(automatic.plots[i]), "SSD output selection changed canonical publication");
    }
    auto const aliases = fill("ssd-alias", "auto", 2, true);
    require(!aliases.grants.empty() && aliases.grants.front().output == Output::Fresh &&
        aliases.grants.front().members == args.group_members,
        "two directories on the same SSD entered the single-destination format trial for " + aliases.counts);
}

void accepted_remote_publication(std::optional<fs::path> retained = {})
{
    using namespace grow_controller_test;
    Directory directory;
    auto const output = retained.value_or(directory.path);
    require(fs::is_directory(output) && fs::is_empty(output), "codec publication fixture requires an empty output directory");
    auto const scratch = directory.path / "codec-scratch"; fs::create_directory(scratch);
    pool_test::Directory certificates;
    auto ca = pool_test::issue(certificates.path, "publication-ca");
    auto certificate = pool_test::issue(certificates.path, "publication-host", &ca);
    auto tls = pool_test::tls(ca, certificate); tls.timeout_ms = 2000; tls.max_frame_bytes = 65536;
    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    RunningBroker broker(options);
    WorkerConfig offered; offered.broker = broker.server.endpoint(); offered.listen = {"127.0.0.1", 0};
    offered.tls = tls; offered.capacity = {1, 1, uint64_t(512) << 20, 0}; offered.generation_threads = 1;
    offered.max_task_bytes = (uint64_t(1) << 20) + tls.max_frame_bytes;
    if (!retained) offered.available_resources = pool_test::fixed_resources(offered.capacity);
    WorkerService worker(offered); worker.start();
    Arguments args; args.backend = "cpu"; args.workers = 1; args.pool_inflight = 2;
    args.max_ram = uint64_t(1) << 30; args.capacity = uint64_t(64) << 20;
    args.window = uint64_t(1) << 20; args.window_set = true;
    args.checkpoint_bytes = uint64_t(1) << 20; args.checkpoint_set = true;
    args.batch = args.max_members = 8; args.k = 18; args.strength = 2;
    args.seed = std::string(64, 'a'); args.pool_ph = std::string(64, '4');
    args.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    args.construction = "external"; args.temporary.push_back(scratch); args.temporary_capacity = uint64_t(256) << 20;
    args.pool_frame_bytes = tls.max_frame_bytes; args.pool_timeout_ms = 10000; args.pool_socket_timeout_ms = tls.timeout_ms;
    args.pool_broker = "127.0.0.1:" + std::to_string(offered.broker.port);
    args.pool_owner = "owner-codec-publication"; args.pool_ca = tls.ca_file; args.pool_cert = tls.cert_file; args.pool_key = tls.key_file;
    args.pool_codec_ram = uint64_t(64) << 20;
    Keys keys(args); auto const requested = keys.derive(0);
    auto scheduler = std::make_shared<CodecScheduler>(1);
    WorkerConfig pressure_config; pressure_config.capacity = offered.capacity;
    pressure_config.available_resources = offered.available_resources;
    pressure_config.generation_threads = 1; pressure_config.cpu_scheduler = scheduler;
    pressure_config.tls.max_frame_bytes = tls.max_frame_bytes; pressure_config.max_task_bytes = offered.max_task_bytes;
    unsigned completed_prefetch = 0;
    WorkerService pressure(pressure_config);
    auto backend = std::make_unique<Backend>(); backend->cpu_scheduler = scheduler;
    backend->initialize(args, requested, 0, false); backend->configure_network(args);
    auto generate_successor = [&]
    {
        auto const id = requested.params.get_plot_params_for_index(uint16_t(args.max_members)).get_plot_id().data();
        WorkerCancellation cancel; cancel.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        pressure.generate_local(18, 2, id, [](auto const&, uint64_t) {}, cancel, pool::Kind::GenerateCpu);
        ++completed_prefetch;
    };
    auto encoder = std::make_shared<PrefetchEncoder>(backend->pool_remote, [&]
    {
        // Generation can leave a cached observation of its occupied slot.
        // Wait for the owner to see the idle worker before timing local queue pressure.
        auto const client = backend->acquire_pool_client();
        auto const until = std::chrono::steady_clock::now() + std::chrono::milliseconds(args.pool_timeout_ms);
        for (;;)
        {
            auto const capacity = client->generation_capacity(18, 2);
            if (capacity.slots && capacity.availability.codec_available) break;
            require(std::chrono::steady_clock::now() < until, "publication worker did not become available after generation");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return scheduler->submit(generate_successor);
    }, retained ? 0 : args.pool_timeout_ms * 1'000'000ULL);
    backend->test_remote = encoder;
    std::vector<std::vector<uint64_t>> raw;
    {
        worker_detail::CpuLimit limit(1);
        for (uint16_t member = 0; member < args.max_members; ++member)
            raw.push_back(worker_original_reference(18, 2,
                requested.params.get_plot_params_for_index(member).get_plot_id().data()));
    }
    Config reference; reference.capacity_bytes = args.capacity; reference.window_bytes = args.window;
    reference.codec_bytes = uint64_t(8) << 20; reference.checkpoint_bytes = args.checkpoint_bytes;
    reference.memory_limit_bytes = args.max_ram; reference.io_overlap = false; reference.workers = 1; reference.cpu_scheduler = scheduler;
    auto const canonical = output / "reference.gplot";
    { Engine engine(canonical.string(), reference, false, initial_identity(requested)); engine.confirm_identity();
      require(engine.append(Members(raw)).accepted, "remote codec publication reference did not fit"); }
    args.target = output / "remote.gplot";
    auto const metrics = run_group(args, args.target, nullptr, requested, uint16_t(args.max_members), args.capacity, 0, backend);
    encoder->join();
    require(encoder->queued && completed_prefetch == 1, "codec publication did not run finite actual successor generation");
    auto const& counters = backend->pool_remote->counters;
    require(counters.calibration_windows.load() && counters.accepted_windows.load() && counters.accepted_chunks.load(),
        "remote final codec was not accepted through complete publication (probes " + std::to_string(counters.calibration_attempts.load()) +
        ", calibrated " + std::to_string(counters.calibration_windows.load()) + ", unavailable " + std::to_string(counters.unavailable_windows.load()) +
        ", declined " + std::to_string(counters.declined_windows.load()) + ", failures " + std::to_string(counters.failed_windows.load()) +
        "): " + backend->pool_remote->last_failure());
    require(metrics.members == args.max_members && contents(args.target) == contents(canonical),
        "accepted remote codec changed complete canonical publication");
    if (retained) print_metrics(args, metrics, *backend);
    else
    {
        auto replacement = pool_test::issue(certificates.path, "successor-worker", &ca);
        offered.tls = pool_test::tls(ca, replacement); offered.tls.timeout_ms = tls.timeout_ms;
        auto terminal = args;
        auto const terminal_tls = pool_test::tls(ca, pool_test::issue(certificates.path, "terminal-private-owner", &ca));
        terminal.pool_ca = terminal_tls.ca_file; terminal.pool_cert = terminal_tls.cert_file; terminal.pool_key = terminal_tls.key_file;
        terminal_private_singleton(terminal, directory.path);
        ssd_writer_publication(args, directory.path, offered);
        concurrent_writer_publication(args, directory.path, offered, false);
        auto const measured = directory.path / "measured"; fs::create_directory(measured);
        concurrent_writer_publication(args, measured, offered, true);
        failed_successor_publication(args, directory.path, worker, std::move(offered));
    }
}

void repartition_and_global_admission()
{
    using namespace grow_controller_test;
    Directory directory;
    pool_test::Directory certificates;
    auto ca = pool_test::issue(certificates.path, "owner-ca");
    auto certificate = pool_test::issue(certificates.path, "owner-host", &ca);
    auto tls = pool_test::tls(ca, certificate); tls.timeout_ms = 10000; tls.max_frame_bytes = 4096;
    grow_controller_test::Identity requested{PlotGroupParams(PlotGroupId(std::string(64, '7')), 18, 2, 0), {}};
    std::vector<std::array<uint8_t, 32>> ids;
    std::vector<std::vector<uint64_t>> raw;
    worker_detail::CpuLimit cpu(1);
    for (uint16_t member = 0; member < 4; ++member)
    {
        ids.push_back(requested.params.get_plot_params_for_index(member).get_plot_id().data());
        raw.push_back(worker_original_reference(18, 2, ids.back()));
    }
    auto const chunks = PlotGroupFile::getChunkCountForK(18);
    std::vector<std::vector<uint64_t>> symbols(raw.size(), std::vector<uint64_t>(size_t(chunks)));
    uint64_t single_work = 0;
    for (size_t member = 0; member < raw.size(); ++member)
    {
        for (auto value : raw[member]) ++symbols[member][size_t(value >> (18 + PlotGroupFile::PROOFS_PER_CHUNK_BITS))];
        for (auto count : symbols[member]) single_work = std::max(single_work, ChunkCodec::estimate_work(18, 0, count));
    }
    single_work = std::max(single_work, uint64_t(tls.max_frame_bytes));
    for (size_t member = 0; member + 1 < raw.size(); ++member)
    {
        uint64_t combined_work = 0;
        for (size_t chunk = 0; chunk < size_t(chunks); ++chunk)
            combined_work = std::max(combined_work,
                ChunkCodec::estimate_work(18, 0, symbols[member][chunk] + symbols[member + 1][chunk]));
        require(combined_work > single_work, "owner fixture does not distinguish grouped and singleton scratch");
    }

    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    options.tls.max_frame_bytes = 65536;
    options.lease_ms = options.worker_ms = 10000;
    RunningBroker broker(options);
    WorkerConfig offered; offered.broker = broker.server.endpoint(); offered.listen = {"127.0.0.1", 0};
    offered.tls = tls; offered.capacity = {2, 2, uint64_t(512) << 20, 0};
    offered.generation_threads = 1; offered.max_batch_members = 4; offered.max_task_bytes = single_work;
    // The fixture controls CPU contention through the scheduler below.
    offered.available_resources = pool_test::fixed_resources(offered.capacity);
    offered.cpu_scheduler = std::make_shared<CodecScheduler>(offered.capacity.cpu_threads);
    WorkerService worker(offered); worker.start();
    Arguments args; args.backend = "cpu"; args.workers = 2; args.pool_inflight = 1;
    args.max_ram = uint64_t(1) << 30; args.window = uint64_t(1) << 20;
    // Allow a refused batch and its singleton retries to share one slot with the other writer.
    args.pool_timeout_ms = 60000;
    args.pool_frame_bytes = tls.max_frame_bytes; args.pool_socket_timeout_ms = tls.timeout_ms;
    args.pool_broker = "127.0.0.1:" + std::to_string(offered.broker.port);
    args.pool_owner = "owner-repartition"; args.pool_ca = tls.ca_file; args.pool_cert = tls.cert_file; args.pool_key = tls.key_file;
    Backend backend; backend.cpu_scheduler = std::make_shared<CodecScheduler>(2);
    backend.initialize(args, requested, 0, false);
    {
        Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20};
        auto const serial = Backend::fresh_receive_bytes(args), ahead = Backend::contribution_read_ahead_bytes(args);
        auto const held = args.max_ram - serial;
        require(ahead && Backend::fresh_receive_grant(args, held + 1) == 0 &&
            Backend::fresh_receive_grant(args, held) == serial && Backend::fresh_receive_grant(args, held - ahead + 1) == serial &&
            Backend::fresh_receive_grant(args, held - ahead) == serial + ahead, "fresh receiver lost its serial or read-ahead RAM boundary");
        uint64_t const receiving = producer.pool_receive_bytes(0, raw.size());
        uint64_t const cache = MemberBatchHash::memory_bytes(raw.size());
        producer.budget = producer.fixed + backend.retained() + receiving + cache;
        require(producer.pool_hash_bytes(raw.size(), receiving, 0) == cache &&
                producer.pool_hash_bytes(raw.size(), receiving, 1) == 0,
            "optional hash cache exceeded the pooled batch grant");
    }
    auto client = backend.acquire_pool_client();
    // Warm the real measured policy. A subsequent grouped request is legal
    // under advertised generation RAM but cannot fit this worker's codec cap.
    for (unsigned attempt = 0; attempt < 4 && client->suggested_batch_members(18, 2, 4, pool::GenerationOutput::Contributions) == 1; ++attempt)
        client->contributions(18, 2, {&ids.front(), 1}, [](auto, auto, auto) {});
    require(client->suggested_batch_members(18, 2, 4, pool::GenerationOutput::Contributions) > 1,
        "owner fixture did not learn contribution batching");
    auto const before = client->stats();

    Config cfg; cfg.capacity_bytes = uint64_t(64) << 20; cfg.window_bytes = args.window;
    cfg.codec_bytes = uint64_t(8) << 20; cfg.checkpoint_bytes = 65536;
    cfg.memory_limit_bytes = args.max_ram; cfg.io_overlap = false; cfg.workers = 1; cfg.cpu_scheduler = backend.cpu_scheduler;
    auto const initial = initial_identity(requested);
    auto const reference = directory.path / "reference.gplot";
    { Engine engine(reference.string(), cfg, false, initial); engine.confirm_identity();
      require(engine.append(Members(raw)).accepted, "owner canonical reference did not fit"); }
    uint16_t const batch = uint16_t(raw.size());
    {
        Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20, 0};
        auto const encoded = producer.contribution_bytes(cfg, batch), packed = producer.packed_input_bytes(cfg, batch);
        require(producer.pool_receive_reservation(0, batch, &cfg, false, UINT64_MAX) == encoded &&
            producer.pool_receive_reservation(0, batch, &cfg, true, packed) == packed &&
            producer.pool_receive_reservation(0, batch, &cfg, true, packed - 1) == encoded &&
            producer.pool_receive_reservation(0, batch, nullptr, true, UINT64_MAX) == producer.pool_receive_bytes(0, batch),
            "independent work was priced with a different RAM reservation than its receive format");
    }
    std::array<std::unique_ptr<Construction>, 2> engines;
    std::array<std::unique_ptr<ExternalEngine::ContributionInput>, 2> inputs;
    std::array<fs::path, 2> paths;
    for (size_t destination = 0; destination < engines.size(); ++destination)
    {
        auto scratch = directory.path / ("scratch-" + std::to_string(destination)); fs::create_directory(scratch);
        paths[destination] = directory.path / ("output-" + std::to_string(destination) + ".gplot");
        ExternalConfig external{{{scratch.string(), uint64_t(256) << 20}}, 65536, 2};
        engines[destination] = std::make_unique<Construction>(paths[destination].string(), cfg, false, initial, "external", external);
        engines[destination]->confirm_identity();
        inputs[destination] = engines[destination]->external->prepare_contributions(batch,
            fragment_bound(requested.params) / sizeof(uint64_t));
        require(bool(inputs[destination]), "owner contribution reservation did not fit");
    }
    std::array<std::future<size_t>, 2> receiving;
    for (size_t destination = 0; destination < receiving.size(); ++destination)
        receiving[destination] = std::async(std::launch::async, [&, destination]
        {
            Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20, 0};
            producer.defer_pool_history = true;
            auto const admitted = producer.contribution_bytes(cfg, batch);
            auto const deferred_bytes = producer.contribution_range_capacity(batch) * sizeof(Producer::ContributionRange);
            require(admitted - ExternalEngine::contribution_input_memory_bytes(cfg, batch) - deferred_bytes ==
                producer.contribution_bytes(cfg, 1) - ExternalEngine::contribution_input_memory_bytes(cfg, 1),
                "serial receivers reserved transport buffers for every member");
            return producer.fill_contributions(*inputs[destination], 0, 0, admitted, "owner scratch fixture member ");
        });
    for (auto& future : receiving) require(future.get() == raw.size(), "owner repartition silently dropped a member");
    auto const stats = client->stats();
    require(stats.peak_generation_members > 1 && stats.failed_tasks > before.failed_tasks && backend.pool_retries.load(),
        "owner never recovered a refused grouped contribution");
    require(stats.peak_active_generation <= args.pool_inflight, "destinations exceeded the shared owner generation cap");
    require(stats.completed_contributions >= before.completed_contributions + inputs.size() * raw.size(),
        "owner repartition did not use separately fenced singleton tasks");
    for (size_t destination = 0; destination < engines.size(); ++destination)
    {
        auto& engine = *engines[destination];
        require(inputs[destination]->sealed() && engine.append(*inputs[destination], batch).accepted,
            "owner repartition did not seal an appendable exact membership");
        inputs[destination].reset();
        if (!destination)
        {
            auto const admitted = engine.memory_bytes(batch, false);
            engine.prepare_finish();
            auto const serial = engine.memory_bytes(batch, false);

            // Keep the TLS worker in its request parser before it can return
            // a first frame. The owner and the remote worker have separate CPU gates.
            grow_controller_test::Identity const peer{PlotGroupParams(PlotGroupId(std::string(64, '8')), 18, 2, 0), {}};
            std::future<Member> receiver;
            std::optional<CodecScheduler::Lease> pressure(std::in_place, offered.cpu_scheduler.get(), offered.cpu_scheduler->workers());
            receiver = std::async(std::launch::async, [&] { return backend.generate_pool(peer, 0, args); });
            auto const worker_waiting = [&]
            { auto const status = worker.status(); return status.accepted_tasks && status.active.cpu_threads; };
            auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!worker_waiting() && std::chrono::steady_clock::now() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            bool const receiving = receiver.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
            require(worker_waiting() && receiving, "the remote generation request did not wait before first output");

            auto const local_consumers = 1u + unsigned(packing_cpu_consumer(receiving, {}));
            auto const workers = backend.cpu_scheduler->workers() / local_consumers;
            auto const workspace = engine.packing_workspace(batch, false, admitted, workers);
            require(workspace > serial && workspace <= admitted, "a waiting remote receiver withheld the packer's CPU workspace");
            engine.set_workers(workers, batch, false, workspace);
            OrderedWriter writer([] {});
            writer.submit([&] { (void)engine.finish(); }).get();
            require(engine.external->stats().packing_workers == workers && workers > 1,
                "final packing did not use its wider worker grant");
            pressure.reset();
            require(receiver.get().size(), "the waiting receiver did not complete after packing");
        }
        else engine.finish();
        require(contents(paths[destination]) == contents(reference), "owner scratch repartition changed canonical publication");
    }
    // The newcomer can leave after a spare HDD is granted. The same receiver
    // must finish the single trial on an available worker, then append the
    // ordinary remainder with the original member indices.
    {
        auto const scratch = directory.path / "trial-scratch"; fs::create_directory(scratch);
        auto const path = directory.path / "trial.gplot";
        ExternalConfig external{{{scratch.string(), uint64_t(256) << 20}}, 65536, 2};
        ExternalEngine engine(path.string(), cfg, external, false, initial); engine.confirm_identity();
        Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20};
        for (uint16_t first : {0, 1})
        {
            uint16_t const count = first ? batch - first : 1;
            auto input = prepare_pool_contributions(engine, requested, count, cfg.capacity_bytes);
            require(input && producer.fill_contributions(*input, first, 0, producer.contribution_bytes(cfg, count),
                "scratch trial member ", nullptr, {}, 2, std::chrono::steady_clock::now(), first == 0) == count &&
                engine.append(*input, count).accepted, "spare scratch trial lost a member on the remaining worker");
        }
        engine.finish();
        require(contents(path) == contents(reference), "single-member trial and ordinary remainder changed the group");
    }
    // Even a single receiver without independent GPU batches can end up
    // with a legal joint grant on the path that just declined its trial.
    {
        RunningBroker tail_broker(options);
        auto fast_offer = offered;
        fast_offer.broker = tail_broker.server.endpoint();
        auto fast_cert = pool_test::issue(certificates.path, "owner-fast-tail", &ca);
        fast_offer.tls = pool_test::tls(ca, fast_cert);
        fast_offer.tls.timeout_ms = tls.timeout_ms; fast_offer.tls.max_frame_bytes = tls.max_frame_bytes;
        fast_offer.max_batch_members = 1;
        fast_offer.capacity.slots = 1;
        fast_offer.available_resources = pool_test::fixed_resources(fast_offer.capacity);
        WorkerService fast(fast_offer); fast.start();
        auto tail_args = args;
        tail_args.pool_timeout_ms = 10000;
        std::vector<WorkerTaskObservation> delivered;
        unsigned slow_joints = 0;
        Backend tail; tail.mode = "pool"; tail.cpu_scheduler = backend.cpu_scheduler;
        auto& settings = tail.pool_client_config;
        settings = backend.pool_client_config;
        settings.broker = fast_offer.broker; settings.owner_id = "owner-joint-tail";
        settings.generation_kind = pool::Kind::GenerateAny;
        settings.task_timeout_ms = tail_args.pool_timeout_ms;
        auto slow_cert = pool_test::issue(certificates.path, "owner-slow-tail", &ca);
        auto slow_tls = pool_test::tls(ca, slow_cert);
        slow_tls.timeout_ms = tls.timeout_ms; slow_tls.max_frame_bytes = tls.max_frame_bytes;
        pool::Listener peer({"127.0.0.1", 0}, slow_tls);
        pool::BrokerClient slow_control(fast_offer.broker, slow_tls), owner_control(fast_offer.broker, tls);
        pool::WorkerOffer slow;
        slow.endpoint = peer.endpoint(); slow.instance = pool::random_token();
        slow.compatibility = worker_compatibility(); slow.capabilities = pool::capability(pool::Kind::GenerateGpu);
        slow.capacity = {1, 1, uint64_t(256) << 20, 1024};
        slow.generation_profiles = {{pool::Kind::GenerateGpu, 18, 2, 1, {1, 1, uint64_t(64) << 20, 1024},
            uint64_t(64) << 20, 2}};
        auto const slow_id = pool::certificate_identity(slow_tls.cert_file);
        auto const fast_id = fast.status().identity;
        std::string const slow_path(64, 'c'), fast_path(64, 'b');
        settings.generation_path = [slow_id, slow_path, fast_path](auto const& route, auto const&, uint32_t)
        { return route.identity == slow_id ? slow_path : fast_path; };
        settings.generation_capacity_changed = [](auto, auto, auto const&) {};
        settings.observe = [&delivered](auto const& value) { delivered.push_back(value); };
        settings.selected = [slow_id, &slow_joints](auto const& value)
        {
            if (value.worker_identity == slow_id && value.work_units == 2) ++slow_joints;
        };
        auto tail_client = tail.acquire_pool_client();
        for (unsigned i = 0; i < 3; ++i)
            tail_client->contributions(18, 2, {&ids.front(), 1}, [](auto, auto, auto) {});
        slow_control.register_worker(slow);
        auto trial = std::async(std::launch::async, [&]
        {
            auto channel = pool_test::accept_peer(peer, 5000); require(bool(channel), "slow trial did not receive its signed request");
            auto frame = channel.receive(); pool::Reader reader(frame.payload); auto const lease = pool::read_lease(reader);
            require(frame.type == pool::Message::Work && lease.task.work_units == 1 &&
                slow_control.begin(lease, channel.peer_identity()), "slow trial did not start its singleton");
            pool::OwnerSession scope{lease.owner_id, lease.owner_session, lease.epoch, lease.owner_generation};
            pool::BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {slow_id, slow_path}};
            std::sort(paths.begin(), paths.end());
            require(owner_control.generation_paths(scope, paths) &&
                owner_control.decline_slow_transfer(lease, 90000000000ULL, options.lease_ms, slow_path),
                "broker did not record the slow scratch trial");
            slow_control.finish(lease);
            channel.close();
        });
        bool declined = false;
        try { tail_client->contributions(18, 2, {&ids.front(), 1}, [](auto, auto, auto) {}); }
        catch (pool::TransientTransport const&) { declined = true; }
        trial.get();
        require(declined && tail_client->independent_contribution_width(18, 2, 2, 1) == 1 &&
            tail_client->suggested_batch_members(18, 2, 2, pool::GenerationOutput::Contributions) == 2,
            "scratch fixture did not expose a joint-only pair after the slow trial");
        delivered.clear();
        auto const scratch = directory.path / "joint-tail-scratch"; fs::create_directory(scratch);
        auto const path = directory.path / "joint-tail.gplot";
        ExternalConfig external{{{scratch.string(), uint64_t(256) << 20}}, 65536, 2};
        ExternalEngine engine(path.string(), cfg, external, false, initial); engine.confirm_identity();
        Producer producer{requested, nullptr, tail, tail_args, tail_args.max_ram, uint64_t(64) << 20};
        auto input = prepare_pool_contributions(engine, requested, 2, cfg.capacity_bytes);
        require(input && producer.fill_contributions(*input, 0, 0, producer.contribution_bytes(cfg, 2),
            "joint tail member ", nullptr, {}, 1, std::chrono::steady_clock::now()) == 2 &&
            input->sealed() && engine.append(*input, 2).accepted, "joint tail did not recover before its deadline");
        require(producer.contribution_range_capacity(2) == 2 && !producer.contribution_range_capacity(1),
            "serial joint tail did not fund each possible deferred range");
        input.reset(); engine.finish();
        require(slow_joints == 1 && delivered.size() == 2, "joint tail was not withdrawn before sending Work");
        auto const jobs = owner_control.status({pool::StatusSection::Jobs});
        require(std::count_if(jobs.job_records.begin(), jobs.job_records.end(), [&](auto const& job)
        {
            return job.worker_identity == slow_id && job.worker_instance == slow.instance && job.work_units == 2 &&
                job.state == pool::JobState::Finished;
        }) == 1 && !jobs.queued && !jobs.granted && !jobs.running && !jobs.cancelled,
            "joint withdrawal retained a broker reservation");
        for (size_t i = 0; i < delivered.size(); ++i)
            require(delivered[i].worker_identity == fast_id && delivered[i].member_id_count == 1 &&
                delivered[i].member_ids[0] == ids[i], "joint tail changed or repeated an original plot ID");
        auto const exact = directory.path / "joint-tail-reference.gplot";
        { Engine expected(exact.string(), cfg, false, initial); expected.confirm_identity();
          require(expected.append(Members(raw).subspan(0, 2)).accepted, "joint tail reference did not fit"); }
        require(contents(path) == contents(exact), "joint tail changed canonical publication");
    }
    // Feed the next external group through the same asynchronous contribution
    // receiver as fill. Its full output writer stays fenced until the predecessor releases it.
    {
        auto target = ScratchRoot::inspect(directory.path); target.device = {"target", {"target"}, false, true};
        std::vector<ScratchRoot> scratch;
        for (std::string name : {"left", "right"})
        {
            auto const path = directory.path / name; fs::create_directory(path);
            auto root = ScratchRoot::inspect(path); root.device = {name, {name}, false, true};
            scratch.push_back(std::move(root));
        }
        ScratchPool pool(scratch, 0);
        require(pool.try_reserve_output(0, target, cfg.capacity_bytes) && pool.try_reserve_output(1, target, cfg.capacity_bytes),
            "successor test could not reserve both target files");
        pool.seal_recovery();
        require(pool.grant(0, cfg.capacity_bytes, cfg.capacity_bytes, mib, 2).has_value(), "old writer lost its scratch");
        auto old = pool.try_io(0);
        auto grant = pool.grant(1, cfg.capacity_bytes, cfg.capacity_bytes, mib, 2);
        require(old && grant && !pool.try_io(1), "same-output owners acquired two full writer leases");
        GroupSuccessor next(directory.path / "next-contributions.gplot", requested, batch, cfg.capacity_bytes, std::nullopt);
        next.io = pool.try_stage_io(1); require(bool(next.io), "disjoint successor staging was unavailable");
        next.engine = std::make_unique<Construction>(next.path.string(), cfg, false, initial, "external", grant);
        next.engine->confirm_identity(true);
        Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20};
        next.contribution_bytes = producer.contribution_bytes(cfg, batch);
        ControllerWake wake; std::atomic<bool> cancel{true};
        std::unique_ptr<ExternalEngine::ContributionInput> input;
        auto stopped = receive_successor_contributions(next, args, backend, producer.fixed, 0, wake, cancel, input);
        bool cancelled = false;
        try { (void)stopped.get(); } catch (std::exception const&) { cancelled = true; }
        input.reset();
        require(cancelled && !next.engine->external->committed_member_count(), "cancelled provisional input changed the successor");
        cancel.store(false);
        // Hold the predecessor's real writer lease while the normal speculative
        // receiver obtains and declines a signed grant, independent of disk speed.
        Backend refusing; refusing.mode = "pool"; refusing.cpu_scheduler = backend.cpu_scheduler;
        refusing.pool_client_config = backend.pool_client_config;
        refusing.pool_client_config.owner_id += "-refused-successor";
        bool refused = false;
        refusing.pool_client_config.admit_task = [&](WorkerTaskAdmission const& admission)
        {
            refused = !admission.local_fallback && admission.worker.identity == worker.status().identity &&
                admission.owner_id == refusing.pool_client_config.owner_id && !admission.broker_identity.empty();
            throw WorkerAdmissionRejected("declined provisional executor");
        };
        auto declined = receive_successor_contributions(next, args, refusing, producer.fixed, 0, wake, cancel, input);
        require(!declined.get().members && refused && old && next.io && !next.engine->external->committed_member_count(),
            "declined signed successor escaped its predecessor or retained a provisional member");
        input.reset();
        auto receiving = receive_successor_contributions(next, args, backend, producer.fixed, 0, wake, cancel, input);
        auto const received = receiving.get();
        require(received.members == batch && received.peak <= args.max_ram && !next.engine->external->committed_member_count(),
            "successor contributions did not finish privately inside the RAM bound");
        next.io.reset(); require(!pool.try_io(1), "received successor bypassed its predecessor's publication fence");
        old.reset(); auto writing = pool.try_io(1); require(bool(writing), "published predecessor kept the successor fenced");
        require(next.engine->append(*input, batch, true).accepted, "ordinary handoff rejected the sealed successor");
        input.reset(); next.engine->finish();
        require(contents(next.path) == contents(reference), "asynchronous external successor differs from the canonical group");
    }
    // Network receivers already own compact words; they do not pass through
    // CompactMemberBuilder, which alone populates the producer prefix cache.
    // Transfer a real prefetched group and then exercise the single-owner
    // append/prefetch loop that previously truncated an empty cache.
    auto const prefix_reference = directory.path / "packed-reference.gplot";
    { Engine engine(prefix_reference.string(), cfg, false, initial); engine.confirm_identity();
      require(engine.append(Members(raw).subspan(0, 3)).accepted, "packed owner reference did not fit"); }
    {
        auto const scratch = directory.path / "packed-scratch"; fs::create_directory(scratch);
        auto const path = directory.path / "packed-external.gplot";
        ExternalConfig external{{{scratch.string(), uint64_t(256) << 20}}, 65536, 2};
        ExternalEngine engine(path.string(), cfg, external, false, initial); engine.confirm_identity();
        Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20};
        require(!prepare_pool_input(engine, cfg, requested, 3, 1), "packed input bypassed the exact capacity probe");
        auto input = prepare_pool_input(engine, cfg, requested, 3, cfg.capacity_bytes);
        require(input && producer.fill_pool_input(*input, 0, 0, producer.packed_input_bytes(cfg, 3)) == 3 &&
            input->sealed() && engine.append(*input).accepted, "bounded packed scratch receive did not append");
        input.reset(); engine.finish();
        require(backend.pool_scratch_packed_members == 3 && contents(path) == contents(prefix_reference),
            "packed scratch changed the canonical group");
    }
    GroupPrefetch prefetched;
    Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20, 0};
    require(prefetch_group(prefetched, producer, requested, 0, 3, 0,
        "owner packed prefetch member ", [] { return false; }) == 3 && !prefetched.hash,
        "packed pool prefetch retained an unpopulated producer hash");
    std::vector<Member> incoming;
    std::unique_ptr<MemberBatchHash> hash;
    prefetched.take(incoming, hash, 3, 3);
    require(incoming.size() == 3 && !hash, "packed pool prefetch handoff lost its owning members");
    auto const transferred = directory.path / "packed-prefetch.gplot";
    { Engine engine(transferred.string(), cfg, false, initial); engine.confirm_identity();
      require(engine.append(incoming, hash.get()).accepted, "packed pool prefetch append did not fit"); }
    require(contents(transferred) == contents(prefix_reference), "packed prefetch changed canonical bytes");
    auto packed_args = args; packed_args.pool_owner = "owner-packed-prefetch";
    packed_args.batch = 2; packed_args.construction = "incremental";
    auto const packed = directory.path / "packed-pipeline.gplot";
    std::unique_ptr<Backend> packed_backend;
    auto const packed_result = run_group(packed_args, packed, nullptr, requested, 3, cfg.capacity_bytes, 0, packed_backend);
    require(packed_result.members == 3 && contents(packed) == contents(prefix_reference),
        "single-owner packed pipeline prefetch changed canonical publication");
}

void retained_terminal_grants(WorkerGenerationCapacity const& capacity)
{
    // No first grant with an ordinary continuation can reach the 40-unit
    // physical bound. Permit the exact, revalidated continuation on seven
    // writers only when the complete input roster is available.
    std::array<unsigned, 7> packed{3, 1, 1, 2, 3, 3, 1}, write{27, 21, 29, 26, 36, 31, 37};
    std::array<ExecutionReady, 7> ready;
    std::array<ExecutionLane, 7> lanes;
    std::array<TerminalGenerationBatch, 7> inputs{};
    for (size_t i = 0; i < lanes.size(); ++i)
    {
        auto& work = lanes[i].work;
        work.generation = packed[i]; work.cpu = 1; work.destination = write[i];
        work.batches = 1; work.known = work.io_overlap = true; lanes[i].destination = i;
        ready[i] = {i, 0, work.cpu + work.destination, true, uint16_t(packed[i]), false, work.generation};
        inputs[i] = {i, i, 1, 0, uint16_t(packed[i]), {}, {work.generation, work.cpu, 0, work.destination},
            ready[i].time_to_write};
    }
    require(capacity.slots == 1 && capacity.roster && capacity.roster->complete,
        "the authenticated terminal fixture lost its sole worker");
    GenerationSupply supply{capacity.slots, capacity.roster}; TerminalGenerationPlan saved;
    require(saved.choose(ready, lanes, {}, 7, 7, 1, supply, true, 1, 100) == 4 && !saved.count,
        "the single-grant fallback claimed an unvalidated terminal continuation");
    require(saved.choose(ready, lanes, inputs, 7, 7, 1, supply, true, 1, 100) == 6 && saved.count == 7,
        "the seven-writer plan did not attain the shorter durable bound");
    saved.grant(6, inputs[6].count);
    require(saved.next(std::span(inputs).first(6), std::span(ready).first(6), supply, 2) == 4,
        "the second necessary grant lost its qualified writer");
    inputs[3].writer = 99;
    require(!saved.next(std::span(inputs).first(6), std::span(ready).first(6), supply, 2),
        "a changed large cohort kept its old continuation");
}

void late_packed_capacity()
{
    using namespace grow_controller_test;
    pool_test::Directory certificates;
    auto ca = pool_test::issue(certificates.path, "packed-start-ca");
    auto certificate = pool_test::issue(certificates.path, "packed-start-host", &ca);
    auto tls = pool_test::tls(ca, certificate); tls.timeout_ms = 5000; tls.max_frame_bytes = 65536;
    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    RunningBroker broker(options);
    WorkerConfig offered; offered.broker = broker.server.endpoint(); offered.listen = {"127.0.0.1", 0};
    offered.tls = tls; offered.capacity = {1, 1, uint64_t(512) << 20, 0}; offered.generation_threads = 1;
    offered.available_resources = pool_test::fixed_resources(offered.capacity);
    WorkerService worker(offered);
    Arguments args; args.backend = "cpu"; args.pool_inflight = 2; args.pool_timeout_ms = 15000;
    args.pool_frame_bytes = tls.max_frame_bytes; args.max_ram = uint64_t(1) << 30;
    Backend backend; backend.mode = "pool"; backend.cpu_scheduler = std::make_shared<CodecScheduler>(2);
    auto& config = backend.pool_client_config; config.tls = tls; config.broker = offered.broker;
    config.owner_id = "packed-start-owner"; config.generation_kind = pool::Kind::GenerateCpu;
    config.max_active_generation = args.pool_inflight; config.task_timeout_ms = args.pool_timeout_ms;
    std::mutex mutex; std::vector<WorkerTaskObservation> receipts;
    config.observe = [&](auto const& value) { std::lock_guard lock(mutex); receipts.push_back(value); };
    std::function<void()> on_selected;
    config.selected = [&](auto const&) { if (on_selected) on_selected(); };
    auto client = backend.acquire_pool_client();
    auto empty = client->generation_capacity(18, 2);
    require(empty.roster && empty.roster->complete && !empty.slots, "packed owner did not start with an empty broker");
    grow_controller_test::Identity requested{PlotGroupParams(PlotGroupId(std::string(64, '7')), 18, 2, 0), {}};
    Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20};
    MemberBatchHash hash(3); std::vector<Member> members;
    auto filling = std::async(std::launch::async, [&] { return producer.fill_pool(members, 0, 3, 0, "", {}, nullptr, &hash, 2); });
    pool::BrokerClient control(offered.broker, tls);
    auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!control.status().queued && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    require(control.status().queued, "cold packed owner did not submit useful work");
    worker.start();
    require(filling.get() == 3 && members.size() == 3 && hash.size() == 3 && receipts.size() == 2 &&
        hash.digest_for(Members(members)) == members_digest(18, Members(members), nullptr, [] {}),
        "newly available packed capacity did not batch and hash the unsent pair");
    retained_terminal_grants(client->generation_capacity(18, 2));
    auto const canonical_packed = members_digest(18, Members(members), nullptr, [] {});
    worker_detail::CpuLimit cpu(1);
    for (unsigned i = 0; i < 3; ++i)
    {
        auto const id = requested.params.get_plot_params_for_index(uint16_t(i)).get_plot_id().data();
        auto const receipt = std::find_if(receipts.begin(), receipts.end(), [&](auto const& value) { return value.work_units == (i ? 2 : 1); });
        require(receipt != receipts.end() && receipt->member_id_count == receipt->work_units && receipt->member_ids[i ? i - 1 : 0] == id,
            "packed rescheduling changed the assigned plot IDs");
        std::vector<uint64_t> raw; auto view = members[i].view();
        for (size_t c = 0; c < PlotGroupFile::getChunkCountForK(18); ++c)
            for (auto value : view.region(c)) raw.push_back(value);
        require(raw == worker_original_reference(18, 2, id), "packed rescheduling changed ordered CPU-reference output");
    }
    {
        // A waiting independent receiver must fit with every extant byte grant.
        // Holding the last foreground CPU keeps the final digest on its receiver.
        uint64_t const held_bytes = producer.pool_receive_bytes(0, 3) + MemberBatchHash::memory_bytes(3);
        auto const full = producer.budget;
        producer.budget = producer.fixed + backend.retained() + 2 * held_bytes - 1;
        require(!producer.fits_waiting_receiver(0, 3, held_bytes), "independent receiver exceeded its RAM grant");
        ++producer.budget;
        require(producer.fits_waiting_receiver(0, 3, held_bytes), "independent receiver lost its exact RAM grant");
        producer.budget = full;
        std::atomic<bool> waiting{true}; producer.waiting_receiver = &waiting;
        {
            CodecScheduler::Lease foreground(backend.cpu_scheduler.get(), 1);
            auto check = std::async(std::launch::async, [&] { return producer.writer_can_hash(); });
            require(!check.get(), "handed a digest to a writer without spare CPU");
        }
        // Preserve an already computed prefix while the final authenticated pair
        // goes to the writer. A second real lease must finish before it resumes.
        std::vector<Member> handed;
        handed.push_back(backend.generate_pool(requested, 0, args));
        MemberBatchHash partial_hash(3); partial_hash.append(handed.front().view(), [] {});
        std::promise<void> selected, release;
        auto selected_future = selected.get_future(); auto resume = release.get_future().share();
        std::once_flag first_lease;
        on_selected = [&] { std::call_once(first_lease, [&]
        {
            selected.set_value();
            require(resume.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "handed receipt never resumed");
        }); };
        waiting.store(false);
        auto pair = std::async(std::launch::async, [&] { return producer.fill_pool(handed, 0, 3, held_bytes, "", {}, nullptr, &partial_hash); });
        require(selected_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "handed pair did not receive an authenticated grant");
        waiting.store(true); release.set_value();
        require(pair.get() == 2 && partial_hash.size() == 1, "receiver consumed or lost the final writer digest");
        on_selected = {}; producer.waiting_receiver = nullptr;
        std::promise<void> hashing, received_peer;
        auto hashing_future = hashing.get_future(); auto peer_done = received_peer.get_future().share();
        auto writer = std::async(std::launch::async, [&]
        {
            CodecScheduler::Lease cpu(backend.cpu_scheduler.get(), 1);
            bool started = false;
            return members_digest(18, Members(handed), &partial_hash, [&]
            {
                if (std::exchange(started, true)) return;
                hashing.set_value();
                require(peer_done.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "next receiver waited for writer hashing");
            });
        });
        require(hashing_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "writer did not resume its digest");
        grow_controller_test::Identity peer_identity{PlotGroupParams(PlotGroupId(std::string(64, '9')), 18, 2, 0), {}};
        auto peer_member = backend.generate_pool(peer_identity, 0, args); received_peer.set_value();
        require(peer_member.view().size() && writer.get() == hash.digest_for(Members(members)),
            "overlapping independent receipt changed the canonical writer digest");
    }
    // A successor hashes only with spare owner CPU. Its complete cache or
    // the ordinary writer fallback must bind the very same sealed members.
    std::atomic<bool> stop{false};
    std::future<std::unique_ptr<MemberBatchHash>> skipped;
    {
        CodecScheduler::Lease writer(backend.cpu_scheduler.get());
        skipped = std::async(std::launch::async, [&] { return producer.hash_pool_successor(members, stop); });
        require(skipped.wait_for(std::chrono::seconds(2)) == std::future_status::ready && !skipped.get(),
            "optional successor hash queued for the last foreground CPU");
    }
    unsigned checks = 0; args.cancelled = [&] { return ++checks == 3; };
    bool interrupted = false;
    try { (void)producer.hash_pool_successor(members, stop); }
    catch (Interrupted const&) { interrupted = true; }
    require(interrupted, "optional packed successor hash lost cancellation");
    args.cancelled = {};
    std::promise<void> started_hash, foreground_ready, release_foreground;
    auto foreground = std::async(std::launch::async, [&]
    {
        require(started_hash.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready,
            "successor did not start hashing its first member");
        CodecScheduler::Lease writer(backend.cpu_scheduler.get());
        foreground_ready.set_value();
        require(release_foreground.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready,
            "optional hash blocked the foreground permit");
    });
    bool first = true;
    args.cancelled = [&]
    {
        if (std::exchange(first, false))
        {
            started_hash.set_value();
            require(foreground_ready.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                "writer did not receive its reserved CPU during the optional hash");
        }
        return false;
    };
    GroupPrefetch partial; partial.capacity = 3; partial.ram_rollover = true;
    partial.hash = producer.hash_pool_successor(members, stop);
    release_foreground.set_value(); foreground.get(); args.cancelled = {};
    require(partial.hash && partial.hash->size() == 1, "CPU pressure discarded a completed successor digest prefix");
    partial.members = std::move(members);
    std::unique_ptr<MemberBatchHash> prefix;
    partial.take(members, prefix, 3, 3);
    size_t suffix_polls = 0, writer_polls = 0;
    (void)members_digest(18, Members(members).subspan(1), nullptr, [&] { ++suffix_polls; });
    require(prefix && members_digest(18, Members(members), prefix.get(), [&] { ++writer_polls; }) ==
        hash.digest_for(Members(members)) && writer_polls == suffix_polls,
        "writer reread the confirmed prefix or changed the canonical digest");
    interrupted = false;
    try { (void)members_digest(18, Members(members), prefix.get(), [] { throw Interrupted{}; }); }
    catch (Interrupted const&) { interrupted = true; }
    require(interrupted && prefix->digest_for(Members(members).subspan(0, 1)) == hash.digest_for(Members(members).subspan(0, 1)),
        "cancelling suffix hashing changed the accepted digest prefix");
    std::swap(members[0], members[1]);
    require(members_digest(18, Members(members), prefix.get(), [] {}) ==
        members_digest(18, Members(members), nullptr, [] {}), "writer trusted another member's digest prefix");
    std::swap(members[0], members[1]);
    GroupPrefetch split; split.capacity = 3; split.ram_rollover = true;
    split.members = std::move(members); split.hash = std::move(prefix);
    split.take(members, prefix, 1, 3);
    require(members.size() == 1 && !prefix && !split.hash && split.first == 1 && split.members.size() == 2,
        "short adoption exposed the original SHA state to a differently aligned batch");
    std::vector<Member> remainder;
    split.take(remainder, prefix, 2, 3);
    require(!prefix && remainder.size() == 2, "remaining members inherited another range's digest");
    for (auto& member : remainder) members.push_back(std::move(member));
    require(bool(hash.digest_for(Members(members))), "short adoption reordered the immutable member identities");
    for (uint16_t const cap : {4, 3, 2})
    {
        auto const count = std::min<size_t>(cap, members.size());
        auto const expected = members_digest(18, Members(members).subspan(0, count), nullptr, [] {});
        GroupPrefetch successor; successor.capacity = uint16_t(members.size()); successor.ram_rollover = true;
        successor.hash = producer.hash_pool_successor(members, stop);
        require(successor.hash && successor.hash->digest_for(Members(members)) == hash.digest_for(Members(members)),
            "spare CPU failed to prepare the complete ordinary packed digest");
        successor.members = std::move(members);
        std::unique_ptr<MemberBatchHash> adopted;
        successor.take(members, adopted, 3, cap);
        require(members.size() == count && bool(adopted) == (cap == 3) &&
            members_digest(18, Members(members), adopted.get(), [] {}) == expected,
            "changed RAM grant reused an unadmitted cache or changed its member digest");
    }
    auto second_cert = pool_test::issue(certificates.path, "packed-start-second", &ca);
    offered.tls = pool_test::tls(ca, second_cert); offered.tls.max_frame_bytes = tls.max_frame_bytes;
    WorkerService second(offered); second.start();
    Backend probing; probing.mode = "pool"; probing.cpu_scheduler = backend.cpu_scheduler;
    probing.pool_client_config = config; probing.pool_client_config.owner_id = "packed-probes-owner";
    std::promise<void> relief, release; auto resume = release.get_future().share();
    std::string held; bool relieved = false;
    probing.pool_client_config.selected = [&](auto const& task)
    {
        {
            std::lock_guard lock(mutex);
            if (!held.empty()) return;
            held = task.worker_identity;
        }
        require(resume.wait_for(std::chrono::seconds(10)) == std::future_status::ready, "first packed probe was never released");
    };
    probing.pool_client_config.observe = [&](auto const& task)
    {
        std::lock_guard lock(mutex);
        if (task.worker_identity != held && !std::exchange(relieved, true)) relief.set_value();
    };
    auto const roster = probing.acquire_pool_client()->generation_capacity(18, 2);
    require(roster.roster && roster.roster->complete && roster.roster->routes.size() == 2 && roster.slots == 2,
        "second compatible packed worker was unavailable");
    Producer competing{requested, nullptr, probing, args, args.max_ram, uint64_t(64) << 20};
    std::vector<Member> progress;
    auto filling_two = std::async(std::launch::async, [&]
    { return competing.fill_pool(progress, 0, 3, 0, "", {}, nullptr, nullptr, 2); });
    auto const concurrent = relief.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    release.set_value();
    require(filling_two.get() == 3 && concurrent, "a held first probe kept another compatible worker idle");
    // Train an exact delivery on the direct data route, then start a fresh
    // owner and add a third, unpriced worker. Use actual owner/worker receipts.
    auto settings = config;
    settings.selected = {}; settings.observe = {};
    settings.generation_path = [](auto const&, auto const&, uint32_t) { return std::string(64, 'b'); };
    settings.owner_id = "training-batch"; settings.ephemeral_owner = true; settings.max_active_generation = 3;
    auto admission = [&](WorkerService& service, WorkerControl operation)
    {
        auto const expected = service.control(operation);
        auto const end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (;;)
        {
            auto const status = control.status();
            if (std::any_of(status.worker_records.begin(), status.worker_records.end(), [&](auto const& row)
                { return row.identity == expected.identity && row.instance == expected.instance && row.admission == expected.admission; })) return;
            require(std::chrono::steady_clock::now() < end, "signed worker admission did not reach the broker");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    };
    admission(second, WorkerControl::Pause);
    std::array<std::array<uint8_t, 32>, 3> ids;
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = requested.params.get_plot_params_for_index(i).get_plot_id().data();
    {
        WorkerClient training(settings);
        for (unsigned i = 0; i < 2; ++i) training.generate_packed(18, 2, ids, [](auto const&, uint64_t) {});
    }
    admission(second, WorkerControl::Resume);
    auto third_cert = pool_test::issue(certificates.path, "packed-third", &ca);
    offered.tls = pool_test::tls(ca, third_cert); offered.tls.max_frame_bytes = tls.max_frame_bytes;
    WorkerService third(offered); third.start();

    auto const fast = worker.status().identity;
    std::promise<WorkerTaskObservation> first_grant; auto first_future = first_grant.get_future().share();
    std::promise<void> release_batch; auto batch_done = release_batch.get_future().share();
    std::once_flag initial_selection;
    std::vector<WorkerTaskObservation> delivered;
    settings.owner_id = "independent-batches";
    settings.selected = [&](auto const& value)
    {
        bool first = false;
        std::call_once(initial_selection, [&] { first = true; first_grant.set_value(value); });
        if (first) require(batch_done.wait_for(std::chrono::seconds(10)) == std::future_status::ready,
            "the independent packed batch never resumed");
    };
    settings.observe = [&](auto const& value) { std::lock_guard lock(mutex); delivered.push_back(value); };
    auto fenced_settings = settings; fenced_settings.owner_id = "changed-packed-worker"; fenced_settings.selected = {};
    std::vector<WorkerTaskObservation> fenced_receipts;
    fenced_settings.observe = [&](auto const& value) { fenced_receipts.push_back(value); };
    WorkerClient changed(fenced_settings);
    WorkerPackedRoute fenced_route; unsigned fenced_limit = 0;
    auto const fenced_capacity = changed.generation_capacity(18, 2);
    auto const priced_width = changed.packed_generation_width(18, 2, 3, 3, &fenced_route, &fenced_limit,
        std::chrono::steady_clock::now() + std::chrono::seconds(10));
    require(fenced_capacity.slots == 3 && priced_width == 3 && fenced_route.route.identity == fast,
        "the established route was not priced before withdrawing it");
    std::promise<void> pricing, other_sizing;
    auto price_started = pricing.get_future(); auto other_started = other_sizing.get_future().share();
    std::once_flag first_price;
    std::atomic<bool> grant_before_price{false};
    settings.generation_path = [&](auto const&, auto const&, uint32_t)
    {
        std::call_once(first_price, [&]
        {
            pricing.set_value();
            require(other_started.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "no independent pricing peer");
            grant_before_price = first_future.wait_for(std::chrono::milliseconds(75)) == std::future_status::ready;
        });
        return std::string(64, 'b');
    };
    Backend parallel; parallel.mode = "pool"; parallel.cpu_scheduler = backend.cpu_scheduler;
    parallel.pool_client_config = settings;
    auto const ready = parallel.acquire_pool_client()->generation_capacity(18, 2);
    require(ready.roster && ready.roster->complete && ready.roster->routes.size() == 3,
        "the third compatible worker did not join the authenticated roster");
    auto parallel_args = args; parallel_args.pool_inflight = 3;
    Producer established{requested, nullptr, parallel, parallel_args, args.max_ram, uint64_t(64) << 20};
    std::vector<Member> first_members, peer_members;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto first_task = std::async(std::launch::async, [&]
        { return established.fill_pool(first_members, 0, 3, 0, "", {}, nullptr, nullptr, 3, deadline); });
    bool const pricing_seen = price_started.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    grow_controller_test::Identity peer_ids{PlotGroupParams(PlotGroupId(std::string(64, '8')), 18, 2, 0), {}};
    Producer newcomer{peer_ids, nullptr, parallel, parallel_args, args.max_ram, uint64_t(64) << 20};
    auto peer_task = std::async(std::launch::async, [&]
        { other_sizing.set_value(); return newcomer.fill_pool(peer_members, 0, 3, 0, "", {}, nullptr, nullptr, 3, deadline); });
    auto first_ready = first_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    auto chosen = first_ready ? first_future.get() : WorkerTaskObservation{};
    if (!pricing_seen || grant_before_price || chosen.worker_identity != fast || chosen.work_units != 3)
    {
        release_batch.set_value(); first_task.get(); peer_task.get();
        throw std::runtime_error("an independent probe preempted the established exact packed batch");
    }
    bool const peer_finished = peer_task.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    release_batch.set_value();
    require(first_task.get() == 3 && peer_task.get() == 3 && peer_finished &&
        std::any_of(delivered.begin(), delivered.end(), [&](auto const& value)
            { return value.worker_identity == third.status().identity && value.work_units == 1; }),
        "a paid batch on the busy route suppressed a newly eligible worker's independent delivery");
    require(members_digest(18, Members(first_members), nullptr, [] {}) == canonical_packed,
        "the paid route changed the ordinary canonical packed digest");

    // Size from the same verified price, then retire its actual worker before
    // the request. No ID was sent under the earlier offer. Receive the three
    // originals as ordinary grants under their original deadline.
    settings.selected = {}; settings.owner_id = "limited-packed-owner";
    settings.max_active_generation = 1;
    {
        WorkerClient serial(settings);
        WorkerPackedRoute route; unsigned singles = 0;
        require(serial.packed_generation_width(18, 2, 3, 3, &route, &singles, deadline) == 1,
            "one owner receiver claimed an independent packed batch");
    }
    settings.max_active_generation = 3; delivered.clear();
    // Isolate the already measured worker from the now-paid workers using a
    // new route fingerprint for each worker, as on an owner interface change.
    settings.generation_path = [fast](auto const& route, auto const&, uint32_t)
        { return std::string(64, route.identity == fast ? 'b' : 'c'); };
    Backend constrained; constrained.mode = "pool"; constrained.cpu_scheduler = parallel.cpu_scheduler;
    constrained.pool_client_config = settings; constrained.pool_client_config.owner_id = "constrained-paid-batch";
    Producer constrained_producer{requested, nullptr, constrained, parallel_args, args.max_ram, uint64_t(64) << 20};
    constrained_producer.budget = constrained_producer.fixed + constrained.retained() +
        constrained_producer.pool_receive_bytes(0, 3) - 1;
    std::vector<Member> limited;
    auto count = constrained_producer.fill_pool(limited, 0, 3, 0, "", {}, nullptr, nullptr, 3, deadline);
    require(count && !delivered.empty() && delivered.front().work_units == 1 &&
        constrained_producer.peak <= constrained_producer.budget,
        "an unfunded exact width committed its unpriced remainder or exceeded owner RAM");
    constrained_producer.budget = args.max_ram;
    if (count < 3) constrained_producer.fill_pool(limited, 0, 3, 0, "", {}, nullptr, nullptr, 3, deadline);
    require(members_digest(18, Members(limited), nullptr, [] {}) == canonical_packed,
        "the smaller receive grant did not preserve the canonical member set");

    admission(worker, WorkerControl::Pause);
    changed.generate_packed(18, 2, ids, [](auto const&, uint64_t) {}, {}, {},
        std::chrono::steady_clock::now() + std::chrono::seconds(10), &fenced_route);
    require(fenced_receipts.size() == ids.size(), "withdrawing a priced worker issued unmeasured wide work elsewhere");
    for (size_t i = 0; i < ids.size(); ++i)
        require(fenced_receipts[i].worker_identity != fast && fenced_receipts[i].work_units == 1 &&
            fenced_receipts[i].member_id_count == 1 && fenced_receipts[i].member_ids[0] == ids[i],
            "a changed packed grant lost or duplicated an ordered member");

    // Only the first worker has confirmed this pair and triple on the owner's
    // path. A second owner reserves it between pricing and the real grant.
    admission(third, WorkerControl::Pause); admission(second, WorkerControl::Pause);
    admission(worker, WorkerControl::Resume);
    auto calibrated = settings;
    calibrated.generation_path = [](auto const&, auto const&, uint32_t) { return std::string(64, 'd'); };
    calibrated.owner_id = "tail-prices"; calibrated.selected = {}; calibrated.observe = {};
    {
        WorkerClient training(calibrated);
        for (unsigned width : {3u, 3u, 2u, 2u})
            training.generate_packed(18, 2, std::span(ids).first(width), [](auto const&, uint64_t) {});
    }
    for (unsigned mode : {0u, 3u, 2u, 1u})
    {
        bool const stop_on_decline = mode == 0, expire_on_decline = mode == 3;
        unsigned const receivers = mode == 2 ? 2 : 1;
        auto trial = calibrated;
        // Each completion test starts with an unpriced alternative. The two
        // cancelled cases leave no delivery sample on their worker.
        auto& other = mode == 1 ? third : second;
        if (mode == 1) admission(second, WorkerControl::Pause);
        admission(other, WorkerControl::Resume);
        auto competing = control.open_owner("other-tail-owner-" + std::to_string(mode));
        pool::Task hold; hold.task_id = "competing"; hold.sequence = 1; hold.kind = pool::Kind::GenerateCpu;
        hold.compatibility = worker_compatibility(); hold.k = 18; hold.strength = 2; hold.resources = {1,1,1,0};
        std::optional<pool::Lease> held;
        std::promise<void> prefix, suffix, resume;
        auto prefix_at = prefix.get_future().share(), suffix_at = suffix.get_future().share(), release = resume.get_future().share();
        std::atomic<unsigned> visits{0}; std::atomic<bool> stop{false}, lost_triple{false};
        std::thread::id producer_thread;
        trial.owner_id = "tail-reshape-" + std::to_string(mode);
        trial.generation_path = [&](auto const& route,auto const&,uint32_t)
        {
            if (route.identity == fast)
            {
                unsigned const check = ++visits;
                if (check == 2)
                {
                    admission(other, WorkerControl::Pause);
                    held = control.acquire(competing, hold);
                    require(held && held->worker_identity == fast, "competing owner did not acquire the priced worker");
                    admission(other, WorkerControl::Resume);
                }
                // The async prefix also checks its path. It must reach its
                // signed grant before the producer prices the suffix.
                if (receivers == 2 && lost_triple && std::this_thread::get_id() == producer_thread)
                    require(prefix_at.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                        "missing prefix grant during independent suffix pricing");
            }
            return std::string(64, 'd');
        };
        std::vector<WorkerTaskObservation> grants, successes;
        std::once_flag first_single;
        trial.selected = [&](auto const& value)
        {
            { std::lock_guard lock(mutex); grants.push_back(value); }
            if (value.work_units == 3 && value.worker_identity != fast) lost_triple = true;
            if (value.work_units == 3 && stop_on_decline) { stop = true; return; }
            if (value.work_units == 3 && expire_on_decline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            if (value.work_units == 1) std::call_once(first_single,[&]
            {
                auto same = control.acquire(competing,hold);
                require(held && same && same->token == held->token, "a batch retry preempted another owner's grant");
                control.cancel(competing,hold.task_id,hold.attempt); prefix.set_value();
                require(release.wait_for(std::chrono::seconds(10)) == std::future_status::ready, "prefix gate did not resume");
            });
            if (value.work_units == 2 && value.worker_identity == fast)
            {
                suffix.set_value();
                require(release.wait_for(std::chrono::seconds(10)) == std::future_status::ready, "suffix gate did not resume");
            }
        };
        trial.observe = [&](auto const& value) { std::lock_guard lock(mutex); successes.push_back(value); };
        Backend tails; tails.mode = "pool"; tails.cpu_scheduler = backend.cpu_scheduler; tails.pool_client_config = trial;
        auto local_args = args; local_args.pool_inflight = receivers; local_args.command = "fill";
        if (expire_on_decline) local_args.pool_timeout_ms = 1000;
        Producer tail{requested,nullptr,tails,local_args,args.max_ram,uint64_t(64)<<20};
        auto cli = tails.acquire_pool_client();
        require(cli->generation_capacity(18,2).slots == 2, "missing eligible workers before pricing the suffix");
        std::vector<Member> output; MemberBatchHash digest(3);
        auto future = std::async(std::launch::async,[&] {
            producer_thread = std::this_thread::get_id();
            return tail.fill_pool(output,0,3,0,"",{},&stop,&digest,3,
                std::chrono::steady_clock::now()+std::chrono::seconds(10),receivers);
        });
        if (stop_on_decline || expire_on_decline)
        {
            bool cancelled = false;
            try { (void)future.get(); } catch (std::exception const&) { cancelled = true; }
            auto same = control.acquire(competing, hold);
            require(cancelled && (stop || expire_on_decline) && held && same && same->token == held->token &&
                grants.size() == 1 && successes.empty() && output.empty(),
                "a stopped or expired paid decline issued more Work or exposed a provisional member");
            control.cancel(competing,hold.task_id,hold.attempt);
            continue;
        }
        bool const started = prefix_at.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        bool const overlap = started && suffix_at.wait_for(receivers > 1 ? std::chrono::milliseconds(2000) :
            std::chrono::milliseconds(0)) == std::future_status::ready;
        auto const live = control.status({});
        resume.set_value();
        require(future.get() == 3, "the ordinary producer did not complete the three repriced members");
        require(started, "the repriced prefix did not reach its signed grant");
        require(!grants.empty() && grants.front().work_units == 3 && grants.front().worker_identity != fast,
            "the first signed triple did not lose its priced worker");
        require(overlap == (receivers == 2) && live.granted == receivers && !live.running &&
            cli->stats().peak_active_generation == receivers, "the packed suffix exceeded or failed to use the funded receivers");
        require(digest.digest_for(Members(output)) == canonical_packed && !successes.empty(),
            "repricing changed ordered canonical packed bytes");
        if (receivers == 2)
        {
            auto pair = std::ranges::find_if(successes,[&](auto const& item){return item.worker_identity==fast && item.work_units==2;});
            auto one = std::ranges::find_if(successes,[&](auto const& item){return item.worker_identity!=fast && item.work_units==1;});
            require(successes.size() == 2 && one != successes.end() && pair != successes.end() &&
                one->member_ids[0] == ids[0] && pair->member_ids[0] == ids[1] && pair->member_ids[1] == ids[2],
                "actual signed retries did not cover the original prefix and priced suffix exactly once");
        }
    }

}

void owner_broker_restart()
{
    using namespace grow_controller_test;
    Directory directory;
    pool_test::Directory certificates;
    auto ca = pool_test::issue(certificates.path, "restart-ca");
    auto certificate = pool_test::issue(certificates.path, "restart-host", &ca);
    auto tls = pool_test::tls(ca, certificate); tls.timeout_ms = 500; tls.max_frame_bytes = 4096;
    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    options.tls.max_frame_bytes = 65536;
    options.lease_ms = options.worker_ms = 3000;
    auto broker = std::make_unique<RunningBroker>(options);
    options.listen = broker->server.endpoint();
    WorkerConfig offered; offered.broker = options.listen; offered.listen = {"127.0.0.1", 0};
    offered.tls = tls; offered.capacity = {2, 2, uint64_t(512) << 20, 0}; offered.generation_threads = 1;
    offered.available_resources = pool_test::fixed_resources(offered.capacity);
    WorkerService worker(offered); worker.start();
    grow_controller_test::Identity requested{PlotGroupParams(PlotGroupId(std::string(64, '6')), 18, 2, 0), {}};
    Arguments args; args.backend = "cpu"; args.workers = 2; args.pool_inflight = 2;
    args.max_ram = uint64_t(1) << 30; args.window = uint64_t(1) << 20;
    args.pool_frame_bytes = tls.max_frame_bytes; args.pool_timeout_ms = 5000; args.pool_socket_timeout_ms = tls.timeout_ms;
    args.pool_broker = "127.0.0.1:" + std::to_string(options.listen.port);
    args.pool_owner = "owner-restart"; args.pool_ca = tls.ca_file; args.pool_cert = tls.cert_file; args.pool_key = tls.key_file;
    Backend backend; backend.cpu_scheduler = std::make_shared<CodecScheduler>(2);
    backend.initialize(args, requested, 0, false);
    (void)backend.generate_pool(requested, 0, args); // Establish the old epoch and a reusable control channel.
    Config cfg; cfg.capacity_bytes = uint64_t(64) << 20; cfg.window_bytes = args.window;
    cfg.codec_bytes = uint64_t(8) << 20; cfg.checkpoint_bytes = 65536; cfg.memory_limit_bytes = args.max_ram;
    cfg.io_overlap = false; cfg.workers = 1; cfg.cpu_scheduler = backend.cpu_scheduler;
    auto const initial = initial_identity(requested);
    worker_detail::CpuLimit cpu(1);
    std::vector<std::vector<uint64_t>> expected;
    for (uint16_t member = 0; member < 2; ++member)
        expected.push_back(worker_original_reference(18, 2,
            requested.params.get_plot_params_for_index(member).get_plot_id().data()));
    auto const raw_reference = directory.path / "restart-raw-reference.gplot";
    { Engine engine(raw_reference.string(), cfg, false, initial); engine.confirm_identity();
      require(engine.append(Members(expected).subspan(0, 1)).accepted, "restart raw reference did not fit"); }
    auto restart_after_retries = [&](auto& task, uint64_t before)
    {
        // A refused connection can take a full socket timeout. Bring the
        // broker back after two observed retries with the task still pending.
        auto const until = std::chrono::steady_clock::now() + std::chrono::milliseconds(args.pool_timeout_ms);
        while (backend.pool_retries.load() < before + 2 && std::chrono::steady_clock::now() < until &&
            task.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout) {}
        bool const pending = backend.pool_retries.load() >= before + 2 &&
            task.wait_for(std::chrono::seconds(0)) == std::future_status::timeout;
        broker = std::make_unique<RunningBroker>(options);
        return pending;
    };
    uint64_t const raw_retries = backend.pool_retries.load();
    broker.reset();
    auto raw = std::async(std::launch::async, [&] { return backend.generate_pool(requested, 0, args); });
    require(restart_after_retries(raw, raw_retries), "raw owner did not stay pending across two broker retries");
    require(raw.wait_for(std::chrono::seconds(8)) == std::future_status::ready,
        "raw owner did not recover within its original task deadline");
    std::vector<Member> member; member.push_back(raw.get());
    auto const raw_path = directory.path / "restart-raw.gplot";
    { Engine engine(raw_path.string(), cfg, false, initial); engine.confirm_identity();
      require(engine.append(member).accepted, "restarted raw owner append did not fit"); }
    require(contents(raw_path) == contents(raw_reference), "broker restart changed packed-member publication");

    auto scratch = directory.path / "restart-scratch"; fs::create_directory(scratch);
    auto const contribution_path = directory.path / "restart-contributions.gplot";
    ExternalConfig external{{{scratch.string(), uint64_t(128) << 20}}, 65536, 2};
    ExternalEngine engine(contribution_path.string(), cfg, external, false, initial); engine.confirm_identity();
    auto input = engine.prepare_contributions(2, fragment_bound(requested.params) / sizeof(uint64_t));
    require(bool(input), "restart contribution reservation did not fit");
    uint64_t const contribution_retries = backend.pool_retries.load();
    broker.reset();
    auto contribution = std::async(std::launch::async, [&]
    {
        Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20, 0};
        producer.defer_pool_history = true;
        return producer.fill_contributions(*input, 0, 0, producer.contribution_bytes(cfg, 2), "restart member ");
    });
    require(restart_after_retries(contribution, contribution_retries),
        "contribution owner did not stay pending across two broker retries");
    require(contribution.wait_for(std::chrono::seconds(8)) == std::future_status::ready && contribution.get() == 2,
        "contribution owner did not recover its complete membership");
    require(engine.append(*input).accepted, "restarted contribution append did not fit"); input.reset(); engine.finish();
    auto const contribution_reference = directory.path / "restart-contributions-reference.gplot";
    { Engine reference(contribution_reference.string(), cfg, false, initial); reference.confirm_identity();
      require(reference.append(Members(expected)).accepted, "restart contribution reference did not fit"); }
    require(contents(contribution_path) == contents(contribution_reference), "broker restart changed contribution publication");

    auto invalid_args = args; invalid_args.pool_owner = "owner-permanent-error";
    invalid_args.pool_ca = (directory.path / "missing-ca.crt").string();
    Backend invalid; invalid.cpu_scheduler = backend.cpu_scheduler; invalid.initialize(invalid_args, requested, 0, false);
    auto permanent = std::async(std::launch::async, [&]
    { try { (void)invalid.generate_pool(requested, 0, invalid_args); return false; } catch (std::exception const&) { return true; } });
    require(permanent.wait_for(std::chrono::seconds(1)) == std::future_status::ready && permanent.get(),
        "permanent TLS configuration failure entered the transient retry loop");
    broker.reset();
    auto deadline_args = args; deadline_args.pool_timeout_ms = 200;
    std::atomic<bool> stop{false};
    auto expired = std::async(std::launch::async, [&]
    { try { (void)backend.generate_pool(requested, 0, deadline_args, &stop); return false; } catch (std::exception const&) { return true; } });
    bool const bounded = expired.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    stop.store(true); // Also drain safely if a regression extends the deadline.
    require(expired.get() && bounded, "transient owner retry extended its original absolute deadline");
}

void packed_singleton_reoffer()
{
    using namespace grow_controller_test;
    using Clock = std::chrono::steady_clock;
    constexpr uint8_t k = 18, strength = 2;
    pool_test::Directory certificates;
    auto ca = pool_test::issue(certificates.path, "packed-reoffer-ca");
    auto owner_cert = pool_test::issue(certificates.path, "packed-reoffer-owner", &ca);
    auto fast_cert = pool_test::issue(certificates.path, "packed-reoffer-fast", &ca);
    auto slow_cert = pool_test::issue(certificates.path, "packed-reoffer-slow", &ca);
    auto tls = pool_test::tls(ca, owner_cert); tls.timeout_ms = 3000;
    auto worker_tls = [&](pool_test::Identity const& cert)
    {
        auto settings = pool_test::tls(ca, cert);
        settings.timeout_ms = tls.timeout_ms; settings.worker_task_timeout_ms = 10000;
        return settings;
    };
    auto fast_tls = worker_tls(fast_cert), slow_tls = worker_tls(slow_cert);
    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    RunningBroker broker(options);
    auto const endpoint = broker.server.endpoint();
    pool::Listener fast_peer({"127.0.0.1", 0}, fast_tls), slow_peer({"127.0.0.1", 0}, slow_tls);
    pool::BrokerClient fast_control(endpoint, fast_tls), slow_control(endpoint, slow_tls);
    auto offer = [](pool::Endpoint const& address)
    {
        pool::WorkerOffer result; result.endpoint = address; result.instance = pool::random_token();
        result.compatibility = worker_compatibility(); result.capabilities = pool::capability(pool::Kind::GenerateGpu);
        result.capacity = {1, 1, uint64_t(256) << 20, 1024};
        result.generation_profiles = {{pool::Kind::GenerateGpu, k, strength, 1, result.capacity, 0, 1}};
        return result;
    };
    auto const fast = offer(fast_peer.endpoint()), slow = offer(slow_peer.endpoint());
    fast_control.register_worker(fast);

    grow_controller_test::Identity requested{PlotGroupParams(PlotGroupId(std::string(64, '5')), k, strength, 0), {}};
    auto const plot_id = requested.params.get_plot_params_for_index(0).get_plot_id().data();
    auto const expected = worker_original_reference(k, strength, plot_id);
    std::vector<uint32_t> boundaries;
    std::vector<uint64_t> words;
    PackedMemberValidation validation;
    WorkerConfig local_settings; local_settings.capacity = {1, 1, uint64_t(256) << 20, 0};
    local_settings.available_resources = pool_test::fixed_resources(local_settings.capacity);
    WorkerService reference(local_settings);
    auto const local_offer = reference.local_generation_offer(k, strength, 1);
    auto const local_resources = local_offer.grant(k, strength, 1, local_offer.capacity.host_bytes);
    require(local_resources.slots, "packed reoffer fixture has no private singleton grant");
    {
        reference.generate_local(k, strength, plot_id, [&](PackedFragmentTile const& tile, uint64_t count)
        {
            require(count == expected.size(), "packed reoffer reference changed its member size");
            if (!tile.boundaries.empty()) { boundaries.assign(tile.boundaries.begin(), tile.boundaries.end()); validation = tile.validation; }
            words.insert(words.end(), tile.words.begin(), tile.words.end());
        }, {}, pool::Kind::GenerateCpu);
    }
    auto begin = [&](pool::Channel& channel, pool::BrokerClient& control)
    {
        auto frame = channel.receive(); pool::Reader body(frame.payload); auto const lease = pool::read_lease(body);
        require(frame.type == pool::Message::Work && lease.task.generation_output == pool::GenerationOutput::Packed &&
            lease.task.work_units == 1, "packed reoffer fixture did not receive a singleton");
        auto const timeout = body.u32();
        require(timeout && body.u8() == 1 && body.u8() == k && body.u8() == strength && body.u16() == 1 &&
            std::ranges::equal(body.bytes(32), plot_id) && control.begin(lease, channel.peer_identity()),
            "packed reoffer lost the original plot ID or request shape");
        body.finish(); return std::pair{lease, timeout};
    };
    // These frame kinds match the worker's packed stream.
    enum class PackedFrame : uint8_t { Prelude = 1, Boundaries, Words };
    auto send_words = [](pool::Channel& channel, std::span<uint64_t const> payload)
    {
        pool::Writer frame(channel.max_frame_bytes());
        frame.u8(uint8_t(PackedFrame::Words)); frame.u32(uint32_t(payload.size())); frame.words(payload);
        channel.send(pool::Message::Data, frame.data());
    };
    auto send_prelude = [&](pool::Channel& channel)
    {
        auto const frame_bytes = channel.max_frame_bytes();
        pool::Writer frame(frame_bytes); frame.u8(uint8_t(PackedFrame::Prelude)); frame.u64(expected.size());
        frame.u64(validation.checked_count); frame.u32(validation.flags); frame.u64(boundaries.size());
        channel.send(pool::Message::Data, frame.data());
        auto pending = std::span(boundaries);
        while (!pending.empty())
        {
            auto const part = pending.first(std::min<size_t>(pending.size(), (frame_bytes - 16) / sizeof(uint32_t)));
            pool::Writer window(frame_bytes);
            window.u8(uint8_t(PackedFrame::Boundaries)); window.u32(uint32_t(part.size()));
            for (auto const offset : part) window.u32(offset);
            channel.send(pool::Message::Data, window.data()); pending = pending.subspan(part.size());
        }
    };
    auto complete = [&](std::promise<void>* started = nullptr)
    {
        return std::async(std::launch::async, [&, started]
        {
            auto channel = pool_test::accept_peer(fast_peer, 10000); require(bool(channel), "measured worker did not receive its packed request");
            auto const [lease, timeout] = begin(channel, fast_control);
            if (started) started->set_value();
            send_prelude(channel);
            auto pending = std::span(words);
            while (!pending.empty())
            {
                auto const part = pending.first(std::min<size_t>(pending.size(), (channel.max_frame_bytes() - 16) / sizeof(uint64_t)));
                send_words(channel, part); pending = pending.subspan(part.size());
            }
            pool::Writer end(channel.max_frame_bytes());
            if (channel.generation_timing()) { end.u64(1); end.u64(0); end.u32(1); }
            fast_control.finish(lease); channel.send(pool::Message::End, end.data());
            return std::pair{lease, timeout};
        });
    };
    slow_control.register_worker(slow);
    auto const slow_id = pool::certificate_identity(slow_tls.cert_file);
    auto const fast_id = pool::certificate_identity(fast_tls.cert_file);
    for (bool cancelled : {false, true})
    {
        slow_control.worker_admission(slow.instance, pool::WorkerAdmission::Paused);
        std::vector<WorkerTaskObservation> deliveries;
        auto progress = std::make_shared<ProgressRegistry>();
        bool testing = false;
        uint64_t discarded_bytes = 0;
        unsigned replacement_grants = 0;
        std::atomic<bool> private_ready{false};
        unsigned private_grants = 0;
        Backend backend; backend.mode = "pool"; backend.cpu_scheduler = std::make_shared<CodecScheduler>(2); backend.progress = progress;
        auto& settings = backend.pool_client_config;
        settings.broker = endpoint; settings.tls = tls; settings.owner_id = cancelled ? "packed-stop" : "packed-move";
        settings.generation_kind = pool::Kind::GenerateAny; settings.cpu_scheduler = backend.cpu_scheduler;
        settings.packed_receive_overlap = true;
        settings.generation_capacity_changed = [](auto, auto, auto const&) {};
        settings.generation_path = [slow_id](auto const& route, auto const&, uint32_t)
        { return std::string(64, route.identity == slow_id ? 'c' : 'b'); };
        settings.acquire_private_generation = [&](auto, auto, auto, auto, auto const&, bool,
                                                   WorkerClientConfig::DeferPrivate const& defer) -> std::unique_ptr<WorkerLocalGrant>
        {
            if (!private_ready || (defer && defer(std::chrono::seconds(6)))) return {};
            ++private_grants;
            auto grant = std::make_unique<WorkerLocalGrant>();
            grant->service = &reference; grant->resources = local_resources; return grant;
        };
        settings.observe = [&](auto const& value) { deliveries.push_back(value); };
        settings.selected = [&](auto const& value)
        {
            if (!testing || value.worker_identity != fast_id) return;
            discarded_bytes = progress->received_bytes.load(); ++replacement_grants;
        };
        Arguments args; args.command = "fill"; args.pool_inflight = 1; args.pool_timeout_ms = 8000;
        args.max_ram = uint64_t(1) << 30; args.pool_frame_bytes = tls.max_frame_bytes;
        auto training = complete();
        (void)backend.generate_pool(requested, 0, args);
        (void)training.get();
        auto client = backend.acquire_pool_client();
        auto const before = client->stats();
        auto const members = backend.pool_members.load();
        deliveries.clear(); progress->received_bytes = 0;
        testing = true;
        slow_control.worker_admission(slow.instance, pool::WorkerAdmission::Accepting);

        std::atomic<bool> stop{false};
        std::promise<void> retry_started;
        auto const retry_begun = retry_started.get_future();
        auto slow_transfer = std::async(std::launch::async, [&]
        {
            auto channel = pool_test::accept_peer(slow_peer, 5000); require(bool(channel), "owner skipped the unmeasured packed route");
            auto const [lease, timeout] = begin(channel, slow_control);
            private_ready.store(!cancelled);
            send_prelude(channel);
            std::array<uint64_t, 512> partial{};
            auto const prelude_bytes = boundaries.size() * sizeof(uint32_t);
            auto const until = Clock::now() + std::chrono::seconds(4);
            bool withdrawn = false, sent = false;
            while (Clock::now() < until)
            {
                if (cancelled && sent && !stop.load())
                {
                    while (progress->received_bytes.load() <= prelude_bytes && Clock::now() < until)
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    require(progress->received_bytes.load() > prelude_bytes, "cancel fixture did not receive its first word tile");
                    stop.store(true);
                }
                auto const status = slow_control.status({pool::StatusSection::Jobs});
                if (std::ranges::any_of(status.job_records, [&](auto const& job)
                    { return job.owner_id == lease.owner_id && job.worker_instance == slow.instance &&
                        job.state == pool::JobState::Cancelled; }))
                { withdrawn = true; break; }
                if (stop.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); continue; }
                if (sent) std::this_thread::sleep_for(std::chrono::milliseconds(300));
                try { send_words(channel, partial); }
                catch (pool::TransientTransport const&) {} // The control cancellation can follow the closed data channel.
                sent = true;
            }
            bool const retried_while_withdrawn = !cancelled && withdrawn &&
                retry_begun.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
            slow_control.finish(lease);
            require(withdrawn && (!cancelled || progress->received_bytes.load() > prelude_bytes),
                "the paced packed transfer was not withdrawn after partial payload");
            require(cancelled || retried_while_withdrawn, "local fallback beat a ready preferred GPU while the old lease was still withdrawing");
            return std::pair{lease, timeout};
        });
        decltype(complete()) replacement;
        if (!cancelled) replacement = complete(&retry_started);
        WorkerGenerationWindow window{Clock::now() + std::chrono::seconds(2), 1};
        auto receipt = std::make_shared<WorkerGenerationProgress>(1);
        receipt->admit(0, 1); window.receipt = {receipt, 0};
        Producer producer{requested, nullptr, backend, args, args.max_ram, uint64_t(64) << 20};
        std::vector<Member> output;
        bool interrupted = false;
        try { (void)producer.fill_pool(output, 0, 1, 0, "", {}, &stop, nullptr, 1, window); }
        catch (std::exception const&) { if (!cancelled || !stop) throw; interrupted = true; }
        auto const [original, original_timeout] = slow_transfer.get();
        auto const after = client->stats();
        if (cancelled)
        {
            require(interrupted && !replacement_grants, "cancelling partial packed output issued a replacement");
            require(output.empty() && deliveries.empty() && backend.pool_members == members &&
                after.completed_generation == before.completed_generation && !progress->generated,
                "cancelling partial packed output exposed a member");
            require(receipt->remaining(0, 1).ready == 1, "cancelling partial packed output retained its assignment");
            continue;
        }
        auto const [retry, retry_timeout] = replacement.get();
        require(retry.worker_identity == fast_id && retry.task.task_id == original.task.task_id &&
            retry.task.sequence == original.task.sequence && retry.task.attempt > original.task.attempt,
            "packed reoffer did not retry the same logical member on the measured route");
        require(retry_timeout < original_timeout, "packed reoffer reset the original task deadline");
        require(replacement_grants == 1 && !private_grants && discarded_bytes > boundaries.size() * sizeof(uint32_t),
            "the measured worker was selected before the private receiver contained partial words");
        require(output.size() == 1 && output.front().compact() && deliveries.size() == 1 &&
            deliveries.front().member_id_count == 1 && deliveries.front().member_ids.front() == plot_id &&
            backend.pool_members == members + 1 && after.completed_generation == before.completed_generation + 1 &&
            after.failed_tasks == before.failed_tasks && !backend.pool_retries && progress->generated == 1 &&
            receipt->remaining(0, 1).ready == 0,
            "packed reoffer accounted for partial or duplicate output");
        Directory directory;
        Config cfg; cfg.capacity_bytes = uint64_t(64) << 20; cfg.memory_limit_bytes = args.max_ram;
        cfg.window_bytes = cfg.checkpoint_bytes = 65536; cfg.codec_bytes = uint64_t(8) << 20; cfg.workers = 1;
        auto const actual = directory.path / "packed-reoffer.gplot", canonical = directory.path / "packed-reference.gplot";
        { Engine engine(actual.string(), cfg, false, initial_identity(requested)); engine.confirm_identity();
          require(engine.append(output).accepted, "retried packed output could not be published"); }
        { Engine engine(canonical.string(), cfg, false, initial_identity(requested)); engine.confirm_identity();
          require(engine.append(Members(&expected, 1)).accepted, "packed reoffer reference could not be published"); }
        require(contents(actual) == contents(canonical), "packed reoffer changed canonical publication");
    }
}

void private_pool_finish_comparison()
{
    using grow_controller_test::PrivateLocalSchedule;
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    pool_test::Directory directory;
    auto const ca = pool_test::issue(directory.path, "private-finish-ca");
    auto const owner_tls = pool_test::tls(ca, pool_test::issue(directory.path, "private-finish-owner", &ca));
    auto const worker_tls = pool_test::tls(ca, pool_test::issue(directory.path, "private-finish-worker", &ca));
    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = owner_tls;
    RunningBroker broker(options);
    pool::BrokerClient owner(broker.server.endpoint(), owner_tls), worker(broker.server.endpoint(), worker_tls);
    pool::WorkerOffer offer; offer.instance = "measured-packed-worker"; offer.compatibility = worker_compatibility();
    offer.endpoint = {"127.0.0.1", 49123}; offer.capacity = {1, 1, 1ull << 20, 0};
    offer.capabilities = pool::capability(pool::Kind::GenerateCpu);
    offer.generation_profiles = {{pool::Kind::GenerateCpu, 18, 2, 1, {1, 1, 8192, 0}, 8192, 1}};
    worker.register_worker(offer);
    std::string const path(64, 'a');
    auto calibrate = [&]
    {
        auto const session = owner.open_owner("packed-calibration");
        pool::Task task; task.task_id = "calibration"; task.compatibility = offer.compatibility; task.sequence = task.attempt = 1;
        task.kind = pool::Kind::GenerateCpu; task.k = 18; task.strength = 2; task.work_units = 1;
        task.resources = offer.generation_profiles.front().resources;
        auto const lease = owner.acquire(session, task);
        require(lease && worker.begin(*lease, lease->owner_identity), "packed comparison calibration did not get a real grant");
        worker.finish(*lease); owner.delivered(*lease, {5000000000, 32, 8192}, path);
    };

    WorkerConfig local_config; local_config.capacity = {1, 1, 256ull << 20, 0}; local_config.max_batch_members = 1;
    local_config.available_resources = pool_test::fixed_resources(local_config.capacity);
    PrivateLocalSchedule::Shape const shape{18, 2, 1, pool::GenerationOutput::Packed};
    {
        PrivateLocalSchedule schedule(1, local_config.capacity.host_bytes);
        schedule.devices.emplace_back().service = std::make_shared<WorkerService>(local_config);
        schedule.publish_devices();
        auto const ready = schedule.ready_gpu_singleton(shape, 0, false);
        require(ready.has_value(), "terminal private fixture lacks a fitting local grant");
        auto changed = *ready; ++changed.resources.host_bytes;
        require(!schedule.acquire(shape, {}, false, {}, &changed), "a changed private grant was reserved");
        std::array<uint8_t, 32> const id{};
        WorkerGenerationWindow window;
        auto grant = schedule.acquire(shape, {}, false, {}, &*ready);
        require(grant && !schedule.acquire(shape, {}, false, {}, &*ready), "terminal private reservation duplicated a slot");
        window.private_singleton = std::make_shared<WorkerPrivateSingleton>(18, 2, id, std::move(grant));
        WorkerClientConfig config; config.broker = broker.server.endpoint(); config.tls = owner_tls; config.owner_id = "expired-terminal-private";
        WorkerClient client(config);
        WorkerCancellation expired; expired.deadline = Clock::now();
        bool rejected = false;
        try { client.generate(18, 2, id, [](auto const&, uint64_t) {}, expired, {}, window); }
        catch (WorkerTaskTimeout const&) { rejected = true; }
        require(rejected && !client.stats().completed_generation && !window.private_singleton->take(18, 2, id) &&
            schedule.acquire(shape, {}, false, {}, &*ready), "an expired terminal task did not promptly release its private grant");
    }

    auto check = [&](std::string id, std::chrono::nanoseconds local_service, bool expect_pool, bool withdraw = false)
    {
        PrivateLocalSchedule schedule(1, local_config.capacity.host_bytes);
        auto& lane = schedule.devices.emplace_back();
        lane.service = std::make_shared<WorkerService>(local_config);
        auto const local_offer = lane.service->local_generation_offer(18, 2, 1);
        auto const local_grant = local_offer.grant(18, 2, 1, local_offer.capacity.host_bytes);
        require(local_grant.slots, "comparison fixture has no private singleton grant for " + id);
        if (local_service.count()) lane.recent[0] = {shape, local_grant, uint64_t(local_service.count()), Clock::now()};
        schedule.publish_devices();
        std::promise<void> occupied, release, compared;
        auto const released = release.get_future().share();
        std::atomic<unsigned> comparisons{0}, remote{0}, private_{0};
        WorkerClientConfig config; config.broker = broker.server.endpoint(); config.owner_id = id; config.tls = owner_tls;
        config.max_active_generation = 2; config.task_timeout_ms = 45000;
        config.generation_path = [path](auto const&, auto const&, uint32_t) { return path; };
        config.acquire_private_generation = [&](uint8_t k, uint8_t strength, unsigned members, pool::GenerationOutput output,
            WorkerCancellation const& cancel, bool wait, WorkerClientConfig::DeferPrivate const& defer)
        {
            if (!defer) return schedule.acquire({k, strength, members, output}, cancel, wait);
            return schedule.acquire({k, strength, members, output}, cancel, wait, [&](auto service)
            {
                auto const delay = defer(service);
                if (++comparisons == 2) compared.set_value();
                return delay;
            });
        };
        config.selected = [&](WorkerTaskObservation const& value)
        {
            if (value.local_direct) ++private_;
            else if (++remote == 1) { occupied.set_value(); released.wait(); }
            throw WorkerAdmissionRejected("fixture observed the selected route");
        };
        WorkerClient client(config);
        require(client.generation_capacity(18, 2, false).slots == 1, "comparison fixture did not discover its pooled worker");
        auto select = [&](std::string member)
        {
            std::array<uint8_t, 32> plot{};
            try { client.generate(18, 2, plot, [](auto const&, uint64_t) {}, {}, WorkerTaskIdentity(std::move(member))); }
            catch (WorkerAdmissionRejected const& error)
            { require(std::string_view(error.what()) == "fixture observed the selected route", error.what()); return; }
            throw std::runtime_error("placement fixture unexpectedly started member generation");
        };
        auto first = std::async(std::launch::async, select, "held");
        bool const started = occupied.get_future().wait_for(3s) == std::future_status::ready;
        if (!started) { release.set_value(); first.get(); throw std::runtime_error("pooled predecessor did not hold its grant"); }
        auto next = std::async(std::launch::async, select, "following");
        bool deferred = false, private_before_release = false;
        try
        {
            if (expect_pool || withdraw)
                deferred = compared.get_future().wait_for(3s) == std::future_status::ready &&
                    next.wait_for(0s) != std::future_status::ready && !private_.load();
            if (withdraw) worker.unregister_worker(offer.instance);
            if (!expect_pool) private_before_release = next.wait_for(3s) == std::future_status::ready && private_ == 1;
        }
        catch (...) { release.set_value(); throw; }
        release.set_value(); first.get(); next.get();
        require(deferred == (expect_pool || withdraw) && private_before_release == !expect_pool &&
            remote == (expect_pool ? 2u : 1u) && private_ == (expect_pool ? 0u : 1u),
            "wrong private/pooled placement for " + id);
        auto const status = owner.status({pool::StatusSection::Jobs});
        require(std::none_of(status.job_records.begin(), status.job_records.end(), [&](auto const& row)
        {
            return row.owner_id == id && row.state != pool::JobState::Finished && row.state != pool::JobState::Expired;
        }), "the private comparison left a submitted grant behind");
    };
    check("no-pooled-receipt", 25s, false);
    calibrate();
    check("no-private-receipt", 0ns, false);
    check("faster-private", 100ms, false);
    check("faster-pooled", 25s, true);
    check("withdrawn-pool", 25s, false, true);
}

void private_local_delegation(std::optional<fs::path> retained = {}, bool with_workers = false)
{
    using namespace grow_controller_test;
    PrivateLocalSchedule model(3, 100);
    // A previous GPU lane may already be retrying while the next lane is
    // still being constructed. No probe may inspect this partial schedule.
    model.devices.emplace_back();
    require(!model.reserve_probe(1), "a recovery probe used an unpublished private schedule");
    model.devices.clear();
    model.devices.resize(2);
    auto& fast = model.devices[0]; auto& slow = model.devices[1];
    PrivateLocalSchedule::Shape shape{18, 2, 1, pool::GenerationOutput::Packed};
    using Clock = std::chrono::steady_clock;
    auto const now = Clock::now();
    fast.offer = {{3, 1, 90, 1}, {3, 1, 55, 1}, 10};
    slow.offer = {{3, 1, 90, 0}, {3, 1, 20, 0}, 10};
    fast.recent[0] = {shape, {2, 1, 55, 1}, 4, now};
    auto const sampled = fast.recent[0].grant;
    auto changed = sampled; ++changed.host_bytes;
    require(fast.exact_service(shape, sampled, now).count() == 4 && !fast.exact_service(shape, changed, now).count() &&
        !fast.exact_service(shape, sampled, now + std::chrono::hours(1)).count(),
        "private comparison reused a changed or expired local grant");
    require(model.choose(shape, now, 100).device == 1, "explicit unmeasured local device never received a trial");
    slow.recent[0] = {shape, {1}, 9, now};
    auto choice = model.choose(shape, now, 100);
    require(choice.device == 0 && !choice.wait_ns && choice.grant.cpu_threads == 2, "fast local GPU did not leave CPU room for its peer");
    require(model.choose(shape, now, 100, true).grant.cpu_threads == 3, "a CPU peer reduced a GPU-only grant");
    model.slots = 1;
    require(model.choose(shape, now, 100).grant.cpu_threads == 3, "a single-slot offer reserved CPUs for an excluded peer");
    model.slots = 2;
    fast.started = now - std::chrono::nanoseconds(2); fast.expected_ns = 4;
    fast.held = choice.grant; fast.standing_at_start = 10;
    choice = model.choose(shape, now, 100);
    require(choice.device == 0 && choice.wait_ns == 2, "idle slow local route displaced an earlier fast-device release");
    slow.recent[0].ns = 5;
    choice = model.choose(shape, now, 100);
    require(choice.device == 1 && !choice.wait_ns && choice.grant.cpu_threads == 1, "committed local work was ignored or double-booked CPUs");
    fast.offer.standing_host_bytes = 70;
    require(model.choose(shape, now, 100).device == 1, "retained fast-device buffers hid the only usable local executor");
    slow.offer.demand.host_bytes = 30;
    require(!model.choose(shape, now, 100).possible, "idle persistent GPU RAM was spent a second time");
    fast.offer.standing_host_bytes = 10; slow.offer.demand.host_bytes = 20;
    fast.offer.demand.slots = 0; fast.held = {0, 0, 0, 0};
    fast.offer.gpu_headroom_limited = true;
    choice = model.choose(shape, now, 100);
    require(choice.device == 1 && choice.grant.cpu_threads == 3, "sole eligible slow CPU did not receive the available grant");
    require(model.choose(shape, now, 30).device == SIZE_MAX, "physical host pressure was ignored");
    slow.offer.demand.slots = 0;
    choice = model.choose(shape, now, 100);
    require(choice.device == SIZE_MAX && choice.possible, "temporary GPU memory pressure ended private acquisition");
    fast.offer.demand.host_bytes = 81;
    require(!model.choose(shape, now, 100).possible, "waiting for GPU memory ignored the permanent shared host limit");
    fast.offer.demand.host_bytes = 55;
    fast.offer.gpu_headroom_limited = false;
    require(!model.choose(shape, now, 100).possible, "permanently unsupported private shape waited for GPU memory");
    slow.offer.demand.slots = 1;
    fast.offer.demand = {3, 1, 55, 0};
    choice = model.choose(shape, now, 100);
    require(choice.device == 0 && choice.grant.cpu_threads == 2, "one CPU service occupied every permit despite a fitting peer");
    model.slots = 1;
    require(model.choose(shape, now, 100).grant.cpu_threads == 3, "two CPU services shared permits despite only one available slot");
    model.slots = 2;
    choice = model.choose(shape, now, 85);
    require(choice.device == 0 && choice.grant.cpu_threads == 3, "a peer blocked by RAM reduced the only useful CPU grant");

    {
        constexpr uint64_t transport = 81920;
        auto const baseline = WorkerService::controller_bytes;
        auto const limit = worker_cpu_task_bytes(20, 2, 2, transport, 4);
        PrivateLocalSchedule schedule(24, baseline + limit);
        auto& offer = schedule.devices.emplace_back().offer;
        offer.capacity = {24, 1, limit, 0}; offer.standing_host_bytes = baseline;
        auto grant = [&](uint8_t k, unsigned members)
        {
            auto const full = worker_cpu_task_bytes(k, 2, members, transport, 24);
            offer.demand = {24, 1, full, 0};
            offer.cpu_task_overhead = full - worker_cpu_generation_bytes(k, 2, 24);
            auto const choice = schedule.choose({k, 2, members, pool::GenerationOutput::Packed}, now, schedule.host_bytes);
            require(choice.device == 0 && choice.grant.host_bytes <= limit &&
                choice.grant.host_bytes == worker_cpu_task_bytes(k, 2, members, transport, choice.grant.cpu_threads),
                "private CPU admission charged another shape or thread width");
            return choice.grant.cpu_threads;
        };
        auto const small_grant = grant(18, 1), large_grant = grant(20, 2);
        require(small_grant == 24 && large_grant < small_grant && grant(20, 2) == large_grant && grant(18, 1) == small_grant,
            "private CPU width depended on an earlier task or lost a fitting wider grant");
        (void)grant(20, 2);
        schedule.host_bytes = baseline + worker_cpu_task_bytes(20, 2, 2, transport, 1) - 1;
        require(!schedule.choose({20, 2, 2, pool::GenerationOutput::Packed}, now, schedule.host_bytes).possible,
            "private CPU admission offered a batch below its one-lane RAM cost");
    }

    {
        WorkerConfig config; config.capacity = {1, 1, uint64_t(256) << 20, 0}; config.max_batch_members = 1;
        std::atomic<unsigned> cpus{0};
        config.available_resources = [&](uint32_t)
        { return pool::Resources{cpus.load(), 1, config.capacity.host_bytes, 0}; };
        PrivateLocalSchedule schedule(1, config.capacity.host_bytes);
        auto& lane = schedule.devices.emplace_back();
        lane.service = std::make_shared<WorkerService>(config); schedule.publish_devices();
        std::atomic<bool> stop{false};
        auto acquire = [&] { return schedule.acquire(shape, {&stop, Clock::now() + std::chrono::seconds(3)}, true); };
        require(!schedule.acquire(shape, {}, false), "an unavailable CPU received a private grant");
        auto const waiting = schedule.capacity(18, 2);
        require(!waiting.slots && waiting.private_pending && !schedule.capacity(18, 16).private_pending,
            "temporary CPU headroom or an unsupported shape gave the wrong unpooled retry decision");
        auto oversized = shape; ++oversized.members;
        bool unsupported = false;
        try { (void)schedule.acquire(oversized, {nullptr, Clock::now() + std::chrono::seconds(1)}, true); }
        catch (pool::UnsupportedResources const&) { unsupported = true; }
        require(unsupported, "an unsupported batch waited for CPU headroom");
        bool expired = false;
        try { (void)schedule.acquire(shape, {nullptr, Clock::now() + std::chrono::milliseconds(100)}, true); }
        catch (WorkerTaskTimeout const&) { expired = true; }
        require(expired, "private CPU wait ignored the task deadline");
        auto pending = std::async(std::launch::async, acquire);
        require(pending.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout,
            "temporary CPU pressure ended private acquisition");
        cpus.store(1);
        auto grant = pending.get();
        require(grant && grant->resources.cpu_threads == 1, "private acquisition missed the returning CPU");
        cpus.store(0);
        require(schedule.capacity(18, 2).private_pending, "an occupied private grant was treated as a missing local producer");
        grant.reset(); cpus.store(0);
        auto cancelled = std::async(std::launch::async, acquire);
        require(cancelled.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout,
            "unavailable CPU did not enter a cancellable wait");
        stop.store(true);
        require(cancelled.wait_for(std::chrono::seconds(1)) == std::future_status::ready,
            "private acquisition ignored cancellation during CPU pressure");
        bool stopped = false;
        try { (void)cancelled.get(); }
        catch (std::runtime_error const& e) { stopped = std::string_view(e.what()) == "worker task cancelled"; }
        require(stopped, "private CPU wait returned a grant or failed for another reason");
    }

    Arguments args; args.local_compute = true; args.quiet = true; args.window = uint64_t(1) << 20;
    args.pool_frame_bytes = 4096; args.pool_inflight = 2; args.pool_offer_cpus = 1;
    args.pool_offer_ram = uint64_t(240) << 20; args.pool_timeout_ms = 10000;
    args.k = 18; args.strength = 2; args.seed = std::string(64, '5'); args.pool_ph = std::string(64, '4');
    args.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    auto const requested = Keys(args).derive(0);
    // Neither of these services could fit a member under the old equal split.
    args.local_devices = {{pos2gpu::cpu_device_id(0), "auto", {}}, {pos2gpu::cpu_device_id(1), "auto", {}}};
    args.dashboard_job = std::make_shared<DashboardJob>();
    Backend backend; backend.cpu_scheduler = std::make_shared<CodecScheduler>(1);
    // Both selected CPU services have one idle thread to offer. They still
    // compete for the same single grant and run real generation on the host.
    auto const local_resources = pool_test::fixed_resources({1, 1, args.pool_offer_ram, 0});
    backend.test_local_resources = local_resources;
    backend.initialize(args, requested, 0, false);
    auto client = backend.acquire_pool_client();
    auto const hint = client->generation_capacity(18, 2);
    require(hint.slots == 1 && hint.batch >= 2 && !backend.fresh_group_limit(requested, 2, &args),
        "private hints lost a fitting batch, advertised duplicate host capacity or offered a network-only manifest");
    std::array<std::array<uint8_t, 32>, 2> ids;
    for (uint16_t i = 0; i < ids.size(); ++i) ids[i] = requested.params.get_plot_params_for_index(i).get_plot_id().data();
    bool local_only_declined = false;
    try
    {
        client->generate(18, 2, ids.front(), [](PackedFragmentTile const&, uint64_t)
        { throw std::runtime_error("optional remote member entered the private receiver"); }, {}, {}, {}, {},
            std::chrono::steady_clock::now() + std::chrono::seconds(2));
    }
    catch (WorkerTaskDeclined const&) { local_only_declined = true; }
    require(local_only_declined && !client->stats().local_tasks,
        "a local-only owner started optional remote work");
    std::vector<std::unique_ptr<CompactMemberReceiver>> received;
    client->generate_packed(18, 2, ids, [&](PackedFragmentTile const& tile, uint64_t count)
    {
        if (!tile.boundaries.empty()) received.push_back(std::make_unique<CompactMemberReceiver>(18, size_t(count)));
        require(!received.empty(), "private packed batch omitted the member boundary"); received.back()->append(tile);
    });
    require(received.size() == ids.size(), "private packed batch lost a member");
    client->generate_packed(18, 2, ids, [](PackedFragmentTile const&, uint64_t) {});
    DashboardFrame frame; args.dashboard_job->fill(frame, false);
    for (auto const* selector : {"Local cpu0", "Local cpu1"})
        require(std::any_of(frame.rows[DashboardFrame::workers].begin(), frame.rows[DashboardFrame::workers].end(),
            [&](auto const& row) { return row.value == selector && row.detail.starts_with("2 delivered"); }),
            "private selector did not receive its own displayed delivery count");
    worker_detail::CpuLimit limit(1);
    std::vector<std::vector<uint64_t>> reference;
    for (size_t i = 0; i < ids.size(); ++i)
    {
        auto member = received[i]->finish(); auto view = member.view();
        std::vector<uint64_t> values;
        for (size_t c = 0; c < PlotGroupFile::getChunkCountForK(18); ++c)
            for (auto value : view.region(c)) values.push_back(value);
        reference.push_back(worker_original_reference(18, 2, ids[i]));
        require(values == reference.back(), "private shared grant changed CPU-reference output");
    }
    Directory scratch; auto const output = retained.value_or(scratch.path);
    require(fs::is_directory(output) && fs::is_empty(output), "private owner fixture requires an empty output directory");
    args.target = output / "private.gplot"; args.workers = 1; args.max_ram = uint64_t(512) << 20;
    args.capacity = uint64_t(64) << 20; args.max_members = args.batch = ids.size();
    Config cfg; cfg.capacity_bytes = args.capacity; cfg.window_bytes = args.window; cfg.codec_bytes = uint64_t(8) << 20;
    cfg.checkpoint_bytes = args.checkpoint_bytes; cfg.memory_limit_bytes = args.max_ram; cfg.workers = 1;
    auto const cpu = output / "reference.gplot";
    { Engine engine(cpu.string(), cfg, false, initial_identity(requested)); engine.confirm_identity();
      require(engine.append(Members(reference)).accepted, "reference failed to append private test group"); }
    if (!retained)
    {
        // The owning Packed path can already start with a checked member.
        // A full singleton needs no new lease, and a wider grant needs only its suffix.
        std::vector<Member> prefix;
        prefix.emplace_back(std::vector<uint64_t>(reference.front()));
        prefix.front().compact(18);
        Producer producer{requested, nullptr, backend, args, args.max_ram, 0, 0};
        auto const before = client->stats().local_tasks;
        require(!producer.fill_pool(prefix, 0, 1, 0, "", {}) && client->stats().local_tasks == before &&
            producer.fill_pool(prefix, 0, 2, 0, "", {}) == 1 && client->stats().local_tasks == before + 1,
            "a retained Packed prefix duplicated a singleton or failed to generate its suffix");
        auto const assembled = output / "prefetched-prefix.gplot";
        { Engine engine(assembled.string(), cfg, false, initial_identity(requested)); engine.confirm_identity();
          require(engine.append(Members(prefix)).accepted, "reference prefix did not append"); }
        require(contents(assembled) == contents(cpu), "a retained member changed the canonical Packed assembly");
    }
    auto constructing = std::make_unique<Backend>();
    if (!retained) constructing->test_local_resources = local_resources;
    auto result = run_group(args, args.target, nullptr, requested, uint16_t(ids.size()), args.capacity, 0, constructing);
    require(result.members == ids.size() && !publication::pending(args.target) && contents(args.target) == contents(cpu),
        "complete private local publication differs from the independently generated CPU-reference group");
    if (!retained)
    {
        auto local = args; local.local_devices.clear(); local.pool_offer_cpus = local.pool_offer_ram = 0;
        local.pool_directory = pool_test::utf8_path(scratch.path / "unenrolled");
        pos2gpu::set_group_compute_setting(local, "--offer-ram", "0");
        pos2gpu::prepare_group_compute(local);
        require(!local.local_compute && !local.automatic_compute && !local.pool_offer_ram,
            "an unenrolled job with automatic RAM changed its ordinary generation path");
        pos2gpu::set_group_compute_setting(local, "--offer-ram", std::to_string(args.pool_offer_ram));
        auto split = local;
        split.local_devices = args.local_devices;
        pos2gpu::prepare_group_compute(split); pos2gpu::configure_group_compute(split);
        require(split.local_compute && !split.automatic_compute && split.pool_broker.empty() &&
            split.pool_offer_ram == args.pool_offer_ram && split.max_ram + split.pool_offer_ram == args.max_ram,
            "separate local producers lost their shared partition inside the job's RAM limit");
        local.backend = "cpu"; local.backend_set = true;
        pos2gpu::prepare_group_compute(local); pos2gpu::configure_group_compute(local);
        require(!has_compute(local) && !local.automatic_compute && local.pool_offer_ram_limit == args.pool_offer_ram &&
            local.max_ram == args.max_ram, "one CPU needs its generation ceiling but no transport partition");
        local.target = scratch.path / "capped.gplot";
        auto capped = std::make_unique<Backend>();
        capped->test_local_resources = local_resources;
        auto generated = run_group(local, local.target, nullptr, requested, uint16_t(ids.size()), local.capacity, 0, capped);
        require(generated.members == ids.size() && contents(local.target) == contents(cpu),
            "capped, unenrolled generation differs from the CPU reference");
    }
    if (!with_workers) return;

    // Enroll a worker after the owner has begun generating on its selected
    // devices. Both routes use the same owner receivers and fixed identities.
    pool_test::Directory enrollment;
    auto owner = pool::create_pool(enrollment.path / "owner", "mixed-owner");
    auto defaults = owner.defaults; defaults.discovery = false; defaults.interfaces = {"lo"};
    defaults.cpus = 1; defaults.host_bytes = args.pool_offer_ram; defaults.gpu_bytes = 256ULL << 20;
    pool::configure_pool(owner, defaults);
    args.pool_directory = pool_test::utf8_path(owner.directory); args.pool_offer_ram = args.pool_offer_cpus = 0;
    args.pool_offer_vram = args.pool_offer_vram_limit = 2 * defaults.gpu_bytes;
    auto const total = args.max_ram;
    auto selected = args; pos2gpu::prepare_group_compute(selected);
    require(selected.automatic_compute && selected.local_compute && selected.automatic_devices.empty() &&
        selected.generation_devices().size() == args.local_devices.size(), "enrollment replaced explicit local devices");
    args.local_devices.clear(); args.command = "fill"; args.backend = "cpu"; args.backend_set = true;
    auto native = args; native.directory_farm = true; native.max_ram = 160ULL << 20; native.workers = 4;
    pos2gpu::prepare_group_compute(native, false);
    Backend native_backend; native_backend.cpu_scheduler = std::make_shared<CodecScheduler>(unsigned(native.workers));
    require(!has_compute(native) && native.plotting_worker_identity && native_backend.cpu_threads(native) == defaults.cpus,
        "a native fill lost its enrolled identity or exceeded the generation CPU ceiling");
    {
        auto node = args;
        node.directory_farm = true; node.max_ram = 160ULL << 20; node.workers = 4;
        node.devices = "cpu1"; node.local_device_backend = "cpu";
        node.local_devices = {{pos2gpu::cpu_device_id(1), "auto", {2, 3}}};
        auto attached = node;
        auto batch = node; batch.directory_farm = false; batch.command = "plot";
        pos2gpu::prepare_group_compute(batch, false);
        require(batch.local_compute && batch.plotting_worker_identity && batch.generation_devices().size() == 1,
            "a grouped plot dropped its enrolled worker reservation");
        pos2gpu::prepare_group_compute(node, false);
        require(!has_compute(node) && node.max_ram == 160ULL << 20 && node.plotting_worker_identity &&
            node.native_cpu_affinity() == std::vector<int>({2, 3}) && native_backend.cpu_threads(node) == defaults.cpus,
            "direct NUMA generation lost its CPU selection or deducted an unused worker partition");
        attached.max_ram = total;
        pos2gpu::prepare_group_compute(attached);
        require(attached.automatic_compute && attached.local_compute && attached.generation_devices().size() == 1 &&
            attached.generation_devices().front().cpu_affinity == std::vector<int>({2, 3}) &&
            attached.pool_offer_cpus == defaults.cpus && attached.pool_offer_ram <= defaults.host_bytes,
            "attaching a pool changed the selected NUMA node or its saved limits");
    }
    auto capped = [&](uint64_t ram)
    {
        auto options = args;
        pos2gpu::set_group_compute_setting(options, "--offer-ram", std::to_string(ram));
        pos2gpu::prepare_group_compute(options);
        return options;
    };
    auto const minimum = WorkerService::controller_bytes + worker_cpu_task_bytes(18, 2, 1, args.window + args.pool_frame_bytes, 1);
    require(capped(0).pool_offer_ram == capped(UINT64_MAX).pool_offer_ram &&
        capped(defaults.host_bytes - 1).pool_offer_ram == defaults.host_bytes - 1 &&
        capped(minimum).pool_offer_ram == minimum && !capped(minimum - 1).pool_offer_ram && !capped(1).pool_offer_ram,
        "a local generation RAM ceiling forced an oversized or unusable partition");
    pos2gpu::prepare_group_compute(args);
    require(args.automatic_compute && args.local_compute && args.pool_offer_ram == defaults.host_bytes &&
        !args.automatic_devices.empty() && args.pool_offer_cpus == defaults.cpus && args.pool_offer_vram == defaults.gpu_bytes &&
        args.max_ram + pos2gpu::ComputeSession::memory_bytes == total,
        "mixed selection dropped enrollment or counted the automatic session and device grants twice");
    pos2gpu::configure_group_compute(args);
    require(args.max_ram + args.pool_codec_ram + args.pool_offer_ram + pos2gpu::ComputeSession::memory_bytes == total,
        "mixed owner, codec, session and private device grants exceed the combined cap");
    auto session = std::make_unique<pos2gpu::ComputeSession>(args);
    auto const pools = session->dashboard_pools();
    auto address = pool::parse_endpoint(args.pool_broker); address.server_name = owner.server_name;
    require(pools.size() == 1 && pools[0].id == owner.pool_id && pools[0].name == owner.name &&
        !pools[0].advertised && pools[0].endpoint == "HOST:" + std::to_string(address.port) && pools[0].pairing == false,
        "a job with discovery disabled lost the broker port or invented a remote address or pairing listener");
    Backend mixed; mixed.cpu_scheduler = std::make_shared<CodecScheduler>(1);
    mixed.test_local_resources = local_resources;
    mixed.configure_network(args);
    auto mixed_client = mixed.acquire_pool_client(); // The codec can create it before generation starts.
    mixed.private_schedule->worker_handoff_requested = [&] { return args.plotting_worker_identity->handoff_requested(); };
    auto busy = WorkerService::reserve_identity(args.pool_cert);
    mixed.initialize(args, requested, 0, false);
    require(!mixed_client->generation_capacity(18, 2).slots && !mixed_client->local_available(18, 2),
        "a running local worker's devices were counted twice or selected for private fallback");
    busy.reset();
    auto wait_slots = [&](unsigned slots)
    {
        auto const end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (mixed_client->generation_capacity(18, 2).slots != slots && std::chrono::steady_clock::now() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(mixed_client->generation_capacity(18, 2).slots == slots, "mixed capacity did not follow worker membership");
    };
    wait_slots(1);
    bool fenced = false;
    try { (void)WorkerService::reserve_identity(args.pool_cert); } catch (WorkerAlreadyRunning const&) { fenced = true; }
    require(fenced, "a separate local worker could also take the selected devices' partition");
    pool::BrokerClient broker(address, owner.tls);
    bool verify_private = true;
    auto receive_member = [&](std::chrono::steady_clock::time_point remote_start_by, WorkerCancellation cancel = {})
    {
        std::optional<CompactMemberReceiver> receive;
        mixed_client->generate(18, 2, ids.front(), [&](PackedFragmentTile const& tile, uint64_t count)
        {
            if (!receive)
            {
                if (verify_private) require(!broker.status({}).workers && !session->owned_worker_bytes(),
                    "private generation registered a worker while delivering its member");
                receive.emplace(18, size_t(count));
            }
            receive->append(tile);
        }, cancel, {}, {}, {}, remote_start_by);
        require(bool(receive), "mixed generation produced no member");
        auto member = receive->finish(); auto view = member.view();
        std::vector<uint64_t> raw;
        for (size_t chunk = 0; chunk < PlotGroupFile::getChunkCountForK(18); ++chunk)
            for (auto value : view.region(chunk)) raw.push_back(value);
        require(raw == reference.front(), "mixed generation changed CPU-reference bytes");
    };
    auto generate = [&] { receive_member({}); };
    require(mixed_client->generation_capacity(18, 2).slots == 1 && !mixed.fresh_group_limit(requested, 1, &args),
        "an empty broker lost private capacity or offered a remote-only stream");
    generate();
    verify_private = false;
    require(!broker.status({}).workers && mixed_client->stats().local_tasks == 1 && !session->owned_worker_bytes(),
        "automatic local generation opened a registered worker or missed its private delivery");
    auto invitation = enrollment.path / "worker.invite"; pool::invite_pool(owner, invitation, "worker");
    auto worker = pool::join_pool(invitation, enrollment.path / "worker");
    WorkerConfig offered; offered.broker = pool::parse_endpoint(args.pool_broker); offered.broker.server_name = owner.server_name;
    offered.listen = {"127.0.0.1", 0}; offered.tls = worker.tls; offered.server_name = worker.server_name;
    offered.tls.max_frame_bytes = uint32_t(args.pool_frame_bytes);
    offered.capacity = {1, 1, defaults.host_bytes, 0}; offered.max_task_bytes = args.window + args.pool_frame_bytes;
    offered.cpu_scheduler = std::make_shared<CodecScheduler>(1);
    offered.available_resources = pool_test::fixed_resources(offered.capacity);
    // A newly selected lending worker can take over the owner's devices
    // after accepted private work finishes. Its leases are then ordinary
    // broker work, even when the plotter and worker share a certificate.
    {
        auto local_grant = mixed.private_schedule->acquire(shape, {}, true);
        require(bool(local_grant), "owner could not begin a private generation grant");
        auto lending = pool::lock_running_worker(owner, false);
        require(bool(lending), "worker could not acquire its process lock");
        auto const give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (mixed_client->generation_capacity(18, 2).slots && std::chrono::steady_clock::now() < give_up)
        {
            pool::request_worker_handoff(owner);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        wait_slots(0);
        bool held = false;
        try { (void)WorkerService::reserve_identity(args.pool_cert); } catch (WorkerAlreadyRunning const&) { held = true; }
        require(held, "lending reclaimed an active private generation grant");
        local_grant->delivered = true; local_grant.reset();
        wait_slots(0);
        auto local_config = offered; local_config.tls = owner.tls; local_config.tls.max_frame_bytes = offered.tls.max_frame_bytes;
        local_config.server_name = owner.server_name;
        WorkerService local_worker(local_config); local_worker.start();
        wait_slots(1); generate();
        require(mixed_client->stats().local_tasks == 1 && broker.status({}).workers == 1,
            "the plotter ran a duplicate private producer alongside its enrolled worker");
    }
    WorkerService remote(offered); remote.start();
    wait_slots(2);
    auto const remote_worker = remote.status();
    auto wait_job = [&](auto const& matches, Clock::time_point until) -> uint64_t
    {
        do
        {
            auto const jobs = broker.status({pool::StatusSection::Jobs});
            for (auto const& job : jobs.job_records)
                if (job.worker_identity == remote_worker.identity && job.worker_instance == remote_worker.instance && matches(job))
                    return job.id;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        } while (Clock::now() < until);
        return 0;
    };
    auto const running = [](auto const& job) { return job.state == pool::JobState::Running; };
    std::future<void> peer;
    {
        CodecScheduler::Lease occupied(offered.cpu_scheduler.get());
        peer = std::async(std::launch::async, generate);
        require(wait_job(running, Clock::now() + std::chrono::seconds(5)) != 0,
            "worker never began its ordinary generation lease");
        auto const before = mixed_client->stats();
        bool busy_declined = false;
        try { receive_member(std::chrono::steady_clock::now() + std::chrono::seconds(2)); }
        catch (WorkerTaskDeclined const&) { busy_declined = true; }
        auto const after = mixed_client->stats();
        require(busy_declined && after.completed_generation == before.completed_generation && after.local_tasks == before.local_tasks,
            "optional remote receiver used a private lane while its remote worker was busy");
        std::async(std::launch::async, generate).get();
    }
    peer.get();
    auto const stats = mixed_client->stats();
    require(stats.completed_generation == 4 && stats.local_tasks == 2 && stats.output_bytes && !session->local_worker(),
        "mixed generation failed to use the remote and private grants independently");

    auto const remote_ready = [&]
    {
        auto const workers = broker.status({pool::StatusSection::Workers});
        return std::ranges::any_of(workers.worker_records, [&](auto const& worker)
        {
            return worker.identity == remote_worker.identity && worker.instance == remote_worker.instance &&
                worker.admission == pool::WorkerAdmission::Accepting && worker.capacity.slots && !worker.reserved.slots;
        }) && !remote.status().accepted_tasks;
    };
    auto const wait_remote = [&]
    {
        auto const available_by = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!remote_ready() && std::chrono::steady_clock::now() < available_by)
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        require(remote_ready() && mixed_client->local_available(18, 2),
            "the mixed owner never had both optional remote and private capacity");
    };
    wait_remote();
    uint64_t stopped_job = 0;
    {
        CodecScheduler::Lease occupied(offered.cpu_scheduler.get());
        std::atomic<bool> stop{false};
        auto stopped = std::async(std::launch::async, [&]
        {
            WorkerCancellation cancel; cancel.stop = &stop;
            try { receive_member(std::chrono::steady_clock::now() + std::chrono::seconds(5), cancel); }
            catch (WorkerTaskDeclined const&) { return true; }
            return false;
        });
        stopped_job = wait_job(running, Clock::now() + std::chrono::seconds(3));
        stop.store(true);
        require(stopped_job && stopped.wait_for(std::chrono::seconds(2)) == std::future_status::ready && stopped.get() &&
            mixed_client->stats().completed_generation == stats.completed_generation,
            "optional remote receive did not relinquish Work promptly when overlap ended");
    }
    require(wait_job([&](auto const& job) { return job.id == stopped_job && job.state == pool::JobState::Finished; },
        Clock::now() + std::chrono::seconds(5)) == stopped_job, "broker retained the stopped optional lease");
    wait_remote();
    {
        // The optional placement deadline does not shorten accepted Work.
        CodecScheduler::Lease occupied(offered.cpu_scheduler.get());
        auto const start_by = Clock::now() + std::chrono::seconds(2);
        peer = std::async(std::launch::async, [&, start_by] { receive_member(start_by); });
        require(wait_job(running, start_by) != 0, "the optional remote worker did not begin Work before the placement deadline");
        std::this_thread::sleep_until(start_by);
    }
    peer.get();
    auto const optional = mixed_client->stats();
    require(optional.completed_generation == stats.completed_generation + 1 && optional.local_tasks == stats.local_tasks,
        "the optional receiver did not deliver exactly once from the remote pool");

    // The cold multi-writer decision needs a second physical worker grant.
    // Live matched receipt prices precede a prior durable policy for the farm.
    auto advertised = mixed_client->generation_capacity(18, 2, false);
    require(!Backend::spare_fresh_worker(advertised, ids.size()), "a single worker funded both output routes");
    using Choice = Backend::FreshChoice;
    require(Backend::concurrent_fresh(false, true, {}, {}, {}) == Choice::probe &&
        Backend::concurrent_fresh(false, false, {}, {}, {}) == Choice::ordinary &&
        Backend::concurrent_fresh(true, true, {}, {}, {}) == Choice::ordinary &&
        Backend::concurrent_fresh(false, true, 8, 3, false) == Choice::fresh &&
        Backend::concurrent_fresh(true, false, 3, 8, true) == Choice::packed &&
        Backend::concurrent_fresh(false, true, 0, {}, true) == Choice::fresh &&
        Backend::concurrent_fresh(true, false, {}, 0, false) == Choice::packed, "concurrent publication ignored its live evidence or repeated a cold probe");
    auto second_invite = enrollment.path / "second.invite"; pool::invite_pool(owner, second_invite, "second");
    auto second = pool::join_pool(second_invite, enrollment.path / "second");
    auto alternate = offered; alternate.tls = second.tls; alternate.tls.max_frame_bytes = offered.tls.max_frame_bytes;
    alternate.server_name = second.server_name; alternate.cpu_scheduler = std::make_shared<CodecScheduler>(1);
    WorkerService alternate_service(alternate);
    auto const fresh_path = output / "fresh.gplot", packed_path = output / "packed.gplot";
    Engine whole(fresh_path.string(), cfg, false, initial_identity(requested));
    Engine packed(packed_path.string(), cfg, false, initial_identity(requested));
    whole.confirm_identity(); packed.confirm_identity();
    auto stream = [&](Engine& engine)
    {
        uint64_t elapsed = 0;
        return mixed.stream_fresh_group(engine, requested, uint16_t(ids.size()), args, Backend::fresh_receive_bytes(args), elapsed,
            nullptr, {}, {.immediate = true});
    };
    std::future<std::optional<AppendResult>> fresh;
    wait_remote();
    {
        CodecScheduler::Lease occupied(offered.cpu_scheduler.get());
        fresh = std::async(std::launch::async, [&] { return stream(whole); });
        require(wait_job(running, Clock::now() + std::chrono::seconds(5)) != 0,
            "whole-group output did not begin its worker lease");
        // An advertised full-group grant can disappear before the acquire.
        // Decline before a manifest, then use that same destination for Packed.
        auto refused = std::async(std::launch::async, [&] { return stream(packed); });
        require(refused.wait_for(std::chrono::seconds(2)) == std::future_status::ready &&
            !refused.get() && !packed.identity().pending && !packed.identity().target_members,
            "an optional queued Fresh request held its writer or changed its destination");
        alternate_service.start(); wait_slots(3);
        std::async(std::launch::async, [&]
        {
            std::vector<Member> members;
            Producer producer{requested, nullptr, mixed, args, args.max_ram, 0, 0};
            require(producer.fill_pool(members, 0, ids.size(), 0, "", {}, nullptr, nullptr, 1, {}, 1) == ids.size() &&
                packed.append(Members(members)).accepted, "a different writer could not publish Packed while Fresh was occupied");
        }).get();
    }
    auto complete = fresh.get();
    require(complete && complete->accepted && contents(fresh_path) == contents(cpu) && contents(packed_path) == contents(cpu),
        "concurrent Fresh and Packed publication changed independently generated bytes");
    // Wait out the advisory snapshot of the occupied lane.
    auto const observed_until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do
    {
        advertised = mixed_client->generation_capacity(18, 2, false);
        if (Backend::spare_fresh_worker(advertised, ids.size())) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    } while (std::chrono::steady_clock::now() < observed_until);
    require(Backend::spare_fresh_worker(advertised, ids.size()) && !Backend::spare_fresh_worker(advertised, advertised.batch + 1),
        "multi-writer probe missed spare capacity or assumed an unsupported full width");
    {
        auto combined = advertised;
        auto roster = std::make_shared<pool::GenerationRoster>(*advertised.roster);
        roster->routes.resize(2);
        roster->routes[0].cpu_slots = roster->routes[0].gpu_slots = 1;
        roster->routes[1].cpu_slots = 1;
        roster->routes[1].gpu_slots = 0;
        combined.roster = roster;
        combined.slots = 3;
        combined.availability.admission->available_slots = 2;
        require(!Backend::spare_fresh_worker(combined, ids.size()), "both free slots could belong to one mixed worker");
        combined.availability.admission->available_slots = 3;
        require(Backend::spare_fresh_worker(combined, ids.size()), "a second free worker went unused");
        combined.slots = combined.availability.admission->available_slots = 2;
        require(Backend::spare_fresh_worker(combined, ids.size()), "mutually exclusive CPU and GPU slots were added together");
    }
    advertised.availability.admission->available_slots = 1;
    require(Backend::available_fresh_worker(advertised, ids.size()) && !Backend::spare_fresh_worker(advertised, ids.size()),
        "a single free grant was confused with spare capacity for a cold probe");
    advertised.availability.admission->other_owner_tasks = 1;
    require(!Backend::available_fresh_worker(advertised, ids.size()), "an output decision took another owner's capacity");
    alternate_service.stop(); wait_slots(2);
    // Occupy the remote worker after it has taken the lease. The optional
    // stream must release the destination for an ordinary member publication.
    {
        Engine timed((output / "timeout.gplot").string(), cfg, false, initial_identity(requested));
        timed.confirm_identity();
        auto limited = args;
        limited.pool_output = "auto"; limited.pool_timeout_ms = 500;
        uint64_t elapsed = 0;
        auto const retries = mixed.pool_retries.load();
        {
            CodecScheduler::Lease occupied(offered.cpu_scheduler.get());
            auto result = std::async(std::launch::async, [&]
            { return mixed.stream_fresh_group(timed, requested, uint16_t(ids.size()), limited, Backend::fresh_receive_bytes(limited), elapsed); });
            require(!result.get() && !timed.identity().pending && !timed.identity().target_members &&
                mixed.pool_retries.load() == retries + 1, "an expired automatic whole-group stream prevented ordinary member recovery");
        }
        std::vector<Member> members;
        Producer producer{requested, nullptr, mixed, args, args.max_ram, 0, 0};
        require(producer.fill_pool(members, 0, ids.size(), 0, "", {}, nullptr, nullptr, 1, {}, 1) == ids.size() &&
            timed.append(Members(members)).accepted && contents(output / "timeout.gplot") == contents(cpu),
            "ordinary members after a whole-group timeout changed the finished plot");
    }
    auto const local_before_loss = mixed_client->stats().local_tasks;
    remote.stop(); wait_slots(1);
    // An earlier worker could have funded a wider batch. Release the
    // unstarted identity so the owner can immediately split onto local work.
    std::array<std::array<uint8_t, 32>, pool::max_generation_batch_members> wide;
    for (uint16_t i = 0; i < wide.size(); ++i) wide[i] = requested.params.get_plot_params_for_index(i).get_plot_id().data();
    require(mixed_client->generation_capacity(18, 2).batch < wide.size(), "fixture requires a batch wider than the private offer");
    WorkerCancellation cancel; cancel.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    bool refused_width = false;
    try { mixed_client->generate_packed(18, 2, wide, [](auto const&, auto) { throw std::runtime_error("unexpected wide output"); }, cancel); }
    catch (pool::UnsupportedResources const&) { refused_width = true; }
    require(refused_width, "an unstarted large batch waited for the departed worker instead of releasing its work to smaller local grants");
    generate();
    require(mixed_client->stats().local_tasks == local_before_loss + 1, "departure of a worker stopped private generation");
    session.reset(); generate();
    require(mixed_client->stats().local_tasks == local_before_loss + 2, "a broker outage stopped an admitted private device");

    // A missing sharing interface leaves the dashboard without an announcement.
    auto saved = pool::load_pool(owner.directory);
    require(bool(saved), "missing mixed owner enrollment");
    defaults.discovery = true; defaults.interfaces = {"xch-missing"}; defaults.broker_policy = pool::PairingPolicy::Invite;
    pool::configure_pool(*saved, defaults);
    auto unadvertised = args; unadvertised.pool_broker = "auto";
    pos2gpu::ComputeSession private_broker(unadvertised);
    auto const closed = private_broker.dashboard_pools();
    require(closed.size() == 1 && !closed[0].advertised && closed[0].policy == "invite" && closed[0].pairing == false,
        "an unadvertised invitation-only broker offered pairing");
}

#if defined(__linux__) || defined(_WIN32)
std::string const multi_observer_job(64, 'e');
DashboardFrame dashboard_lookup_fixture()
{
    using namespace std::chrono_literals;
    using namespace grow_controller_test;
    auto const now = DiskIoGovernor::Clock::now();
    Arguments args;
    std::vector<DiskIoGovernor::FarmingScope> scopes{{"reader.log", {{"disk-a", {}}}}, {"reader.log", {{"disk-b", {}}}},
        {"missing.log", {}}, {"mixed.log", {}}};
    args.disk_io = std::make_shared<DiskIoGovernor>(DiskIoGovernor::sample_device, 8, DiskIoGovernor::Mode::observed_farm, scopes);
    FarmingServiceRecord seen; seen.at = now; seen.log_seen = true;
    args.disk_io->record_farming_service(seen, 1000000000, 0);
    args.disk_io->record_farming_service({now - 2s, 1200000000, 1, 17, true}, 1000000000, 0);
    args.disk_io->record_farming_service(seen, 1000000000, 1);
    FarmingServiceRecord gap; gap.at = now; gap.gap = true;
    args.disk_io->record_farming_service(gap, 1000000000, 1);
    args.disk_io->record_farming_service({now - 2s, 1000000, 0, 12, true}, 1000000000, 3);
    args.disk_io->record_farming_service({now - 1s, 2000000}, 0, 3);
    args.disk_io->refresh_farming_sources(now);
    DashboardFrame frame; frame.add(DashboardFrame::farm, "Existing reader note");
    dashboard_farm_io(frame, args, now, 1000000000, {}, false);
    return frame;
}
bool matching_dashboard_lookups(DashboardFrame const& frame)
{
    if (frame.farm_observations.size() != 4) return false;
    auto const& a = frame.farm_observations;
    auto const& rows = frame.rows[DashboardFrame::farm];
    return !frame.omitted_farm_observations && rows.size() == 6 && rows[1].section == DashboardFrame::Section::farm_io &&
        rows[1].detail.find("1 of 4 harvester scopes") != rows[1].detail.npos &&
        a[0].source == a[1].source && a[0].scope.find("disk-a") != a[0].scope.npos && a[1].scope.find("disk-b") != a[1].scope.npos &&
        a[0].fallback_row == 2 && a[1].fallback_row == 3 && rows[2].section == DashboardFrame::Section::lookups &&
        a[0].deadline_ns == 1000000000 && a[0].window.completions == 1 && a[0].window.p95_ns == 1200000000 &&
        a[0].window.loaded_plots == 17 && a[0].window.counts_known && a[0].window.missed_deadline == 1 &&
        a[0].window.lookup_pressure == true && a[0].window.age_ms == 2000 && a[1].window.log_observed &&
        !a[1].window.completions && a[1].window.incomplete && !a[1].window.lookup_pressure &&
        !a[2].window.log_observed && !a[2].window.completions && !a[2].window.incomplete &&
        a[3].window.completions == 2 && !a[3].window.counts_known && !a[3].window.deadline_known && !a[3].window.lookup_pressure &&
        rows[5].detail.find("Overrun count unknown.") != std::string::npos;
}
void dashboard_filter_activity(DashboardFeed& feed, std::string const& job, FarmingOwnerHealth const& owner)
{
    using namespace std::chrono_literals;
    using grow_controller_test::dashboard_lookup;
    auto const now = std::chrono::steady_clock::now();
    DashboardFrame frame; frame.title = "Harvester activity";
    require(dashboard_farm_estimate(1.25L) == "1.25 s" && dashboard_farm_estimate(-1) == "Unknown" &&
        dashboard_farm_estimate(std::ldexp(1.0L, 65) / 1e9L) == "Unknown" &&
        dashboard_farm_estimate(std::numeric_limits<long double>::quiet_NaN()) == "Unknown",
        "farm duration outside the nanosecond range produced a misleading estimate");
    FarmingServiceWindow w;
    w.filtered_plots = 2; w.filter_expires = now + 4s;
    w.forecast_plots = 3; w.forecast_point = 11; w.forecast_in_ms = 1800; w.forecast_expires = now + 3s;
    dashboard_lookup(frame, "reader", "first disk", w, 0, now);
    FarmingServiceWindow measured; measured.completions = 1; measured.missed_deadline = 1;
    measured.p50_ns = measured.p95_ns = measured.max_ns = 1100000000;
    dashboard_lookup(frame, "reader", "second disk", measured, 1000000000, now);
    FarmingServiceWindow untimed; untimed.forecast_plots = 1; untimed.forecast_point = 12; untimed.forecast_expires = now + 3s;
    dashboard_lookup(frame, "reader", "third disk", untimed, 0, now);
    auto const& fallback = frame.rows[DashboardFrame::farm].front().detail;
    auto const pending = "at least 1 plot at signage point 12, arrival time unknown";
    auto distant = w; distant.forecast_point = 0; distant.forecast_in_ms = 150000;
    require(dashboard_filter_forecast(distant) == "at least 3 plots at signage point 0, in about 2.5 min",
        "a distant sub-slot boundary looked like an immediate or missing lookup");
    require(dashboard_filter_forecast(w) == "at least 3 plots at signage point 11, in 1.8 s" &&
        dashboard_filter_forecast(untimed) == pending && dashboard_farm_status(untimed) == "Filter forecast" &&
        frame.rows[DashboardFrame::farm].back().detail.find(pending) != fallback.npos,
        "owner view lost a known point or invented an arrival time");
    require(fallback.find("2 plots passed the harvester filter") != fallback.npos &&
        fallback.find("at least 3 plots at signage point 11") != fallback.npos && fallback.find("Median") == fallback.npos &&
        dashboard_farm_status(w) == "Filter passed" && dashboard_farm_summary(frame.farm_observations).starts_with("1 source over deadline"),
        "filter activity hid late lookups, fabricated latency or lost the older monitor's text");
    w.lookup_pressure = true; require(dashboard_farm_status(w) == "Slow lookups", "filter activity hid slow lookups");
    w.missed_deadline = 1; require(dashboard_farm_status(w) == "Over deadline", "filter activity hid an overrun");

    feed.publish(frame);
    auto attached = DashboardFeed::read(job, owner);
    require(attached && attached->farm_observations.size() == 3, "attached filter sources missing");
    auto const& live = attached->farm_observations.front().window;
    require(live.filtered_plots == 2 && live.forecast_plots == 3 && live.forecast_point == 11 &&
        live.forecast_in_ms && *live.forecast_in_ms <= 1800 && !live.completions && !live.lookup_pressure &&
        live.forecast_expires == decltype(now){} && live.filter_expires == decltype(now){} &&
        dashboard_filter_forecast(attached->farm_observations[2].window) == pending &&
        attached->farm_observations[1].window.missed_deadline == 1 && !attached->farm_observations[1].window.filtered_plots,
        "detached view mixed source evidence, timings or clocks");

    std::array<char, 1024> page{};
    auto const count = dashboard_feed_detail::write_farm_observations(page, frame, now + 900ms);
    auto view = frame;
    auto read = [&](auto input, uint64_t age) -> FarmingServiceWindow const& {
        require(dashboard_feed_detail::read_farm_observations(input, view, age), "lookup record rejected");
        return view.farm_observations.at(0).window;
    };
    auto const& soon = read(std::span(page).last(count), 300);
    require(soon.filtered_plots == 2 && soon.forecast_in_ms == 600 && dashboard_filter_forecast(soon).ends_with("in 600 ms") &&
        dashboard_filter_forecast(view.farm_observations[2].window) == pending, "attached forecast lost its timing evidence");
    auto const& due = read(page, 1000);
    require(due.forecast_plots == 3 && due.forecast_in_ms == 0 && dashboard_filter_forecast(due).ends_with("due now") &&
        dashboard_farm_status(view.farm_observations[2].window) == "Filter forecast",
        "a due positive forecast disappeared during its live reservation");
    auto const& later = read(page, 2100);
    require(later.filtered_plots == 2 && !later.forecast_plots && !later.forecast_point &&
        !view.farm_observations[2].window.forecast_plots && !view.farm_observations[2].window.forecast_in_ms,
        "an expired forecast outlived its reservation or removed an observed filter pass");
    require(!read(page, 3100).filtered_plots, "an expired filter pass survived in an attached view");

    dashboard_feed_detail::FarmFooter legacy;
    std::memcpy(&legacy, std::span(page).last(sizeof(legacy)).data(), sizeof(legacy));
    auto const& old = read(std::span(page).last(legacy.bytes), 0);
    require(!old.filtered_plots && !old.forecast_plots && view.farm_observations[1].window.p95_ns == measured.p95_ns &&
        view.rows[DashboardFrame::farm].front().detail == fallback,
        "the original lookup attachment lost latency or invented new activity");
    auto malformed = page;
    auto const start = malformed.size() - count;
    uint64_t bad = 99; std::memcpy(malformed.data() + start, &bad, sizeof(bad));
    require(!read(malformed, 0).filtered_plots && view.farm_observations[1].window.missed_deadline == 1,
        "malformed optional activity corrupted valid lookup observations");
}
void dashboard_many_lookups(DashboardFeed& feed, std::string const& job, FarmingOwnerHealth const& owner)
{
    using namespace grow_controller_test;
    using Frame = DashboardFrame;
    auto now = DiskIoGovernor::Clock::now();
    Arguments args;
    std::vector<DiskIoGovernor::FarmingScope> scopes;
    for (size_t i = 0; i < 270; ++i) scopes.push_back({"harvester-" + std::to_string(i) + ".log", {}});
    args.disk_io = std::make_shared<DiskIoGovernor>(DiskIoGovernor::sample_device, 8, DiskIoGovernor::Mode::observed_farm, scopes);
    args.disk_io->record_farming_service({now, 1800000000, 1, 17, true}, 1000000000, 230);
    args.disk_io->record_farming_service({now - std::chrono::seconds(1), 120000000}, 0, 230);
    Frame frame; frame.title = "Large farm";
    dashboard_farm_io(frame, args, now, 1000000000, {}, false);
    require(frame.farm_observations.size() == 256 && frame.omitted_farm_observations == 14 &&
        frame.farm_observations[230].window.missed_deadline == 1 && !frame.farm_observations[230].window.deadline_known &&
        frame.farm_observations[230].fallback_row == 231 && frame.rows[Frame::farm][231].detail.find("1800.0 ms") != std::string::npos &&
        frame.rows[Frame::farm][231].detail.find("At least 1 observed overrun.") != std::string::npos && !frame.farm_observations.back().fallback_row,
        "a large owner lost a later harvester or linked a fallback beyond the existing Farm view");
    feed.publish(frame);
    auto attached = DashboardFeed::read(job, owner);
    require(attached && attached->farm_observations.size() > 16 && attached->farm_observations.size() < 230 &&
        attached->omitted_farm_observations == scopes.size() - attached->farm_observations.size() &&
        attached->rows[Frame::farm].size() > 231 && attached->rows[Frame::farm][231].value == "harvester-230.log" &&
        attached->rows[Frame::farm][231].detail == frame.rows[Frame::farm][231].detail &&
        std::any_of(attached->farm_observations.begin(), attached->farm_observations.end(),
            [](auto const& o) { return o.fallback_row == 231 && o.source == "harvester-230.log" && o.window.missed_deadline == 1; }),
        "a full live attachment lost an overrun, its text fallback or the omitted source count");
    auto const issues = dashboard_actions(*attached);
    require(issues.size() == 2 && issues.front().value == "harvester-230.log   Over deadline" &&
        issues.back().value == "Partial snapshot", "quiet sources hid the late reader from Actions");
}
int dashboard_reader(char** argv)
{
    FarmingOwnerHealth owner; owner.lock_held = owner.local_process_proven = owner.heartbeat_current = true;
    owner.local_pid = std::stoull(argv[2]); owner.local_process_start = std::stoull(argv[3]);
    auto const marker = file_io::native_path(argv[4]);
    (void)DashboardFeed::read(multi_observer_job, owner);
    { std::ofstream ready(marker); require(bool(ready), "could not signal observer readiness"); }
    auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    do
    {
        auto frame = DashboardFeed::read(multi_observer_job, owner);
        if (frame && frame->title == "Shared owner" && frame->rows[DashboardFrame::resources].size() == 1 &&
            frame->rows[DashboardFrame::resources].front().value == "resource visible" && matching_dashboard_lookups(*frame)) return 0;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    } while (std::chrono::steady_clock::now() < until);
    return 1;
}
int run_dashboard_reader(FarmingOwnerHealth const& owner, fs::path const& marker)
{
    auto const self = group_grow::calibration_process::executable();
#ifdef _WIN32
    auto const pid = std::to_wstring(owner.local_pid), start = std::to_wstring(owner.local_process_start);
    // _wspawnl passes its arguments through the Windows command-line parser.
    auto const exe = profile_detail::windows_argument(self.native());
    auto const ready = profile_detail::windows_argument(marker.native());
    return int(::_wspawnl(_P_WAIT, self.c_str(), exe.c_str(), L"--dashboard-reader", pid.c_str(),
        start.c_str(), ready.c_str(), static_cast<wchar_t const*>(nullptr)));
#else
    std::array<std::string, 5> args{self.string(), "--dashboard-reader", std::to_string(owner.local_pid),
        std::to_string(owner.local_process_start), marker.string()};
    std::array<char*, 6> command{};
    for (size_t i = 0; i < args.size(); ++i) command[i] = args[i].data();
    pid_t child = -1;
    if (::posix_spawn(&child, self.c_str(), nullptr, nullptr, command.data(), environ)) return -1;
    int status = 0;
    while (::waitpid(child, &status, 0) < 0) if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}
#endif
void dashboard_resource_history()
{
    using Frame = DashboardFrame;
    using Kind = Frame::ResourceKind;
#ifdef __linux__
    {
        Directory root;
        auto const slot = root.path / "0000:03:00.0";
        auto const chip = root.path / "hwmon0";
        using hardware_telemetry_detail::temperature_alarm;
        require(temperature_alarm(chip).empty(), "unavailable sensor reported an alarm");
        fs::create_directories(chip);
        for (auto const* file : {"temp1_input", "temp2_alarm", "temp3_max_alarm", "temp4_lcrit_alarm",
                                 "temp_crit_alarm", "temp0_crit_alarm", "power1_crit_alarm", "temp5x_crit_alarm"})
            std::ofstream(chip / file) << "1\n";
        std::ofstream(chip / "temp1_crit_alarm") << "0\n";
        std::ofstream(chip / "temp2_crit_alarm") << "1x\n";
        require(temperature_alarm(chip).empty(), "unrelated or invalid sensor reading triggered cooldown");
        std::ofstream(chip / "temp2_crit_alarm") << "1\n";
        require(temperature_alarm(chip) == "temp2", "a second GPU sensor could not request cooldown");
        std::ofstream(chip / "temp2_crit_alarm") << "0\n";
        std::ofstream(chip / "temp10_emergency_alarm") << "1\n";
        require(temperature_alarm(chip) == "temp10", "emergency alarm or cleared sensor was ignored");
        auto const driver = root.path / "test-driver";
        fs::create_directories(slot); fs::create_directories(driver / "module");
        std::ofstream(slot / "class") << "0x030000\n";
        std::ofstream(slot / "modalias") << "pci:vendor-device-A\n";
        fs::create_directory_symlink(driver, slot / "driver");
        auto fingerprint = [&] {
            std::ostringstream text;
            hardware_telemetry_detail::accelerator_scope(text, root.path);
            return text.str();
        };
        std::ofstream(driver / "module/version") << "1\n";
        auto const original = fingerprint();
        std::ofstream(slot / "gpu_busy_percent") << "97\n";
        require(!original.empty() && original == fingerprint(), "transient GPU activity changed the hardware key");
        std::ofstream(driver / "module/version") << "2\n";
        auto const upgraded = fingerprint();
        std::ofstream(slot / "modalias") << "pci:vendor-device-B\n";
        require(original != upgraded && upgraded != fingerprint(), "a driver or GPU replacement retained the same hardware key");
        fs::remove(driver / "module/version");
        auto const builtin = fingerprint();
        std::ofstream(driver / "module/srcversion") << "bb23\n";
        require(builtin != fingerprint(), "a rebuilt driver without a release number reused its hardware key");
        auto cpu = [](std::string const& model, std::string const& freq, std::string const& revision) {
            std::istringstream info("processor : 0\nvendor_id : CPU\nmodel name\t: " + model +
                "\ncpu MHz : " + freq + "\nmicrocode : " + revision + "\nSerial : excluded\n\n");
            return hardware_telemetry_detail::processor_scope(info);
        };
        auto const first = cpu("A", "3400", "12");
        require(!first.empty() && first.find("excluded") == first.npos && first == cpu("A", "900", "12") &&
            first != cpu("B", "3400", "12") && first != cpu("A", "3400", "13") && cpu("", "900", "13").empty(),
            "local CPU comparison needs a stable model and revision, independent of clocks and serial numbers");
    }
    {
        Directory root;
        auto zone = [&](std::string const& path, std::string_view name, std::string_view reading) {
            fs::create_directory(root.path / path);
            std::ofstream(root.path / path / "name") << name << '\n';
            std::ofstream(root.path / path / "energy_uj") << reading << '\n';
        };
        zone("intel-rapl:0", "package-0", "1000000");
        zone("intel-rapl-mmio:0", "package-0", "2000000");
        zone("intel-rapl:0:0", "core", "1100000");
        zone("intel-rapl:1", "package-1", "0");
        zone("intel-rapl:2", "package-2", "unavailable");
        auto packages = hardware_telemetry_detail::package_counters(root.path);
        require(packages.size() == 2 && packages.contains("0") && packages.contains("1"), "CPU power counted overlapping or unavailable domains");
        auto& cpu = packages.at("0");
        DashboardJob activity;
        require(!cpu.sample(1000000, 0, activity.progress()) && cpu.sample(91000000, 1, activity.progress()) == 90,
            "CPU energy did not need a contiguous pair of samples");
        activity.published(2, 0, {}, {}, {}, 1ull << 31);
        require(cpu.sample(361000000, 1, activity.progress()) == 270 && cpu.energy.per_member() == 0.05 &&
            cpu.energy.per_tib() == 0.0512, "CPU energy double averaged the interval or counted the initial counter");
        require(!cpu.sample(1, 1, activity.progress()) && !cpu.energy.per_member() && !cpu.sample({}, 1, activity.progress()) &&
            !cpu.sample(90000000, 1, activity.progress()) && !cpu.sample(150000000, 6, activity.progress()),
            "CPU energy spanned a reset, missing counter or missing interval");
    }
#endif
    DashboardJob job;
    auto const limited = hardware_telemetry_detail::clock_limits(0x04 | 0x40);
    require(limited.find("Thermal throttling") != limited.npos && limited.find("Power limit") != limited.npos &&
        hardware_telemetry_detail::clock_limits(0x01 | 0x08).empty() &&
        hardware_telemetry_detail::clock_limits(0x20).find("Thermal throttling") != limited.npos,
        "device event reasons attributed power or idle clocks to a thermal limit");
    hardware_telemetry_detail::ThermalHold cooling;
    auto const epoch = std::chrono::steady_clock::time_point{};
    unsigned probes = 0;
    auto held = [&](unsigned ms, unsigned reasons) {
        return cooling.active(epoch + std::chrono::milliseconds(ms), [&] {
            ++probes;
            return hardware_telemetry_detail::thermal_limit(reasons);
        });
    };
    require(!held(0, 0x04 | 0x80) && held(1000, 0x20) && held(1750, 0) && probes == 2 &&
        held(5000, 0x40) && held(6000, 0) && held(9999, 0) && !held(10000, 0),
        "thermal admission ignored cooling, a renewed alarm, sampling cost or automatic recovery");
    hardware_telemetry_detail::Energy energy;
    energy.sample(180, 0, job.progress());
    require(!energy.per_member(), "an unpublished group was charged for energy");
    job.published(2, 0, {}, {}, {}, 1ull << 31);
    energy.sample(180, 2, job.progress());
    require(energy.per_member() == 0.05 && energy.per_tib() == 0.0512,
        "device energy did not match new durable members and bytes");
    energy.sample(180, 1, job.progress());
    require(energy.per_member() == 0.05, "unpublished energy was charged to a previous group");
    job.published(3, 2, {}, {}, {}, 1ull << 32);
    energy.sample(180, 1, job.progress());
    require(energy.per_member() && !energy.per_tib(), "an inherited prefix was reported as fresh bytes");
    energy.sample(180, 15, job.progress());
    require(!energy.per_member() && !energy.per_tib(), "a missing device interval was treated as measured power");
    hardware_telemetry_detail::History history;
    history.begin(0);
    history.record(Kind::network_receive, "port", {}, 125000000);
    history.begin(780);
    history.record(Kind::network_receive, "port", 0, 125000000);
    history.begin(1920); // The interface disappeared for this observation.
    history.begin(6150);
    history.record(Kind::network_receive, "port", 32000, 125000000);
    history.begin(6150);
    require(history.series().size() == 1 && history.series()[0] == Frame::ResourceSeries{
        Kind::network_receive, "port", 125000000, {{0, {}}, {780, 0}, {1920, {}}, {6150, 32000}}},
        "a missing, idle, delayed or repeated resource observation changed the measured interval");
    for (size_t t = 1; t <= Frame::resource_samples + 1; ++t)
    {
        history.begin(6150 + t * 1000);
        for (unsigned i = 0; i < 60; ++i) history.record(Kind::disk_write, "disk" + std::to_string(i), i);
    }
    require(history.series().size() == Frame::resource_devices &&
        std::all_of(history.series().begin(), history.series().end(), [](auto const& s) {
            return s.kind == Kind::disk_write && s.samples.size() == Frame::resource_samples &&
                s.samples.front().at_ms == 8150 && !s.scale;
        }), "resource history grew with the device inventory or retained an expired interface");

    Frame::ResourceSeries slow{Kind::disk_write, "disk", {}, {
        {0, 0}, {5000, 4}, {10000, 8}, {15000, 4}, {20000, {}}, {25000, 2}, {50000, 6}}};
    DashboardGraph graph(slow, 51, 2, 0, 50000);
    auto const& baseline = graph.rows.back();
    require(baseline[0] == '_' && baseline.substr(1, 15).find(' ') == std::string::npos &&
        baseline.substr(16, 9) == std::string(9, ' ') && baseline[25] != ' ' &&
        baseline.substr(26, 24) == std::string(24, ' ') && baseline[50] != ' ',
        "five-second readings, measured zero, an unknown sample or a long gap drew an incorrect chart");

    Frame web;
    web.member_limit_progress.emplace(2, 10);
    web.resource_history = {slow, {Kind::gpu_activity, "<gpu> & screen", 100, {{50000, {}}}}};
    web.add(Frame::overview, "Run details");
    web.panels[0].heading = "Compute";
    web.panels[0].rows[0] = {"Eligible worker", "Barn <CPU>"};
    web.latest_output = "drive & folder/group.gplot";
    web.add(Frame::workers, "<worker>", "farm & operator");
    web.add_destination({"</th><script>", "offline"});
    web.add_destination({"Drive B", "paused", false, 1, 2, {}, {}, 2, 4});
    web.add_destination({"Drive C", "running", true, 0, 0, 0, 0, 1, 2});
    web.add_destination({"Drive \"D\"", "planned", false, {}, {}, {}, {}, 1, 2});
    web.add(Frame::decisions, "Drive B", "The scheduler checks again automatically.", Frame::Section::waiting);
    web.add(Frame::stages, "Past failure", "Already resolved");
    auto const actions = dashboard_actions(web);
    require(actions.size() == 2 && actions[0].detail.find("original drive") != std::string::npos &&
        actions[1].value == "Drive B", "actions lost an offline drive or a wait, or revived a resolved event");
    web.state = "Drive B";
    auto const waiting = dashboard_actions(web);
    require(waiting.size() == 2 && waiting.front().value == web.state && waiting.back().value == actions[0].value,
        "another warning obscured the current wait or a drive warning disappeared");
    web.state.clear();
    auto html = DashboardWeb::render(web);
    auto const& path = web.ledger[1].path;
    auto const target = "drive-" + file_io::identity_hex({reinterpret_cast<uint8_t const*>(path.data()), path.size()});
    require(html.find("href=\"#" + target + "\" aria-label=\"Drive 2, Drive B, Paused\"") != html.npos &&
        html.find("id=\"" + target + "\" tabindex=\"-1\"><th scope=\"row\">2 · Drive B</th>") != html.npos &&
        html.find("aria-label=\"Drive 4, Drive &quot;D&quot;, Planned\"") != html.npos &&
        html.find("tabindex=\"0\" role=\"region\" aria-label=\"Drive counts\"") != html.npos &&
        html.find(">! 1</a>") != html.npos && html.find(">= 2</a>") != html.npos && html.find(">&gt; 3</a>") != html.npos,
        "drive map lost a status or link to its drive");
    auto reordered = web;
    reordered.ledger.back().state = "offline";
    reordered.prioritize_destinations();
    auto const refreshed = DashboardWeb::render(reordered);
    require(refreshed.find("href=\"#" + target + "\" aria-label=\"Drive 3, Drive B, Paused\"") != refreshed.npos &&
        refreshed.find("id=\"" + target + "\" tabindex=\"-1\"><th scope=\"row\">3 · Drive B</th>") != refreshed.npos,
        "a newly offline drive redirected a link to another destination on refresh");
    Frame remounted;
    remounted.add_destination({path, "paused"});
    remounted.add_destination({path, "unavailable"});
    auto const before = DashboardWeb::render(remounted);
    remounted.prioritize_destinations();
    auto const after = DashboardWeb::render(remounted);
    require(before.find("href=\"#" + target + "\" aria-label=\"Drive 1, Drive B, Paused\"") != before.npos &&
        before.find("href=\"#" + target + "-2\" aria-label=\"Drive 2, Drive B, Unavailable\"") != before.npos &&
        after.find("href=\"#" + target + "-2\" aria-label=\"Drive 1, Drive B, Unavailable\"") != after.npos &&
        after.find("href=\"#" + target + "\" aria-label=\"Drive 2, Drive B, Paused\"") != after.npos &&
        after.find("id=\"" + target + "-2\" tabindex=\"-1\" class=\"warning\"><th scope=\"row\">1 · Drive B</th>") != after.npos &&
        after.find("id=\"" + target + "\" tabindex=\"-1\"><th scope=\"row\">2 · Drive B</th>") != after.npos,
        "a returning drive and the offline member at its mount point shared or exchanged links");
    require(html.find("Saved</td><td>1<small>2 planned") != html.npos &&
        html.find("Disk</td><td>0<small>1 planned") != html.npos && html.find("Plan</td><td>—") != html.npos &&
        html.find("Eligible worker</dt><dd>Barn &lt;CPU&gt;") != html.npos &&
        html.find("Latest output</dt><dd>drive &amp; folder/group.gplot") != html.npos,
        "web status confused saved, inspected and planned counts or omitted the current producer or output path");
    for (auto state : {"inspection-incomplete", "publication-pending", "legacy-checkpoint-blocked", "misplaced-outputs",
        "unresponsive-owner", "owner-unconfirmed", "stale-owner", "observations-unavailable", "owner-unavailable"})
    {
        Frame::Ledger interrupted{"disk", state};
        require(interrupted.mark() == "!" && interrupted.needs_attention() && !interrupted.action().empty(),
            "a blocked drive lost its recovery guidance");
    }
    Frame::Ledger detached{"disk", "detached", true, 0, 0, 1, 2};
    require(detached.needs_attention() && detached.action().find("backup") != std::string_view::npos &&
        detached.action().find("rebuild") == std::string_view::npos, "a detached destination offered to rebuild a missing plot");
    require(html.find("2 of 10 member limit") != html.npos && html.find("10 members complete") == html.npos &&
        html.find("<svg") != html.npos && html.find("50.0 seconds") != html.npos &&
        html.find("&lt;gpu&gt; &amp; screen") != html.npos && html.find("Unmeasured") != html.npos &&
        html.find("href=\"#workers\"") != html.npos && html.find("id=\"workers\"") != html.npos &&
        html.find("&lt;worker&gt;") != html.npos && html.find("<script") == html.npos && html.find("Actions (2)") != html.npos,
        "web status lost a capacity limit, measurement gap, navigation link or text escaping");
    web.role = Frame::Role::fill;
    web.progress.emplace(10, 10);
    DashboardJob::Replot{0, 1, 1}.describe(web);
    html = DashboardWeb::render(web);
    require(html.find("10 of 10 members on disk") != html.npos && html.find("10 members complete") == html.npos &&
        html.find("Awaiting farm</dt><dd>1") != html.npos && html.find("Delete ahead</dt><dd>Off") != html.npos,
        "a published replot appeared completed while still awaiting farming confirmation");
#if defined(__linux__) || defined(_WIN32)
    auto lookups = dashboard_lookup_fixture();
    FarmingServiceWindow quiet; quiet.log_observed = true;
    lookups.farm_observations.push_back({"quiet", "disk", quiet, {}});
    std::swap(lookups.farm_observations[0], lookups.farm_observations[1]);
    html = DashboardWeb::render(lookups);
    require(html.find("id=\"lookups\"") != html.npos && html.find("Over deadline</td>") < html.find("Partial log</td>") &&
        html.find("tabindex=\"0\" role=\"region\" aria-label=\"Harvester lookups\"") != html.npos &&
        html.find(">1.20 s</td>") != html.npos && html.find("No recent data</td><td>-") != html.npos &&
        html.find("Partial log</td><td>-") != html.npos && html.find("No completions</td><td>0") != html.npos,
        "web status confused an incomplete log with a quiet window or hid an overrun");
#endif

    require(dashboard_pace(0.001) == "<0.01 s/member" && dashboard_pace(1.63) == "1.63 s/member",
        "the publication rate lost a fast member or rounded away hundredths");
    Frame::ResourceSeries cpu{Kind::process_cpu, "Plotter CPU", 8, {{0, {}}, {1000, 2}}};
    DashboardGraph budget(cpu, 12, 2, 0, 1000);
    require(budget.ceiling == 8 && budget.rows.back().back() == '4' && budget.scale_label(cpu) == "Budget 8.0 cores",
        "a two-core sample filled the CPU graph despite an eight-thread budget");
    cpu.samples.push_back({2000, 9});
    require(DashboardGraph(cpu, 12, 2, 0, 2000).scale_label(cpu) == "Peak 9.0 cores",
        "a sample above the thread budget was labeled as the configured budget");
    Frame::ResourceSeries disk{Kind::disk_write, "sda", {}, {{0, {}}}};
    require(DashboardGraph(disk, 12, 2, 0, 0).scale_label(disk) == "Awaiting sample", "a missing disk sample appeared idle");
    disk.samples.push_back({1000, 0});
    require(DashboardGraph(disk, 12, 2, 0, 1000).scale_label(disk) == "Peak 0.0 MiB/s", "a zero disk reading appeared unmeasured");
    Frame devices;
    devices.resource_history = {cpu, disk, {Kind::network_receive, "idle", {}, {{0, 0}}},
        {Kind::network_receive, "busy", {}, {{0, 1048576}}}, {Kind::host_ram, "RAM", {}, {{0, 4096}}}};
    auto const& series = devices.resource_history;
    auto charts = dashboard_series(devices, nullptr, 5);
    require(charts.size() == 4 && charts[2]->target == "busy", "resource charts preferred an idle NIC to a busy NIC");
    charts = dashboard_series(devices, &series[2], 2);
    require(charts.size() == 2 && charts[0]->kind == Kind::process_cpu && charts[1]->target == "idle",
        "a narrow terminal hid the selected NIC");
    charts = dashboard_series(devices, &series.back(), 1);
    require(charts.size() == 1 && charts.front()->kind == Kind::host_ram,
        "the selected graph was crowded out by an earlier category");
    HardwareTelemetry host;
    Frame initial; host.sample(initial, uint64_t(1) << 30, 1);
    for (auto const& series : initial.resource_history)
    {
        require(series.samples.size() == 1 && !series.samples[0].at_ms, "a new observer inherited older host readings");
        if (series.kind == Kind::process_cpu) require(series.target == "Plotter CPU" && series.scale == 1 && !series.samples[0].value,
            "the first process CPU observation fabricated a busy interval");
        if (series.kind == Kind::host_ram) require(series.target == "Host RAM" && series.scale && series.samples[0].value &&
            *series.samples[0].value <= *series.scale, "available host RAM lost its observed capacity");
    }
    require(std::any_of(initial.resource_history.begin(), initial.resource_history.end(), [](auto const& s) {
        return s.kind == Kind::process_cpu;
    }), "owner CPU history was absent on the first host poll");
}

void dashboard_activity_headline()
{
    using namespace grow_controller_test;
    auto const consumer = wait_bit(ControllerWait::consumer);
    auto const waits = consumer | wait_bit(ControllerWait::batch_full) | wait_bit(ControllerWait::destination_lanes);
    require(progress_waits(waits, true) == "the current batch to drain" && progress_waits(consumer, true) == "work already in progress" &&
        progress_waits(waits) == "work already in progress, the current batch to drain, a destination slot",
        "controller headline or detail lost a wait reason");

    Arguments args; args.dashboard_job = std::make_shared<DashboardJob>();
    WorkerClientConfig client;
    Backend::observe_pool(client, args);
    WorkerGenerationCapacity capacity;
    capacity.control_ns = 1; capacity.roster = std::make_shared<pool::GenerationRoster>();
    auto& admission = capacity.availability.admission.emplace();
    admission.registered = 1;
    auto headline = [&](std::string const& activity, bool generation_only) {
        DashboardFrame frame; frame.state = activity;
        args.dashboard_job->fill(frame, true, 0, false, {}, generation_only);
        return frame.state;
    };
    client.generation_capacity_changed(18, 2, capacity);
    require(args.dashboard_job->generation_wait() == "No eligible worker for this member" &&
        headline("Now generating members", true) == "No eligible worker for this member" &&
        headline("2 stages active", false) == "2 stages active", "pool admission hid active I/O or claimed generation on an ineligible worker");
    admission.eligible = 1;
    client.generation_capacity_changed(18, 2, capacity);
    require(headline("Now generating members", true) == "Eligible worker slots are busy", "occupied slots were attributed to this job");
    admission.available_slots = 1;
    client.generation_capacity_changed(18, 2, capacity);
    require(args.dashboard_job->generation_wait().empty() &&
        headline("Now generating members", true) == "Now generating members", "a freed slot retained a stale admission headline");
    auto topology = std::make_shared<pool::GenerationRoster>();
    topology->routes.push_back({"id", "process", {"worker", 18445}, "worker", "GPU", 1, 1});
    capacity.roster = topology;
    auto offered = std::make_shared<pool::GenerationRoster>(*topology);
    capacity.packed_roster = offered;
    auto& route = offered->routes.front();
    route.cpu_packed_batch = capacity.slots = 1;
    route.gpu_packed_batch = capacity.batch = 4;
    client.generation_capacity_changed(18, 2, capacity);
    FillCompletionForecast forecast;
    forecast.members.expected = 4;
    args.dashboard_job->plan_fill(forecast);
    auto observed = [&] {
        client.generation_capacity_changed(18, 2, capacity);
        return args.dashboard_job->fill_prediction()->schedule_observed;
    };
    auto schedule = [&] { args.dashboard_job->schedule_fill(4, 60, 0, "compute", 0, false, {}, false); };
    schedule();
    require(observed(), "an unchanged worker offer discarded a current schedule");
    route.cpu_packed_batch = 2;
    require(!observed(), "a different CPU batch width kept the schedule under the same pool maximum");
    schedule();
    route.gpu_packed_batch = capacity.batch = 2;
    require(!observed(), "a narrower GPU batch retained the previous schedule");
    schedule();
    route.endpoint.port = 19445;
    require(!observed(), "a changed worker endpoint kept the previous schedule");
    args.local_compute = true;
    Backend::observe_pool(client, args);
    admission.eligible = admission.available_slots = 0;
    client.generation_capacity_changed(18, 2, capacity);
    require(headline("Now generating members", true) == "Now generating members", "remote capacity hid local generation");
}

void dashboard_pool_generation()
{
    using namespace grow_controller_test;
    using Frame = DashboardFrame;
    std::string const first(64, 'a'), second(64, 'b');
    DashboardPoolHistory history;
    history.delivered(first, 2, 100);
    auto early = history.snapshot(500);
    require(early.complete && early.all == Frame::PoolPerformance{2, 2, 400} && !early.all.seconds_per_member(early.window_ms),
        "a subsecond generation observation produced a pool pace");
    history.delivered(second, 3, 59000);
    history.delivered(first, 4, 59000);
    auto sample = history.snapshot(60000);
    require(sample.window_ms == 59000 && sample.all == Frame::PoolPerformance{9, 7, 1000} &&
        sample.pools.at(first) == Frame::PoolPerformance{6, 4, 1000} && sample.pools.at(second) == Frame::PoolPerformance{3, 3, 1000} &&
        sample.all.seconds_per_member(sample.window_ms) == 59. / 7,
        "overlapping pools did not share one actual owner window or expired batch");
    auto idle = history.snapshot(120000);
    require(idle.all == Frame::PoolPerformance{9, 0, 61000} && !idle.all.seconds_per_member(idle.window_ms),
        "an idle pool retained a recent pace or forgot its validated generation");
    for (size_t i = 0; i < Frame::Pool::limit; ++i) history.delivered(stream_state::digest(std::to_string(i)), 1, 120000);
    auto bounded = history.snapshot(120000);
    require(!bounded.complete && bounded.pools.size() == Frame::Pool::limit && bounded.all.members == 9 + Frame::Pool::limit,
        "rotating pool selections exceeded the display bound or lost the all-pools total");

    Arguments args; args.dashboard_job = std::make_shared<DashboardJob>();
    WorkerClientConfig config; Backend::observe_pool(config, args);
    WorkerTaskObservation task; task.worker_identity = "worker"; task.worker_instance = "first process";
    task.kind = pool::Kind::GenerateCpu; task.broker_pool_id = first;
    task.member_id_count = 2; config.generation_failed(task, "no validated result");
    config.observe(task);
    task.kind = pool::Kind::Pack; task.work_units = 12; task.member_id_count = 0; config.observe(task);
    task.kind = pool::Kind::GenerateGpu; task.member_id_count = 3; task.broker_pool_id = second;
    task.local_direct = true; config.observe(task);
    task.worker_instance = "reconnected"; task.broker_pool_id = first; task.member_id_count = 1; config.observe(task);
    task.broker_pool_id.reset(); config.observe(task); // Private executor, without a broker lease.
    task.broker_pool_id = ""; config.observe(task);   // Explicit broker with no saved enrollment.
    Frame frame; args.dashboard_job->fill(frame, true);
    require(frame.pool_generation && !frame.pool_generation->complete && frame.pool_generation->all.members == 7 &&
        frame.pool_generation->pools.size() == 2 && frame.pool_generation->pools.at(first).members == 3 &&
        frame.pool_generation->pools.at(second).members == 3 && frame.metrics[1].detail == "0",
        "pool generation credited a failed lease, private executor, codec window or publication");

    std::array<char, 4096> storage{};
    frame.activity_start = 0;
    auto const length = dashboard_feed_detail::write_operations(storage, frame);
    Frame decoded;
    require(dashboard_feed_detail::read_operations(std::span(storage).first(length), decoded) &&
        decoded.pool_generation == frame.pool_generation && decoded.activity_start == 0, "attachment lost validated pool generation");
    require(dashboard_feed_detail::read_operations(std::span(storage).first(length - 1), decoded) &&
        !decoded.pool_generation && decoded.activity_start == 0 && decoded.role == Frame::Role::fill,
        "a partial pool trailer changed the legacy fill frame");
    std::array<char, 240> limited{};
    auto const used = dashboard_feed_detail::write_operations(limited, frame);
    require(dashboard_feed_detail::read_operations(std::span(limited).first(used), decoded) && decoded.pool_generation &&
        !decoded.pool_generation->complete && decoded.pool_generation->all == frame.pool_generation->all && decoded.pool_generation->pools.empty(),
        "a full attach page lost the aggregate or reported complete attribution for omitted pools");
}

void dashboard_large_farm()
{
    DashboardFrame frame;
    for (size_t lane = 0; lane < 270; ++lane)
    {
        DashboardFrame::Ledger drive{"disk " + std::to_string(lane), "active", true, 0, 0, 0, 0, 1, 2, lane};
        if (lane == 268) drive.state = "offline";
        if (lane == 269) { drive.missing_files = 1; drive.missing_members = 2; }
        frame.add_destination(std::move(drive));
    }
    frame.prioritize_destinations();
    require(frame.omitted_destinations == 270 - DashboardFrame::row_limit && frame.ledger[0].needs_attention() &&
        frame.ledger[1].needs_attention() && frame.ledger[2].lane == 0, "large farm hid a late offline or missing drive");
    DashboardJob fill;
    FillCompletionForecast forecast;
    fill.plan_fill(forecast, {frame.ledger, frame.omitted_destinations, 12});
    fill.published(2, 0, DashboardJob::LaneFile{0,0}, "first");
    fill.published(2, 0, DashboardJob::LaneFile{255,0}, "omitted");
    fill.published(2, 0, DashboardJob::LaneFile{269,0}, "repaired", "active");
    DashboardFrame updated;
    fill.fill(updated, false);
    uint64_t shown = 0;
    for (auto const& drive : updated.ledger)
    {
        require(drive.members == (drive.lane == 0 || drive.lane == 269 ? 2 : 0) && drive.missing_files == 0,
            "display order changed which drive received a publication");
        shown += *drive.members;
    }
    require(shown == 4 && fill.progress().fresh == 6, "omitted drive lost global progress or changed visible counts");
    for (auto reason : {DashboardJob::Wait::inventory, DashboardJob::Wait::drives, DashboardJob::Wait::all_drives})
    {
        fill.pacing("Waiting for storage", reason);
        DashboardFrame waiting;
        fill.fill(waiting, false);
        auto const actions = dashboard_actions(waiting);
        require(!actions.empty() && actions.front().detail.find("Ctrl-C in the plotting terminal") != std::string::npos,
            "a storage wait suggested stopping the observer");
        if (reason == DashboardJob::Wait::all_drives)
        {
            auto const page = DashboardWeb::render(waiting);
            require(!waiting.progress && !waiting.member_limit_progress && waiting.metrics[1].detail == "6" &&
                page.find("Last known members") != page.npos && page.find("Last known groups") != page.npos &&
                page.find("groups at last check") != page.npos && page.find("on disk") == page.npos,
                "offline drives were counted as a current observation");
        }
        else require(waiting.progress == updated.progress, "a partial storage wait hid the available inventory");
    }
    fill.pacing({});
    DashboardFrame checking;
    fill.fill(checking, false);
    require(!checking.progress && checking.metrics[1].value == "Last known members",
        "clearing the drive wait made the previous audit current");
    fill.plan_fill(forecast, {updated.ledger, updated.omitted_destinations, 12, fill.progress().files, fill.progress().fresh});
    DashboardFrame returned;
    fill.fill(returned, false);
    require(returned.progress && returned.progress == updated.progress && returned.metrics[1].value == "Members on disk",
        "a fresh audit failed to restore live progress after a drive outage");

    namespace json = group_grow::farm::inventory_detail;
    frame.ledger[0] = {"C:\\private\\disk 1\\", "offline", false, {}, {}, {}, {}, 1, 2};
    frame.ledger[1].path = "/private/" + std::string(92, 'x') + "\xc3\xa9-long";
    frame.ledger[2].path = "/private/\xff";
    std::ostringstream record;
    write_dashboard_json(record, frame, nullptr, "large-farm");
    auto const report = profile_detail::JsonReader(record.view()).read();
    auto const& drives = json::required_field(report, "destinations").items;
    require(json::string(report, "jobId") == "large-farm" && drives.size() == 24 &&
        json::integer(report, "omittedDestinations") == 270 - drives.size(),
        "local progress lost the job or miscounted destinations outside the display limit");
    require(json::string(drives[0], "label") == "disk 1" && json::string(drives[0], "state") == "offline" &&
        json::boolean(drives[0], "attention") && json::string(drives[0], "action") == frame.ledger[0].action() &&
        json::required_field(drives[0], "members").kind == profile_detail::Json::null &&
        json::required_field(drives[0], "files").kind == profile_detail::Json::null &&
        json::integer(drives[0], "plannedFiles") == 1 && json::integer(drives[0], "plannedMembers") == 2,
        "local progress confused unavailable drive counts with observed or planned work");
    require(json::string(drives[1], "label") == std::string(92, 'x') + "..." &&
        json::string(drives[2], "label") == "Drive" && !json::boolean(drives[2], "attention") &&
        !profile_detail::field(drives[2], "action") && !profile_detail::field(drives[2], "path") &&
        json::integer(drives[2], "files") == 0 && json::integer(drives[2], "members") == 0,
        "local progress lost a zero count or exposed more than a short display label");
}

void dashboard_scratch_projection()
{
    constexpr uint64_t gib = 1ull << 30;
    for (bool daily : {false, true})
    {
        auto budget = std::make_shared<ScratchWriteBudget>(8 * gib, daily);
        DashboardJob job(std::chrono::steady_clock::now(), budget);
        FillCompletionForecast forecast;
        forecast.members.expected = 12;
        job.plan_fill(forecast);
        auto display = [&]
        {
            DashboardFrame frame;
            job.scratch_resources(frame, !daily);
            return frame.rows[DashboardFrame::resources];
        };
        require(display().empty(), "unused scratch got a projection");
        budget->claim(4 * gib);
        *budget->counter(1, "/a") += gib;
        *budget->counter(1, "/alias") += 2 * gib;
        *budget->counter(2, "/b") += gib;
        job.published(2, 2); // An inherited file provides no new scratch sample.
        job.published(2, 0, {}, {}, {}, 2 * gib);
        auto rows = display();
        require(rows.size() == 3 && rows[0].detail.find("more") == std::string::npos &&
            rows[1].detail.starts_with("3 GiB") && rows[1].detail.ends_with("/a"),
            "one publication was projected or an alias counted twice");
        job.published(2, 0, {}, {}, {}, 2 * gib);
        rows = display();
        require(rows[0].detail.find("About 8 GiB more") != std::string::npos &&
            rows[0].detail.find(daily ? "24 hours" : "incremental") != std::string::npos &&
            rows[1].detail.find("About 6 GiB more") != std::string::npos &&
            rows[2].detail.find("About 2 GiB more") != std::string::npos,
            "scratch projection mixed the allowance, remaining workload or filesystem shares");
        forecast.members.expected = uint64_t(1) << 36;
        job.plan_fill(forecast);
        require(display()[0].detail.find("About ") == std::string::npos,
            "an unrepresentable scratch projection wrapped around to a smaller write estimate");
        forecast.members.expected = 12;
        forecast.members.waiting = true;
        job.plan_fill(forecast);
        require(display()[1].detail.find("more") == std::string::npos, "scratch forecast ignored a waiting drive");
        forecast.members.waiting = false;
        job.plan_fill(forecast);
        job.published(2, 1, {}, {}, {}, 2 * gib);
        require(display()[0].detail.find("more") == std::string::npos, "scratch forecast charged inherited bytes");
    }
}

void durable_destination_history()
{
    using Cache = group_grow::ConstructionCache;
    Directory root;
    auto const base = root.path / "rates";
    auto const key = stream_state::digest("destination A");
    auto const other = key.substr(0, 2) + stream_state::digest("destination B").substr(2);
    auto const now = uint64_t(std::time(nullptr));
    constexpr uint64_t gib = 1ull << 30;
    require(!Cache::destination_prior(base, key).samples && !fs::exists(base),
        "a cold planning read created a cache");
    DurableWriteHistory burst;
    burst.add(gib, 1, 0, DurableWriteHistory::Clock::now());
    Cache::record_destination(base, key, burst);
    require(!fs::exists(base), "a short buffered burst seeded a destination rate");
    DurableWriteHistory measured;
    require(measured.add(2 * gib, 3 * gib, gib, DurableWriteHistory::Clock::now()), "no durable service sample");
    Cache::record_destination(base, "", measured);
    require(!fs::exists(base), "an unidentified drive taught another job");
    Cache::record_destination(base, key, measured, now - 2);
    require(!Cache::destination_prior(base, key, now).samples, "one observation changed destination order");
    Cache::record_destination(base, key, measured, now - 1);
    DurableWriteHistory slower;
    slower.add(gib, 3 * gib, gib, DurableWriteHistory::Clock::now());
    Cache::record_destination(base, key, slower, now);
    auto const prior = Cache::destination_prior(base, key, now);
    require(prior.samples == 3 && prior.low_ns == 2 * gib && Cache::destination_service(prior, now) == 4,
        "destination history omitted the sync, byte normalization or slow sample");
    require(!Cache::destination_service(prior, now + 86400) && !Cache::destination_prior(base, key, now + 86401).samples &&
        !Cache::destination_prior(base, other, now).samples, "unrelated or stale destination samples survived");
    for (unsigned i = 0; i < 60; ++i) Cache::record_destination(base, other, measured, now);
    require(Cache::destination_prior(base, other, now).samples == 8 && Cache::destination_prior(base, key, now).samples == 3,
        "one busy drive displaced another drive in its cache file");
    StorageDevice drive;
    drive.drives = {"ssd"}; drive.nonrotating = true; drive.nvme = true;
    require(destination_write_rate(drive, 0) > destination_write_rate(drive, 4) &&
        destination_write_rate(drive, 4) == 250000000, "observed writes did not replace media estimate");
    drive.links.push_back({"shared", 100000000});
    require(destination_write_rate(drive, 4) == 100000000 && destination_write_rate(drive, 0) == 100000000,
        "opening drive exceeded its link");
}

void hardware_profile_retention()
{
    // A plan without --temp-dir should find measurements from the same
    // command with a separate drive, including the change in defaults.
    grow_controller_test::Arguments options;
    options.destination_temp = options.destination_temp_for(true);
    require(options.destination_temp == "off" && options.destination_temp_for(false) == "on",
        "separate scratch comparison lost the ordinary no-drive baseline");
    options.destination_temp_set = true;
    require(options.destination_temp_for(false) == "off", "scratch comparison ignored an explicit restriction");
    options.destination_temp_set = false;
    options.temporary_from_policy = true;
    require(options.destination_temp_for(false) == "off", "scratch comparison changed a saved restriction");
    using Cache = group_grow::ConstructionCache;
    Directory root;
    auto const key = stream_state::digest("host, adapters and drive layout");
    auto const scratch = stream_state::digest("host, adapters and drive layout plus a scratch drive");
    auto const now = uint64_t(std::time(nullptr));
    constexpr uint64_t day = 86400;
    std::array<uint64_t, 4> const single{1024, 2, 1, 1}, paired{2048, 4, 2, 3};
    {
        Cache cache(root.path / "hardware", Cache::Kind::Hardware);
        cache.completed(key, false, 30, single, now - 31 * day);
        cache.completed(key, false, 25, single, now - 28 * day);
        std::array<uint64_t, 6> const scoped{2048, 4, 1, 2, 17, 19};
        cache.completed(key, false, 26, scoped, now);
        std::array<uint64_t, 8> const extra{2048, 4, 1, 2, 17, 19, Cache::layout_tag(key), 3};
        cache.completed(scratch, false, 22, extra, now);
        for (unsigned i = 0; i < 11; ++i) cache.completed(key, false, 10 + i, paired, now);
    }
    {
        Cache cache(root.path / "fill", Cache::Kind::Fill);
        cache.completed(key, false, 25, now - 2 * day);
        std::array<uint64_t, 12> const stages{2, 3, 2, 5, 4, 3, 2, 1, 2, 6, 4, 2};
        for (size_t count : {4, 8, 10, 12})
            cache.completed(key, true, count, std::span<uint64_t const>(stages).first(count), now);
    }
    Cache history(root.path / "hardware", Cache::Kind::Hardware, Cache::Access::read_only);
    Cache timings(root.path / "fill", Cache::Kind::Fill, Cache::Access::read_only);
    require(!timings.evidence(key, false).samples, "old hardware timing still influences assignment");
    unsigned measured = 0;
    timings.fill_stages(key, true, [&](uint64_t elapsed, auto const& phases)
    {
        require(phases.size() == elapsed && (elapsed == 8 || (elapsed >= 10 && phases[8] == 2 && phases[9] == 6)) &&
            (elapsed != 12 || (phases[10] == 4 && phases[11] == 2)),
            "fill service cache confused an earlier record with a worker or network measurement");
        ++measured;
    }, now);
    require(measured == 3, "cache did not retain all full stage formats");
    unsigned older = 0, recent = 0, scoped = 0;
    history.hardware_profiles(key, [&](uint64_t at, uint64_t time, auto const& grant)
    {
        if (grant.size() == 6) { require(time == 26 && grant[4] == 17 && grant[5] == 19, "hardware comparison identity changed"); ++scoped; }
        else if (at != now) { require(time == 25 && grant[1] == 2, "an expired hardware grant survived"); ++older; }
        else { require(time >= 13 && grant[1] == 4, "hardware history lost its per-grant window"); ++recent; }
    }, now);
    require(older == 1 && recent == 8 && scoped == 1, "a run of one configuration evicted the last comparison");
    unsigned distinct = 0;
    history.scratch_profiles(key, [&](auto const& id, uint64_t at, uint64_t elapsed, auto const& grant) {
        require(id == scratch && at == now && elapsed == 22 && grant[7] == 3, "scratch trial lost the actual device layout");
        ++distinct;
    }, now);
    require(distinct == 1, "scratch comparison dropped a fill or mixed in other hardware");
    history.scratch_profiles(scratch, [](auto...) { require(false, "scratch drive supplied its own baseline"); }, now);
    history.scratch_profiles(key, [](auto...) { require(false, "stale scratch comparison"); }, now + 31 * day);
    history.hardware_profiles(key, [](auto...) { require(false, "stale profile survived a month"); }, now + 31 * day);
    FillCompletionForecast estimate;
    estimate.members.expected = 12;
    estimate.observe_hardware(now - day, 2000000000);
    estimate.use_history();
    require(!estimate.seconds, "one old sample was presented as hardware calibration");
    estimate.observe_hardware(now - 3 * day, 3000000000);
    estimate.conditional_pool = true;
    estimate.use_history();
    require(!estimate.seconds, "local samples predicted the speed of an unknown pool");
    estimate.conditional_pool = false;
    estimate.use_history();
    require(estimate.seconds == 30 && estimate.low == 24 && estimate.high == 36 &&
        std::string_view(estimate.source) == "local-hardware-history" && !estimate.faster_policy &&
        !estimate.history[estimate.policy].samples && estimate.local_history.oldest_utc == now - 3 * day,
        "the older hardware range lost its source or became a scheduling prior");
    estimate.history[estimate.policy] = {1, 1, 1};
    estimate.use_history();
    require(estimate.seconds == 12 && std::string_view(estimate.source) == "previous-fills" && !estimate.low && !estimate.high,
        "a recent observation did not displace the older point and range");
}

void scratch_wait_recovery()
{
    using namespace std::chrono;
    using namespace group_grow::controller;
    static auto now = ScratchWriteBudget::Clock::time_point{};
    Arguments args;
    args.quiet = true;
    args.scratch_writes = std::make_shared<ScratchWriteBudget>(8192, true, [] { return now; });
    args.dashboard_job = std::make_shared<DashboardJob>(steady_clock::now(), args.scratch_writes);
    FarmAdmission admission(args);
    auto& budget = *args.scratch_writes;
    auto exhaust = [&] {
        budget.claim(8192);
        try { budget.claim(1); }
        catch (ScratchWriteLimit const& error) { return error; }
        throw std::runtime_error("missing rolling allowance refusal");
    };
    auto const limit = exhaust();
    auto poll = [&] {
        DashboardFrame frame;
        args.dashboard_job->fill(frame, true);
        require(frame.state == "Waiting" && frame.summary.starts_with("Daily scratch limit"), "missing scratch countdown");
        frame.add_destination({"other drive", "offline"});
        auto const actions = dashboard_actions(frame);
        require(actions.size() == 2 && actions.front().value == frame.summary &&
            actions.front().detail.find("plotting terminal") != std::string::npos,
            "a drive warning hid the current scratch wait or suggested stopping the observer");
        return false;
    };
    require(admission.wait_for_scratch(args, limit, poll) && !budget.remaining(), "a control change released credit");
    budget.refund(4096, ScratchWriteBudget::Minute{});
    bool held = false;
    try { budget.require_available(1); }
    catch (ScratchWriteLimit const& blocked) { held = blocked.retry_bytes == budget.limit; }
    require(held, "a control change let an interrupted merge spend a partial allowance");
    auto expire = [&] { now += hours(24) + minutes(1); return true; };
    require(admission.wait_for_scratch(args, limit, expire) && budget.remaining() == 8192 && admission.paced(),
        "a scratch wait did not expire or would have trained the planner");
    budget.claim(4096);
    budget.checkpoint_advanced();
    budget.claim(4096);
    require(admission.wait_for_scratch(args, limit, expire) && budget.remaining() == 8192,
        "a productive merge was stopped before the next checkpoint");
    auto const again = exhaust();
    bool stopped = false;
    try { admission.wait_for_scratch(args, again, expire); }
    catch (ScratchWriteLimit const& error) { stopped = !error.retry_bytes; }
    require(stopped && !budget.remaining(), "unproductive recovery would spend another day of writes");
    require(!admission.wait_for_scratch(args, ScratchWriteLimit("bad history"), expire),
        "an invalid usage history became a timed wait");
}

void owner_dashboard_feed()
{
    scratch_wait_recovery();
    dashboard_scratch_projection();
    durable_destination_history();
    hardware_profile_retention();
    dashboard_resource_history();
    dashboard_activity_headline();
    dashboard_pool_generation();
    dashboard_large_farm();
    DashboardJob healed;
    DashboardFrame::Ledger present{"/farm/a", "missing-outputs", true, 2, 5, 1, 3, 3, 9};
    DashboardFrame::Ledger absent{"/farm/b", "unavailable", false, {}, {}, {}, {}, 1, 3};
    DashboardFrame::Ledger paused{"/farm/c", "paused", true, 0, 0, 1, 2, 1, 2};
    FillCompletionForecast open;
    open.members.open = true; open.members.expected = 3; open.members.maximum = 7;
    healed.plan_fill(open, {{present, absent, paused}, 0, 12, 2, 5});
    DashboardFrame before;
    healed.fill(before, false);
    require(before.latest_output.empty() && !before.progress && before.member_limit_progress == std::pair<uint64_t,uint64_t>{5,12} &&
        before.elapsed_seconds && before.metrics[0].detail == "Awaiting publication" && before.metrics[1].detail == "5   up to 12" &&
        before.panels[1].rows[1].detail == "2 / 3" && before.panels[1].rows[2].detail == "0 new   5 inherited" &&
        before.metrics[2].detail == "2" && before.ledger[0].state == "missing-outputs" &&
        before.ledger[0].missing_members == 3 && !before.ledger[1].files && !before.ledger[1].missing_files,
        "a resume audit reported a new publication, an exact open target, or known output on an unavailable drive");
    healed.published(2, 2, DashboardJob::LaneFile{0, 0});
    healed.published(3, 3, DashboardJob::LaneFile{0, 2});
    fs::path const directory = "/farm/a", literal = directory / "grow-group-00000000000000000001.gplot";
    auto const middle = grow_controller_test::ConstructionTarget{directory, 1}.label();
    auto const next = grow_controller_test::ConstructionTarget{directory, 2}.label();
    require(middle == file_io::path_text(directory) + "   group 2" && next == file_io::path_text(directory) + "   group 3" &&
        grow_controller_test::ConstructionTarget{literal, {}}.label() == file_io::path_text(literal),
        "construction labels lost the assigned ordinal or changed an explicitly named file");
    healed.granted(middle, {"incremental", "CPU", {}, 1, 3, 4096}, 1, 1);
    healed.waiting(next, "a free disk writer", middle);
    auto const peer = grow_controller_test::ConstructionTarget{fs::path("/farm/b"), 0}.label();
    healed.waiting(peer, "controller RAM", middle);
    DashboardFrame queued; queued.state = "Waiting for controller RAM"; healed.fill(queued, false);
    auto const queued_actions = dashboard_actions(queued);
    require(!queued_actions.empty() && queued_actions.front().value == peer,
        "a drive warning or an earlier admission wait hid the resource named in the headline");
    require(queued.panels[0].rows[2].detail.starts_with("RAM batch, up to 1 member"),
        "the Operations panel hid the current construction method and batch limit");
    auto const& admissions = queued.rows[DashboardFrame::decisions];
    require(std::any_of(admissions.begin(), admissions.end(), [&](auto const& row)
        { return row.section == DashboardFrame::Section::active && row.value == middle && row.detail.starts_with("RAM batch, up to 1 member") && row.detail.find("active for") != row.detail.npos; }) &&
        std::any_of(admissions.begin(), admissions.end(), [&](auto const& row)
        { return row.section == DashboardFrame::Section::waiting && row.value == next && row.detail.starts_with("Waiting for a free disk writer.") &&
            row.detail.find("In use by " + middle + ".") != std::string::npos; }) &&
        std::any_of(admissions.begin(), admissions.end(), [&](auto const& row)
        { return row.section == DashboardFrame::Section::waiting && row.value == peer && row.detail.starts_with("Waiting for controller RAM.") &&
            row.detail.find("In use by " + middle + ".") != std::string::npos; }),
        "a waiting or held grant lost its group, destination, reason or holder");
    for (auto view : {DashboardFrame::overview, DashboardFrame::resources})
        require(std::any_of(queued.rows[view].begin(), queued.rows[view].end(), [&](auto const& row) {
            return row.detail.find(middle) != row.detail.npos && row.detail.find("Producer CPU") != row.detail.npos &&
                row.detail.find("Group limit 3") != row.detail.npos;
        }), "the current construction allocation is missing from the dashboard");
    require(healed.change_construction(middle, "merged").starts_with("Merge on destination") &&
        healed.change_construction(middle, "merged").empty(), "a method change was lost or repeated");
    healed.published(3, 0, DashboardJob::LaneFile{0, 1}, "/farm/a/middle", "group-limit");
    healed.released(middle, "/farm/a/middle");
    healed.granted(next, {"incremental", "CPU", {}, 1, 3, 4096}, 0, 2);
    healed.released(next, {});
    healed.granted(next, {"incremental", "CPU", {}, 1, 3, 4096}, 0, 2);
    healed.waiting(middle, "storage lease", next);
    healed.finish_admissions();
    for (size_t i = 0; i < 3; ++i) healed.published(i ? 3 : 2, i ? 3 : 2, DashboardJob::LaneFile{0, i});
    healed.published(4, 3, DashboardJob::LaneFile{0, 2}, "/farm/a/last");
    healed.published(4, 4, DashboardJob::LaneFile{0, 2});
    healed.delivery("worker", "instance", 1, 256, 8, 5, 2, 3, 0);
    auto const repaired = healed.progress();
    DashboardFrame after;
    healed.fill(after, true);
    auto const& decisions = after.rows[DashboardFrame::decisions];
    require(std::any_of(decisions.begin(), decisions.end(), [](auto const& row)
        { return row.value == "Published" && row.detail.starts_with("Group 2   ") &&
            row.detail.find("s from grant to publication   forecast 1.00 s") != row.detail.npos && row.detail.ends_with("   /farm/a/middle"); }) &&
        std::none_of(decisions.begin(), decisions.end(), [&](auto const& row)
        { return row.section == DashboardFrame::Section::active || row.section == DashboardFrame::Section::waiting ||
            (row.value == "Published" && (row.detail.ends_with(next) || row.detail.ends_with(middle))); }),
        "a release reported an assignment as its publication or left a stale grant");
    auto const& activity = after.rows[DashboardFrame::stages];
    require(std::any_of(activity.begin(), activity.end(), [&](auto const& row) {
        return row.value == "Construction admitted" && row.detail.find("Group 2   RAM") < row.detail.find(middle) && row.detail.ends_with(middle);
    }) && std::any_of(activity.begin(), activity.end(), [](auto const& row) {
        return row.value == "Restored group" && row.detail.ends_with("Group 2   /farm/a/middle");
    }) && std::any_of(activity.begin(), activity.end(), [](auto const& row) {
        return row.value == "Published group" && row.detail.ends_with("Group 3   /farm/a/last");
    }), "stage history hid the admitted group or lost its exact publication path");
    require(repaired.files == 3 && repaired.fresh == 4 && repaired.inherited == 5 && after.latest_output == "/farm/a/last" &&
        after.ledger[0].files == 3 && after.ledger[0].members == 9 && after.ledger[0].missing_files == 0 &&
        after.ledger[0].missing_members == 0 && after.ledger[0].state == "group-limit" &&
        after.ledger[1].state == "unavailable" && after.ledger[2].state == "paused" && after.ledger[2].missing_files == 1 &&
        after.panels[0].rows[1].detail.find("worker") != std::string::npos &&
        std::any_of(after.rows[DashboardFrame::stages].begin(), after.rows[DashboardFrame::stages].end(), [](auto const& row)
        { return row.value == "Restored group" && row.detail.ends_with("/farm/a/middle"); }),
        "repair, later extension or repeat audit lost durable members, the accepted delivery or the current output");
    FillCompletionForecast fixed;
    fixed.members.expected = fixed.members.minimum = 3; fixed.members.maximum = 3;
    healed.plan_fill(fixed, {{after.ledger[0]}, 0, 12, 3, 9});
    DashboardFrame bounded; healed.fill(bounded, false);
    require(bounded.progress == std::pair<uint64_t,uint64_t>{9,12} && !bounded.member_limit_progress,
        "a fixed publication plan lost its measured progress");
    // The drive returned without the previously repaired middle file. Keep
    // this run's distinct publication count but report the new audit now.
    present.members = 6;
    healed.plan_fill(fixed, {{present}, 0, 9, 2, 6});
    DashboardFrame missing_again; healed.fill(missing_again, false);
    require(missing_again.progress == std::pair<uint64_t,uint64_t>{6,9} && missing_again.metrics[2].detail == "2 / 3" &&
        healed.fill_prediction()->members.expected == 3, "the session total hid a newly missing group");
    require(!healed.published(3, 0, DashboardJob::LaneFile{0,1}, "/returned/middle", "group-limit"),
        "the same group was counted twice after a repair");
    DashboardFrame returned; healed.fill(returned, false);
    require(returned.progress == std::pair<uint64_t,uint64_t>{9,9} && returned.latest_output == "/returned/middle" &&
        returned.ledger[0].state == "group-limit" && returned.ledger[0].missing_files == 0 &&
        returned.ledger[0].missing_members == 0 && returned.ledger[0].members == 9 && returned.ledger[0].files == 3 &&
        healed.fill_prediction()->members.expected == 0 && healed.progress().fresh == repaired.fresh &&
        healed.progress().files == repaired.files, "rebuilding a known group left stale inventory, path or remaining work");
    // A file can expose an inherited prefix before the rest of its group is
    // durable. Its original path must still be independently reportable.
    grow_controller_test::FarmingRun partial_farm;
    auto& drive = partial_farm.state.directories.emplace_back();
    drive.directory = "plots"; drive.layout.files = 3; drive.layout.total_members = 9;
    auto& other_drive = partial_farm.state.directories.emplace_back();
    other_drive.directory = "other plots"; other_drive.layout.files = 1; other_drive.layout.total_members = 3;
    partial_farm.available = {1,1}; partial_farm.lanes.resize(2); partial_farm.lanes[1].job_lane = 1;
    auto& lane = partial_farm.lanes.front(); lane.ordinal = 1; lane.completed_files = 1;
    lane.completed_members = 3; lane.visible_prefix = 1;
    partial_farm.state.max_groups = 3;
    partial_farm.performance.forecast.members.open = true;
    partial_farm.performance.forecast.members.maximum = 5;
    DashboardJob prefix_job(std::chrono::steady_clock::now() - std::chrono::seconds(20));
    partial_farm.dashboard_plan(prefix_job); DashboardFrame prefix; prefix_job.fill(prefix, false);
    require(prefix.elapsed_seconds >= 20 && !prefix.progress && prefix.member_limit_progress == std::pair<uint64_t,uint64_t>{4,9} &&
        prefix.ledger[0].members == 4 && prefix.ledger[0].files == 2, "group-limited open fill omitted its public prefix or elapsed time");
    prefix_job.published(3, 0, DashboardJob::LaneFile{1,0}, "another group");
    require(prefix_job.published(1, 1, DashboardJob::LaneFile{0,1}), "auditing a prefix consumed its ordinary output report");
    prefix_job.published(2, 1, DashboardJob::LaneFile{0,1}, "extended group");
    DashboardFrame extended; prefix_job.fill(extended, false);
    require(extended.member_limit_progress == std::pair<uint64_t,uint64_t>{8,9} && extended.ledger[0].files == 2 &&
        extended.ledger[0].members == 5 && extended.ledger[1].files == 1 && extended.ledger[1].members == 3,
        "another publication or resumed extension lost or recredited the audited public prefix");
    partial_farm.available = {0,1}; DashboardJob unseen_job; partial_farm.dashboard_plan(unseen_job);
    DashboardFrame unseen; unseen_job.fill(unseen, false);
    require(!unseen.progress && !unseen.member_limit_progress && !unseen.ledger[0].members && !unseen.ledger[0].files,
        "an unavailable drive provided an unverified denominator or inherited prefix");
    // Reopening a job removes offline lanes from the scheduler, but the
    // surviving writer still corrects the charge for its original group.
    auto const admitted = partial_farm.lanes[1].current_group();
    partial_farm.select_available();
    require(partial_farm.lanes.size() == 1 && partial_farm.lanes.front().current_group() == admitted,
        "a missing peer changed the surviving group's pacing identity");
    DashboardJob progress;
    FillCompletionForecast forecast;
    FillService model{{4, 3, 2, 1, 0}};
    require(model.floor() == 4 && model.floor(0) == 3 && model.floor(1) == 4 &&
        model.delay_without(2, 4, 10) == 40 && !model.delay_without(4, 4, 10),
        "comparison ignored the remaining limits or inferred a rate with no remaining producer");
    auto const faster = model.duration(0, {5, 6, 2}, 10);
    require(faster && faster->first == 40 && faster->second == 50 &&
        !model.duration(0, {3, 4, 1}, 10) && !model.duration(0, {}, 10),
        "hardware comparison lost overhead, used inconsistent evidence or invented an ETA");
    FillComparison workers;
    workers.observe(model, 5, 8, 2, 6);
    std::ostringstream changes;
    workers.json(changes, 10);
    require(workers.added.samples == 1 && std::abs(workers.added.difference.low - 0.8) < 1e-8 &&
        workers.added.difference.high == 1 && workers.added.duration.low == 4 &&
        workers.removed.samples == 1 && std::abs(workers.removed.difference.low - 4.0 / 3) < 1e-8 &&
        workers.removed.duration.high == 17 && changes.str().find("\"extra_seconds_high\":120") != std::string::npos &&
        workers.comparison(10).find("8.00 to 10.00 s") != std::string::npos,
        "adding or losing a worker ignored the delivery range, overhead or another bottleneck");
    workers.observe(model, 5, 8, 8, 8);
    workers.observe(model, 5, 8, 3, 6);
    workers.observe(model, 5, 3, 1, 2);
    workers.observe(model, 3, 8, 2, 6);
    workers.observe({{2, 1, 1, 0, 0}, true}, 5, 8, 2, 6);
    require(workers.sole == 1 && workers.added.samples == 2 && workers.removed.samples == 1 &&
        workers.comparison(10).find("no measured rate") != std::string::npos,
        "insufficient or inconsistent observations invented a worker rate");
    model.seconds[2] = 10;
    FillComparison constrained;
    constrained.observe(model, 11, 8, 4, 4);
    require(!constrained.added.difference.high && !constrained.removed.difference.high,
        "a slower disk was ignored in the worker comparison");
    require(model.delay_without(2, 4, 10) == 0, "worker removal invented a delay behind a slower disk");
    FillComparison network;
    FillService linked{{4, 1, 2, 5, 0}, false, 3, 1};
    network.observe(linked, 6, 8, 2, 6);
    std::ostringstream network_json;
    network.json(network_json, 10);
    require(network.faster_link.samples == 1 && network.faster_link.difference.low == 1 &&
        network.faster_link.difference.high == 3 && network.faster_link.duration.low == 3 &&
        network.faster_link.duration.high == 5 && network_json.str().find("\"worker_links_10gbe\"") != std::string::npos &&
        network.comparison(10).find("10 GbE") != std::string::npos,
        "network comparison counted the same transfer twice or omitted a slower disk");
    linked.seconds[2] = 5;
    network.observe(linked, 6, 8, 2, 6);
    linked.partial = true;
    network.observe(linked, 6, 8, 2, 6);
    require(network.faster_link.samples == 2 && !network.faster_link.difference.low && !workers.faster_link.samples,
        "network comparison credited a disk bottleneck or insufficient timing evidence");
    FillComparison hardware;
    hardware.record(70, 5000000000, 512 << 20, 4, 1, 0);
    hardware.record(60, 8000000000, 256 << 20, 4, 1, 0);
    hardware.record(50, 3000000000, 512 << 20, 4, 1, 0);
    require(hardware.profiles.size() == 2 && hardware.profiles.front().latest == 70 &&
        hardware.profiles.front().count == 2 && hardware.profiles.front().seconds.low == 3 &&
        hardware.profiles.front().seconds.high == 5 && hardware.samples == 0,
        "hardware history mixed grants or became a scheduling estimate");
    {
        FillComparison paired;
        auto sample = [&](uint64_t ram, uint64_t ms, uint64_t workers = 7, uint64_t threads = 4, uint64_t disks = 1)
        { paired.record(10, ms * 1000000, ram << 20, threads, disks, 2, {42, workers}); };
        sample(512, 5000); sample(512, 4000);
        sample(768, 2000); sample(768, 100, 8); sample(768, 100, 7, 8); sample(768, 100, 7, 4, 2);
        paired.record(10, 1000000, 768 << 20, 4, 1, 2);
        paired.compare_hardware(512 << 20, 4);
        require(paired.ram_changes.empty(), "one pair, other worker sets or unscoped samples supplied a time estimate");
        sample(768, 3000);
        sample(512, 11000, 9); sample(512, 11000, 9);
        sample(768, 10000, 9); sample(768, 10000, 9);
        paired.compare_hardware(512 << 20, 4);
        std::ostringstream changes;
        paired.changes_json(changes, 10, paired.ram_changes);
        require(paired.ram_changes.size() == 1 && paired.ram_changes[0].difference.low == 1 &&
            paired.ram_changes[0].difference.high == 3 && changes.str().find("\"seconds_saved_high\":30") != std::string::npos &&
            paired.comparison(10).find("10.000 to 30.000 s faster") != std::string::npos,
            "RAM comparison subtracted unrelated fills or lost the slower estimate");
        paired.compare_hardware(768 << 20, 4);
        require(paired.comparison(10).find("10.000 to 30.000 s slower") != std::string::npos,
            "the smaller memory allowance appeared faster");
        sample(768, 5500);
        paired.compare_hardware(512 << 20, 4);
        require(paired.comparison(10).find("No clear benefit") != std::string::npos,
            "overlapping measurement ranges implied a speedup");
        auto extra = [&](std::string const& layout, uint64_t ms, uint64_t ram = 512, uint64_t workers = 7) {
            paired.record(10, ms * 1000000, ram << 20, 4, 1, 2, {42, workers}, FillComparison::Scratch::nvme, layout);
        };
        auto const observed = paired.profiles.front().count;
        extra("a", 2000); extra("b", 10); extra("a", 100, 512, 8);
        extra("a", 500, 768); extra("a", 550, 768);
        paired.compare_hardware(512 << 20, 4);
        require(paired.scratch_changes.empty(), "scratch comparison joined different devices, workers or RAM allowances");
        extra("a", 3000);
        paired.compare_hardware(512 << 20, 4);
        std::ostringstream drives;
        paired.changes_json(drives, 10, paired.scratch_changes);
        require(paired.scratch_changes.size() == 1 && paired.scratch_changes[0].difference.low == 1 &&
            paired.scratch_changes[0].difference.high == 3 && paired.profiles.front().count == observed &&
            paired.comparison(10).find("Add separate NVMe scratch") != std::string::npos &&
            drives.str().find("\"scratch_medium\":\"NVMe\"") != std::string::npos &&
            drives.str().find("\"seconds_saved_low\":10") != std::string::npos && !paired.samples,
            "scratch comparison changed the existing schedule or used unmatched hardware");
        sample(512, 1500, 7, 8);
        sample(768, 2500, 7, 8);
        sample(512, 1200, 8, 8);
        paired.compare_hardware(512 << 20, 4);
        require(paired.thread_changes.empty(), "mixed grants implied a benefit from a higher CPU allowance");
        sample(512, 2500, 7, 8);
        paired.compare_hardware(512 << 20, 4);
        std::ostringstream cpus;
        paired.changes_json(cpus, 10, paired.thread_changes);
        require(paired.thread_changes.size() == 1 && paired.thread_changes[0].difference.low == 1.5 &&
            paired.thread_changes[0].difference.high == 3.5 && paired.comparison(10).find("CPU threads 4 to 8") != std::string::npos &&
            cpus.str().find("\"from_cpu_threads\":4,\"to_cpu_threads\":8") != std::string::npos &&
            cpus.str().find("\"seconds_saved_low\":15") != std::string::npos, "wrong CPU comparison or incompatible samples mixed");
        paired.compare_hardware(512 << 20, 8);
        require(paired.thread_changes.size() == 1 && paired.thread_changes[0].difference.high == -1.5 &&
            paired.scratch_changes.empty(), "scratch and thread changes must not be credited together");
    }
    hardware.observe({{4, 1, 1, 0, 0}}, 5);
    hardware.observe({{1, 1, 6, 0, 0}}, 7);
    auto const& compute = hardware.doubled[0];
    auto const& disk = hardware.doubled[2];
    require(hardware.samples == 2 && hardware.baseline.low == 4 && hardware.baseline.high == 6 &&
        compute.minimum.low == 2 && compute.minimum.high == 6 && compute.saving.low == 0 && compute.saving.high == 2 &&
        compute.percent.low == 0 && compute.percent.high == 40 && std::abs(disk.percent.high - 300.0 / 7) < 1e-9 &&
        hardware.scenario(0, 86400).find("0.0 to 40.0%") != std::string::npos &&
        hardware.scenario(0, 86400).find("3.000 to 7.000 d to finish") != std::string::npos &&
        compute.duration.low == 3 && compute.duration.high == 7 && disk.duration.low == 4 && disk.duration.high == 5 &&
        hardware.scenario(1, 10).find("Another stage") != std::string::npos,
        "hardware comparison blended incompatible observations or lost the stage that actually limited each run");
    hardware.observe({{2, 1, 1, 0, 0}, true}, 1);
    std::ostringstream uncertain;
    hardware.json(uncertain, 10);
    require(!hardware.consistent && hardware.partial && uncertain.str().find("seconds_saved") == std::string::npos,
        "an impossible stage cost generated a hardware savings prediction");
    forecast.members.expected = 10; forecast.members.maximum = 12; forecast.members.open = true;
    forecast.history[0] = {1, 1, 1};
    {
        auto long_job = forecast;
        long_job.members.expected = 86400;
        long_job.project({2., 3., 2}, "previous-fills");
        require(long_job.description().find("2.00 to 3.00 d to final publication (2.50 s/member)") != std::string::npos &&
            !long_job.finish_time().empty(), "a long forecast lost its readable range, member rate or calendar date");
        long_job.members.waiting = true;
        require(long_job.finish_time().empty(), "a missing drive got a completion date");
        long_job.members.waiting = false; long_job.paced = true;
        require(long_job.finish_time().empty() && long_job.description().find("selected pace") != std::string::npos,
            "a paced preview promised an unpaced finish");
        DashboardJob paced;
        paced.plan_fill(long_job);
        paced.schedule_fill(long_job.members.expected, 60, 0, "physical disk", 0, false, {}, false);
        paced.pacing("Pacing");
        auto const scheduled = paced.fill_prediction()->seconds;
        paced.pacing("Pacing   Next group in 1 s");
        require(scheduled && paced.fill_prediction()->seconds == scheduled,
            "a pacing countdown consumed scheduled plotting time");
        paced.pacing({});
        DashboardFrame running;
        paced.fill(running, false);
        require(running.summary.ends_with("if pacing allows"), "a paced fill promised an unpaced completion time");
    }
    {
        DashboardJob waiting(std::chrono::steady_clock::now() - std::chrono::seconds(3));
        waiting.plan_fill(forecast);
        waiting.published(1, 0);
        waiting.pacing("Waiting for RAM", DashboardJob::Wait::memory);
        auto const publication = waiting.fill_prediction();
        waiting.pacing("Waiting for space", DashboardJob::Wait::scratch);
        require(publication->seconds && std::string_view(publication->source) == "live-publications" &&
            waiting.fill_prediction()->seconds == publication->seconds, "a resource wait counted as work on the next publication");
        waiting.finish_admissions();
        waiting.published(1, 0);
        require(waiting.fill_prediction()->members.expected == 8 && waiting.progress().fresh == 2,
            "ending a resource wait lost publications or reset the forecast target");
    }
    DashboardJob overdue(std::chrono::steady_clock::now() - std::chrono::seconds(20));
    overdue.plan_fill(forecast);
    auto late = overdue.fill_prediction();
    require(late && !late->seconds && std::string_view(late->source) == "awaiting-publication" && late->members.expected == 10,
        "elapsed point estimate marked an unpublished fill complete");
    progress.plan_fill(forecast);
    progress.roster(18, 2, 1, true, true, true, {{"id", "process", "worker", "GPU", "endpoint", 0, 1}});
    progress.published(2, 1);
    progress.schedule_fill(2, 2, 1, "physical disk", 0, false, {}, true);
    auto partial = progress.fill_prediction();
    require(partial && partial->members.expected == 9 && partial->scheduled_members == 2 && partial->lower_bound &&
        std::string_view(partial->source) != "live-schedule", "open grant lost future publications or priced them as complete");
    progress.schedule_fill(9, 9, 4.5, "physical disk", 0, false, {}, false, {{0.3, 0.1, 0.5, 0, 0}});
    require(progress.fill_prediction()->schedule_observed, "complete current schedule did not reach the forecast");
    auto shows_schedule = [&] {
        DashboardFrame display;
        progress.fill(display, true);
        auto const& overview = display.rows[DashboardFrame::overview];
        auto const& resources = display.rows[DashboardFrame::resources];
        auto const shown = std::any_of(overview.begin(), overview.end(), [](auto const& row) {
            return row.value.find("modeled minimum 0.500") != std::string::npos &&
                row.value.find("50% of modeled peak rate") != std::string::npos &&
                row.detail.find("disk service 0.500") != std::string::npos; });
        auto const stages = std::count_if(resources.begin(), resources.end(),
            [](auto const& row) { return row.value.starts_with("Model   ["); });
        require(stages == (shown ? 3 : 0), "incomplete schedule retained stage estimates or showed zero-cost stages");
        if (shown) require(std::any_of(resources.begin(), resources.end(), [](auto const& row) {
            return row.value.find("[#####-----]   50%   disk service") != std::string::npos &&
                row.detail.find("sets the modeled minimum") != std::string::npos; }),
            "stage estimate did not label the modeled bottleneck");
        return shown;
    };
    require(shows_schedule(), "a fully measured schedule lost its stage costs");
    progress.pacing("Pacing");
    require(!shows_schedule(), "paced plotting showed a misleading performance ceiling");
    progress.pacing({});
    {
        DashboardJob local;
        local.plan_fill(forecast);
        local.delivery({}, {}, 1, 512, 10, 8, 0, 0, 0, "cpu");
        local.schedule_fill(10, 60, 0, "generation and delivery", 0, false, {}, false);
        auto advice = [&](bool shared, bool network)
        {
            DashboardFrame display;
            local.fill(display, shared);
            auto const& overview = display.rows[DashboardFrame::overview];
            require(std::any_of(overview.begin(), overview.end(), [&](auto const& row) {
                return row.value == (network ? "Limiting resource   generation and delivery" : "Limiting resource   local generation") &&
                    row.detail.find(network ? "transfer times" : "thread allowance") != std::string::npos;
            }), "dashboard recommended a transfer check without a worker pool or lost the shared-job advice");
        };
        advice(false, false);
        advice(true, true);
        auto hired = local.hired_member("order", 1);
        advice(false, true);
        hired.reset();
        advice(false, false);
    }
    for (bool paced : {false, true})
    {
        DashboardJob sharing(std::chrono::steady_clock::now() - std::chrono::seconds(10));
        sharing.plan_fill(forecast);
        sharing.roster(18, 2, 2, true, true, true, {{"old", "p", "previous", "GPU", "a", 0, 1},
                                                   {"new", "q", "current", "GPU", "b", 1, 1}});
        auto schedule = [&] { sharing.schedule_fill(10, 20, 10, "compute", 0, false, {}, false, {{1, 0, 0, 0, 0}}); };
        auto describe = [&](std::string const& host) {
            DashboardFrame display;
            sharing.fill(display, true);
            for (auto const& row : display.rows[DashboardFrame::workers])
                if (row.value == host) return row.detail;
            return std::string{};
        };
        require(describe("current").find("CPU up to 1   GPU up to 1") != std::string::npos,
            "a mixed worker did not show both limits");
        sharing.delivery("old", "p", 2, 100, 10, 4, 2, 3, 0);
        sharing.delivery("new", "q", 2, 100, 10, 4, 2, 3, 0);
        schedule();
        auto detail = describe("current");
        require(detail.find("s/member") != detail.npos && detail.find("Est. 10.0 s saved") != detail.npos,
            "a worker's measured deliveries and projected contribution were missing");
        if (paced)
        {
            sharing.pacing("Pacing");
            require(describe("current").find("s saved") == detail.npos, "paced work was credited as time saved");
            sharing.pacing({});
        }
        sharing.published(4, 0);
        if (paced)
        {
            auto const limited = sharing.progress(true);
            require(limited.delivery_routes == 2 && !limited.least_delivered && !limited.most_delivered && limited.producer_scope.empty(),
                "ending a deliberate wait either hid deliveries or admitted them as unpaced calibration");
            continue;
        }
        require(sharing.progress().least_delivered == 2 && sharing.progress().most_delivered == 2 &&
            !sharing.progress(true).producer_scope.empty() && sharing.progress().producer_scope.empty(),
            "stable worker deliveries did not reach completed fill observations");
        sharing.roster(18, 2, 1, true, true, true, {{"new", "q", "current", "GPU", "b", 1, 1}});
        sharing.delivery("old", "p", 3, 100, 10, 4, 2, 3, 0);
        sharing.delivery("new", "q", 1, 100, 10, 4, 2, 3, 0);
        schedule();
        detail = describe("current");
        require(describe("previous").starts_with("5 delivered") && detail.starts_with("3 delivered") &&
            detail.find("100.0%") != detail.npos && detail.find("s saved") == detail.npos,
            "a departed worker's late delivery was lost or distorted the current worker's contribution");
        sharing.published(4, 0);
        require(!sharing.progress().least_delivered && !sharing.progress().most_delivered && sharing.progress(true).producer_scope.empty(),
            "worker turnover fabricated a stable whole-fill delivery range");
    }
    {
        DashboardJob mixed(std::chrono::steady_clock::now() - std::chrono::seconds(10));
        mixed.plan_fill(forecast);
        mixed.local_producers("cpu, gpu0");
        mixed.roster(18, 2, 1, true, true, true, {{"id", "i", "remote", "GPU", "a", 0, 1}});
        auto deliver = [&] {
            mixed.delivery({}, {}, 2, 100, 10, 4, 2, 3, 0, "gpu0");
            mixed.delivery("id", "i", 2, 100, 10, 4, 2, 3, 0);
        };
        auto detail = [&](std::string const& name) {
            DashboardFrame display;
            mixed.fill(display, true);
            for (auto const& row : display.rows[DashboardFrame::workers])
                if (row.value == name) return row.detail;
            return std::string{};
        };
        deliver();
        mixed.published(4, 0);
        auto schedule = [&] { mixed.schedule_fill(6, 12, 6, "compute", 0, false, {}, false, {{1, 0, 0, 0, 0}}); };
        schedule();
        mixed.local_producers("cpu, gpu0");
        require(mixed.fill_prediction()->schedule_observed && detail("Local gpu0").find("s saved") != std::string::npos,
            "an unchanged local roster discarded a current estimate");
        mixed.local_gpu_health("gpu0", "busy", false);
        mixed.local_producers({});
        auto const pending = mixed.fill_prediction();
        require(pending && !pending->schedule_observed && !pending->seconds && pending->members.expected == 6,
            "a local handoff retained the old schedule or lost published work");
        mixed.local_gpu_health("gpu0", "busy", false);
        deliver();
        require(detail("Local gpu0").starts_with("4 delivered   Not taking new work") &&
            detail("Local gpu0").find("Share") == std::string::npos && detail("remote").find("100.0%") != std::string::npos,
            "a retired local GPU kept its health alert or claimed a share of current work");
        mixed.local_producers("cpu, gpu0");
        require(detail("remote").find("Share") == std::string::npos, "local restart retained a remote-only window");
        deliver();
        require(detail("Local gpu0").find("50.0%") != std::string::npos && detail("remote").find("50.0%") != std::string::npos,
            "the restarted local GPU did not rejoin the measured worker roster");
        schedule();
        mixed.local_gpu_health("gpu0", {}, true);
        require(!mixed.fill_prediction()->schedule_observed && detail("remote").find("Share") == std::string::npos,
            "GPU memory pressure kept the schedule or delivery shares from before the device stopped taking work");
        deliver();
        schedule();
        mixed.local_gpu_health("gpu0", "device lost", false);
        require(mixed.fill_prediction()->schedule_observed && detail("remote").find("100.0%") != std::string::npos,
            "a late result or a changed GPU diagnostic distorted the remote-only delivery window");
        mixed.local_gpu_health("gpu0", {}, false);
        require(!mixed.fill_prediction()->schedule_observed && detail("remote").find("Share") == std::string::npos,
            "a recovered GPU retained the remote-only schedule or delivery shares");
        deliver();
        require(detail("Local gpu0").find("50.0%") != std::string::npos, "a recovered GPU could not contribute again");
    }
    progress.roster(18, 2, 0, false, false, false, {});
    require(!shows_schedule(), "stale schedule retained after a worker change");
    auto pending = progress.fill_prediction();
    require(pending && !pending->seconds && pending->members.expected == 9 && !pending->schedule_observed,
        "lost worker observations retained obsolete timing or discarded durable progress");
    progress.completed_fill();
    require(progress.fill_prediction()->seconds == 0 && progress.fill_prediction()->members.expected == 0,
        "a completed open fill retained a projected remainder");
    require(!progress.completed_schedule(), "a different worker roster retained an unmatched forecast");
    {
        DashboardJob farm;
        auto waiting = [&](std::string detail) {
            return farm.roster(28, 2, 0, true, true, true, {}, 1, {}, {"No eligible worker", std::move(detail)});
        };
        farm.roster(28, 2, 0, true, true, true, {}, 0, {}, {"No registered workers", "Join the broker"});
        require(waiting("Format mismatch") == "Worker registered. No eligible worker. Format mismatch" &&
            waiting("Format mismatch").empty() &&
            waiting("Worker paused").find("Worker paused") != std::string::npos,
            "a new reason for a blocked lease was hidden or an unchanged reason was repeated");
        farm.roster(28, 2, 0, true, true, true, {}, 0, {}, {"No registered workers", "Join the broker"});
        auto busy = farm.hired_member("ab0123456789", 3);
        DashboardFrame working, stopped;
        farm.fill(working, true, 0, false, {}, true);
        require(farm.generation_wait().empty(), "the progress line reported a pool wait during hired generation");
        busy.reset();
        farm.fill(stopped, true, 0, false, {}, true);
        require(working.state == "Hired work in progress" && stopped.state == "No registered workers" &&
            farm.generation_wait() == stopped.state,
            "volunteer admission masked active hired work or a stopped order stayed active");
        auto deliver = [&] { return farm.delivery("ab0123456789", "market", 1, 1024, 1000000000,
            0, 0, 0, 0, {}, {}, true); };
        require(deliver() == "Hired ab0123456789" && !deliver(), "hired order announced twice or under the wrong ID");
        DashboardFrame frame;
        farm.fill(frame, true);
        auto const& rows = frame.rows[DashboardFrame::workers];
        require(std::count_if(rows.begin(), rows.end(), [](auto const& row) {
            return row.value == "Hired ab0123456789" && row.detail.starts_with("2 delivered") &&
                row.detail.find("proof checks") != row.detail.npos && row.detail.find("market status") != row.detail.npos &&
                row.detail.find("eligible") == row.detail.npos && row.detail.find("Worker ID") == row.detail.npos;
        }) == 1, "hired work lost the delivery total or appeared as free pool capacity");
    }
    DashboardJob matched;
    FillCompletionForecast exact;
    exact.members.expected = exact.members.minimum = 4; exact.members.maximum = 4;
    exact.history[0] = {1, 1, 1};
    matched.plan_fill(exact);
    matched.schedule_fill(2, 99, 0, "storage", 0, false, {}, true);
    matched.schedule_fill(4, 10, 0, "storage", 0, false, {}, false);
    matched.published(2, 0);
    matched.schedule_fill(2, 1, 0, "storage", 0, false, {}, false);
    require(!matched.completed_schedule(), "an unfinished fill reported measured completion");
    matched.published(3, 1);
    matched.completed_fill();
    auto history = matched.completed_plan();
    require(history && history->remaining == 4 && history->predicted_seconds <= 4 && *history->actual_seconds >= 0,
        "the initial history estimate was lost when a measured schedule became available");
    auto comparison = matched.completed_schedule();
    auto const times = matched.progress();
    require(comparison && comparison->published == 0 && comparison->remaining == 4 && comparison->predicted_seconds == 10 &&
        comparison->actual_seconds && *comparison->actual_seconds == times.last_seconds - comparison->issued_seconds,
        "a partial schedule, inherited output or later grant changed the comparable final publication measurement");
    for (auto wait : {DashboardJob::Wait::pace, DashboardJob::Wait::scratch, DashboardJob::Wait::memory})
    {
        DashboardJob limited;
        limited.plan_fill(exact);
        limited.schedule_fill(4, 10, 0, "storage", 0, false, {}, false);
        limited.published(2, 0);
        limited.replot_activity(grow_controller_test::replot_activity_row(wait == DashboardJob::Wait::memory ? "waiting-memory" :
            wait == DashboardJob::Wait::scratch ? "waiting-scratch" : "waiting-pace"));
        limited.pacing(wait == DashboardJob::Wait::memory ? "Waiting for host RAM   3 GiB needed, 1 GiB free" : "Next group in 1h", wait);
        DashboardFrame waiting;
        limited.fill(waiting, false);
        auto const actions = dashboard_actions(waiting);
        require(waiting.state == (wait == DashboardJob::Wait::pace ? "Pacing" : "Waiting") &&
            actions.size() == 1 && actions.front().value == waiting.summary &&
            (wait != DashboardJob::Wait::memory || (waiting.summary.ends_with("1 GiB free") &&
                actions.front().detail.find("plotting terminal") != std::string::npos)),
            "the dashboard confused resource waits with rate limits");
        limited.pacing({});
        auto remaining = exact;
        remaining.members.expected = remaining.members.minimum = 2;
        remaining.members.maximum = 2;
        limited.plan_fill(remaining);
        limited.schedule_fill(2, 5, 0, "storage", 0, false, {}, false);
        limited.published(2, 0);
        limited.completed_fill();
        require(!limited.completed_plan() && !limited.completed_schedule(),
            "pacing or resource waits counted against the hardware forecast");
    }
    matched.decision("Earlier", "Selected a destination");
    matched.decision("Storage", "Selected a scratch root");
    DashboardFrame comparisons; matched.fill(comparisons, false);
    auto visible = [&]
    {
        std::set<std::string> names;
        size_t next = comparisons.activity_start.value();
        for (auto const& row : comparisons.rows[DashboardFrame::decisions])
            if (!comparisons.timed_decision(row, next)) names.insert(row.value);
        return names;
    };
    auto const full_activity = visible();
    require(full_activity.contains("Initial fill estimate") && full_activity.contains("Final publication forecast") &&
        !full_activity.contains("Storage") && !full_activity.contains("Earlier"),
        "the activity view dropped an unmatched forecast or repeated a timed decision");
    auto& activity_rows = comparisons.rows[DashboardFrame::stages];
    require(activity_rows.at(*comparisons.activity_start).value == "Storage", "newest scheduling decision missing from timed activity");
    activity_rows.resize(*comparisons.activity_start + 1);
    auto const partial_activity = visible();
    require(partial_activity.contains("Earlier") && !partial_activity.contains("Storage"),
        "an attached activity prefix hid a scheduling decision outside its history window");
    matched.plan_fill(exact);
    matched.schedule_fill(4, 5, 0, "storage", 0, false, {}, false);
    matched.published(1, 0);
    matched.completed_fill();
    require(!matched.completed_schedule(), "a short fill was scored as a complete schedule");
    DashboardJob named;
    named.named_target(5);
    named.published(2, 2);
    named.schedule_fill(3, 4, 0, "storage", 0, false, {}, false);
    named.published(3, 0); named.completed_fill();
    require(named.completed_schedule() && named.completed_schedule()->remaining == 3,
        "a named group batch counted resumed members against the prediction");
    auto gpu_status = [&](std::string const& cause, bool waiting) {
        progress.local_gpu_health("gpu0", cause, waiting);
        DashboardFrame frame; progress.fill(frame, false);
        auto const& workers = frame.rows[DashboardFrame::workers];
        auto const row = std::find_if(workers.begin(), workers.end(), [](auto const& entry)
            { return entry.value == "Local gpu0"; });
        return row == workers.end() ? DashboardFrame::Row{} : *row;
    };
    auto waiting = gpu_status({}, true);
    require(waiting.value == "Local gpu0" && waiting.detail == "Waiting for GPU memory",
        "private GPU memory pressure was missing from the worker view");
    auto recovering = gpu_status("device lost", false);
    require(recovering.value == "Local gpu0" && recovering.detail == "GPU recovering   device lost",
        "private GPU recovery lost its driver cause after waiting for memory");
    require(gpu_status({}, false).value.empty(), "available GPU retained its previous worker status");
    {
        DashboardJob restarting;
        restarting.local_gpu_health("gpu0", "busy", false);
        restarting.local_producers("gpu0");
        restarting.roster(28, 2, 1, true, true, true, {{"id", "process", "worker", "GPU", "endpoint", 0, 1}},
            1, {{"Old pool", "connected"}}, {"Old wait", "try later"});
        restarting.delivery("id", "process", 1, 100, 10, 4, 2, 3, 0);
        restarting.reset_producers();
        for (bool shared : {true, false})
        {
            DashboardFrame after;
            restarting.fill(after, shared);
            auto const& rows = after.rows[DashboardFrame::workers];
            require(std::none_of(rows.begin(), rows.end(), [](auto const& row) {
                return row.value == "Old pool" || row.value == "Old wait" || row.value == "Local gpu0" ||
                       row.value == "Local producers" || row.detail.find("eligible slot") != row.detail.npos;
            }) && std::any_of(rows.begin(), rows.end(), [](auto const& row) {
                return row.value == "worker" && row.detail.starts_with("1 delivered");
            }), "a replaced executor retained its supply or lost delivered work");
        }
    }
    progress.roster(18, 2, 1, true, true, true, {{"id", "process", "worker", "GPU", "endpoint", 0, 1}});
    progress.failed_delivery("id", "process", "insufficient memory");
    DashboardFrame snapshot;
    progress.fill(snapshot, true);
    auto const& worker_rows = snapshot.rows[DashboardFrame::workers];
    require(std::count_if(worker_rows.begin(), worker_rows.end(), [](auto const& row) { return row.value == "worker"; }) == 1 &&
        std::any_of(worker_rows.begin(), worker_rows.end(), [](auto const& row) {
            return row.value == "worker" && row.detail.find("1 failed assignment. insufficient memory") != row.detail.npos &&
                row.detail.find("1 eligible slot") != row.detail.npos && row.detail.find("Worker ID id") != row.detail.npos;
        }) &&
        std::none_of(worker_rows.begin(), worker_rows.end(), [](auto const& row) { return row.detail.find(" delivered") != row.detail.npos; }),
        "worker availability and failure must share one record without counting failed work");
    require(progress.delivery("id", "process", 1, 100, 10, 4, 2, 3, 0) == "worker",
        "a failed assignment consumed the worker's first validated delivery announcement");
    DashboardFrame readings;
    readings.add(DashboardFrame::stages, "Generate", "0 active");
    readings.add(DashboardFrame::stages, "Transfer", "1 MiB received");
    readings.add(DashboardFrame::stages, "Assembly", "1 member");
    std::array active_phase{DashboardFrame::Row{"packing   1 active", "128 KiB written"}};
    progress.fill(readings, true, 0, false, active_phase);
    auto const& delivered = readings.rows[DashboardFrame::workers];
    require(std::count_if(delivered.begin(), delivered.end(), [](auto const& row) { return row.value == "worker"; }) == 1 &&
        std::any_of(delivered.begin(), delivered.end(), [](auto const& row) {
        return row.value == "worker" && row.detail.starts_with("1 delivered") &&
            row.detail.find("Total validated") != std::string::npos && row.detail.find("1 eligible slot") != row.detail.npos;
    }), "the worker view lost the validated delivery or its timing");
    auto const& stages = readings.rows[DashboardFrame::stages];
    require(readings.activity_start == 5 && stages[0].value == "Generate" && stages[1].value == "Transfer" &&
        stages[2].value == "Assembly" && stages[3].value == "Publish" && stages[4].detail == "128 KiB written" &&
        stages.at(5).value == "Accepted delivery", "summary stages, measured phases and newest worker activity lost their order");
    {
        using namespace grow_controller_test;
        StatusComputeObservation probe; probe.scope = "status-override";
        probe.diagnosis.status = "compatible-workers-observed"; probe.diagnosis.condition = "Pool B";
        auto frame = status_dashboard(probe.diagnosis, probe);
        frame.add(DashboardFrame::workers, "other-worker", "Observed directly");
        auto owner = readings;
        attach_status_owner(frame, std::move(owner), probe);
        auto const& rows = frame.rows[DashboardFrame::workers];
        require(rows.size() == delivered.size() + 2 && rows[delivered.size()].value.find("status-override") != std::string::npos &&
            rows[delivered.size()].detail.starts_with("Pool B") && rows.back().value == "other-worker" &&
            frame.pool_generation == readings.pool_generation && frame.rows[DashboardFrame::stages].size() == stages.size() &&
            std::any_of(rows.begin(), rows.end(), [](auto const& row) { return row.value == "worker" && row.detail.starts_with("1 delivered"); }),
            "another pool's status probe replaced owner deliveries or disappeared on attachment");
        auto busy = readings;
        for (size_t i = 0; i < DashboardFrame::row_limit; ++i) busy.add(DashboardFrame::workers, "owner worker");
        auto live = status_dashboard(probe.diagnosis, probe);
        live.add(DashboardFrame::workers, "other-worker", "GPU recovering");
        attach_status_owner(live, std::move(busy), probe);
        auto const& combined = live.rows[DashboardFrame::workers];
        require(combined.size() == DashboardFrame::row_limit && live.omitted[DashboardFrame::workers] == delivered.size() + 2 &&
            combined.back().detail == "GPU recovering" && combined.front().value == delivered.front().value,
            "a full owner roster crowded out the requested worker probe or lost its omission count");
        probe.diagnosis.status = "not-queried";
        auto saved = status_dashboard(probe.diagnosis, probe);
        attach_status_owner(saved, std::move(frame), probe);
        require(saved.rows[DashboardFrame::workers].size() == delivered.size() + 2,
            "a saved observation fabricated a second live compute probe");
        StatusDiagnosis paused{"paused", "The other drive is paused.", "bay B", {}, {}, "resume bay-B", true};
        auto observer = status_dashboard(paused, probe);
        observer.add(DashboardFrame::overview, "Check this item", "The drive moved", DashboardFrame::Section::waiting);
        DashboardFrame active;
        active.add(DashboardFrame::overview, "Check this item", "The drive moved", DashboardFrame::Section::waiting);
        active.add(DashboardFrame::decisions, "Pacing", "Waiting for the next group", DashboardFrame::Section::waiting);
        attach_status_owner(observer, std::move(active), probe);
        auto const problems = dashboard_actions(observer);
        require(problems.size() == 3 && std::any_of(problems.begin(), problems.end(), [](auto const& row) {
            return row.value == "resume bay-B";
        }), "an owner attachment lost the observer's resume action or repeated a warning");
        FarmingOwnerHealth writer; writer.status = "live"; writer.lock_held = writer.checked = true;
        for (auto state : {"pacing", "waiting-scratch", "waiting-memory"})
        {
            writer.last_state = state;
            auto const diagnosis = farming_status_diagnosis("ready", {}, {}, "active", "effective", {}, writer, true, false);
            auto const report = status_dashboard(diagnosis, probe, "Saved output counts");
            auto const actions = dashboard_actions(report);
            require(!diagnosis.blocking && diagnosis.status == state && actions.size() == 1 &&
                actions.front().value == diagnosis.condition && actions.front().detail == diagnosis.next &&
                report.rows[DashboardFrame::overview].front().value == "Saved output counts" &&
                DashboardWeb::render(report).find("href=\"#actions\"") != std::string::npos,
                "a saved status hid the current wait, lost the retry guidance or marked it as blocking");
        }
        DashboardFrame inventory, heartbeat;
        constexpr size_t count = DashboardFrame::row_limit + 400;
        for (size_t i = 0; i < count; ++i)
        {
            DashboardFrame::Ledger drive{"bay-" + std::to_string(i), i + 1 == count ? "offline" : "complete"};
            inventory.add_destination(drive, count);
            heartbeat.add_destination(std::move(drive));
        }
        inventory.prioritize_destinations();
        require(heartbeat.omitted_destinations == 400 && heartbeat.ledger.back().needs_attention(),
            "the bounded owner snapshot dropped a late drive failure");
        attach_status_owner(inventory, std::move(heartbeat), probe);
        auto const page = DashboardWeb::render(inventory);
        require(!inventory.omitted_destinations && inventory.ledger.size() == count &&
            inventory.ledger.front().state == "offline" && dashboard_actions(inventory).size() == 1 &&
            page.find(">" + std::to_string(count) + " · bay-" + std::to_string(count - 2) + "</th>") != page.npos,
            "a partial heartbeat hid drives from the complete read-only map");
        pos2gpu::BrokerSnapshot sample;
        sample.summary.workers = sample.summary.queued = count;
        sample.endpoint = {"127.0.0.1", 18444};
        for (size_t i = 0; i < count; ++i)
        {
            auto& worker = sample.workers.emplace_back();
            worker.identity = worker.hardware.host = "worker-" + std::to_string(i);
            worker.endpoint = {"127.0.0.1", 18445};
            sample.jobs.emplace_back().id = i + 1;
        }
        for (bool complete : {false, true})
        {
            sample.workers_complete = sample.jobs_complete = complete;
            auto const roster = pos2gpu::BrokerDashboard{}.render({}, sample);
            auto const& workers = roster.rows[DashboardFrame::workers];
            auto const& tasks = roster.rows[DashboardFrame::stages];
            require(workers.size() == count + !complete && tasks.size() == count + !complete &&
                workers.back().value == sample.workers.back().hardware.host &&
                tasks.back().value.starts_with("Task " + std::to_string(count) + " ") &&
                (complete || (workers.front().value == "Partial worker list" && tasks.front().value == "Partial task list")),
                "a read-only broker dashboard hid requested rows or the partial inventory notice");
        }
        DashboardFrame inspected, live_drive;
        inspected.add_destination({"inspected", "missing-outputs"});
        live_drive.add_destination({"running", "active"});
        attach_status_owner(inspected, std::move(live_drive), probe, true);
        require(inspected.ledger.front().state == "missing-outputs", "the live writer hid the on-disk inspection");
    }
#if defined(__linux__) || defined(_WIN32)
    std::string const job(64, 'f');
    DashboardFeed feed(job);
    require(!feed.wants_frame(), "inactive dashboard sampled a frame without a reader");
    FarmingOwnerHealth owner; owner.lock_held = owner.local_process_proven = owner.heartbeat_current = true;
#ifdef _WIN32
    owner.local_pid = ::GetCurrentProcessId();
#else
    owner.local_pid = uint64_t(::getpid());
#endif
    owner.local_process_start = std::stoull(farming_owner_detail::process_start(owner.local_pid));
    require(!DashboardFeed::read(job, owner) && feed.wants_frame(), "reader did not signal a new local attachment");
    DashboardFrame sent; sent.title = "Local owner"; sent.summary = "Publishing";
    sent.add(DashboardFrame::workers, "ready", "registered"); sent.add(DashboardFrame::decisions, "packed", "RAM admitted");
    for (size_t row = 0; row < 96; ++row)
        sent.add(DashboardFrame::resources, "HDD " + std::to_string(row), "Read and write service on the selected farm volume");
    feed.publish(sent);
    uint64_t age = UINT64_MAX;
    auto got = DashboardFeed::read(job, owner, &age);
    require(got && got->title == sent.title && got->summary == sent.summary && age < 5000 &&
        got->rows[DashboardFrame::workers].at(0).detail == "registered" &&
        got->rows[DashboardFrame::decisions].at(0).value == "packed" &&
        got->rows[DashboardFrame::resources].size() == 96 && got->rows[DashboardFrame::resources].back().value == "HDD 95" &&
        got->rows[DashboardFrame::resources].back().detail == sent.rows[DashboardFrame::resources].back().detail,
        "attached local snapshot lost its job, age, data or full 96-volume resource inventory");
    DashboardJob migration;
    migration.replot_progress({2, 8, 3, 1, 1024, 4096, {present, absent}});
    migration.replot_activity({"Waiting for confirmation", "Check the target harvester.", DashboardFrame::Section::waiting});
    DashboardFrame waiting_frame; waiting_frame.title = "fill   replot";
    migration.fill(waiting_frame, false);
    feed.publish(waiting_frame); got = DashboardFeed::read(job, owner);
    require(got && got->summary == "2 / 8 replacements completed" && got->state == "Waiting for confirmation" &&
        got->panels[1].rows[1].detail == "3" && got->panels[1].rows[2].detail == "1" &&
        got->panels[1].rows[3].detail == dashboard_bytes(1024) + " / " + dashboard_bytes(4096) &&
        got->ledger.size() == 2 && got->ledger[1].state == "unavailable" &&
        got->rows[DashboardFrame::overview].front().detail == "Check the target harvester.",
        "attached replot lost progress, its wait reason or the early-deletion allowance");
    migration.replot_activity({"Building replacement", "Checking the next group.", DashboardFrame::Section::active});
    DashboardFrame resumed; migration.fill(resumed, false);
    require(resumed.state == "Building replacement", "resumed replot retained a wait from another group");
    for (size_t row = 96; row < 310; ++row) sent.add(DashboardFrame::resources, "HDD " + std::to_string(row), std::string(900, 'x'));
    sent.add(DashboardFrame::farm, "one late lookup");
    feed.publish(sent); got = DashboardFeed::read(job, owner);
    require(got && got->rows[DashboardFrame::farm].at(0).value == "one late lookup",
        "busy resources crowded out another dashboard view");
    auto const& rows = got->rows[DashboardFrame::resources];
    require(rows.size() > 96 && rows.size() < 256 && rows.back().value == sent.rows[DashboardFrame::resources][rows.size() - 1].value &&
        rows.size() + got->omitted[DashboardFrame::resources] == 310 && dashboard_actions(*got).empty(),
        "bounded packed snapshot lost the total rows omitted by its source or transfer");
    require(got->role == DashboardFrame::Role::general && !got->progress && !got->activity_start && got->ledger.empty(),
        "a legacy-only snapshot acquired Operations data");
    {
        DashboardFrame busy; busy.title = "Busy owner";
        for (size_t i = 0; i < DashboardFrame::row_limit; ++i)
            busy.add(DashboardFrame::workers, "Worker", "Ready");
        busy.add(DashboardFrame::workers, "Worker", "GPU recovering", DashboardFrame::Section::waiting);
        feed.publish(busy);
        auto snapshot = DashboardFeed::read(job, owner);
        require(snapshot && snapshot->rows[DashboardFrame::workers].size() == DashboardFrame::row_limit &&
            snapshot->omitted[DashboardFrame::workers] == 1, "the omission notice displaced a worker reading");
        auto const actions = dashboard_actions(*snapshot);
        require(actions.size() == 2 && actions.front().detail == "GPU recovering" && actions.back().value == "Partial snapshot" &&
            DashboardWeb::render(*snapshot).find("Partial snapshot") != std::string::npos,
            "a full roster crowded out a worker wait or hid the omission count");
        busy.rows[DashboardFrame::workers].front().detail = std::string(UINT16_MAX, 'x');
        feed.publish(busy);
        snapshot = DashboardFeed::read(job, owner);
        require(snapshot && snapshot->rows[DashboardFrame::workers].empty() &&
            snapshot->omitted[DashboardFrame::workers] == DashboardFrame::row_limit + 1 &&
            dashboard_actions(*snapshot).size() == 1, "the observer reported all clear with an omitted wait");
    }
    DashboardFeed::Compute selection{"/private/account", "127.0.0.1:18444", "cpu", true, false, true};
    feed.set_compute(selection);
    DashboardFrame rich; rich.title = "Publishing"; rich.summary = "Plot owner";
    rich.role = DashboardFrame::Role::fill; rich.state = "Running"; rich.latest_output = "plots/é.gplot";
    rich.metrics[2] = {"Member rate", "3 per minute"};
    rich.panels[1].heading = "Receivers"; rich.panels[1].rows[1] = {"CPU", "Ready"};
    rich.panels[0].rows[2] = {"Workers", "One eligible"}; rich.panels[1].rows[3] = {"Last output", "3 s ago"};
    rich.elapsed_seconds = 48;
    rich.progress.emplace(0, 17);
    rich.add(DashboardFrame::stages, "Generate", "Remote"); rich.activity_start = 1;
    rich.omitted[DashboardFrame::stages] = 3;
    rich.add_destination({"plots/online", "Online", true, 0, 7, {}, 0, 1, 8});
    rich.add_destination({"plots/absent", "Offline", false, {}, {}, 2, 11, {}, {}});
    rich.omitted_destinations = 4;
    for (size_t i = 0; i < dashboard_feed_detail::legacy_views; ++i)
        rich.add(DashboardFrame::View(i), "Legacy view " + std::to_string(i));
    feed.publish(rich); got = DashboardFeed::read(job, owner);
    require(got && got->role == rich.role && got->state == rich.state && got->latest_output == rich.latest_output &&
        got->metrics[2].value == "Member rate" && got->metrics[2].detail == "3 per minute" &&
        got->panels[1].heading == "Receivers" && got->panels[1].rows[1].value == "CPU" &&
        got->panels[1].rows[1].detail == "Ready" && got->progress == rich.progress && !got->member_limit_progress &&
        got->elapsed_seconds == 48 && got->panels[0].rows[2].detail == "One eligible" && got->panels[1].rows[3].detail == "3 s ago" &&
        got->rows[DashboardFrame::stages].at(0).detail == "Remote" && got->activity_start == 1 && got->omitted[DashboardFrame::stages] == 3 &&
        got->ledger.size() == 2 && got->omitted_destinations == 4 && DashboardFeed::read_compute(job, owner) == selection,
        "Operations round trip changed the frame, stage count, destination count or v3 compute selection");
    auto const& online = got->ledger[0]; auto const& offline = got->ledger[1];
    require(online.path == "plots/online" && online.inspected && online.files == 0 && online.members == 7 &&
        !online.missing_files && online.missing_members == 0 && online.planned_files == 1 && online.planned_members == 8 &&
        offline.state == "Offline" && !offline.inspected && !offline.files && !offline.members &&
        offline.missing_files == 2 && offline.missing_members == 11 && !offline.planned_files && !offline.planned_members,
        "the feed confused uninspected, missing and saved destination counts");
    std::array<char, 1024> extension{};
    auto const length = dashboard_feed_detail::write_operations(extension, rich);
    dashboard_feed_detail::OperationsHeader header;
    std::memcpy(&header, extension.data(), sizeof(header));
    DashboardFrame original;
    require(header.bytes < length && dashboard_feed_detail::read_operations(std::span(extension).first(header.bytes), original) &&
        original.panels[1].rows[1].detail == "Ready" && original.panels[0].rows[2].value.empty() && original.progress == rich.progress &&
        !original.elapsed_seconds && !original.activity_start, "original two-row Operations field indices or exact progress changed");
    require(dashboard_feed_detail::read_operations(std::span(extension).first(length - sizeof(dashboard_feed_detail::ActivityBoundary)), original) &&
        original.elapsed_seconds == rich.elapsed_seconds && !original.activity_start,
        "the earlier Operations feed with panel details acquired a stage history boundary");
    DashboardFrame fallback; fallback.title = "Legacy frame";
    require(length > sizeof(dashboard_feed_detail::OperationsHeader) &&
        !dashboard_feed_detail::read_operations(std::span(extension).first(length - 1), fallback),
        "reader accepted a truncated Operations record");
    auto corrupt = extension; corrupt[0] ^= 1;
    require(!dashboard_feed_detail::read_operations(corrupt, fallback), "reader accepted an unknown extension");
    corrupt = extension; corrupt[length - 1] = 0;
    uint32_t const truncated = uint32_t(length - 1);
    std::memcpy(corrupt.data() + offsetof(dashboard_feed_detail::OperationsHeader, bytes), &truncated, sizeof(truncated));
    require(!dashboard_feed_detail::read_operations(corrupt, fallback) && fallback.title == "Legacy frame" && fallback.ledger.empty(),
        "a malformed ledger count leaked a partial extension into the legacy display");
    auto labelled = rich;
    using Kind = DashboardFrame::ResourceKind;
    using Section = DashboardFrame::Section;
    labelled.resource_history = {{Kind::disk_write, "disk0", {}, {{1000, {}}, {2180, 0}, {5950, 31250.5}}},
        {Kind::gpu_activity, "card1", 100, {{5950, 78}}}};
    labelled.job_pools = {{std::string(64, 'a'), "Local owner", "192.0.2.1:18444", "code", true, true},
        {std::string(64, 'b'), "Enrolled", {}, {}, false, {}},
        {std::string(64, 'c'), "Per-job broker", "HOST:18444", {}, false, false}};
    labelled.rows[DashboardFrame::workers][0].section = Section::pools;
    labelled.add(DashboardFrame::workers, "One", {}, Section::workers);
    labelled.add(DashboardFrame::workers, "Two", {}, Section::workers);
    labelled.rows[DashboardFrame::stages][0].section = Section::active;
    for (auto section : {Section::processor, Section::graphics, Section::storage, Section::network, Section::power})
        labelled.add(DashboardFrame::resources, "Device reading", {}, section);
    feed.publish(labelled);
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        auto view = DashboardFeed::read(job, owner);
        require(view && std::equal(view->rows[DashboardFrame::resources].begin(), view->rows[DashboardFrame::resources].end(),
            labelled.rows[DashboardFrame::resources].begin(), labelled.rows[DashboardFrame::resources].end(),
            [](auto const& a, auto const& b) { return a.section == b.section; }),
            "the attached dashboard lost resource categories");
        require(view && view->resource_history == labelled.resource_history && view->job_pools == labelled.job_pools &&
            view->rows[DashboardFrame::workers][0].section == Section::pools &&
            view->rows[DashboardFrame::workers][1].section == Section::workers && view->rows[DashboardFrame::workers][2].section == Section::workers &&
            view->rows[DashboardFrame::stages][0].section == Section::active && view->rows[DashboardFrame::resources][0].section == Section::general &&
            view->activity_start == rich.activity_start && view->ledger.size() == 2,
            "an attached redraw changed a history, section, stage boundary or legacy row");
    }
    std::array<char, 512> observations{};
    auto const observation_bytes = dashboard_feed_detail::write_observations(observations, labelled);
    require(observation_bytes > sizeof(dashboard_feed_detail::ObservationsFooter) &&
        !dashboard_feed_detail::read_observations(std::span(observations).last(observation_bytes - 1), fallback) &&
        fallback.resource_history.empty() && fallback.title == "Legacy frame",
        "an incomplete resource trailer changed the legacy frame");
    // Leave exactly enough room for the optional readings alone. The text of
    // each wait travels separately and must still be recognized by Actions.
    for (bool pools : {false, true})
    {
        DashboardFrame busy;
        if (pools) busy.job_pools = labelled.job_pools;
        else busy.resource_history = labelled.resource_history;
        auto room = std::span(observations).first(dashboard_feed_detail::write_observations(observations, busy));
        busy.add(DashboardFrame::resources, "Disk", "Writing", Section::storage);
        busy.add(DashboardFrame::workers, "Worker", "GPU recovering", Section::waiting);
        busy.add(DashboardFrame::decisions, "Group", "Waiting for storage", Section::waiting);
        DashboardFrame observer;
        for (auto tab : {DashboardFrame::resources, DashboardFrame::workers, DashboardFrame::decisions})
            for (auto const& row : busy.rows[tab]) observer.add(tab, row.value, row.detail);
        auto const bytes = dashboard_feed_detail::write_observations(room, busy);
        require(dashboard_feed_detail::read_observations(room.last(bytes), observer) &&
            dashboard_actions(observer).size() == 2, "optional dashboard readings displaced current waits");
    }
    auto open_frame = rich; open_frame.progress.reset(); open_frame.member_limit_progress.emplace(4, 12);
    feed.publish(open_frame); got = DashboardFeed::read(job, owner);
    require(got && !got->progress && got->member_limit_progress == open_frame.member_limit_progress && got->elapsed_seconds == 48 &&
        got->resource_history.empty() && got->job_pools.empty() && got->rows[DashboardFrame::workers][0].section == Section::general,
        "attaching changed an open member ceiling into an exact completion target");
    dashboard_feed_detail::write_operations(extension, open_frame);
    std::memcpy(&header, extension.data(), sizeof(header));
    require(!header.progress, "the original feed reader would render a completion percentage for an open member ceiling");
    rich.role = DashboardFrame::Role::worker; rich.progress.reset();
    for (size_t i = 0; i < 300; ++i)
    {
        rich.add(DashboardFrame::stages, "Stage " + std::to_string(i), std::string(350, 's'));
        rich.add_destination({std::string(350, 'd'), "Saved"});
        rich.add(DashboardFrame::resources, "Drive " + std::to_string(i), std::string(350, 'r'));
    }
    rich.activity_start = rich.rows[DashboardFrame::stages].size();
    feed.publish(rich); got = DashboardFeed::read(job, owner);
    require(got && got->role == rich.role && !got->progress && got->ledger.size() > 2 && got->ledger.size() < 256 &&
        got->ledger.size() + got->omitted_destinations == 306 && got->rows[DashboardFrame::stages].size() > 1 &&
        got->rows[DashboardFrame::stages].size() + got->omitted[DashboardFrame::stages] == 304 &&
        got->activity_start == got->rows[DashboardFrame::stages].size() &&
        got->rows[DashboardFrame::resources].size() > 2 && DashboardFeed::read_compute(job, owner) == selection,
        "saturated Operations snapshot lost omissions, existing views or its compute selection");
    for (size_t i = 0; i < dashboard_feed_detail::legacy_views; ++i)
        require(got->rows[i].front().value == "Legacy view " + std::to_string(i), "new rows displaced a legacy tab");
    require(!DashboardFeed::read(std::string(64, 'a'), owner), "snapshot from another job was attached");
    auto stale = owner; ++stale.local_process_start;
    require(!DashboardFeed::read(job, stale), "reused owner PID supplied another generation's snapshot");
    stale = owner; stale.heartbeat_current = false;
    require(!DashboardFeed::read(job, stale), "stale owner heartbeat supplied a live snapshot");
    stale = owner; stale.local_process_proven = false;
    require(!DashboardFeed::read(job, stale), "remote owner was treated as a proven local dashboard");
    feed.clear_compute();
    require(!DashboardFeed::read_compute(job, owner) && !DashboardFeed::read(job, owner) && feed.wants_frame(),
        "a waiting executor advertised stale compute or dropped the active dashboard reader");

    Directory scratch; DashboardFeed shared(multi_observer_job);
    auto const first_path = scratch.path / "first", second_path = scratch.path / "second";
    auto first = std::async(std::launch::async, run_dashboard_reader, owner, first_path);
    auto second = std::async(std::launch::async, run_dashboard_reader, owner, second_path);
    auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    while ((!fs::exists(first_path) || !fs::exists(second_path) || !shared.wants_frame()) &&
        std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    require(fs::exists(first_path) && fs::exists(second_path) && shared.wants_frame(),
        "separate local observers could not attach to their live job");
    auto common = dashboard_lookup_fixture();
    require(matching_dashboard_lookups(common), "owner mixed lookup measurements, scope, deadline or log coverage");
    common.title = "Shared owner"; common.add(DashboardFrame::resources, "resource visible");
    auto crowded = common;
    crowded.farm_observations[0].scope.assign(600, 'x');
    crowded.omitted_farm_observations = 7;
    std::array<char, 128> limited{};
    auto const farm_bytes = dashboard_feed_detail::write_farm_observations(limited, crowded);
    auto decoded = common;
    require(farm_bytes && dashboard_feed_detail::read_farm_observations(limited, decoded) &&
        decoded.farm_observations.size() == 1 && decoded.omitted_farm_observations == 10 &&
        decoded.farm_observations[0].fallback_row == 3 && decoded.farm_observations[0].window.incomplete &&
        decoded.rows[DashboardFrame::farm][2].section == DashboardFrame::Section::lookups,
        "an omitted lookup source hid another source's fallback or lost the omitted count");
    decoded.rows[DashboardFrame::farm].resize(2);
    require(dashboard_feed_detail::read_farm_observations(limited, decoded) && !decoded.farm_observations[0].fallback_row &&
        !dashboard_feed_detail::read_farm_observations(std::span(limited).last(farm_bytes - 1), decoded),
        "a missing text row or an incomplete lookup attachment created a fallback link");
    dashboard_filter_activity(feed, job, owner);
    dashboard_many_lookups(feed, job, owner);
    // Readers or writer may deliberately skip a busy frame.
    while (std::chrono::steady_clock::now() < until)
    {
        shared.publish(common);
        if (first.wait_for(std::chrono::milliseconds(20)) == std::future_status::ready &&
            second.wait_for(std::chrono::milliseconds(20)) == std::future_status::ready) break;
    }
    require(first.get() == 0 && second.get() == 0, "separate observers did not both receive the owner's frame");
#ifdef __linux__
    require(!shared.wants_frame(), "owner kept sampling after both monitoring processes exited");
#endif
#endif
}
}

int main(int argc, char** argv)
try
{
#if defined(__linux__) || defined(_WIN32)
    if (argc == 5 && std::string_view(argv[1]) == "--dashboard-reader") return dashboard_reader(argv);
#endif
    if (argc == 3 && std::string_view(argv[1]) == "--codec-publication")
    { accepted_remote_publication(fs::path(argv[2])); return 0; }
    if (argc == 3 && std::string_view(argv[1]) == "--private-publication")
    { private_local_delegation(fs::path(argv[2])); return 0; }
    if (argc == 2 && std::string_view(argv[1]) == "--private-local") { private_local_delegation(); owner_dashboard_feed(); return 0; }
    require(argc == 1, "usage: grow_pool_owner_test [--private-local | --private-publication EMPTY_DIRECTORY | --codec-publication EMPTY_DIRECTORY]");
    optional_successor_failures();
    completed_worker_output_forecast();
    private_pool_finish_comparison();
    private_local_delegation({}, true);
    owner_dashboard_feed();
    repartition_and_global_admission();
    late_packed_capacity();
    owner_broker_restart();
    packed_singleton_reoffer();
    accepted_remote_publication();
    std::cout << "owner scratch recovery, global admission, packed prefetch, broker restart and remote publication passed\n";
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
