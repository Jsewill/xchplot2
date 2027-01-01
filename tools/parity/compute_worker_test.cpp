// Like the grow engine tests, include the implementation to exercise private
// bounded execution paths without adding a public testing-only interface.
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND && defined(__linux__)
#define GROW_TEST_WORKER_GPU 1
#endif
#include "host/ComputeWorker.cpp"
#include "host/BrowserFragments.hpp"
#include "host/MatchSizing.hpp"
#include "host/WorkerGpuProcess.hpp"
#include "compute_pool_fixture.hpp"
#include <iostream>
#ifdef _WIN32
#include <tlhelp32.h>
#else
#include <dirent.h>
#endif

using namespace group_grow;
using group_tools::require;
std::vector<uint64_t> worker_original_reference(uint8_t, uint8_t, std::array<uint8_t, 32> const&);
uint64_t worker_original_capacity(uint8_t, uint8_t);

template <typename Operation> void rejects(Operation&& operation)
{
    bool rejected = false;
    try { operation(); } catch (std::exception const&) { rejected = true; }
    require(rejected, "worker accepted an invalid or over-budget operation");
}

void browser_fragments()
{
    using namespace pos2gpu::browser;
    constexpr uint32_t count = uint32_t(frame_rows) + 2;
    constexpr uint64_t limit = uint64_t{1} << 56;
    std::vector<uint64_t> rows(count, UINT32_MAX);
    rows[0] = 0;
    rows[frame_rows - 1] += UINT32_MAX;
    rows[frame_rows] = rows[frame_rows - 1] + 1;
    rows.back() = limit - 1;

    Encoder encoder(count);
    Decoder decoder;
    size_t offset = 0;
    auto receive = [&](auto frame)
    {
        require(!decoder.complete(), "premature browser member completion");
        auto const result = decoder.read(frame, count, limit);
        require(std::equal(result.begin(), result.end(), rows.begin() + offset), "browser member changed across frames");
        offset += result.size();
    };
    encoder.append(std::span(rows).first(7), receive);
    encoder.append(std::span(rows).subspan(7, frame_rows - 6), receive);
    require(offset == frame_rows, "browser did not stream the first frame");
    rejects([&] { decoder.read(std::array{count - 1, 1u, 0u}, count, limit); });
    encoder.append(std::span(rows).last(1), receive);
    require(offset == rows.size() && decoder.complete(), "truncated browser member");
    rejects([&] { decoder.read(std::array{count, 1u, 0u}, count, limit); });
    rejects([&] { encoder.append(std::span(rows).last(1), receive); });

    Decoder invalid;
    for (auto const& frame : std::vector<std::vector<uint32_t>>{
        {}, {0, 0, 0}, {count + 1, 1, 1}, {2, 1, 1}, {1, 1, 1, 2},
        {1, 1, UINT32_MAX}, {1, 1, UINT32_MAX, 1, 0}, {1, 1, UINT32_MAX, 0, 1u << 24}})
        rejects([&] { invalid.read(frame, count, limit); });
    require(!invalid.total(), "rejected browser frame advanced the decoder");
}

void packed_word_validation()
{
    std::array<uint32_t, 7> boundaries{0, 0, 7, 7, 19, 73, 73};
    for (uint8_t k = 18; k <= 28; k += 2)
    {
        unsigned const width = k + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        std::vector<uint64_t> fields(boundaries.back());
        for (size_t chunk = 1; chunk < boundaries.size(); ++chunk)
            for (size_t i = boundaries[chunk - 1]; i < boundaries[chunk]; ++i)
                fields[i] = 17 * (i - boundaries[chunk - 1]);
        auto pack = [&]
        {
            std::vector<uint64_t> words((fields.size() * width + 63) / 64);
            for (size_t i = 0; i < fields.size(); ++i)
                for (unsigned b = 0; b < width; ++b)
                    if (fields[i] & (uint64_t(1) << b))
                        words[(i * width + b) / 64] |= uint64_t(1) << ((i * width + b) % 64);
            return words;
        };
        auto check = [&](std::span<uint64_t const> words, size_t tile, bool wide = false)
        {
            PackedWordValidation state;
            for (size_t i = 0; i < words.size(); i += tile)
                state.append(k, wide, boundaries, i, words.subspan(i, std::min(tile, words.size() - i)));
            return state.complete(k, fields.size());
        };
        auto words = pack();
        for (size_t tile = 1; tile <= words.size(); ++tile)
            require(check(words, tile), "packed stream failed at a word or empty chunk boundary");
        require(!check(std::span(words).first(words.size() - 1), 1), "packed stream accepted a truncated tile");
        words.back() |= uint64_t(1) << 63;
        require(!check(words, 1), "packed stream accepted nonzero padding");
        fields.back() = 0;
        rejects([&] { check(pack(), 1, true); });
        fields.back() = fields[fields.size() - 2] + uint64_t(72 - k) * (178ull << (k - 8));
        rejects([&] { check(pack(), 1); });
        require(check(pack(), 1, true), "packed stream rejected an allowed wide delta");
        for (auto& field : fields) field = (uint64_t{1} << width) - 1;
        require(check(pack(), 1), "first absolute field of a chunk was treated as a delta");
    }
}

void scoped_threads()
{
    auto const original = worker_detail::cpu_threads();
    {
        worker_detail::CpuLimit limit(1);
        require(worker_detail::cpu_threads() == 1, "worker CPU scope ignored configured bound");
        std::atomic<unsigned> observed{0};
        { WorkerReferenceThread child([&] { observed.store(worker_detail::cpu_threads()); }); }
        require(observed.load() == 1, "reference child thread did not inherit CPU scope");
        { worker_detail::CpuLimit nested(2); require(worker_detail::cpu_threads() == 1, "nested scope widened CPU allowance"); }
    }
    require(worker_detail::cpu_threads() == original, "worker CPU scope leaked into caller");
}

WorkerConfig config()
{
    WorkerConfig options; options.capacity.cpu_threads = 2; options.capacity.slots = 2;
    options.capacity.host_bytes = uint64_t(2) << 30; options.generation_threads = 1;
    options.available_resources = pool_test::fixed_resources(options.capacity);
    options.tls.max_frame_bytes = 4096;
    return options;
}
std::vector<uint64_t> unpack(Member const& member)
{
    std::vector<uint64_t> values; values.reserve(member.size()); auto const view = member.view();
    for (uint64_t chunk = 0; chunk < PlotGroupFile::getChunkCountForK(view.k()); ++chunk)
        for (auto value : view.region(chunk)) values.push_back(value);
    return values;
}
unsigned process_threads()
{
#ifdef _WIN32
    HANDLE snapshot = ::CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    require(snapshot != INVALID_HANDLE_VALUE, "cannot inspect worker CPU fanout");
    struct CloseSnapshot { HANDLE value; ~CloseSnapshot() { ::CloseHandle(value); } } cleanup{snapshot};
    THREADENTRY32 entry{}; entry.dwSize = sizeof(entry); unsigned count = 0;
    for (BOOL found = ::Thread32First(snapshot, &entry); found; found = ::Thread32Next(snapshot, &entry))
        if (entry.th32OwnerProcessID == ::GetCurrentProcessId()) ++count;
    return count;
#else
    struct CloseDirectory { void operator()(DIR* value) const { if (value) ::closedir(value); } };
    std::unique_ptr<DIR, CloseDirectory> directory(::opendir("/proc/self/task"));
    require(bool(directory), "cannot inspect worker CPU fanout"); unsigned count = 0;
    while (auto entry = ::readdir(directory.get())) if (entry->d_name[0] != '.') ++count;
    return count;
#endif
}
void generation()
{
    auto options = config(); WorkerService service(options);
    std::array<uint8_t, 32> id{}; std::iota(id.begin(), id.end(), uint8_t(0));
    worker_detail::CpuLimit limit(1);
    auto expected = worker_original_reference(18, 2, id);
    auto collect = [&](WorkerService& source)
    {
        std::unique_ptr<CompactMemberReceiver> receiver;
        source.generate_local(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t count)
        {
            if (!receiver) receiver = std::make_unique<CompactMemberReceiver>(18, size_t(count));
            require(tile.words.size_bytes() <= options.tls.max_frame_bytes, "worker tile exceeded transport window");
            receiver->append(tile);
        });
        require(bool(receiver), "worker delivered no compact output"); return unpack(receiver->finish());
    };
    // The original reference has already instantiated its inline templates in
    // this executable. Observe the isolated worker while both remain linked.
    std::atomic<bool> sampling{true}, ready{false}, measure{false}; std::atomic<unsigned> peak{0};
    std::thread sampler([&]
    {
        ready.store(true);
        while (!measure.load()) std::this_thread::yield();
        while (sampling.load())
        {
            auto const count = process_threads(); auto previous = peak.load();
            while (previous < count && !peak.compare_exchange_weak(previous, count)) {}
            std::this_thread::yield();
        }
    });
    while (!ready.load()) std::this_thread::yield(); auto const baseline = process_threads();
    peak.store(baseline); measure.store(true);
    std::vector<uint64_t> actual;
    try { actual = collect(service); }
    catch (...) { sampling.store(false); sampler.join(); throw; }
    sampling.store(false); sampler.join();
    require(actual == expected, "worker CPU compact stream differs from original reference TU");
    require(peak.load() <= baseline + 1, "linked original reference defeated worker CPU fanout limit");
    rejects([&] { service.generate_local(18, 2, id, [](auto const&, uint64_t) { throw std::runtime_error("owner stopped reading"); }); });
    size_t tiles = 0;
    rejects([&] { service.generate_local(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t)
    {
        if (!tile.words.empty() && ++tiles == 4) throw std::runtime_error("receiver disconnected mid-member");
    }); });
    require(tiles == 4, "worker did not stop at the failed output window");
    require(collect(service) == expected, "worker could not be reused after a failed consumer");
    {
        auto tab = options;
        tab.max_k = 22;
        tab.max_batch_members = tab.capacity.cpu_threads = tab.capacity.slots = 1;
        tab.available_resources = pool_test::fixed_resources(tab.capacity);
        unsigned calls = 0;
        tab.fragment_producer = [&](auto k, auto strength, auto const& plot, auto const&, auto const& send)
        {
            ++calls;
            require(k == 18 && strength == 2 && plot == id, "streaming producer received the wrong assignment");
            send(uint32_t(expected.size()), std::span(expected).first(7));
            send(uint32_t(expected.size()), std::span(expected).subspan(7));
        };
        WorkerService browser(tab);
        require(!browser.local_generation_offer(24, 2, 1).demand.slots, "worker offered a declined plot size");
        rejects([&] { browser.generate_local(24, 2, id, [](auto const&, uint64_t) {}); });
        require(collect(browser) == expected && calls == 1, "streamed CPU result differs from the reference");
    }
    Member interrupted{std::vector<uint64_t>(expected)};
    interrupted.compact(18);
    rejects([&] { std::move(interrupted).drain_packed(1, [](auto const& tile, uint64_t)
        { if (!tile.words.empty()) throw std::runtime_error("receiver stopped"); }); });
    require(interrupted.empty() && !interrupted.storage_bytes(), "a failed transfer left a partially consumed member");
    uint64_t next_chunk = 0;
    ChunkCodec codec(18, uint64_t(1) << 20);
    std::array<std::array<uint8_t, 32>, 2> ids{id, id};
    size_t first = 0;
    auto check_contribution = [&](uint64_t ordinal, std::span<uint8_t const> bytes, uint16_t members)
    {
        require(ordinal == next_chunk++ && members == ids.size(), "worker contribution order or batch membership changed");
        size_t last = first;
        uint64_t const end = (ordinal + 1) << (18 + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
        while (last < expected.size() && expected[last] < end) ++last;
        std::span<uint64_t const> region(expected.data() + first, last - first);
        std::array<std::span<uint64_t const>, 2> regions{region, region};
        auto const canonical = codec.encode(ordinal, {}, 0, regions);
        require(std::ranges::equal(bytes, canonical), "worker coencoded contribution differs from canonical codec");
        first = last;
    };
    service.contributions_local(18, 2, ids, check_contribution);
    require(next_chunk == PlotGroupFile::getChunkCountForK(18) && first == expected.size(), "serial contribution stream was truncated");
    next_chunk = first = 0;
    auto parallel_options = options; parallel_options.generation_threads = 2;
    std::atomic<unsigned> codec_cpus{2};
    parallel_options.available_resources = [&, capacity = options.capacity](uint32_t)
    { auto current = capacity; current.cpu_threads = codec_cpus.load(); return current; };
    WorkerService parallel(parallel_options);
    WorkerCancellation deadline; deadline.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    parallel.contributions_local(18, 2, ids, [&](auto ordinal, auto bytes, auto members)
    {
        if (!ordinal) codec_cpus.store(1);
        check_contribution(ordinal, bytes, members);
    }, deadline);
    require(next_chunk == PlotGroupFile::getChunkCountForK(18) && first == expected.size(), "worker contribution stream was truncated");
    uint64_t maximum_chunk = 0, chunk_count = 0, previous_chunk = UINT64_MAX;
    for (auto value : expected)
    {
        auto const chunk = value >> (18 + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
        if (chunk != previous_chunk) { maximum_chunk = std::max(maximum_chunk, chunk_count); chunk_count = 0; previous_chunk = chunk; }
        ++chunk_count;
    }
    maximum_chunk = std::max(maximum_chunk, chunk_count);
    auto bounded = options;
    bounded.max_task_bytes = std::max<uint64_t>(bounded.tls.max_frame_bytes, ChunkCodec::estimate_work(18, 0, maximum_chunk));
    WorkerService scratch_limited(bounded);
    bool emitted = false, scratch_rejected = false;
    try { scratch_limited.contributions_local(18, 2, ids, [&](auto, auto, auto) { emitted = true; }); }
    catch (pool::UnsupportedResources const&) { scratch_rejected = true; }
    require(scratch_rejected && !emitted, "over-limit contribution scratch emitted partial output before rejection");
    next_chunk = 0;
    scratch_limited.contributions_local(18, 2, {&id, 1}, [&](uint64_t ordinal, auto bytes, uint16_t members)
    { require(ordinal == next_chunk++ && members == 1 && !bytes.empty(), "split contribution did not fit its admitted scratch"); });
    require(next_chunk == PlotGroupFile::getChunkCountForK(18), "valid split contribution was truncated after scratch rejection");
    std::atomic<bool> stopped{true};
    rejects([&] { service.generate_local(18, 2, id, [](auto const&, uint64_t) {}, {&stopped}); });
    auto too_small = options; too_small.capacity.host_bytes = uint64_t(64) << 20;
    WorkerService rejected(too_small);
    rejects([&] { rejected.generate_local(18, 2, id, [](auto const&, uint64_t) {}); });
    service.stop(); rejects([&] { service.generate_local(18, 2, id, [](auto const&, uint64_t) {}); });
}

struct RunningBroker
{
    pool::BrokerServer server;
    std::atomic<bool> stop{false};
    std::thread thread;
    explicit RunningBroker(pool::BrokerOptions options)
        : server(std::move(options)), thread([this] { server.serve(stop); }) {}
    ~RunningBroker() { stop.store(true); thread.join(); }
};

void multiple_brokers(char const* ca, char const* cert, char const* key)
{
    pool::TlsOptions tls{ca, cert, key, 10000, 65536};
    for (auto const [listen, simultaneous] : {std::pair{"::", false}, std::pair{"::", true}, std::pair{"0.0.0.0", false}})
    {
        pool::BrokerOptions options; options.listen = {listen, 0}; options.tls = tls;
        RunningBroker home(options), later(options);
        pool::Endpoint primary{"127.0.0.1", home.server.endpoint().port, "localhost"};
        // A wildcard listener falls back to IPv4 when the host disables IPv6.
        // The numeric TLS name exercises a second route on those listeners.
        auto alternate = primary;
        if (home.server.endpoint().host == "::") alternate.host = "::1";
        else alternate.server_name.clear();
        pool::Endpoint addition{"127.0.0.1", later.server.endpoint().port, "localhost"};
        auto offered = config(); offered.broker = primary; offered.listen = {listen, 0}; offered.tls = tls; offered.max_brokers = 2;
        offered.host_label = "android-test";
        std::atomic<unsigned> browse{0};
        offered.discover_brokers = [&]
        {
            auto const round = ++browse;
            if (round == 1 && !simultaneous) return std::vector<pool::Endpoint>{};
            if (round <= 2) return std::vector<pool::Endpoint>{alternate};
            return std::vector<pool::Endpoint>{alternate, addition};
        };
        WorkerService worker(offered); worker.start();
        pool::BrokerClient original(primary, tls), alias(alternate, tls), peer(addition, tls);
        auto const record = original.status().worker_records.at(0);
        require(record.hardware.host == offered.host_label, "embedded worker lost its host label");
        auto const advertised = record.endpoint;
        require((advertised.host == primary.host || (simultaneous && advertised.host == alternate.host)) &&
            alias.status().worker_records.at(0).endpoint == advertised,
            "broker fixture did not establish its primary worker route");
        auto const until = Clock::now() + std::chrono::seconds(3);
        while ((browse.load() < 4 || worker.status().healthy_brokers != 2 || !peer.status().workers) && Clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        auto const status = worker.status();
        require(peer.status().workers == 1 && status.known_brokers == 2 && status.healthy_brokers == 2 &&
            original.status().worker_records.at(0).endpoint == advertised,
            "a second address for the first broker displaced its working route or deferred a distinct broker");
    }
    pool::BrokerOptions broker_options; broker_options.listen = {"127.0.0.1", 0}; broker_options.tls = tls;
    RunningBroker first(broker_options), second(broker_options);
    auto options = config(); options.broker = first.server.endpoint();
    auto other = second.server.endpoint(); other.server_name = "localhost";
    options.brokers = {other}; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    auto first_alias = options.broker; first_alias.server_name = "localhost";
    auto second_alias = other; second_alias.server_name.clear();
    options.brokers.push_back(first_alias); options.brokers.push_back(second_alias);
    options.broker_refresh_parallelism = 1;
    options.capacity.cpu_threads = options.capacity.slots = 1;
    WorkerService service(options); service.start();
    auto const registration_deadline = Clock::now() + std::chrono::seconds(3);
    while ((service.status().known_brokers != 2 || service.status().healthy_brokers != 2) && Clock::now() < registration_deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    require(service.status().known_brokers == 2 && service.status().healthy_brokers == 2,
        "alternate routes consumed independent broker registry entries");
    WorkerClientConfig client; client.broker = options.broker; client.tls = tls;
    client.owner_id = "shared-worker"; client.local_service = &service; client.task_timeout_ms = 10000;
    WorkerClient a(client); client.broker = other; WorkerClient b(client);
    std::array<uint8_t, 32> id{}; id.fill(0x47);
    worker_detail::CpuLimit limit(1);
    auto expected = worker_original_reference(18, 2, id);
    auto collect = [&](WorkerClient& owner, std::function<void()> hold = {})
    {
        std::unique_ptr<CompactMemberReceiver> receiver;
        owner.generate(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t total)
        {
            if (!receiver)
            {
                receiver = std::make_unique<CompactMemberReceiver>(18, size_t(total));
                if (hold) hold();
            }
            receiver->append(tile);
        });
        return unpack(receiver->finish());
    };
    std::promise<void> entered, release;
    auto ready = entered.get_future(), finish = release.get_future();
    auto held = std::async(std::launch::async, [&]
    { return collect(a, [&] { entered.set_value(); finish.wait(); }); });
    bool const started = ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    if (!started) { release.set_value(); held.get(); throw std::runtime_error("first broker made no progress"); }
    auto queued = std::async(std::launch::async, [&] { return collect(b); });
    bool const bounded = queued.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
    WorkerGenerationCapacity busy;
    auto const until = Clock::now() + std::chrono::seconds(3);
    do
    {
        busy = a.generation_capacity(18, 2);
        if (busy.availability.admission && !busy.availability.admission->available_slots) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (Clock::now() < until);
    release.set_value();
    auto const first_result = held.get();
    auto const idle = a.generation_capacity(18, 2);
    require(busy.slots == 1 && busy.availability.admission && !busy.availability.admission->available_slots &&
        !busy.availability.admission->other_owner_tasks && idle.availability.admission && idle.availability.admission->available_slots == 1,
        "completed packed receipt retained the owner's occupied slot");
    require(first_result == expected && queued.get() == expected, "independent brokers changed worker output");
    require(bounded, "independent brokers exceeded the worker's one shared task slot");

    client.local_service = nullptr; WorkerClient remote(client);
    auto local = std::async(std::launch::async, [&] { return collect(a); });
    auto network = std::async(std::launch::async, [&] { return collect(remote); });
    require(local.get() == expected && network.get() == expected, "local and remote multi-broker admissions disagreed");
}

void registration_status(pool::TlsOptions const& tls, pool::TlsOptions const& reader)
{
    pool::BrokerOptions settings; settings.listen = {"127.0.0.1", 0}; settings.tls = tls;
    RunningBroker ready(settings), occupied(settings);
    pool::BrokerClient previous(occupied.server.endpoint(), tls);
    pool::WorkerOffer older; older.instance = "previous"; older.compatibility = worker_compatibility();
    older.endpoint = occupied.server.endpoint(); older.capacity = {1, 1, 4096, 0};
    older.capabilities = pool::capability(pool::Kind::GenerateCpu);
    previous.register_worker(older);
    auto options = config(); options.listen = {"127.0.0.1", 0}; options.tls = tls;
    options.broker = ready.server.endpoint(); options.brokers = {occupied.server.endpoint()};
    WorkerService service(options); service.start();
    auto observed = WorkerService::remote_status(service.endpoint(), reader);
    require(observed.healthy_brokers == 1 && observed.known_brokers == 2 && observed.registration_conflict &&
        observed.admission == pool::WorkerAdmission::Accepting, "partial registration conflict was hidden from an authenticated reader");
    service.control(WorkerControl::Pause);
    observed = WorkerService::remote_status(service.endpoint(), reader);
    require(observed.registration_conflict && observed.hold == WorkerHold::Operator,
        "registration detail lost the concurrent operator hold");
    previous.unregister_worker(older.instance);
    auto const until = Clock::now() + std::chrono::seconds(5);
    while (service.status().healthy_brokers != 2 && Clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    observed = WorkerService::remote_status(service.endpoint(), reader);
    require(observed.healthy_brokers == 2 && !observed.registration_conflict && observed.hold == WorkerHold::Operator,
        "registration recovery retained the conflict or cleared the operator hold");
}

void live_controls(pool::TlsOptions tls, pool::TlsOptions const& other)
{
    tls.timeout_ms = 3000;
    pool::BrokerOptions broker_options; broker_options.listen = {"127.0.0.1", 0}; broker_options.tls = tls;
    std::optional<pool::PoolIdentity> enrollment;
    if (!tls.membership_directory.empty())
    {
        enrollment = pool::load_pool(std::filesystem::path(reinterpret_cast<char8_t const*>(tls.membership_directory.c_str())));
        broker_options.listen.server_name = enrollment->server_name;
    }
    RunningBroker broker(broker_options);
    auto options = config(); options.broker = broker.server.endpoint(); options.listen = {"127.0.0.1", 0}; options.tls = tls;
    if (enrollment) options.listen.server_name = options.server_name = enrollment->server_name;
    options.capacity.cpu_threads = options.capacity.slots = 1;
    pool_test::Directory farm;
    options.local_harvester = farm.path;
    WorkerService service(options); service.start();
    std::filesystem::create_directory(farm.path / "config");
    std::string log_name = "worker.log";
    auto select_log = [&]
    {
        std::ofstream(farm.path / "config/config.yaml") << "self_hostname: localhost\nlogging: &logging\n  log_stdout: False\n"
            "  log_filename: " << log_name << "\nharvester:\n  num_threads: 1\n  plot_directories: []\n  logging: *logging\n";
        std::ofstream(farm.path / log_name).close();
    };
    select_log();
    auto endpoint = service.endpoint();
    require(WorkerService::remote_status(endpoint, other).admission == pool::WorkerAdmission::Accepting,
        "authenticated member could not read worker status");
    rejects([&] { WorkerService::remote_control(endpoint, other, WorkerControl::Pause); });
    pool::Writer payload(tls.max_frame_bytes); payload.u32(1); payload.u64(0); payload.u16(0); payload.bytes({});
    payload.u16(0); payload.u16(1); payload.u32(3); payload.u64(1); payload.u64(2); payload.u64(3);
    pool::BrokerClient owner(options.broker, tls); auto session = owner.open_owner("control-inflight-codec");
    require(!service.status().farming_pressure, "worker guessed pressure before its first local lookup");
    auto append_lookup = [&](std::string_view seconds, unsigned count)
    {
        auto const epoch = std::time(nullptr); auto const local = *std::localtime(&epoch);
        std::ofstream log(farm.path / log_name, std::ios::app);
        while (count--) log << std::put_time(&local, "%Y-%m-%dT%H:%M:%S")
            << ".000 chia.harvester.harvester: INFO     1 plots were eligible for farming challenge. Time: "
            << seconds << " s. Total 10 plots\n";
    };
    auto await_offer = [&](bool pressured, bool append = false)
    {
        auto const expected = pressured ? pool::WorkerAdmission::Paused : pool::WorkerAdmission::Accepting;
        auto const until = Clock::now() + std::chrono::seconds(5);
        while (Clock::now() < until)
        {
            if (append) append_lookup(pressured ? "6.000" : "0.100", 1);
            auto status = service.status(); auto page = owner.status();
            if (status.farming_pressure == pressured && status.admission == expected && !page.worker_records.empty() &&
                page.worker_records.front().admission == expected) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        throw std::runtime_error("worker failed to update its own broker offer from current harvester lookups");
    };
    await_offer(true, true);
    require(WorkerService::remote_status(endpoint, other).hold == WorkerHold::Farming,
        "authenticated status missed the worker's temporary farming hold");
    rejects([&] { service.generate_local(18, 2, {}, [](auto const&, auto) {}); });
    if (enrollment) require(pool::load_worker_intent(*enrollment) == pool::WorkerIntent::Active,
        "live farming observations overwrote saved worker intent");
    log_name = "replacement.log"; select_log();
    await_offer(false, true);
    append_lookup("6.000", 16); await_offer(true);
    append_lookup("0.100", 128); await_offer(false);
    pool::Task task; task.task_id = pool::random_token(); task.compatibility = worker_compatibility(pool::Kind::Pack); task.kind = pool::Kind::Pack;
    task.k = 18; task.strength = 2; task.work_units = payload.data().size(); task.chunk_count = 1; task.max_output_bytes = 4096;
    task.resources = {1, 1, add(multiply(payload.data().size(), 20), ChunkCodec::estimate_work(18, 0, 0)), 0};
    auto lease = owner.acquire(session, task); require(bool(lease), "control fixture did not acquire codec work");
    auto channel = pool::Channel::connect(lease->endpoint, tls, lease->worker_identity);
    pool::Writer request(tls.max_frame_bytes); pool::write_lease(request, *lease); request.u32(10000);
    request.u8(uint8_t(Operation::Encode)); request.u8(18); request.u8(2); request.u64(payload.data().size()); request.u64(4096);
    channel.send(pool::Message::Work, request.data());
    auto until = Clock::now() + std::chrono::seconds(3); WorkerStatus busy;
    do { busy = WorkerService::remote_status(endpoint, tls); if (busy.accepted_tasks == 1 && busy.active.slots == 1) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10)); } while (Clock::now() < until);
    require(busy.accepted_tasks == 1 && busy.active.slots == 1 && busy.active.host_bytes,
        "live worker status blocked behind its occupied execution slot");
    require(service.progress().active_chunks() == task.chunk_count, "worker omitted its accepted codec input window");
    auto paused = WorkerService::remote_control(endpoint, tls, WorkerControl::Pause);
    require(paused.durable_control == enrollment.has_value() && paused.compatibility == worker_compatibility() &&
        paused.codec_compatibility == worker_compatibility(pool::Kind::Pack) && paused.producer_build == worker_producer_build(),
        "authenticated status omitted contract, producer or control ownership");
    if (enrollment) require(pool::load_worker_intent(*enrollment) == pool::WorkerIntent::Paused, "pause was acknowledged before saving intent");
    require(paused.admission == pool::WorkerAdmission::Paused && paused.accepted_tasks == 1 && paused.active.host_bytes == busy.active.host_bytes,
        "pause discarded accepted work or released its memory accounting");
    require(WorkerService::remote_status(endpoint, other).hold == WorkerHold::Operator,
        "authenticated status did not distinguish operator pause from a farming hold");
    std::array<uint8_t, 32> id{};
    rejects([&] { service.generate_local(18, 2, id, [](auto const&, auto) {}); });
    auto draining = WorkerService::remote_control(endpoint, tls, WorkerControl::Drain);
    if (enrollment) require(pool::load_worker_intent(*enrollment) == pool::WorkerIntent::Draining, "drain was acknowledged before saving intent");
    require(draining.admission == pool::WorkerAdmission::Draining && draining.accepted_tasks == 1,
        "drain failed to retain the accepted codec request");
    std::future<void> leaving;
    if (!enrollment)
    {
        service.control(WorkerControl::Resume);
        leaving = std::async(std::launch::async, [&] { service.drain_and_stop(); });
        until = Clock::now() + std::chrono::seconds(3);
        while (Clock::now() < until && service.status().admission != pool::WorkerAdmission::Draining)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        require(service.status().admission == pool::WorkerAdmission::Draining &&
            leaving.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready, "leaving worker dropped its accepted request");
        rejects([&] { WorkerService::remote_control(endpoint, tls, WorkerControl::Resume); });
    }
    channel.send(pool::Message::Data, payload.data()); bool ended = false; uint64_t output_bytes = 0;
    while (!ended)
    {
        auto frame = channel.receive(); require(frame.type != pool::Message::Error, "drain interrupted accepted work");
        if (frame.type == pool::Message::Result || frame.type == pool::Message::Data) output_bytes += frame.payload.size();
        ended = frame.type == pool::Message::End;
    }
    if (leaving.valid())
    {
        leaving.get();
        require(owner.status().worker_records.empty(), "departed worker kept its broker registration");
        owner.delivered(*lease, {1, payload.data().size(), output_bytes});
        return;
    }
    until = Clock::now() + std::chrono::seconds(3);
    do { busy = WorkerService::remote_status(endpoint, tls); if (busy.admission == pool::WorkerAdmission::Drained) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10)); } while (Clock::now() < until);
    require(busy.admission == pool::WorkerAdmission::Drained && !busy.accepted_tasks && !busy.active.slots && !busy.active.host_bytes,
        "drained worker retained task resources or accepted state");
    require(!service.progress().active_chunks(), "drained worker reported active codec chunks");
    require(WorkerService::remote_control(endpoint, tls, WorkerControl::Resume).admission == pool::WorkerAdmission::Accepting,
        "resume did not reopen worker admission");
    if (enrollment)
    {
        require(pool::load_worker_intent(*enrollment) == pool::WorkerIntent::Active, "resume did not persist accepting intent");
        service.control(WorkerControl::Pause); service.stop();
        WorkerService restarted(options);
        require(restarted.status().admission == pool::WorkerAdmission::Paused, "automatic local executor ignored saved pause before starting");
        rejects([&] { restarted.generate_local(18, 2, id, [](auto const&, auto) {}); });
        restarted.start();
        auto restored = WorkerService::remote_status(restarted.endpoint(), tls);
        require(restored.admission == pool::WorkerAdmission::Paused && !restored.accepted_tasks && !restored.active.slots,
            "restarted service reopened paused admission or restored dead tasks");
        auto page = owner.status();
        require(page.worker_records.size() == 1 && page.worker_records.front().admission == pool::WorkerAdmission::Paused,
            "restarted service advertised accepting capacity before restoring pause");
        auto const control = enrollment->directory / "worker-control", saved = enrollment->directory / "held-control";
        std::filesystem::rename(control, saved); std::filesystem::create_directory(control);
        rejects([&] { (void)WorkerService::remote_control(restarted.endpoint(), tls, WorkerControl::Resume); });
        require(restarted.status().admission == pool::WorkerAdmission::Paused,
            "failed durable save reopened admission");
        std::filesystem::remove(control); std::filesystem::rename(saved, control);
        require(restarted.control(WorkerControl::Drain).admission == pool::WorkerAdmission::Drained, "idle drain failed");
        restarted.stop();
        WorkerService drained(options);
        require(drained.status().admission == pool::WorkerAdmission::Drained && !drained.status().accepted_tasks,
            "restart lost drain intent or invented surviving accepted work");
        rejects([&] { drained.generate_local(18, 2, id, [](auto const&, auto) {}); });
        drained.control(WorkerControl::Resume); drained.stop();
        WorkerService accepting(options);
        require(accepting.status().admission == pool::WorkerAdmission::Accepting, "restart lost explicit resume intent");
    }
}

void broker_authority(pool::TlsOptions tls, pool::TlsOptions const& other)
{
    tls.timeout_ms = 3000;
    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    RunningBroker real(options);
    pool::BrokerClient probe(real.server.endpoint(), other);
    pool::WorkerOffer offered; offered.instance = "authority-probe"; offered.compatibility = worker_compatibility();
    offered.codec_compatibility = worker_compatibility(pool::Kind::Pack);
    offered.endpoint = {"127.0.0.1", 9999}; offered.capacity = {1, 1, uint64_t(1) << 20, 0};
    offered.capabilities = pool::capability(pool::Kind::Pack);
    auto const epoch = probe.register_worker(offered); probe.unregister_worker(offered.instance);
    // A different authenticated pool member deliberately asserts the real
    // broker's epoch. An epoch is a fence, not an authenticated identity.
    struct Impersonator
    {
        pool::Listener listener;
        std::atomic<bool> stop{false};
        std::atomic<unsigned> begin_requests{0};
        std::mutex mutex;
        pool::Lease forged;
        std::vector<std::thread> handlers;
        std::thread thread;
        Impersonator(pool::TlsOptions const& tls, std::string epoch)
            : listener({"127.0.0.1", 0}, tls), thread([this, epoch]
        {
            while (!stop.load()) try
            {
                auto channel = listener.accept(50); if (!channel) continue;
                require(handlers.size() < 4, "impersonator connection fixture exceeded its bound");
                handlers.emplace_back([this, epoch, channel = std::move(channel)]() mutable
                {
                    while (!stop.load()) try
                    {
                        auto frame = channel.receive(); pool::Reader request(frame.payload);
                        require(frame.type == pool::Message::Control && request.u32() == pool::protocol_version, "invalid impersonator request");
                        auto const operation = request.u8(); pool::Writer response(65536);
                        if (operation == 5) response.string(epoch); // worker registration
                        else if (operation == 12) response.u8(1); // heartbeat
                        else if (operation == 6) { ++begin_requests; response.u8(0); }
                        else if (operation == 1)
                        { auto const owner = request.string(256); response.string(owner); response.string("forged-session"); response.string(epoch); response.u64(1); }
                        else if (operation == 2)
                        { std::lock_guard lock(mutex); response.u8(1); pool::write_lease(response, forged); }
                        channel.send(pool::Message::Reply, response.data());
                    }
                    catch (...) { break; }
                });
            }
            catch (...) { if (stop.load()) break; }
        }) {}
        ~Impersonator() { stop.store(true); thread.join(); for (auto& handler : handlers) handler.join(); }
    } impostor(other, epoch);
    auto worker = config(); worker.broker = real.server.endpoint(); worker.brokers = {impostor.listener.endpoint()};
    worker.listen = {"127.0.0.1", 0}; worker.tls = tls; worker.capacity.cpu_threads = worker.capacity.slots = 1;
    WorkerService service(worker); service.start();
    require(service.status().known_brokers == 2 && service.status().healthy_brokers == 2,
        "distinct authenticated broker identities were merged by an asserted epoch");
    WorkerClientConfig owner; owner.broker = worker.broker; owner.tls = tls; owner.owner_id = "bound-authority"; owner.local_service = &service;
    WorkerClient client(owner); std::array<uint8_t, 32> id{}; id.fill(0x62);
    std::unique_ptr<CompactMemberReceiver> receiver;
    client.generate(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t total)
    { if (!receiver) receiver = std::make_unique<CompactMemberReceiver>(18, size_t(total)); receiver->append(tile); });
    require(receiver && unpack(receiver->finish()) == worker_original_reference(18, 2, id) && !impostor.begin_requests.load(),
        "lease authority routed real work to a different authenticated broker");
    pool::Task task; task.task_id = "forged-authority"; task.compatibility = worker_compatibility(); task.resources = {1, 1, 1024, 0};
    {
        std::lock_guard lock(impostor.mutex); impostor.forged.task = task; impostor.forged.epoch = epoch;
        impostor.forged.token = pool::random_token(); impostor.forged.broker_identity = pool::certificate_identity(tls.cert_file);
        impostor.forged.worker_identity = impostor.forged.owner_identity = pool::certificate_identity(tls.cert_file);
        impostor.forged.worker_instance = service.status().instance; impostor.forged.endpoint = service.endpoint(); impostor.forged.ttl_ms = 10000;
    }
    pool::BrokerClient liar(impostor.listener.endpoint(), tls); auto session = liar.open_owner("forged-authority-owner");
    bool bound = false;
    try { (void)liar.acquire(session, task); }
    catch (std::runtime_error const& error) { bound = std::string_view(error.what()).find("lease authority differs") != std::string_view::npos; }
    require(bound, "broker client accepted a lease authority asserted by a different TLS peer");
}

void broker_rotation(pool::TlsOptions tls)
{
    tls.timeout_ms = 3000;
    pool::BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = tls;
    options.lease_ms = 10000;
    std::optional<RunningBroker> first(std::in_place, options);
    RunningBroker second(options), third(options);
    auto const initial = first->server.endpoint(), next = second.server.endpoint(), later = third.server.endpoint();
    pool_test::Directory foreign_directory;
    auto foreign_ca = pool_test::issue(foreign_directory.path, "foreign-ca");
    auto foreign_host = pool_test::issue(foreign_directory.path, "foreign-host", &foreign_ca);
    auto foreign_options = options; foreign_options.tls = pool_test::tls(foreign_ca, foreign_host);
    RunningBroker foreign(foreign_options);
    std::atomic<bool> include_later{false};
    std::optional<pool::Endpoint> wrong_role;
    std::mutex routes_mutex;
    auto worker = config(); worker.tls = tls; worker.listen = {"127.0.0.1", 0}; worker.max_brokers = 1;
    worker.broker = initial; worker.broker_rotation_ms = 250;
    worker.discover_brokers = [&]
    {
        std::lock_guard lock(routes_mutex);
        std::vector addresses{next};
        if (wrong_role) { addresses.push_back(*wrong_role); addresses.push_back(foreign.server.endpoint()); }
        if (include_later.load()) addresses.push_back(later);
        return addresses;
    };
    WorkerService service(worker); service.start();
    pool::BrokerClient a(initial, tls), b(next, tls), c(later, tls);
    auto session = a.open_owner("pinned-rotation-grant");
    pool::Task task; task.task_id = "pinned-rotation-task"; task.compatibility = worker_compatibility(); task.resources = {1, 1, 1024, 0};
    auto lease = a.acquire(session, task); require(bool(lease), "initial bounded authority was not registered");
    // Leave the grant unbegun: no local task/client copy can pin it. Only the
    // broker's atomic reservation check can preserve this admitted work.
    std::this_thread::sleep_for(std::chrono::milliseconds(1150));
    require(a.status().workers == 1 && b.status().workers == 0 && service.status().broker_saturated,
        "overflow rotation revoked an unused granted lease");
    a.cancel(session, task.task_id, task.attempt);
    auto until = Clock::now() + std::chrono::seconds(3); bool reached = false;
    do
    {
        reached = b.status().workers == 1;
        auto const status = service.status();
        require(status.known_brokers <= worker.max_brokers && status.broker_transport_bytes == broker_registration_bytes(),
            "overflow rotation exceeded its charged control transport budget");
        if (reached) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (Clock::now() < until);
    require(reached, "healthy admitted authorities permanently starved discovered overflow");
    first.reset();
    { std::lock_guard lock(routes_mutex); wrong_role = service.endpoint(); }
    // Keep an idle registration across a dead configured route, a real worker
    // listener in the same trust domain and a live broker with a different CA.
    until = Clock::now() + std::chrono::seconds(2);
    do
    {
        require(b.status().workers == 1 && service.status().healthy_brokers == 1,
            "an unavailable or unauthenticated alternate displaced the worker's only live broker");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    } while (Clock::now() < until);
    include_later.store(true);
    until = Clock::now() + std::chrono::seconds(4);
    while (!c.status().workers && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(c.status().workers == 1 && service.status().known_brokers == 1,
        "an unavailable saved route starved an authenticated overflow broker");
}

void refresh_fairness()
{
    struct Route { bool healthy, retired = false; unsigned probes = 0; };
    std::vector<std::shared_ptr<Route>> routes;
    for (unsigned i = 0; i < 16; ++i) routes.push_back(std::make_shared<Route>(Route{i >= 8}));
    size_t healthy = 0, all = 0;
    for (unsigned i = 0; i < 4; ++i)
    {
        auto batch = refresh_routes(routes, 8, healthy, all);
        require(batch.size() == 8 && std::count_if(batch.begin(), batch.end(), [](auto const& route)
            { return route->healthy; }) >= 4, "refresh lost its healthy broker share");
        for (auto const& route : batch) ++route->probes;
    }
    require(std::all_of(routes.begin(), routes.end(), [](auto const& route) { return route->probes; }),
        "refresh skipped failed routes in a stable broker roster");
    routes[3]->retired = true;
    routes[4]->healthy = true;
    for (auto const& route : routes) route->probes = 0;
    for (size_t i = 0; i < routes.size(); ++i)
        for (auto const& route : refresh_routes(routes, 1, healthy, all)) ++route->probes;
    for (auto const& route : routes) require(bool(route->probes) != route->retired, "single-probe rotation skipped a route or contacted a retired broker");
}
void many_brokers(pool::TlsOptions tls)
{
    tls.timeout_ms = 3000;
    pool::BrokerOptions broker_options; broker_options.listen = {"127.0.0.1", 0}; broker_options.tls = tls;
    broker_options.worker_ms = 10000; broker_options.lease_ms = 10000;
    std::vector<std::unique_ptr<RunningBroker>> authorities;
    std::vector<pool::Endpoint> addresses;
    pool::Listener stalled({"127.0.0.1", 0}, tls);
    for (unsigned index = 0; index < 4; ++index)
    { auto route = stalled.endpoint(); route.server_name = "stalled-" + std::to_string(index); addresses.push_back(std::move(route)); }
    for (unsigned index = 0; index < 24; ++index)
    { auto broker = std::make_unique<RunningBroker>(broker_options); addresses.push_back(broker->server.endpoint()); authorities.push_back(std::move(broker)); }
    auto options = config(); options.listen = {"127.0.0.1", 0}; options.tls = tls;
    options.max_brokers = 32; options.broker_refresh_parallelism = 4; options.broker_refresh_ms = 100;
    options.discover_brokers = [addresses] { return addresses; };
    WorkerService service(options); service.start();
    auto until = Clock::now() + std::chrono::seconds(10);
    while (service.status().healthy_brokers != authorities.size() && Clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    auto status = service.status(); require(status.healthy_brokers == authorities.size() && status.known_brokers == addresses.size(),
        "failed discovered brokers starved authorities beyond the former broker limit");
    require(!WorkerService::remote_status(service.endpoint(), tls).registration_conflict,
        "an unavailable broker was reported as a duplicate worker registration");
    require(status.broker_transport_bytes == multiply(options.max_brokers, broker_registration_bytes()) &&
        !status.broker_saturated && !status.deferred_brokers, "worker did not reserve bounded broker transport capacity");
    std::vector<std::unique_ptr<WorkerClient>> owners;
    for (auto const& broker : authorities)
    {
        WorkerClientConfig client; client.broker = broker->server.endpoint(); client.tls = tls; client.local_service = &service;
        client.owner_id = "many-broker-owner"; client.task_timeout_ms = 10000; owners.push_back(std::make_unique<WorkerClient>(client));
    }
    std::array<uint8_t, 32> id{}; id.fill(0x35); worker_detail::CpuLimit limit(1);
    auto const expected = worker_original_reference(18, 2, id);
    std::promise<void> unblock; auto release = unblock.get_future().share();
    std::vector<std::future<std::vector<uint64_t>>> results;
    for (auto const& owner : owners) results.push_back(std::async(std::launch::async, [&, selected = owner.get()]
    {
        std::unique_ptr<CompactMemberReceiver> receiver;
        selected->generate(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t total)
        {
            if (!receiver) { receiver = std::make_unique<CompactMemberReceiver>(18, size_t(total)); release.wait(); }
            receiver->append(tile);
        });
        return unpack(receiver->finish());
    }));
    until = Clock::now() + std::chrono::seconds(5);
    do { status = service.status(); if (status.accepted_tasks == owners.size()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10)); } while (Clock::now() < until);
    bool const shared_gate = status.accepted_tasks == owners.size() && status.active.slots <= options.capacity.slots &&
        status.active.cpu_threads <= options.capacity.cpu_threads && status.active.host_bytes <= status.capacity.host_bytes;
    unblock.set_value();
    for (auto& result : results) require(result.get() == expected, "concurrent broker task changed reference output");
    require(shared_gate, "many independent brokers bypassed the worker's single global resource gate");
    // The configured transport ceiling remains a real admission budget.
    service.stop(); options.max_brokers = 8; WorkerService limited(options); limited.start();
    auto limited_status = limited.status(); require(limited_status.known_brokers == options.max_brokers && limited_status.broker_saturated &&
        limited_status.deferred_brokers, "discovered broker budget saturation was hidden");
}

void network(char const* ca, char const* cert, char const* key)
{
    auto const device_loss = std::make_exception_ptr(pool::TransientTransport("GPU recovering: device lost"));
    auto const send_failure = std::make_exception_ptr(WorkerDataSendFailed("closed data socket"));
    auto const withdrawn = std::make_exception_ptr(pool::LeaseWithdrawn("owner withdrew the lease"));
    auto const expired = std::make_exception_ptr(pool::StaleLease("lease expired"));
    require(task_failure(device_loss, withdrawn) == device_loss && task_failure(send_failure, expired) == send_failure &&
        task_failure(send_failure, withdrawn) == withdrawn, "withdrawal classification lost the cause of an actual failure");
    pool::TlsOptions tls{ca, cert, key, 10000, 65536};
    pool::BrokerOptions broker_options; broker_options.listen = {"127.0.0.1", 0}; broker_options.tls = tls;
    broker_options.lease_ms = 10000; broker_options.worker_ms = 10000;
    RunningBroker broker(broker_options);
    auto options = config(); options.broker = broker.server.endpoint(); options.listen = {"127.0.0.1", 0}; options.tls = tls;
    options.capacity.cpu_threads = 1;
    options.capacity.slots = 4;
    options.cpu_scheduler = std::make_shared<CodecScheduler>(4);
    WorkerService service(options); service.start();
    WorkerClientConfig client_options; client_options.broker = options.broker; client_options.tls = tls; client_options.owner_id = "worker-loopback";
    client_options.task_timeout_ms = 10000; client_options.cpu_scheduler = options.cpu_scheduler;
    client_options.contribution_read_ahead = true;
    WorkerClient client(client_options);
    std::array<uint8_t, 32> id{}; id.fill(0x71);
    worker_detail::CpuLimit limit(1);
    auto expected = worker_original_reference(18, 2, id);
    auto collect_from = [&](WorkerClient& source)
    {
        std::unique_ptr<CompactMemberReceiver> receiver;
        auto const caller = std::this_thread::get_id();
        source.generate(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t total)
        {
            require(caller == std::this_thread::get_id(), "packed delivery changed caller threads");
            if (!receiver) receiver = std::make_unique<CompactMemberReceiver>(18, size_t(total));
            receiver->append(tile);
        });
        return unpack(receiver->finish());
    };
    auto collect = [&] { return collect_from(client); };
    require(collect() == expected, "leased TLS worker compact stream differs from reference");
    for (bool overlap : {false, true})
    {
        auto serial = client_options; serial.owner_id += overlap ? "-one-cpu" : "-serial";
        serial.packed_receive_overlap = overlap;
        if (overlap) serial.cpu_scheduler = std::make_shared<CodecScheduler>(1);
        WorkerClient other(serial);
        require(collect_from(other) == expected, "serial packed receive changed member content");
    }
    unsigned interrupted_tiles = 0;
    try
    {
        client.generate(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t)
        { if (!tile.words.empty()) { ++interrupted_tiles; throw std::runtime_error("stop packed delivery"); } });
    }
    catch (std::runtime_error const& error)
    { require(std::string(error.what()) == "stop packed delivery", "packed receive lost the sink failure"); }
    require(interrupted_tiles == 1, "packed receive repeated an interrupted delivery");
    auto a = std::async(std::launch::async, collect), b = std::async(std::launch::async, collect);
    require(a.get() == expected && b.get() == expected, "concurrent owner tasks lost deterministic output");
    auto collect_local = [&]
    {
        std::unique_ptr<CompactMemberReceiver> receiver;
        service.generate_local(18, 2, id, [&](PackedFragmentTile const& tile, uint64_t total)
        { if (!receiver) receiver = std::make_unique<CompactMemberReceiver>(18, size_t(total)); receiver->append(tile); });
        return unpack(receiver->finish());
    };
    auto local_a = std::async(std::launch::async, collect_local);
    auto local_b = std::async(std::launch::async, collect_local);
    auto remote = std::async(std::launch::async, collect);
    require(local_a.get() == expected && local_b.get() == expected && remote.get() == expected,
        "embedded worker lost deterministic output with concurrent local and remote calls");

    // One persistent session carries a bounded window containing multiple
    // chunks, mixing encoded old/contributions with new raw regions.
    ChunkCodec codec(18, uint64_t(1) << 20);
    std::vector<std::vector<uint64_t>> raw(4);
    std::vector<std::vector<uint8_t>> old(4), canonical(4);
    std::vector<std::array<WorkerContribution, 1>> contributions(4);
    std::vector<std::array<std::span<uint64_t const>, 1>> added(4);
    std::vector<WorkerChunkInput> chunks; chunks.reserve(4);
    uint64_t const range = uint64_t(1) << (18 + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
    for (size_t i = 0; i < raw.size(); ++i)
    {
        for (uint64_t n = 0; n < 64; ++n) raw[i].push_back(uint64_t(i) * range + n * (range / 64) + 1);
        added[i][0] = raw[i]; auto bytes = codec.encode(i, {}, 0, added[i]); old[i].assign(bytes.begin(), bytes.end());
        contributions[i][0] = {old[i], 1};
        std::array<EncodedChunk, 2> pair{{{old[i], 1}, {old[i], 1}}};
        auto full = codec.join(i, pair, added[i]); canonical[i].assign(full.begin(), full.end());
        chunks.push_back({uint64_t(i), old[i], 1, contributions[i], added[i]});
    }
    auto sent_progress = [&]
    {
        auto const until = Clock::now() + std::chrono::seconds(10);
        while (service.status().accepted_tasks && Clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(!service.status().accepted_tasks, "worker did not finish its accepted requests");
        return service.progress();
    };
    auto const before_codec = sent_progress();
    auto const wire_bytes = client.stats().output_bytes;
    auto encoded = client.encode(18, chunks, uint64_t(1) << 20);
    require(encoded == canonical, "TLS multi-chunk codec window differs from local canonical bytes");
    auto const after_codec = sent_progress();
    require(after_codec.accepted_chunks - before_codec.accepted_chunks == chunks.size() &&
            after_codec.sent_chunks - before_codec.sent_chunks == chunks.size() && !after_codec.active_chunks() &&
            after_codec.sent_cpu_members == before_codec.sent_cpu_members &&
            after_codec.sent_bytes - before_codec.sent_bytes == client.stats().output_bytes - wire_bytes,
        "worker progress lost or misclassified a completed codec window");
    rejects([&] { (void)client.encode(18, chunks, 1); });
    require(client.encode(18, chunks, uint64_t(1) << 20) == canonical, "worker codec failed reuse after owner output-bound rejection");
    uint64_t next_chunk = 0; size_t first = 0;
    auto check_contribution = [&](uint64_t ordinal, std::span<uint8_t const> bytes, uint16_t members)
    {
        require(ordinal == next_chunk++ && members == 1, "TLS contribution order changed");
        size_t last = first; while (last < expected.size() && expected[last] < (ordinal + 1) * range) ++last;
        std::span<uint64_t const> values(expected.data() + first, last - first);
        require(std::ranges::equal(bytes, codec.encode(ordinal, {}, 0, {&values, 1})), "TLS initial contribution differs from local codec");
        first = last;
    };
    client.contributions(18, 2, {&id, 1}, check_contribution);
    require(next_chunk == PlotGroupFile::getChunkCountForK(18), "TLS contribution stream was truncated");
    bool declined = false;
    try
    {
        client.contributions(18, 2, {&id, 1}, check_contribution, {}, {},
            [](auto, auto, auto) { throw WorkerTaskDeclined(); });
    }
    catch (WorkerTaskDeclined const&) { declined = true; }
    require(declined, "read-ahead lost the contribution sink's decline");
    next_chunk = 0; first = 0; size_t largest_window = 0;
    auto const caller = std::this_thread::get_id();
    client.contributions(18, 2, {&id, 1}, check_contribution, {}, {},
        [&](uint64_t ordinal, std::span<std::span<uint8_t const> const> window, uint16_t members)
        {
            require(!window.empty() && window.size() <= contribution_window_chunks, "unbounded contribution window");
            require(caller == std::this_thread::get_id(), "read-ahead changed the contribution sink thread");
            largest_window = std::max(largest_window, window.size());
            for (auto const bytes : window) check_contribution(ordinal++, bytes, members);
        });
    require(next_chunk == PlotGroupFile::getChunkCountForK(18) && largest_window > 1,
        "TLS contribution windows were truncated or never coalesced");

    {
        auto const hint = client.generation_capacity(18, 2);
        require(hint.batch >= 2 && hint.slots == 1, "generation hint ignored the single available CPU");
        std::array ids{id, id}; ids[1][0] ^= 1;
        std::array reference{expected, worker_original_reference(18, 2, ids[1])};
        std::vector<std::unique_ptr<CompactMemberReceiver>> incoming;
        bool checked = client.generate_packed(18, 2, ids, [&](PackedFragmentTile const& tile, uint64_t total)
        {
            if (!tile.boundaries.empty()) incoming.push_back(std::make_unique<CompactMemberReceiver>(18, size_t(total), false));
            incoming.back()->append(tile);
        });
        require(incoming.size() == reference.size(), "packed lease lost a member");
        for (size_t i = 0; i < incoming.size(); ++i)
            require(unpack(incoming[i]->finish(checked)) == reference[i], "packed lease changed member order or content");
        auto const reference_digest = members_digest(18, Members(reference), nullptr, [] {});
        auto collect_fresh = [&](WorkerClient& source, bool ahead = true)
        {
            size_t ordinal = 0, largest_window = 0;
            uint64_t size = 0, peak = 0, budget = 0, largest = 0;
            std::array<size_t, 2> positions{};
            auto receive = [&](uint64_t chunk, std::span<uint8_t const> bytes, uint16_t count)
            {
                require(budget && chunk == ordinal++ && count == ids.size(), "fresh lease lost its manifest or chunk order");
                std::array<std::span<uint64_t const>, 2> row;
                for (size_t i = 0; i < reference.size(); ++i)
                {
                    auto const first = positions[i];
                    while (positions[i] < reference[i].size() && reference[i][positions[i]] < (chunk + 1) * range)
                        ++positions[i];
                    row[i] = std::span(reference[i]).subspan(first, positions[i] - first);
                }
                require(std::ranges::equal(bytes, codec.encode(chunk, {}, 0, row)),
                    "fresh lease changed the reference contribution bytes");
                size += bytes.size(); peak = std::max<uint64_t>(peak, bytes.size());
            };
            auto window = [&](uint64_t first, std::span<std::span<uint8_t const> const> batch, uint16_t count)
            {
                require(!batch.empty() && batch.size() <= fresh_group_window_chunks, "fresh group receive window exceeds admission");
                require(caller == std::this_thread::get_id(), "fresh read-ahead changed the contribution sink thread");
                // A shared scheduler must accept owner validation after the
                // worker releases its codec permits, including in-process.
                if (!largest_window) client_options.cpu_scheduler->submit([] {}).get();
                largest_window = std::max(largest_window, batch.size());
                for (auto bytes : batch) receive(first++, bytes, count);
            };
            source.contributions(18, 2, ids, receive, {}, {}, window,
                [&](uint64_t payload, uint64_t max_chunk, auto const& digest)
                {
                    require(!budget && digest == reference_digest, "fresh lease changed the recovery digest");
                    budget = payload; largest = max_chunk;
                }, false, true, {}, ahead);
            require(ordinal == PlotGroupFile::getChunkCountForK(18) && largest_window > 1 && size <= budget && peak <= largest,
                "fresh lease lost window batching, chunks or storage bounds");
            return std::array{budget, largest, size};
        };
        auto local_options = client_options; local_options.local_service = &service;
        local_options.owner_id += "-fresh-local";
        WorkerTaskObservation observation;
        local_options.observe = [&](auto const& value) { observation = value; };
        WorkerClient local(local_options);
        bool accepted = false, stopped = false;
        try
        {
            client.contributions(18, 2, ids, [](auto, auto, auto) {}, {}, {},
                [&](auto, auto, auto) { require(accepted, "fresh window preceded manifest"); throw WorkerTaskDeclined(); },
                [&](auto, auto, auto const&) { accepted = true; });
        }
        catch (WorkerTaskDeclined const&) { stopped = true; }
        require(accepted && stopped, "fresh read-ahead lost the sink decline");
        auto const before_serial = client.stats().generation;
        auto const serial_manifest = collect_fresh(client, false);
        auto const serial = client.stats().generation;
        require(serial.frame_wait_ns - before_serial.frame_wait_ns == serial.frame_read_ns - before_serial.frame_read_ns,
            "one-frame fresh receive prefetched without an owner grant");
        auto const remote_manifest = collect_fresh(client);
        require(serial_manifest == remote_manifest, "fresh read-ahead changed the serial reference");
        require(collect_fresh(local) == remote_manifest, "direct and TLS fresh leases differ in bounds or size");
        auto const completed = local.stats();
        require(completed.completed_contributions == 1 && completed.local_tasks == 1 &&
            !completed.input_bytes && !completed.output_bytes && observation.local_direct &&
            observation.generation_output == pool::GenerationOutput::Fresh &&
            observation.execution_ns && observation.transfer_ns, "local fresh delivery lost its task observation");

        auto unexpected = [](auto, auto, auto) { throw std::runtime_error("fresh delivery preceded manifest acceptance"); };
        bool declined = false;
        try { local.contributions(18, 2, {ids.data(), 1}, unexpected, {}, {}, {},
            [](auto, auto, auto const&) { throw WorkerTaskDeclined(); }); }
        catch (WorkerTaskDeclined const&) { declined = true; }
        require(declined && local.stats().failed_tasks == completed.failed_tasks && !service.status().active.slots,
            "manifest rejection did not release the freshly assigned lease");
        std::atomic<bool> stop{false}; WorkerCancellation cancel; cancel.stop = &stop;
        bool cancelled = false;
        try { local.contributions(18, 2, {ids.data(), 1}, unexpected, cancel, {}, {},
            [&](auto, auto, auto const&) { stop.store(true); }); }
        catch (TaskCancelled const&) { cancelled = true; }
        require(cancelled && stop.load() && local.stats().completed_contributions == completed.completed_contributions &&
            !service.status().active.slots, "manifest cancellation delivered chunks or kept its lease");
    }

    // A stalled consumer retains memory but relinquishes application compute.
    pool::BrokerClient controller(options.broker, tls); auto owner = controller.open_owner("stalled-worker-test");
    pool::Task task; task.task_id = pool::random_token(); task.compatibility = worker_compatibility(); task.kind = pool::Kind::GenerateCpu;
    task.k = 22; task.strength = 2;
    task.resources = {1, 1, worker_cpu_generation_bytes(22, 2) + boundary_bytes(22) + options.max_task_bytes, 0};
    std::optional<pool::Lease> lease;
    while (!(lease = controller.acquire(owner, task))) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto blocked = pool::Channel::connect(lease->endpoint, tls, lease->worker_identity);
    // This fixture tests a blocked output consumer after k22 computation.
    // Leave room for instrumented reference generation; short absolute task
    // deadlines are checked separately by grow-worker-client-test.
    pool::Writer request(tls.max_frame_bytes); pool::write_lease(request, *lease); request.u32(120000);
    request.u8(uint8_t(Operation::Packed)); request.u8(22); request.u8(2); request.u16(1); request.bytes(id);
    blocked.send(pool::Message::Work, request.data());
    auto prelude = blocked.receive();
    while (prelude.type == pool::Message::Reply)
    { require(prelude.payload.empty(), "stalled task emitted an invalid keepalive"); prelude = blocked.receive(); }
    require(prelude.type == pool::Message::Data, "stalled task did not produce output");
    // A replay reaches a different handler while the original lease is still
    // live. Rejecting it must not finish or release the original handler's job.
    {
        auto duplicate = pool::Channel::connect(lease->endpoint, tls, lease->worker_identity);
        duplicate.send(pool::Message::Work, request.data());
        auto rejection = duplicate.receive();
        require(rejection.type == pool::Message::Error, "duplicate running lease was not rejected");
        rejects([&] { (void)duplicate.receive(); }); // Wait for that handler's cleanup.
        controller.renew(*lease);
    }
    auto progress = std::async(std::launch::async, collect_local);
    require(progress.wait_for(std::chrono::seconds(2)) == std::future_status::ready && progress.get() == expected,
        "blocked worker output retained a CPU permit");
    auto const before_withdrawal = service.progress();
    require(before_withdrawal.active_members() == 1, "worker completed the blocked stream before withdrawal");
    controller.cancel(owner, task.task_id, task.attempt);
    blocked.close();
    auto const withdrawal_deadline = Clock::now() + std::chrono::seconds(5);
    while (service.status().accepted_tasks && Clock::now() < withdrawal_deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto const after_withdrawal = service.progress();
    require(!service.status().accepted_tasks && !after_withdrawal.active_members() &&
        after_withdrawal.failed_tasks == before_withdrawal.failed_tasks &&
        after_withdrawal.incomplete_members == before_withdrawal.incomplete_members + 1 &&
        after_withdrawal.sent_cpu_members == before_withdrawal.sent_cpu_members,
        "confirmed withdrawal counted as a worker failure or successful send");
    auto const observed = WorkerService::remote_status(service.endpoint(), tls, lease->worker_identity, true).progress;
    require(observed == after_withdrawal, "worker progress observation lost a withdrawn member");
    service.stop();

    // A broker has one base RAM price per shape. A tight partition can
    // still accept a whole batch when generation uses a narrower CPU team.
    RunningBroker narrow_broker(broker_options);
    options.broker = narrow_broker.server.endpoint();
    options.capacity.cpu_threads = options.generation_threads = 4;
    options.capacity.slots = 1;
    options.max_batch_members = 2;
    options.capacity.host_bytes = worker_service_baseline_bytes(options) + worker_cpu_task_bytes(18, 2, 2, options.max_task_bytes, 1);
    options.available_resources = pool_test::fixed_resources(options.capacity);
    WorkerService narrow_worker(options); narrow_worker.start();
    client_options.broker = options.broker;
    WorkerClient narrow_client(client_options);
    require(narrow_client.generation_capacity(18, 2).batch == 2 && collect_from(narrow_client) == expected,
        "bounded broker worker lost a fitting batch or singleton");
    std::array<std::array<uint8_t, 32>, 2> batch{id, id};
    next_chunk = first = 0;
    narrow_client.contributions(18, 2, batch, [&](uint64_t ordinal, std::span<uint8_t const> bytes, uint16_t members)
    {
        require(ordinal == next_chunk++ && members == batch.size(), "bounded worker split a fitting generation lease");
        size_t last = first;
        while (last < expected.size() && expected[last] < (ordinal + 1) * range) ++last;
        std::span<uint64_t const> region(expected.data() + first, last - first);
        std::array<std::span<uint64_t const>, 2> copies{region, region};
        require(std::ranges::equal(bytes, codec.encode(ordinal, {}, 0, copies)), "narrow CPU grant changed brokered output");
        first = last;
    });
    require(next_chunk == PlotGroupFile::getChunkCountForK(18) && first == expected.size(), "bounded worker truncated a fitting batch");
}
void budget()
{
    ResourceSampler sampler;
    auto const cpus = profile_detail::logical_cpus();
    require(sampler.limit_cpu_offer(1) == std::min(cpus, 1u) &&
        sampler.limit_cpu_offer(1024) == std::min(cpus, 1024u) && sampler.limit_cpu_offer(0) == 0 &&
        sampler.limit_cpu_offer(1024) == std::min(cpus, 1024u),
        "a sampled CPU ceiling delayed a withdrawal or retained a temporary offer");
    uint64_t const locked = uint64_t(1) << 32;
    sampler.locked_output(locked);
    require(!sampler.owned_host_bytes(), "new GPU output reused an older free-memory reading");
    sampler.sample(0);
    require(sampler.owned_host_bytes() >= locked, "owned locked output was lost from the worker's live memory sample");
    sampler.locked_output(0);
    require(!sampler.owned_host_bytes(), "freed GPU output continued to credit a cached memory sample");
    Budget budget(100, 2, 10);
    WorkerCancellation cancel; cancel.deadline = Clock::now() + std::chrono::milliseconds(100);
    rejects([&] { auto impossible = budget.acquire(91, true, cancel); });
    { auto a = budget.acquire(60, true, cancel); rejects([&] { a.resize(91); }); auto b = budget.acquire(10, true, cancel); a.transfer(b, 20); }
    auto all = budget.acquire(90, true, cancel);
}
void fitted_broker_budget()
{
    auto options = config(); options.capacity.host_bytes = uint64_t(256) << 20;
    options.discover_brokers = [] { return std::vector<pool::Endpoint>{}; };
    auto explicit_limit = options;
    rejects([&] { WorkerService rejected(explicit_limit); });
    fit_worker_broker_budget(options);
    require(options.max_brokers && options.max_brokers < explicit_limit.max_brokers,
        "automatic broker fitting did not reduce an infeasible explicit ceiling");
    WorkerService service(options); auto status = service.status();
    require(status.capacity.host_bytes >= worker_cpu_task_bytes(18, 2, 1, options.max_task_bytes, options.generation_threads),
        "automatic broker transport fitting consumed supported execution memory");

    auto const reserve = cpu_task_overhead(28, 2, 1, options.max_task_bytes);
    auto const retained = Member::compact_bytes(28, fragment_count_bound(28, 2));
    require(cpu_task_overhead(28, 2, 3, options.max_task_bytes) == reserve + 2 * retained &&
        retained < fragment_count_bound(28, 2) * sizeof(uint64_t),
        "CPU worker reserved raw members or double-counted compact indexes");
    auto const limit = (uint64_t{4} << 30) + reserve;
    auto const dense = cpu_task_grant(28, 2, 16, limit, reserve);
    require(dense.cpu_threads == 16 && dense.host_bytes <= limit &&
        dense.host_bytes < worker_cpu_task_bytes(28, 2, 1, options.max_task_bytes, dense.cpu_threads),
        "the CPU worker did not reserve a dense team separately from transport");
    auto const floor = minimum_cpu_task_bytes(28, 2, options.max_task_bytes);
    auto const narrow = cpu_task_grant(28, 2, 16, floor - 1, reserve);
    require(narrow.cpu_threads == 1 && narrow.host_bytes == floor, "worker understated its minimum task memory");
    namespace cpu = pos2gpu::cpu;
    auto farm = explicit_limit;
    farm.broker = {"127.0.0.1", 18449};
    farm.brokers = {{"127.0.0.1", 18450}};
    farm.capacity.cpu_threads = 48;
    farm.generation_threads = 0;
    for (auto const layout : {cpu::replay::three_pass, cpu::replay::two_pass, cpu::replay::wide_two_pass,
                              cpu::replay::narrow_single_pass, cpu::replay::single_pass})
    {
        auto fitted = farm;
        auto const routes = layout.passes == 3 ? 5u : 2u;
        fitted.capacity.host_bytes = service_overhead(fitted, routes) + reserve + layout.bytes();
        auto const offered = fitted.capacity;
        fitted.available_resources = pool_test::fixed_resources(offered);
        fit_worker_broker_budget(fitted);
        auto const plan = worker_cpu_plan(fitted, 28, 2);
        require(fitted.capacity == offered && fitted.max_brokers == routes && plan.host_bytes == offered.host_bytes &&
                plan.passes == layout.passes && plan.threads == layout.lanes,
            "discovery changed the worker partition or took a fitting farming layout away");
    }
    auto two_brokers = farm;
    two_brokers.capacity.host_bytes = service_overhead(two_brokers, 2)
        + worker_cpu_task_bytes(18, 2, 1, two_brokers.max_task_bytes, 1);
    fit_worker_broker_budget(two_brokers);
    require(two_brokers.max_brokers == 2, "a small worker lost a configured broker");
    --two_brokers.capacity.host_bytes;
    rejects([&] { fit_worker_broker_budget(two_brokers); });
    farm.capacity.host_bytes = service_overhead(farm, farm.max_brokers) + worker_cpu_task_bytes(28, 2, 1, farm.max_task_bytes, 24);
    fit_worker_broker_budget(farm);
    require(farm.max_brokers == explicit_limit.max_brokers, "discovery shrank an affordable broker ceiling");

    const auto ordinary = cpu::minimum_worker_bytes(28, 2) + reserve;
    require(floor == reserve + cpu::replay::three_pass.bytes() && floor < ordinary &&
        cpu_task_grant(28, 2, 16, floor, reserve).cpu_threads == cpu::replay::three_pass.lanes &&
        cpu_task_grant(28, 2, 2, ordinary - 1, reserve).cpu_threads == 2 &&
        cpu_task_grant(28, 2, 1, ordinary, reserve).host_bytes == ordinary &&
        cpu_task_grant(28, 2, 16, ordinary, reserve).host_bytes == reserve + cpu::replay::single_pass.bytes(),
        "CPU worker chose the wrong layout or lost its thread cap");
    auto flexible = options;
    flexible.generation_threads = 24;
    flexible.max_batch_members = 8;
    WorkerLocalOffer local;
    local.cpu_task_overhead = reserve;
    local.member_host_bytes = retained;
    local.max_batch_members = flexible.max_batch_members;
    require(!local.preferred_batch(28, 2, floor - 1, floor) &&
        local.preferred_batch(28, 2, floor + retained, floor) == 1 &&
        local.preferred_batch(28, 2, ordinary + retained - 1, floor) == 1,
        "a speculative private batch forced CPU replay instead of a faster singleton");
    for (unsigned extra : {1u, 2u, 3u, 7u})
    {
        auto const bytes = ordinary + extra * retained;
        require(local.preferred_batch(28, 2, bytes, floor) == extra + 1,
            "private CPU batching lost a fitting member");
        auto const profile = cpu_generation_profile(flexible, {24, 1, bytes, 0}, 28, 2);
        auto const full = worker_cpu_task_bytes(28, 2, 1, flexible.max_task_bytes, 24);
        require(profile.resources.host_bytes >= full && profile.resources.host_bytes < full + extra &&
                profile.max_batch_members == extra + 1 && profile.member_host_bytes < retained,
            "a speculative batch took lanes or direct tables away from a single CPU job");
        for (unsigned i = 0; i <= extra; ++i)
        {
            auto const grant = profile.resources.host_bytes + i * profile.member_host_bytes;
            auto const overhead = cpu_task_overhead(28, 2, i + 1, flexible.max_task_bytes);
            auto const task = cpu_task_grant(28, 2, 24, grant, overhead);
            require(grant <= bytes && task.host_bytes <= grant && task.host_bytes - overhead >= cpu::replay::single_pass.bytes(),
                "the broker's batch price no longer covers a single-pass CPU worker");
        }
        auto const shared = cpu_generation_profile(flexible, {24, 2, bytes, 0}, 28, 2);
        require(shared.resources.host_bytes == reserve + cpu::replay::single_pass.bytes() &&
                shared.member_host_bytes == retained,
            "a multi-slot worker inflated the reservation for concurrent CPU leases");
    }
    auto phone = options;
    phone.broker = {"127.0.0.1", 18449};
    phone.capacity = {2, 1, 0, 0};
    phone.max_task_bytes = 4ULL << 20;
    phone.generation_threads = 0;
    auto const standing = worker_service_baseline_bytes(phone);
    auto const fixed = standing + cpu_task_overhead(28, 2, 1, phone.max_task_bytes);
    auto const minimal = worker_cpu_plan(phone, 28, 2);
    require(minimal.minimum_bytes == fixed + cpu::replay::three_pass.bytes() &&
        minimal.host_bytes == minimal.minimum_bytes, "idle CPU estimate left out service or transport");
    auto previous = minimal;
    for (auto const plan : {cpu::replay::three_pass, cpu::replay::two_pass,
                            cpu::replay::narrow_single_pass, cpu::replay::single_pass})
    {
        phone.capacity.host_bytes = fixed + plan.bytes();
        auto const estimate = worker_cpu_plan(phone, 28, 2);
        require(estimate.host_bytes == phone.capacity.host_bytes && estimate.threads == 2 &&
            estimate.passes == plan.passes, "idle CPU estimate disagrees with the selected replay layout");
        --phone.capacity.host_bytes;
        auto const below = worker_cpu_plan(phone, 28, 2);
        require(below.host_bytes == previous.host_bytes && below.passes == previous.passes,
            "idle CPU estimate crossed a memory threshold early");
        previous = estimate;
    }
    phone.generation_threads = 1;
    auto const practice = worker_cpu_plan(phone, 22, 2);
    require(practice.passes == 1 && practice.threads == 1 &&
        practice.host_bytes == standing + worker_cpu_task_bytes(22, 2, 1, phone.max_task_bytes, 1),
        "idle CPU estimate ignored the team cap or charged replay for a small task");
    require(minimum_cpu_task_bytes(28, 3, options.max_task_bytes) ==
            cpu_task_overhead(28, 3, 1, options.max_task_bytes) + cpu::replay::three_pass.bytes() &&
        minimum_cpu_task_bytes(26, 2, options.max_task_bytes) ==
            cpu_task_overhead(26, 2, 1, options.max_task_bytes) + cpu::minimum_worker_bytes(26, 2),
        "CPU replay admission depends on the wrong member shape");
}
void cpu_target_batches()
{
    namespace tables = pos2gpu::cpu::detail;
    PlotGroupParams const group(PlotGroupId(std::string(64, 'b')), 28, 2, 0);
    auto const params = group.get_plot_params_for_index(0);
    ProofCore proof(params);
    auto const mask = (1u << params.get_num_match_target_bits(1)) - 1;
    std::array<tables::Xs, 145> rows{};
    for (uint32_t i = 0; i < rows.size(); ++i) rows[i] = {i, 997 * i};
    tables::with_hash_width([&]<unsigned Width> {
        tables::HashBatch<Width> hashes(params.get_plot_id());
        std::vector<uint64_t> present;
        for (bool filtered : {false, true})
        {
            if (filtered) present.assign(mask / 64 + 1, 0x5555555555555555ULL);
            // Cross the four-batch boundary, then mix whole and partial batches.
            for (auto count : {Width - 1, Width, 4 * Width - 1, 4 * Width, 4 * Width + 1, 145u})
            {
                std::vector<std::pair<uint32_t, uint32_t>> expected, got;
                auto const input = std::span<const tables::Xs>(rows).first(count);
                for (auto row : input)
                {
                    auto const target = proof.matching_target(1, row.x, 1);
                    if (!filtered || !(target & 1)) expected.emplace_back(row.info, target);
                }
                hashes.template targets<1>(input, proof, 1, AES_MATCHING_TARGET_ROUNDS, mask, present,
                    [&](auto row, uint32_t target) { got.emplace_back(row.info, target); });
                require(got == expected, "batched CPU target lookup changed row order or membership");
            }
        }
    });
}
void cpu_replay()
{
    cpu_target_batches();
    worker_gpu::Profiles<bool> visited{};
    for (auto k : pos2gpu::plot_format::sizes)
        for (unsigned strength = pos2gpu::plot_format::min_strength; pos2gpu::supported_plot_strength(k, strength); ++strength)
        {
            auto const index = worker_gpu::profile_index(k, strength);
            require(index < visited.size() && !visited[index], "isolated GPU profiles overlapped");
            visited[index] = true;
            auto const expected = worker_original_capacity(uint8_t(k), uint8_t(strength));
            require(pos2gpu::plot_format::chunk_count(k) == PlotGroupFile::getChunkCountForK(uint8_t(k)),
                "planner index count differs from the reference group file");
            group_grow::detail::PackedTransferLayout const transfer(k, expected);
            require(transfer.boundary_count == PlotGroupFile::getChunkCountForK(k) + 1 &&
                transfer.payload_words == (expected * (k + PlotGroupFile::PROOFS_PER_CHUNK_BITS) + 63) / 64,
                "compact GPU transfer differs from the group receiver");
            require(pos2gpu::cpu::member_bound(k) == expected && pos2gpu::match_phase_capacity(k) == expected,
                "CPU or GPU admission differs from the reference table capacity");
            require(pos2gpu::streaming_host_bytes(k, 24) ==
                (uint64_t{1300} << 20) + 24 * expected + 32ull * PlotGroupFile::getChunkCountForK(uint8_t(k)),
                "streaming RAM does not cover the runtime, reference rows and group index");
        }
    rejects([] { worker_gpu::profile_index(18, 16); });
    rejects([] { worker_gpu::profile_index(27, 2); });
    rejects([] { group_grow::detail::PackedTransferLayout(27, 1); });
    rejects([] { group_grow::detail::PackedTransferLayout(28, uint64_t{1} << 32); });
    namespace cpu = pos2gpu::cpu;
    namespace tables = cpu::detail;
    auto layout = cpu::Layout::low_memory(2);
    std::function<void()> const check;
    tables::Work work(layout.lanes, check);
    tables::RowPool pool(layout);
    // A partial walk retains sorted differences across passes. Exercise
    // empty bins, a repeated fragment, the escape word and a wider gap.
    const auto base = uint64_t{1} << (2 * layout.k - layout.bucket_bits);
    const std::vector<uint64_t> expected{0, 7, UINT32_MAX, UINT32_MAX, UINT32_MAX, base - 1,
                                         base, base + 1, 3 * base + UINT32_MAX + 1};
    tables::Fragments source(layout), next(layout);
    source.append(pool, 0, expected.back());
    source.append(pool, 0, UINT32_MAX);
    source.append(pool, 1, UINT32_MAX);
    source.append(pool, 0, 0);
    next.append(pool, 1, base - 1);
    next.append(pool, 0, 7);
    std::vector<tables::SortedRun> saved(2);
    const auto budget = cpu::replay::three_pass.table_bytes;
    const auto used = cpu::replay::save_fragments(layout, work, source, budget, saved[0]);
    cpu::replay::save_fragments(layout, work, next, budget - used, saved[1]);
    rejects([&] {
        tables::SortedRun limited;
        cpu::replay::save_fragments(layout, work, source, used - 1, limited);
    });
    auto last = [&] {
        auto rows = std::make_unique<tables::Fragments>(layout);
        rows->append(pool, 1, base + 1);
        rows->append(pool, 0, base);
        rows->append(pool, 1, UINT32_MAX);
        return rows;
    };
    require(cpu::FragmentBuckets(layout, last(), UINT64_MAX, saved).collect(check) == expected,
        "CPU replay full sort lost a saved fragment");
    // An empty final pass needs the output window but no radix scratch.
    std::vector<uint64_t> saved_only;
    cpu::FragmentBuckets earlier(layout, std::make_unique<tables::Fragments>(layout), 6 * sizeof(uint64_t), saved);
    earlier.visit(earlier.window_bins(), check, [&](auto block) { saved_only.insert(saved_only.end(), block.begin(), block.end()); });
    require(saved_only == std::vector<uint64_t>{0, 7, UINT32_MAX, UINT32_MAX, base - 1, expected.back()},
        "CPU replay required scratch or lost rows for a saved-only window");
    std::weak_ptr<uint32_t[]> first_region = saved[0][0].words;
    require(!first_region.expired(), "CPU replay did not retain its first region");
    cpu::FragmentBuckets result(layout, last(), 160, std::move(saved));
    require(result.size() == expected.size() && result.maximum() == expected.back(),
        "CPU replay did not include a saved-only bin");
    rejects([&] { result.collect(check); });
    require(result.destination_window(64) == 1 && !result.destination_window(65),
        "CPU replay ignored the sort budget for a compact destination");
    for (auto width : {0u, 3u, 2 * layout.buckets})
        rejects([&] { result.visit(width, check, [](auto) {}); });
    std::vector<uint64_t> actual;
    result.visit(result.window_bins(), check, [&](auto block) { actual.insert(actual.end(), block.begin(), block.end()); });
    require(actual == expected, "CPU replay lost a duplicate or wide fragment");
    require(first_region.expired(), "CPU replay kept a consumed region alive");
    // A singleton bin needs no internal sort polls. A cancellation after
    // starting its window must still reach the producer before the writer.
    auto single = std::make_unique<tables::Fragments>(layout);
    single->append(pool, 0, 1);
    unsigned polls = 0, writes = 0;
    rejects([&] {
        cpu::FragmentBuckets(layout, std::move(single)).visit(1, [&] {
            if (++polls == 2) throw std::runtime_error("stop");
        }, [&](auto) { ++writes; });
    });
    require(polls == 2 && !writes, "CPU replay sent a cancelled window to the writer");

    PlotGroupParams const group(PlotGroupId(std::string(64, 'b')), 28, 2, 0);
    auto const params = group.get_plot_params_for_index(0);
    // Put both extreme prefixes in a single bin. The runs cross storage
    // blocks and the transition must skip all the empty prefixes between.
    tables::HashBatch<8> hashes(params.get_plot_id());
    cpu::replay::FirstTable<8> first(layout, hashes);
    std::vector<uint64_t> pairs, restored;
    for (unsigned i = 0; i < 4 * layout.block + 1; ++i) {
        const auto prefix = i % 3 ? 0u : 255u;
        const auto pair = (uint64_t{0xa5} << 48) | (uint64_t{prefix} << 40) | (uint64_t{i} << 30) | i;
        pairs.push_back(pair);
        first.append(pool, i % layout.lanes, {0x0f000000u, uint32_t(pair), uint32_t(pair >> 32)});
    }
    first.pack(pool, work);
    first.blocks(0xfa5, [&](auto block) {
        first.expand(block, [&](auto keys) {
            for (auto const& key : keys) restored.push_back(meta(key));
        });
    });
    std::sort(pairs.begin(), pairs.end());
    std::sort(restored.begin(), restored.end());
    require(restored == pairs, "CPU replay changed packed first-table rows across block boundaries");

    // Strength 3 probes two keys per rebuilt region. The first half can
    // already be reused while the second must remain readable.
    first.prepare_right(pool, work, 0xf00, AES_PAIRING_ROUNDS << 1);
    auto right_half = [&](unsigned start) {
        std::vector<uint64_t> values;
        for (auto bin = start; bin < start + 128; ++bin) first.visit(bin, [&](auto rows) {
            for (auto row : rows) values.push_back(tables::meta(row));
        });
        return values;
    };
    const auto waiting = right_half(0xf80);
    require(!right_half(0xf00).empty() && !waiting.empty(), "CPU replay test needs both halves of the region");
    auto const free = pool.available();
    first.retire_right(pool, 15, 6, 8);
    require(pool.available() > free && right_half(0xf00).empty(), "CPU replay retained the finished key");
    auto recycled = pool.take();
    std::fill_n(recycled.get(), layout.slab_bytes, std::byte{});
    require(right_half(0xf80) == waiting, "CPU replay recycled rows before their last probe");
    pool.release(std::move(recycled));
    first.retire_right(pool, 15, 7, 8);
    require(right_half(0xf80).empty(), "CPU replay retained a finished region");

    // In a one-section walk, section zero is only read on the left.
    // Keep the high X bits from the bin and every bit of metadata.
    ProofCore proof(params);
    cpu::replay::SelectedTable second(layout, proof, {0, 1});
    std::vector<uint32_t> xs{0, 1, 65535, 65536, 65536, (1u << 28) - 1}, got;
    for (const auto x : xs) second.append(pool, 0, {0, 0x89abcdef, 0xfedcba, x});
    const auto indexed = unsigned(proof.matching_section(0)) << 26;
    second.append(pool, 1, {indexed | 123, 1, 2, 3});
    second.pack(pool, work);
    for (unsigned bin = 0; bin < layout.buckets / 4; ++bin)
        second.blocks(bin, [&](auto block) {
            block.visit([&](auto rows, auto decode) {
                for (auto const& packed : rows) {
                    const auto row = decode(packed);
                    require(tables::meta(row) == 0xfedcba89abcdefULL, "CPU replay changed second-table metadata");
                    got.push_back(row.xbits);
                }
            });
        });
    std::sort(got.begin(), got.end());
    require(got == xs && second.size() == xs.size() + 1, "CPU replay lost second-table X bits");
    unsigned indexed_left = 0;
    second.blocks(indexed >> 16, [&](auto block) {
        block.visit([&](auto rows, auto decode) {
            for (auto const& packed : rows) {
                const auto row = decode(packed);
                require(row.lo == 1 && row.hi == 2 && row.xbits == 3, "CPU replay changed an indexed left row");
                ++indexed_left;
            }
        });
    });
    require(indexed_left == 1, "CPU replay skipped an indexed left row");
    unsigned seen = 0;
    second.visit(indexed >> 16, [&](auto rows) {
        for (auto const& row : rows) {
            require(row.info == (indexed | 123) && row.xbits == 3, "CPU replay changed an indexed row");
            ++seen;
        }
    });
    require(seen == 1, "CPU replay lost a right row");

    bool cancelled = false;
    rejects([&] { cpu::generate_streaming(params, 1, cpu::replay::three_pass.bytes() - 1); });
    rejects([&] {
        cpu::generate_streaming(params, 1, cpu::replay::three_pass.bytes(), [&] {
            cancelled = true;
            throw std::runtime_error("stop");
        });
    });
    require(cancelled, "CPU replay ignored cancellation before generation");
}

void transport_limits()
{
    auto worker = config();
    worker.max_task_bytes = uint64_t(128) << 20;
    WorkerClientConfig owner; owner.owner_id = "transport-limits";
    struct Case { unsigned timeout, frame; bool accepted; };
    for (auto [timeout, frame, accepted] : {Case{1, 4096, true}, Case{3600000, 64u << 20, true},
        Case{0, 4096, false}, Case{3600001, 4096, false}, Case{1, 4095, false}, Case{1, (64u << 20) + 1, false}})
    {
        worker.tls.timeout_ms = timeout; worker.tls.max_frame_bytes = frame; owner.tls = worker.tls;
        if (accepted)
        {
            validate_worker_config(worker);
            WorkerClient client(owner);
        }
        else
        {
            rejects([&] { validate_worker_config(worker); });
            rejects([&] { WorkerClient refused(owner); });
        }
    }
}

void retained_budget()
{
    Budget budget(100, 4, 10);
    WorkerCancellation cancel; cancel.deadline = Clock::now() + std::chrono::seconds(3);
    auto retained = budget.acquire(0, false, cancel, true);
    auto current = budget.acquire(60, true, cancel);
    std::promise<void> submitted; auto ready = submitted.get_future();
    auto waiting = std::async(std::launch::async, [&]
    {
        submitted.set_value();
        try { auto request = budget.acquire(50, true, cancel); }
        catch (pool::UnsupportedResources const&) { return true; }
        return false;
    });
    ready.wait(); require(waiting.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout,
        "model request did not wait for transient memory");
    current.transfer(retained, 50);
    uint64_t standing = 0;
    require(budget.task_capacity(&standing) == 40 && standing == 60 &&
        waiting.wait_for(std::chrono::seconds(1)) == std::future_status::ready && waiting.get(),
        "persistent retention did not wake and reject an impossible request");

    std::promise<void> resizing; auto queued = resizing.get_future();
    auto after_resize = std::async(std::launch::async, [&]
    {
        resizing.set_value();
        try { auto request = budget.acquire(35, true, cancel); }
        catch (pool::UnsupportedResources const&) { return true; }
        return false;
    });
    queued.wait(); require(after_resize.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout,
        "model resize request did not wait for transient memory");
    retained.resize(60);
    require(budget.task_capacity() == 30 && after_resize.wait_for(std::chrono::seconds(1)) == std::future_status::ready && after_resize.get(),
        "retained resize did not atomically update the impossible-request bound");
    current.release(); retained.resize(20);
    { auto request = budget.acquire(70, true, cancel); }
    retained.release(); require(budget.task_capacity() == 90, "released retention remained in the worker baseline");
    auto full = budget.acquire(90, true, cancel);
}

void chunk_headers()
{
    auto rejects_header = [](pool::Writer const& encoded, char const* expected, uint32_t leased = 0)
    {
        pool::Reader input(encoded.data()); bool rejected = false;
        try { (void)read_chunks(input, pool::default_max_codec_chunks, pool::default_codec_task_bytes, leased); }
        catch (std::runtime_error const& error) { rejected = error.what() == std::string(expected); }
        require(rejected, "worker did not reject metadata before reserving its declared arrays");
    };
    pool::Writer chunks; chunks.u32(pool::default_max_codec_chunks);
    rejects_header(chunks, "truncated worker chunk headers");
    pool::Writer contributions; contributions.u32(1); contributions.u64(0); contributions.u16(0);
    contributions.bytes({}); contributions.u16(UINT16_MAX); contributions.u16(0);
    rejects_header(contributions, "truncated worker contribution headers");
    pool::Writer members; members.u32(1); members.u64(0); members.u16(0); members.bytes({});
    members.u16(0); members.u16(UINT16_MAX);
    rejects_header(members, "truncated worker member headers");
    rejects_header(members, "worker chunk count differs from lease", 2);
}

void renewal_errors()
{
    auto const cancelled = std::make_exception_ptr(TaskCancelled("worker task cancelled"));
    auto const transport = std::make_exception_ptr(pool::TransientTransport("broker connection reset"));
    auto const stale = std::make_exception_ptr(pool::StaleLease("broker epoch changed"));
    auto const permanent = std::make_exception_ptr(std::runtime_error("invalid content or TLS identity"));
    auto kind = [](std::exception_ptr error)
    { try { std::rethrow_exception(error); } catch (std::exception const& value) { return error_kind(value); } };
    // An automatic worker can exit with its owner while another plot still uses it.
    std::atomic<bool> stopped{true};
    WorkerCancellation cancel;
    cancel.service_stop = &stopped;
    std::exception_ptr shutdown;
    try { cancel.check(); } catch (pool::TransientTransport const&) { shutdown = std::current_exception(); }
    require(shutdown && kind(shutdown) == WorkerError::Transport && kind(task_failure(shutdown, permanent)) == WorkerError::Permanent,
        "service shutdown blocked a retry or masked a renewal failure");
    cancel.stop = &stopped;
    try { cancel.check(); throw std::logic_error("worker ignored task cancellation"); }
    catch (TaskCancelled const&) {}
    require(kind(task_failure(cancelled, transport)) == WorkerError::Transport &&
        kind(task_failure(cancelled, stale)) == WorkerError::Stale &&
        kind(task_failure(cancelled, permanent)) == WorkerError::Permanent &&
        kind(task_failure(permanent, transport)) == WorkerError::Permanent,
        "worker renewal cancellation lost its cause or masked a permanent failure");
    for (auto expected : {WorkerError::Permanent, WorkerError::Unsupported, WorkerError::Transport, WorkerError::Stale})
    {
        pool::Writer output; output.u8(uint8_t(expected)); output.string("bounded worker error");
        try { throw_worker_error(output.data()); }
        catch (std::exception const& error)
        { require(error_kind(error) == expected, "worker error frame changed its retry classification"); }
    }
}

void offered_cpus()
{
    CodecScheduler shared(6); CpuAdmission offered(2);
    WorkerCancellation cancel; cancel.deadline = Clock::now() + std::chrono::seconds(3);
    std::promise<void> entered, release; auto held = entered.get_future(); auto finish = release.get_future().share();
    auto first = std::async(std::launch::async, [&]
    { CpuWork work(offered, &shared, cancel, 2); entered.set_value(); finish.wait(); });
    held.wait();
    std::promise<void> submitted; auto started = submitted.get_future();
    auto waiting = std::async(std::launch::async, [&]
    { submitted.set_value(); CpuWork work(offered, &shared, cancel); });
    started.wait(); bool const bounded = waiting.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout;
    auto owner = std::async(std::launch::async, [&] { CodecScheduler::Lease work(&shared, 4); });
    bool const owner_progress = owner.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    release.set_value(); first.get(); waiting.get(); owner.get();
    require(bounded, "worker used the wider owner scheduler to exceed its offered CPUs");
    require(owner_progress, "queued worker work consumed CPU permits reserved for its owner");

    std::promise<void> single_entered, single_release;
    auto one_entered = single_entered.get_future(); auto one_release = single_release.get_future().share();
    auto one = std::async(std::launch::async, [&]
    { CpuWork work(offered, &shared, cancel); single_entered.set_value(); one_release.wait(); });
    one_entered.wait();
    auto other = std::async(std::launch::async, [&] { CpuWork work(offered, &shared, cancel); });
    bool const concurrent = other.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    single_release.set_value(); one.get(); other.get();
    require(concurrent, "worker CPU admission serialized independently fitting compute scopes");

    std::atomic<bool> stopped{false}; WorkerCancellation stop{&stopped, cancel.deadline};
    std::promise<void> holding, unblock; auto occupied = holding.get_future(); auto unblocked = unblock.get_future().share();
    auto block = std::async(std::launch::async, [&]
    { CpuWork work(offered, &shared, cancel, 2); holding.set_value(); unblocked.wait(); });
    occupied.wait();
    auto cancelled = std::async(std::launch::async, [&]
    { try { CpuWork work(offered, &shared, stop); } catch (std::runtime_error const&) { return true; } return false; });
    stopped.store(true);
    bool const cancelled_waiter = cancelled.wait_for(std::chrono::seconds(1)) == std::future_status::ready && cancelled.get();
    unblock.set_value(); block.get();
    require(cancelled_waiter, "worker CPU queue ignored cancellation");
    CpuWork reused(offered, &shared, cancel, 2);
}
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
#include "compute_worker_gpu_fixture.hpp"
void fitted_gpu_broker_budget()
{
    using namespace worker_gpu_test;
    shared_load = true;
    auto options = config();
    options.backend = "gpu"; options.device = 0; options.tier = "pool";
    options.discover_brokers = [] { return std::vector<pool::Endpoint>{}; };
    // Price the fixture's farming tier at its device floor before applying
    // the smaller physical adapter limit used by the service tests.
    options.capacity.gpu_bytes = 96ull << 20;
    auto const baseline = service_overhead(options, 1);
    auto const single = (12ull << 20) + options.max_task_bytes;
    options.capacity.host_bytes = baseline + single + boundary_bytes(28);
    auto const queries = tier_queries.load();
    require(worker_gpu_task_bytes(options, baseline, options.capacity.gpu_bytes, true) == single + boundary_bytes(28) &&
            tier_queries == queries + 1, "discovery missed the farming GPU tier or probed it twice");
    --options.capacity.host_bytes;
    require(worker_gpu_task_bytes(options, baseline, options.capacity.gpu_bytes, true) == single + boundary_bytes(18),
        "an over-budget farming tier displaced a supported smaller GPU task");

    options.capacity.host_bytes = baseline + GpuProducer::runtime_host_allowance_bytes() +
        minimum_cpu_task_bytes(28, 2, options.max_task_bytes);
    options.available_resources = pool_test::fixed_resources(options.capacity);
    auto fixed = options;
    fit_worker_broker_budget(fixed);
    require(fixed.max_brokers == options.max_brokers && fixed.backend == "gpu",
        "an explicit GPU offer reserved CPU generation memory");
    options.backend = "auto";
    auto tight = options;
    tight.capacity.host_bytes -= GpuProducer::runtime_host_allowance_bytes();
    tight.available_resources = pool_test::fixed_resources(tight.capacity);
    auto one_byte_short = tight;
    --one_byte_short.capacity.host_bytes;
    one_byte_short.available_resources = pool_test::fixed_resources(one_byte_short.capacity);
    fit_worker_broker_budget(one_byte_short);
    require(one_byte_short.backend == "auto" && one_byte_short.capacity.gpu_bytes,
        "an impossible farming member disabled smaller GPU work");
    auto direct = tight;
    direct.max_brokers = 1;
    fit_worker_broker_budget(tight);
    require(tight.backend == "cpu" && !tight.capacity.gpu_bytes && tight.max_brokers == 1 &&
            worker_cpu_plan(tight, 28, 2).host_bytes == tight.capacity.host_bytes,
        "the runtime of a small GPU displaced the only available farming producer");
    {
        WorkerService worker(direct);
        auto const offer = worker.local_generation_offer(28, 2, 1);
        require(offer.demand.slots && offer.demand.cpu_threads && !offer.capacity.gpu_bytes &&
                offer.standing_host_bytes == baseline,
            "an embedded worker kept GPU resources that displaced CPU farming");
    }
    fit_worker_broker_budget(options);
    require(options.max_brokers == 1 && options.backend == "auto" &&
            worker_cpu_plan(options, 28, 2).minimum_bytes == options.capacity.host_bytes,
        "automatic discovery lost CPU farming work on a GPU that only supports smaller jobs");
    shared_load = false;
}
#endif
int main(int argc, char** argv)
{
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    if (argc == 2 && std::string_view(argv[1]) == "--shared-capacity") {
        try { fitted_gpu_broker_budget(); worker_gpu_test::shared_capacity(); return 0; }
        catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
    }
    if (argc == 8 && std::string_view(argv[5]) == "--gpu-recovery-worker")
    { worker_gpu_test::child = true; return run_worker_gpu_child(argv[6], argv[7]); }
    if (argc == 2 && (std::string_view(argv[1]) == "--gpu-recovery" || std::string_view(argv[1]) == "--gpu-recovery-network"))
    {
        try { worker_gpu_test::recovery(std::string_view(argv[1]) == "--gpu-recovery-network"); return 0; }
        catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
    }
#endif
    try { scoped_threads(); browser_fragments(); packed_word_validation(); budget(); refresh_fairness(); fitted_broker_budget(); cpu_replay(); transport_limits(); retained_budget(); chunk_headers(); renewal_errors(); offered_cpus(); generation(); if (argc == 4) network(argv[1], argv[2], argv[3]);
        else if (argc == 2 && std::string_view(argv[1]) == "--network")
        { pool_test::Directory directory; auto ca = pool_test::issue(directory.path, "worker-ca");
          auto identity = pool_test::issue(directory.path, "worker-host", &ca);
          network(pool_test::utf8_path(ca.cert_file).c_str(), pool_test::utf8_path(identity.cert_file).c_str(), pool_test::utf8_path(identity.key_file).c_str());
          multiple_brokers(pool_test::utf8_path(ca.cert_file).c_str(), pool_test::utf8_path(identity.cert_file).c_str(), pool_test::utf8_path(identity.key_file).c_str());
          auto other = pool_test::issue(directory.path, "other-worker-host", &ca);
          registration_status(pool_test::tls(ca, identity), pool_test::tls(ca, other));
          live_controls(pool_test::tls(ca, identity), pool_test::tls(ca, other));
          auto enrolled = pool::create_pool(directory.path / "enrolled-worker", "worker");
          pool::invite_pool(enrolled, directory.path / "reader.invite", "reader");
          auto reader = pool::join_pool(directory.path / "reader.invite", directory.path / "reader");
          live_controls(enrolled.tls, reader.tls);
          broker_authority(pool_test::tls(ca, identity), pool_test::tls(ca, other));
          broker_rotation(pool_test::tls(ca, identity));
          many_brokers(pool_test::tls(ca, identity)); }
        else require(argc == 1, "worker test expects CA/cert/key or no arguments");
        std::cout << "worker CPU parity, bounds, cancellation and reuse passed\n"; return 0; }
    catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
