#include "host/GroupMerge.hpp"
#include "host/GroupWriter.hpp"
#include "host/GroupPolicy.hpp"
#include "host/GroupFarmMigration.hpp"
#include "host/GroupFarmRetirement.hpp"
#include <iostream>
#include <sstream>
#include <sys/wait.h>

// Upstream and group-common headers define non-inline helpers, so the
// controller fixture shares this translation unit with the engine fixtures.
#include "host/GroupPlotter.cpp"
#include "group_farm_progress_test.hpp"
#include "group_farm_control_test.hpp"
#include "group_farm_membership_test.hpp"
#include "../xchplot2/group_commands.hpp"

using namespace group_grow;
namespace fs = std::filesystem;

// Inject an actual writer syscall failure while a contribution producer may
// still borrow its next window. The executable alone wraps pwrite at link time.
#ifdef GROW_TEST_WRAP_PWRITE
std::atomic<bool> fail_write{false};
std::atomic<uint64_t> fail_write_begin{0}, fail_write_end{0};
std::atomic<bool> hold_background_write{false}, background_write_active{false};
std::atomic<bool> background_write_timed_out{false};
std::thread::id producer_thread;
std::promise<void>* background_write_started = nullptr;
std::shared_future<void> background_write_release;
std::atomic<bool> hold_background_check{false}, background_check_after{false};
std::string background_check_target;
std::atomic<bool> replace_unlinked{false};
std::string replacement_target;
std::function<void(int, char const*, int, char const*)> retirement_rename_hook;
std::atomic<bool> fail_retired_xattr{false};
std::function<void(int, size_t, off_t)> construction_write_observer;
std::function<void(int, size_t, off_t)> construction_read_observer;
extern "C" int __real_statvfs(char const*, struct statvfs*);
extern "C" int __wrap_statvfs(char const* path, struct statvfs* space)
{
    int const result = __real_statvfs(path, space);
    auto& sample = group_farm_progress_test::progress_space;
    if (!result && !sample.path.empty() && sample.path.native() == path)
        space->f_bavail = sample.observations++ ? sample.staged : sample.before;
    return result;
}
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void* bytes, size_t count, off_t offset)
{
    auto const result = __real_pread(fd, bytes, count, offset);
    if (result >= 0 && construction_read_observer) construction_read_observer(fd, count, offset);
    return result;
}
extern "C" int __real_fsetxattr(int, char const*, void const*, size_t, int);
extern "C" int __wrap_fsetxattr(int fd, char const* name, void const* value, size_t bytes, int flags)
{
    if (fail_retired_xattr.load(std::memory_order_acquire)) { errno = ENOTSUP; return -1; }
    return __real_fsetxattr(fd, name, value, bytes, flags);
}
extern "C" int __real_renameat2(int, char const*, int, char const*, unsigned);
extern "C" int __wrap_renameat2(int from, char const* old_name, int to, char const* new_name, unsigned flags)
{
    if (retirement_rename_hook)
    {
        auto hook = std::move(retirement_rename_hook); retirement_rename_hook = {};
        hook(from, old_name, to, new_name);
    }
    return __real_renameat2(from, old_name, to, new_name, flags);
}
extern "C" int __real_unlink(char const*);
extern "C" int __wrap_unlink(char const* path)
{
    int const result = __real_unlink(path);
    if (!result && replace_unlinked.load(std::memory_order_acquire) && replacement_target == path &&
        replace_unlinked.exchange(false, std::memory_order_acq_rel))
    {
        int const fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0)
        {
            constexpr char bytes[] = "replacement";
            (void)::write(fd, bytes, sizeof(bytes) - 1); ::close(fd);
        }
    }
    return result;
}
extern "C" ssize_t __real_pwrite(int, void const*, size_t, off_t);
extern "C" ssize_t __wrap_pwrite(int fd, void const* bytes, size_t count, off_t offset)
{
    if (std::this_thread::get_id() != producer_thread && hold_background_write.exchange(false, std::memory_order_acq_rel))
    {
        background_write_active.store(true, std::memory_order_release);
        background_write_started->set_value();
        if (background_write_release.wait_for(std::chrono::seconds(10)) != std::future_status::ready)
            background_write_timed_out.store(true, std::memory_order_release);
        background_write_active.store(false, std::memory_order_release);
    }
    if (fail_write.load(std::memory_order_acquire) && uint64_t(offset) >= fail_write_begin.load(std::memory_order_relaxed) &&
        uint64_t(offset) < fail_write_end.load(std::memory_order_relaxed) && fail_write.exchange(false, std::memory_order_acq_rel))
    { errno = EIO; return -1; }
    auto const result = __real_pwrite(fd, bytes, count, offset);
    if (result >= 0 && construction_write_observer) construction_write_observer(fd, count, offset);
    return result;
}
extern "C" int __real_lstat(char const*, struct stat*);
extern "C" int __wrap_lstat(char const* path, struct stat* info)
{
    bool const captured = background_check_after.load(std::memory_order_acquire) &&
        std::this_thread::get_id() != producer_thread && path == background_check_target;
    int const result = captured ? __real_lstat(path, info) : 0;
    if ((!captured || !result) && std::this_thread::get_id() != producer_thread && path == background_check_target &&
        hold_background_check.exchange(false, std::memory_order_acq_rel))
    {
        background_write_active.store(true, std::memory_order_release);
        background_write_started->set_value();
        if (background_write_release.wait_for(std::chrono::seconds(10)) != std::future_status::ready)
            background_write_timed_out.store(true, std::memory_order_release);
        background_write_active.store(false, std::memory_order_release);
    }
    return captured ? result : __real_lstat(path, info);
}
#endif

void test_producer_options()
{
    using namespace grow_controller_test;
    auto parse = [](std::initializer_list<char const*> options)
    {
        std::vector<char*> command;
        for (auto option : options) command.push_back(const_cast<char*>(option));
        return pos2gpu::parse_group_options(int(command.size()), command.data());
    };
    auto const defaults = parse({"grow", "group.gplot"});
    require(defaults.generation_overlap && defaults.generation_overlap_auto &&
        defaults.batch == defaults.max_members, "producer defaults do not allow admitted automatic work");
    require(!defaults.max_ram_set && !defaults.max_ram_limit && defaults.max_ram >= 16 * mib &&
        defaults.max_ram <= profile_detail::physical_memory(), "automatic RAM budget exceeds the host limit");
    for (auto const* cap : {"67108864", "34359738368"})
    {
        auto const limited = parse({"grow", "group.gplot", "--max-host-ram", cap});
        require(limited.max_ram_set && limited.max_ram == std::stoull(cap) &&
            limited.max_ram_limit == limited.max_ram, "explicit RAM cap was replaced by automatic memory detection");
    }
    auto const automatic = parse({"grow", "group.gplot", "--generation-overlap", "auto"});
    require(automatic.generation_overlap && automatic.generation_overlap_auto,
        "explicit automatic overlap differs from the default");
    auto const enabled = parse({"grow", "group.gplot", "--generation-overlap", "on", "--batch-members", "7"});
    require(enabled.generation_overlap && !enabled.generation_overlap_auto && enabled.batch == 7,
        "explicit producer overrides were not retained");
    auto const disabled = parse({"grow", "group.gplot", "--generation-overlap", "on", "--generation-overlap", "off"});
    require(!disabled.generation_overlap && !disabled.generation_overlap_auto,
        "explicit overlap off did not override an earlier request");
    bool rejected = false;
    try { (void)parse({"grow", "group.gplot", "--generation-overlap", "invalid"}); }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "unknown producer overlap policy was accepted");

    Arguments args;
    args.member_storage = "raw"; args.max_ram = 5 * mib;
    Backend backend; backend.generation_overlap = true;
    require(backend.admit_gpu_generation(args, mib, 5 * mib, 4 * mib) && !backend.generation_overlap,
        "automatic raw admission rejected a fitting borrowed GPU output");
    require(backend.admit_gpu_generation(args, 0, 5 * mib, 4 * mib) && !backend.generation_overlap,
        "backend reuse re-enabled overlap while borrowed output may be live");
    backend.generation_overlap = true; args.generation_overlap_auto = false;
    require(!backend.admit_gpu_generation(args, mib, 5 * mib, 4 * mib) && backend.generation_overlap,
        "explicit overlap silently changed to borrowed output");
    backend.generation_overlap = false;
    require(backend.admit_gpu_generation(args, mib, 5 * mib, 4 * mib),
        "explicit serial output failed exact borrowed admission");
    backend.generation_overlap = true; args.generation_overlap_auto = true;
    require(!backend.admit_gpu_generation(args, mib, 5 * mib, 4 * mib + 1),
        "borrowed fallback exceeded the RAM budget");
    backend.generation_overlap = true; args.member_storage = "compact";
    require(!backend.admit_gpu_generation(args, mib, 5 * mib, 4 * mib) && backend.generation_overlap,
        "compact generation incorrectly used a raw borrowed-output allowance");
    backend.generation_overlap = true; args.member_storage = "raw";
    require(backend.admit_gpu_generation(args, 0, 5 * mib, 4 * mib) && backend.generation_overlap,
        "exact owning output admission unnecessarily disabled overlap");
    require(backend.admit_gpu_generation(args, 0, 5 * mib, 4 * mib, 2 * mib, 2 * mib) && !backend.generation_overlap,
        "live headroom did not admit a fitting raw borrowed fallback");
    backend.generation_overlap = true;
    require(backend.admit_gpu_generation(args, 0, 5 * mib, 4 * mib, 3 * mib, 2 * mib) && backend.generation_overlap,
        "exact live owning headroom unnecessarily disabled overlap");
    uint64_t rejected_peak = 0;
    require(!backend.admit_gpu_generation(args, 0, 5 * mib, 4 * mib, 2 * mib - 1, 2 * mib, &rejected_peak) &&
            rejected_peak == 4 * mib,
        "live borrowed fallback exceeded available headroom");
    auto const limited = Backend::gpu_memory_error("compact", 26 * mib, 25 * mib, 2 * mib, mib);
    require(limited.find("GPU tier compact needs 1.00 MiB more") != std::string::npos &&
            limited.find("--max-host-ram allows (25.00 MiB configured)") != std::string::npos &&
            limited.find("2.00 MiB of additional host RAM and 1.00 MiB is available") != std::string::npos &&
            limited.find("Try --max-host-ram 27MiB") != std::string::npos &&
            limited.find("Free at least 1.00 MiB") != std::string::npos,
        "GPU rejection lost the tier, configured limit, or live memory shortfall");
    auto const close = Backend::gpu_memory_error("tiny", 7400 * mib + 1, 7400 * mib, 512 * mib, {});
    require(close.find("needs 1 B more") != std::string::npos &&
            close.find("Try --max-host-ram 7402MiB") != std::string::npos,
        "rounded GPU memory values hid the shortfall or left no room for resume");
    auto const live = Backend::gpu_memory_error("plain", 6 * mib, 7 * mib, 2 * mib, mib);
    auto const capped = Backend::gpu_memory_error("plain", 6 * mib, 5 * mib, 2 * mib, {});
    require(live.find("Try --max-host-ram") == std::string::npos && capped.find("is available") == std::string::npos &&
            capped.find("Free at least") == std::string::npos, "GPU rejection recommended changing an unrelated limit");
    backend.generation_overlap = true; args.generation_overlap_auto = false;
    require(!backend.admit_gpu_generation(args, 0, 5 * mib, 4 * mib, 2 * mib, 2 * mib) && backend.generation_overlap,
        "live headroom silently disabled explicit overlap");
    args.max_ram = 8 * mib; args.generation_overlap_auto = true; backend.generation_overlap = true;
    require(backend.admit_gpu_generation(args, 0, 8 * mib, 6 * mib) && backend.generation_overlap,
        "ordinary workspace did not admit the initial owning representation");
    require(backend.admit_gpu_generation(args, 2 * mib, 8 * mib, 6 * mib) && !backend.generation_overlap,
        "increased engine or retained-member workspace did not re-admit borrowed output");
    backend.generation_overlap = true; args.generation_overlap_auto = false;
    require(!backend.admit_gpu_generation(args, 2 * mib, 8 * mib, 6 * mib) && backend.generation_overlap,
        "increased workspace silently disabled explicit overlap");
    args.generation_overlap_auto = true;
    require(!backend.admit_gpu_generation(args, 0, 8 * mib, 6 * mib, uint64_t(0)),
        "exhausted live RAM was treated as unknown headroom");
    backend.generation_overlap = true;
    require(backend.admit_gpu_generation(args, 0, 8 * mib, 6 * mib, uint64_t(0), 6 * mib) && !backend.generation_overlap,
        "exhausted live RAM prevented reuse of an already resident borrowed output");
}

void test_destination_temporary()
{
    using namespace grow_controller_test;
    auto parse = [](std::initializer_list<char const*> options)
    {
        std::vector<char*> command;
        for (auto option : options) command.push_back(const_cast<char*>(option));
        return pos2gpu::parse_group_options(int(command.size()), command.data());
    };
    auto const defaults = parse({"grow", "group.gplot"});
    require(defaults.destination_temp == "on" && !defaults.destination_temp_set,
        "destination scratch was not enabled by default without explicit temporary directories");
    auto const separate = parse({"grow", "group.gplot", "--temp-dir", "scratch"});
    require(separate.destination_temp == "off" && !separate.destination_temp_set,
        "explicit temporary storage also enabled destination scratch by default");
    for (auto const& options : {std::initializer_list<char const*>{"grow", "group.gplot", "--temp-dir", "scratch", "--destination-temp", "on"},
        {"grow", "group.gplot", "--destination-temp", "on", "--temp-dir", "scratch"}})
    {
        auto const selected = parse(options);
        require(selected.destination_temp == "on" && selected.destination_temp_set && selected.temporary.size() == 1,
            "explicit destination scratch depended on temporary-directory argument order");
    }
    auto const capped = parse({"grow", "group.gplot", "--construction", "external", "--temp-capacity-bytes", "1048576"});
    require(capped.destination_temp == "on" && capped.temporary_capacity == mib,
        "default destination scratch did not support external construction or a temporary cap");
    auto const ssd = parse({"grow", "group.gplot", "--destination-temp", "ssd"});
    auto const hdd = parse({"grow", "group.gplot", "--destination-temp", "hdd"});
    auto const on = parse({"grow", "group.gplot", "--destination-temp", "on",
        "--construction", "external", "--temp-capacity-bytes", "1048576"});
    auto const off = parse({"grow", "group.gplot", "--destination-temp", "on", "--destination-temp", "off"});
    require(ssd.destination_temp == "ssd" && hdd.destination_temp == "hdd" && on.destination_temp == "on" &&
        on.temporary_capacity == mib && off.destination_temp == "off", "destination temporary options changed");
    bool rejected = false;
    try { (void)parse({"grow", "group.gplot", "--destination-temp", "auto"}); }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "unknown destination temporary policy was accepted");
    rejected = false;
    try { (void)parse({"grow", "group.gplot", "--destination-temp", "all"}); }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "obsolete destination temporary policy spelling was accepted");
    rejected = false;
    try { (void)parse({"grow", "group.gplot", "--destination-temp", "off", "--temp-capacity-bytes", "1048576"}); }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "temporary cap without enabled storage was accepted");

    std::vector<fs::path> roots;
    StorageDevice const fast{"fast-fs", {"nvme"}, true}, slow{"slow-fs", {"hdd"}, false, true},
        unknown{"unknown-fs", {}, false, false}, mixed{"mixed-fs", {"nvme", "hdd"}, false, false};
    add_destination_temporary(roots, defaults.destination_temp, "fast", fast);
    add_destination_temporary(roots, defaults.destination_temp, "slow", slow);
    require(roots == std::vector<fs::path>{"fast", "slow"}, "default policy omitted destination scratch");
    roots.clear();
    roots.emplace_back("explicit");
    for (auto const& [path, device] : std::array<std::pair<fs::path, StorageDevice>, 4>{
            std::pair{fs::path("fast"), fast}, {fs::path("slow"), slow}, {fs::path("unknown"), unknown},
            {fs::path("mixed"), mixed}})
        add_destination_temporary(roots, ssd.destination_temp, path, device);
    require(roots == std::vector<fs::path>{"explicit", "fast"},
        "SSD policy removed explicit storage or included rotating/unknown storage");
    std::vector<fs::path> rotating_roots;
    for (auto const& [path, device] : std::array<std::pair<fs::path, StorageDevice>, 4>{
            std::pair{fs::path("fast"), fast}, {fs::path("slow"), slow}, {fs::path("unknown"), unknown},
            {fs::path("mixed"), mixed}})
        add_destination_temporary(rotating_roots, hdd.destination_temp, path, device);
    require(rotating_roots == std::vector<fs::path>{"slow"},
        "HDD policy included nonrotating, mixed or unclassified storage");
    add_destination_temporary(roots, on.destination_temp, "slow", slow);
    add_destination_temporary(roots, on.destination_temp, "unknown", unknown);
    add_destination_temporary(roots, on.destination_temp, "fast", fast);
    add_destination_temporary(roots, off.destination_temp, "disabled", fast);
    require(roots == std::vector<fs::path>{"explicit", "fast", "slow", "unknown"},
        "on/off destination policy changed stable root selection or retained duplicates");
}

void metadata_options()
{
    auto parse = [](std::string_view action, std::initializer_list<char const*> options)
    {
        std::vector<char*> command;
        for (auto option : options) command.push_back(const_cast<char*>(option));
        return pos2gpu::parse_group_options(int(command.size()), command.data(), action);
    };
    auto const positional = parse("plan", {"plan", "--metadata-only", "saved.plan", "--json"});
    auto const preview = parse("plan", {"plan", "--metadata-only", "--from-plan", "saved.plan"});
    auto const private_job = parse("plan", {"plan", "--metadata-only", "--manifest", "private.plan"});
    require(positional.metadata_only && positional.plan_only && positional.directory_farm && positional.json &&
        positional.from_plan == preview.from_plan && !private_job.manifest.empty() &&
        !positional.automatic_compute && !private_job.farming_profile,
        "metadata inspection did not retain its read-only source scope");
    auto const joint = parse("plan", {"plan", "--assess-jobs", "first.plan", "second.plan", "--json"});
    require(joint.assess_jobs && joint.plan_only && joint.assessment_plans.size() == 2 &&
        joint.target.empty() && joint.destinations.empty() && !joint.automatic_compute && !joint.farming_profile,
        "joint assessment did not retain its read-only source scope");
    auto reject = [&](std::string_view action, std::initializer_list<char const*> options)
    {
        bool rejected = false;
        try { (void)parse(action, options); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, "metadata inspection accepted a live action or override");
    };
    reject("fill", {"fill", "--metadata-only", "saved.plan"});
    reject("grow", {"grow", "--metadata-only", "saved.gplot"});
    reject("plan", {"plan", "--metadata-only"});
    reject("plan", {"plan", "--metadata-only", "saved.plan", "another.plan"});
    reject("plan", {"plan", "--metadata-only", "--manifest", "private.plan", "saved.plan"});
    reject("plan", {"plan", "--metadata-only", "saved.plan", "--save-plan", "replacement.plan"});
    reject("plan", {"plan", "--metadata-only", "saved.plan", "--harvester", "local"});
    reject("plan", {"plan", "--metadata-only", "saved.plan", "--paths-from", "unread-list"});
    reject("plan", {"plan", "--metadata-only", "saved.plan", "--farming-cores", "1"});
    reject("fill", {"fill", "--assess-jobs", "saved.plan"});
    reject("plan", {"plan", "--assess-jobs"});
    reject("plan", {"plan", "--assess-jobs", "saved.plan", "--metadata-only"});
    reject("plan", {"plan", "--assess-jobs", "saved.plan", "--save-plan", "replacement.plan"});
    reject("plan", {"plan", "--assess-jobs", "saved.plan", "--harvester", "local"});
    reject("plan", {"plan", "--assess-jobs", "saved.plan", "--calibrate"});
    reject("fill", {"fill", "unread.plot2", "--replot-proof-solves", "1"});
    reject("plan", {"plan", "--calibrate", "unread.plot2", "--replot-proof-solves", "1"});
    reject("plan", {"plan", "--calibrate", "--calibration-worker", "unread.plot2", "--replot-structure-worker", "--replot-proof-solves", "1", "--json"});
#ifndef XCHPLOT2_GROUP_COMMANDS
    reject("plan", {"plan", "--calibrate", "not-read.gplot", "--json"});
    reject("plan", {"plan", "--calibrate", "--calibration-worker", "not-read.gplot", "--json"});
#endif
}

void temporary_admission(std::filesystem::path const& root, group_grow::Identity const& initial)
{
    using namespace grow_controller_test;
    auto directory = group_grow::ScratchRoot::inspect(root);
    directory.available_bytes = 128 * mib;
#ifdef GROW_TEST_WRAP_PWRITE
    {
        // Model a locator whose private records live next to the scratch,
        // with less free space there than at the plot destination.
        auto records = std::make_shared<FarmingMetadataDirectory>(root);
        records->path = root / "account records";
        fs::create_directory(records->path);
        records->account_pin = std::make_unique<farm::inventory_detail::RootHandle>(records->path);
        FarmingRun run;
        run.state.version = 9; run.state.manifest_reserved_bytes = 8 * mib;
        run.lanes.resize(1); run.lanes.front().manifest_charge = mib;
        run.available = run.metadata_writable = {1};
        run.metadata_directories.push_back(records);
        for (bool preview : {true, false})
        {
            std::array<uint64_t, 1> charges{mib};
            ScratchPool projected{std::vector{directory}, 0};
            auto& sample = group_farm_progress_test::progress_space;
            sample = {records->path, 1, 1};
            if (preview) run.reserve_scratch_records(projected, charges);
            else run.reserve_scratch_records(projected);
            require(sample.observations && !projected.available_for_output(0, directory),
                "scratch admission spent the free space needed on the account record volume");
            sample = {};
        }
    }
#endif
    group_grow::ScratchPool pool{std::vector{directory}, 0};
    require(pool.try_reserve_output(0, directory, directory.available_bytes), "joint output reservation failed");
    pool.seal_recovery();
    Arguments args; args.max_ram = 256 * mib; args.workers = 2; args.window = 65536;
    auto config = configuration(args, directory.available_bytes, mib);
    auto const grant = temporary_grant(pool, 0, root, identity_from(initial), 64, 1, config, false);
    require(grant && config.capacity_bytes < directory.available_bytes,
        "shared filesystem could not jointly admit final output and temporary contributions");
    uint64_t scratch = 0; for (auto const& part : grant->scratch) scratch += part.capacity_bytes;
    require(config.capacity_bytes + scratch <= directory.available_bytes,
        "joint output and scratch admission exceeded the shared filesystem");
    {
        auto selected = grant;
        CachedPublication cache;
        cache.key = "selected";
        cache.grant = CachedPublication::grant_shape(*selected);
        cache.workers[1] = config.workers; cache.batches[1] = 1;
        Construction writer(file_io::path_text(root / "cache-grant.gplot"), config, false, initial, "auto", std::move(selected));
        require(cache.matches(config.workers, 1, writer.external.get()),
            "moving the grant into the writer lost its publication history");
        selected = grant; selected->scratch.front().capacity_bytes--;
        cache.grant = CachedPublication::grant_shape(*selected);
        require(!cache.matches(config.workers, 1, writer.external.get()),
            "a different scratch grant inherited the writer's timings");
    }
    pool.release_scratch_after_cleanup(0);
    require(pool.try_reserve_output(0, root, directory.available_bytes),
        "ordinary handoff could not restore the original capacity after scratch cleanup");
    pool.cancel(0);

    // With few open readers a run can be written several times. The
    // working set still fits on disk, even when the write budget does not.
    auto const id = identity_from(initial);
    uint64_t const full = 128 * external_run_bound(id, 1);
    directory.device.drives.clear();
    directory.device.nonrotating = false;
    directory.available_bytes = 8 * full;
    ScratchPool limited{std::vector{directory}, 0};
    require(limited.try_reserve_output(0, directory, full), "limited output reservation failed");
    limited.seal_recovery();
    config = configuration(args, full, mib);
    config.scratch_writes = std::make_shared<ScratchWriteBudget>(2 * full);
    ScratchRefusal refusal{};
    auto choose = [&](bool automatic, uint16_t batch, bool preview = false)
    {
        return temporary_grant(limited, 0, root, id, 128, batch, config, automatic,
            &refusal, false, false, SIZE_MAX, false, false, preview);
    };
    require(choose(false, 1, true).has_value(), "explicit scratch could not start within its allowance");
    require(!choose(true, 1, true) && refusal == ScratchRefusal::write_limit &&
        !choose(true, 1) && refusal == ScratchRefusal::write_limit && config.capacity_bytes == full,
        "automatic scratch ignored repeated merge writes or shrank the destination to bypass the allowance");
    // Four resident batches need one set of writes, even when the grant
    // leaves room to hold the source and destination of a possible merge.
    config.scratch_writes = std::make_shared<ScratchWriteBudget>(full);
    require(choose(true, 32, true).has_value(), "preview charged a merge the final readers avoid");
    auto first = choose(true, 32);
    require(first && refusal == ScratchRefusal::none && config.scratch_writes->remaining() == full,
        "four runs that pack directly were refused or a preview charged the write allowance");
    auto const wide = external_staging_writes(id, config, *first, 0, 128, 32, 0, true);
    auto const narrow = external_staging_writes(id, config, *first, 0, 128, 1, 0, true);
    require(wide > 4 * external_run_bound(id, 32) && wide <= full &&
        external_staging_writes(id, config, *first, 0, 128, 32, 0, false) > full,
        "direct scratch estimate lost the checkpoint overhead or discounted incoming worker runs");
    require(limited.admit_writes(0, wide, true) && !limited.admit_writes(0, narrow, true) &&
        first->write_forecast->remaining() == wide && narrow > 2 * full,
        "RAM pressure changed the batch without repricing its scratch traffic");
    require(limited.try_reserve_output(1, directory, full), "second output reservation failed");
    auto second = [&](bool automatic, bool preview = false)
    {
        return temporary_grant(limited, 1, root, id, 128, 32, config, automatic,
            &refusal, false, false, SIZE_MAX, false, false, preview);
    };
    require(!second(true, true) && refusal == ScratchRefusal::write_limit &&
        !second(true) && refusal == ScratchRefusal::write_limit &&
        !second(false) && refusal == ScratchRefusal::write_limit && config.scratch_writes->remaining() == full,
        "concurrent outputs spent the same scratch allowance");
    limited.release_scratch_after_cleanup(0);
    require(second(true).has_value(), "unused write forecast survived scratch cleanup");
    limited.release_scratch_after_cleanup(1);

    // Charge real writes once. After the first writer makes progress the two
    // jobs should still fit exactly as they did at admission.
    require(first->write_forecast && first->write_forecast->remaining(), "scratch grant lost its write forecast");
    auto const estimate = first->write_forecast->remaining();
    config.scratch_writes = std::make_shared<ScratchWriteBudget>(2 * estimate, true);
    first = choose(true, 32);
    require(first && first->write_forecast && second(true, true), "spare scratch write credit could not be shared");
    auto const spent = estimate / 2;
    config.scratch_writes->claim(spent);
    first->write_forecast->written.fetch_add(spent);
    first->write_forecast->revise(estimate);
    require(!second(true, true) && refusal == ScratchRefusal::write_limit,
        "a provisional group extension did not reserve its remaining writes");
    first->write_forecast->revise(estimate - spent);
    require(second(true) && config.scratch_writes->remaining() == 2 * estimate - spent,
        "scratch progress was counted as both pending and spent");
    limited.release_scratch_after_cleanup(0);
    limited.cancel(1);
    config.scratch_writes = std::make_shared<ScratchWriteBudget>(full, true);
    require(!choose(true, 1) && refusal == ScratchRefusal::write_limit && config.capacity_bytes == full,
        "a daily write allowance shrank the target to fit a smaller workspace");
    limited.cancel(0);
}

void replot_external_projection(fs::path const& directory, group_grow::Identity const& initial)
{
    using namespace grow_controller_test;
    Arguments args; args.max_ram = 256 * mib; args.workers = 2; args.batch = 4;
    args.construction = "external"; args.window = 65536; args.headroom = 0;
    auto const requested = identity_from(initial); auto target = group_grow::ScratchRoot::inspect(directory);
    target.available_bytes = 2 * 1024 * mib;
    auto const capacity = sum(canonical_bound(requested, 4), args.max_ram);
    ReplotWorkingSet preview;
    require(replot_external_capacity(args, requested, 4, capacity, directory / "projection.gplot", {target}, target, 0,
        false, {}, {}, 0, {}, &preview),
        "ordinary scratch policy could not admit a projected external migration");
    require(preview.member_ram && preview.member_ram < args.max_ram && preview.scratch && preview.scratch < target.available_bytes,
        "admitted external construction lost its RAM or scratch reservation");
    auto const fresh_root = directory / "fresh-private-external-projection"; fs::create_directory(fresh_root);
    ReplotReview destinations;
    for (auto const& path : {directory, fresh_root})
    { FarmingDirectory output; output.directory = file_io::path_text(path); destinations.farm.directories.push_back(output); }
    auto shared = args; shared.destination_temp = "on";
    require(replot_temporary(shared, destinations) == std::vector<fs::path>{directory, fresh_root},
        "migration scratch omitted a permitted destination other than the active output");
    shared.destination_temp = "off"; shared.temporary = {fresh_root / "."};
    auto const explicit_roots = replot_temporary(shared, destinations);
    require(explicit_roots.size() == 1 && fs::equivalent(explicit_roots.front(), fresh_root),
        "migration scratch ignored explicit roots or enabled unpermitted destinations");
    auto fresh = group_grow::ScratchRoot::inspect(fresh_root); fresh.available_bytes = target.available_bytes;
    auto const stage = migration_stage_path(fresh_root, std::string(64, 'a'), 0, false);
    require(replot_external_capacity(args, requested, 4, capacity, stage, {fresh}, fresh, 0, true) &&
        fs::is_empty(fresh_root), "fresh external projection required or created a private construction namespace");
    bool strict = false;
    try { (void)replot_external_capacity(args, requested, 4, capacity, stage, {fresh}, fresh, 0); }
    catch (std::runtime_error const&) { strict = true; }
    require(strict && fs::is_empty(fresh_root), "runtime external inspection ignored a missing construction parent");
    {
        FarmingMetadataDirectory metadata(fresh_root); metadata.create(); metadata.require_fresh();
        require(replot_external_capacity(args, requested, 4, capacity, stage, {fresh}, fresh, 0, true) &&
            fs::is_empty(metadata.path) && !fs::exists(stage.parent_path()),
            "external projection populated an empty metadata ancestor");
    }
    auto empty = target; empty.available_bytes = 0;
    require(!replot_external_capacity(args, requested, 4, capacity, directory / "projection.gplot", {empty}, empty, 0),
        "external migration admitted scratch/output without actual or reviewed prospective space");
    auto missing_output = target; missing_output.available_bytes = 0;
    require(!replot_external_capacity(args, requested, 4, capacity, directory / "projection.gplot", {target}, missing_output, 0),
        "scratch alias multiplied projected filesystem space");
    auto changed = target; ++changed.directory_inode;
    bool refused = false;
    try { (void)replot_external_capacity(args, requested, 4, capacity, directory / "projection.gplot", {changed}, changed, 0); }
    catch (std::runtime_error const&) { refused = true; }
    require(refused, "projected scratch admission accepted a changed native directory");
    auto capped = args; capped.temporary_capacity = 1;
    require(!replot_external_capacity(capped, requested, 4, capacity, directory / "projection.gplot", {target}, target, 0),
        "projected external migration ignored the ordinary scratch cap");
    // Early retirement uses this same projection before claiming sources.
    auto const sibling = directory / "sibling-external-projection"; fs::create_directory(sibling);
    auto second = group_grow::ScratchRoot::inspect(sibling);
    fresh.device.filesystem = "dataset-a"; second.device.filesystem = "dataset-b";
    second.available_bytes = fresh.available_bytes;
    auto const minimum = sum(canonical_bound(requested, 1),
        product(PlotGroupFile::getChunkCountForK(uint8_t(requested.params.get_k())), 8));
    auto fits = [&](uint64_t available)
    {
        fresh.backing = second.backing = {{"shared pool", available}};
        return replot_external_capacity(args, requested, 4, capacity, directory / "projection.gplot", {fresh, second}, target, 0);
    };
    require(!fits(minimum - 1) && fits(minimum + fresh.alignment),
        "projected migration counted the same scratch backing twice or rejected a fitting grant");
}
void replot_preview_models(fs::path const& directory, group_grow::Identity const& initial)
{
    using namespace grow_controller_test;
    Arguments args; args.max_ram = 512 * mib; args.workers = 2; args.window = 65536;
    auto live = std::make_shared<CodecScheduler>(unsigned(args.workers));
    auto preview = std::make_shared<CodecScheduler>(unsigned(args.workers), CodecScheduler::Execution::preview);
    auto const executing = configuration(args, 128 * mib, mib, live, replot_preview_encoder(args, live));
    auto const modeled = configuration(args, 128 * mib, mib, preview, replot_preview_encoder(args, preview));
    ExternalConfig scratch; scratch.scratch.push_back({directory.string(), 128 * mib}); scratch.segment_bytes = mib;
    for (uint8_t k : {18, 28}) for (uint16_t batch : {1, 4})
    {
        require(Engine::memory_bytes(k, executing, batch) == Engine::memory_bytes(k, modeled, batch) &&
            MergeEngine::memory_bytes(k, executing, batch) == MergeEngine::memory_bytes(k, modeled, batch) &&
            StagingEngine::memory_bytes(k, executing, batch) == StagingEngine::memory_bytes(k, modeled, batch) &&
            ExternalEngine::memory_bytes(k, executing, scratch, batch) == ExternalEngine::memory_bytes(k, modeled, scratch, batch),
            "read-only migration scheduler changed an engine memory model");
        for (auto phase : {ExternalEngine::MemoryPhase::staging, ExternalEngine::MemoryPhase::packing, ExternalEngine::MemoryPhase::publication})
            require(ExternalEngine::phase_memory_bytes(k, executing, scratch, phase, batch) ==
                ExternalEngine::phase_memory_bytes(k, modeled, scratch, phase, batch), "read-only migration scheduler changed recovery phase memory");
    }
    auto const requested = identity_from(initial);
    for (auto const* engine : {"incremental", "merged", "staged", "external"})
    {
        args.construction = engine;
        require(prefetch_memory(args, requested, executing, 1, true, scratch) == prefetch_memory(args, requested, modeled, 1, true, scratch),
            "read-only migration preview changed drive-specific prefetch admission");
    }
}
void scratch_history_recovery(fs::path const& root)
{
    using namespace std::chrono;
    using Budget = ScratchWriteBudget;
    static Budget::Clock::time_point now{};
    auto const wall = system_clock::time_point(hours(240));
    Budget expired(200, true, [] { return now; });
    expired.bind("test", {{Budget::Minute(hours(216)), 101}, {Budget::Minute(hours(239)), 19}}, {}, wall);
    require(expired.remaining() == 80, "history credited an incomplete minute on resume");
    now += minutes(1);
    require(expired.remaining() == 181, "previous process's writes did not expire");

    auto const state = root / "account";
    auto const child = ::fork();
    require(child >= 0, "failed to fork daily scratch test");
    if (!child) try
    {
        require(::setenv("XDG_STATE_HOME", state.c_str(), 1) == 0, "cannot isolate scratch test");
        uint64_t const limit = uint64_t(1) << 30;
        auto open = [&](std::string const& id, bool preview, uint64_t amount) {
            auto budget = std::make_shared<Budget>(amount, true);
            scratch_history::attach(budget, id, preview);
            return budget;
        };
        auto restore = [&](std::string const& id, bool preview) {
            std::shared_ptr<Budget> budget;
            scratch_history::attach(budget, id, preview);
            return budget;
        };
        require(!restore("job", false) && !fs::exists(state), "unrestricted job created scratch state");
        require(open("job", true, limit)->remaining() == limit && !fs::exists(state), "preview created a usage record");
        {
            auto live = open("job", false, limit);
            require(restore("job", true)->remaining() == limit, "daily limit was not saved before the first write");
            bool blocked = false;
            try { open("job", false, limit); } catch (ScratchWriteLimit const&) { blocked = true; }
            require(blocked, "second writable daily allowance for the same job");
            auto const at = live->claim(4096);
            live->refund(1024, at);
            require(restore("job", true)->remaining() == limit - (256u << 20), "advance was not durable");
            require(!restore("other", true), "usage followed an unrelated job");
        }
        require(restore("job", false)->remaining() == limit - 3072, "clean shutdown lost the returned allowance");
        require(!open("job", true, 2048)->remaining() && restore("job", true)->limit == limit, "preview changed the daily limit");
        require(!open("job", false, 2048)->remaining(), "lowering a daily limit underflowed");
        require(restore("job", true)->limit == 2048, "a writer with no credit forgot the lowered limit");
        auto const legacy_key = stream_state::digest("legacy");
        auto const legacy = farm_metadata_detail::account_state_directory(fs::path("scratch-writes") / legacy_key, true) / "daily";
        auto const minute = floor<minutes>(system_clock::now().time_since_epoch()).count();
        auto const body = "xchplot2-scratch-1 " + legacy_key + '\n' + std::to_string(minute) + " 512\n";
        stream_state::atomic_save(legacy, stream_state::digest(body) + '\n' + body);
        bool missing_limit = false;
        try { restore("legacy", false); } catch (ScratchWriteLimit const&) { missing_limit = true; }
        require(missing_limit, "unknown daily limit resumed as unrestricted");
        require(open("legacy", false, limit)->remaining() == limit - 512, "old usage was lost on upgrade");
        require(restore("legacy", true)->remaining() == limit - 512, "upgrade lost the limit");
        auto live = open("job", false, limit);
        live->claim(512);
        std::_Exit(0); // No destructors. The next process must still honor this reservation.
    }
    catch (std::exception const& error) { std::cerr << error.what() << '\n'; std::_Exit(1); }
    int status = 0;
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status), "daily allowance child failed");
    auto const key = stream_state::digest("job");
    auto const path = state / "xchplot2" / "scratch-writes" / key / "daily";
    auto const saved = scratch_history::read(path, key);
    require(saved.limit == (1u << 30), "abrupt exit reset the daily limit");
    uint64_t bytes = 0;
    for (auto const& entry : saved.history) bytes += entry.second;
    require(bytes == (256u << 20) + 3072, "abrupt exit reset the daily allowance");
    stream_state::atomic_save(path, "damaged");
    bool refused = false;
    try { scratch_history::read(path, key); } catch (std::runtime_error const&) { refused = true; }
    require(refused, "damaged scratch record granted fresh credit");
}
void replot_diagnostics()
{
    using namespace grow_controller_test; using namespace farm;
    Admission paused; paused.assessment.reasons = {"capacity-exceeded:cpu"};
    Margin margin; margin.resource = "cpu"; margin.capacity = 2; margin.occupied_units = 3; paused.assessment.margins = {margin};
    auto const reason = replot_pause_reason(paused, true);
    require(reason.find("capacity-exceeded:cpu") != reason.npos && reason.find("declared capacity=2") != reason.npos &&
        reason.find("occupied=3") != reason.npos, "resource pause lost its existing cause or declared margin");
    paused.assessment.reasons = {"observed-headroom-exceeded:memory:owner"};
    auto const notice = replot_pause_reason(paused);
    require(notice.find("RAM") != notice.npos && notice.find("automatic") != notice.npos &&
        notice.find("headroom-exceeded") == notice.npos, "ordinary memory pause needs an actionable explanation");
    paused.required_free_ram = 1536ull << 20;
    paused.available_ram = 1ull << 30;
    auto const shortage = replot_pause_reason(paused);
    require(shortage.find("512.00 MiB more RAM") != shortage.npos && shortage.find("1.00 GiB") != shortage.npos &&
        shortage.find("1.50 GiB") != shortage.npos && shortage.find("automatic") != shortage.npos,
        "a memory pause did not explain the live shortfall and what to do");
    paused.assessment.reasons = {"degraded-farming-response"};
    require(replot_pause_reason(paused).find("lookups") != std::string::npos &&
        replot_pause_reason(paused).find("degraded-farming-response") == std::string::npos &&
        replot_pause_reason(paused, true).find("degraded-farming-response") != std::string::npos,
        "slow lookup pause needs a clear default and a verbose reason code");
    paused.assessment.reasons = {std::string(4096, '\n')};
    require(replot_pause_reason(paused, true).size() < 1024 && replot_pause_reason(paused, true).find('\n') == std::string::npos,
        "resource diagnostics escaped their bounded single-line form");
    require(replot_diagnostic_label(std::string(95, 'x') + "\xc3\xa9-tail") == json_string(std::string(95, 'x') + "..."),
        "bounded diagnostic label split a Unicode character");
    require(replot_unload_reason("RPC failure with private-memo-must-never-be-logged").find("private-memo") == std::string::npos &&
        replot_unload_reason("config changed: private-memo-must-never-be-logged").find("private-memo") == std::string::npos,
        "source-unload diagnostics exposed arbitrary adapter exception text");
    paused.assessment.reasons.clear();
    require(replot_pause_reason(paused).find("recovery") != std::string::npos, "recovery hysteresis pause has no diagnostic cause");
}

// Exercise actual controller lifecycle with synthetic known drive identities;
// production topology discovery has no test override.
void test_construction_history(std::filesystem::path const& root, group_grow::Members members,
    group_grow::Identity const& initial, group_grow::Config config)
{
    using namespace grow_controller_test;
    Arguments args;
    args.backend = "cpu"; args.member_storage = "raw";
    args.max_ram = 536870912; args.batch = 1; args.workers = 2;
    args.window = config.window_bytes = mib;
    args.checkpoint_bytes = config.checkpoint_bytes = 16 * mib;
    config.capacity_bytes = 256 * mib; config.memory_limit_bytes = args.max_ram - mib;
    group_grow::ConstructionHistories histories(4);
    group_grow::ConstructionContext context{{"history-test-drive"}, initial.header.k, initial.header.strength, initial.header.meta_group,
        initial.memo.size(), args.max_ram, args.window, args.checkpoint_bytes, config.codec_bytes,
        config.workers, false, config.io_overlap, config.release_cache};
    auto source = histories.find(context);
    Backend backend;
    auto const requested = identity_from(initial);
    auto select = [&](Construction& engine, Arguments const& options, uint64_t retained = 0)
    {
        uint64_t const reserved = engine.memory_bytes(1, false), fixed = sum(reserved, mib);
        Producer producer{requested, nullptr, backend, options, options.max_ram, fixed, fixed};
        return automatic_selection(engine, producer, 64, 1, reserved, retained, 0, true);
    };
    Construction first((root / "history-first").string(), config, false, initial, "auto");
    first.attach_history(source); first.confirm_identity();
    require(!select(first, args) && !first.can_select(), "first group bypassed conservative initial construction");
    require(first.append(members.subspan(0, 1)).accepted, "first history append did not fit");
    auto const prefix_writes = first.destination_writes();
    first.select_merged();
    require(prefix_writes.written_bytes && first.destination_writes().written_bytes >= prefix_writes.written_bytes,
        "ordinary destination writes disappeared at the merge handoff");
    for (size_t i = 1; i < members.size(); ++i)
        require(first.append(members.subspan(i, 1)).accepted, "history contribution did not fit");
    auto const published = first.finish();
    auto const completed = source->snapshot();
    require(completed.count && completed.contributions.count && completed.packing.count &&
        completed.layout.count && completed.shapes.count,
        "completed construction omitted append, packing, layout or canonical evidence");

    // Retain the real completed work/call counts and canonical shape above.
    // Like construction_selection(), make the policy decision independent of
    // scheduler, filesystem-cache and sanitizer timing: unit byte/codec rates,
    // no sync delay. The subsequent handoffs and publication still perform I/O.
    {
        std::lock_guard lock(source->mutex);
        auto timing = [](group_grow::ConstructionSamples& samples)
        {
            for (size_t i = 0; i < samples.count; ++i)
            {
                auto& sample = samples.samples[i];
                sample.read_ns = sample.read_bytes; sample.write_ns = sample.written_bytes;
                sample.sync_ns = sample.decode_ns = 0;
                sample.codec_ns = uint64_t(std::ceil(sample.codec_bytes / std::max(1u, sample.workers)));
                sample.elapsed_ns = sample.read_ns + sample.write_ns + sample.codec_ns;
            }
        };
        timing(source->history); timing(source->history.contributions);
        timing(source->history.packing); timing(source->history.layout);
    }

    Construction next((root / "history-next").string(), config, false, initial, "auto");
    next.attach_history(source); next.confirm_identity();
    auto const selected = select(next, args);
    require(selected && selected->merged && next.can_select(),
        "a later compatible group could not select merged construction before its first append");
    auto explicit_args = args; explicit_args.window_set = explicit_args.checkpoint_set = true;
    if (auto constrained = select(next, explicit_args))
        require(constrained->config.window_bytes == config.window_bytes &&
            constrained->config.checkpoint_bytes == config.checkpoint_bytes,
            "inherited observations overrode explicit I/O constraints");

    // Slow flushes justify longer HDD transactions without reserving more
    // RAM or changing another writer's retained grant. Unknown media and
    // explicit checkpoint requests keep their existing bounds.
    {
        auto hdd_args = args; auto hdd_config = config;
        hdd_args.window = hdd_config.window_bytes = 16 * mib;
        hdd_args.checkpoint_bytes = hdd_config.checkpoint_bytes = 256 * mib;
        hdd_config.capacity_bytes = 96 * 1024 * mib;
        Construction hdd((root / "history-hdd-tuning").string(), hdd_config, false, initial, "incremental");
        hdd.confirm_identity(); hdd.known_storage = true; hdd.nonrotating = false;
        group_grow::ConstructionSample sample;
        sample.read_bytes = sample.written_bytes = 512 * mib;
        sample.read_ns = sample.write_ns = sample.codec_ns = 1000000000;
        sample.syncs = 100; sample.sync_ns = 900000000000;
        sample.elapsed_ns = sample.sync_ns + sample.read_ns + sample.write_ns + sample.codec_ns;
        sample.codec_bytes = 1024 * mib; sample.workers = config.workers;
        sample.member_bytes = 1024 * mib; sample.chunk_bytes = 512 * 1024;
        hdd.history.add(sample); hdd.history.shapes.add(sample);
        uint64_t const reserved = hdd.memory_bytes(1, false);
        auto const tuned = select(hdd, hdd_args, reserved);
        require(tuned && !tuned->merged && tuned->config.checkpoint_bytes > hdd_args.checkpoint_bytes &&
            tuned->config.checkpoint_bytes <= 1024 * mib && tuned->engine_bytes == reserved &&
            tuned->config.window_bytes == hdd_config.window_bytes,
            "HDD checkpoint tuning lost its window or another writer's memory grant");
        hdd_args.checkpoint_set = true;
        auto const fixed = select(hdd, hdd_args, reserved);
        require(fixed && fixed->config.checkpoint_bytes == hdd_args.checkpoint_bytes,
            "HDD tuning changed an explicit checkpoint interval");
        hdd_args.checkpoint_set = false; hdd.known_storage = false;
        auto const unknown = select(hdd, hdd_args, reserved);
        require(unknown && unknown->config.checkpoint_bytes <= hdd_args.checkpoint_bytes,
            "unknown storage inherited an HDD checkpoint interval");
    }
    next.retune(selected->config); next.select_merged();
    require(next.append(members).accepted, "empty merged handoff lost exact append admission");
    auto const inherited = next.finish();
    require(inherited.final_bytes == published.final_bytes && inherited.members == published.members,
        "inherited construction changed the published group");
    auto contents = [](fs::path const& path)
    { auto in = input(path.string()); return std::vector<uint8_t>{std::istreambuf_iterator<char>(in), {}}; };
    require(contents(root / "history-first") == contents(root / "history-next"),
        "inherited construction changed ordinary v2 bytes");

    auto const limited_path = root / "history-capacity";
    {
        Construction bounded(limited_path.string(), config, false, initial);
        bounded.attach_history(source); bounded.confirm_identity();
        require(bounded.append(members).accepted, "capacity history fixture did not fit");
        bounded.finish();
    }
    auto tight = config; tight.capacity_bytes = fs::file_size(limited_path);
    {
        Construction bounded(limited_path.string(), tight, true, initial);
        bounded.attach_history(source); bounded.confirm_identity();
        auto const before = source->snapshot();
        auto const refused = bounded.append(members.subspan(0, 1));
        auto const after = source->snapshot();
        require(!refused.accepted && after.count == before.count &&
            after.contributions.count == before.contributions.count &&
            bounded.finish().members == members.size() && contents(limited_path) == contents(root / "history-first"),
            "capacity rejection trained a successful batch or changed the completed prefix");
    }

    auto narrow = config; narrow.capacity_bytes = 4 * mib;
    {
        auto const path = root / "history-retired-capacity";
        fs::copy_file(limited_path, path);
        uint64_t const metadata = 4096;
        bool rejected = false;
        try
        {
            Construction bounded(path.string(), tight, true, initial, "incremental", {}, metadata);
            bounded.confirm_identity();
        }
        catch (std::runtime_error const&) { rejected = true; }
        require(rejected && contents(path) == contents(limited_path),
            "retired metadata bypassed capacity admission or changed a rejected output");
        auto admitted = tight; admitted.capacity_bytes += metadata;
        Construction bounded(path.string(), admitted, true, initial, "incremental", {}, metadata);
        bounded.confirm_identity();
        auto const finished = bounded.finish();
        require(finished.peak_file_bytes == admitted.capacity_bytes && finished.workspace_bytes == metadata,
            "retired metadata disappeared from idle construction accounting");
        bounded.resize_capacity(config.capacity_bytes + metadata);
        auto const appended = bounded.append(members.subspan(0, 1));
        require(appended.accepted && appended.result.workspace_bytes >= metadata &&
            appended.result.peak_file_bytes <= config.capacity_bytes + metadata &&
            bounded.config.capacity_bytes == config.capacity_bytes,
            "capacity expansion reused space occupied by retired metadata");
    }
    {
        Construction fallback((root / "history-empty-fallback").string(), narrow, false, initial, "auto");
        fallback.attach_history(source); fallback.confirm_identity(); fallback.select_merged();
        auto const before = source->snapshot();
        auto const accepted = fallback.append(members.subspan(0, 1));
        auto const after = source->snapshot();
        require(accepted.accepted && !fallback.is_staging() && fallback.automatic_fallbacks == 1 &&
            after.contributions.count == before.contributions.count && fallback.finish().members == 1,
            "empty inherited construction could not fall back to exact ordinary admission");
    }

    // Saved zero-byte owners keep their inode when closed. Both handoffs
    // must accept that same inode without opening an unrelated replacement.
    auto const retained_path = root / "history-retained-empty";
    { std::ofstream file(retained_path); }
    Construction retained(retained_path.string(), narrow, true, initial, "auto");
    retained.attach_history(source); retained.confirm_identity(); retained.select_merged();
    require(retained.append(members.subspan(0, 1)).accepted && !retained.is_staging() &&
        retained.automatic_fallbacks == 1 && retained.finish().members == 1,
        "retained empty construction could not hand off or fall back through its saved inode");

#ifdef GROW_TEST_WRAP_PWRITE
    // Inject the replacement exactly after the old owner's unlink, for both
    // minimum-reserve and contribution-admission rejection of an empty merge.
    for (uint64_t capacity : {2 * config.window_bytes, 4 * config.window_bytes})
    {
        auto const path = root / ("history-fallback-replacement-" + std::to_string(capacity));
        auto cfg = config; cfg.capacity_bytes = capacity;
        Construction replaced(path.string(), cfg, false, initial, "auto");
        replaced.attach_history(source); replaced.confirm_identity(); replaced.select_merged();
        replacement_target = path.string(); replace_unlinked.store(true);
        bool rejected = false;
        try { replaced.append(members.subspan(0, 1)); } catch (std::exception const&) { rejected = true; }
        bool const injected = !replace_unlinked.exchange(false);
        std::string const expected = "replacement";
        require(rejected && injected && contents(path) == std::vector<uint8_t>(expected.begin(), expected.end()),
            "empty merge fallback adopted or removed a replacement after close");
    }
#endif

    // A replacement path survives closing the old empty inode, so the fresh
    // merge open must fail exclusively without adopting or deleting that file.
    auto const conflict = root / "history-conflict";
    Construction replaced(conflict.string(), config, false, initial, "auto");
    replaced.attach_history(source); replaced.confirm_identity();
    fs::rename(conflict, root / "history-original-empty");
    { std::ofstream file(conflict); file << "replacement"; }
    auto const replacement = contents(conflict);
    bool rejected = false;
    try { replaced.select_merged(); } catch (std::exception const&) { rejected = true; }
    require(rejected && contents(conflict) == replacement,
        "empty construction handoff adopted or removed a replacement target");

    // The normal same-drive writer serializes appends while an idle destination
    // can inspect shared evidence. Histories therefore need their own lock.
    context.drives = {"history-live-drive"}; auto live_source = histories.find(context);
    Construction live_first((root / "history-live-first").string(), config, false, initial);
    Construction live_next((root / "history-live-next").string(), config, false, initial);
    live_first.attach_history(live_source); live_next.attach_history(live_source);
    live_first.confirm_identity(); live_next.confirm_identity();
    group_grow::OrderedWriter writer([] {});
    auto writing = writer.submit([&] { require(live_first.append(members).accepted, "live history append did not fit"); });
    while (writing.wait_for(std::chrono::seconds(0)) != std::future_status::ready) live_next.refresh_history();
    writing.get();
    auto following = writer.submit([&] { require(live_next.append(members).accepted, "second live history append did not fit"); });
    following.get();
    require(live_source->snapshot().count == 2, "same-drive destinations lost completed writer observations");

#ifdef GROW_TEST_WRAP_PWRITE
    context.drives = {"history-failed-drive"}; auto failed_source = histories.find(context);
    auto const failed_path = root / "history-failed";
    {
        Construction failed(failed_path.string(), config, false, initial, "merged");
        failed.attach_history(failed_source); failed.confirm_identity();
        require(failed.append(members).accepted, "failed-finalization fixture did not fit");
        auto const before = failed_source->snapshot();
        fail_write_begin.store(0); fail_write_end.store(UINT64_MAX); fail_write.store(true);
        bool failed_finish = false;
        try { failed.finish(); } catch (std::exception const&) { failed_finish = true; }
        fail_write.store(false);
        auto const after = failed_source->snapshot();
        require(failed_finish && !after.packing.count && !after.layout.count && !after.shapes.count &&
            after.contributions.count == before.contributions.count,
            "failed finalization trained successful construction evidence");
    }
    {
        Construction resumed(failed_path.string(), config, true, initial, "incremental");
        resumed.attach_history(failed_source); resumed.confirm_identity();
        require(resumed.is_staging(), "requested construction overrode the saved recovery protocol");
        auto const recovered = resumed.finish(); auto const after = failed_source->snapshot();
        require(recovered.members == members.size() && !after.packing.count && !after.layout.count && !after.shapes.count &&
            contents(failed_path) == contents(root / "history-first"),
            "recovery trained incomplete phase timings or changed canonical output");
    }
#endif
}

Identity identity()
{
    Identity result;
    result.header.magic = PlotGroupFile::MAGIC; result.header.version = PlotGroupFile::FORMAT_VERSION;
    result.header.group_id = PlotGroupId(std::string(64, 'a')); result.header.k = 18; result.header.strength = 2;
    result.memo = {0, 17, 255}; result.header.memo_length = uint8_t(result.memo.size());
    result.header.chunk_index_offset = sizeof(Header) + result.memo.size(); return result;
}
Config configuration()
{
    Config result;
    result.capacity_bytes = 64ull * 1024 * 1024; result.window_bytes = 32768;
    result.checkpoint_bytes = 65536; result.codec_bytes = 8ull * 1024 * 1024;
    result.workers = 2; result.io_overlap = false;
    result.memory_limit_bytes = std::max(Engine::memory_bytes(18, result, 16), MergeEngine::memory_bytes(18, result, 16));
    return result;
}
void native_cpu_fragment_order()
{
    // Exercise the production bucket geometry without allocating a full
    // k28 member. Most bins are empty, one has a single fragment, and the
    // last spans several linked blocks on both lanes.
    using pos2gpu::cpu::Layout;
    std::vector<Layout> layouts{Layout::low_memory(3)};
    for (auto k : {18u, 22u, 24u, 28u}) for (bool large : {false, true}) layouts.emplace_back(k, 2, large);
    for (auto const& layout : layouts)
    {
        auto const k = layout.k;
        auto const bits = 2 * k - layout.bucket_bits;
        auto const mask = (uint64_t{1} << bits) - 1;
        auto const base = uint64_t(layout.buckets - 1) << bits;
        std::vector<uint64_t> expected{mask, base - 1};
        for (unsigned region = 1; region < layout.fragment_regions(); ++region)
        {
            auto const boundary = uint64_t(region * layout.buckets / layout.fragment_regions()) << bits;
            expected.push_back(boundary - 1);
            expected.push_back(boundary);
        }
        for (uint64_t i = 0; i < 4096; ++i)
            expected.push_back(base | (i % 17 ? (i * 0x9e3779b97f4a7c15ULL) & mask : mask));
        auto input = [&] {
            pos2gpu::cpu::detail::RowPool pool(layout);
            auto rows = std::make_unique<pos2gpu::cpu::detail::Fragments>(layout);
            for (size_t i = 0; i < expected.size(); ++i)
                rows->append(pool, unsigned(i % layout.lanes), expected[i]);
            return pos2gpu::cpu::FragmentBuckets(layout, std::move(rows));
        };
        auto collected = input(), streamed = input();
        // Leave just enough sort space for the last bin, then one row
        // less. No window may silently overrun the destination grant.
        auto const exact = layout.sort_budget() - 4096 * 2 * sizeof(uint64_t);
        require(streamed.destination_window(exact) == 1 &&
            !streamed.destination_window(exact + 2 * sizeof(uint64_t)),
            "a skewed CPU output did not shrink or reject its compact window");
        const auto encoder = layout.sort_budget() - 4096 * 80;
        require(streamed.destination_window(encoder, mask + 1, 64) == 1 &&
            !streamed.destination_window(encoder + 1, mask + 1, 64) &&
            !streamed.destination_window(encoder, 2 * (mask + 1), 64),
            "CPU writer split a file chunk or exceeded the encoding allowance");
        std::sort(expected.begin(), expected.end());
        require(collected.collect({}) == expected, "CPU fragment collection changed order or multiplicity");
        std::vector<uint64_t> actual;
        streamed.visit(streamed.window_bins(), {}, [&](auto block) { actual.insert(actual.end(), block.begin(), block.end()); });
        require(actual == expected, "CPU fragment windows differ from a full sort");
        if (layout.dense)
        {
            // Exercise two packers and one hash lane after a short window
            // has left a partial word. Keep duplicates across the split.
            expected.insert(expected.end(), 3 * compact_words_per_lane, base | mask);
            auto buckets = input();
            MemberBatchHash hash(1);
            auto packed = compact_cpu_windows(buckets, uint8_t(k), &hash, {});
            require(packed && packed->compact(), "dense CPU windows were not packed");
            Members const result(&*packed, 1);
            auto const digest = members_digest(uint8_t(k), Members(&expected, 1), nullptr, [] {});
            require(hash.digest_for(result) == digest && members_digest(uint8_t(k), result, nullptr, [] {}) == digest,
                "parallel CPU windows changed the packed fragments or their recovery hash");
            // Unlike the skewed inputs above, these bins can share one
            // radix buffer per lane across many tasks in each window.
            expected.clear();
            for (unsigned bin = 0; bin < layout.buckets; ++bin)
                for (uint64_t row = 0; row < 24 + bin % 17; ++row)
                    expected.push_back((uint64_t(bin) << bits) | ((row * 0x9e3779b97f4a7c15ULL) & mask));
            auto balanced = input();
            std::sort(expected.begin(), expected.end());
            actual.clear();
            balanced.visit(balanced.window_bins(), {}, [&](auto values) { actual.insert(actual.end(), values.begin(), values.end()); });
            require(actual == expected, "CPU sort scratch mixed bins between tasks or windows");
        }
    }
}
void native_cpu_shared_index()
{
    using namespace pos2gpu::cpu;
    namespace tables = pos2gpu::cpu::detail;
    // Four bins per key. Give several right rows the same target, then
    // compare ordinary batching with the same input and no query slabs.
    PlotGroupParams const group(PlotGroupId(std::string(64, 'a')), 20, 2, 0);
    auto const params = group.get_plot_params_for_index(0);
    ProofCore proof(params);
    tables::HashBatch<8> hashes(params.get_plot_id());
    std::function<void()> const check;
    tables::Work work(1, check);
    Layout layout(20, 1);
    auto probe = [&](bool tight)
    {
        tables::RowPool pool(layout);
        tables::MatchTable<tables::Xs> input(layout);
        input.append(pool, 0, {0, 1});
        for (unsigned key = 0; key < 4; ++key)
        {
            auto const target = proof.matching_target(1, 1, key);
            auto const base = (proof.matching_section(0) * 4 + key) << params.get_num_match_target_bits(1);
            for (uint32_t i = 0; i < 32; ++i) input.append(pool, 0, {uint32_t(base | target), 32 * key + i});
        }
        std::vector<tables::RowPool::Slab> reserved;
        if (tight)
            while (pool.available()) reserved.push_back(pool.take());
        struct Matches
        {
            std::vector<std::array<uint32_t, 3>> values;
            void append(tables::RowPool&, unsigned, tables::First row) { values.push_back({row.info, row.lo, row.hi}); }
            size_t size() const { return values.size(); }
        } result;
        tables::match<1>(layout, params, hashes, proof, work, pool, input, result);
        std::sort(result.values.begin(), result.values.end());
        return result.values;
    };
    auto const normal = probe(false);
    require(!normal.empty() && normal == probe(true), "low-space CPU probing lost or duplicated matches");

    // Two storage bins share one cache tile. The bin must restore
    // the seventeenth target bit when reading a packed query.
    Layout wide(28, 2, true);
    tables::RowPool pool(wide);
    const unsigned bins = wide.buckets / 16;
    tables::MatchTable<tables::Second> queries(wide, bins, 4);
    const auto available = pool.available();
    for (auto info : {0x00042u, 0x10042u})
        queries.append<true>(pool, 0, {info, 11, 0xffffff, 0x0fffffff});
    std::vector<uint32_t> targets;
    queries.visit(0, [&](auto rows) {
        for (auto const& row : rows) targets.push_back(row.info);
    });
    require(targets == std::vector<uint32_t>{0x42, 0x10042}, "wide CPU query lost the upper slot bit");
    // Consumed regions must return their slabs while later queries
    // remain readable, even after the pool lends the memory again.
    const uint32_t last = (bins - 1) << 17;
    queries.append<true>(pool, 1, {last, 22, 0, 0});
    const auto full = pool.available();
    queries.release(pool, 0, 1);
    require(pool.available() > full && queries.size() == 1, "CPU query region retained its storage");
    auto borrowed = pool.take();
    targets.clear();
    queries.visit(bins - 1, [&](auto rows) {
        for (auto const& row : rows) targets.push_back(row.info);
    });
    require(targets == std::vector<uint32_t>{last}, "CPU query release disturbed a later region");
    queries.reset(pool);
    pool.release(std::move(borrowed));
    require(pool.available() == available && queries.size() == 0, "CPU query wave leaked or returned slabs twice");
}
void native_cpu_dense_table()
{
    using namespace pos2gpu::cpu;
    namespace tables = pos2gpu::cpu::detail;
    // Force count continuation, a full run plus a tail, empty groups,
    // and multiple appends to the same bin across packing barriers.
    const auto layout = Layout::low_memory(3);
    const std::function<void()> check;
    tables::Work work(layout.lanes, check);
    tables::RowPool pool(layout);
    tables::DenseSecondTable table(layout);
    std::vector<std::array<uint32_t, 4>> expected, actual;
    std::vector<uint64_t> left, right;
    // End one run just before a continuation, one exactly on it, one
    // just after, and one after crossing several packed word boundaries.
    constexpr unsigned lengths[] = {Layout::run_rows + 1, 14, 15, 16, 255};
    for (unsigned pass = 0; pass < std::size(lengths); ++pass)
    {
        for (uint32_t i = 0; i < lengths[pass]; ++i)
        {
            uint32_t const info = 0x0fff0000u | (pass ? 0xffffu : (i % 512 ? i & 15 : i & 0xffff));
            tables::Second row{info, i, 0xffffff - pass, 0xfffffff - i};
            table.append(pool, i % layout.lanes, row);
            expected.push_back({info, row.lo, row.hi, row.xbits});
            left.push_back(tables::meta(row));
        }
        table.pack(pool, work);
    }
    const auto last = layout.buckets - 1;
    table.visit(last, [&](auto rows) {
        for (auto const& row : rows) actual.push_back({row.info, row.lo, row.hi, row.xbits});
    });
    table.blocks(last, [&](auto rows) {
        for (auto const& row : rows) right.push_back(tables::meta(table.decode(row)));
    });
    std::sort(left.begin(), left.end()); std::sort(right.begin(), right.end());
    std::sort(expected.begin(), expected.end()); std::sort(actual.begin(), actual.end());
    require(actual == expected && left == right && table.size() == expected.size(),
            "dense k28 table changed a match, retained X bits or metadata");
    table.release(pool, 15, 16);
    require(!table.size() && pool.available() == layout.slab_limit() * layout.slab_bytes,
            "dense k28 table held slabs after retiring the final region");
}
void native_cpu_dense_match()
{
    using namespace pos2gpu::cpu;
    namespace tables = pos2gpu::cpu::detail;
    // The first section read on the right becomes the last one on
    // the left. Only its seven-byte keys survive in the dense pass.
    PlotGroupParams const group(PlotGroupId(std::string(64, 'b')), 28, 2, 255);
    auto const params = group.get_plot_params_for_index(76);
    ProofCore proof(params);
    tables::HashBatch<8> hashes(params.get_plot_id());
    auto layout = Layout::low_memory(3);
    const std::function<void()> check;
    tables::Work work(layout.lanes, check);
    const auto section = proof.matching_section(0);
    auto probe = [&](auto&& output)
    {
        tables::RowPool pool(layout);
        tables::MatchTable<tables::First> input(layout);
        const auto keys = unsigned(params.get_num_match_keys(2));
        for (unsigned i = 0; i < 512; ++i)
        {
            tables::First left{(section << 26) | (i << 17), i * 173u, 0xffffffu - i};
            input.append(pool, i % layout.lanes, left);
            for (unsigned key = 0; key < keys; ++key)
            {
                const auto base = (proof.matching_section(section) * keys + key) << params.get_num_match_target_bits(2);
                const auto target = proof.matching_target(2, tables::meta(left), key);
                input.append(pool, i % layout.lanes, {base | target, i, 0xabcdefu - key});
            }
        }
        tables::match<2>(layout, params, hashes, proof, work, pool, input, output);
        std::vector<std::array<uint32_t, 4>> rows;
        for (unsigned bin = 0; bin < layout.buckets; ++bin)
            output.visit(bin, [&](auto block) {
                for (auto const& row : block) rows.push_back({row.info, row.lo, row.hi, row.xbits});
            });
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    auto const direct = probe(tables::MatchTable<tables::Second>(layout));
    require(!direct.empty() && direct == probe(tables::DenseSecondTable(layout)),
            "dense k28 query waves changed the final section's matches");
}
void native_cpu_budget()
{
    using namespace grow_controller_test;
    Arguments args; args.backend = "cpu"; args.workers = 1;
    Backend backend; backend.mode = "cpu";
    backend.cpu_scheduler = std::make_shared<CodecScheduler>(1);
    {
        // The first several k18 widths can share the same memory peak.
        // At k22, the minimum grant distinguishes one lane from two.
        auto saved = identity();
        saved.header.k = 22;
        auto const requested = identity_from(saved);
        Backend local; local.mode = "cpu";
        local.cpu_scheduler = std::make_shared<CodecScheduler>(12, CodecScheduler::Execution::preview);
        auto const minimum = local.cpu_grant(requested, args, 0).bytes;
        auto const wide = cpu_peak(requested.params, 12);
        Producer probe{requested, nullptr, local, args, minimum + 1024, 1024};
        require(wide > minimum && probe.fits(0, 0) && probe.next_peak(0) == minimum && probe.cpu_grant.lanes == 1 &&
                probe.fits_input(0, 0) && probe.input_peak(0) == minimum,
                "a one-lane RAM grant must cover ordinary and prepared input generation");
        require(!probe.fits(0, 1) && !probe.fits_input(0, 1), "CPU grant ignored retained member data");
        probe.budget = wide + probe.fixed;
        require(probe.fits(0, 0) && probe.cpu_grant.lanes == 12 && probe.next_peak(0) == wide,
                "CPU producer did not expand again after pressure cleared");
        probe.size_cpu(0, minimum + 1, 1);
        require(probe.cpu_grant.lanes == 1 && probe.next_peak(0) == minimum,
                "a pending allocation failed to narrow live CPU generation");
        Producer admitted{requested, nullptr, local, args, probe.budget, probe.fixed};
        admitted.cpu_limit = probe.cpu_grant.bytes;
        admitted.size_cpu(0, wide);
        require(admitted.cpu_grant.lanes == 1 && admitted.input_peak(0) == minimum &&
                admitted.next_peak(0) == minimum, "the writer's unallocated workspace was reused for CPU tables");
        admitted.cpu_limit = wide;
        admitted.size_cpu(0, minimum);
        require(admitted.cpu_grant.lanes == 1 && admitted.next_peak(0) == minimum,
                "a writer grant prevented narrowing after another application claimed RAM");
        require(!probe.fits_peak(minimum, 0, minimum, 1) && probe.shortage.growth == minimum + 1 &&
                probe.shortage.available == minimum, "pending workspace did not count against live RAM");
        HostMemoryNeed waiting;
        waiting.consider(probe.shortage);
        require(!waiting.fits(minimum, 0) && waiting.available == minimum,
                "an exhausted destination hid a peer with a smaller RAM deficit");
        bool pressure = false;
        try { probe.require_memory(false, "fixed grant"); }
        catch (HostMemoryPressure const& error)
        {
            pressure = error.memory_budget && error.need.available == minimum &&
                       std::string_view(error.what()).find("1 B") != std::string_view::npos;
        }
        require(pressure && probe.fits_peak(minimum, 0, minimum + 1, 1) && !probe.shortage.growth &&
                probe.fits_peak(minimum, 0, std::nullopt, 1), "a fitting retry retained stale RAM pressure");
        require(!probe.fits_peak(minimum, 0, 0, 0) && probe.shortage.growth == minimum &&
                !probe.fits_peak(wide, 1, 0, 0) && !probe.shortage.growth,
                "a fixed budget violation would wait for other applications");

        saved.header.k = 28;
        auto const large = identity_from(saved);
        auto const cap = uint64_t{4} << 30;
        Producer dense{large, nullptr, local, args, cap, 0};
        dense.size_cpu(0, cap);
        require(dense.cpu_grant.lanes == 12 && dense.input_peak(0) == dense.cpu_grant.bytes &&
                dense.next_peak(0) <= cap && dense.cpu_grant.bytes < cpu_peak(large.params, 12),
                "k28 generation must keep the admitted table layout through prepared and ordinary input");
    }
    auto const requested = identity_from(identity());
    std::thread::id producer;
    std::atomic<bool> started{false}, escaped{false}, released{false};
    std::atomic<unsigned> generation_checks{0};
    args.cancelled = [&]
    {
        if (std::this_thread::get_id() != producer) escaped.store(true);
        if (released.load()) ++generation_checks;
        return false;
    };
    std::future<Member> generated;
    {
        CodecScheduler::Lease occupied(backend.cpu_scheduler.get());
        generated = std::async(std::launch::async, [&]
        {
            producer = std::this_thread::get_id();
            started.store(true);
            return backend.generate(requested, 0, args, nullptr, nullptr);
        });
        while (!started.load()) std::this_thread::yield();
        require(generated.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready,
            "native CPU generation escaped the shared plotting budget");
        released.store(true);
    }
    auto output = generated.get();
    require(output.size() && generation_checks.load() > 1 && !escaped.load(),
        "native CPU generation used a thread outside its one-lane grant");
    { CodecScheduler::Lease reclaimed(backend.cpu_scheduler.get()); }
    args.cancelled = [] { return true; };
    bool interrupted = false;
    try { (void)backend.generate(requested, 0, args, nullptr, nullptr); }
    catch (Interrupted const&) { interrupted = true; }
    require(interrupted, "native CPU budget wait ignored cancellation");
}
std::vector<std::vector<uint64_t>> members(size_t count = 8, uint64_t symbols = 64)
{
    std::vector<std::vector<uint64_t>> result(count);
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(18), range = 1ull << (18 + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
    for (size_t member = 0; member < count; ++member)
        for (uint64_t chunk = 0; chunk < chunks; ++chunk)
            for (uint64_t i = 0; i < symbols; ++i)
            {
                uint64_t const value = chunk * range + i * (range / symbols) + member + 7;
                result[member].push_back(value); if (i == 3) result[member].push_back(value);
            }
    return result;
}
std::vector<uint8_t> contents(fs::path const& path)
{ auto in = group_tools::input(path.string()); return {std::istreambuf_iterator<char>(in), {}}; }
void direct(fs::path const& path, Members input, Config cfg)
{
    Engine output(path.string(), cfg, false, identity()); output.confirm_identity();
    require(output.append(input).accepted, "direct merge test reference did not fit");
}
void replot_single_member_workspace(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    auto const initial = identity();
    auto const final = canonical_bound(identity_from(initial), 1);
    auto const ram = 2ull << 30;
    auto const workspace = replot_workspace_bound("incremental", 1, final, 4096, ram);
    require(workspace >= 16 * mib && workspace < ram &&
        replot_workspace_bound("incremental", 2, final, 4096, ram) == ram &&
        replot_workspace_bound("external", 1, final, 4096, ram) == ram &&
        replot_workspace_bound("auto", 1, final, 4096, ram) == ram &&
        replot_workspace_bound("staged", 1, final, 4096, ram) == ram + final &&
        replot_workspace_bound("merged", 1, final, 4096, ram) == ram + final,
        "single-member migration changed another construction policy");
    auto const wide_alignment = uint64_t(2) * mib;
    auto const wide = replot_workspace_bound("incremental", 1, final, wide_alignment, ram);
    require(wide > workspace && replot_workspace_bound("incremental", 1, final, wide_alignment, 16 * mib) == 16 * mib,
        "migration lost recovery-record alignment or rejected its historical allowance");
    cfg.capacity_bytes = final + workspace; cfg.memory_limit_bytes = ram; cfg.workers = 1; cfg.io_overlap = false;
    auto const member = input.subspan(0, 1);
    auto const reference = root / "migration-fresh-single"; direct(reference, member, cfg);
    auto const path = root / "migration-exact-single";
    {
        auto tiny = cfg; tiny.window_bytes = 1;
        Engine refused(path.string(), tiny, false, initial); refused.confirm_identity();
        require(!refused.append(member, nullptr, true).accepted && !refused.identity().pending && fs::file_size(path) == 0,
            "undersized writer window left an unreviewed partial replacement");
    }
    cfg.window_bytes = 8 * mib;
    {
        Engine* live = nullptr; auto interrupted = cfg;
        interrupted.cancelled = [&] { return live && live->identity().pending; };
        Engine engine(path.string(), interrupted, true, initial); engine.confirm_identity(); live = &engine;
        auto exact = engine.plan(member);
        require(exact.accepted && !exact.fresh_single_pass &&
            exact.peak_file_bytes <= engine.fresh_storage_bytes(2 * exact.final_bytes, true),
            "fresh exact sizing reserved more redo than its entire payload");
        bool stopped = false;
        try { (void)engine.apply(exact, member); }
        catch (ConstructionInterrupted const&) { stopped = true; }
        require(stopped && engine.identity().pending && fs::file_size(path) <= cfg.capacity_bytes,
            "exact singleton cancellation did not retain its bounded checkpoint");
    }
    Engine resumed(path.string(), cfg, true, initial); resumed.confirm_identity();
    require(resumed.resume(member).members == 1 && contents(path) == contents(reference),
        "replayed exact singleton differs from a fresh migration output");
}
Result complete(fs::path const& path, Members input, bool resume, Config cfg, size_t batch = 1)
{
    if (resume && fs::file_size(path) >= sizeof(Header) && !MergeEngine::pending(path.string()))
    {
        auto in = group_tools::input(path.string()); auto header = group_tools::read<Header>(in);
        if (header.version == 0xf1)
        {
            Engine output(path.string(), cfg, true); output.confirm_identity(); output.resume({});
        }
    }
    MergeEngine output(path.string(), cfg, resume, identity()); output.confirm_identity();
    if (!output.can_append()) return output.finish();
    while (output.committed_member_count() < input.size())
    {
        size_t const first = output.committed_member_count(), count = std::min(batch, input.size() - first);
        auto result = output.append(input.subspan(first, count));
        require(result.accepted, "merged test contribution rejected: " + result.reason);
    }
    return output.finish();
}
void construction_cancellation(fs::path const& root, Members input, Config cfg)
{
#ifdef GROW_TEST_WRAP_PWRITE
    using grow_controller_test::Construction;
    cfg.capacity_bytes = 128 * 1024 * 1024; cfg.memory_limit_bytes = 512 * 1024 * 1024;
    cfg.window_bytes = 32768; cfg.checkpoint_bytes = 65536; cfg.io_overlap = true;
    auto const reference = root / "cancel-reference"; direct(reference, input, cfg);
    auto const expected = contents(reference);
    for (auto const* mode : {"incremental", "staged", "merged", "external"})
        for (auto const* phase : {"fresh", "append", "summary", "pack", "compact", "layout"})
        {
            bool const ordinary = std::string_view(mode) == "incremental";
            bool const layout = std::string_view(phase) == "layout";
            bool const compaction = std::string_view(phase) == "compact";
            bool const summary = std::string_view(phase) == "summary";
            bool const packing = std::string_view(phase) == "pack" || layout || compaction;
            if ((ordinary && packing) || (layout && std::string_view(mode) != "merged") ||
                (compaction && std::string_view(mode) != "staged") ||
                (summary && std::string_view(mode) != "external")) continue;
            auto const path = root / (std::string("cancel-") + mode + '-' + phase);
            auto const scratch = fs::absolute(root / (path.filename().string() + "-scratch")); fs::create_directory(scratch);
            ExternalConfig external; external.scratch.push_back({scratch.string(), cfg.capacity_bytes}); external.segment_bytes = 65536;
            std::atomic<bool> requested{false}; Construction* live = nullptr;
            auto bounded = cfg;
            bounded.cancelled = [&]
            {
                if (layout && live && live->merged && live->merged->stats().layout_moves) requested = true;
                return requested.load();
            };
            bool stopped = false;
            if (summary)
            {
                // Live staging retains its summary in RAM. Reopen the saved
                // prefix to exercise cancellation during the authenticated read.
                Construction prefix(path.string(), bounded, false, identity(), mode, external, 0, false);
                prefix.confirm_identity();
                require(prefix.append(input.subspan(0, 1)).accepted, "cancellation summary prefix did not fit");
            }
            {
                Construction output(path.string(), bounded, summary, identity(), mode,
                    std::string_view(mode) == "external" ? std::optional(external) : std::nullopt, 0, false);
                output.confirm_identity(); live = &output;
                bool const prefix = std::string_view(phase) == "append" || summary;
                if (packing || (prefix && !summary))
                    require(output.append(packing ? input : input.subspan(0, 1)).accepted, "cancellation prefix did not fit");
                auto const before = output.stats().encode_chunks;
                auto const target = grow_controller_test::Construction::snapshot(path.string());
                construction_read_observer = [&](int fd, size_t bytes, off_t offset)
                {
                    if (!summary || !offset || bytes <= sizeof(Header)) return;
                    std::array<char, PATH_MAX> name{};
                    auto const count = ::readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), name.data(), name.size());
                    if (count > 0 && std::string_view(name.data(), size_t(count)).starts_with(scratch.string() + '/') &&
                        std::string_view(name.data(), size_t(count)).ends_with("/run-1-0")) requested = true;
                };
                construction_write_observer = [&, target](int fd, size_t bytes, off_t offset)
                {
                    if (layout || summary || bytes <= sizeof(Header)) return;
                    if (compaction && offset) return;
                    // Same-file writers and contribution staging run on this
                    // calling thread. External packing may have its own target
                    // consumer, so its hook only reads immutable identities.
                    if ((!packing || std::string_view(mode) != "external") && output.stats().encode_chunks == before) return;
                    struct stat current{}; require(!::fstat(fd, &current), "cannot inspect cancellation write");
                    bool matches = current.st_dev == target.st_dev && current.st_ino == target.st_ino;
                    if (!packing && std::string_view(mode) == "external")
                    {
                        std::array<char, PATH_MAX> name{};
                        auto const count = ::readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), name.data(), name.size());
                        matches = count > 0 && std::string_view(name.data(), size_t(count)).starts_with(scratch.string() + '/');
                    }
                    if (matches) requested = true;
                };
                try
                {
                    if (packing) (void)output.finish();
                    else (void)output.append(prefix ? input.subspan(1) : input);
                }
                catch (ConstructionInterrupted const&) { stopped = true; }
                require(stopped && requested && (layout || summary || output.stats().encode_chunks > before),
                    std::string("construction ignored payload cancellation: ") + mode + '/' + phase);
                construction_write_observer = {}; construction_read_observer = {}; live = nullptr;
            }
            requested = false;
            Construction resumed(path.string(), cfg, true, identity(), mode,
                std::string_view(mode) == "external" ? std::optional(external) : std::nullopt, 0, false);
            resumed.confirm_identity();
            if (!resumed.is_staging() && resumed.identity().pending)
            {
                auto const saved = resumed.identity();
                (void)resumed.resume(input.subspan(saved.old_members, saved.target_members - saved.old_members));
            }
            while (resumed.can_append() && resumed.member_count() < input.size())
                require(resumed.append(input.subspan(resumed.member_count())).accepted, "cancelled construction prefix could not resume");
            auto const result = resumed.finish();
            require(result.members == input.size() && result.final_bytes == expected.size() && contents(path) == expected,
                std::string("cancelled construction changed canonical resumed bytes: ") + mode + '/' + phase);
        }
    auto const planning = root / "cancel-planning"; direct(planning, input.subspan(0, 1), cfg);
    auto const original = contents(planning); bool requested = false;
    auto bounded = cfg; bounded.cancelled = [&] { return requested; };
    Engine engine(planning.string(), bounded, true); engine.confirm_identity(); requested = true;
    bool stopped = false;
    try { (void)engine.plan(input.subspan(1)); } catch (ConstructionInterrupted const&) { stopped = true; }
    require(stopped && contents(planning) == original, "cancelled planning changed its source");

    // Exercise the actual run_group final pack, with its original reviewed
    // deadline expiring inside a successful target payload syscall.
    using namespace grow_controller_test;
    auto const controller_path = fs::absolute(root / "cancel-controller.gplot");
    auto const controller_scratch = fs::absolute(root / "cancel-controller-scratch"); fs::create_directory(controller_scratch);
    auto const controller_identity = identity_from(::identity());
    Fixtures fixture{controller_identity, {}, 0};
    for (uint16_t member = 0; member < input.size(); ++member)
    {
        PlotData data; auto const raw = input[member].raw(); data.t3_proof_fragments.assign(raw.begin(), raw.end());
        auto const path = root / ("cancel-controller-member-" + std::to_string(member));
        fixture.bytes = sum(fixture.bytes, PlotFile::writeData(path.string(), data, controller_identity.params, member, controller_identity.memo));
        fixture.paths.push_back(path);
    }
    Arguments args; args.backend = "cpu"; args.construction = "external"; args.command = "test";
    args.max_ram = 512 * mib; args.window = args.checkpoint_bytes = 65536; args.workers = 2;
    args.batch = args.max_members = input.size(); args.headroom = 0; args.temporary_capacity = 128 * mib;
    args.temporary = {controller_scratch};
    using Clock = std::chrono::steady_clock;
    std::atomic<Clock::duration::rep> deadline{Clock::duration::max().count()};
    args.cancelled = [&] { return Clock::now().time_since_epoch().count() >= deadline.load(); };
    construction_write_observer = [&](int fd, size_t bytes, off_t offset)
    {
        if (!offset || bytes <= 1024) return;
        std::array<char, PATH_MAX> name{};
        auto const count = ::readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), name.data(), name.size());
        if (count > 0 && std::string_view(name.data(), size_t(count)) == controller_path.string() + ".partial")
            deadline = Clock::now().time_since_epoch().count();
    };
    std::unique_ptr<Backend> backend; stopped = false;
    try { (void)run_group(args, controller_path, &fixture, controller_identity, uint16_t(input.size()), cfg.capacity_bytes, 0, backend); }
    catch (ConstructionInterrupted const&) { stopped = true; }
    construction_write_observer = {};
    require(stopped, "run_group returned success after its construction deadline expired during payload packing");
    require(!fs::exists(controller_path) && fs::is_regular_file(controller_path.string() + ".partial"),
        "cancelled controller exposed an unfinished output");
    args.resume = true; args.cancelled = {}; backend.reset();
    auto const result = run_group(args, controller_path, &fixture, controller_identity, uint16_t(input.size()), cfg.capacity_bytes, 0, backend);
    require(result.members == input.size() && contents(controller_path) == expected &&
        !fs::exists(controller_path.string() + ".partial"),
        "controller deadline recovery changed canonical output");
#endif
}

void parity(fs::path const& root, Members input, Config cfg)
{
    auto reference = root / "reference.gplot"; direct(reference, input, cfg); auto expected = contents(reference);
    for (size_t batch : {size_t(1), size_t(3), input.size()})
    {
        auto path = root / ("merged-" + std::to_string(batch));
        auto result = complete(path, input, false, cfg, batch);
        require(result.final_bytes == expected.size() && result.peak_file_bytes <= cfg.capacity_bytes && contents(path) == expected,
                "balanced merge differs from canonical bytes");
        auto const before = fs::last_write_time(path); complete(path, input, true, cfg);
        require(fs::last_write_time(path) == before && contents(path) == expected, "completed merge resume changed output");
        fs::remove(path);
    }
    auto extended = root / "extended.gplot"; direct(extended, input.subspan(0, 1), cfg);
    complete(extended, input, true, cfg); require(contents(extended) == expected, "ordinary merge extension differs"); fs::remove(extended);
    auto staged = root / "bounded.gplot";
    {
        MergeEngine output(staged.string(), cfg, false, identity()); output.confirm_identity();
        for (size_t member = 0; member < input.size(); ++member)
            require(output.append(input.subspan(member, 1)).accepted, "bounded merge did not fit");
        auto result = output.finish(); auto const& stats = output.stats();
        uint64_t const passes = (input.size() + cfg.merge_inputs - 3) / (cfg.merge_inputs - 1);
        require(stats.merge_passes < passes && stats.reclaimed_bytes > result.final_bytes &&
            stats.max_active_runs <= MergeEngine::packing_inputs(cfg) && stats.read_bytes && stats.written_bytes && stats.sync_ns,
            "merge did not perform bounded, measured space recycling");
        if (input.size() <= MergeEngine::packing_inputs(cfg))
            require(!stats.merge_passes && stats.max_active_runs == input.size(), "final packing materialized an unnecessary run");
        auto const& packing = stats.phases[size_t(WorkPhase::pack)];
        auto const& layout = stats.phases[size_t(WorkPhase::layout)];
        require(packing.read_bytes && packing.written_bytes && packing.read_calls && packing.write_calls && packing.syncs &&
            layout.written_bytes && layout.write_calls && layout.syncs && !layout.codec_ns,
            "completed finalization phases did not retain their own storage work");
        if (cfg.io_overlap)
            require(stats.contribution_workers > 1 && stats.packing_overlap_windows && stats.layout_batches < stats.layout_moves,
                    "merge did not parallelize contributions, overlap packing and batch placement");
        // Retained-run slack can exceed this small output's size with the
        // larger overlap transaction. capacity_pressure() checks that case
        // below the duplicate-output bound with forced compaction instead.
        if (!cfg.io_overlap)
            require(result.peak_file_bytes < result.final_bytes * 2, "merge retained a full duplicate output");
    }
    require(contents(staged) == expected, "recycling changed final output"); fs::remove(staged);
}
void retuning(fs::path const& root, Members input, Config cfg)
{
    auto path = root / "retuning.gplot"; direct(path, input.subspan(0, 1), cfg);
    auto const before = contents(path);
    Engine output(path.string(), cfg, true, identity()); output.confirm_identity();
    output.retune(output.largest_chunk(), cfg.checkpoint_bytes);
    bool rejected = false;
    try { (void)output.append(input.subspan(1)); }
    catch (WindowBudgetError const&) { rejected = true; }
    require(rejected && contents(path) == before && !output.identity().pending,
            "automatic window sizing failure changed the ordinary source");
    output.retune(cfg.window_bytes, cfg.checkpoint_bytes);
    require(output.append(input.subspan(1)).accepted && contents(path) == contents(root / "reference.gplot"),
            "restoring the reserved window changed canonical bytes");
}
void ordinary_prefix(fs::path const& root, Config cfg)
{
    // A bounded reader set must compact the new suffix rather than repeatedly
    // copying its larger ordinary prefix. Vary the last contribution sizes.
    auto input = members(12); auto path = root / "large-prefix.gplot";
    auto reference = root / "large-prefix-reference.gplot";
    direct(reference, input, cfg); direct(path, Members(input).subspan(0, 8), cfg);
    {
        MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity();
        for (size_t count : {size_t(1), size_t(2), size_t(1)})
            require(output.append(Members(input).subspan(output.committed_member_count(), count)).accepted,
                    "small ordinary-prefix contribution did not fit");
        require(output.stats().max_active_runs <= MergeEngine::packing_inputs(cfg), "prefix compaction exceeded reader budget");
    }
    {
        MergeState saved(path.string(), cfg, true, identity());
        require(saved.state.runs[0].ordinary && saved.state.runs[0].count == 8,
                "suffix compaction unnecessarily rewrote the ordinary prefix");
    }
    complete(path, input, true, cfg);
    require(contents(path) == contents(reference), "partial/changing suffix batches changed canonical bytes");
    fs::remove(path); fs::remove(reference);
}
void balanced_traffic(fs::path const& root, Config cfg)
{
    // The final reader budget is independent of two-way compaction. With
    // sufficient reader windows, unequal batches need no intermediate copy.
    auto retained = members(14);
    for (bool overlap : {false, true})
    {
        auto wide = cfg; wide.window_bytes = 16 * 1024 * 1024; wide.merge_inputs = 2;
        wide.capacity_bytes = 512 * 1024 * 1024;
        wide.io_overlap = overlap;
        wide.memory_limit_bytes = std::max(Engine::memory_bytes(18, wide, uint16_t(retained.size())),
            MergeEngine::memory_bytes(18, wide, uint16_t(retained.size())));
        auto const path = root / (overlap ? "retained-overlap" : "retained-serial");
        auto const reference = root / "retained-reference"; direct(reference, retained, wide);
        {
            MergeEngine output(path.string(), wide, false, identity()); output.confirm_identity();
            size_t first = 0;
            for (size_t count : {1, 3, 2, 1, 1, 1, 1, 2, 1, 1})
            {
                require(output.append(Members(retained).subspan(first, count)).accepted,
                    "retained contribution did not fit"); first += count;
            }
            auto const result = output.finish();
            require(!output.stats().merge_passes && output.stats().max_active_runs == 10 &&
                result.peak_file_bytes <= wide.capacity_bytes && contents(path) == contents(reference),
                "wide two-way construction copied retained runs or changed canonical bytes");
        }
        fs::remove(path); fs::remove(reference);
    }
    // Borrow the same valid member payload for many contributions, keeping
    // resident memory small while exposing repeated unbalanced suffix copies.
    auto source = members(1, 96); std::vector<Member> input;
    for (size_t member = 0; member < 128; ++member) input.push_back(Member::borrowed(source[0]));
    auto reference = root / "traffic-reference.gplot";
    cfg.capacity_bytes = 256 * 1024 * 1024; cfg.window_bytes = 65536;
    cfg.memory_limit_bytes = std::max(Engine::memory_bytes(18, cfg, uint16_t(input.size())),
        MergeEngine::memory_bytes(18, cfg, uint16_t(input.size())));
    direct(reference, input, cfg);
    for (unsigned fan : {2u, 4u})
    {
        cfg.merge_inputs = fan; auto path = root / ("traffic-" + std::to_string(fan)); uint64_t read_bytes = 0;
        {
            MergeEngine output(path.string(), cfg, false, identity()); output.confirm_identity();
            for (size_t member = 0; member < input.size(); ++member)
                require(output.append(Members(input).subspan(member, 1)).accepted, "balanced traffic contribution did not fit");
            read_bytes = output.stats().read_bytes;
        }
        {
            MergeState saved(path.string(), cfg, true, identity());
            uint64_t const tables = input.size() * PlotGroupFile::getChunkCountForK(18) * (sizeof(ChunkSummary) + sizeof(uint64_t));
            unsigned const bits = std::bit_width(input.size() - 1);
            unsigned const levels = fan == 4 ? (bits + 1) / 2 : bits;
            require(saved.state.run_count <= MergeState::max_runs &&
                read_bytes <= saved.state.live_bytes * levels + tables,
                "deferred runs repeatedly rewrote an unbalanced suffix");
        }
        complete(path, input, true, cfg);
        require(contents(path) == contents(reference), "balanced deferred traffic changed canonical bytes"); fs::remove(path);
    }
    fs::remove(reference);
}
void interruption(fs::path const& root, Members input, Config cfg, std::string const& point, bool extend = false)
{
    auto expected = contents(root / "reference.gplot");
    auto path = root / "interrupted.gplot"; fs::remove(path);
    if (extend) direct(path, input.subspan(0, 1), cfg);
    auto const child = ::fork(); require(child >= 0, "cannot fork merge recovery test");
    if (!child)
    {
        ::setenv("XCHPLOT2_GROW_FAILPOINT", point.c_str(), 1);
        try { complete(path, input, extend, cfg); }
        catch (std::exception const& error) { std::cerr << point << ": " << error.what() << '\n'; std::_Exit(1); }
        std::_Exit(0);
    }
    int status = 0; require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
        "merge failpoint was not reached: " + point);
    auto resumed = cfg;
    // Changing concurrency or raising the transaction request must not
    // invalidate the reserve committed by the interrupted writer.
    if (point == "merge-pack-committed:2") { resumed.workers = 1; resumed.checkpoint_bytes *= 8; }
    if (point == "merge-copy-committed:2") resumed.merge_inputs = cfg.merge_inputs == 4 ? 2 : 4;
    if (point.starts_with("merge-run-committed") || point == "merge-pack-committed:2" || point == "merge-copy-committed:2")
    {
        auto const before = contents(path); require(!::chmod(path.c_str(), 0400), "cannot make merge checkpoint read-only");
        ConstructionInspectionLimits limits{64 * 1024 * 1024, std::chrono::steady_clock::now() + std::chrono::seconds(30)};
        auto const inspected = MergeEngine::inspect(path.string(), resumed, limits);
        auto const repeated = MergeEngine::inspect(path.string(), resumed, limits);
        require(inspected.checkpoint && inspected.authority_digest == repeated.authority_digest && inspected.target == repeated.target &&
            inspected.recovery_memory_bytes && inspected.inspection_memory_bytes <= limits.memory_bytes && contents(path) == before,
            "read-only merge inspection changed or did not bind the retained checkpoint");
        auto denied = limits; denied.memory_bytes = 1; bool refused = false;
        try { (void)MergeEngine::inspect(path.string(), resumed, denied); } catch (std::runtime_error const&) { refused = true; }
        require(refused && contents(path) == before, "merge inspection ignored its distinct audit grant or changed its checkpoint");
        require(!::chmod(path.c_str(), 0600), "cannot restore merge checkpoint permissions");
    }
    if (point == "merge-allocated" || point == "merge-bootstrap" || point == "merge-locator-partial")
    {
        auto const before = contents(path);
        auto const inspected = MergeEngine::inspect(path.string(), resumed,
            {64 * 1024 * 1024, std::chrono::steady_clock::now() + std::chrono::seconds(30)}, identity());
        require(!inspected.checkpoint && contents(path) == before,
            "read-only merge bootstrap/orphan recovery invented checkpoint authority or changed retained bytes");
    }
    if (point == "merge-contribution-partial" || point == "merge-contribution-flushed")
    {
        MergeEngine output(path.string(), resumed, true, identity());
        require(output.committed_member_count() == (extend ? 1 : 0),
                "provisional contribution survived without its batch checkpoint");
    }
    complete(path, input, true, resumed);
    require(contents(path) == expected, "merge crash recovery differs: " + point); fs::remove(path);
}
void recovery(fs::path const& root, Members input, Config cfg)
{
    std::vector<std::string> points{
        "merge-allocated", "merge-bootstrap", "merge-locator-partial", "merge-initialized-committed",
        "merge-checkpoint-partial:2", "merge-run-flushed:2", "merge-run-committed:3",
        "merge-finishing-committed", "merge-pack-start-committed", "merge-pack-flushed:2", "merge-pack-committed:2",
        "merge-index-flushed", "merge-layout-ready-committed", "merge-layout-located",
        "merge-layout-partial:3", "merge-layout-move-flushed:2", "merge-layout-move-committed:3",
        "merge-layout-complete-committed", "merge-final-header-partial", "merge-finalizing",
        "merge-retire-partial", "merge-retired", "merge-truncated", "merge-published"};
    for (auto const& point : points) interruption(root, input, cfg, point);
    for (auto const* point : {"merge-locator-partial", "merge-initialized-committed",
                              "merge-pack-committed:2", "merge-index-flushed", "merge-layout-partial", "merge-retired"})
        interruption(root, input, cfg, point, true);
    // A final group within the reader bound needs no packet-copy pass. Force
    // input pressure separately so both saved merge fan-ins still recover.
    auto more = members(MergeEngine::packing_inputs(cfg) + cfg.merge_inputs);
    auto const pressure = root / "pressure"; fs::create_directory(pressure);
    direct(pressure / "reference.gplot", more, cfg);
    for (auto const* point : {"merge-start-committed", "merge-copy-flushed:2", "merge-copy-committed:2", "merge-complete-committed"})
        interruption(pressure, more, cfg, point);
    interruption(pressure, more, cfg, "merge-copy-committed:2", true);
    interruption(pressure, more, cfg, "merge-run-committed:" + std::to_string(more.size()));
}
void construction_inspection_recovery(fs::path const& root, Members input, Config cfg)
{
    auto const directory = root / "readonly-construction"; fs::create_directory(directory);
    input = input.subspan(0, 2); auto const reference = directory / "reference.gplot"; direct(reference, input, cfg);
    auto const expected = contents(reference);
    for (bool prefix : {false, true}) for (std::string const point : {"bootstrap", "allocated", "checkpoint-partial", "marked", "finalizing", "retired"})
    {
        if (prefix && point == "bootstrap") continue;
        auto const path = directory / (std::string(prefix ? "prefix-" : "fresh-") + point);
        if (prefix) direct(path, input.subspan(0, 1), cfg);
        auto const child = ::fork(); require(child >= 0, "cannot fork read-only ordinary recovery fixture");
        if (!child)
        {
            ::setenv("XCHPLOT2_GROW_FAILPOINT", point.c_str(), 1);
            Engine output(path.string(), cfg, prefix, identity()); output.confirm_identity();
            require(output.append(input.subspan(prefix ? 1 : 0)).accepted, "ordinary inspection recovery append rejected"); std::_Exit(0);
        }
        int status = 0; require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "ordinary inspection recovery failpoint was not reached: " + point);
        auto const before = contents(path); require(!::chmod(path.c_str(), 0400), "cannot make ordinary bootstrap read-only");
        ConstructionInspectionLimits limits{64 * 1024 * 1024, std::chrono::steady_clock::now() + std::chrono::seconds(30)};
        auto const inspected = Engine::inspect(path.string(), cfg, limits, identity());
        auto const repeated = Engine::inspect(path.string(), cfg, limits, identity());
        require(inspected.authority_digest == repeated.authority_digest && inspected.target == repeated.target && contents(path) == before,
            "read-only ordinary bootstrap/orphan inspection changed retained bytes");
        if (point == "bootstrap" || point == "allocated" || point == "checkpoint-partial" || point == "retired")
            require(!inspected.checkpoint, "uncheckpointed ordinary recovery invented checkpoint authority");
        require(!::chmod(path.c_str(), 0600), "cannot restore ordinary bootstrap permissions");
        {
            Engine output(path.string(), cfg, true, identity()); output.confirm_identity(); auto const saved = output.identity();
            if (saved.pending) output.resume(saved.target_members > saved.old_members ?
                input.subspan(saved.old_members, saved.target_members - saved.old_members) : Members{});
            if (output.identity().header.group_size < input.size())
                require(output.append(input.subspan(output.identity().header.group_size)).accepted, "ordinary bootstrap recovery rejected the remaining members");
        }
        require(contents(path) == expected, "read-only inspection changed original ordinary resume parity: " + point);
    }
    for (auto const* point : {"merge-allocated", "merge-bootstrap", "merge-locator-partial", "merge-run-committed:2", "merge-pack-committed:2"})
        interruption(directory, input, cfg, point);
}
void replot_output_native_owners(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test; using namespace group_grow::farm;
    auto const directory = root / "replot-output-owners"; fs::create_directory(directory);
    auto const path = directory / "replacement.gplot"; input = input.subspan(0, 2); direct(path, input, cfg);
    auto const bytes = contents(path); auto const original = stream_state::stamp(path);
    ReplotReview review; review.farm.job_id = stream_state::digest("replot-output-owners");
    auto& lane = review.farm.directories.emplace_back();
    lane.directory = file_io::path_text(directory); lane.directory_identity = farming_directory_identity(directory);
    lane.layout.files = 1; lane.layout.total_members = lane.layout.group_members = input.size(); lane.layout.fixed_members = true;
    review.batches.push_back({0, 0, 0, 0, cfg.capacity_bytes, 0, 0, 0});
    auto const fixed = identity_from(identity());
    auto const owner = audit_replot_replacement(review, review.farm, fixed, 0, path, original, false, {}, true).identity;
    auto reject = [](auto operation, char const* message)
    { bool refused = false; try { operation(); } catch (std::exception const&) { refused = true; } require(refused, message); };
    require(check_replot_output_stamp(path, original, {}).stamp == original, "legacy output rejected unchanged exact native metadata");
    auto prior_device = original; prior_device.device ^= UINT64_C(0x40000000);
    reject([&] { (void)check_replot_output_stamp(path, prior_device, {}); }, "legacy output inferred unrecorded remount authority");
    if (file_io::has_durable_identity(owner))
    {
        require(check_replot_output_stamp(path, prior_device, owner).stamp == original,
            "prospective output owner rejected its exact current object after device renumbering");
        (void)audit_replot_replacement(review, review.farm, fixed, 0, path, prior_device, false, owner);
        auto substituted = owner; substituted.object.back() = substituted.object.back() == '0' ? '1' : '0';
        reject([&] { (void)check_replot_output_stamp(path, original, substituted); }, "unchanged stat bypassed output generation evidence");
        auto changed = prior_device; ++changed.bytes;
        reject([&] { (void)check_replot_output_stamp(path, changed, owner); }, "output generation bypassed immutable length");
        auto const renamed = directory / "published.gplot"; fs::rename(path, renamed);
        (void)audit_replot_replacement(review, review.farm, fixed, 0, renamed, prior_device, true, owner);
        require(check_replot_output_stamp(renamed, prior_device, owner, true).stamp == stream_state::stamp(renamed) && contents(renamed) == bytes,
            "publication lost prospective exact output ownership or changed sealed bytes");
    }
    else std::cout << "native output generation capture unavailable; strict legacy output checks passed\n";

    auto const published = fs::exists(path) ? path : directory / "published.gplot";
    auto const digest = group_tools::hex(grow_digest(bytes));
    auto prior = stream_state::stamp(published);
    auto const time = fs::last_write_time(published);
    auto const renamed = directory / "arbitrary operator name";
    fs::rename(published, renamed);
    // Some platforms can observe the same change timestamp across a quick
    // rename. Force an earlier, otherwise exact saved stamp to exercise the scan.
    --prior.ctime;
    auto const reviewed = stream_state::digest("original review");
    ReplotContentCache cache; cache.allowance(1, 4096);
    ReplotRestoreSite site{directory, review.farm.job_id, reviewed, 0, false};
    auto check_content = [&] { return check_replot_output_stamp(renamed, prior, owner, false, digest, {}, &site); };
#ifdef GROW_TEST_WRAP_PWRITE
    uint64_t scanned = 0;
    construction_read_observer = [&](int, size_t count, off_t) { scanned += count; };
    check_content(); check_content();
    require(scanned == 2 * bytes.size(), "uncached receipt audit did not read both complete files");
    scanned = 0;
#endif
    site.content_cache = &cache;
    auto const checked = check_content();
    require(checked.stamp == stream_state::stamp(renamed) &&
        cache.contains(site.batch, checked.stamp, checked.identity, digest) == file_io::has_durable_identity(checked.identity),
        "renamed verified replacement lost its checked content");
    check_content();
#ifdef GROW_TEST_WRAP_PWRITE
    construction_read_observer = {};
    require(scanned == (file_io::has_durable_identity(owner) ? 1 : 2) * bytes.size(),
        "repeated audit reread a stable generation or cached bytes without that generation");
#endif
    reject([&] { (void)check_replot_output_stamp(renamed, prior, owner, false, std::string(64, '0'), {}, &site); },
        "cached native object authorized another reviewed content digest");
    auto const preserved = root / "previous replacement"; fs::rename(renamed, preserved);
    fs::copy_file(preserved, renamed); fs::last_write_time(renamed, time);
    require(check_content().needs_confirmation && check_content().needs_confirmation,
        "reused content verification acknowledged a restored file on behalf of the farmer");
    fs::remove(renamed); fs::rename(preserved, renamed);
    check_content();
    {
        std::fstream file(renamed, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(-1, std::ios::end); file.put(char(bytes.back() ^ 1));
        require(bool(file), "cannot alter the disposable replacement payload");
    }
    fs::last_write_time(renamed, time);
    reject([&] { (void)check_content(); },
        "unchanged native object, size and write time authorized changed replacement bytes");
}
void replot_bootstrap_inspection(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    auto const directory = root / "replot-bootstrap"; fs::create_directory(directory); input = input.subspan(0, 2);
    auto const reference = directory / "reference.gplot"; direct(reference, input, cfg); auto const bytes = contents(reference);
    for (bool legacy : {true, false}) for (std::string const engine : {"incremental", "staged", "merged", "external"})
        for (std::string const state : {"empty", "ordinary", "orphan"})
        {
            ReplotInputs inputs; auto& review = inputs.review; review.farm.job_id = stream_state::digest(engine + state);
            review.farm.config.k = 18; review.farm.config.strength = 2;
            auto& destination = review.farm.directories.emplace_back(); destination.directory = file_io::path_text(directory);
            destination.directory_identity = farming_directory_identity(directory);
            destination.layout.files = 1; destination.layout.total_members = 2; destination.layout.group_members = 2; destination.layout.fixed_members = true;
            review.batches.resize(1); review.batches[0].final_bound_bytes = cfg.capacity_bytes;
            inputs.resources.native.engine = engine; ReplotJournal journal; journal.farm = review.farm;
            FarmingReplotDirectory metadata(directory, review.farm.job_id, true, legacy);
            auto const path = migration_stage_path(directory, review.farm.job_id, 0, legacy);
            if (state == "empty") { std::ofstream empty(path, std::ios::binary); }
            else
            {
                direct(path, input.subspan(0, 1), cfg);
                if (state == "orphan") { std::ofstream orphan(path, std::ios::binary | std::ios::app); orphan << "uncommitted tail"; }
            }
            auto const before = contents(path); Arguments args; args.max_ram = 2 * 1024 * mib; args.workers = cfg.workers;
            args.window = cfg.window_bytes; args.checkpoint_bytes = cfg.checkpoint_bytes; args.io_overlap = false;
            group_grow::farm::NativeRequest request;
            request.ram_bytes = args.max_ram; request.cpu_threads = cfg.workers; request.engine = engine;
            auto const inspected = inspect_replot_construction(args, inputs, journal, identity_from(identity()), nullptr, false, legacy);
            auto const expected_engine = state != "orphan" && (engine == "staged" || engine == "merged") ? engine : "incremental";
            require(!inspected.inspected.checkpoint && inspected.evidence.source_build.empty() && inspected.evidence.engine == expected_engine && contents(path) == before,
                "migration bootstrap inspection changed original dispatch, invented build authority or modified bytes");
            bool refused = false;
            try { (void)inspect_replot_construction(args, inputs, journal, identity_from(identity()), nullptr, true, legacy); }
            catch (std::runtime_error const&) { refused = true; }
            require(refused && contents(path) == before, "checkpoint-free bootstrap authorized a reviewed successor or changed bytes");
            {
                auto const execution = group_grow::farm::replot_execution_options(args, request);
                Construction output(file_io::path_text(path), configuration(execution, cfg.capacity_bytes, 0), true, identity(), engine, {}, 0, false);
                output.confirm_identity(); if (output.identity().pending) output.resume({});
                if (output.member_count() < input.size()) require(output.append(input.subspan(output.member_count())).accepted, "migration bootstrap rejected original recovery");
                output.finish(); require(!output.publish() && !publication::pending(path), "ordinary publication took ownership of a migration stage");
            }
            require(contents(path) == bytes, "read-only migration bootstrap inspection changed normal original recovery parity");
        }
}
void capacity_pressure(fs::path const& root, Members input, Config cfg)
{
    cfg.capacity_bytes = 9 * 1024 * 1024;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, 16);
    auto const path = root / "pressure-capacity.gplot";
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(18);
    {
        MergeEngine output(path.string(), cfg, false, identity()); output.confirm_identity();
        for (size_t member = 0; member < input.size(); ++member)
        {
            if (member + 1 == input.size())
            {
                auto const before = contents(path); auto const stamp = fs::last_write_time(path);
                auto const rejected = output.append(input);
                require(!rejected.accepted && rejected.attempted_peak_bytes > cfg.capacity_bytes &&
                    output.committed_member_count() == member && contents(path) == before && fs::last_write_time(path) == stamp,
                    "oversized batch rewrote committed runs before a smaller retry");
            }
            auto const sized = output.stats().sized_chunks;
            require(output.append(input.subspan(member, 1)).accepted, "capacity-pressure contribution did not fit");
            // Size the incoming contribution and, if needed, the joined group once.
            require(output.stats().sized_chunks - sized <= 2 * chunks, "compaction repeated exact group sizing");
        }
        require(output.stats().merge_passes && output.stats().max_active_runs <= MergeEngine::packing_inputs(cfg),
                "capacity pressure did not compact the bounded run set");
        auto const result = output.finish();
        require(result.peak_file_bytes <= cfg.capacity_bytes && cfg.capacity_bytes < result.final_bytes * 2 &&
            output.stats().reclaimed_bytes > result.final_bytes, "capacity compaction retained duplicate output space");
    }
    require(contents(path) == contents(root / "reference.gplot"), "capacity compaction changed canonical bytes");
    fs::remove(path);
    interruption(root, input, cfg, "merge-copy-committed:2");
}

std::pair<uint64_t, uint64_t> layout_fixture(fs::path const& path, Config cfg,
    std::span<uint8_t const> expected, unsigned order, uint64_t block_bytes = 0, uint64_t reserve_bytes = 0)
{
    MergeState arena(path.string(), cfg, false, identity()); arena.confirm();
    auto record = arena.layout(block_bytes ? block_bytes : MergeEngine::block_bytes(cfg));
    arena.initialize(record, arena.required_bytes(record, grow_add(expected.size(), reserve_bytes)));
    auto& state = arena.state;
    std::memcpy(&state.target, expected.data(), sizeof(Header)); state.members = state.target.group_size;
    state.finishing = true; state.final_bytes = expected.size(); state.phase = MergeState::Phase::layout;
    state.layout_blocks = uint32_t(MergeState::align(expected.size(), state.block_bytes) / state.block_bytes);
    uint32_t const count = state.layout_blocks, tail = state.block_limit - count;
    require(tail >= 2 && count > tail + 3 && expected.size() % state.block_bytes,
            "layout fixture needs spare blocks and a partial final block");
    std::fill(arena.map.begin(), arena.map.end(), MergeState::free_block);
    for (uint32_t i = 0; i < count; ++i) arena.map[i] = i;
    uint64_t moves = count, bytes = expected.size();
    if (order < 2)
    {
        for (uint32_t i = 0; i < count; ++i) arena.map[i] = i ? i - 1 : order ? count : count - 1;
        if (!order) { ++moves; bytes += expected.size() % state.block_bytes; }
    }
    else if (order == 2)
    {
        // A placed prefix, a cycle, and open chains whose sources occupy
        // every tail slot. The only initial vacancies are final positions.
        state.layout_done = 2;
        for (uint32_t i = 2; i < count - tail; ++i) arena.map[i] = i == 2 ? count - tail - 1 : i - 1;
        for (uint32_t i = count - tail; i < count; ++i) arena.map[i] = count + i - (count - tail);
        moves = count - 1; bytes -= state.block_bytes;
    }
    else if (order == 3)
    {
        for (uint32_t i = 0; i < tail; ++i) arena.map[i] = count + i;
        moves = tail; bytes = uint64_t(tail) * state.block_bytes;
    }
    else if (order == 4)
    {
        // Independent long chains must advance together rather than syncing
        // each dependent step of one chain before starting the next chain.
        for (uint32_t i = 0; i < count; ++i) arena.map[i] = i + tail;
    }
    else
    {
        // Several cycles can share existing durable tail spares. Include
        // logical block zero and leave the short final block in a cycle.
        for (uint32_t i = 0; i + 1 < count; i += 2)
        { arena.map[i] = i + 1; arena.map[i + 1] = i; }
        if (count % 2)
        {
            arena.map[count - 3] = count - 2; arena.map[count - 2] = count - 1; arena.map[count - 1] = count - 3;
        }
        moves += count / 2;
        bytes += uint64_t(count / 2 - 1) * state.block_bytes + expected.size() % state.block_bytes;
    }
    for (uint32_t i = 0; i < count; ++i)
    {
        uint64_t const offset = uint64_t(i) * state.block_bytes;
        auto block = expected.subspan(size_t(offset), size_t(std::min(state.block_bytes, expected.size() - offset)));
        arena.write(uint64_t(arena.map[i]) * state.block_bytes, block);
        if (!i)
        {
            Header marker = state.target; marker.version = MergeState::construction_version; marker.chunk_index_offset = state.anchor;
            arena.value(uint64_t(arena.map[i]) * state.block_bytes, marker);
        }
    }
    arena.relocate_checkpoint(); arena.validate(); return {moves, bytes};
}
void layout(fs::path const& root, Members input, Config cfg)
{
    auto reference = root / "layout-reference.gplot"; direct(reference, input.subspan(0, 1), cfg);
    auto expected = contents(reference); fs::remove(reference);
    auto path = root / "layout.gplot";
    cfg.capacity_bytes = cfg.window_bytes * 64;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, 16);
    require(MergeEngine::block_bytes(cfg) < cfg.checkpoint_bytes,
            "layout fixture must exercise the existing smaller-block policy");
    for (unsigned order : {0u, 1u, 2u, 3u, 4u, 5u})
    {
        auto const [moves, bytes] = layout_fixture(path, cfg, expected, order);
        {
            MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity(); output.finish();
            require(output.stats().layout_moves == moves && output.stats().layout_bytes == bytes,
                    "layout did not follow displacement chains and cycles");
            if (order == 3) require(output.stats().layout_batches < moves, "independent layout moves were not batched");
            if (order >= 4) require(output.stats().layout_batches <= (moves + 1) / 2,
                    "independent chains or cycles did not share durable checkpoints");
        }
        require(contents(path) == expected, "permuted layout changed canonical bytes"); fs::remove(path);
        for (auto const* point : {"merge-layout-partial", "merge-layout-written", "merge-layout-partial:3",
            "merge-layout-written:3", "merge-layout-move-flushed:2", "merge-checkpoint-partial:2",
            "merge-layout-move-committed:2"})
        {
            if (order == 3) break;
            layout_fixture(path, cfg, expected, order);
            auto const child = ::fork(); require(child >= 0, "cannot fork layout recovery test");
            if (!child)
            {
                ::setenv("XCHPLOT2_GROW_FAILPOINT", point, 1);
                try { complete(path, input.subspan(0, 1), true, cfg); }
                catch (std::exception const& error) { std::cerr << point << ": " << error.what() << '\n'; std::_Exit(1); }
                std::_Exit(0);
            }
            int status = 0;
            require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
                    "layout failpoint was not reached: " + std::string(point));
            complete(path, input.subspan(0, 1), true, cfg);
            require(contents(path) == expected, "permuted layout recovery differs: " + std::string(point)); fs::remove(path);
        }
    }
}
void checkpoint_geometry(fs::path const& root, Members input, Config cfg)
{
    auto reference = root / "checkpoint-reference.gplot"; direct(reference, input, cfg);
    auto const expected = contents(reference); fs::remove(reference);
    auto const path = root / "checkpoint.gplot";
    uint64_t const reserve = 1024 * 1024;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, uint16_t(input.size()));
    for (uint64_t block : {uint64_t(65536), uint64_t(131072), uint64_t(262144)})
    {
        for (unsigned order : {1u, 4u})
        {
            uint64_t previous = 0;
            for (uint64_t transaction : {uint64_t(262144), uint64_t(1048576)})
            {
                cfg.checkpoint_bytes = transaction;
                auto const [moves, bytes] = layout_fixture(path, cfg, expected, order, block, reserve);
                uint64_t batches = 0;
                {
                    MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity(); output.finish();
                    require(output.stats().layout_moves == moves && output.stats().layout_bytes == bytes && bytes == expected.size(),
                            "checkpoint geometry changed layout copy bytes");
                    batches = output.stats().layout_batches;
                    require(order != 1 || batches == moves, "dependent layout chain reused an uncommitted source");
                }
                require(contents(path) == expected, "checkpoint geometry changed canonical bytes"); fs::remove(path);
                if (previous && order == 4) require(batches < previous, "larger transaction did not batch independent chains");
                std::cout << "layout geometry block=" << block << " transaction=" << transaction << " dependent=" << (order == 1)
                          << " bytes=" << bytes << " moves=" << moves << " batches=" << batches << '\n';
                previous = batches;
            }
        }
    }
    // A saved layout may have a different block geometry from new builds.
    // Raising the request must preserve both its blocks and replay reserve.
    cfg.checkpoint_bytes = 262144;
    auto const [moves, bytes] = layout_fixture(path, cfg, expected, 4, 65536, reserve);
    uint64_t batches = 0;
    {
        MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity(); output.finish();
        batches = output.stats().layout_batches;
    }
    require(contents(path) == expected, "saved checkpoint geometry changed canonical bytes"); fs::remove(path);
    layout_fixture(path, cfg, expected, 4, 65536, reserve);
    cfg.checkpoint_bytes = 1048576;
    {
        MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity(); output.finish();
        require(output.stats().layout_batches == batches && output.stats().layout_moves == moves && output.stats().layout_bytes == bytes,
                "larger resume request exceeded the saved transaction reserve");
    }
    require(contents(path) == expected, "larger resume request changed canonical bytes"); fs::remove(path);
}
void placement_costs()
{
    require(merge_placement_bytes(4096, 8192, 8200, 0) == 8 &&
        merge_placement_bytes(4096, 8192, 8200, 9000) == 808 &&
        merge_placement_bytes(4096, 8192, 8200, 12288) == 4096 &&
        merge_placement_bytes(4096, 8192, 9300, 9000) == 1108,
            "placement credited bytes beyond its known prefix or proven terminal bound");
    Stats stats; stats.read_bytes = stats.written_bytes = 100;
    stats.read_ns = stats.write_ns = 100; stats.syncs = 2; stats.sync_ns = 20;
    require(prefer_merge_placement(stats, 100, 30, 1), "profitable placement checkpoint was rejected");
    require(!prefer_merge_placement(stats, 100, 200, 1), "placement omitted its checkpoint slot write");
    require(!prefer_merge_placement(stats, 10, 30, 1), "partial output received a full-block copy saving");
    require(!prefer_merge_placement(stats, 100, 30, 180), "placement ignored measured map/hash checkpoint cost");
    require(!prefer_merge_placement(stats, 100, 30, 171), "placement accepted less than its required saving");
    require(!prefer_merge_placement(stats, 100, 30, 0), "placement accepted missing checkpoint observations");
    stats.syncs = 0;
    require(!prefer_merge_placement(stats, 100, 30, 1), "placement accepted missing sync observations");
}
void placement(fs::path const& root, Config cfg)
{
    auto path = root / "placement.gplot";
    for (bool tail_available : {true, false})
    {
        MergeState arena(path.string(), cfg, false, identity()); arena.confirm();
        auto record = arena.layout(cfg.window_bytes);
        arena.initialize(record, arena.required_bytes(record, cfg.window_bytes * 16));
        auto& state = arena.state;
        state.live_bytes = state.block_bytes * 8;
        uint32_t const begin = uint32_t(state.live_bytes / state.block_bytes);
        if (!tail_available)
            for (uint32_t i = begin; i < state.block_limit; ++i) arena.map[i] = MergeState::reserved_block;
        MergeState::Run run;
        MergeState::Writer output(arena, run, cfg.window_bytes, true);
        std::vector<uint8_t> bytes(size_t(state.block_bytes * 3), 17); output.write(bytes); output.flush();
        auto blocks = arena.blocks(run);
        require(blocks.size() == 3 && blocks[2] == 2 &&
            (tail_available ? blocks[0] >= begin : blocks[0] == begin - 1 && blocks[1] == begin - 2),
                "canonical placement stole an imminent final position or failed its capacity fallback");
        auto const saved = arena.map;
        require(!arena.releasing(run, state.block_bytes - 1, blocks[0]) &&
            arena.releasing(run, state.block_bytes, blocks[0]) &&
            !arena.releasing(run, state.block_bytes, blocks[1]) && !arena.releasing(run, run.bytes, 0) &&
            arena.map == saved && !run.consumed && !run.released,
                "placement query freed a live or partial input block");
        output.write(std::span(bytes).first(1)); output.flush();
        auto const terminal = arena.blocks(run).back();
        require(!arena.releasing(run, run.bytes - 1, terminal) && arena.releasing(run, run.bytes, terminal),
                "placement query did not preserve the partial terminal input block");
        arena.release(run, run.bytes);
        require(!arena.releasing(run, run.bytes, terminal), "placement query revisited an already released terminal block");
        fs::remove(path);
    }
}

void packing_windows(fs::path const& root, Config cfg)
{
    auto dense = members(24, 96); auto reference = root / "packing-window-reference.gplot";
    cfg.window_bytes = 32768; cfg.checkpoint_bytes = 65536;
    cfg.memory_limit_bytes = 1024ull * 1024 * 1024;
    direct(reference, dense, cfg); auto const expected = contents(reference);
    Engine ordinary(reference.string(), cfg, true, identity());
    require(ordinary.largest_chunk() > 4096, "packing window fixture must cross several saved blocks");
    for (unsigned workers : {1u, 2u})
    for (bool overlap : {false, true})
    {
        auto path = root / "packing-window.gplot"; auto initial = cfg;
        initial.window_bytes = 4096; initial.checkpoint_bytes = 4096;
        initial.workers = 1; initial.io_overlap = false;
        {
            MergeEngine output(path.string(), initial, false, identity()); output.confirm_identity();
            require(output.append(Members(dense).subspan(0, 8)).accepted, "small-block packing input did not fit");
        }
        cfg.workers = workers; cfg.io_overlap = overlap;
        complete(path, dense, true, cfg, 16);
        require(contents(path) == expected, "changed packing windows or concurrency changed canonical bytes");
        fs::remove(path);
    }
    fs::remove(reference);
}

void packing_reads(fs::path const& root, Config cfg)
{
    auto dense = members(8, 96); auto const reference = root / "packing-read-reference";
    cfg.window_bytes = 32768; cfg.checkpoint_bytes = 65536;
    cfg.memory_limit_bytes = 1024ull * 1024 * 1024;
    direct(reference, dense, cfg); auto const expected = contents(reference);
    for (bool overlap : {false, true})
    {
        auto const path = root / (overlap ? "packing-reads-overlap" : "packing-reads-serial");
        cfg.workers = 2; cfg.io_overlap = overlap;
        {
            MergeEngine output(path.string(), cfg, false, identity()); output.confirm_identity();
            for (size_t i = 0; i < dense.size(); ++i)
                require(output.append(Members(dense).subspan(i, 1)).accepted, "packing read contribution did not fit");
        }
        uint64_t source_bytes = 0;
        {
            MergeState saved(path.string(), cfg, true, identity());
            require(saved.state.run_count < dense.size(), "packing read fixture did not combine contribution packets");
            for (size_t i = 0; i < saved.state.run_count; ++i) source_bytes += saved.state.runs[i].bytes;
        }
        {
            MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity(); output.finish();
            // A size lookahead may fetch each packet header separately, but
            // its subsequent payload read must not reload the preread window.
            uint64_t const headers = PlotGroupFile::getChunkCountForK(18) * dense.size() * sizeof(MergeState::Packet);
            require(output.stats().phases[size_t(WorkPhase::pack)].read_bytes <= source_bytes + headers &&
                contents(path) == expected, "packing reread payload windows while sizing chunks or changed canonical bytes");
        }
        fs::remove(path);
    }
    fs::remove(reference);
}

void placement_recovery(fs::path const& root, Config cfg)
{
    auto dense = members(8, 96); auto reference = root / "placement-reference.gplot";
    cfg.window_bytes = 32768; cfg.checkpoint_bytes = 262144;
    cfg.memory_limit_bytes = 1024ull * 1024 * 1024;
    direct(reference, dense, cfg); auto const expected = contents(reference);
    for (unsigned workers : {1u, 2u})
    for (auto const* point : {"merge-pack-placement-flushed", "merge-pack-placement-committed"})
    {
        auto path = root / "placement-recovery.gplot";
        {
            MergeState arena(path.string(), cfg, false, identity()); arena.confirm();
            auto const record = arena.layout(4096);
            arena.initialize(record, arena.required_bytes(record, 0)); arena.validate();
        }
        cfg.workers = workers; cfg.io_overlap = workers > 1;
        {
            MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity();
            require(output.append(dense).accepted, "placement recovery input did not fit");
        }
        auto const child = ::fork(); require(child >= 0, "cannot fork placement recovery test");
        if (!child)
        {
            ::setenv("XCHPLOT2_GROW_FAILPOINT", point, 1);
            try
            {
                MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity();
                // Synthetic slow-read evidence makes this policy branch
                // deterministic; the underlying Stats object is mutable.
                auto& stats = const_cast<Stats&>(output.stats());
                stats.read_bytes = 1; stats.read_ns = 1000000000000000ull;
                output.finish();
            }
            catch (std::exception const& error) { std::cerr << point << ": " << error.what() << '\n'; std::_Exit(1); }
            std::_Exit(0);
        }
        int status = 0;
        require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
                "placement recovery failpoint was not reached: " + std::string(point));
        complete(path, dense, true, cfg);
        require(contents(path) == expected, "placement checkpoint recovery changed canonical bytes"); fs::remove(path);
    }
    fs::remove(reference);
}

void placement_bounds(fs::path const& root, Config cfg)
{
    auto dense = members(8, 96); auto reference = root / "placement-bound-reference.gplot";
    cfg.window_bytes = 32768; cfg.checkpoint_bytes = 262144;
    cfg.memory_limit_bytes = 1024ull * 1024 * 1024; cfg.workers = 1; cfg.io_overlap = false;
    direct(reference, dense, cfg); auto const expected = contents(reference);
    Engine ordinary(reference.string(), cfg, true, identity());
    Stats evidence; evidence.read_bytes = evidence.written_bytes = 1000000000;
    evidence.read_ns = 1000000000000000ull; evidence.write_ns = 40000000000000ull;
    evidence.syncs = evidence.sync_ns = 2;
    for (unsigned mode : {0u, 1u, 2u, 3u})
    {
        auto path = root / "placement-bound.gplot";
        if (mode == 3)
        {
            // One checkpoint must save several adjacent final copies to
            // pay for these flushes. A single crossed block is insufficient.
            evidence.write_ns = 0;
            evidence.syncs = 1000000000; evidence.sync_ns = 2000000000000000000ull;
        }
        {
            MergeState arena(path.string(), cfg, false, identity()); arena.confirm();
            auto const record = arena.layout(4096);
            require(prefer_merge_placement(evidence, record.block_bytes, record.slot_bytes, 1) == (mode != 3) &&
                prefer_merge_placement(evidence, 2 * record.block_bytes, record.slot_bytes, 1) &&
                !prefer_merge_placement(evidence, ordinary.largest_chunk(), record.slot_bytes, 1),
                    "placement bound fixture must distinguish whole-block and current-chunk savings");
            arena.initialize(record, arena.required_bytes(record, 0));
        }
        auto const child = ::fork(); require(child >= 0, "cannot fork placement bound test");
        if (!child)
        {
            ::setenv("XCHPLOT2_GROW_FAILPOINT", "merge-pack-placement-flushed", 1);
            auto finish = [&](MergeEngine& output)
            {
                // Only policy evidence is synthetic. A real committed
                // contribution establishes the transient size bound.
                auto& stats = const_cast<Stats&>(output.stats());
                stats.read_bytes = evidence.read_bytes; stats.read_ns = evidence.read_ns;
                stats.written_bytes = evidence.written_bytes; stats.write_ns = evidence.write_ns;
                stats.syncs = evidence.syncs; stats.sync_ns = evidence.sync_ns;
                output.finish();
            };
            try
            {
                {
                    MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity();
                    require(output.append(dense).accepted, "placement bound input did not fit");
                    if (mode == 1)
                    {
                        timespec const times[2]{{0, UTIME_OMIT}, {1, 0}};
                        require(!::utimensat(AT_FDCWD, path.c_str(), times, 0), "cannot change placement source timestamp");
                    }
                    if (mode != 2) finish(output);
                }
                if (mode == 2)
                {
                    MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity(); finish(output);
                }
            }
            catch (std::exception const& error) { std::cerr << error.what() << '\n'; std::_Exit(1); }
            std::_Exit(0);
        }
        int status = 0;
        bool const retained = mode == 0 || mode == 3;
        require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == (retained ? 86 : 0),
                "placement used an invalidated bound or failed to retain its committed bound");
        if (retained) complete(path, dense, true, cfg);
        require(contents(path) == expected, "placement bound invalidation changed canonical bytes"); fs::remove(path);
    }
    fs::remove(reference);
}

void single_pass(fs::path const& root, Members input, Config cfg)
{
    std::vector<Member> compact;
    for (size_t i = 0; i < input.size(); ++i)
    {
        compact.emplace_back(std::vector<uint64_t>(input[i].raw().begin(), input[i].raw().end()));
        compact.back().compact(18);
    }
    auto path = root / "single-pass.gplot";
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(18);
    {
        MergeEngine output(path.string(), cfg, false, identity()); output.confirm_identity();
        for (size_t member = 0; member < compact.size(); ++member)
        {
            auto const sized = output.stats().sized_chunks, encoded = output.stats().encode_chunks;
            require(output.append(Members(compact).subspan(member, 1)).accepted,
                    "bounded compact contribution did not fit");
            require(output.stats().sized_chunks == sized && output.stats().encode_chunks == encoded + chunks,
                    "bounded compact contribution repeated FSE sizing");
        }
        output.finish();
    }
    require(contents(path) == contents(root / "reference.gplot"), "single-pass compact contribution changed canonical bytes");
    fs::remove(path);

    // Borrowed/raw views keep the full sizing path. Resumed or changed saved
    // sources also require their exact summary-to-payload validation.
    {
        Member borrowed = Member::borrowed(input[0].raw());
        MergeEngine output(path.string(), cfg, false, identity()); output.confirm_identity();
        require(output.append(Members(&borrowed, 1)).accepted && output.stats().sized_chunks >= chunks,
                "borrowed contribution bypassed exact sizing");
    }
    {
        MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity();
        require(output.append(Members(compact).subspan(1, 1)).accepted && output.stats().sized_chunks >= chunks,
                "resumed contribution bypassed exact source validation");
        auto const sized = output.stats().sized_chunks;
        fs::last_write_time(path, fs::last_write_time(path) + std::chrono::seconds(1));
        require(output.append(Members(compact).subspan(2, 1)).accepted && output.stats().sized_chunks > sized,
                "changed saved source bypassed exact validation");
    }
    fs::remove(path);

    auto tight = cfg;
    tight.window_bytes = 4096; tight.checkpoint_bytes = 4096;
    for (;;)
    {
        tight.memory_limit_bytes = MergeEngine::memory_bytes(18, tight, 16);
        auto const measured = complete(path, input, false, tight, input.size()); fs::remove(path);
        if (measured.peak_file_bytes == tight.capacity_bytes) break;
        require(measured.peak_file_bytes < tight.capacity_bytes, "compact capacity fixture exceeded its cap");
        tight.capacity_bytes = measured.peak_file_bytes;
    }
    tight.capacity_bytes -= tight.window_bytes;
    tight.memory_limit_bytes = MergeEngine::memory_bytes(18, tight, 16);
    {
        MergeEngine output(path.string(), tight, false, identity()); output.confirm_identity();
        auto excess_raw = members(input.size() * 2);
        std::vector<Member> excess;
        for (auto& raw : excess_raw)
        { excess.emplace_back(std::move(raw)); excess.back().compact(18); }
        auto const before = contents(path); auto const stamp = fs::last_write_time(path);
        require(!output.append(excess).accepted && contents(path) == before && fs::last_write_time(path) == stamp,
                "compact capacity rejection changed the committed destination");
        auto const sized = output.stats().sized_chunks;
        require(output.append(compact).accepted && output.stats().sized_chunks >= sized + chunks,
                "near-capacity compact contribution did not retain exact sizing fallback");
        auto const result = output.finish();
        require(result.peak_file_bytes <= tight.capacity_bytes, "compact fallback exceeded strict capacity");
    }
    require(contents(path) == contents(root / "reference.gplot"), "compact sizing fallback changed canonical bytes");
    fs::remove(path);
    // Both boundaries follow actual provisional file writes, while the
    // previous run checkpoint still owns the whole batch.
    for (auto const* point : {"merge-contribution-partial", "merge-contribution-flushed"})
    {
        interruption(root, compact, cfg, point);
        interruption(root, compact, cfg, point, true);
    }
}

void fresh_payload_forecast(fs::path const& root, Config cfg)
{
#ifdef __linux__
    {
        auto const path = (root / "fresh-writer.gplot").string();
        auto bootstrap = cfg; bootstrap.identify_new_output = true;
        farm::inventory_detail::Handle owner(create_group_target(path, bootstrap, identity(), incremental_bootstrap_version));
        farm::inventory_detail::Handle competitor(publication::open(path, file_io::read_write | file_io::close_on_exec | file_io::no_follow));
        require(file_io::lock_file(competitor.fd, file_io::lock_exclusive | file_io::lock_nonblocking) &&
            (errno == EWOULDBLOCK || errno == EAGAIN), "fresh farm group lost its lock before engine admission");
        require(!file_io::lock_file(owner.fd, file_io::lock_exclusive | file_io::lock_nonblocking),
            "the original writer could not retain its own lock");
        owner = {};
        require(!file_io::lock_file(competitor.fd, file_io::lock_exclusive | file_io::lock_nonblocking),
            "the fresh farm group remained locked after its owner exited");
        competitor = {};
        publication::remove(path);
    }
#endif
    auto raw = members(1, 32);
    std::array<Member, 1> input{Member(std::move(raw.front()))};
    input.front().compact(18);
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(18);
    auto const base = ChunkCodec::estimate_base();
    auto const cost = ChunkCodec::estimate_work(18, 0, input.front().view().region(0).size()) - base;
    cfg.workers = 1; cfg.io_overlap = true; cfg.automatic_checkpoints = false;
    std::vector<uint8_t> expected;
    uint64_t payload_bytes = 0;
    for (auto [windows, checkpoints] : {std::pair{1u, false}, std::pair{2u, false}, std::pair{8u, false}, std::pair{8u, true}})
    {
        cfg.codec_bytes = 2 * (base + cost * (chunks / windows));
        cfg.checkpoint_bytes = checkpoints ? payload_bytes / 2 : cfg.capacity_bytes;
        cfg.memory_limit_bytes = Engine::memory_bytes(18, cfg, 1, 0, 1);
        auto const path = root / ("fresh-payload-" + std::to_string(windows) + (checkpoints ? "-sync" : "") + ".gplot");
        struct Sample { uint64_t windows, checkpoints, peak; long double remaining; };
        std::vector<Sample> observed;
        Engine output(path.string(), cfg, false, identity()); output.confirm_identity();
        output.fresh_write([&](uint64_t peak, long double remaining)
        {
            observed.push_back({output.stats().overlap_windows, output.stats().checkpoints, peak, remaining});
        });
#ifdef GROW_TEST_WRAP_PWRITE
        size_t header_write = 0;
        construction_write_observer = [&](int, size_t bytes, off_t offset)
        {
            if (!offset) header_write = bytes;
        };
#endif
        auto const result = output.append(Members(std::span<Member const>(input)));
#ifdef GROW_TEST_WRAP_PWRITE
        construction_write_observer = {};
        require(header_write == sizeof(Header), "normal publication split the final header at a fault injection boundary");
#endif
        require(result.accepted && result.fresh_single_pass && output.stats().overlap_windows == windows - 1,
            "fresh payload forecast fixture did not produce its exact codec windows");
        if (windows == 1) require(observed.empty(), "a terminal window offered a successor");
        else
        {
            require(observed.size() == (checkpoints ? 2 : 1) && observed.front().windows == std::min(windows - 1, 2u) &&
                std::ranges::all_of(observed, [&](auto const& sample)
                    { return sample.peak >= result.attempted_peak_bytes && sample.remaining > 0; }),
                "the fresh writer offered a startup sample or lost its admitted allocation");
            if (checkpoints) require(observed.back().windows > observed.front().windows &&
                observed.back().checkpoints > observed.front().checkpoints,
                "the first completed checkpoint did not refine the steady writer forecast");
        }
        auto const actual = contents(path);
        if (expected.empty())
        {
            expected = actual;
            payload_bytes = output.identity().header.chunk_index_offset - identity().header.chunk_index_offset;
        }
        else require(actual == expected, "fresh payload timing changed canonical bytes");
        if (!checkpoints)
        {
            auto const forecast = construction_forecast(18, cfg, 0, 0, 1, 1, payload_bytes);
            require(output.stats().syncs == forecast.incremental.syncs,
                "the fresh writer and planner disagree on durable flushes for a single transaction");
        }
    }
}

void contribution_consumption(fs::path const& root, Members input, Config cfg)
{
    using grow_controller_test::Construction;
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(18);
    auto fresh = [&]
    {
        std::vector<Member> result;
        for (size_t i = 0; i < input.size(); ++i)
        {
            result.emplace_back(std::vector<uint64_t>(input[i].raw().begin(), input[i].raw().end()));
            result.back().compact(18);
        }
        return result;
    };
    for (auto const* mode : {"merged", "staged"}) for (bool overlap : {false, true})
    {
        cfg.io_overlap = overlap;
        cfg.memory_limit_bytes = std::max({Engine::memory_bytes(18, cfg, uint16_t(input.size())),
            MergeEngine::memory_bytes(18, cfg, uint16_t(input.size())), StagingEngine::memory_bytes(18, cfg, uint16_t(input.size()))});
        auto const path = root / (std::string("consumed-") + mode + (overlap ? "-overlap" : "-serial"));
        auto incoming = fresh(); uint64_t previous = 0, remaining = 0, calls = 0;
        for (auto const& member : incoming) remaining += member.storage_bytes();
        {
            Construction engine(path.string(), cfg, false, identity(), mode); engine.confirm_identity();
            engine.consumed([&](uint64_t first)
            {
                require(first >= previous && first <= chunks, "contribution consumption moved backwards");
                previous = first; ++calls; uint64_t bytes = 0;
                for (auto& member : incoming) { member.release_before(first); bytes += member.storage_bytes(); }
                require(bytes <= remaining, "contribution consumption increased resident memory"); remaining = bytes;
            });
            require(engine.append(incoming).accepted && calls > 1 && previous == chunks &&
                remaining == incoming.size() * FragmentBoundaries::allocation_bytes(size_t(chunks), input[0].size()),
                "contribution encoding retained consumed input pages");
            engine.consumed({}); engine.finish();
        }
        require(contents(path) == contents(root / "reference.gplot"), "consumed contribution changed canonical output");
        fs::remove(path);
        incoming = fresh(); calls = 0; bool interrupted = false;
        try
        {
            Construction engine(path.string(), cfg, false, identity(), mode); engine.confirm_identity();
            engine.consumed([&](uint64_t first)
            {
                for (auto& member : incoming) member.release_before(first);
                if (++calls == 2) throw std::runtime_error("interrupt consumed contribution");
            });
            (void)engine.append(incoming);
        }
        catch (std::runtime_error const& error) { interrupted = std::string(error.what()) == "interrupt consumed contribution"; }
        require(interrupted, "consumed contribution interruption was not exercised");
        {
            Construction engine(path.string(), cfg, true, identity(), mode); engine.confirm_identity();
            require(engine.append(input).accepted, "interrupted contribution could not regenerate its input"); engine.finish();
        }
        require(contents(path) == contents(root / "reference.gplot"), "consumed contribution recovery changed canonical output");
        fs::remove(path);
    }
}

void contribution_pipeline(fs::path const& root, Config cfg)
{
    auto const directory = root / "contributions"; fs::create_directory(directory);
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(18);
    uint64_t const range = 1ull << (18 + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
    std::vector<std::vector<uint64_t>> raw(3);
    for (size_t member = 0; member < raw.size(); ++member)
        for (uint64_t chunk = 0; chunk < chunks; ++chunk)
        {
            uint64_t const count = chunk % 17 ? 32 : 256;
            for (uint64_t symbol = 0; symbol < count; ++symbol)
            {
                uint64_t const value = chunk * range + symbol * (range / count) + member + 7;
                raw[member].push_back(value);
                if (symbol == 3) raw[member].push_back(value);
            }
        }
    cfg.window_bytes = 4096; cfg.checkpoint_bytes = 65536;
    cfg.memory_limit_bytes = std::max(Engine::memory_bytes(18, cfg, uint16_t(raw.size())),
        MergeEngine::memory_bytes(18, cfg, uint16_t(raw.size())));
    auto const reference = directory / "reference.gplot"; direct(reference, raw, cfg);
    auto const expected = contents(reference);
    std::vector<Member> compact;
    for (auto const& member : raw) { compact.emplace_back(std::vector<uint64_t>(member)); compact.back().compact(18); }
    std::optional<std::pair<uint64_t, uint64_t>> admission;
    for (unsigned workers : {1u, 4u})
        for (bool overlap : {false, true})
        {
            cfg.workers = workers; cfg.io_overlap = overlap;
            cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, uint16_t(compact.size()));
            auto const path = directory / (std::to_string(workers) + (overlap ? "-overlap.gplot" : "-serial.gplot"));
            MergeEngine output(path.string(), cfg, false, identity()); output.confirm_identity();
            auto const result = output.append(compact);
            require(result.accepted && !output.stats().sized_chunks,
                    "immutable contribution did not retain single-pass admission");
            auto const bounds = std::pair(result.attempted_final_bytes, result.attempted_peak_bytes);
            if (!admission) admission = bounds;
            require(bounds == *admission, "parallel summary reduction changed capacity admission");
            require(bool(output.stats().overlap_windows) == (overlap && workers > 1),
                    "contribution overlap did not follow the requested worker/window policy");
            auto const final = output.finish();
            require(final.peak_file_bytes <= cfg.capacity_bytes && contents(path) == expected,
                    "bounded contribution pipeline changed canonical bytes or exceeded capacity");
        }

    // A chunk that needs the aggregate codec allowance must still work with
    // overlap requested. Use the codec's admission estimate for this fixture.
    std::vector<FragmentRegion> regions(compact.size());
    uint64_t required = ChunkCodec::estimate_base(), incoming_work = 0;
    for (uint64_t chunk = 0; chunk < chunks; ++chunk)
    {
        uint64_t symbols = 0;
        for (size_t member = 0; member < compact.size(); ++member)
        { regions[member] = compact[member].view().region(chunk); symbols += regions[member].size(); }
        auto const detail = ChunkCodec::fresh_summary(18, chunk, regions);
        auto const most = ChunkCodec::size_bounds(detail).second;
        incoming_work = std::max(incoming_work, ChunkCodec::estimate_work(18, 0, symbols));
        required = std::max({required, incoming_work, ChunkCodec::estimate_work(18, most + 8, 0)});
    }
    cfg.codec_bytes = required; cfg.workers = 4; cfg.io_overlap = true;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, uint16_t(compact.size()));
    auto const fallback = directory / "codec-fallback.gplot";
    {
        MergeEngine output(fallback.string(), cfg, false, identity()); output.confirm_identity();
        require(output.append(compact).accepted && !output.stats().overlap_windows &&
            output.stats().contribution_workers == 1, "tight codec budget did not retain serial contribution fallback");
        output.finish();
    }
    require(contents(fallback) == expected, "tight codec budget changed packed output");

    // Discarding duplicates in the admission estimate would incorrectly
    // enable overlap just below the incoming window's scratch requirement.
    auto const interrupted = directory / "packing-interrupted.gplot";
    cfg.codec_bytes = 2 * incoming_work - 1;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, uint16_t(compact.size()));
    {
        auto bounded = cfg; MergeEngine* live = nullptr;
        bounded.cancelled = [&] { return live && live->stats().packing_workers; };
        MergeEngine output(interrupted.string(), bounded, false, identity()); output.confirm_identity();
        require(output.append(compact).accepted && !output.stats().sized_chunks && !output.stats().overlap_windows,
            "compact contribution ignored duplicates in its scratch estimate");
        // Interrupt preparation of the next window after scheduling the
        // first encode. Its borrowed inputs must survive until the join.
        auto const encoded = output.stats().encode_chunks;
        live = &output; bool stopped = false;
        try { (void)output.finish(); } catch (ConstructionInterrupted const&) { stopped = true; }
        require(stopped && output.stats().encode_chunks == encoded, "packing did not stop before emitting the first window");
    }
    complete(interrupted, compact, true, cfg);
    require(contents(interrupted) == expected, "interrupted packing changed resumed canonical bytes");

    // Fail a later bounded summary window, then reuse the same destination.
    // All queued readers must finish before their borrowed regions go away.
    auto damaged = raw;
    damaged[0].erase(std::lower_bound(damaged[0].begin(), damaged[0].end(), (chunks - 1) * range), damaged[0].end());
    std::vector<Member> invalid;
    for (auto& member : damaged) { invalid.emplace_back(std::move(member)); invalid.back().compact(18); }
    cfg = configuration(); cfg.workers = 4; cfg.io_overlap = true; cfg.window_bytes = 4096;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, uint16_t(compact.size()));
    auto const failed = directory / "summary-failure.gplot";
    {
        MergeEngine output(failed.string(), cfg, false, identity()); output.confirm_identity();
        bool rejected = false;
        try { (void)output.append(invalid); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected && !output.committed_member_count() && !fs::file_size(failed),
                "failed parallel summary scan changed the destination");
        require(output.append(compact).accepted, "parallel summary failure prevented a valid retry"); output.finish();
    }
    require(contents(failed) == expected, "parallel summary retry changed canonical bytes");

#ifdef GROW_TEST_WRAP_PWRITE
    auto const write_failed = directory / "writer-failure.gplot";
    {
        MergeEngine output(write_failed.string(), cfg, false, identity()); output.confirm_identity();
        require(output.append(Members(compact).subspan(0, 1)).accepted, "writer failure prefix did not fit");
    }
    std::pair<uint64_t, uint64_t> failure_range;
    {
        MergeState saved(write_failed.string(), cfg, true, identity());
        auto const free = std::find(saved.map.begin(), saved.map.begin() + saved.state.block_limit, MergeState::free_block);
        require(free != saved.map.begin() + saved.state.block_limit, "writer failure fixture has no free block");
        uint64_t const begin = uint64_t(free - saved.map.begin()) * saved.state.block_bytes;
        require(cfg.window_bytes < saved.state.block_bytes, "writer failure fixture needs multiple writes per block");
        // Let the first full provisional buffer reach disk before failing a
        // later write while another bounded encode has been scheduled.
        failure_range = {begin + cfg.window_bytes, begin + saved.state.block_bytes};
    }
    {
        MergeEngine output(write_failed.string(), cfg, true, identity()); output.confirm_identity();
        struct DisableFailure { ~DisableFailure() { fail_write.store(false, std::memory_order_release); } } disable;
        fail_write_begin.store(failure_range.first, std::memory_order_relaxed);
        fail_write_end.store(failure_range.second, std::memory_order_relaxed);
        fail_write.store(true, std::memory_order_release); bool rejected = false;
        try { (void)output.append(Members(compact).subspan(1)); }
        catch (std::runtime_error const& error)
        { rejected = std::string_view(error.what()).starts_with("cannot write merged destination"); }
        require(rejected && !fail_write.load(std::memory_order_acquire) && output.stats().overlap_windows && output.committed_member_count() == 1,
                "provisional writer failure did not drain a pending contribution window");
    }
    complete(write_failed, compact, true, cfg);
    require(contents(write_failed) == expected, "provisional writer failure changed resumed canonical bytes");
#endif

    auto denied = cfg; --denied.memory_limit_bytes;
    bool rejected = false;
    try
    {
        MergeEngine output((directory / "memory-denied.gplot").string(), denied, false, identity());
        output.confirm_identity(); (void)output.append(compact);
    }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "bounded contribution descriptors bypassed memory admission");

    // These exits occur after provisional writes while the following encode
    // may still be running; recovery must discard the whole uncommitted run.
    for (auto const* point : {"merge-contribution-partial", "merge-contribution-flushed"})
    {
        interruption(directory, compact, cfg, point);
        interruption(directory, compact, cfg, point, true);
    }

    // One task's member descriptors can exceed a tiny I/O window. Its batch
    // metadata is bounded even when the chunk cannot use the size-index code.
    auto sparse = members(size_t(cfg.window_bytes / sizeof(FragmentRegion) + 1), 3);
    std::vector<Member> many;
    for (auto const& member : sparse) { many.emplace_back(std::vector<uint64_t>(member)); many.back().compact(18); }
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, uint16_t(many.size()));
    auto const sparse_path = directory / "sparse.gplot";
    {
        MergeEngine output(sparse_path.string(), cfg, false, identity()); output.confirm_identity();
        require(!output.append(many).accepted && !output.committed_member_count() && !fs::file_size(sparse_path),
                "oversized task descriptors bypassed bounded chunk admission");
        require(output.append(compact).accepted, "oversized task descriptors prevented a valid retry"); output.finish();
    }
    require(contents(sparse_path) == expected, "oversized task descriptors changed the subsequent output");
}

template<class F> void rejects_unchanged(fs::path const& path, F&& operation)
{
    auto const before = contents(path); auto const stamp = fs::last_write_time(path);
    bool rejected = false;
    try { operation(); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected && contents(path) == before && fs::last_write_time(path) == stamp,
            "invalid merged recovery changed committed bytes");
}
void admission(fs::path const& root, Members input, Config cfg)
{
    auto path = root / "capacity.gplot";
    auto const measured = complete(path, input, false, cfg);
    fs::remove(path);
    cfg.capacity_bytes = measured.peak_file_bytes;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, 16);
    auto const tight = complete(path, input, false, cfg);
    require(tight.peak_file_bytes <= cfg.capacity_bytes && contents(path) == contents(root / "reference.gplot"),
            "near-capacity merge differs");
    fs::remove(path);
    for (auto const* point : {"merge-pack-committed:2", "merge-layout-partial"})
        interruption(root, input, cfg, point);

    // Capacity denial of a complete ordinary group is read-only, including
    // when its trailing recovery metadata cannot be admitted at all.
    direct(path, input.subspan(0, 1), configuration());
    cfg.capacity_bytes = fs::file_size(path); cfg.memory_limit_bytes = configuration().memory_limit_bytes;
    auto const before = contents(path); auto const stamp = fs::last_write_time(path);
    {
        MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity();
        require(!output.append(input.subspan(1, 1)).accepted, "full ordinary destination admitted merge workspace");
    }
    require(contents(path) == before && fs::last_write_time(path) == stamp, "capacity denial changed ordinary group");
    fs::remove(path);

    for (unsigned corruption : {0u, 1u, 2u, 3u})
    {
        cfg = configuration();
        {
            MergeEngine output(path.string(), cfg, false, identity()); output.confirm_identity();
            require(output.append(input.subspan(0, 1)).accepted, "corruption fixture did not fit");
        }
        auto smaller = cfg; smaller.codec_bytes = 1;
        rejects_unchanged(path, [&] { MergeEngine output(path.string(), smaller, true, identity()); });
        {
            MergeState arena(path.string(), cfg, true, identity()); arena.confirm();
            if (corruption == 1)
            {
                arena.map[arena.state.runs[0].head] = arena.state.runs[0].head;
                arena.checkpoint("test-corrupt-map");
            }
            else if (corruption == 0)
            {
                uint64_t const offset = uint64_t(arena.state.summary.head) * arena.state.block_bytes;
                auto byte = arena.value<uint8_t>(offset); byte ^= 1; arena.value(offset, byte); arena.sync();
            }
            else if (corruption == 2)
            {
                for (unsigned slot = 0; slot < 2; ++slot)
                {
                    uint64_t const offset = arena.state.anchor + 2 * arena.alignment() + slot * arena.state.slot_bytes;
                    auto byte = arena.value<uint8_t>(offset); byte ^= 1; arena.value(offset, byte);
                }
                arena.sync();
            }
            else
            {
                arena.state.chunk = 1; arena.checkpoint("test-corrupt-phase");
            }
        }
        rejects_unchanged(path, [&]
        {
            MergeEngine output(path.string(), cfg, true, identity()); output.confirm_identity();
            (void)output.append(input.subspan(1, 1));
        });
        fs::remove(path);
    }
}
void writers(fs::path const& root)
{
    std::array<StorageDevice, 5> drives{{{"a", {"one"}}, {"b", {"two"}}, {"c", {"one", "three"}},
        {"d", {"three"}}, {"e", {"four"}}}};
    auto groups = writer_groups(drives);
    require(groups[0] == groups[2] && groups[2] == groups[3] && groups[0] != groups[1] && groups[1] != groups[4],
            "overlapping physical drives got independent writers");
    drives[4].drives.clear(); groups = writer_groups(drives);
    require(groups[0] == groups[2] && groups[0] == groups[3] && groups[0] != groups[1] &&
        storage_may_overlap(drives[0], drives[4]) && storage_may_overlap(drives[1], drives[4]),
        "unknown physical topology bypassed writer conflicts or merged independent peers");
    std::array<FarmingDirectory, 5> legacy{};
    auto restored = farming_writer_groups(drives, legacy);
    require(std::all_of(restored.begin(), restored.end(), [](auto group) { return group == 0; }),
        "an older all-serialized farming plan acquired new identity resources");
    std::stringstream fields;
    FarmingDestination hidden; hidden.opaque_backing = true;
    farming_storage_write(fields, {}, farming_storage_fields);
    farming_storage_write(fields, hidden, farming_storage_overrides(hidden, {}));
    auto previous = farming_storage_read(fields, {}, true);
    require(!previous.opaque_backing && farming_storage_read(fields, previous, false, true).opaque_backing,
        "legacy farming defaults or the current hidden-volume override failed to round-trip");
    FarmingState state; state.version = 8; state.config.k = 20;
    state.config.group_members_override = state.config.collection_slots_override = 1;
    state.directories.resize(1); auto& saved = state.directories.front();
    saved.storage.capacity_bytes = UINT64_C(1) << 30; saved.storage.max_total_members = 1;
    saved.storage = farming_storage_profile(saved.storage);
    saved.layout = farming_detail::candidate(state.config, saved.storage, 1, 1, 0, 1);
    auto live = saved.storage; live.read_bytes_per_second = 1;
    std::vector<std::vector<uint16_t>> members{{1}};
    auto const reviewed = farming_assess_state(state, members, UINT64_C(64) << 20);
    auto const tightened = farming_assess_state(state, members, UINT64_C(64) << 20, nullptr, std::span(&live, 1));
    require(tightened.response_bound_seconds > reviewed.response_bound_seconds && !tightened.feasible &&
        saved.storage.read_bytes_per_second > live.read_bytes_per_second,
        "saved farming admission ignored a slower observed path or overwrote its reviewed storage");
    auto const device = storage_device(root);
    require(!device.filesystem.empty(), "destination filesystem identity is missing");
    std::shared_mutex possible_alias;
    std::vector<int> order;
    OrderedWriter writer([] {}, &possible_alias);
    std::promise<void> started, release; auto signal = release.get_future().share();
    auto first = writer.submit([&, signal] { started.set_value(); signal.wait(); order.push_back(1); });
    started.get_future().get();
    auto second = writer.submit([&] { order.push_back(2); });
    require(!writer.has_room() && writer.busy(), "ordered writer did not bound its pending queue");
    bool rejected = false;
    try { (void)writer.submit([] {}); } catch (std::exception const&) { rejected = true; }
    require(rejected, "ordered writer accepted an unbounded queue");
    {
        OrderedWriter independent([] {}, &possible_alias);
        auto separate = independent.submit([] {}); separate.get();
        require(first.wait_for(std::chrono::seconds(0)) != std::future_status::ready,
                "independent drive work waited for another drive");
    }
    OrderedWriter opaque([] {}, &possible_alias, true);
    auto exclusive = opaque.submit([] {});
    bool const deferred = exclusive.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready;
    release.set_value(); first.get(); second.get(); exclusive.get();
    require(deferred, "an opaque physical writer overlapped a known writer's active operation");
    require(order == std::vector<int>({1, 2}), "drive writes were reordered");
    auto failed = writer.submit([] { throw std::runtime_error("writer failure"); });
    bool propagated = false;
    try { failed.get(); } catch (std::runtime_error const& error) { propagated = std::string_view(error.what()) == "writer failure"; }
    require(propagated, "destination writer lost its failure");
}
void group_prefetch(fs::path const& root, Members input)
{
    using namespace grow_controller_test;
    auto const requested = identity_from(identity());
    Fixtures fixture{requested, {}, 0};
    for (uint16_t index = 0; index < 4; ++index)
    {
        auto const path = root / ("prefetch-member-" + std::to_string(index));
        PlotData data; data.t3_proof_fragments.assign(input[index].raw().begin(), input[index].raw().end());
        fixture.bytes = sum(fixture.bytes, PlotFile::writeData(path.string(), data, requested.params, index, requested.memo));
        fixture.paths.push_back(path);
    }
    // Compare controller scheduling with full-first rewrites of the same
    // immutable input, both from empty and from a published ordinary prefix.
    for (uint16_t prefix : {0, 1})
    {
        Arguments options; options.max_ram = 512 * mib; options.batch = prefix ? 2 : 3;
        options.workers = 2; options.window = options.checkpoint_bytes = 65536;
        options.window_set = options.checkpoint_set = true;
        options.construction = "incremental"; options.generation_overlap = false;
        auto cfg = grow_controller_test::configuration(options, 128 * mib, mib);
        cfg.private_output = false;
        auto const reference = root / ("full-first-" + std::to_string(prefix));
        auto const reordered = root / ("short-first-" + std::to_string(prefix));
        uint64_t read = 0, written = 0;
        {
            Engine full(reference.string(), cfg, false, identity()); full.confirm_identity();
            if (prefix) require(full.append(input.subspan(0, prefix)).accepted, "reference prefix did not fit");
            auto const before = full.stats();
            for (uint16_t first = prefix; first < 4;)
            {
                auto const count = std::min<uint64_t>(options.batch, 4 - first);
                require(full.append(input.subspan(first, count)).accepted, "full-first reference did not fit");
                first += count;
            }
            read = full.stats().read_bytes - before.read_bytes;
            written = full.stats().written_bytes - before.written_bytes;
        }
        if (!prefix)
        {
            PlotFile single(fixture.paths.front().string());
            auto grouped = PlotGroupFile::open(reference.string());
            auto const fragments = single.readChunk(0);
            require(fragments.size() >= 2, "empty range comparison fixture");
            for (auto const range : {Range{fragments.front(), fragments.back()}, Range{fragments.back(), fragments.back()}})
            {
                std::vector<uint64_t> expected;
                for (auto value : fragments) if (range.isInRange(value)) expected.push_back(value);
                require(single.getProofFragmentsInRange(range) == expected, "raw proof query omitted an endpoint");
                // The grouped encoder stores each fragment just once.
                expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
                require(grouped.readProofsInRange(range).front() == expected, "grouped proof query omitted an endpoint");
            }
            auto const second = fragments.front() + 1;
            auto const only_second = grouped.readProofsInRange({second, second});
            require(only_second.front().empty() && only_second.at(1) == std::vector<uint64_t>{second},
                "a range with no hits in the first member hid a later member");
            auto const boundary = uint64_t(1) << (requested.params.get_k() + PlotFile::CHUNK_SPAN_RANGE_BITS);
            bool refused = false;
            try { (void)single.getProofFragmentsInRange({boundary - 1, boundary}); }
            catch (std::invalid_argument const&) { refused = true; }
            require(refused, "inclusive endpoint in the next raw chunk was silently skipped");
        }
        if (prefix) { direct(reordered, input.subspan(0, prefix), cfg); options.resume = true; }
        std::unique_ptr<Backend> backend;
        auto const result = run_group(options, reordered, &fixture, requested, 4, cfg.capacity_bytes, 0, backend);
        require(result.members == 4 && result.batches == 2 && result.max_batch_members == options.batch &&
            result.read_bytes < read && result.written_bytes < written && contents(reordered) == contents(reference),
            "continued or explicitly capped batches added prefix I/O or changed canonical bytes");
    }
    Arguments args; args.max_ram = 512 * mib; args.batch = args.max_members = 4;
    args.workers = 2; args.window = 65536; args.checkpoint_bytes = mib;
    args.construction = "merged"; args.member_storage = "compact";
    Backend model; model.mode = "fixture"; model.generation_overlap = true;
    Producer producer{requested, &fixture, model, args, args.max_ram, mib, mib};
    GroupPrefetch partial;
    require(prefetch_group(partial, producer, requested, 1, 4, 0, "test prefetch member ", [&]
        { return partial.members.size() == 2; }) == 2 && partial.hash && partial.hash->size() == 2 &&
        producer.fill_stop == Producer::FillStop::requested && !fill_wait_reason(producer.fill_stop),
        "next group producer did not stop at a completed packing boundary");
    require(!prefetch_group(partial, producer, requested, 2, 4, 0, "unexpected prefetch ", [] { return false; }) &&
        partial.owner == 1 && partial.members.size() == 2, "next group queue retained more than one batch");
    auto const generated = model.generated_members;
    auto const retained = partial.resident_bytes();
    producer.budget = sum(sum(producer.fixed, retained), producer.next_peak(2)) - 1;
    require(!prefetch_group(partial, producer, requested, 1, 4, 0, "unexpected prefetch ", [] { return false; }) &&
        producer.fill_stop == Producer::FillStop::memory && partial.members.size() == 2 &&
        partial.resident_bytes() == retained && partial.hash->size() == 2 && model.generated_members == generated,
        "blocked prefetch refill changed its retained prefix or exceeded RAM admission");
    producer.budget = args.max_ram;
    require(prefetch_group(partial, producer, requested, 1, 4, 0, "test prefetch refill ", [] { return false; }) == 2 &&
        partial.members.size() == 4 && partial.hash->size() == 4 && model.generated_members == generated + 2 &&
        producer.peak <= args.max_ram, "prefetch refill regenerated its prefix or lost its owning hash");
    require(!prefetch_group(partial, producer, requested, 1, 4, 0, "unexpected prefetch ", [] { return false; }) &&
        producer.fill_stop == Producer::FillStop::full && model.generated_members == generated + 2,
        "complete prefetch did not stop without generating more members");
    std::vector<Member> transferred; std::unique_ptr<MemberBatchHash> transferred_hash;
    partial.take(transferred, transferred_hash, 1, 1);
    require(transferred.size() == 1 && transferred[0].compact() && partial.members.empty() && !partial.identity,
        "smaller next engine admission lost owning members or retained the old batch");
    GroupPrefetch suffix;
    require(prefetch_group(suffix, producer, requested, 1, 3, 0, "test suffix prefetch ", [] { return false; }, 1) == 3 &&
        suffix.hash_first == 1 && suffix.hash && suffix.hash->size() == 2,
        "next group prefetch did not retain a hash for its post-staging suffix");
    suffix.metadata_bytes = batch_hash_bytes(args, 3);
    uint64_t const metadata = suffix.metadata_bytes;
    auto const count_before = model.generated_members;
    auto const suffix_digest = members_digest(requested.params.get_k(), Members(suffix.members).subspan(1, 2), nullptr, [] {});
    transferred.clear(); transferred_hash.reset();
    suffix.take(transferred, transferred_hash, 1, 3);
    require(transferred.size() == 1 && !transferred_hash && suffix.members.size() == 2 && suffix.first == 1 &&
        !suffix.hash_first && suffix.metadata_bytes == metadata && suffix.hash &&
        suffix.hash->digest_for(suffix.members) == suffix_digest,
        "short staging handoff discarded the suffix, its cached digest or its memory charge");
    require(producer.fill(suffix.members, 1, 3, resident(transferred), suffix.hash.get(), nullptr,
        "test suffix prefetch refill ") == 1 && model.generated_members == count_before + 1,
        "post-staging prefetch regenerated a retained member");
    transferred.clear(); suffix.take(transferred, transferred_hash, 3, 4);
    require(suffix.members.empty() && !suffix.identity && !suffix.metadata_bytes && transferred.size() == 3 &&
        transferred_hash && transferred_hash->digest_for(transferred) ==
            members_digest(requested.params.get_k(), input.subspan(1, 3), nullptr, [] {}),
        "larger receiver admission lost its suffix hash or changed member order");
    GroupPrefetch denied;
    producer.budget = sum(producer.fixed, producer.next_peak(0)) - 1;
    require(!prefetch_group(denied, producer, requested, 1, 4, 0, "unexpected prefetch ", [] { return false; }) &&
        denied.members.empty(), "next group prefetch ignored insufficient RAM");
    producer.budget = args.max_ram;
    for (auto const* mode : {"cpu", "idle"})
    {
        model.mode = mode;
        require(!prefetch_group(denied, producer, requested, 1, 4, 0, "unexpected prefetch ", [] { return false; }),
            "next group prefetch enabled an unavailable or CPU producer");
    }
    model.mode = "fixture"; args.generation_overlap = false;
    require(!group_prefetch_enabled(args, model), "next group prefetch ignored overlap off");
    args.generation_overlap = true; args.member_storage = "raw";
    require(!group_prefetch_enabled(args, model), "next group prefetch enabled a raw borrowed-output handoff");
    args.member_storage = "compact"; model.generation_overlap = false;
    require(!group_prefetch_enabled(args, model), "next group prefetch ignored the effective overlap policy");

    // Incremental append already committed the file. A prefetch here would
    // hold publication until the next group returned a member.
    {
        auto options = args; options.construction = "incremental";
        std::unique_ptr<Backend> backend;
        bool prefetched = false;
        auto const result = run_group(options, root / "prefetch-incremental", &fixture, requested, 4, 128 * mib,
            0, backend, nullptr, {}, {}, nullptr,
            [&](uint64_t, uint16_t, uint64_t, std::function<bool()> const&)
            { prefetched = true; return wait_bit(ControllerWait::batch_full); });
        require(result.members == 4 && group_prefetch_enabled(options, *backend) && !prefetched,
            "incremental finish started new work before publication");
    }

#ifdef GROW_TEST_WRAP_PWRITE
    // The final writer is held at its first real syscall. Fixture loading uses
    // the normal owning producer on this thread while the old engine packs.
    for (bool failure : {false, true})
    {
        std::unique_ptr<Backend> backend;
        GroupPrefetch next;
        auto const current = root / (failure ? "prefetch-failed-current" : "prefetch-current");
        auto const following = root / (failure ? "prefetch-failed-next" : "prefetch-next");
        std::promise<void> started, release;
        auto started_signal = started.get_future();
        producer_thread = std::this_thread::get_id(); background_write_started = &started;
        background_write_release = release.get_future().share();
        hold_background_write.store(true, std::memory_order_release);
        bool rejected = false, injected = false;
        try
        {
            auto const result = run_group(args, current, &fixture, requested, 4, 128 * mib, 0, backend,
                nullptr, {}, {}, nullptr,
                [&](uint64_t fixed, uint16_t cap, uint64_t retained, std::function<bool()> const& done)
                {
                    started_signal.get();
                    struct Release { std::promise<void>& signal; ~Release() { signal.set_value(); } } unblock{release};
                    uint16_t const wanted = std::min(cap, uint16_t(4));
                    auto const next_config = grow_controller_test::configuration(args, 128 * mib, mib);
                    Producer next_producer{requested, &fixture, *backend, args, args.max_ram,
                        sum(fixed, prefetch_memory(args, requested, next_config, wanted, storage_device(root).nonrotating)), fixed};
                    auto const generated = prefetch_group(next, next_producer, requested, 1, wanted, retained,
                        "test next group member ", done);
                    require(generated == wanted && generated > 1 && background_write_active.load(std::memory_order_acquire) &&
                        !fs::exists(following), "next owning batch did not advance during blocked final packing");
                    next.metadata_bytes = sum(product(wanted, 2 * sizeof(Member)), batch_hash_bytes(args, wanted));
                    require(next_producer.peak <= args.max_ram, "next group batch exceeded combined RAM admission");
                    if (failure)
                    {
                        fail_write_begin.store(0); fail_write_end.store(UINT64_MAX);
                        fail_write.store(true, std::memory_order_release); injected = true;
                    }
                    return wait_bit(ControllerWait::batch_full);
                });
            require(!failure && result.members == 4 && result.generated_members == 4 && next.members.size() == 4,
                "final packing did not preserve the completed current and next batches");
            auto const generated = backend->generated_members;
            auto const handoff = run_group(args, following, &fixture, requested, 4, 128 * mib, 0, backend,
                nullptr, {}, {}, &next);
            require(handoff.members == 4 && !handoff.generated_members && backend->generated_members == generated &&
                next.members.empty() && contents(current) == contents(following),
                "next group handoff regenerated members or changed the published bytes");
        }
        catch (std::runtime_error const&) { if (!failure) throw; rejected = true; }
        require(rejected == failure && (!failure || (injected && !fail_write.load() && next.members.size() == 4)) &&
            !background_write_active.load(std::memory_order_acquire) && !hold_background_write.load(std::memory_order_acquire),
            "failed final packing did not drain its writer");
        fail_write.store(false); background_write_started = nullptr; background_write_release = {};
        next.clear();
    }
#endif
    // Find the ordinary receiver's exact admission boundary. Its inherited
    // owning payload replaces the generated prefix rather than coexisting
    // with another complete prefix and a new generation.
    auto const target_storage = storage_device(root);
    uint64_t const base = sum(sum(fixture.bytes, sizeof(ConstructionHistory)), sum(mib, storage_snapshot_bytes(target_storage)));
    uint64_t const generation = producer.next_peak(0);
    uint64_t const storage = member_storage_bound(args, requested);
    auto ordinary_fits = [&](uint64_t budget)
    {
        auto options = args; options.max_ram = budget;
        uint64_t const caller = sum(base, sum(2 * sizeof(Member), batch_hash_bytes(options, 1)));
        if (caller >= budget) return false;
        auto const cfg = grow_controller_test::configuration(options, 128 * mib, caller);
        uint64_t const fixed = sum(base, prefetch_memory(options, requested, cfg, 4, target_storage.nonrotating));
        return sum(fixed, sum(generation, product(3, storage))) <= budget;
    };
    uint64_t low = mib, high = args.max_ram;
    require(ordinary_fits(high), "constrained receiver fixture has no ordinary admission");
    while (low < high)
    {
        uint64_t const middle = low + (high - low) / 2;
        if (ordinary_fits(middle)) high = middle;
        else low = middle + 1;
    }
    args.max_ram = low;
    std::unique_ptr<Backend> ordinary_backend;
    auto const reference = root / "prefetch-constrained-reference";
    auto const ordinary = run_group(args, reference, &fixture, requested, 4, 128 * mib, 0, ordinary_backend);
    require(ordinary.max_batch_members == 4 && ordinary.generated_members == 4,
        "constrained ordinary receiver did not admit its normal full batch");
    auto handoff = [&](uint16_t prefetched_cap, uint16_t count, uint16_t receiver_cap, std::string const& name)
    {
        auto backend = std::make_unique<Backend>();
        backend->mode = "fixture"; backend->generation_overlap = true;
        Producer staged{requested, &fixture, *backend, args, args.max_ram, mib, mib};
        GroupPrefetch batch;
        require(prefetch_group(batch, staged, requested, 1, prefetched_cap, 0, "test constrained prefetch ", [&]
            { return batch.members.size() == count; }) == count, "constrained prefetch did not retain its requested members");
        batch.metadata_bytes = sum(product(prefetched_cap, 2 * sizeof(Member)), batch_hash_bytes(args, prefetched_cap));
        auto const generated = backend->generated_members;
        auto options = args; options.batch = receiver_cap;
        auto const path = root / name;
        auto const received = run_group(options, path, &fixture, requested, 4, 128 * mib, 0, backend,
            nullptr, {}, {}, &batch);
        require(received.members == 4 && received.max_batch_members == receiver_cap &&
            received.generated_members == 4 - count && backend->generated_members == generated + received.generated_members &&
            batch.members.empty() && received.peak_modeled_bytes <= args.max_ram && contents(path) == contents(reference),
            "constrained receiver shrank its ordinary batch, regenerated inherited members or changed output bytes");
    };
    handoff(4, 4, 4, "prefetch-constrained-full");
    handoff(2, 2, 4, "prefetch-constrained-larger");
    handoff(4, 2, 2, "prefetch-constrained-smaller");

    // Destination selection keeps the old metadata in fixed until take().
    // Its incoming payload replaces a prefix; another destination's payload
    // must still reduce the available generation room.
    {
        auto const caller = sum(base, sum(2 * sizeof(Member), batch_hash_bytes(args, 1)));
        auto const cfg = grow_controller_test::configuration(args, 128 * mib, caller);
        Construction engine((root / "prefetch-selection").string(), cfg, false, identity(), "auto");
        ConstructionSample shape; shape.member_bytes = ordinary.final_bytes / ordinary.members;
        engine.history.shapes.add(shape);
        uint64_t const engine_bytes = engine.memory_bytes(4, true);
        uint64_t const metadata = sum(product(4, 2 * sizeof(Member)), batch_hash_bytes(args, 4));
        uint64_t const fixed = sum(sum(base, engine_bytes), metadata);
        uint64_t const budget = sum(fixed, sum(generation, product(3, storage)));
        Backend backend; backend.mode = "fixture"; backend.generation_overlap = true;
        Producer receiver{requested, &fixture, backend, args, budget, fixed, fixed};
        auto normal = automatic_selection(engine, receiver, 4, 4, engine_bytes, 0, 0, true);
        receiver.fixed = sum(fixed, metadata);
        auto inherited = automatic_selection(engine, receiver, 4, 4, engine_bytes, 0, 0, false,
            product(2, storage), metadata);
        receiver.fixed = fixed;
        auto queued = automatic_selection(engine, receiver, 4, 4, engine_bytes, storage, 0, false);
        require(normal && inherited && queued && normal->batch == 4 && inherited->batch == normal->batch &&
            queued->batch < normal->batch,
            "destination selection confused its incoming batch with other queued payload or freed its metadata early");
    }

    // A changed next-group reservation must preserve ordinary serial admission.
    // Model an obsolete metadata reservation without allocating a large queue.
    auto backend = std::make_unique<Backend>();
    backend->mode = "fixture"; backend->generation_overlap = true;
    Producer staged{requested, &fixture, *backend, args, args.max_ram, mib, mib};
    GroupPrefetch dropped;
    require(prefetch_group(dropped, staged, requested, 1, 4, 0, "test obsolete prefetch ", [] { return false; }) == 4,
        "obsolete reservation fixture did not fill its owning batch");
    auto const before = backend->generated_members;
    dropped.metadata_bytes = args.max_ram;
    auto const retried = run_group(args, root / "prefetch-serial-retry", &fixture, requested, 4,
        128 * mib, 0, backend, nullptr, {}, {}, &dropped);
    require(retried.members == 4 && retried.generated_members == 4 && dropped.members.empty() &&
        backend->generated_members == before + retried.generated_members && retried.peak_modeled_bytes <= args.max_ram,
        "speculative reservation prevented a valid serial next group or lost discarded generation accounting");
}
Result finish_with_cpu_record(grow_controller_test::Construction& engine, bool eligible, bool body = true)
{
    using namespace grow_controller_test;
    std::ostringstream diagnostic;
    Result result;
    {
        struct Restore
        {
            std::streambuf* previous;
            ~Restore() { std::cerr.rdbuf(previous); }
        } restore{std::cerr.rdbuf(diagnostic.rdbuf())};
        result = engine.finish();
    }
    auto const output = diagnostic.str(); std::cerr << output;
    if (controller_profile())
    {
        auto const record = output.find("phase=external_pack_body history_eligible=" + std::to_string(eligible));
        require(body ? record != std::string::npos : output.find("phase=external_pack_body") == std::string::npos,
            "packing CPU diagnostic omitted performed work, misstated eligibility or reported zero-work publication");
    }
    return result;
}

void successor_lookahead(fs::path const& root, Members input,
    grow_controller_test::Fixtures const& fixture, Config cfg)
{
#ifdef GROW_TEST_WRAP_PWRITE
    using namespace grow_controller_test;
    auto const requested = identity_from(identity());
    Arguments args; args.max_ram = 512 * mib; args.batch = 2; args.workers = 2;
    args.member_storage = "compact"; args.window = cfg.window_bytes; args.checkpoint_bytes = cfg.checkpoint_bytes;
    cfg.workers = 1; cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = args.max_ram;
    for (auto const* mode : {"drain", "consumer-failure", "producer-failure", "rejected",
            "memory", "other-retained", "off", "raw", "cpu"})
    {
        auto options = args;
        bool const memory = std::string_view(mode) == "memory" || std::string_view(mode) == "other-retained";
        bool const serial = memory || std::string_view(mode) == "off" || std::string_view(mode) == "raw" ||
            std::string_view(mode) == "cpu";
        if (std::string_view(mode) == "off") options.generation_overlap = false;
        if (std::string_view(mode) == "raw") options.member_storage = "raw";
        auto directory = root / (std::string("successor-lookahead-") + mode); fs::create_directory(directory);
        auto scratch = directory / "scratch"; fs::create_directory(scratch);
        auto targets = directory / "targets"; fs::create_directory(targets);
        auto scratch_info = ScratchRoot::inspect(scratch);
        scratch_info.device = {"lookahead-scratch-fs", {"lookahead-ssd"}, true, false};
        auto target_info = ScratchRoot::inspect(targets);
        target_info.device = {"lookahead-target-fs", {"lookahead-hdd"}, false, true};
        ScratchPool pool({scratch_info}, 0);
        require(pool.try_reserve_output(0, target_info, cfg.capacity_bytes), "lookahead output did not fit");
        pool.seal_recovery();
        bool const rejected = std::string_view(mode) == "rejected";
        auto grant = rejected ? pool.grant(0, 4096, 4096, 4096, 2) : pool.grant(0, 128 * mib, 128 * mib, mib, 2);
        require(bool(grant), "lookahead scratch did not fit");
        GroupSuccessor next(targets / "next", requested, 4, cfg.capacity_bytes, std::nullopt);
        next.owner = 0; next.workers = 1; next.batch_cap = memory ? 1 : 2; next.scratch = grant;
        next.io = pool.try_stage_io(0); require(bool(next.io), "lookahead stage lease was denied");
        next.engine = std::make_unique<Construction>(next.path.string(), cfg, false, identity(), "external", grant);
        next.engine->confirm_identity();
        auto source = std::make_shared<SharedConstructionHistory>();
        source->successor_batches.prepare(next.batch_cap); source->successor_batch_workers = next.workers;
        next.engine->demand_history = source;
        next.engine_bytes = sum(next.engine->memory_bytes(next.batch_cap, options.member_storage == "compact"),
            sum(product(next.batch_cap, 2 * sizeof(Member)), batch_hash_bytes(options, next.batch_cap)));
        next.fixed = sum(sum(fixture.bytes, next.engine_bytes), sum(pool.memory_bytes(), 4 * mib));
        Backend backend; backend.mode = std::string_view(mode) == "cpu" ? "cpu" : "fixture";
        backend.generation_overlap = true;
        std::promise<void> started, release;
        auto started_signal = started.get_future();
        producer_thread = std::this_thread::get_id(); background_write_started = &started;
        background_write_release = release.get_future().share(); background_write_timed_out.store(false);
        background_check_target = next.path.string();
        hold_background_check.store(rejected); hold_background_write.store(!rejected);
        struct Release
        {
            std::promise<void>& signal; bool sent = false;
            void send() { if (!sent) { sent = true; signal.set_value(); } }
            ~Release() { send(); }
        } unblock{release};
        if (serial)
        {
            uint64_t const retained = std::string_view(mode) == "other-retained" ? 7 * mib : 0;
            if (memory)
            {
                Producer probe{requested, &fixture, backend, options, options.max_ram, next.fixed, next.fixed};
                options.max_ram = sum(sum(next.fixed, retained), probe.next_peak(0));
            }
            unblock.send(); // An unexpected async write reports through the assertion, without blocking.
            stage_successor(next, options, backend, retained, [] { return false; }, &fixture);
            require(hold_background_write.load() && !background_write_timed_out.load() &&
                next.metrics.members == 4 && next.metrics.generated_members == 4 &&
                next.metrics.peak_modeled_bytes <= options.max_ram,
                "successor ignored serial policy or retained-memory admission");
            hold_background_write.store(false); background_write_started = nullptr; background_write_release = {};
            background_check_target.clear(); next.close(); continue;
        }
        unsigned observations = 0;
        bool observed = false, failed = false;
        try
        {
            stage_successor(next, options, backend, 7 * mib, [&]
            {
                if (backend.generated_members != 2) return false;
                if (!observations++) return false; // The immutable candidate is ready to launch.
                if (observations == 2)
                {
                    require(started_signal.wait_for(std::chrono::seconds(10)) == std::future_status::ready,
                        "successor append did not start on its CPU consumer");
                    require(!next.engine->external_batches.sizes[0].planning.count &&
                        !source->successor_batches.sizes[0].encoding.count,
                        "successor published batch timing before its immutable CPU consumer joined");
                    return false; // Generate a member while the real consumer is held.
                }
                observed = background_write_active.load(std::memory_order_acquire);
                if (std::string_view(mode) == "consumer-failure")
                {
                    fail_write_begin.store(0); fail_write_end.store(UINT64_MAX); fail_write.store(true);
                }
                unblock.send();
                if (std::string_view(mode) == "producer-failure") throw std::runtime_error("successor producer failure");
                return true; // The predecessor finished: drain, without generating further members.
            }, &fixture);
        }
        catch (std::runtime_error const&) { failed = true; }
        unblock.send();
        require(observed && !background_write_active.load(std::memory_order_acquire) &&
            !background_write_timed_out.load(std::memory_order_acquire) &&
            !hold_background_write.load() && !hold_background_check.load(),
            "successor did not overlap generation or drain its held CPU consumer");
        bool const consumer_failure = std::string_view(mode) == "consumer-failure";
        bool const producer_failure = std::string_view(mode) == "producer-failure";
        require(failed == (consumer_failure || producer_failure) && (!consumer_failure || !fail_write.load()),
            "successor lost its consumer or producer failure");
        fail_write.store(false); background_write_started = nullptr; background_write_release = {};
        background_check_target.clear();
        auto const saved = ExternalEngine::inspect(next.path.string());
        if (rejected)
        {
            require(next.deferred && !next.metrics.members && next.metrics.generated_members == 3 &&
                !saved.members && !saved.finishing && next.engine->external->can_append(),
                "rejected successor retained an obsolete lookahead or invoked full target packing");
            require(!source->successor_batches.sizes[0].planning.count &&
                !source->successor_batches.sizes[1].encoding.count,
                "rejected successor trained the next group's batch policy");
        }
        else if (producer_failure)
        {
            require(saved.members == 2 && !saved.finishing && !next.metrics.members,
                "producer unwind did not drain the immutable append to its durable frontier");
            require(!source->successor_batches.sizes[0].planning.count,
                "producer failure trained an unobserved successor append");
        }
        else if (consumer_failure)
        {
            require(!saved.members && !saved.finishing, "failed successor append acknowledged an uncommitted queue");
            require(!source->successor_batches.sizes[0].encoding.count,
                "consumer failure trained an uncommitted successor append");
        }
        else
        {
            require(next.metrics.members == 3 && next.metrics.generated_members == 3 && saved.members == 3 &&
                !saved.finishing && next.metrics.max_batch_members == 2 && next.metrics.peak_modeled_bytes <= args.max_ram,
                "predecessor stop lost an owning lookahead, generated further members or exceeded RAM admission");
            require(source->successor_batches.sizes[0].planning.count == 1 &&
                source->successor_batches.sizes[1].encoding.count == 1 &&
                source->successor_batches.source_members == saved.members && source->successor_batches.source_bytes,
                "joined successor did not retain accepted batch timings and source-shape provenance");
            source->successor_batches.half_attempted = true;
            source->successor_batches.selected = 1;
            next.engine->external_batches = {}; // A paused lane's old snapshot must not win.
            auto const generated = backend.generated_members;
            stage_successor(next, args, backend, 7 * mib, [] { return false; }, &fixture);
            require(next.metrics.members == 4 && next.metrics.generated_members == 4 && backend.generated_members == generated + 1,
                "successor reentry regenerated its drained prefix");
            require(source->successor_batches.half_attempted && source->successor_batches.selected == 1 &&
                source->successor_batches.sizes[0].planning.count == 1 &&
                source->successor_batches.sizes[1].encoding.count == 2,
                "a stale compatible lane overwrote its shared trial, selection or completed observations");
            ++source->successor_batch_workers;
            stage_successor(next, args, backend, 7 * mib, [] { return true; }, &fixture);
            require(!next.engine->external_batches.ceiling && !next.engine->external_batches.half_attempted &&
                !next.engine->external_batches.sizes[0].planning.count,
                "successor reused batch timings from a different compression-worker grant");
            next.io.reset();
            auto io = pool.try_io(0); require(bool(io), "lookahead finish could not acquire ordinary writer authority");
            next.engine->prepare_finish(); next.engine->finish();
            auto const reference = directory / "reference"; direct(reference, input.subspan(0, 4), cfg);
            require(contents(next.path) == contents(reference), "successor lookahead changed member order or ordinary v2 bytes");
        }
        next.close();
    }
#endif
}

void successor_staging(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    auto const requested = identity_from(identity());
    auto scratch = root / "successor-scratch"; fs::create_directory(scratch);
    auto targets = root / "successor-targets"; fs::create_directory(targets);
    auto const current_path = group_path(targets, 0), next_path = group_path(targets, 1);
    Fixtures fixture{requested, {}, 0};
    for (uint16_t index = 0; index < 4; ++index)
    {
        auto const path = root / ("successor-member-" + std::to_string(index));
        PlotData data; data.t3_proof_fragments.assign(input[index].raw().begin(), input[index].raw().end());
        fixture.bytes = sum(fixture.bytes, PlotFile::writeData(path.string(), data, requested.params, index, requested.memo));
        fixture.paths.push_back(path);
    }
    successor_lookahead(root, input, fixture, cfg);
    auto scratch_info = ScratchRoot::inspect(scratch);
    scratch_info.device = {"successor-scratch-fs", {"successor-ssd"}, true, false};
    auto target_info = ScratchRoot::inspect(targets);
    target_info.device = {"successor-target-fs", {"successor-hdd"}, false, true};
    ScratchPool pool({scratch_info}, 0);
    require(pool.try_reserve_output(0, target_info, 128 * mib) &&
        pool.try_reserve_output(1, target_info, 128 * mib), "successor test could not reserve both outputs");
    pool.seal_recovery();
    auto old_scratch = pool.grant(0, 128 * mib, 128 * mib, mib, 2);
    auto writes = std::make_shared<ScratchWriteBudget>(UINT64_MAX);
    auto next_scratch = pool.grant(1, 128 * mib, 128 * mib, mib, 2, false, 0, 0, 1, SIZE_MAX, {}, false, 0, 0, {writes, {}});
    require(old_scratch && next_scratch, "successor test could not reserve independent contribution scratch");
    auto gate = std::make_shared<std::recursive_mutex>();
    old_scratch->target_gate = next_scratch->target_gate = gate;
    cfg.workers = 1; cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = 512 * mib;
    Construction old(current_path.string(), cfg, false, identity(), "external", old_scratch);
    old.confirm_identity();
    require(old.append(input.subspan(0, 4)).accepted, "successor test could not stage the current group");
    std::optional<fs::path> old_owned;
    for (auto const& entry : fs::directory_iterator(scratch))
        if (entry.is_directory()) { old_owned = entry.path(); break; }
    require(old_owned.has_value(), "successor test has no current scratch namespace");
    auto old_io = pool.try_io(0); require(bool(old_io), "successor test could not acquire the old final writer");
    GroupSuccessor next(next_path, requested, 4, 128 * mib, 1);
    cfg.scratch_writes = writes;
    next.owner = 1; next.workers = 1; next.batch_cap = 1; next.scratch = next_scratch;
    next.io = pool.try_stage_io(1); require(bool(next.io), "independent successor stage was blocked by the old pack lease");
    next.engine = std::make_unique<Construction>(next.path.string(), cfg, false, identity(), "external", next.scratch);
    next.engine->confirm_identity();
    Arguments args; args.max_ram = 512 * mib; args.batch = 1; args.workers = 2;
    args.member_storage = "compact"; args.window = cfg.window_bytes; args.checkpoint_bytes = cfg.checkpoint_bytes;
    Backend backend; backend.mode = "fixture"; backend.generation_overlap = true;
    next.engine_bytes = sum(next.engine->memory_bytes(1, true),
        sum(2 * sizeof(Member), batch_hash_bytes(args, 1)));
    next.fixed = sum(sum(sum(fixture.bytes, old.memory_bytes(4, true)), next.engine_bytes),
        sum(pool.memory_bytes(), 4 * mib));
    require(next.fixed < args.max_ram, "successor fixture has no modeled producer headroom");
    auto tight = args; tight.max_ram = next.fixed;
    require(stage_successor(next, tight, backend, 0, [] { return false; }, &fixture) == wait_bit(ControllerWait::producer_memory) &&
        !next.metrics.members && !next.metrics.generated_members,
        "blocked successor generation did not expose its observed RAM-admission reason");
    std::promise<void> release;
    auto signal = release.get_future().share();
    group_grow::Result old_result;
    OrderedWriter writer([] {});
    auto pending = writer.submit([&] { signal.wait(); old_result = old.finish(); });
    struct Release { std::promise<void>& value; bool sent = false; ~Release() { if (!sent) value.set_value(); } } unblock{release};
    // Reenter stage service to model yielding to a different ready drive. Each
    // call retains the previous durable prefix and the same explicit grants.
    stage_successor(next, args, backend, 0, [&] { return next.metrics.members >= 2; }, &fixture);
    require(next.metrics.members >= 2 && next.metrics.members <= 3 && next.metrics.batches == next.metrics.members &&
        pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready,
        "successor did not retain its prefix while the prior final task remained live");
    auto const first_peak = next.metrics.peak_modeled_bytes;
    auto const full_reason = stage_successor(next, args, backend, 0, [] { return false; }, &fixture);
    auto const saved = ExternalEngine::inspect(next.path.string());
    require(full_reason == wait_bit(ControllerWait::group_full) && next.metrics.members == 4 && next.metrics.batches == 4 && next.metrics.max_batch_members == 1 &&
        next.metrics.generated_members == 4 && next.metrics.peak_modeled_bytes >= first_peak &&
        next.metrics.peak_modeled_bytes <= args.max_ram && saved.members == 4 && !saved.finishing &&
        saved.target_bytes < next.metrics.final_bytes && next.engine->external->can_append(),
        "successor did not durably stage beyond one RAM batch without packing its target");
    // A stopped lane must retain the pending job without keeping an inactive
    // engine in the global construction count or hiding its completed neighbor.
    { std::ofstream file(*old_owned / "preserved"); file.put('!'); }
    next.io.reset(); next.workers = 0;
    unblock.sent = true; release.set_value(); pending.get(); old_io.reset();
    auto const old_workspace = old.memory_bytes(4, true);
    old.release_external();
    require(!old.scratch_cleanup_complete && fs::exists(*old_owned / "preserved"),
        "successor terminal fixture did not preserve changed current scratch");
    old.external.reset();
    auto contents = [](fs::path const& path)
    { auto in = group_tools::input(path.string()); return std::vector<uint8_t>{std::istreambuf_iterator<char>(in), {}}; };
    struct SavedFile { std::vector<uint8_t> bytes; struct stat stamp; };
    std::map<fs::path, SavedFile> next_files;
    auto retain = [&](fs::path const& path)
    { next_files.emplace(path, SavedFile{contents(path), Construction::snapshot(path.string())}); };
    auto const checkpoint = fs::path(next.path.string() + ".external") / "checkpoint";
    retain(next.path); retain(checkpoint);
    for (auto const& entry : fs::directory_iterator(scratch)) if (entry.is_directory() && entry.path() != *old_owned)
        for (auto const& segment : fs::directory_iterator(entry.path())) if (segment.is_regular_file()) retain(segment.path());
    next.guard = snapshot(next.path, 1);
    output_auxiliary(next.path, next.guard, args.max_ram);
    next.guard.members = next.guard.pending_members = uint16_t(next.metrics.members); next.guard.pending = true;
    FarmingRun farm; farm.memory_limit = args.max_ram; farm.lanes.resize(1);
    FarmingDrivePlan layout; layout.fixed_members = true; layout.group_members = 4; layout.collection_slots = 1;
    FarmingDestination storage; storage.capacity_bytes = 128 * mib;
    farm.state.directories.push_back({targets.string(), "test", storage.capacity_bytes, 0, layout, storage});
    auto current = snapshot(current_path, 0); output_auxiliary(current_path, current, args.max_ram);
    current.members = current.pending_members = 4;
    auto& lane = farm.lanes[0]; lane.outputs = {current, next.guard};
    lane.reserved_members = lane.next_reserved_members = 4; lane.successor_ordinal = 1;
    auto remaining_root = root / "successor-remaining"; fs::create_directory(remaining_root);
    auto remaining_info = ScratchRoot::inspect(remaining_root);
    remaining_info.device = {"remaining-fs", {"remaining-drive"}, false, true};
    auto const pool_before = pool.memory_bytes();
    require(pool.try_reserve_output(3, remaining_info, 128 * mib), "remaining output reservation did not fit");
    uint64_t fixed = sum(next.fixed - old_workspace, pool.memory_bytes() - pool_before);
    size_t active = 1;
    auto memory = [&](unsigned, uint16_t) { return Engine::memory_bytes(18, cfg, 1); };
    uint64_t const base = fixed - next.engine_bytes, budget = sum(base, memory(1, 1));
    auto const plan = destination_plan(budget, base, 0, 0, 1, 1, 1, 1, memory,
        [](size_t active, unsigned, uint16_t) { return 1.0L / active; });
    require(plan.active && active >= plan.active && sum(fixed, memory(1, 1)) > budget,
        "terminal fixture did not retain a blocking active/workspace grant");
    auto const quota = pool.available_for_output(1, target_info), pool_memory = pool.memory_bytes();
    auto const staged_stats = next.engine->stats();
    auto const staged_waits = next.metrics.controller_waits.nanoseconds;
    auto const preserved = detach_successor(next, fixed, active, lane.successor_ordinal);
    auto const prior_peak = writes->peak_reserved_bytes();
    uint64_t parked = 0;
    for (auto bytes : saved.reserved_bytes) parked += bytes;
    writes->reserve_space(prior_peak);
    require(parked && writes->peak_reserved_bytes() == prior_peak + parked,
        "detaching a successor dropped scratch still held on disk");
    writes->release_space(prior_peak);
    lane.reserved_members = lane.next_reserved_members = 0;
    require(!next.engine && !next.io && next.detached && !lane.successor_ordinal && active < plan.active &&
        sum(fixed, memory(1, 1)) <= budget && pool.memory_bytes() == pool_memory &&
        pool.available_for_output(1, target_info) == quota && farm.membership(0, 1) == 4,
        "terminal successor kept a live grant or lost its durable reservation/certificate extent");
    require(preserved.members == 4 && preserved.final_bytes == next.guard.bytes &&
        preserved.controller_waits.nanoseconds == staged_waits &&
        preserved.generated_members == 4 && preserved.batches == 4 && preserved.staged_batches == 4 &&
        preserved.written_bytes == staged_stats.written_bytes && preserved.scratch_peak_bytes &&
        !preserved.scratch_released && preserved.peak_file_bytes >= next.guard.charge(),
        "terminal successor omitted acknowledged stage work or reported canonical bytes as published");
    for (auto const& [path, before] : next_files)
    {
        Construction::unchanged(before.stamp, path.string());
        require(contents(path) == before.bytes, "terminal successor changed checkpoint, segment or target bytes");
    }
    bool repeated = false;
    try { (void)detach_successor(next, fixed, active, lane.successor_ordinal); }
    catch (std::runtime_error const&) { repeated = true; }
    require(repeated && active < plan.active && sum(fixed, memory(1, 1)) <= budget,
        "terminal successor accounted its work or workspace twice");
    farm.check();
    { std::ofstream file(checkpoint, std::ios::binary | std::ios::trunc); file.put('!'); }
    bool audited = false;
    try { farm.check(); } catch (std::runtime_error const&) { audited = true; }
    { std::ofstream file(checkpoint, std::ios::binary | std::ios::trunc);
      auto const& bytes = next_files.at(checkpoint).bytes;
      file.write(reinterpret_cast<char const*>(bytes.data()), std::streamsize(bytes.size())); }
    require(audited, "detached successor retained a live checkpoint audit exemption");
    farm.check();
    auto remaining_cfg = cfg; remaining_cfg.memory_limit_bytes = budget - fixed;
    auto remaining_io = pool.try_io(3); require(bool(remaining_io), "remaining construction lost I/O admission");
    Construction remaining((remaining_root / "remaining.gplot").string(), remaining_cfg, false, identity());
    remaining.confirm_identity();
    require(remaining.append(input.subspan(0, 1)).accepted && remaining.finish().members == 1,
        "remaining construction could not finish within released workspace and active admission");
    remaining_io.reset();
    pool.release_after_cleanup(3, allocated_bytes(remaining_root / "remaining.gplot"));
    GroupSuccessor recovered(next.path, requested, 4, 128 * mib, next.ordinal);
    recovered.guard = next.guard; recovered.recovery = ExternalEngine::inspect(next.path.string());
    auto saved_ordinal = std::optional<uint64_t>(1);
    auto const saved_fixed = fixed, saved_active = active;
    auto const saved_work = detach_successor(recovered, fixed, active, saved_ordinal);
    require(fixed == saved_fixed && active == saved_active && !saved_ordinal && saved_work.recovered &&
        saved_work.members == 4 && !saved_work.generated_members && !saved_work.written_bytes,
        "saved terminal successor released nonexistent workspace or counted historical work twice");
    auto resumed_cfg = cfg; resumed_cfg.workers = 2;
    auto next_io = pool.try_io(1); require(bool(next_io), "successor recovery did not acquire full I/O ownership");
    Construction resumed(next.path.string(), resumed_cfg, true, identity(), "external", next_scratch);
    auto pack_history = std::make_shared<SharedConstructionHistory>(); resumed.attach_history(pack_history);
    resumed.confirm_identity();
    require(resumed.staged_recovery && resumed.external->can_append(), "successor fixture did not reopen its acknowledged staging prefix");
    resumed.prepare_finish(); resumed.prepare_finish();
    require(resumed.fresh_external_pack && resumed.member_count() == 4 && finish_with_cpu_record(resumed, true).members == old_result.members &&
        contents(next.path) == contents(current_path) && backend.generated_members == 4,
        "successor recovery regenerated its acknowledged prefix or changed ordinary v2 bytes");
    require(pack_history->snapshot().external_packing.count == 1 && !pack_history->snapshot().shapes.count,
        "reopened staged successor lost its whole-pack rate or relaxed conservative recovery shape sampling");
    resumed.release_external(); next_io.reset();
    pool.release_after_cleanup(1, sum(allocated_bytes(next.path), resumed.remaining_metadata_bytes));

    // A stage-only singleton rejection cannot invoke Construction's full-pack
    // fallback. Its empty recoverable target and checkpoint remain untouched.
    require(pool.try_reserve_output(2, target_info, 128 * mib), "rejected successor output was not reserved");
    auto tiny = pool.grant(2, 4096, 4096, 4096, 2);
    require(bool(tiny), "rejected successor scratch fixture was not granted");
    tiny->target_gate = gate;
    GroupSuccessor rejected(targets / "rejected", requested, 1, 128 * mib, std::nullopt);
    rejected.owner = 2; rejected.workers = rejected.batch_cap = 1; rejected.scratch = tiny;
    rejected.io = pool.try_stage_io(2); require(bool(rejected.io), "rejected successor lost stage ownership");
    rejected.engine = std::make_unique<Construction>(rejected.path.string(), cfg, false, identity(), "external", tiny);
    rejected.engine->confirm_identity();
    rejected.fixed = sum(fixture.bytes, sum(rejected.engine->memory_bytes(1, true), 4 * mib));
    auto const before = fs::file_size(rejected.path);
    auto const rejected_reason = stage_successor(rejected, args, backend, 0, [] { return false; }, &fixture);
    require(rejected_reason == wait_bit(ControllerWait::scratch_capacity) && rejected.deferred && !rejected.metrics.members && rejected.engine->external &&
        rejected.engine->external->can_append() && fs::file_size(rejected.path) == before &&
        ExternalEngine::inspect(rejected.path.string()).members == 0,
        "stage-only rejection performed full target packing or lost its recoverable owner");
    rejected.close();
    {
        // Known contribution consumers omit the optional producer cache. A
        // scratch rejection must still hash the compact batch through ordinary
        // exact admission after its recoverable empty external handoff.
        std::vector<Member> compact;
        compact.emplace_back(std::vector<uint64_t>(input[0].raw().begin(), input[0].raw().end()));
        compact.back().compact(18);
        Construction fallback(rejected.path.string(), cfg, true, identity(), "external", tiny);
        fallback.confirm_identity();
        require(fallback.append(compact, nullptr).accepted && fallback.incremental && !fallback.external && fallback.fallbacks,
            "hash-free external rejection could not use ordinary exact admission");
        fallback.finish();
        auto const reference = targets / "hash-free-reference"; direct(reference, input.subspan(0, 1), cfg);
        require(contents(rejected.path) == contents(reference), "hash-free fallback changed ordinary v2 bytes");
    }
    for (auto const* mode : {"incremental", "merged", "staged"})
    {
        auto policy = args; policy.construction = mode;
        GroupSuccessor denied(targets / (std::string("policy-") + mode), requested, 1, 128 * mib, std::nullopt);
        auto const before = pool.memory_bytes();
        require(!prepare_successor(denied, policy, backend, pool, 3, next.fixed, 0, 1, gate, &fixture) &&
            !fs::exists(denied.path) && pool.memory_bytes() == before,
            "successor staging overrode an explicit new-group construction policy");
    }
}

void destination_admission()
{
    using namespace grow_controller_test;
    std::vector<StorageDevice> devices;
    for (size_t i = 0; i < 64; ++i)
        devices.push_back({std::to_string(i), {"drive-" + std::to_string(i)}});
    auto groups = writer_groups(devices);
    size_t const independent = *std::max_element(groups.begin(), groups.end()) + 1;
    require(independent == devices.size(), "independent destination drives were combined");
    uint64_t const budget = 14000000000ull, metadata = devices.size() * mib;
    uint64_t const generation = 4ull * 1024 * mib, member = 512 * mib;
    auto memory = [](unsigned workers, uint16_t batch)
    { return 256 * mib + workers * mib + uint64_t(batch) * 4096; };
    auto neutral = [](size_t active, unsigned, uint16_t) { return 1.0L / active; };
    auto packing = [&](size_t writers, size_t limit, uint64_t bytes)
    { return destination_plan(bytes, metadata, 0, 0, 3, 1, 1, 1, memory, neutral, limit, writers); };
    require(packing(0, 0, budget).active == 1 && packing(1, 0, budget).active == 2 &&
        packing(2, 0, budget).active == 3 && packing(0, 1, budget).active == 1 &&
        packing(1, 1, budget).active == 2 &&
        packing(2, 0, metadata + 2 * memory(1, 1)).active == 2,
        "packing writers did not share a codec worker within the RAM and receiver limits");
    require(pooled_scratch_receivers(3, 2, 0, 0) == 1 && pooled_scratch_receivers(3, 2, 1, 1) == 1 &&
        pooled_scratch_receivers(3, 2, 2, 2) == 2 &&
        pooled_scratch_receivers(3, 2, 3, 2) == 2 && pooled_scratch_receivers(3, 2, 3, 3) == 3,
        "pooled scratch split existing HDD bandwidth for an unmeasured GPU or ignored a useful delivery");
    require(pooled_scratch_receivers(3, 3, 0, 0) == 1 && pooled_scratch_receivers(3, 3, 3, 2) == 2 &&
        pooled_scratch_receivers(2, 2, 3, 1) == 1 && pooled_scratch_receivers(3, 0, 1, 1) == 3 &&
        pooled_scratch_receivers(1, 0, 0, 0) == 1 && pooled_scratch_receivers(0, 0, 0, 0) == 0,
        "pooled scratch used stale fleet timings or changed the singleton-only fallback");
    require(pool_scratch_receiver(0, 0, 2, 0, true) == ScratchReceiver::striped &&
        pool_scratch_receiver(1, 0, 2, 0, true) == ScratchReceiver::spare &&
        pool_scratch_receiver(1, 1, 2, 0, true) == ScratchReceiver::striped &&
        pool_scratch_receiver(1, 0, 2, 0, false) == ScratchReceiver::striped &&
        pool_scratch_receiver(2, 0, 2, 0, true) == ScratchReceiver::spare &&
        pool_scratch_receiver(2, 1, 2, 0, true) == ScratchReceiver::wait &&
        pool_scratch_receiver(2, 0, 2, 0, false) == ScratchReceiver::wait &&
        pool_scratch_receiver(1, 1, 2, 0, false) == ScratchReceiver::striped,
        "a queued batch took a probe spindle or a newcomer displaced the established receiver");
    require(pool_scratch_receiver(0, 1, 2, 2, false) == ScratchReceiver::spare &&
        pool_scratch_receiver(0, 2, 2, 2, false) == ScratchReceiver::wait &&
        pool_scratch_receiver(0, 2, 2, 0, false) == ScratchReceiver::striped,
        "a cold pool reserved scratch for probes beyond its worker slots or held back a measured batch");
    require(independent_pool_room(300, 200, 0) == 100 && independent_pool_room(300, 200, 700) == 800 &&
        independent_pool_room(100, 300, 250) == 50 && !independent_pool_room(100, 300, 150),
        "a queued receiver must still fit beside the incoming delivery after an independent writer releases its workspace");
    ScratchReceiveBudget const previous{450, 850};
    auto const after_pack = independent_pool_room(550, 200, 100);
    require(previous.fits(after_pack, 550 + 100 + 200) &&
        !previous.fits(after_pack - 1, 850) && !previous.fits(after_pack, 849) &&
        !ScratchReceiveBudget{}.fits(after_pack, 850),
        "an independent scratch receiver must fund its stream alongside the current input and its fallback after draining");
    require(independent_pool_window_ns(1'000'000, 4'000'000, 0, 10) == 3'000'000 &&
        independent_pool_window_ns(1'000'000, 4'000'000, 5'000'000, 10) == 5'000'000 &&
        independent_pool_window_ns(1'000'000, 4'000'000, 5'000'000, 2) == 2'000'000 &&
        !independent_pool_window_ns(4'000'000, 1'000'000, 0, 10),
        "a funded delivery was missed, double-counted or allowed past its deadline");
    auto future_members = [](uint64_t committed, uint16_t batch, bool unopened, uint64_t room)
    { return independent_pool_members(9, committed, batch, unopened, room, [](uint16_t n) { return 100 * uint64_t(n); }); };
    require(future_members(0, 0, true, 100) == 9 && !future_members(0, 0, true, 99) &&
        future_members(0, 4, false, 400) == 4 && future_members(3, 4, false, 399) == 3 &&
        future_members(8, 4, false, 400) == 1 && !future_members(9, 4, false, 400) &&
        !future_members(3, 0, false, 400) && !future_members(3, 0, true, 400) && !future_members(0, 0, false, 400),
        "independent packed work ignored an admitted next batch or counted ordered and unadmitted members");
    auto const admitted = future_members(0, 4, false, 200);
    ScheduledGeneration pending;
    pending.record(admitted, 1'000'000, 0, 10);
    auto overlap = [&](long double member_ns)
    {
        uint64_t members = 0, receipt_due = 0;
        pending.add_overlap(members, receipt_due);
        return std::pair{members, independent_pool_window_ns(1'000'000, receipt_due, members * member_ns, 10)};
    };
    require(overlap(0) == std::pair<uint64_t, uint64_t>{2, 0},
        "a cold receipt counted members beyond its admitted receive width");
    require(overlap(1'000'000) == std::pair<uint64_t, uint64_t>{2, 2'000'000},
        "a cold receipt lost its admitted members after another delivery supplied a price");
    pending.record(admitted, 1'000'000, 1'000'000, 10);
    require(overlap(1'000'000) == std::pair<uint64_t, uint64_t>{0, 2'000'000},
        "the timed receipt counted its unfunded suffix or charged its members twice");
    {
        using Clock = WorkerGenerationWindow::Clock;
        auto const now = Clock::now();
        auto group = std::make_shared<WorkerGenerationProgress>(UINT16_MAX, 20);
        auto unrelated = std::make_shared<WorkerGenerationProgress>(10);
        WorkerGenerationWindow window{now, 4, 2};
        window.covered = std::make_shared<std::vector<WorkerGenerationWindow::Covered>>(
            std::initializer_list<WorkerGenerationWindow::Covered>{{group, 20, 4}});
        require(!group->storage_bytes() && window.current(now).unpriced_members == 4,
            "future members allocated receipt storage before their destination was admitted");
        auto const due = now + std::chrono::milliseconds(2);
        group->admit(20, 4, due);
        auto const initial = window.current(now);
        require(initial.unpriced_members == 4 && initial.receivers == 2 && initial.until == due,
            "starting a funded receiver lost its still-unassigned members or their deadline");
        WorkerGenerationReceipt first{group, 20};
        WorkerGenerationReceipt last{group, 23};
        group->admit(20, 5, due); // The extra member was never part of this window.
        unrelated->admit(0, 10); unrelated->received(0, 10);
        group->received(24, 1);
        {
            WorkerGenerationAssignment failed; failed.start(first, 1);
            require(window.current(now).unpriced_members == 3,
                "a member assigned to a worker was still offered as unassigned overlap");
        }
        require(window.current(now).unpriced_members == 4,
            "a failed lease permanently removed an independent member or credited an unrelated receipt");
        {
            WorkerGenerationAssignment held; held.start(last, 1); held.delivered();
        }
        require(window.current(now).unpriced_members == 3,
            "validated but unsealed work was put back in the ready queue");
        last.received(1);
        struct Receipt { unsigned members; };
        auto const partial = retain_generation(first, 5, [&]
        { first.received(1); return Receipt{1}; });
        require(partial.members == 1 && window.current(now).unpriced_members == 3 && window.current(now).until == now,
            "a partial receive carried its withdrawn deadline or lost the usable prefix");
        group->commit(21);
        try
        {
            (void)retain_generation(WorkerGenerationReceipt{group, 21}, 3, [&]() -> Receipt
            { group->admit(21, 3, due); group->received(22, 1); throw std::runtime_error("cancelled receipt fixture"); });
            require(false, "cancelled receipt returned normally");
        }
        catch (std::runtime_error const& error) { require(std::string_view(error.what()) == "cancelled receipt fixture", error.what()); }
        require(window.current(now).unpriced_members == 3 && window.current(now).receivers == 1,
            "a cancelled receive retained provisional work or a receiver after releasing its admission");
        group->close();
        require(!window.current(now).unpriced_members, "an abandoned destination remained part of the transfer window");
    }
    require(!packed_queue_fits_deadline(100'000'000, 1'200'000'000, 1e9L, 2000) &&
        packed_queue_fits_deadline(1'100'000'000, 1'200'000'000, 1e9L, 2000) &&
        !packed_queue_fits_deadline(1'200'000'000, 1'200'000'000, 1e9L, 2000) &&
        !packed_queue_fits_deadline(1, 0, 1e9L, 2000) && !packed_queue_fits_deadline(50'000'000, 100'000'000, 1e9L, 1100),
        "single-worker packed prequeue missed its grant poll, elapsed receipt or next batch deadline");
    auto packed_lanes = [&](size_t receivers, size_t writers, size_t unfinished, uint64_t inflight, uint64_t bytes)
    {
        // Active receivers and independent busy writers already own the ordinary lanes.
        size_t const receiving = receivers + packed_successor_lane(receivers + writers, receivers, writers, unfinished, inflight);
        return destination_plan(bytes, metadata, generation, member, unfinished, 8, 3, 3, memory,
            neutral, receiving, writers);
    };
    require(packed_lanes(1, 1, 4, 2, budget).active == 3 && packed_lanes(1, 1, 4, 2, budget).batch == 3 &&
        packed_lanes(1, 1, 4, 1, budget).active == 2 && packed_lanes(1, 1, 3, 2, budget).active == 2 &&
        packed_lanes(1, 1, 4, 2, metadata + generation + 6 * member + 2 * memory(4, 3)).active == 2 &&
        !packed_successor_lane(3, 1, 1, 8, 3),
        "a measured packed successor exceeded RAM, the inflight cap or the remaining disjoint work");
    auto const pair = packed_lanes(2, 2, 8, 3, budget);
    require(pair.active == 5 && pair.batch == 3 &&
        packed_lanes(2, 2, 8, 2, budget).active == 4 && packed_lanes(2, 2, 5, 3, budget).active == 4 &&
        packed_lanes(2, 2, 8, 3, metadata + generation + 11 * member + 4 * memory(2, 3)).active == 4 &&
        !packed_successor_lane(5, 2, 2, 8, 4),
        "multiple packed receivers did not fund exactly one full successor alongside their independent writers");
    auto const bounded = destination_plan(budget, metadata, generation, member, independent, 32, 64, 1, memory, neutral);
    require(bounded.active > 1 && bounded.active < devices.size() && bounded.batch && bounded.workers,
        "many destinations did not activate a bounded useful subset");
    require(bounded.active * bounded.workers <= 32 && metadata + generation + bounded.active *
        memory(bounded.workers, bounded.batch) + (bounded.active * bounded.batch - 1) * member <= budget,
        "destination leases overcommitted combined CPU or RAM");
    auto const plentiful = destination_plan(128ull * 1024 * mib, metadata, generation, member,
        independent, 32, 64, 1, memory, neutral);
    require(plentiful.active >= bounded.active && plentiful.batch >= bounded.batch,
        "additional RAM did not admit more destination work");
    auto const expensive_rewrites = destination_plan(budget, metadata, generation, member,
        independent, 32, 16, 1, memory, [](size_t active, unsigned, uint16_t batch) { return (batch < 16 ? 10000.0L : 1.0L) / active; });
    require(expensive_rewrites.active < bounded.active && expensive_rewrites.batch == 16,
        "observed rewrite costs did not favor fewer larger batches");
    auto hdd = [&](uint64_t room, bool whole)
    {
        return destination_plan(room * mib, 0, 0, mib, 4, 4, 3, 1,
            [](unsigned, uint16_t) { return mib; }, neutral, 4, 0, whole);
    };
    auto const partial = hdd(7, false), together = hdd(7, true), limited = hdd(2, true);
    require(partial.active == 4 && partial.batch == 1 && together.active == 2 && together.batch == 3 &&
        limited.active == 1 && limited.batch == 2 && hdd(15, true).active == 4,
        "fresh HDD admission failed to fit whole groups or fall back within the RAM budget");
    auto const whole_workers = destination_plan(5 * mib, 0, 0, mib, 1, 8, 3, 1,
        [](unsigned grant, uint16_t) { return grant * mib; }, neutral, 1, 0, true);
    require(whole_workers.workers == 3 && whole_workers.batch == 3,
        "whole-group HDD admission discarded a fitting intermediate worker grant");
    auto finishing = [&](uint64_t room, PackingGrant pack)
    {
        return destination_plan(room, 0, 3 * mib, 3 * mib, 3, 6, 1, 1,
            [](unsigned, uint16_t) { return mib; }, neutral, 2, 1, false, pack);
    };
    require(finishing(9 * mib, {}).active == 2 && finishing(9 * mib, {1, mib}).active == 3 &&
        finishing(9 * mib - 1, {1, mib}).active == 2 && !finishing(9 * mib, {1, 7 * mib}).active,
        "a sealed pack retained a generation slot or spent more than the actual remaining RAM");
    auto const occupied = finishing(9 * mib, {3, 3 * mib});
    require(!occupied.active && occupied.empty_reason == ControllerWait::destination_lanes &&
        finishing(9 * mib, {1, 7 * mib}).empty_reason == ControllerWait::engine_memory,
        "destination admission did not distinguish occupied lanes from exhausted workspace");
    auto receivers = [&](uint64_t room, uint64_t publishing)
    {
        PackingGrant pack{3, 6 * mib, publishing};
        auto retry = [&](size_t active, unsigned, uint16_t)
        { return pack.can_recover(room, 0, (active - pack.active) * 2 * mib, 5 * mib, true) ?
            1.L / active : std::numeric_limits<long double>::infinity(); };
        return destination_plan(room, 0, 0, 0, 5, 5, 1, 1,
            [](unsigned, uint16_t) { return 2 * mib; }, retry, 5, 0, false, pack).active;
    };
    require(receivers(11 * mib, 4 * mib) == 5 && receivers(11 * mib, 2 * mib) == 4 &&
        receivers(9 * mib, 4 * mib) == 4 && !receivers(11 * mib, 0),
        "streamed receivers lost a recoverable slot or spent a publishing writer's live memory");
    for (auto room : {9 * mib, 10 * mib})
    {
        auto const owning = destination_plan(room, 0, 3 * mib, 3 * mib, 2, 4, 2, 1,
            [](unsigned, uint16_t) { return 2 * mib; }, neutral, 1, 1);
        auto const recoverable = admitted_batch_cap(2, 1, room - 3 * mib, 3 * mib, [](uint16_t) { return 2 * mib; });
        auto const receiving = destination_plan(room, 0, 3 * mib, 0, 2, 4, recoverable, owning.batch,
            [](unsigned, uint16_t count) { return 2 * mib + count * (mib / 8); }, neutral, 1, 1);
        require(owning.active * owning.batch == 2 && receiving.active == 2 && receiving.batch == 2,
            "bounded receivers lost a fitting parallel HDD or its recoverable batch");
    }
    devices.back().drives.clear(); groups = writer_groups(devices);
    auto const unknown = destination_plan(budget, metadata, generation, member,
        *std::max_element(groups.begin(), groups.end()) + 1, 32, 64, 1, memory, neutral);
    require(unknown.active > 1 && groups.front() != groups[1] && storage_may_overlap(devices.front(), devices.back()),
        "one unknown destination suppressed parallel admission of unrelated physical writers");
    auto const impossible = destination_plan(metadata + generation, metadata, generation, member,
        independent, 32, 64, 1, memory, neutral);
    require(!impossible.active, "destination activation ignored the next producer peak");
    auto const recovery = destination_plan(budget, metadata, generation, member,
        independent, 32, 1, 3, memory, neutral);
    require(recovery.active && recovery.batch >= 3, "saved recovery membership was reduced to the new batch bound");

    Config worker_config; worker_config.window_bytes = 65536; worker_config.codec_bytes = 4 * mib;
    auto worker_memory = [&](unsigned count, uint16_t batch)
    {
        auto cfg = worker_config; cfg.workers = count;
        return Engine::memory_bytes(18, cfg, batch);
    };
    uint64_t const worker_room = worker_memory(12, 1);
    require(worker_room < worker_memory(24, 1), "worker admission fixture lost its descriptor boundary");
    auto const fewer_workers = destination_plan(metadata + generation + worker_room, metadata, generation,
        member, 1, 24, 1, 1, worker_memory, neutral);
    require(fewer_workers.active == 1 && fewer_workers.workers == 12 && fewer_workers.batch == 1,
        "destination admission discarded a fitting intermediate worker grant");
    require(!destination_plan(metadata + generation + worker_memory(1, 1) - 1, metadata, generation,
        member, 1, 24, 1, 1, worker_memory, neutral).active,
        "worker fallback admitted a destination below its singleton workspace");

    // A successor can keep the former working batch while another owner uses
    // the genuinely released RAM. The reference ceiling is never a lease.
    uint16_t const maximum = 8, former = 6;
    uint64_t const retained_member = 8 * mib;
    auto workspace = [](uint16_t count) { return 4 * mib + uint64_t(count) * 4096; };
    uint64_t const live_room = sum(workspace(maximum), product(maximum - 1, retained_member));
    uint64_t const former_room = sum(workspace(former), product(former - 1, retained_member));
    uint64_t const released = live_room - former_room;
    auto const batch = successor_batch_cap(maximum, live_room, released, retained_member, workspace);
    require(batch == former, "successor admission did not preserve the derived pre-transition batch ceiling");
    uint64_t const fixed = sum(workspace(batch), product(batch - 1, retained_member));
    auto next_memory = [&](unsigned, uint16_t) { return released; };
    require(destination_plan(live_room, fixed, 0, 0, 1, 1, 1, 1, next_memory, neutral).active &&
        !destination_plan(live_room, sum(fixed, released), 0, 0, 1, 1, 1, 1, next_memory, neutral).active,
        "successor admission retained phantom workspace instead of leaving the released RAM available");
    require(successor_batch_cap(maximum, live_room, 0, retained_member, workspace) == maximum,
        "successor admission changed without a predecessor release");
    require(successor_batch_cap(maximum, live_room, live_room, retained_member, workspace) == 1,
        "zero reference admission disabled a newly fitting successor singleton");
    require(!successor_batch_cap(maximum, workspace(1) - 1, live_room, retained_member, workspace),
        "successor singleton fallback bypassed actual workspace admission");
}

void independent_terminal_dispatch()
{
    // Seven independent writers exceed the small exact-search ceiling.
    // The longest write is already first, but the last, three-member batch
    // determines when the complete farm becomes durable.
    std::array<unsigned, 7> generation{3, 3, 3, 3, 3, 6, 9}, disk{24, 12, 12, 12, 12, 12, 21};
    std::array<ExecutionReady, 7> ready;
    std::array<ExecutionLane, 7> lanes;
    for (size_t i = 0; i < lanes.size(); ++i)
    {
        auto& work = lanes[i].work;
        work.generation = generation[i]; work.cpu = 5; work.destination = disk[i];
        work.known = work.io_overlap = true; work.batches = 1; lanes[i].destination = i;
        ready[i] = {i, 0, work.cpu + work.destination, true, uint16_t(generation[i] / 3), false, work.generation};
    }
    std::array<size_t, 7> order{0, 1, 2, 3, 4, 5, 6};
    auto completion = [&]
    {
        unsigned released = 0, last = 0;
        for (auto i : order) { released += generation[i]; last = std::max(last, released + disk[i]); }
        return last;
    };
    unsigned const ordinary = completion();
    auto optimum = ordinary;
    while (std::next_permutation(order.begin(), order.end())) optimum = std::min(optimum, completion());
    auto const chosen = execution_terminal_first(ready, lanes, 7, 1);
    require(chosen == 6 && ordinary == 51 && optimum == 42, "the ordinary critical writer was never promoted");
    std::rotate(order.begin(), order.begin() + *chosen, order.begin() + *chosen + 1);
    require(completion() == optimum && execution_terminal_first(ready, lanes, 2, 1) == chosen,
        "the first grant missed the independently attainable durable lower bound");
    require(!execution_terminal_first(ready, lanes, 1, 1), "the independent ordering overrode scarce packing CPU");
    ready[0].deferrals = ready.size();
    require(!execution_terminal_first(ready, lanes, 7, 1), "the critical writer overtook an aged grant");
    ready[0].deferrals = 0; lanes[0].work.scratch_write = 1;
    require(!execution_terminal_first(ready, lanes, 7, 1), "unattributed scratch service acquired an independent tail");
    lanes[0].work.scratch_write = 0; lanes[0].work.destination = 39; ready[0].remaining = 44;
    require(!execution_terminal_first(ready, lanes, 7, 1), "an equal completion changed ordinary terminal priority");

    // The stable sorted suffix would price [1, 3, 2, 0] at 40, but its
    // third grant is aged. The real rotating owner issues [1, 3, 0, 2]
    // and finishes at 42, slower than the ordinary 41.
    std::array<unsigned, 4> p{3, 2, 3, 1}, q{30, 38, 33, 23};
    for (size_t i = 0; i < p.size(); ++i)
    {
        lanes[i].work.generation = p[i]; lanes[i].work.cpu = 1; lanes[i].work.destination = q[i];
        ready[i] = {i, 0, static_cast<long double>(q[i] + 1), true, uint16_t(p[i]), false,
            static_cast<long double>(p[i])};
    }
    std::array<size_t, 4> feasible{};
    require(execution_terminal_first(std::span(ready).first(4), std::span(lanes).first(4), 4, 1, feasible) == 1 &&
        feasible == std::array<size_t, 4>{1, 2, 3, 0}, "a saved terminal order priced work beyond the age fence");
    for (size_t i = 0; i < 3; ++i)
    {
        auto& work = lanes[i].work;
        work.generation = std::array{2, 2, 1}[i]; work.destination = std::array{36, 20, 35}[i];
        ready[i] = {i, size_t(std::array{2, 2, 1}[i]), work.cpu + work.destination, true,
            uint16_t(work.generation), false, work.generation};
    }
    require(!execution_terminal_first(std::span(ready).first(3), std::span(lanes).first(3), 3, 1),
        "an early fairness release turned ordinary 39 into a projected win but actual 40");

}

void farm_scale_execution()
{
    using namespace grow_controller_test;
    std::vector<ExecutionLane> lanes(1024);
    for (size_t i = 0; i < lanes.size(); ++i)
    {
        auto& lane = lanes[i];
        lane.destination = i; lane.members = 1;
        lane.work.destination = lane.work.destination_bytes = 1; lane.work.batches = 1; lane.work.known = true;
    }
    // Put the expensive writer beyond the terminal order search's mask.
    // Independent disks can overlap; aliases owe the sum, even when every
    // logical destination can receive. A measured joint rate also covers
    // output traffic in the absence of any scratch files.
    lanes.back().work.destination = 4096;
    auto estimate = [&](long double shared = 0)
    { return pipeline_execution_estimate(lanes, 32, 2, 1, lanes.size(), true, 0, lanes.size() - 1, shared); };
    auto independent = estimate();
    require(independent.known && independent.remaining_members == lanes.size() && independent.target_release >= 4096 &&
        independent.limit == ExecutionLimit::disk, "a late physical writer disappeared from the farm forecast");
    auto joint = estimate(.125L);
    require(joint.known && joint.completion >= lanes.size() / .125L && joint.limit == ExecutionLimit::shared_storage,
        "an observed shared storage ceiling was multiplied by destination count");
    for (auto& lane : lanes) lane.destination = 0;
    auto aliases = estimate();
    require(aliases.completion == 4096 + lanes.size() - 1 && aliases.completion > independent.completion,
        "physical aliases created independent farm-scale writer service");
    lanes.back().work.known = false;
    auto partial = estimate();
    require(!partial.known && partial.unmeasured == 1 && partial.remaining_members == aliases.remaining_members &&
        partial.lower_bound == aliases.lower_bound, "unmeasured late service erased measured physical work");
    ConstructionForecast rewrite; rewrite.members = 2; rewrite.batches = 1;
    rewrite.incremental.read = rewrite.incremental.write = 10; rewrite.incremental.syncs = 1;
    ConstructionHistory history; ConstructionSample sample;
    sample.elapsed_ns = 100; sample.written_bytes = 10; sample.write_ns = 20;
    sample.cpu_measured = sample.serial_cpu_measured = true; sample.codec_bytes = 10;
    history.add(sample);
    auto priced = construction_execution_work(rewrite, history, 1, false);
    require(!priced.known && priced.missing == missing_destination && priced.destination == sample.write_ns,
        "a fresh write supplied unobserved prefix read or sync performance");
    sample.read_bytes = 10; sample.read_ns = 30; sample.syncs = 1; sample.sync_ns = 40;
    history.add(sample); priced = construction_execution_work(rewrite, history, 1, false);
    require(priced.known && priced.destination == sample.read_ns + sample.write_ns + sample.sync_ns,
        "matched output observations did not cover growth through sync");

    lanes.resize(2);
    lanes[0].destination = 0; lanes[0].work.destination = 4;
    lanes[1].destination = 1; lanes[1].work.destination = 2;
    auto future = lanes[0]; future.predecessor = 0; future.work = {}; future.members = 20000;
    future.work.add_files(lanes[0].work, future.members); lanes.push_back(future);
    auto const no_loan = pipeline_execution_estimate(lanes, 2, 2, 1, 3, true, 0, 1);
    // The first writer borrows the second HDD. Return it at the first
    // publication so the other owner can start before the long rollover tail.
    lanes[0].scratch = {{1, 1, 0, true}}; lanes[0].committed = true;
    auto const loan = pipeline_execution_estimate(lanes, 2, 2, 1, 3, true, 0, 1);
    require(loan.known && loan.rollover_members == future.members && loan.remaining_members == future.members + 2 &&
        std::fabs(loan.completion - 4 * (future.members + 1)) < 1e-7L && loan.target_release == no_loan.target_release + 4,
        "a borrowed future destination lost its release boundary or its repeated publication cost");
    lanes[2].work.known = lanes[0].work.known = false;
    auto unknown = pipeline_execution_estimate(lanes, 2, 2, 1, 3, true);
    require(!unknown.known && unknown.unmeasured == 1 && unknown.rollover_members == future.members,
        "incomplete evidence on one writer became several unknown destinations or hid future files");

    FarmingRun farm; farm.state.fixed_extent = true; farm.lanes.resize(1); farm.state.directories.resize(1);
    auto& directory = farm.state.directories[0]; auto& layout = directory.layout;
    layout.total_members = 133; layout.files = 34; layout.group_members = 4; layout.fixed_members = true; layout.collection_slots = 4;
    Arguments args;
    auto saved = farm.construction_rollovers(args, 0, 4);
    require(saved.next.members == 4 && saved.next.collection == layout.collection(1) && saved.members == layout.total_members - 4 &&
        !saved.open && !saved.unmeasured_members, "fixed farm horizon lost its terminal partial or collection schedule");
    args.max_groups = 4; args.max_total_members = 13;
    saved = farm.construction_rollovers(args, 0, 4);
    require(saved.members == 9, "farm horizon exceeded the member limit inside its last file");
    farm.state.capacity_fill = true; directory.extents = {3, 1, 2, 3, 4, 1}; args.max_total_members = 64;
    saved = farm.construction_rollovers(args, 0, 3);
    require(saved.members == 6 && saved.next.members == 1 && !saved.open,
        "farm horizon replaced admitted extents with uniform groups or exceeded its file cap");
    args.max_groups = 64;
    require(farm.construction_rollovers(args, 0, 3).open, "unused capacity beyond admitted extents appeared fixed");
    farm.lanes[0].ordinal = directory.extents.size(); farm.lanes[0].completed_members = 14;
    auto waiting = farm.construction_rollovers(args, 0, 0);
    require(waiting.open && !waiting.members && !waiting.next.members,
        "an ungranted farm extent counted the preceding publication twice");
    args.max_total_members = farm.lanes[0].completed_members;
    require(!farm.construction_rollovers(args, 0, 0).open, "a limit-complete farm still waited for another extent");
    args.max_total_members = 64;
    directory.control = "draining";
    require(!farm.construction_rollovers(args, 0, 3).members, "draining a writer still priced unstarted rollovers");
}

void execution_planning()
{
    using namespace grow_controller_test;
    farm_scale_execution();
    // Independent small oracle: enumerate every integer start for the two
    // writes after serial generation, rejecting overlapping shared writers.
    // Fixed orders let us check incumbent commitments as well as the optimum.
    auto oracle = [](unsigned first, unsigned second, bool shared)
    {
        unsigned best = 8 + first + second;
        for (unsigned a = 4; a + first <= best; ++a)
            for (unsigned b = 8; b + second <= best; ++b)
                if (!shared || a + first <= b || b + second <= a)
                    best = std::min(best, std::max(a + first, b + second));
        return best;
    };
    std::array<ExecutionLane, 2> two;
    for (auto& lane : two)
    { lane.work.generation = 4; lane.work.batches = 1; lane.work.known = lane.work.io_overlap = true; }
    auto finish = [&] { return pipeline_execution_estimate(two, 2, 1, 1, 3, true); };
    for (bool shared : {false, true}) for (unsigned a : {1u, 4u, 9u}) for (unsigned b : {1u, 4u, 9u})
    {
        two[0].destination = 0; two[1].destination = shared ? 0 : 1;
        two[0].work.destination = a; two[1].work.destination = b;
        auto const projected = finish();
        require(projected.known && projected.completion == oracle(a, b, shared) && projected.lower_bound <= projected.completion,
            "independent enumeration disagreed with the forecast for a fixed dispatch order");
    }
    require(oracle(1, 9, false) == 17 && oracle(9, 1, false) == 13, "small scheduling oracle lost the final drain");
    two[0].destination = 0; two[0].work.destination = 1;
    two[1].destination = 1; two[1].work.destination = 9;
    auto const grant = pipeline_execution_estimate(two, 2, 1, 1, 3, true, 0, 0);
    require(grant.target_release == 5 && grant.completion == 17,
        "a group grant acquired the cohort's final publication time");
    two[1].committed = true; two[1].ready_after = 10;
    two[1].work.generation = 0; two[1].work.destination = 3; two[1].destination = 1;
    two[0].work.destination = 1;
    two[1].scratch = {{two[0].destination, 1, 0, true}};
    require(finish().completion == 18, "a queued destination used a committed scratch spindle before durable release");
    two[1].scratch = {{2, 1, 0, true}};
    require(finish().completion == 13, "a delayed delivery blocked an independent destination");
    two[1].work.known = false;
    require(!finish().known && finish().unmeasured == 1 && finish().lower_bound > 0,
        "missing service evidence erased the committed receipt or invented a complete upper bound");
    SharedConstructionHistory ram, scratch;
    SharedConstructionHistory::Publication::Shape load{3, 1};
    auto modes = [&](bool trial)
    { return choose_construction_mode(false, load, load, &ram, &scratch, trial); };
    require(!modes(true).external, "a cold optional mode displaced a whole fitting group");
    ram.publication.begin(load); ram.publication.times.add(3, 300);
    require(!modes(false).external && modes(true).reason == ConstructionModeReason::trial,
        "scratch trial ignored remaining useful work or the measured RAM control");
    scratch.publication.begin(load);
    require(!modes(true).external, "an incomplete scratch trial ran repeatedly");
    scratch.publication.times.add(3, 150);
    require(modes(false).external, "a fitting RAM group excluded faster measured scratch at the same cap");
    auto old_roster = std::make_shared<int>(), joined = std::make_shared<int>();
    load.supply = {2, old_roster}; scratch.publication.begin(load); scratch.publication.times.add(3, 150);
    load.supply = {2, joined};
    require(!scratch.publication.rate(load), "an equal-slot worker replacement retained the previous route comparison");
    require(!choose_construction_mode(false, load, load, nullptr, nullptr, false, 100, 99).external &&
        choose_construction_mode(false, load, load, nullptr, nullptr, false, 100, 70).external,
        "whole-schedule selection lost its incumbent or ignored a faster feasible scratch schedule");
    GenerationHistory generation;
    require(generation.member_ns() == 0, "cold generation acquired an invented rate");
    for (unsigned i = 0; i < 8; ++i) generation.add(4, 400);
    generation.add(1, 10000);
    require(generation.member_ns() == 100, "generation history lost its bounded robust rate");
    generation.add(2, 1000, 22, 2);
    require(generation.member_ns(22, 2) == 500 && !generation.member_ns(28, 2) && !generation.member_ns(22, 3),
        "a changed farm cohort inherited an incompatible local generation rate");
    {
        LocalGenerationHistory timings;
        LocalGenerationHistory::Layout normal{"cpu", {}, {8, 3840 * mib}}, cold{"cpu", {}, {}};
        auto tight = normal; tight.cpu.bytes = 3052 * mib;
        auto fewer = normal; fewer.cpu.lanes = 4;
        timings.add(normal, 28, 2, 4, 400);
        timings.add(tight, 28, 2, 1, 300);
        timings.add(fewer, 28, 3, 1, 200);
        require(timings.member_ns(cold, 28, 2) == 300 && timings.member_ns(cold, 28, 3) == 200 &&
            timings.member_ns(normal, 28, 2) == 100 && !timings.member_ns(fewer, 28, 2),
            "a pre-admission forecast used another team's timing or erased a prior grant");
        timings.add(normal, 28, 2, 2, 220);
        timings.add(tight, 28, 2, 0, 900);
        LocalGenerationHistory::Layout gpu{"gpu", "tiny", {}, true};
        timings.add(gpu, 28, 2, 2, 30);
        require(timings.member_ns(normal, 28, 2) == 105 && timings.member_ns(cold, 28, 2) == 105 &&
            timings.member_ns(gpu, 28, 2) == 15 && !timings.member_ns({"gpu", "tiny", {}, false}, 28, 2) &&
            !timings.member_ns({"gpu", "tiny-replay", {}, true}, 28, 2),
            "local generation mixed CPU grants, GPU pipelines or overlap settings");
        for (size_t i = 0; i < GenerationHistory::capacity; ++i) timings.add(tight, 28, 2, 1, 330);
        require(timings.member_ns(cold, 28, 2) == 330 && !timings.member_ns(normal, 28, 2),
            "a dormant generation layout retained stale timings");
    }
    std::vector<ExecutionLane> lanes;
    for (size_t i = 0; i < 60; ++i)
    {
        ExecutionWork work; work.generation = 1000; work.cpu = 240; work.destination = 100;
        work.batches = 98; work.known = work.io_overlap = true;
        lanes.push_back({work, i});
    }
    auto memory = [](unsigned, uint16_t batch) { return mib + uint64_t(batch) * 4096; };
    auto select = [&](size_t resources, unsigned workers = 24)
    {
        return destination_plan(14000000000ull, mib, mib, mib, lanes.size(), workers, 16, 1, memory,
            [&](size_t active, unsigned grant, uint16_t)
            { return pipeline_execution_estimate(lanes, active, workers, grant, resources, true).completion; },
            lanes.size(), 0, false, {}, construction_margin(1));
    };
    auto const producer_bound = select(lanes.size());
    require(producer_bound.active == 1,
        "shared generation was divided by destination count instead of limiting useful concurrency");
    for (auto& lane : lanes) { lane.work.generation = 1; lane.work.destination = 1000; }
    auto const independent = select(lanes.size());
    require(independent.active > 1, "independent measured outputs did not admit useful overlap");
    require(select(lanes.size(), 1).active > 1, "one shared codec worker serialized independent measured HDDs");
    for (auto& lane : lanes) lane.destination = 0;
    require(select(1).active == 1 && select(1, 1).active == 1, "partitions multiplied one physical output's execution capacity");
    for (size_t i = 0; i < lanes.size(); ++i)
    {
        lanes[i].destination = i; lanes[i].scratch = {{lanes.size(), 1}};
        lanes[i].work.destination = 1; lanes[i].work.scratch_read = lanes[i].work.scratch_write = 1000;
    }
    require(select(lanes.size() + 1).active == 1, "shared scratch demand was divided by active destinations");
    lanes.back().work.known = false;
    require(!pipeline_execution_estimate(lanes, 1, 24, 24, lanes.size() + 1, true).known,
        "an unmeasured destination inherited another drive's service rate");
    lanes.back().work.known = true; lanes.back().scratch.clear();
    require(!pipeline_execution_estimate(lanes, 1, 24, 24, lanes.size() + 1, true).known,
        "unknown scratch attribution acquired an execution estimate");
    independent_terminal_dispatch();
    std::array<ExecutionReady, 3> ready{{{7, 0, 100, true}, {8, 0, 300, true}, {9, 0, 200, true}}};
    require(execution_generation_order(ready) == 8, "generation did not start the longest measured downstream tail");
    ready.back().known = false;
    require(execution_generation_order(ready) == 8, "an unmeasured consumer erased observed downstream tails");
    ready[1].members_to_pack = 2; ready[2].members_to_pack = 1;
    require(execution_generation_order(ready) == 9, "cold generation did not release the nearest packable group");
    ready[2].known = true;
    require(execution_generation_order(ready) == 9, "a measured downstream tail delayed the nearest idle drive");
    ready[1].time_to_write = 2; ready[2].time_to_write = 10;
    require(execution_generation_order(ready) == 8, "the scheduler ignored different measured member production times");
    ready[2].tight_capacity = true;
    require(execution_generation_order(ready) == 8, "speculative capacity probe delayed a fitting measured destination");
    ready[1].tight_capacity = true;
    require(execution_generation_order(ready) == 7, "speculative capacity probes displaced a fitting destination");
    ready.back().deferrals = ready.size();
    require(execution_generation_order(ready) == 9, "generation order starved a deferred capacity probe");
    std::array<ExecutionReady, 3> final{{{8, 0, 1, true, 1, false, 1}, {9, 0, 2, true, 2, false, 2}, {10, 0, 10, true, 3, false, 3}}};
    std::array<ExecutionLane, 3> terminal{{{{1, 0, 0, 0, 0, 1, 1, true, true}, 4},
        {{2, 0, 0, 0, 0, 2, 1, true, true}, 7}, {{3, 0, 0, 0, 0, 10, 1, true, true}, 12}}};
    require(execution_generation_order(final) == 8 && execution_terminal_first(final, terminal, 3, 1) == 10 &&
        execution_terminal_first(std::span(final).subspan(1), std::span(terminal).subspan(1), 2, 1) == 10,
        "a short first receipt lengthened publication across independent idle disks");
    final[0].deferrals = final.size(); require(!execution_terminal_first(final, terminal, 3, 1), "terminal ordering starved an aged destination");
    final[0].deferrals = 0; final[1].tight_capacity = true;
    require(!execution_terminal_first(final, terminal, 3, 1), "terminal ordering displaced a fitting destination");
    final[1].tight_capacity = false; terminal[2].destination = terminal[0].destination;
    require(!execution_terminal_first(final, terminal, 3, 1), "terminal ordering multiplied a shared physical writer");
    terminal[2].destination = 12; terminal[1].work.batches = 2;
    require(!execution_terminal_first(final, terminal, 3, 1), "partial final service was treated as a complete batch");
    terminal[1].work.batches = 1; terminal[1].work.known = false;
    require(!execution_terminal_first(final, terminal, 3, 1), "unmeasured final service changed generation order");
    for (size_t i = 0; i < terminal.size(); ++i)
    {
        auto& work = terminal[i].work; work.known = true;
        work.generation = std::array{4, 6, 9}[i]; work.cpu = std::array{9, 4, 9}[i]; work.destination = std::array{8, 5, 13}[i];
        final[i].time_to_write = work.generation; final[i].remaining = work.cpu + work.destination;
    }
    std::array<size_t, 3> dispatch{};
    require(execution_terminal_first(final, terminal, 1, 1, dispatch) == final[0].index && dispatch == std::array<size_t, 3>{0, 2, 1},
        "the terminal schedule missed the 26-unit order after pricing 32 and 31 units");
    TerminalGenerationPlan plan; std::array<TerminalGenerationBatch, 3> inputs{};
    for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = {final[i].index, terminal[i].destination, 1, 0, final[i].members_to_pack};
    auto roster = std::make_shared<int>(1); GenerationSupply supply{1, roster};
    require(plan.choose(final, terminal, inputs, 3, 1, 1, supply, true, 1, 100) == final[0].index,
        "the controller omitted the first exact terminal grant");
    plan.grant(final[0].index, inputs[0].count);
    auto const pending = std::span(final).subspan(1); auto const remaining = std::span(inputs).subspan(1);
    require(execution_generation_order(pending) == final[1].index &&
        plan.choose(pending, std::span(terminal).subspan(1), remaining, 3, 1, 1, supply, true, 2, 100) == final[2].index,
        "the first pending receive restored ordinary order before the second terminal grant");
    auto accepted = plan; accepted.grant(final[2].index, inputs[2].count);
    require(accepted.next(remaining.first(1), pending.first(1), supply, 3) == final[1].index,
        "the final ordinary grant lost its planned member range");
    accepted.grant(final[1].index, inputs[1].count); require(!accepted.count, "completed terminal grants kept an order");
    inputs[2].plot[0] = 1; require(!plan.next(remaining, pending, supply, 2), "changed member kept the saved terminal order");
    inputs[2].plot[0] = 0; inputs[2].time_to_write = 10;
    require(!plan.next(remaining, pending, supply, 2), "changed ordinary priority kept an earlier terminal forecast");
    inputs[2].time_to_write = 0; final[2].deferrals = pending.size();
    require(!plan.next(remaining, pending, supply, 2), "a saved terminal order bypassed an aged grant");
    final[2].deferrals = 0; auto replacement = std::make_shared<int>(1);
    require(!plan.next(remaining, pending, {1, replacement}, 2) && !plan.next(remaining, pending, supply, 100),
        "a replaced worker or elapsed horizon kept the saved terminal order");
    plan.grant(final[1].index, inputs[1].count); require(!plan.count, "a different actual grant retained a terminal plan");
    for (auto& lane : terminal) { lane.work.generation = 1; lane.work.cpu = 1; lane.work.destination = 1; }
    require(!execution_terminal_first(final, terminal, 1, 1, dispatch), "equal terminal completions changed ordinary priority");

    Config cfg; cfg.capacity_bytes = 1000000000000ull; cfg.window_bytes = mib;
    cfg.checkpoint_bytes = 16 * mib; cfg.workers = 24; cfg.merge_inputs = 4;
    auto const large = construction_external_forecast(28, cfg, 0, 1, 98, 1000000000, 1000000000, 4, 64);
    auto const narrow = construction_external_forecast(28, cfg, 0, 1, 98, 1000000000, 1000000000, 4, 4);
    auto const smaller = construction_external_forecast(28, cfg, 0, 1, 48, 1000000000, 1000000000, 4, 64);
    require(large.members == 98 && smaller.members == 48 && large.batches > smaller.batches &&
        large.merged.read < narrow.merged.read && large.merged.write < narrow.merged.write,
        "representative grouping and retained-reader choices lost their run and merge costs");
    long double const summary_bytes = static_cast<long double>(PlotGroupFile::getChunkCountForK(28)) *
        (sizeof(ChunkSummary) + sizeof(uint64_t));
    require(smaller.merged.read == smaller.members * 1000000000.0L + (smaller.batches - 1) * summary_bytes,
        "external final packing invented a compaction below its hard run limit");
    std::array<ConstructionRun, 4> unequal{{{1, 100}, {2, 200}, {3, 300}, {4, 400}}};
    auto const unequal_tail = construction_external_forecast(28, cfg, 10, 1, 11, 100, 100, 4, 4, unequal);
    require(unequal_tail.merged.read == summary_bytes + 1100 && unequal_tail.packing.read == 1100,
        "external forecast compacted unequal adjacent tail ranges or lost the cached committed runs");
    ConstructionHistory history;
    ConstructionSample sample; sample.elapsed_ns = 1000; sample.written_bytes = 100;
    sample.write_ns = 100; sample.read_bytes = 100; sample.read_ns = 100;
    sample.codec_bytes = 100; sample.codec_ns = 100; sample.workers = 2;
    sample.cpu_ns = 100; sample.serial_cpu_ns = 20; sample.cpu_measured = sample.serial_cpu_measured = true;
    sample.io_attributed = true;
    sample.scratch_io = {100, 100, 10, 100, 100, 1, 1, 1};
    sample.destination_io = {10, 100, 10, 10, 100, 1, 1, 1};
    history.execution_contributions.add(sample); history.execution_packing.add(sample);
    require(!history.count && construction_execution_work(large, history, 1000, true, true, true).known,
        "external execution estimates still required ordinary append history");
    history.execution_packing = {};
    require(!construction_execution_work(large, history, 1000, true, true, true).known,
        "missing completed external packing acquired a final-output rate");
    history.execution_packing.add(sample);
    history.execution_packing.samples[0].cpu_measured = false;
    require(!construction_execution_work(large, history, 1000, true, true, true).known,
        "missing thread CPU time was replaced by codec wall time");

    require(streamed_input_candidate(1, 2, true, true, true, false, false) &&
        !streamed_input_candidate(2, 2, true, true, true, false, false) &&
        !streamed_input_candidate(1, 2, false, true, true, false, false) &&
        !streamed_input_candidate(1, 2, true, false, true, false, false) &&
        !streamed_input_candidate(1, 2, true, true, false, false, false) &&
        !streamed_input_candidate(1, 2, true, true, true, true, false) &&
        !streamed_input_candidate(1, 2, true, true, true, false, true),
        "compact-input cold admission weakened physical, capacity, recovery or singleton-progress gates");
    auto retained_memory = [](unsigned workers, uint16_t batch)
    { return 256 * mib + workers * mib + uint64_t(batch) * 4096; };
    auto input_memory = [&](unsigned workers, uint16_t batch) { return sum(retained_memory(workers, batch), 16 * mib); };
    auto neutral = [](size_t active, unsigned, uint16_t) { return 1.0L / active; };
    uint64_t const budget = 14000000000ull, fixed = 60 * mib, producer = 4ull * 1024 * mib, member = 512 * mib;
    auto const ordinary = destination_plan(budget, fixed, producer, member, 60, 24, 16, 1, retained_memory, neutral);
    auto const streamed = destination_plan(budget, fixed, producer, 0, 60, 24, 16, 1, input_memory,
        [&](size_t active, unsigned workers, uint16_t batch)
        {
            return input_memory(workers, batch) <= (budget - fixed - producer) / active ?
                1.0L / active : std::numeric_limits<long double>::infinity();
        });
    require(streamed.active > ordinary.active && fixed + producer + streamed.active *
        input_memory(streamed.workers, streamed.batch) <= budget,
        "bounded compact input did not admit another writer while preserving an ordinary singleton producer");
    auto const useful = destination_plan(budget, fixed, producer, member, 60, 24, 16, 1, retained_memory,
        [](size_t active, unsigned, uint16_t batch) { return (batch < 16 ? 10000.0L : 1.0L) / active; });
    auto scratch_bytes = [](uint16_t count) { return 2 * mib + uint64_t(count) * 4 * mib; };
    uint64_t const scratch_capacity = sum(scratch_bytes(4), useful.batch);
    uint16_t const scratch_batch = admitted_batch_cap(useful.batch, 1, scratch_capacity, 0, scratch_bytes);
    auto const scratch_fitting = destination_plan(budget, fixed, producer, 0, 60, 24, scratch_batch, 1, input_memory,
        [&](size_t active, unsigned workers, uint16_t batch)
        {
            return input_memory(workers, batch) <= (budget - fixed - producer) / active ?
                1.0L / active : std::numeric_limits<long double>::infinity();
        });
    require(useful.active && scratch_batch && scratch_batch < useful.batch && scratch_fitting.active > useful.active &&
        scratch_fitting.batch <= scratch_batch && scratch_bytes(scratch_fitting.batch) <= scratch_capacity,
        "a smaller scratch-fitting batch lost the ordinary useful ceiling or rejected additional streamed writers");
    require(!admitted_batch_cap(useful.batch, 1, scratch_bytes(1) - 1, 0, scratch_bytes),
        "compact-input batch admission ignored scratch too small for an ordinary singleton");
    require(execution_singleton_fallback(100, 60, 10, 30) && !execution_singleton_fallback(100, 60, 11, 30) &&
        !execution_singleton_fallback(100, 101, 0, 0) && !execution_singleton_fallback(100, 60, 0, 41),
        "a heterogeneous peer consumed another owner's ordinary singleton fallback headroom");
    std::array<ExecutionLane, 2> mixed;
    for (auto& lane : mixed) { lane.work.generation = 1; lane.work.batches = 1; lane.work.known = lane.work.io_overlap = true; }
    mixed[0].destination = 0; mixed[0].scratch = {{1, 1}}; mixed[0].work.scratch_write = 1000;
    mixed[1].destination = 1; mixed[1].work.destination = 1000;
    auto const same_nvme = pipeline_execution_estimate(mixed, 2, 24, 12, 2, true);
    require(same_nvme.known && same_nvme.completion >= mixed[0].work.scratch_write + mixed[1].work.destination,
        "NVMe output and another owner's scratch multiplied the same physical resource");
    mixed[0].scratch = {{1, 2}, {2, 1}, {2, 1}}; mixed[0].parallel_scratch = true;
    mixed[0].work.scratch_bytes = 3000;
    auto stripe = [&](long double bandwidth)
    { return pipeline_execution_estimate(mixed, 2, 24, 12, 3, false, bandwidth).completion; };
    require(stripe(0) == 1502 && stripe(1) == 3002,
        "striped execution lost shared destination service or exceeded observed simultaneous bandwidth");
    mixed[1].work.destination = 0;
    require(stripe(0) == 502, "two paths to one scratch disk multiplied its parallel service");
    mixed[0].parallel_scratch = false;
    require(stripe(0) == 1002, "an unmeasured stripe earned an unobserved bandwidth gain");
    mixed[0].parallel_scratch = true;
    mixed[0].scratch.front().transfer_ns = 4000;
    require(stripe(0) == 4002, "a fall in available scratch bandwidth left the execution estimate unchanged");
    {
        FreshPublicationTiming timing;
        FreshPublicationTiming::Shape fresh;
        fresh.path.fill('a'); fresh.k = 28; fresh.strength = 2; fresh.members = 3;
        fresh.cpus = fresh.writer_threads = 8; fresh.slots = 1; fresh.host_bytes = fresh.gpu_bytes = 8192;
        timing.add(fresh, 16, 10);
        require(timing.bounds(fresh).can_share_link(), "a measured fresh writer lost its shared-link window");
        timing.add(fresh, 40, 5);
        for (unsigned i = 0; i < 7; ++i) timing.add(fresh, 17 + i % 2, 8 + i % 2);
        auto const stalled = timing.bounds(fresh);
        require(stalled.whole_ns == 17 && !stalled.can_share_link(),
            "a slow sync lost the independent writer forecast or granted a shared-link trial");
        timing.add(fresh, 18, 9);
        auto const recovered = timing.bounds(fresh);
        require(recovered.can_share_link() && recovered.whole_ns == 17 && recovered.suffix_ns == 9,
            "an expired SSD stall still disabled the fresh stage");
        auto changed = fresh; changed.path[0] = 'b';
        auto resized = fresh; --resized.cpus;
        auto narrower = fresh; --narrower.members;
        require(!timing.bounds(changed).whole_ns && !timing.bounds(resized).whole_ns && !timing.bounds(narrower).whole_ns,
            "a changed route, grant or member count inherited old fresh writer timing");
        timing.add(changed, 20, 9);
        require(!timing.bounds(fresh).whole_ns && timing.bounds(changed).suffix_ns == 11,
            "a new foreground route did not reset the recent fresh window");

        FreshTransferTiming solo; solo.start = 100;
        for (uint64_t chunk = 1; chunk <= 8; ++chunk) solo.received(100 + 10 * chunk, chunk, 8, 64, 2, 3);
        timing.add(changed, 100, 10, solo);
        auto const bounds = timing.bounds(changed, 150);
        FreshTransferTiming current; current.start = 200;
        require(!current.healthy(bounds.transfer, 205, 2), "a shared Fresh trial had no live foreground body");
        current.received(210, 1, 8, 64, 2, 3);
        require(current.healthy(bounds.transfer, 215, 2) && current.read_ns == 2 && current.sink_ns == 3,
            "a healthy foreground lost its separate payload and sink observations");
        require(!current.healthy(bounds.transfer, 223, 2), "a saturated shared path kept its stalled trial");
        current.received(223, 2, 8, 64, 2, 3);
        require(!current.healthy(bounds.transfer, 224, 2), "slow partial progress hid a missed foreground milestone");
        require(!timing.bounds(changed, 180).whole_ns, "expired solo progress still authorized a shared trial");

        SharedFreshEvidence::Routes routes{fresh, changed};
        SharedFreshEvidence rejected{routes, 100, false};
        require(!rejected.permits(routes, 80) && !rejected.reuses(routes, 80), "an unproductive exact pair was tried again");
        SharedFreshEvidence accepted{routes, 100, SharedFreshEvidence::gained(20, 22, 12, 5)};
        require(accepted.reuses(routes, 80) && !SharedFreshEvidence::gained(20, 28, 12, 5),
            "a shared stage ignored the cost it displaced on the foreground publication");
        ++routes.staged.cpus;
        require(accepted.permits(routes, 80) && !accepted.reuses(routes, 80) && !accepted.reuses(accepted.routes, 100),
            "a resized route or expired pair inherited a measured shared gain");
    }
    PoolPublicationHistory publications;
    PoolPublicationHistory::Shape const shape{28, 2, 3};
    {
        std::array<PublicationWriterCandidate, 9> const candidates{{
            {0, 28, 2, 3, true, true, false},
            {0, 28, 2, 3, true, true, false}, // A second directory on the same HDD.
            {1, 28, 2, 3, false, true, false}, // An independent SSD.
            {2, 28, 2, 4, true, true, false},
            {3, 28, 3, 3, true, true, false},
            {4, 27, 2, 3, true, true, false},
            {5, 28, 2, 3, true, true, true}, // A matching publication already enrolled.
            {5, 28, 2, 3, true, true, false},
            {5, 28, 2, 3, true, false, true}, // An incompatible active alias blocks this writer.
        }};
        auto writers = [&](size_t count)
        {
            return rotating_publication_writers(6, 0, shape, std::span(candidates).first(count),
                [](auto const& candidate) { return std::optional{candidate}; });
        };
        auto const mixed_writers = writers(6);
        auto const cold_choice = publications.select(shape, mixed_writers.comparable, 4, 0, "auto",
            mixed_writers.comparable == 1);
        require(mixed_writers.comparable == 1 && mixed_writers.other == 4 && cold_choice.width == 1 && cold_choice.encoded,
            "rotating publication counted an alias, SSD or different group shape in its comparison");
        auto const comparable = writers(8), blocked = writers(9);
        require(comparable.comparable == 2 && comparable.other == 4 && blocked.comparable == 1 && blocked.other == 5,
            "rotating publication miscounted the matching HDD or its active conflicting alias");
    }
    auto choose = [&] { return publications.select(shape, 2, 2, 2, "auto"); };
    auto first = choose();
    require(first.encoded && first.trial && publications.begin(shape, first, 10) &&
        publications.begin(shape, choose(), 12) && !publications.begin(shape, choose(), 13), "pooled trial did not fill two writers");
    publications.publish(3, 20, true);
    require(!publications.begin(shape, choose(), 21) && choose().encoded, "first publication ended a live pooled trial");
    publications.publish(3, 80, true);
    auto second = choose();
    require(!second.encoded && second.trial && publications.begin(shape, second, 100) &&
        publications.begin(shape, choose(), 110), "packed control did not use the same writer width");
    publications.publish(3, 140, true); publications.publish(3, 150, true);
    require(!choose().encoded && !choose().trial, "pooled output ignored the last durable publication");
    require(publications.select(shape, 2, 2, 0, "auto").width == 1, "automatic writers skipped the narrower control");
    require(publications.begin(shape, choose(), 200) && publications.begin(shape, choose(), 210) &&
        !publications.begin(shape, choose(), 215), "steady-state sample enrolled an extra writer");
    publications.publish(3, 400, true); publications.publish(3, 500, true);
    require(choose().encoded, "publication policy ignored a slower completed wave");
    auto different = publications.select({28, 2, 8}, 2, 2, 2, "auto");
    require(different.trial && different.encoded, "pooled timings leaked into a different group shape");

    PoolPublicationHistory scaling;
    for (auto const& [width, encoded, per_member] : std::array<std::tuple<size_t, bool, unsigned>, 6>{
        {{2, false, 30}, {2, true, 12}, {3, false, 20}, {3, true, 16}, {4, false, 18}, {4, true, 19}}})
    {
        auto trial = scaling.select(shape, 5, 2, 0, "auto", false);
        require(trial.width == width && trial.encoded == encoded, "pooled scaling did not compare like writer widths");
        for (size_t i = 0; i < width; ++i) require(scaling.begin(shape, trial, 0), "could not enroll scaling trial");
        for (size_t i = 0; i < width; ++i) scaling.publish(3, width * 3 * per_member, true);
    }
    require(scaling.select(shape, 5, 2, 0, "auto", false).width == 5,
        "improving packed transfers did not test the remaining physical writer");

    PoolPublicationHistory interior;
    for (unsigned wave = 0; wave < 16; ++wave)
    {
        auto const choice = interior.select(shape, 8, 4, 0, "packed");
        if (!choice.trial) break;
        auto const distance = choice.width > 6 ? choice.width - 6 : 6 - choice.width;
        for (size_t i = 0; i < choice.width; ++i) require(interior.begin(shape, choice, 0), "could not enroll HDD width trial");
        for (size_t i = 0; i < choice.width; ++i) interior.publish(3, choice.width * 3 * (10 + distance), true);
    }
    auto const refined = interior.select(shape, 8, 4, 0, "packed");
    require(!refined.trial && refined.width == 6 && !refined.encoded,
        "pooled publication missed the fastest writer count between two coarse trials");

    PoolPublicationHistory limited;
    auto limited_choice = [&] { return limited.select(shape, 2, 2, 2, "auto"); };
    require(limited.begin(shape, limited_choice(), 10), "could not start partial publication trial");
    limited.publish(3, 11, true);
    require(limited.begin(shape, limited_choice(), 20) && limited.begin(shape, limited_choice(), 21),
        "could not start complete publication trial");
    limited.publish(3, 40, true); limited.publish(3, 50, true);
    require(!limited_choice().encoded, "partial cohort was timed as two independent writers");
    auto const last = limited.select(shape, 2, 2, 0, "auto", true, false);
    require(limited.observed(shape) && !last.trial && last.width == 2 && !last.encoded,
        "the final pass started an unneeded trial instead of reusing its measured winner");
    PoolPublicationHistory cold;
    auto const once = cold.select(shape, 4, 2, 0, "auto", false, false);
    require(!cold.observed(shape) && !once.trial && !once.encoded && once.width == 2,
        "a one-pass fill replaced the unmeasured startup plan");
    require(!cold.final_group_encoded(shape, false, false, 20, 0) &&
        !cold.final_group_encoded(shape, true, false, 20, 0) &&
        !cold.final_group_encoded(shape, true, true, 20, 0),
        "the final group switched measured packed generation to an unmeasured fresh width");
    require(cold.final_group_encoded(shape, false, false, 20, 10) &&
        !cold.final_group_encoded(shape, true, false, 20, 30) &&
        cold.final_group_encoded(shape, false, false, 0, 0),
        "the final group did not preserve a faster fresh stream or the cold startup choice");
    {
        PoolPublicationHistory history;
        PoolPublicationHistory::Shape shape{28, 2, 3, {2, std::make_shared<int>(0)}};
        auto const packed = history.select(shape, 1, 1, 1, "auto", false);
        require(!packed.encoded && history.begin(shape, packed, 1), "missing first packed publication");
        history.publish(3, 19, true);
        auto budget = history.fresh_trial_budget_ns(shape, 9, 100);
        require(budget == 18 && !history.finite_output(shape, 9, 100, [&](bool) { return std::optional<long double>{budget}; }) &&
            !history.fresh_trial_budget_ns(shape, 5, 100) && !history.fresh_trial_budget_ns(shape, 900, 100) &&
            !history.fresh_trial_budget_ns({28, 2, 3, {2, std::make_shared<int>(0)}}, 9, 100),
            "short jobs must price a first whole-group trial from the same writer with a later group to benefit");
        auto const fresh = history.select(shape, 1, 1, 1, "auto", false);
        require(fresh.encoded && fresh.trial && history.begin(shape, fresh, 20), "missing bounded whole-group trial");
        history.publish(3, 38, false);
        require(!history.fresh_trial_budget_ns(shape, 6, 100) && !history.select(shape, 1, 1, 1, "auto", false).encoded,
            "a declined bounded trial must return subsequent groups to the measured path");
    }
    {
        std::array<StorageDevice, 2> volumes{{{"fs-a", {"disk-a"}}, {"fs-b", {"disk-a"}}}};
        require(same_publication_drives(volumes), "two volumes on one disk lost their comparable publication history");
        volumes.back().drives = {"disk-b"};
        require(!same_publication_drives(volumes), "a single remaining disk inherited the other disk's publication latency");
        volumes.front().drives.clear(); volumes.back().drives.clear();
        require(!same_publication_drives(volumes) && same_publication_drives(std::span(volumes).first(1)),
            "serialization of unknown topology made distinct destinations comparable");
        PoolPublicationHistory finite;
        auto const offer = std::make_shared<int>(0);
        PoolPublicationHistory::Shape const finite_shape{28, 2, 3, {3, offer}};
        auto const incumbent = finite.select(finite_shape, 1, 1, 0, "auto");
        require(incumbent.encoded && finite.begin(finite_shape, incumbent, 1), "could not enroll the incumbent publication");
        finite.publish(3, 1 + 18'000'000'000, true);
        auto const packed_trial = finite.select(finite_shape, 1, 1, 0, "auto");
        auto const job_members = remaining_publication_members(12, 3, 4, 1, 3);
        size_t queries = 0;
        auto price = [&](std::optional<long double> ns)
        { return [&, ns](bool encoded) { require(!encoded, "the incumbent was priced as its own trial"); ++queries; return ns; }; };
        auto bounded = [&](uint64_t members, std::optional<long double> wave, uint64_t timeout = 300'000'000'000)
        { return finite.finite_output(finite_shape, members, timeout, price(wave)); };
        require(!packed_trial.encoded && packed_trial.trial && job_members == 9 &&
            bounded(job_members, 0) == true && bounded(job_members, 111'000'000'000) == true &&
            !bounded(job_members, 8'000'000'000) && !bounded(job_members, std::nullopt),
            "the sole writer failed to compare the exact trial wave with its remaining durable publications");
        require(bounded(50, 0) == true && !bounded(51, 0) && !bounded(job_members, 0, 30'000'000'000) &&
            !finite.finite_output({28, 2, 3, {3, std::make_shared<int>(0)}}, job_members, 300'000'000'000, price(0)) &&
            remaining_publication_members(UINT64_MAX, 3, 4, 1, 3) == 9 &&
            remaining_publication_members(12, 3, UINT64_MAX, 1, UINT16_MAX) == 9 && queries == 5,
            "a changed worker supply, a fitting deadline or a long job inherited a short writer's trial limit");
        // Recheck the actual grant: an aggregate RTX singleton forecast remains
        // positive even when the Fresh estimator has no strict worker sample.
        auto const terminal = finite.final_group_encoded(finite_shape, true, false, 3'500'000'000, 0);
        require(!terminal && finite.begin(finite_shape, {1, true, false}, 21'000'000'000) &&
            bounded(3, 0).value_or(terminal) && !bounded(3, 8'000'000'000).value_or(terminal),
            "the actual final grant overrode its bounded incumbent or hid a cheaper measured wave");
        finite.publish(3, 39'000'000'000, true);
        require(!finite.select(finite_shape, 1, 1, 1, "packed").encoded && finite.begin(finite_shape, packed_trial, 41'000'000'000),
            "the explicit packed output or a new measured trial was lost");
        finite.publish(3, 49'000'000'000, true);
        require(!bounded(3, 0) && !finite.final_group_encoded(finite_shape, true, false, 0, 1),
            "an earlier incumbent displaced a faster durable comparison");
    }
    PoolPublicationHistory final_wave;
    auto const packed_tail = final_wave.select(shape, 1, 1, 1, "auto", false);
    require(!packed_tail.encoded && final_wave.begin(shape, packed_tail, 10), "could not enroll a packed tail publication");
    final_wave.publish(3, 100, true);
    require(!final_wave.final_group_encoded(shape, true, false, 0, 0),
        "a measured packed publication permitted an unmeasured fresh tail");
    auto const fresh_tail = final_wave.select(shape, 1, 1, 1, "auto", false);
    require(fresh_tail.encoded && final_wave.begin(shape, fresh_tail, 110), "could not enroll a fresh tail publication");
    final_wave.publish(3, 170, true);
    require(final_wave.final_group_encoded(shape, false, false, 10, 15) &&
        !final_wave.final_group_encoded({28, 2, 4}, false, false, 10, 15),
        "the final group ignored a faster matching durable publication when its worker delivery was slower");
    auto const five = cold.select(shape, 5, 5, 5, "auto", false);
    for (unsigned i = 0; i < 5; ++i) require(cold.begin(shape, five, 20), "could not enroll five HDD writers");
    require(cold.select(shape, 6, 2, 2, "encoded").width == 2 && cold.select(shape, 6, 2, 2, "encoded").encoded,
        "an in-flight publication sample overrode an explicit width or output");
    for (unsigned i = 0; i < 5; ++i) cold.publish(3, 80, true);
    auto const reused = cold.select(shape, 6, 2, 0, "auto", true, false);
    require(reused.width == 5 && !reused.encoded && !reused.trial && cold.select(shape, 4, 2, 0, "auto", true, false).width == 2,
        "a changed writer count lost a measured feasible width or reused one beyond the available HDDs");

    StreamingInputCohort cohort(3);
    require(cohort.stream_allowed(0) && !cohort.stream_allowed(1), "cold compact input split an existing cohort");
    cohort.admit(0, 98, 10, true, 100); cohort.admit(1, 48, 11, false, 110);
    cohort.complete(0, 98, 1000, 200, 1);
    require(!cohort.may_admit(2) && !cohort.stream_allowed(1), "compact-input cohort did not drain at durable completion");
    cohort.complete(1, 48, 500, 300, 0);
    require(cohort.calibrating() && !cohort.stream_allowed(0) && cohort.may_admit(0) && !cohort.may_admit(2),
        "compact-input trial skipped its matching ordinary baseline");
    cohort.admit(0, 98, 10, false, 400); cohort.complete(0, 98, 1000, 600, 0);
    require(!cohort.may_admit(0) && cohort.may_admit(1), "baseline admitted extra work for an already completed owner");
    cohort.admit(1, 48, 11, false, 610); cohort.complete(1, 48, 500, 900, 0);
    require(std::string(cohort.status()) == "accepted" && cohort.stream_allowed(1),
        "faster durable compact-input cohort was not retained");
    require(cohort.context_allowed(0, 98, 10) && !cohort.context_allowed(0, 48, 10) &&
        !cohort.context_allowed(0, 98, 11) && !cohort.context_allowed(2, 98, 10),
        "learned compact-input retention escaped its owner, group work or physical/options context");
    StreamingInputCohort slower(1);
    slower.admit(0, 98, 10, true, 100); slower.complete(0, 98, 1000, 500, 0);
    slower.admit(0, 98, 10, false, 600); slower.complete(0, 98, 1000, 700, 0);
    require(std::string(slower.status()) == "rejected" && !slower.stream_allowed(0),
        "slower compact input was retained after a completed ordinary baseline");
    StreamingInputCohort changed(1);
    changed.admit(0, 98, 10, true, 100); changed.complete(0, 98, 1000, 200, 0);
    changed.admit(0, 48, 10, false, 300);
    require(std::string(changed.status()) == "uncalibrated" && changed.may_admit(0) && !changed.stream_allowed(0),
        "different group work manufactured a comparable compact-input baseline");
    StreamingInputCohort resources(1);
    resources.admit(0, 98, 10, true, 100); resources.complete(0, 98, 1000, 200, 0);
    resources.admit(0, 98, 11, false, 300);
    require(std::string(resources.status()) == "uncalibrated", "different physical context trained compact-input retention");
    StreamingInputCohort incomplete(1);
    incomplete.admit(0, 98, 10, true, 100); incomplete.complete(0, 98, 1000, 200, 0);
    require(std::string(incomplete.status()) == "uncalibrated" && !incomplete.stream_allowed(0),
        "an unfinished baseline was reported as a learned compact-input gain");
    incomplete.cancel();
    require(!incomplete.calibrating() && incomplete.may_admit(0), "cancelled compact-input calibration blocked ordinary progress");
    StreamingInputCohort failed(1);
    failed.admit(0, 98, 10, true, 100); failed.complete(0, 1, 10, 200, 0);
    require(!failed.stream_allowed(0) && std::string(failed.status()) == "uncalibrated",
        "partial or failed group work trained a complete durable compact-input cohort");
    StreamingInputCohort preflight(1);
    preflight.admit(0, 98, 10, true, 100); preflight.complete(0, 98, 1000, 200, 0, false);
    require(std::string(preflight.status()) == "uncalibrated" && !preflight.stream_allowed(0),
        "a declined input preflight was reported as a measured streaming cohort");
    StreamingInputCohort missing_peer(2);
    missing_peer.admit(0, 98, 10, true, 100, 2); missing_peer.complete(0, 98, 1000, 200, 0);
    require(std::string(missing_peer.status()) == "uncalibrated" && !missing_peer.stream_allowed(0),
        "a predicted extra writer that never admitted trained compact-input retention");
}
void worker_grants(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    cfg.cpu_scheduler = std::make_shared<CodecScheduler>(4);
    auto contents = [](fs::path const& path)
    { auto in = group_tools::input(path.string()); return std::vector<uint8_t>{std::istreambuf_iterator<char>(in), {}}; };
    std::vector<uint8_t> expected;
    for (auto const* mode : {"incremental", "merged", "staged"})
    {
        auto const path = root / (std::string("worker-grant-") + mode);
        Construction engine(path.string(), cfg, false, identity(), mode);
        engine.confirm_identity();
        auto envelope = cfg; envelope.workers = 4;
        auto const admitted = engine.memory_for(envelope, 2, false, false);
        for (unsigned count : {1u, 4u})
        {
            engine.set_workers(count, 2, false, admitted);
            require(engine.config.workers == count && engine.append(input.subspan(count == 1 ? 0 : 2, 2)).accepted,
                "idle construction could not change its task worker grant");
        }
        bool rejected = false;
        try { engine.set_workers(0, 2, false, admitted); }
        catch (std::runtime_error const&) { rejected = true; }
        require(rejected && engine.config.workers == 4, "invalid worker grant changed construction state");
        engine.finish();
        auto const bytes = contents(path);
        if (expected.empty()) expected = bytes;
        else require(bytes == expected, "task worker grants changed ordinary v2 output bytes");
    }
    // A serial merge lease cannot silently acquire the parallel I/O window.
    auto serial = cfg; serial.workers = 1; serial.io_overlap = true;
    auto const admitted = MergeEngine::memory_bytes(18, serial, 2);
    Construction bounded((root / "worker-grant-memory").string(), serial, false, identity(), "merged");
    auto const before = bounded.config;
    bool rejected = false;
    try { bounded.set_workers(4, 2, false, admitted); }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected && bounded.config.workers == before.workers,
        "parallel worker grant exceeded the admitted merge workspace");
    // A saved arena retains its own map geometry even with a larger runtime
    // capacity. Worker admission must price that restored geometry.
    auto const saved_path = root / "worker-grant-restored-arena";
    {
        Construction saved(saved_path.string(), cfg, false, identity(), "merged");
        saved.confirm_identity();
        require(saved.append(input.subspan(0, 2)).accepted, "worker resume fixture did not stage its prefix");
    }
    auto larger = cfg; larger.capacity_bytes = 64ull * 1024 * mib;
    Construction resumed(saved_path.string(), larger, true, identity(), "merged");
    auto resumed_grant = larger; resumed_grant.workers = 4;
    auto const saved_lease = resumed.memory_for(resumed_grant, 2, false, false);
    require(MergeEngine::memory_bytes(18, larger, 2) > saved_lease,
        "worker resume fixture did not distinguish saved and maximum arena maps");
    resumed.confirm_identity();
    resumed.set_workers(4, 2, false, saved_lease);
    require(resumed.append(input.subspan(2, 2)).accepted && resumed.finish().members == 4 &&
        contents(saved_path) == expected, "restored arena could not retune workers within its admitted workspace");
}
void cache_frontiers(fs::path const& root, Config cfg)
{
    grow_controller_test::Arguments options;
    options.max_ram = 512ull << 20;
    auto cache = [&] { return grow_controller_test::configuration(options, cfg.capacity_bytes, 0); };
    auto replay = [&]
    {
        std::vector<std::string> command;
        grow_controller_test::append_replot_arguments(command, options, {}, {}, false);
        auto const flag = std::find(command.begin(), command.end(), "--cache-release");
        return flag == command.end() ? std::string{} : command.at(size_t(flag - command.begin()) + 1);
    };
    require(cache().release_cache && cache().reuse_scratch_cache, "automatic scratch reuse disabled clean-page release");
    require(replay().empty(), "replot command made automatic cache release explicit");
    options.protected_resources = true;
    require(!cache().reuse_scratch_cache, "protected plotting retained scratch");
    options.protected_resources = false; options.io_overlap = false;
    require(!cache().reuse_scratch_cache, "serial plotting retained scratch");
    options.io_overlap = true; options.specified.insert("--cache-release");
    require(cache().release_cache && !cache().reuse_scratch_cache && replay() == "on", "explicit cache release was delayed");
    options.cache_release = false;
    require(!cache().release_cache && !cache().reuse_scratch_cache && replay() == "off", "cache release ignored off");

    cfg.release_cache = true;
    auto const path = root / "cache-frontiers.gplot";
    MergeState arena(path.string(), cfg, false, identity()); arena.confirm();
    auto record = arena.layout(cfg.window_bytes);
    uint64_t const block = record.block_bytes;
    arena.initialize(record, arena.required_bytes(record, 12 * block));
    auto& source = arena.state.runs[0]; auto& neighbor = arena.state.runs[1];
    source.count = 1; neighbor.first = 1; neighbor.count = 1;
    arena.state.run_count = 2; arena.state.members = arena.state.target.group_size = 2;
    MergeState::Writer output(arena, source, cfg.window_bytes), other(arena, neighbor, cfg.window_bytes);
    std::vector<uint8_t> expected(size_t(3 * block + 41));
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = uint8_t(i * 17 + i / block);
    auto const bytes = std::span<uint8_t const>(expected);
    output.write(bytes.first(size_t(block))); output.flush(); arena.checkpoint("cache-first"); output.evict();
    // Interleave a second stream so the physical source map is fragmented.
    other.write(bytes.first(size_t(block + 17))); other.flush();
    output.write(bytes.subspan(size_t(block), size_t(block + 29))); output.flush();
    arena.checkpoint("cache-second"); output.evict(); other.evict();
    output.write(bytes.subspan(size_t(2 * block + 29))); output.flush();
    arena.checkpoint("cache-third"); output.evict(); output.evict();

    MergeState::Reader input(arena, source, 2 * block);
    std::vector<uint8_t> actual(expected.size());
    input.read(std::span(actual).first(size_t(block + 17)));
    uint64_t const read_before = arena.stats.read_bytes;
    for (uint64_t offset : {block + 31, 2 * block - 4, 2 * block + 8})
    {
        uint64_t value = 0; std::memcpy(&value, expected.data() + offset, sizeof(value));
        require(input.value_at<uint64_t>(offset) == value, "fragmented run lookahead changed packet bytes");
    }
    auto const cached = input.peek();
    require(input.position() == block + 17 && cached.size() == block - 17 &&
        arena.stats.read_bytes == read_before + 2 * sizeof(uint64_t) &&
        std::equal(cached.begin(), cached.end(), expected.begin() + size_t(block + 17)),
        "run lookahead moved its consumer or replaced its unconsumed cache");
    uint32_t const retired = source.head;
    arena.release(source, input.position()); arena.checkpoint("cache-consumed");
    // Cache advice must use the reader's saved physical map after retirement,
    // and leave its separately prefetched, unconsumed bytes available.
    input.evict(input.position());
    require(arena.allocate() == retired, "cache fixture did not recycle its consumed source");
    arena.value(uint64_t(retired) * block, uint64_t(0x12345678));
    input.read(std::span(actual).subspan(size_t(block + 17)));
    require(actual == expected && !input.remaining(), "cache frontier changed fragmented input bytes");
    input.evict(input.position()); input.evict(input.position());
    bool rejected = false;
    try { input.evict(input.position() - 1); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "merge cache frontier moved backwards");
}
void construction_histories()
{
    ConstructionHistories histories(8);
    ConstructionContext context{{"8:16"}, 18, 2, 0, 3, 536870912, 1048576, 16777216, 8388608, 2, true, true, true};
    auto first = histories.find(context);
    require(first && first->snapshot().count == 0 && first->snapshot().shapes.count == 0,
            "a new physical drive inherited unrelated construction observations");
    ConstructionSample sample{1000, 0, 0, 0, 0, 1, 0, 100, 1, 1000};
    first->history.add(sample);
    require(histories.find(context) == first && histories.find(context)->snapshot().count == 1,
            "compatible groups on the same physical drive lost completed evidence");
    uint64_t const before_lookup = histories.memory_bytes();
    auto unobserved = context; unobserved.workers = 1;
    require(histories.find(context, false) == first && !histories.find(unobserved, false) &&
        histories.memory_bytes() == before_lookup,
        "candidate history lookup allocated or crossed the worker compatibility boundary");
    auto other = context; other.drives = {"8:32"};
    require(histories.find(other) != first && histories.find(other)->snapshot().count == 0,
            "unrelated physical drives shared construction observations");
    other.drives.clear(); require(!histories.find(other), "unknown topology shared construction history");
    other = context; other.k = 20;
    require(histories.find(other) != first, "different plot parameters shared construction observations");
    other = context; other.compact = false;
    require(histories.find(other) != first, "different producer settings shared construction observations");
    other = context; other.checkpoint /= 2;
    require(histories.find(other) != first, "different explicit I/O settings shared construction observations");
    other = context; other.scratch_drives = {"8:48"};
    auto const demand = histories.find(other);
    require(demand != first, "external scratch shared destination-only construction observations");
    auto phase = other; phase.workers = 1;
    uint64_t const demand_memory = histories.memory_bytes();
    require(histories.reuse_external(demand, phase) == demand && !histories.find(phase, false) &&
        histories.memory_bytes() == demand_memory,
        "changed phase grant lost compatible CPU evidence or weakened ordinary worker isolation");
    require(histories.execution(unobserved) == first && histories.execution(phase) == demand &&
        phase.workers == 1 && !histories.find(phase, false),
        "forecast grant normalization changed the caller's key or crossed RAM and scratch histories");
    auto second = histories.find(unobserved);
    require(second && second != first && histories.find(unobserved, false) == second &&
        histories.execution(unobserved) == first && histories.find(context, false) == first,
        "inserting a second grant changed the original normalized construction context");
    std::array<ConstructionContext, 9> incompatible{phase, phase, phase, phase, phase, phase, phase, phase, phase};
    incompatible[0].scratch_drives = {"8:64"}; incompatible[1].drives.clear();
    incompatible[2].k = 20; incompatible[3].max_ram /= 2; incompatible[4].io_overlap = false;
    incompatible[5].window /= 2; incompatible[6].checkpoint /= 2; incompatible[7].codec /= 2;
    incompatible[8].reuse_scratch_cache = true;
    for (auto const& candidate : incompatible)
        require(!histories.reuse_external(demand, candidate), "incompatible external phase context reused CPU evidence");

    auto cfg = configuration(); cfg.workers = 1;
    ConstructionForecast forecast;
    forecast.batches = 4; forecast.incremental.codec = 100;
    forecast.merged.codec = 10; forecast.merged.syncs = 2;
    forecast.finalization.codec = forecast.packing.codec = 8;
    forecast.finalization.syncs = forecast.layout.syncs = 2;
    require(prefer_merged(forecast, cfg, first->history), "completed codec evidence did not price merged work");
    auto const codec = construction_rates(first->history).codec;
    ConstructionSample layout{100000, 0, 0, 100000, 0, 1, 1};
    first->history.layout.add(layout);
    require(!prefer_merged(forecast, cfg, first->history) && construction_rates(first->history).codec == codec &&
        construction_rates(first->history.layout).codec == 0,
        "layout timing entered the codec model or failed to price finalization");
    first->history.layout = {};
    auto packing = sample; packing.codec_ns *= 100; packing.elapsed_ns = packing.codec_ns;
    first->history.packing.add(packing);
    require(!prefer_merged(forecast, cfg, first->history) && construction_rates(first->history).codec == codec,
        "packing throughput failed to price its own codec work separately");

    auto const ordinary = construction_forecast(18, cfg, 1, 654187, 1, 64);
    ConstructionHistory initial_history; initial_history.add(sample);
    auto const base_cost = construction_cost(ordinary.merged, cfg, construction_rates(initial_history));
    require(std::abs(construction_merged_cost(ordinary, cfg, initial_history) - base_cost) <=
        std::max(1.0L, std::abs(base_cost)) * std::numeric_limits<long double>::epsilon() * 16,
        "phase separation changed the first group's unobserved finalization estimate");

    auto const unknown = construction_forecast(18, cfg, 0, 0, 1, 64);
    auto const inherited = construction_forecast(18, cfg, 0, 0, 1, 64, 654187);
    require(!unknown.batches && inherited.batches && inherited.members == 64 && inherited.incremental.read > 0,
        "fresh-group forecasting ignored compatible canonical size evidence");
    auto const single = construction_forecast(18, cfg, 0, 0, 64, 64, 654187);
    require(single.batches == 1 && single.incremental.read == 0 && !prefer_merged(single, cfg, first->history),
        "inherited history changed fresh single-pass construction admission");
    auto fresh_config = cfg; fresh_config.checkpoint_bytes = 16 * 1024 * 1024;
    auto const fresh = construction_forecast(18, fresh_config, 0, 0, 1, 1, 654187);
    require(fresh.incremental.syncs == 10,
        "fresh ordinary forecast imposed a nonexistent old-source checkpoint frontier");
    auto const full_first = construction_forecast(18, fresh_config, 0, 0, 9, 10, 654187);
    auto const short_first = construction_forecast(18, fresh_config, 0, 0, 9, 10, 654187, true);
    require(short_first.incremental_batches == 2 && full_first.incremental_batches == 2 &&
        short_first.incremental.read == 2 * 654187 && full_first.incremental.read == 18 * 654187 &&
        short_first.incremental.write < full_first.incremental.write &&
        short_first.incremental.codec < full_first.incremental.codec &&
        short_first.merged.read == full_first.merged.read && short_first.merged.write == full_first.merged.write,
        "automatic first-batch order was omitted from ordinary costs or changed merged run balancing");
    auto const continued = construction_forecast(18, fresh_config, 1, 654187, 9, 19, 0, true);
    auto const fixed = construction_forecast(18, fresh_config, 1, 654187, 9, 19);
    require(continued.incremental.read == fixed.incremental.read && continued.incremental.write == fixed.incremental.write &&
        construction_initial_batch(UINT16_MAX, 9) == 9 && construction_initial_batch(10, 0) == 0 &&
        construction_initial_batch(9, 9) == 9,
        "batch forecasting changed a complete batch or unbounded group");
    auto const remainder = construction_forecast(18, fresh_config, 4, 4 * 654187, 9, 19, 0, true);
    auto const full_remainder = construction_forecast(18, fresh_config, 4, 4 * 654187, 9, 19);
    require(remainder.incremental_batches == 2 && full_remainder.incremental_batches == 2 &&
        remainder.incremental.read == 28 * 654187 && full_remainder.incremental.read == 34 * 654187 &&
        remainder.incremental.write < full_remainder.incremental.write &&
        remainder.incremental.codec < full_remainder.incremental.codec &&
        remainder.merged.read == full_remainder.merged.read && remainder.merged.write == full_remainder.merged.write,
        "continued group forecast did not put the short batch before repeated prefix work");
    // Independently minimize total written membership over every possible
    // partition. This includes odd caps and nonempty starting groups.
    for (uint16_t prefix : {0, 1, 7}) for (uint16_t cap = 1; cap <= 17; ++cap)
    {
        std::array<uint64_t, 65> best{};
        for (uint16_t remaining = 1; remaining < best.size(); ++remaining)
        {
            best[remaining] = UINT64_MAX;
            for (uint16_t count = 1; count <= std::min(remaining, cap); ++count)
                best[remaining] = std::min(best[remaining], best[remaining - count] + prefix + remaining);
            uint64_t written = 0, members = prefix;
            uint16_t last = 0;
            for (uint16_t left = remaining; left;)
            {
                uint16_t const count = construction_initial_batch(left, std::min(left, cap));
                members += count; written += members; left -= count; last = count;
            }
            require(written == best[remaining], "short-first batches did not minimize repeated prefix writes");
            require(last == std::min(remaining, cap), "short-first batches did not retain the largest final batch");
        }
    }
    auto clipped = fresh_config; clipped.capacity_bytes = 9 * 654187;
    auto const capacity = construction_forecast(18, clipped, 0, 0, 9, 10, 654187, true);
    require(capacity.members == 9 && capacity.batches == 1 && capacity.incremental_batches == 2,
        "capacity-limited forecasting lost the distinct incremental and merged schedules");
    ConstructionSample shape; shape.member_bytes = 654187; shape.chunk_bytes = 4096;
    for (size_t i = 0; i < first->history.shapes.samples.size(); ++i) first->history.shapes.add(shape);
    auto outlier = shape; outlier.member_bytes *= 100;
    first->history.shapes.add(outlier);
    require(construction_shape(first->history.shapes) == shape.member_bytes,
        "one skewed group replaced the canonical size history");
    for (size_t i = 0; i < first->history.shapes.samples.size(); ++i) first->history.shapes.add(outlier);
    require(construction_shape(first->history.shapes) == outlier.member_bytes,
        "canonical size history did not adapt to sustained change");
}
void phase_worker_demand()
{
    ConstructionHistory history;
    unsigned const workers = 8, neutral = workers / 2;
    require(external_staging_workers(workers, history) == neutral && !external_staging_workers(1, history),
        "unobserved phase demand changed the conservative worker split");
    ConstructionSample busy; busy.elapsed_ns = 1000000; busy.workers = 4;
    busy.cpu_ns = busy.elapsed_ns * busy.workers; busy.cpu_measured = true;
    auto idle = busy; idle.cpu_ns = 1;
    for (unsigned i = 0; i < 4; ++i)
    { history.external_staging.add(busy); history.external_packing.add(idle); }
    require(external_staging_workers(workers, history) == neutral + 1,
        "sustained measured staging demand did not receive its bounded extra worker");
    history.overlap_workers = workers; history.overlap_staging_workers = neutral + 1;
    history.external_packing.add(busy);
    require(external_staging_workers(workers, history) == neutral + 1,
        "one conflicting sample defeated phase-demand hysteresis");
    for (unsigned i = 0; i < 4; ++i)
    { history.external_staging.add(idle); history.external_packing.add(busy); }
    require(external_staging_workers(workers, history) == neutral - 1,
        "sustained opposite phase demand did not reverse the bounded grant");
    auto missing = busy; missing.cpu_measured = false; history.external_staging.add(missing);
    require(external_staging_workers(workers, history) == neutral,
        "unsupported thread CPU evidence masqueraded as zero demand");
}
void cpu_matching_lanes()
{
    std::function<void()> check;
    pos2gpu::cpu::detail::Work work(4, check);
    std::array<unsigned, 4> visits{};
    auto phase = [&](unsigned lanes, bool fail = false) {
        std::mutex mutex;
        std::condition_variable ready;
        unsigned started = 0;
        work.parallel(lanes, [&](unsigned lane, size_t) {
            // Hold one task on each active lane, even on a single-core host.
            thread_local unsigned rounds = 0;
            require(lane < lanes && ++rounds == ++visits[lane], "CPU matching lane was replaced between phases");
            std::unique_lock lock(mutex);
            ++started;
            ready.notify_all();
            require(ready.wait_for(lock, std::chrono::seconds(5), [&] { return started == lanes; }),
                "CPU matching team did not start every admitted lane");
            if (fail && lane == 1) throw ConstructionInterrupted{};
        });
    };
    phase(2); phase(4); phase(1);
    bool interrupted = false;
    try { phase(2, true); } catch (ConstructionInterrupted const&) { interrupted = true; }
    require(interrupted, "CPU helper cancellation did not reach the owner");
    phase(4);
}
void joined_worker_cpu(Members input)
{
    Member compact(std::vector<uint64_t>(input[0].raw().begin(), input[0].raw().end())); compact.compact(18);
    std::array<FragmentRegion, 1> regions{compact.view().region(0)};
    std::array<ChunkInput, 1> tasks{ChunkInput{0, {}, 0, regions}};
    std::array<ChunkSummary, 1> summaries;
    std::array<uint64_t, 1> lengths;
    ParallelEncoder encoder(18, 2, 8 * 1024 * 1024);
    encoder.summarize(tasks, summaries); auto const summarized = encoder.cpu_time();
    encoder.encode(tasks, lengths); auto const encoded = encoder.cpu_time();
    bool const supported = thread_cpu_nanoseconds().has_value();
    require(encoded.measured == supported && (!supported ||
        (summarized.nanoseconds && encoded.nanoseconds > summarized.nanoseconds && lengths[0])),
        "joined summary/encoding jobs omitted CPU evidence or reported unsupported zero demand");
}
void construction_selection()
{
    auto cfg = configuration();
    cfg.capacity_bytes = 256ull * 1024 * 1024; cfg.window_bytes = 1024 * 1024;
    cfg.checkpoint_bytes = 16 * 1024 * 1024; cfg.workers = 4;
    require(!prefer_merged(construction_forecast(18, cfg, 1, 654187, 64, 64), cfg),
            "one remaining batch selected merging");
    require(prefer_merged(construction_forecast(18, cfg, 1, 654187, 1, 64), cfg),
            "many repeated rewrites did not select merging");
    auto short_growth = construction_forecast(18, cfg, 1, 654187, 1, 3);
    ConstructionSample sync_bound{100000000, 0, 1000000, 99000000, 0, 654187, 11, 654187, 4};
    ConstructionSample codec_bound{100000000, 0, 1000000, 0, 0, 654187, 11, 654187, 4};
    // Parallel joining saves codec work even for this short growth, while
    // its checkpoint saving is too small to justify a sync-bound switch.
    require(!prefer_merged(short_growth, cfg, sync_bound) && prefer_merged(short_growth, cfg, codec_bound),
            "construction choice ignored measured storage and codec costs");
    cfg.window_bytes = 16 * 1024 * 1024; cfg.capacity_bytes = 64 * 1024 * 1024;
    require(!prefer_merged(construction_forecast(18, cfg, 1, 654187, 1, 64), cfg),
            "construction choice ignored merge reserve");
    cfg.window_bytes = 1024 * 1024; cfg.capacity_bytes = 128ull * 1024 * 1024 * 1024;
    require(!prefer_merged(construction_forecast(28, cfg, 1, 1000000000, 1, 5), cfg) &&
        prefer_merged(construction_forecast(28, cfg, 1, 1000000000, 1, 64), cfg),
        "k28 construction choice lost the short/long growth distinction");
    require(prefer_merged(construction_forecast(28, cfg, 60, 60000000000, 1, 64), cfg),
            "construction choice ignored the existing ordinary prefix");
    auto const two = construction_forecast(28, cfg, 1, 1000000000, 1, 64);
    cfg.merge_inputs = 4;
    auto const four_way = construction_forecast(28, cfg, 1, 1000000000, 1, 64);
    require(four_way.merged.read < two.merged.read && four_way.merged.write < two.merged.write,
            "four-input forecast did not reduce merge traffic");
    uint64_t const widest = 16 * 1024 * 1024;
    require(four_input_candidate(cfg, true, true, widest, 0) &&
        !four_input_candidate(cfg, false, false, widest, 4) &&
        !four_input_candidate(cfg, false, true, widest, 4),
        "merge input selection ignored device evidence or rotating preread width");
    cfg.window_bytes = widest;
    require(!four_input_candidate(cfg, false, true, widest, 0) &&
        four_input_candidate(cfg, false, true, widest, 1),
        "rotating merge selection ignored completed timings");
    cfg.merge_inputs = 2;
    auto const retained_two = construction_forecast(28, cfg, 10, 10000000000ull, 9, 64);
    cfg.merge_inputs = 4;
    auto const retained_four = construction_forecast(28, cfg, 10, 10000000000ull, 9, 64);
    require(retained_two.merged.read == retained_four.merged.read &&
        retained_two.merged.write == retained_four.merged.write,
        "final reader retention still depended on compaction fan-in");
    // With sixteen retained readers, this larger group saves enough compaction
    // to clear the switching margin. Price that against smaller reader refills.
    cfg.capacity_bytes = 512ull * 1024 * 1024 * 1024;
    cfg.merge_inputs = 2;
    auto const hdd_two = construction_forecast(28, cfg, 10, 10000000000ull, 9, 384);
    cfg.merge_inputs = 4;
    auto const hdd_four = construction_forecast(28, cfg, 10, 10000000000ull, 9, 384);
    ConstructionSample streaming;
    streaming.elapsed_ns = 2000000000; streaming.read_ns = streaming.write_ns = 1000000000;
    streaming.read_bytes = streaming.written_bytes = 100 * widest;
    streaming.read_calls = streaming.write_calls = 100; streaming.workers = cfg.workers;
    ConstructionHistory streaming_history; streaming_history.add(streaming);
    require(prefer_four_inputs(hdd_four, hdd_two, cfg, streaming_history),
        "rotating merge selection ignored substantial sequential traffic savings");
    auto latency = streaming;
    latency.read_ns *= 10; latency.read_bytes *= 8; latency.write_ns /= 100;
    latency.elapsed_ns = latency.read_ns + latency.write_ns;
    ConstructionHistory latency_history; latency_history.add(latency);
    require(!prefer_four_inputs(hdd_four, hdd_two, cfg, latency_history) &&
        !prefer_four_inputs(hdd_two, hdd_two, cfg, streaming_history),
        "rotating merge selection ignored refill cost or its saving margin");
    ConstructionHistory history;
    for (unsigned i = 0; i < 4; ++i) history.add(sync_bound);
    auto const stable = construction_rates(history);
    auto delayed = sync_bound; delayed.sync_ns *= 100; delayed.elapsed_ns *= 100;
    history.add(delayed);
    require(construction_rates(history).sync == stable.sync, "one delayed flush replaced the timing history");
    for (unsigned i = 0; i < 8; ++i) history.add(codec_bound);
    require(construction_rates(history).sync == 0, "timing history did not adapt to sustained change");
    cfg.capacity_bytes = 64 * 1024 * 1024 / 3; cfg.window_bytes = 16 * 1024 * 1024;
    auto const oversized = construction_forecast(18, cfg, 1, 640000, 1, 16);
    cfg.window_bytes = 4 * 1024 * 1024;
    auto const fitting = construction_forecast(18, cfg, 1, 640000, 1, 16);
    require(fitting.incremental.syncs < oversized.incremental.syncs,
            "ordinary forecast ignored a redo window that cannot fit near capacity");
    cfg.window_bytes = 65536; cfg.checkpoint_bytes = 16 * 1024 * 1024;
    cfg.capacity_bytes = 128ull * 1024 * 1024 * 1024;
    auto const large_blocks = construction_forecast(18, cfg, 1, 654187, 1, 16);
    cfg.capacity_bytes = 64 * 1024 * 1024;
    auto const small_blocks = construction_forecast(18, cfg, 1, 654187, 1, 16);
    require(small_blocks.finalization.syncs > large_blocks.finalization.syncs,
            "layout forecast ignored dependent moves between smaller blocks");
    cfg.window_bytes = 16 * 1024 * 1024; cfg.capacity_bytes = 128ull * 1024 * 1024 * 1024;
    cfg.checkpoint_bytes = 256 * 1024 * 1024;
    auto const block = MergeEngine::block_bytes(cfg), memory = MergeEngine::memory_bytes(28, cfg, 64);
    auto const short_transaction = construction_forecast(28, cfg, 1, 1000000000, 1, 64);
    cfg.checkpoint_bytes = 1024 * 1024 * 1024;
    auto const long_transaction = construction_forecast(28, cfg, 1, 1000000000, 1, 64);
    require(block == 256 * 1024 * 1024 && MergeEngine::block_bytes(cfg) == block &&
        MergeEngine::memory_bytes(28, cfg, 64) == memory,
        "longer merge transactions enlarged blocks or codec memory");
    require(long_transaction.minimum_merge_bytes > short_transaction.minimum_merge_bytes &&
        long_transaction.merged.syncs < short_transaction.merged.syncs,
        "checkpoint forecast ignored the reserve and sync tradeoff");
    auto const rates = construction_rates(sync_bound);
    require(construction_cost(long_transaction.merged, cfg, rates) < construction_cost(short_transaction.merged, cfg, rates),
        "checkpoint selection ignored measured durability cost");
    cfg.capacity_bytes = 7ull * 1024 * 1024 * 1024 / 2;
    auto const oversized_transaction = construction_forecast(28, cfg, 1, 1000000000, 1, 8);
    cfg.checkpoint_bytes = 256 * 1024 * 1024;
    auto const fitting_transaction = construction_forecast(28, cfg, 1, 1000000000, 1, 8);
    require(oversized_transaction.minimum_merge_bytes > cfg.capacity_bytes &&
        fitting_transaction.minimum_merge_bytes <= cfg.capacity_bytes &&
        !prefer_merged(oversized_transaction, cfg, sync_bound),
        "longer checkpoint bypassed merge space admission");
}
void external_batch_selection()
{
    using namespace grow_controller_test;
    Arguments args; args.batch = 8; args.member_storage = "compact";
    auto const requested = identity_from(identity());
    Backend backend; backend.mode = "gpu"; backend.generation_overlap = true;
    backend.generated_members = 8; backend.generation_ns = 8000000000ull;
    backend.gpu_pipeline = "compact";
    backend.record_generation(requested, backend.generated_members, backend.generation_ns);
    // No GPU is constructed or called. The controller uses its real member
    // bound and a modeled producer peak to exercise the actual policy helper.
    Producer producer{requested, nullptr, backend, args, args.max_ram, mib, 0};
    auto const storage = member_storage_bound(args, requested);
    producer.budget = sum(sum(producer.fixed, producer.next_peak(8)), product(7, storage));
    group_grow::ExternalEngine::BatchResources resources;
    resources.members = 8; resources.runs = resources.packets = 1;
    resources.bytes = 8 * mib; resources.source_bytes = mib / 16;
    resources.packet_bytes = 8; resources.readers = 64;
    auto cfg = configuration(); cfg.window_bytes = 16 * mib;
    ExternalBatchHistory history;
    auto select = [&](ExternalBatchHistory& observations, uint16_t maximum = 64, uint64_t retained = 0)
    { return external_batch_size(observations, resources, producer, cfg, maximum, 8, retained, 0); };
    auto sample = [](uint64_t seconds)
    {
        group_grow::ConstructionSample value; value.elapsed_ns = seconds * 1000000000ull;
        value.written_bytes = 8 * mib; value.codec_bytes = 8 * mib;
        return value;
    };
    auto add = [&](ExternalBatchHistory& observations, uint16_t count, uint64_t planning, uint64_t encoding)
    { observations.add(count, sample(planning), sample(encoding)); };
    require(select(history) == 8 && history.ceiling == 8 && !history.half_attempted,
        "external batching probed before observing its maximum batch");
    add(history, 8, 8, 8);
    auto clone = history;
    backend.gpu_pipeline = "tiny";
    require(select(clone) == 8 && !clone.half_attempted,
        "a changed GPU pipeline inherited the lifetime generation average");
    backend.gpu_pipeline = "compact";
    require(select(clone) == 4 && clone.half_attempted && !history.half_attempted,
        "ambiguous external planning did not permit one isolated half-batch trial");
    require(select(clone) == 8 && clone.half_attempted,
        "an unobserved or rejected external trial was repeated");
    require(select(history) == 4, "external batching did not try its fitting overlap candidate");
    for (unsigned i = 0; i < 4; ++i) add(history, 4, 4, 4);
    require(select(history) == 4 && history.selected == 4,
        "measured external overlap did not select the faster batch");
    add(history, 4, 1000, 1000);
    require(select(history) == 4, "one external timing outlier overturned the measured median");
    auto hysteresis = history; hysteresis.sizes[1].planning = {}; hysteresis.sizes[1].encoding = {};
    add(hysteresis, 4, 5, 5);
    auto undecided = hysteresis; undecided.selected = 8;
    require(select(hysteresis) == 4 && select(undecided) == 8,
        "external batch selection lost its improvement margin or incumbent hysteresis");
    hysteresis.sizes[1].planning = {}; hysteresis.sizes[1].encoding = {};
    add(hysteresis, 4, 12, 12);
    require(select(hysteresis) == 8, "slower measured external half batches were retained");
    auto serial = history; serial.sizes[0].planning = {}; serial.sizes[0].encoding = {};
    serial.sizes[1].planning = {}; serial.sizes[1].encoding = {}; serial.half_attempted = false;
    add(serial, 8, 64, 1);
    require(select(serial) == 8 && !serial.half_attempted,
        "serial external scan overhead was treated as free codec throughput");

    auto guarded = history; guarded.half_attempted = false;
    guarded.sizes[1].planning = {}; guarded.sizes[1].encoding = {};
    resources.readers = 8;
    require(select(guarded) == 8 && !guarded.half_attempted,
        "half batching crossed the external retained-reader limit");
    resources.readers = 64;
    auto const original = resources;
    resources.members = resources.packets = 64; resources.source_bytes = 1;
    require(select(guarded, 128) == 8 && !guarded.half_attempted,
        "half batching reduced the descriptor-limited final packing window");
    resources = original;
    auto refill = guarded; refill.sizes[0].encoding = {};
    auto buffered = refill;
    auto slow_write = sample(8); slow_write.write_ns = slow_write.elapsed_ns; slow_write.write_calls = 1;
    buffered.sizes[0].encoding.add(slow_write);
    require(select(buffered) == 4 && buffered.half_attempted,
        "buffered write waits were charged as unmeasured reader refill latency");
    auto larger_payload = buffered;
    auto expanded = sample(4); expanded.codec_bytes = 128 * mib;
    larger_payload.add(4, sample(4), expanded);
    require(select(larger_payload) == 8,
        "smaller batches ignored their observed additional final packing input");
    auto slow_read = sample(8); slow_read.read_ns = slow_read.elapsed_ns;
    slow_read.read_bytes = 8 * mib; slow_read.read_calls = 1;
    refill.sizes[0].encoding.add(slow_read);
    require(select(refill) == 8 && !refill.half_attempted,
        "extra external packet reads and reader refills were omitted");
    auto const budget = producer.budget;
    producer.budget = sum(sum(producer.fixed, producer.next_peak(8)), product(6, storage));
    require(select(guarded) == 8 && !guarded.half_attempted,
        "external overlap admitted two batches without their complete member headroom");
    producer.budget = budget;
    require(select(guarded, 64, storage) == 8 && !guarded.half_attempted,
        "external overlap ignored another destination's retained member");
    args.batch = 2;
    require(select(guarded) == 2 && !guarded.half_attempted,
        "an explicit upper bound already fitting two batches was needlessly halved");
    args.batch = 8;
    require(select(guarded, uint16_t(resources.members + 3)) == 3,
        "external batching split or exceeded the final partial batch");
    for (auto const& mode : {"cpu", "idle", "fixture"})
    {
        backend.mode = mode;
        require(select(guarded) == 8 && !guarded.half_attempted,
            "external batching assumed an available GPU for another backend");
    }
    backend.mode = "gpu"; backend.generation_overlap = false;
    require(select(guarded) == 8 && !guarded.half_attempted,
        "external batching ignored effective overlap off");
    backend.generation_overlap = true; args.generation_overlap = false;
    require(select(guarded) == 8, "external batching ignored explicit overlap off");
    args.generation_overlap = true; args.member_storage = "raw";
    require(select(guarded) == 8, "external batching changed raw borrowed-output admission");

    // A short group cannot train its own smaller-batch trial after its first
    // full append. Compatible successor history must reach the next group's
    // first selection, without changing the cold group's large-batch policy.
    args.member_storage = "compact"; args.batch = 9;
    backend.generated_members = 9; backend.generation_ns = 18000000000ull;
    backend.gpu_pipeline = "plain";
    backend.record_generation(requested, backend.generated_members, backend.generation_ns);
    require(producer.member_ns(9, 16) == 2000000000ull, "a new GPU tier blended older generation measurements");
    producer.budget = sum(sum(producer.fixed, producer.next_peak(0)), product(8, storage));
    resources = {}; resources.packet_bytes = 8; resources.readers = 64;
    ExternalBatchHistory successor;
    auto next = [&](ExternalBatchHistory& observations)
    { return external_batch_size(observations, resources, producer, cfg, 16, 9, 0, 0); };
    require(next(successor) == 9 && !successor.half_attempted,
        "cold short successor selected a smaller batch without completed evidence");
    add(successor, 9, 9, 9);
    successor.source_members = 9; successor.source_bytes = 9 * (mib / 16);
    resources.members = 9; resources.runs = resources.packets = 1;
    resources.bytes = 9 * mib; resources.source_bytes = successor.source_bytes;
    require(next(successor) == 7 && !successor.half_attempted && successor.ceiling == 9,
        "short successor lost its large baseline while draining its final partial batch");
    resources = {}; resources.packet_bytes = 8; resources.readers = 64;
    auto missing_shape = successor; missing_shape.source_members = 0; missing_shape.source_bytes = 0;
    require(next(missing_shape) == 9 && !missing_shape.half_attempted,
        "fresh successor invented a source shape for its packing forecast");
    require(next(successor) == 4 && successor.half_attempted,
        "compatible short successor could not try overlap at its first append");
    require(next(successor) == 9,
        "fresh successor repeated an interrupted trial without a completed smaller append");
    add(successor, 4, 4, 4);
    require(next(successor) == 4 && successor.selected == 4,
        "completed short-successor evidence did not retain its faster batch");
    successor.sizes[1].planning = {}; successor.sizes[1].encoding = {};
    add(successor, 4, 9, 9);
    require(next(successor) == 9 && successor.selected == 9,
        "more successor overlap concealed the total cost of slower repeated appends");
    successor.prepare(8);
    require(!successor.half_attempted && !successor.source_members && !successor.source_bytes &&
        !successor.sizes[0].planning.count && !successor.sizes[1].encoding.count,
        "changed successor ceiling retained incompatible timing or shape evidence");

    backend.mode = "cpu"; backend.gpu_pipeline.clear(); backend.generation_overlap = false;
    require(!producer.member_ns(9, 16), "CPU fallback inherited GPU rates");
    producer.cpu_grant = {8, 3456 * mib};
    backend.record_generation(requested, 2, 4000, producer.cpu_grant);
    require(producer.member_ns(9, 16) == 2000, "CPU observations were not used for an identical grant");
    producer.cpu_grant.bytes = 3072 * mib;
    require(!producer.member_ns(9, 16), "a tighter replay grant used the earlier CPU estimate");
    producer.cpu_grant = {4, 3456 * mib};
    require(!producer.member_ns(9, 16), "a smaller CPU team used the original team's estimate");
    producer.cpu_grant = {8, 3456 * mib};
    require(producer.member_ns(9, 16) == 2000, "a speculative CPU grant discarded the observed rate");
}

void external_finish_grants(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    auto directory = root / "packing-grant-scratch"; fs::create_directory(directory);
    ExternalConfig external; external.scratch.push_back({directory.string(), 128 * mib}); external.segment_bytes = mib;
    cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = 512 * mib;
    auto const path = root / "packing-grant", reference = root / "packing-grant-reference";
    direct(reference, input.subspan(0, 2), cfg);
    uint64_t packing = 0;
    {
        Construction engine(path.string(), cfg, false, identity(), "external", external); engine.confirm_identity();
        require(engine.append(input.subspan(0, 2)).accepted, "packing grant fixture did not stage");
        auto const staging = engine.memory_bytes(2, true);
        require(staging >= Engine::memory_bytes(18, cfg, 2, 0, 2),
            "staging released the ordinary fallback envelope before terminal packing");
        {
            auto prepared = engine.external->prepare_input(2, fragment_bound(identity_from(identity()).params) / sizeof(uint64_t));
            require(bool(prepared), "worker grant fixture could not reserve bounded input");
            auto requested = engine.config; requested.workers = cfg.workers + 1;
            auto const workspace = engine.memory_for(requested, 2, true, false);
            auto const input_bytes = ExternalEngine::input_memory_bytes(cfg, 2);
            require(staging < workspace && workspace <= sum(staging, input_bytes),
                "worker grant fixture did not distinguish codec and live input reservations");
            bool rejected = false;
            try { engine.set_workers(requested.workers, 2, true, staging); }
            catch (std::runtime_error const&) { rejected = true; }
            require(rejected && engine.config.workers == cfg.workers && engine.member_count() == 2,
                "worker retuning consumed live input's separate workspace grant");
            engine.set_workers(requested.workers, 2, true, workspace);
            engine.set_workers(cfg.workers, 2, true, staging);
        }
        OrderedWriter writer([] {});
        auto transition = writer.submit([&] { engine.prepare_finish(); }); transition.get();
        packing = engine.memory_bytes(2, true);
        require(packing < staging && packing == engine.external->required_memory(2) && !engine.can_append() &&
            ExternalEngine::inspect(path.string()).finishing,
            "joined durable packing transition did not return its released RAM grant");
        auto requested = engine.config; requested.workers = cfg.workers + 1;
        auto const retuned = engine.memory_for(requested, 2, true, false);
        require(retuned > packing && retuned < staging, "packing worker metadata reacquired the ordinary fallback envelope");
        std::promise<void> writer_done;
        auto const active_writer = writer_done.get_future();
        require(!packing_cpu_consumer(true, {}) && packing_cpu_consumer(false, {}) &&
            packing_cpu_consumer(false, active_writer), "packing CPU demand miscounted a receiver or a local writer");
        writer_done.set_value();
        require(!packing_cpu_consumer(false, active_writer), "packing CPU demand retained a completed writer");
        auto const workspace = engine.packing_workspace(2, true, staging, requested.workers);
        require(workspace == retuned && engine.config.workers == cfg.workers &&
            engine.packing_workspace(2, true, retuned - 1, requested.workers) == packing,
            "packing did not retain the wider CPU grant within the previously admitted workspace");
        engine.set_workers(requested.workers, 2, true, workspace);
        require(engine.memory_for(engine.config, 2, true, false) <= retuned,
            "packing worker retune reacquired an unrelated ordinary envelope");
        bool rejected = false;
        try { (void)engine.finish_staging(); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected && engine.external && engine.terminal_packing && engine.memory_bytes(2, true) == retuned,
            "terminal packing reopened ordinary admission after giving up its workspace grant");
    }
    Construction resumed(path.string(), cfg, true, identity(), "external", external); resumed.confirm_identity();
    require(resumed.memory_bytes(2, true) >= packing,
        "recovered controller skipped its ordinary handoff reservation");
    resumed.prepare_finish();
    require(resumed.memory_bytes(2, true) == packing && resumed.finish().members == 2,
        "recovered terminal pack did not reacquire its explicit live phase grant");
    auto contents = [](fs::path const& path)
    { auto in = group_tools::input(path.string()); return std::vector<uint8_t>{std::istreambuf_iterator<char>(in), {}}; };
    require(contents(path) == contents(reference), "phase RAM grants changed ordinary v2 output bytes");
    resumed.release_external();
    auto source = std::make_shared<SharedConstructionHistory>();
    Construction trained((root / "packing-grant-trained").string(), cfg, false, identity(), "external", external);
    trained.attach_history(source); trained.confirm_identity();
    require(trained.append(input.subspan(0, 2)).accepted, "CPU phase observation fixture did not stage");
    trained.prepare_finish(); trained.finish();
    auto const observed = source->snapshot();
    bool const supported = thread_cpu_nanoseconds().has_value();
    require(observed.external_staging.count == 1 && observed.external_packing.count == 1 &&
        observed.external_staging.samples[0].cpu_measured == supported && observed.external_packing.samples[0].cpu_measured == supported &&
        (!supported || (observed.external_staging.samples[0].cpu_ns && observed.external_packing.samples[0].cpu_ns)) &&
        !observed.count && !observed.contributions.count && !observed.packing.count &&
        observed.execution_contributions.count && observed.execution_packing.count &&
        observed.execution_contributions.samples[0].io_attributed && observed.execution_packing.samples[0].io_attributed,
        "joined external CPU phases omitted attributed execution evidence or contaminated ordinary append history");
    finish_with_cpu_record(trained, false, false);
    require(source->snapshot().external_packing.count == observed.external_packing.count,
        "zero-work publication added a whole-pack observation");
    trained.release_external();

    // Interrupt after the first emitted chunk is durably checkpointed. Its
    // resumed suffix still reports CPU work, but cannot train a whole pack.
    auto const interrupted = root / "packing-grant-interrupted";
    auto const child = ::fork(); require(child >= 0, "packing CPU recovery fork failed");
    if (!child)
    {
        ::setenv("XCHPLOT2_GROW_FAILPOINT", "external-pack-after-checkpoint", 1);
        auto frequent = cfg; frequent.checkpoint_bytes = 1;
        Construction engine(interrupted.string(), frequent, false, identity(), "external", external);
        engine.confirm_identity(); require(engine.append(input.subspan(0, 2)).accepted, "packing CPU recovery input did not stage");
        engine.prepare_finish(); engine.finish(); std::_Exit(0);
    }
    int status = 0;
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
        "packing CPU recovery did not interrupt an emitted prefix");
    auto partial_history = std::make_shared<SharedConstructionHistory>();
    Construction partial(interrupted.string(), cfg, true, identity(), "external", external);
    partial.attach_history(partial_history); partial.confirm_identity();
    require(partial.staged_recovery && !partial.external->can_append(), "packing CPU recovery did not restore the interrupted pack phase");
    partial.prepare_finish();
    require(!partial.fresh_external_pack && finish_with_cpu_record(partial, false).members == 2 &&
        partial.external->packing_body_ns() && !partial_history->snapshot().external_packing.count &&
        !partial_history->snapshot().shapes.count && contents(interrupted) == contents(reference),
        "partial packing trained a whole-phase rate, omitted runtime work or changed ordinary v2 bytes");
    partial.release_external();
}

void external_batch_observations(fs::path const& root, Members members, Config cfg)
{
    using namespace grow_controller_test;
    auto directory = root / "external-batch-scratch"; fs::create_directory(directory);
    ExternalConfig external; external.scratch.push_back({directory.string(), 128 * mib});
    external.segment_bytes = mib; external.packing_inputs = 8;
    cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = 512 * mib;
    auto source = std::make_shared<SharedConstructionHistory>();
    source->successor_batches.prepare(4); source->successor_batches.half_attempted = true;
    source->successor_batch_workers = 2;
    Construction engine((root / "external-batch-observations").string(), cfg, false, identity(), "external", external);
    engine.attach_history(source); engine.external_batches.prepare(2); engine.confirm_identity();
    auto const before = engine.external->stats();
    require(engine.append(members.subspan(0, 2)).accepted, "external observation contribution did not fit");
    require(!engine.external_batches.sizes[0].planning.count,
        "external worker published observations before its consumer joined");
    engine.observe_external(2, before);
    auto const shape = engine.external->batch_resources();
    require(shape.members == 2 && shape.runs == 1 && shape.packets == 1 && shape.bytes &&
        shape.source_bytes && shape.packet_bytes == 8 && shape.readers == 8,
        "external batch resource snapshot omitted its live packing state");
    require(engine.external_batches.sizes[0].planning.count == 1 &&
        engine.external_batches.sizes[0].encoding.count == 1 && !source->snapshot().count &&
        !source->snapshot().contributions.count, "external timings contaminated same-file construction history");
    require(source->successor_batch_workers == 2 && source->successor_batches.ceiling == 4 &&
        source->successor_batches.half_attempted && !source->successor_batches.sizes[0].planning.count,
        "foreground external observations overwrote a successor's different worker context");
    engine.shape_recorded = true;
    auto grant = cfg; grant.workers = cfg.workers + 1;
    engine.set_workers(grant.workers, 2, false, engine.memory_for(grant, 2, false, false));
    require(!engine.external_batches.ceiling && !engine.shape_recorded && !engine.shared_history,
        "worker retune retained incompatible external batch timings or shape context");
    engine.finish_staging();
    require(!engine.external && !engine.external_batches.ceiling && !engine.external_batches.sizes[0].planning.count &&
        !source->snapshot().count && !source->snapshot().contributions.count,
        "external timing evidence survived ordinary handoff");
    auto const target_writes = engine.destination_writes();
    require(target_writes.written_bytes && target_writes.written_bytes < engine.stats().written_bytes && target_writes.sync_ns,
        "external handoff lost published writes or charged scratch to the destination");

    auto const requested = identity_from(identity());
    Fixtures fixture{requested, {}, 0};
    for (uint16_t index = 0; index < 4; ++index)
    {
        auto const path = root / ("external-prefetch-member-" + std::to_string(index));
        PlotData data; data.t3_proof_fragments.assign(members[index].raw().begin(), members[index].raw().end());
        fixture.bytes = sum(fixture.bytes, PlotFile::writeData(path.string(), data, requested.params, index, requested.memo));
        fixture.paths.push_back(path);
    }
    Arguments args; args.max_ram = 512 * mib; args.batch = 3; args.max_members = 4;
    args.workers = 2; args.window = args.checkpoint_bytes = 65536;
    args.window_set = args.checkpoint_set = true;
    args.construction = "external"; args.member_storage = "compact";
    args.temporary.push_back(directory);
    auto const reference = root / "external-prefetch-reference";
    direct(reference, members.subspan(0, 4), cfg);
    for (uint16_t cap : {2, 3})
    {
        auto backend = std::make_unique<Backend>(); backend->mode = "fixture"; backend->generation_overlap = true;
        Producer producer{requested, &fixture, *backend, args, args.max_ram, mib, mib};
        GroupPrefetch prefetched;
        require(prefetch_group(prefetched, producer, requested, 0, cap, 0, "test external prefetch ", [] { return false; }, 1) == cap,
            "external prefetch fixture did not fill its admitted batch");
        prefetched.metadata_bytes = sum(product(cap, 2 * sizeof(Member)), batch_hash_bytes(args, cap));
        auto const path = root / ("external-prefetch-handoff-" + std::to_string(cap));
        auto const result = run_group(args, path, &fixture, requested, 4, cfg.capacity_bytes, 0, backend,
            nullptr, {}, {}, &prefetched);
        require(result.members == 4 && result.generated_members == 4 - cap && backend->generated_members == 4 &&
            result.batches == 2 && result.max_batch_members == 3 && result.peak_modeled_bytes <= args.max_ram &&
            prefetched.members.empty() && contents(path) == contents(reference),
            "external short-first handoff regenerated members, exceeded RAM admission or changed canonical bytes");
    }
}

void bounded_saved_reads(fs::path const& root)
{
    using namespace grow_controller_test;
    auto reject = [](auto operation, char const* message)
    {
        bool rejected = false;
        try { operation(); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, message);
    };
    auto const sample = root / "bounded-read";
    for (auto const& text : {std::string{}, std::string("checkpoint bytes")})
    {
        stream_state::atomic_save(sample, text);
        require(stream_state::read_exact(sample, text.size()) == text, "bounded saved-state read changed its bytes");
    }
    reject([&] { (void)stream_state::read_exact(sample, 32); }, "bounded saved-state read accepted truncation");
    reject([&] { (void)stream_state::read_exact(sample, 6); }, "bounded saved-state read accepted growth");
#ifdef GROW_TEST_WRAP_PWRITE
    stream_state::atomic_save(sample, std::string(32, 'x'));
    size_t requested = 0;
    construction_read_observer = [&](int, size_t count, off_t)
    {
        requested += count;
        if (requested == 32) std::ofstream(sample, std::ios::binary | std::ios::app).put('x');
    };
    reject([&] { (void)stream_state::read_exact(sample, 32); }, "bounded saved-state read followed an appender");
    construction_read_observer = {};
    require(requested == 33, "saved-state growth escaped the admitted prefix and one-byte probe");
#endif

    auto const work = root / "bounded-stream-state"; fs::create_directory(work);
    stream_state::State state; state.config = {1, 2, 4096, 4096, false, false}; state.raw.resize(1);
    stream_state::save_state(work, state, "bounded-state-fixture", "bounded-state-fixture");
    auto const checkpoint = work / "checkpoint";
    auto const bytes = contents(checkpoint);
    std::string const saved(bytes.begin(), bytes.end());
    auto const restored = stream_state::load_state(work, state.config, "bounded-state-fixture", 1, mib, 1);
    require(restored.config == state.config && restored.raw.size() == state.raw.size(),
        "bounded stream checkpoint read changed recovery state");
    auto replace = [&](std::string const& text) { stream_state::atomic_save(checkpoint, text); };
    replace(saved.substr(0, saved.size() - 1));
    reject([&] { (void)stream_state::load_state(work, state.config, "bounded-state-fixture", 1, mib, 1); },
        "stream checkpoint accepted truncated bytes");
    replace(saved + "extra");
    reject([&] { (void)stream_state::load_state(work, state.config, "bounded-state-fixture", 1, mib, 1); },
        "stream checkpoint accepted trailing bytes");
    replace(std::string(512, 'a') + '\n' + saved.substr(65));
    reject([&] { (void)stream_state::load_state(work, state.config, "bounded-state-fixture", 1, mib, 1); },
        "stream checkpoint accepted an oversized checksum line");
    replace(saved);
    reject([&] { (void)stream_state::load_state(work, state.config, "bounded-state-fixture", 1, 8, 1); },
        "stream checkpoint ignored its read budget");
}

FarmingState farming_format_fixture(unsigned version)
{
    FarmingState state; state.version = version;
    state.fingerprint = std::string(64, '0'); state.job_id = std::string(64, 'a');
    state.seed = std::string(64, 'b'); state.farmer = std::string(96, 'c'); state.pool = std::string(64, 'd');
    state.seed_owner = "owner"; state.fixed_extent = true;
    state.capacity = 256; state.headroom = 32; state.max_groups = 8; state.max_total_members = 16;
    state.manifest_reserved_bytes = 4096;
    if (version >= 4) state.capacity_fill = true;
    if (version == 4) state.profile_json = "{}";
    auto& c = state.config;
    c.k = 18; c.strength = 2; c.filter_bits = 9; c.future_filter_bits = 8;
    c.reader = FarmingReader::cached; c.objective = FarmingObjective::latency;
    c.harvester_cores = 3; c.lookup_workers = 4; c.index_cache_bytes = 1024; c.memory_bytes = 8192;
    c.deadline_seconds = 8; c.challenge_seconds = 16; c.group_members_override = c.collection_slots_override = 2;
    c.collection_override = 1; c.collection_order = FarmingCollectionOrder::fixed; c.chain_seconds_per_member = 0.125L;
    c.index_seconds_per_entry = 0.25L; c.compressed_index_bytes_per_entry = 8; c.lookup_memory_per_member = 64;
    c.cpu_work_weight = 2; c.io_work_weight = 3; c.max_eligible_families_per_resource = 4;
    auto& e = state.estimate;
    e.feasible = true; e.index_bytes = 5; e.reader_memory_bytes = 6; e.planning_memory_bytes = 7;
    e.candidates_evaluated = 8; e.cpu_utilization = 0.5L; e.worker_utilization = 0.25L;
    e.reason = "fixture"; e.response_bound_seconds = 1; e.dynamic_work_seconds_per_sp = 2;
    e.cpu_work_seconds_per_sp = 3; e.io_work_seconds_per_sp = 4; e.max_eligible_families_per_resource = 1;
    for (size_t lane = 0; lane < 2; ++lane)
    {
        FarmingDirectory d; d.directory = lane ? "/b" : "/a"; d.filesystem = "fs";
        d.capacity_bytes = lane ? 96 : 128; d.resource = lane;
        d.directory_identity = lane ? "identity-b" : "identity-a";
        d.identity_resources = 2; d.identity_resource = lane;
        auto& p = d.layout;
        p.total_members = 3; p.files = 2; p.families = 1; p.group_bytes = 4096;
        p.group_members = p.collection_slots = 2; p.collection_bits = 8; p.collection_base = 1; p.fixed_members = true;
        auto& s = d.storage;
        s.resource = lane; s.known_device = true; s.read_bytes_per_second = 128;
        s.read_latency_seconds = 0.5L; s.read_concurrency = 1; s.capacity_bytes = d.capacity_bytes;
        s.max_file_bytes = lane ? 48 : 64; s.max_total_members = 16; s.max_groups = 8;
        if (version >= 4) { d.extents = {2, 1}; d.sealed_files = 1; }
        state.estimate.destinations.push_back(p); state.directories.push_back(std::move(d));
    }
    return state;
}
void replot_save_diagnostics(fs::path const& root)
{
    using namespace grow_controller_test; using namespace farm;
    auto const directory = root / "replot-save-diagnostics"; fs::create_directory(directory);
    auto const source = directory / "source.plot";
    { std::ofstream out(source); out << "protected synthetic source bytes"; }
    Arguments args; args.max_ram = 2 * 1024 * mib; args.workers = args.batch = 1;
    args.construction = "incremental"; args.backend = "cpu"; args.destination_temp = "off";
    args.window = 65536; args.json = true; args.compute_mode = "off";
    ReplotInputs inputs; auto& review = inputs.review;
    review.farm = farming_format_fixture(6); auto& state = review.farm;
    state.capacity_fill = false;
    state.seed.assign(64, '0'); state.seed_owner.clear(); state.farmer.assign(96, '0'); state.pool.assign(64, '0');
    state.config = FarmingConfig{}; state.config.k = 18; state.config.strength = 2;
    state.config.group_members_override = state.config.collection_slots_override = 1;
    state.capacity = 4 * 1024 * mib; state.headroom = 0; state.max_groups = state.max_total_members = 1;
    state.directories.resize(1); auto& destination = state.directories.front();
    auto const device = storage_device(directory); auto const host = profile_detail::host_name(); auto const disk = replot_storage_id(device);
    destination.directory = file_io::path_text(directory); destination.directory_identity = farming_directory_identity(directory);
    destination.filesystem = device.filesystem; destination.capacity_bytes = state.capacity;
    destination.resource = destination.identity_resource = 0; destination.identity_resources = 1;
    destination.extents.clear(); destination.sealed_files = 0;
    destination.storage = farming_destination_profile(device); destination.storage.capacity_bytes = state.capacity;
    destination.storage.max_groups = destination.storage.max_total_members = 1; destination.storage.resource = 0;
    state.estimate = farming_plan(state.config, {destination.storage}); require(state.estimate.feasible, "save diagnostic native fixture is infeasible");
    destination.layout = state.estimate.destinations.front();
    std::array<fs::path, 1> roots{directory}; inputs.inventory = scan_farm_inventory(roots, replot_inventory_limits(args));
    inputs.inventory.plots.front().workload_id = "old";
    auto& profile = inputs.resources; profile.source = profile.producer = "declared-save-diagnostic-fixture";
    Resource cpu; cpu.id = "cpu"; cpu.host = host; cpu.kind = ResourceKind::cpu; cpu.capacity = 64; cpu.capacity_known = true;
    Resource ram = cpu; ram.id = "ram"; ram.kind = ResourceKind::host_memory; ram.capacity = 64 * 1024 * mib;
    Resource storage = cpu; storage.id = disk; storage.kind = ResourceKind::storage; storage.capacity = 1; storage.conditional_shared = true;
    if (device.drives.empty()) storage.aliases = {"storage:unknown:" + host};
    else for (auto const& drive : device.drives) storage.aliases.push_back("drive:" + drive);
    profile.resources = {cpu, ram, storage};
    Workload old; old.id = "old"; old.plot_count = 1; old.cost = CostKind::serialized; old.bounded = old.scope_complete = true;
    old.format = old.decoder = old.decoder_version = old.backend = old.pool_difficulty = old.source = "declared";
    old.quality_burst = old.proof_burst = old.future_quality_burst = old.future_proof_burst = 1;
    old.period_us = old.deadline_us = 100000000;
    Use use; use.resource = "cpu"; use.required_units = use.quality_us = use.proof_us = 1; old.uses = {use}; profile.workloads = {old};
    auto service = [&](std::string resource)
    { Demand d; d.resource = std::move(resource); d.required_units = 2; d.work_us = 1000; d.period_us = d.deadline_us = 100000000; d.bounded = true; return d; };
    auto memory = [](uint64_t bytes) { Demand d; d.resource = "ram"; d.transient_units = bytes; d.bounded = true; return d; };
    auto& native = profile.native;
    native.bounded = native.scope_complete = native.covers_future_filter = native.phase_totals_include_controller = true;
    native.host = host; native.k = 18; native.strength = 2; native.reader = "stateless"; native.backend = "cpu"; native.engine = "incremental";
    native.max_ram_bytes = args.max_ram; native.max_cpu_threads = 2; native.max_batch_members = native.max_group_members = 1;
    native.max_construction_us = native.max_verification_us = 100000000; native.verification_cpu_threads = 1;
    native.output_resources = native.source_resources = {disk};
    auto io = service(disk); io.required_units = 1;
    native.construction = native.verification = native.supervision = {service("cpu"), memory(8 * 1024 * mib), io};
    NativeCohort cohort; cohort.max_members = 1; cohort.new_farming = cohort.proof_reserve = {service("cpu"), memory(mib), io}; native.cohorts = {cohort};
    review.memory_limit_bytes = args.max_ram; review.sources = {0};
    auto const bound = canonical_bound(farming_bound_identity(state.config), 1);
    file_io::Space space{}; require(!file_io::space_path(directory, &space), "cannot inspect save diagnostic allocation unit");
    auto const unit = std::max({uint64_t(space.f_bsize), uint64_t(space.f_frsize), uint64_t(file_io::page_size())});
    review.batches = {{0, 0, 0, 1, bound, args.max_ram, product(unit, 5), unit}};
    review.space = {{64 * 1024 * mib, 0, bound, args.max_ram, replot_metadata_allowance(state, unit)}};
    review.inventory_json = farm_inventory_text(inputs.inventory, replot_inventory_limits(args));
    std::ostringstream resources; write_profile_json(resources, profile); review.resources_json = resources.str();
    replot_input_memory(inputs, args);
    auto const initial = assess_replot_review(args, inputs);
    require(initial.feasible, initial.reasons.empty() ? "save diagnostic review did not initially fit" : initial.reasons.front().c_str());
    auto render = [&](ReplotInputs value)
    {
        std::ostringstream output; auto* previous = std::cout.rdbuf(output.rdbuf()); int code = 0;
        try { code = print_replot_review(args, std::move(value), false); }
        catch (...) { std::cout.rdbuf(previous); throw; }
        std::cout.rdbuf(previous); return std::pair{code, profile_detail::JsonReader(output.str()).read()};
    };
    {
        auto structural = inputs; structural.review.verification = ReplotVerification{};
        structural.resources.native.verification.clear(); structural.resources.native.max_verification_us = 0;
        structural.resources.native.verification_cpu_threads = 0;
        std::ostringstream resource_text; write_profile_json(resource_text, structural.resources);
        structural.review.resources_json = resource_text.str();
        // Mapping previews use the reviewed resource grant before execution
        // samples live RAM, which can be in use by other plotting jobs.
        auto const bounded = replot_request(args, structural, ReplotAdmission::preview);
        require(bool(replot_mapping_capacity(structural.resources, structural.inventory, structural.review, bounded)) &&
            assess_replot_review(args, structural).feasible, "structural mapping required a migration proof grant");
        structural.review.verification = ReplotVerification{ReplotVerificationMode::sampled, 0, 2};
        require(bool(replot_mapping_capacity(structural.resources, structural.inventory, structural.review, bounded)),
            "unsampled mapping required another group's proof grant");
        for (auto policy : {ReplotVerification{ReplotVerificationMode::strict}, ReplotVerification{ReplotVerificationMode::sampled, 1, 0}})
        {
            auto selected = structural; selected.review.verification = policy;
            bool rejected = false;
            try { (void)replot_mapping_capacity(selected.resources, selected.inventory, selected.review, bounded); }
            catch (std::runtime_error const&) { rejected = true; }
            require(rejected, "selected proof binding escaped mapper initialization's refusal boundary");
            args.save_plan = directory / "missing-proof-grant.plan";
            auto const refused = render(selected);
            require(refused.first == 2 && !inventory_detail::boolean(refused.second, "feasible") &&
                !inventory_detail::required_field(refused.second, "infeasibility_reasons").items.empty() && !fs::exists(args.save_plan),
                "missing selected proof grant lost structured infeasibility or wrote a refused plan");
        }
        args.save_plan.clear();
    }
    args.save_plan = directory / "refused.plan";
    auto constrained = inputs;
    constrained.review.space[0].free_bytes = sum(constrained.review.space[0].metadata_allowance_bytes,
        sum(bound, sum(args.max_ram, sum(product(unit, 5), unit))));
    require(assess_replot_review(args, constrained).feasible, "metadata-reserve refusal fixture was already infeasible");
    auto const refused = render(constrained);
    auto const& reasons = inventory_detail::required_field(refused.second, "infeasibility_reasons");
    require(refused.first == 2 && !profile_detail::boolean(inventory_detail::required_field(refused.second, "feasible")) &&
        !reasons.items.empty() && inventory_detail::string(refused.second, "saved_plan").empty() && !fs::exists(args.save_plan),
        "metadata reservation failure lost structured reasons or wrote an infeasible review");
    require(std::any_of(reasons.items.begin(), reasons.items.end(), [](auto const& reason)
        { return profile_detail::text(reason) == "saved migration review would consume required prefix space"; }),
        "metadata-reserve reassessment dropped its specific refusal cause");
    args.save_plan = directory / "saved.plan";
    auto expected = inputs.review; expected.space[0].free_bytes -= sum(replot_review_text(expected).size(), 65536 + 65);
    auto expected_body = replot_review_text(expected); expected_body += stream_state::digest(expected_body) + '\n';
    auto const accepted = render(inputs); auto const actual = contents(args.save_plan);
    require(accepted.first == 0 && std::string(actual.begin(), actual.end()) == expected_body &&
        inventory_detail::string(accepted.second, "saved_plan") == file_io::path_text(args.save_plan),
        "feasible review changed its compatible saved bytes or reported path");
    auto const source_bytes = contents(source);
    require(std::string(source_bytes.begin(), source_bytes.end()) == "protected synthetic source bytes" &&
        !fs::exists(directory / ".xchplot2"), "save diagnostic rendering changed the source or published a private journal");
}

void replot_journal_protocol(fs::path const& root)
{
    using grow_controller_test::mib;
    ReplotJournal journal; journal.review_digest = std::string(64, 'a');
    journal.farm = farming_format_fixture(6); journal.farm.capacity_fill = false;
    for (auto& directory : journal.farm.directories) { directory.extents.clear(); directory.sealed_files = 0; }
    journal.retirements.resize(2);
    ReplotReview review; review.inventory_json = "{}"; review.resources_json = "{}";
    review.memory_limit_bytes = 16 * grow_controller_test::mib;
    review.farm = parse_farming_state(farming_state_text(journal.farm, true), 16 * mib);
    review.sources = {0, 1}; review.space.resize(review.farm.directories.size());
    uint64_t source = 0;
    for (size_t lane = 0; lane < review.farm.directories.size(); ++lane)
        for (uint64_t ordinal = 0; ordinal < review.farm.directories[lane].layout.files; ++ordinal)
        {
            uint64_t const count = source < review.sources.size() ? 1 : 0;
            review.batches.push_back({lane, ordinal, source, count, 4096, 8192, 16384, 4096}); source += count;
        }
    for (auto& space : review.space) space.metadata_allowance_bytes = 65536;
    auto const review_body = replot_review_text(review);
    require(replot_review_text(parse_replot_review(review_body, 16 * mib)) == review_body,
        "replot review changed canonical bytes");
    {
        auto wide = review; wide.memory_limit_bytes = 128 * mib;
        auto directory = wide.farm.directories.front();
        wide.farm.directories.clear(); wide.sources.clear(); wide.batches.clear(); wide.space.clear();
        directory.layout.files = directory.layout.total_members = directory.layout.group_members = 1;
        directory.layout.resource_lanes = directory.identity_resources = 1025;
        for (size_t lane = 0; lane < directory.layout.resource_lanes; ++lane)
        {
            directory.directory = "/drive-" + std::to_string(lane);
            directory.directory_identity = "native-" + std::to_string(lane);
            directory.identity_resource = directory.layout.resource_rank = lane;
            directory.layout.families = directory.layout.family(0) + 1;
            wide.farm.directories.push_back(directory);
            wide.sources.push_back(lane);
            wide.batches.push_back({lane, 0, lane, 1, 4096, 8192, 16384, 4096});
            wide.space.push_back(review.space.front());
        }
        auto const body = replot_review_text(wide);
        auto const saved = parse_replot_review(body, wide.memory_limit_bytes);
        require(saved.farm.directories.back().layout == wide.farm.directories.back().layout &&
            saved.batches.back().lane == wide.batches.back().lane && saved.sources == wide.sources && replot_review_text(saved) == body,
            "wide migration review lost its final assignment during recovery");
    }
    auto roundtrip = [&](ReplotJournal const& value)
    {
        auto const body = replot_journal_text(value);
        require(replot_journal_text(parse_replot_journal(body, 16 * mib)) == body, "replot journal changed canonical bytes");
    };
    roundtrip(journal);
    {
        auto late = journal; auto& layout = late.farm.directories.front().layout;
        layout.files = layout.total_members = farming_detail::maximum_files + 1;
        layout.group_members = 1; layout.families = layout.family(layout.files - 1) + 1;
        late.phase = ReplotPhase::replacing; late.batch = layout.files; late.retired_prefix = late.batch;
        late.receipt_digest = std::string(64, 'f');
        roundtrip(late);
    }
    auto advance = [&](auto change)
    {
        auto next = journal; ++next.revision; next.parent_digest = stream_state::digest(replot_journal_text(journal)); change(next);
        validate_replot_journal(next); require(valid_replot_revision(journal, next), "legal replot revision rejected");
        roundtrip(next); journal = std::move(next);
    };
    advance([](auto& value) { value.phase = ReplotPhase::replacing; });
    auto early_retirement = journal; ++early_retirement.revision;
    early_retirement.parent_digest = stream_state::digest(replot_journal_text(journal));
    early_retirement.retirements[0].state = ReplotRetirement::claim_intent;
    require(!valid_replot_revision(journal, early_retirement), "replot retirement lacked replacement or explicit predelete state");
    advance([](auto& value) { value.retirements[0] = {ReplotRetirement::claim_intent, true}; });
    advance([](auto& value) { value.retirements[0].state = ReplotRetirement::claimed; });
    advance([](auto& value) { value.retirements[0].state = ReplotRetirement::retired; });
    advance([](auto& value) { value.verified_stage = stream_state::Stamp{1, 2, 4096, 3, 4, 5, 6}; });
    advance([](auto& value) { value.published = value.verified_stage; });
    advance([](auto& value) { value.ready = value.published; });
    advance([](auto& value) { value.retirements[1].state = ReplotRetirement::claim_intent; });
    advance([](auto& value) { value.retirements[1].state = ReplotRetirement::claimed; });
    advance([](auto& value) { value.retirements[1].state = ReplotRetirement::retired; });
    ReplotReceipt receipt{journal.review_digest, {}, 0, 0, 2, *journal.ready};
    auto const body = replot_receipt_text(receipt);
    require(replot_receipt_text(parse_replot_receipt(body)) == body, "replot receipt changed canonical bytes");
    advance([&](auto& value)
    {
        ++value.batch; value.retired_prefix += value.retirements.size(); value.retirements.clear(); value.verified_stage.reset(); value.published.reset(); value.ready.reset();
        value.receipt_digest = stream_state::digest(body);
    });
    auto invalid = journal; ++invalid.revision; invalid.parent_digest = stream_state::digest(replot_journal_text(journal));
    invalid.farm.seed = std::string(64, 'e');
    require(!valid_replot_revision(journal, invalid), "replot revision changed plot identities");
    invalid = journal; ++invalid.revision; invalid.parent_digest = stream_state::digest(replot_journal_text(journal));
    invalid.retired_prefix = 0;
    require(!valid_replot_revision(journal, invalid), "replot revision forgot outstanding retirement progress");
    auto reject = [](auto operation, char const* message)
    { bool failed = false; try { operation(); } catch (std::runtime_error const&) { failed = true; } require(failed, message); };
    auto directory_review = review;
    directory_review.verification = ReplotVerification{}; directory_review.directory_confirmation = true;
    auto const directory_body = replot_review_text(directory_review);
    auto const restored = parse_replot_review(directory_body, 16 * mib);
    require(restored.directory_confirmation && replot_review_text(restored) == directory_body &&
        !parse_replot_review(review_body, 16 * mib).directory_confirmation,
        "directory farming confirmation changed during review recovery or changed legacy policy");
    ReplotJob job; job.review = directory_body; job.profile = "{}";
    job.bindings = {stream_state::digest(directory_body), review.farm.job_id, "test-host", "test-user", "chia", {}, {}, {}, {}};
    job.seed = std::string(64, 'a'); job.farmer = std::string(96, 'b'); job.pool = std::string(64, 'c');
    auto const job_body = replot_job_text(job);
    require(replot_job_text(parse_replot_job(job_body, 16 * mib)) == job_body,
        "private migration preparation lost its immutable policy, local bindings or keys");
    reject([&] { (void)parse_replot_job(job_body, 64); }, "private migration preparation ignored its parser budget");
    reject([&] { (void)parse_replot_job(job_body + "extra", 16 * mib); }, "private migration preparation accepted trailing data");
    job.review += ' ';
    reject([&] { (void)replot_job_text(job); }, "private migration preparation accepted a different review");
    reject([&] { (void)parse_replot_journal(replot_journal_text(journal), 64); }, "replot journal ignored parser budget");
    reject([&] { (void)parse_replot_receipt(body + "extra"); }, "replot receipt accepted trailing data");
    auto wide_batch = journal; wide_batch.retirements.resize(1025); roundtrip(wide_batch);
    reject([&] { (void)parse_replot_journal(replot_journal_text(wide_batch), 256 * 1024); },
        "wide active retirement journal escaped its parser memory grant");
    invalid = journal; invalid.phase = ReplotPhase::complete;
    reject([&] { (void)replot_journal_text(invalid); }, "replot handoff skipped unfinished replacements");
    for (auto const* point : {"replot-journal-all-staged", "replot-journal-one-published"})
    {
        auto const base = root / point; fs::create_directory(base);
        std::vector<fs::path> directories{base / "a", base / "b"};
        for (auto const& path : directories) fs::create_directory(path);
        ReplotJournal initial; initial.review_digest = std::string(64, 'b'); initial.farm = journal.farm; initial.retirements.resize(1);
        initial.farm.directories.resize(directories.size(), initial.farm.directories.front());
        for (size_t lane = 0; lane < directories.size(); ++lane)
        {
            initial.farm.directories[lane].directory = file_io::path_text(directories[lane]);
            initial.farm.directories[lane].directory_identity = farming_directory_identity(directories[lane]);
        }
        ReplotReview scope; scope.farm = initial.farm;
        auto replicas = load_replot_journals(scope, initial.review_digest, 16 * mib);
        require(!replicas.present, "fresh replot journal unexpectedly exists");
        unsigned passes = 0;
        std::vector<size_t> checked;
        publish_replot_journals(replicas, initial, 16 * mib, [&] { ++passes; },
            [&](size_t lane) { checked.push_back(lane); });
        require(passes == 3 && checked == std::vector<size_t>{0, 1},
            "migration journal must fence each destination once between farm checks");
        auto next = initial; ++next.revision; next.parent_digest = replicas.digest; next.phase = ReplotPhase::replacing;
        auto const child = ::fork(); require(child >= 0, "cannot fork replot journal recovery test");
        if (!child)
        {
            ::setenv("XCHPLOT2_GROW_FAILPOINT", point, 1);
            publish_replot_journals(replicas, next, 16 * mib, [] {}, [](size_t) {}); std::_Exit(1);
        }
        int status = 0;
        require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "replot journal did not stop at its durability boundary");
        auto recovered = load_replot_journals(scope, initial.review_digest, 16 * mib);
        require(recovered.state.revision == next.revision && recovered.digest == stream_state::digest(replot_journal_text(next)),
            "replot journal selected an older interrupted revision");
        passes = 0; checked.clear();
        publish_replot_journals(recovered, recovered.state, 16 * mib, [&] { ++passes; },
            [&](size_t lane) { checked.push_back(lane); });
        if (std::string_view(point) == "replot-journal-one-published")
            require(passes == 2 && checked.empty(), "a single remaining replica repeated farm validation");
        else require(passes == 3 && checked == std::vector<size_t>{0, 1}, "staged replicas skipped a publication check");
        for (auto const& replica : recovered.replicas)
            require(replica.digest == recovered.digest && replica.published && !replica.pending,
                "replot journal recovery did not finish every replica");
        reject([&] { (void)load_replot_journals(scope, std::string(64, 'c'), 16 * mib); },
            "replot journal accepted another review's authority");
    }
}

void replot_destination_coverage(grow_controller_test::Arguments const& args, group_grow::farm::FarmInventory const& inventory,
    fs::path const& destination, std::span<group_grow::farm::ReplotMetadataFile const> metadata,
    group_grow::farm::FarmInventory* record_metadata = nullptr)
{
    group_grow::farm::ReplotDestinationCoverage coverage(grow_controller_test::replot_inventory_limits(args), inventory, metadata);
    coverage.check(destination, record_metadata);
    coverage.check_metadata();
}

void replot_legacy_destination_metadata(fs::path const& root)
{
    using namespace grow_controller_test; using namespace group_grow::farm;
    Arguments args; args.max_ram = 512 * mib;
    auto write = [](fs::path const& path, char const* text)
    { std::ofstream out(path, std::ios::binary | std::ios::trunc); out << text; require(bool(out), "cannot write destination metadata fixture"); };
    auto legacy = [](FarmInventory value)
    {
        value.version = 1; for (auto& root : value.roots) root.durable = {};
        for (auto& plot : value.plots) plot.identity.durable = {}; return value;
    };
    auto find = [](FarmInventory const& inventory, std::string const& name) -> InventoryPlot const&
    {
        auto const at = std::find_if(inventory.plots.begin(), inventory.plots.end(), [&](auto const& plot) { return plot.relative_path == name; });
        require(at != inventory.plots.end(), "destination metadata fixture row disappeared"); return *at;
    };
    auto roundtrip = [](FarmInventory const& inventory)
    { auto const bytes = farm_inventory_text(inventory); require(farm_inventory_text(parse_farm_inventory(bytes)) == bytes, "destination metadata produced an invalid inventory schema or changed canonical bytes"); };
    for (bool replacement : {false, true})
    {
        auto const destination = root / (replacement ? "legacy-metadata-replace" : "legacy-metadata-insert"); fs::create_directory(destination);
        auto const metadata = destination / "a-explicit-input", retained = destination / "z-retained-source";
        write(retained, "unchanged legacy source bytes"); if (replacement) write(metadata, "previous typed input bytes");
        std::array<fs::path, 1> roots{destination}; auto inventory = legacy(scan_farm_inventory(roots));
        auto const original_root = inventory.roots[0]; auto const original = find(inventory, "z-retained-source");
        write(metadata, "current explicitly validated inventory/profile input");
        std::array<ReplotMetadataFile, 1> supplied{{{metadata, stream_state::stamp(metadata)}}};
        replot_destination_coverage(args, inventory, destination, supplied, &inventory);
        auto const& recorded = find(inventory, "a-explicit-input");
        require(inventory.version == 1 && inventory.roots.size() == 1 && !file_io::has_durable_identity(inventory.roots[0].durable) &&
            !file_io::has_durable_identity(recorded.identity.durable) && replot_nonplot(recorded) &&
            inventory.roots[0].path == original_root.path && inventory.roots[0].directory_identity == original_root.directory_identity &&
            inventory.roots[0].device == original_root.device && inventory.roots[0].inode == original_root.inode &&
            find(inventory, "z-retained-source").identity == original.identity,
            "fresh typed metadata upgraded a legacy root, source row or generation authority");
        roundtrip(inventory);
        for (bool prospective : {false, true})
        {
            auto mismatched = scan_farm_inventory(roots);
            if (!prospective) mismatched = legacy(std::move(mismatched));
            else if (!file_io::has_durable_identity(mismatched.roots[0].durable)) continue;
            mismatched.roots[0].device ^= UINT64_C(0x40000000);
            for (auto& plot : mismatched.plots) plot.identity.stamp.device = mismatched.roots[0].device;
            auto const before = farm_inventory_text(mismatched); auto const file_before = contents(metadata); bool refused = false;
            try { replot_destination_coverage(args, mismatched, destination, supplied, &mismatched); } catch (std::exception const&) { refused = true; }
            require(refused && farm_inventory_text(mismatched) == before && contents(metadata) == file_before,
                "fresh metadata silently changed a retained native-device association or mutated a refused observation");
        }
    }
    auto const source = root / "legacy-metadata-old-root", destination = root / "legacy-metadata-new-root";
    fs::create_directory(source); fs::create_directory(destination); write(source / "z-retained-source", "retained original source");
    std::array<fs::path, 1> roots{source}; auto inventory = legacy(scan_farm_inventory(roots));
    auto const original_root = inventory.roots[0]; auto const original = inventory.plots[0];
    auto const root_count = inventory.roots.size(), plot_count = inventory.plots.size();
    auto const metadata = destination / "a-explicit-input"; write(metadata, "typed input on a newly observed destination root");
    std::array<ReplotMetadataFile, 1> supplied{{{metadata, stream_state::stamp(metadata)}}};
    ReplotDestinationCoverage coverage(replot_inventory_limits(args), inventory, supplied);
    coverage.check(destination, &inventory);
    coverage.check(destination, &inventory);
    coverage.check_metadata();
    auto const& appended = inventory.plots.back(); bool const durable = file_io::has_durable_identity(inventory.roots.back().durable);
    require(inventory.roots.size() == root_count + 1 && inventory.plots.size() == plot_count + 1 && appended.root == root_count && replot_nonplot(appended) &&
        inventory.version == (durable ? 2u : 1u) && (!file_io::has_durable_identity(appended.identity.durable) || durable) &&
        !file_io::has_durable_identity(inventory.roots[0].durable) && inventory.roots[0].device == original_root.device &&
        inventory.roots[0].inode == original_root.inode && inventory.roots[0].directory_identity == original_root.directory_identity &&
        inventory.plots[0].identity == original.identity, "new destination metadata lost its explicit schema or upgraded old native owners");
    roundtrip(inventory);
}

void replot_execution_resource_bindings(fs::path const& root)
{
    using namespace grow_controller_test; using namespace group_grow::farm;
    auto const base = root / "execution-resource-bindings"; fs::create_directories(base / "source"); fs::create_directory(base / "destination");
    auto capture = [&](fs::path const& path)
    {
        inventory_detail::RootHandle pin(path); auto const native = inventory_detail::stat(pin.handle);
        InventoryRoot owner{file_io::path_text(pin.path), farming_directory_identity(pin.path), storage_device(pin.path),
            uint64_t(native.st_dev), uint64_t(native.st_ino)};
        pin.matches(owner); (void)file_io::capture_durable_identity(pin.handle.fd, &owner.durable); pin.matches(owner); return owner;
    };
    auto const actual_source = capture(base / "source"), actual_destination = capture(base / "destination");
    auto const host = profile_detail::host_name(); Arguments args; args.max_ram = 256 * mib;
    auto text = [](Profile const& profile) { std::ostringstream out; write_profile_json(out, profile); return out.str(); };
    auto rejected = [](auto operation, char const* message)
    { bool refused = false; try { operation(); } catch (std::exception const&) { refused = true; } require(refused, message); };
    auto resource = [&](std::string const& filesystem, uint64_t capacity)
    {
        Resource value; value.id = "storage:" + filesystem; value.host = host; value.kind = ResourceKind::storage;
        value.capacity = capacity; value.capacity_known = true; return value;
    };
    auto input = [&](InventoryRoot const& source, InventoryRoot const& destination, Profile profile)
    {
        ReplotInputs value; value.inventory.host = host; value.inventory.roots = {source}; value.inventory.captured_at = "saved-native-fixture";
        value.inventory.producer_build = GROW_IDENTITY; value.inventory.version = file_io::has_durable_identity(source.durable) ? 2 : 1;
        value.resources = std::move(profile);
        value.review.owned_roots = {destination}; FarmingDirectory lane; lane.directory = destination.path;
        lane.directory_identity = destination.directory_identity; lane.filesystem = destination.storage.filesystem;
        value.review.farm.directories = {lane}; value.review.sources = {0}; value.review.batches = {{0, 0, 0, 1, 64, 32, 0, 0}};
        value.review.resources_json = text(value.resources); value.origin_review_body = "unchanged original review fixture";
        ReplotRevalidation successor; successor.resources_json = value.review.resources_json; value.revalidation = successor;
        return value;
    };
    Profile unchanged; unchanged.source = unchanged.producer = "native-resource-binding-fixture"; unchanged.native.host = host;
    auto current = resource(actual_source.storage.filesystem, 1);
    if (actual_source.storage.drives.empty()) current.aliases = {"storage:unknown:" + host};
    else for (auto const& drive : actual_source.storage.drives) current.aliases.push_back("drive:" + drive);
    for (auto const& drive : actual_source.storage.aliases) current.aliases.push_back("drive:" + drive);
    unchanged.resources = {current};
    auto legacy = input(actual_source, actual_source, unchanged); legacy.inventory.roots[0].durable = {}; legacy.inventory.version = 1; legacy.review.owned_roots.clear();
    auto const strict_policy = text(legacy.resources);
    bind_replot_execution_resources(args, legacy); check_replot_execution_resources(args, legacy);
    require(!legacy.execution_resources && &replot_resources(legacy) == &legacy.resources && text(legacy.resources) == strict_policy,
        "unchanged legacy roots copied or changed their already matching physical resource policy");
    auto changed_legacy = legacy; changed_legacy.inventory.roots[0].device ^= UINT64_C(0x40000000);
    rejected([&] { bind_replot_execution_resources(args, changed_legacy); }, "legacy source root retroactively recovered a changed native device");
    changed_legacy = legacy; changed_legacy.review.farm.directories[0].filesystem = "unreviewed-current-storage";
    rejected([&] { bind_replot_execution_resources(args, changed_legacy); }, "legacy destination borrowed prospective source-root authority for another storage association");
    if (!file_io::has_durable_identity(actual_source.durable) || !file_io::has_durable_identity(actual_destination.durable))
    { std::cout << "native root generation capture unavailable; strict legacy resource bindings checked\n"; return; }

    // Historical native-device/storage fields are simulated; the opaque root
    // generations and every current storage observation come from real pins.
    auto source = actual_source; source.device ^= UINT64_C(0x40000000);
    source.storage = StorageDevice{std::to_string(source.device), {"reviewed-source-drive"}};
    auto destination = actual_destination; destination.device ^= UINT64_C(0x80000000);
    destination.storage = StorageDevice{std::to_string(destination.device), {"reviewed-destination-drive"}};
    Profile reviewed; reviewed.source = reviewed.producer = "saved-native-storage-fixture"; reviewed.native.host = host;
    auto source_resource = resource(source.storage.filesystem, 3), destination_resource = resource(destination.storage.filesystem, 1);
    source_resource.aliases = {"drive:reviewed-source-drive"}; destination_resource.aliases = {"drive:reviewed-destination-drive"};
    source_resource.conditional_shared = true; destination_resource.telemetry_required = true;
    reviewed.resources = {source_resource, destination_resource};
    reviewed.native.source_resources = {source_resource.id}; reviewed.native.output_resources = {destination_resource.id};
    auto bound = input(source, destination, reviewed); auto const canonical = text(bound.resources), inventory_before = farm_inventory_text(bound.inventory);
    auto const sources = bound.review.sources; auto const batches = bound.review.batches;
    Stage demand; demand.name = "current-native-storage-reservations"; demand.scope_complete = true;
    for (auto const& value : reviewed.resources) { Demand held; held.resource = value.id; held.reserved_units = 1; held.bounded = true; demand.construction.push_back(held); }
    require(assess_stage(bound.resources, demand).feasible, "distinct saved storage fixture did not have its declared reservation capacity");
    bind_replot_execution_resources(args, bound); check_replot_execution_resources(args, bound);
    require(bound.execution_resources && text(bound.resources) == canonical && farm_inventory_text(bound.inventory) == inventory_before && bound.review.resources_json == canonical &&
        bound.revalidation->resources_json == canonical && bound.origin_review_body == "unchanged original review fixture" &&
        bound.review.sources == sources && bound.review.batches.size() == batches.size() && bound.review.batches[0].lane == batches[0].lane &&
        bound.review.batches[0].ordinal == batches[0].ordinal, "runtime native aliases changed canonical policy bytes or fixed migration assignments");
    resource_detail::Graph physical(replot_resources(bound));
    auto const pool = physical.find(source_resource.id);
    require(pool == physical.find(destination_resource.id) && pool == physical.find("storage:" + actual_source.storage.filesystem) &&
        physical.resources[pool].capacity == 1 && physical.resources[pool].capacity_known && !physical.resources[pool].conditional_shared &&
        physical.resources[pool].telemetry_required && !assess_stage(replot_resources(bound), demand).feasible,
        "current aliases failed to coalesce physical pools at their conservative capacity and reservation envelope");
    require(bound.storage_bindings.size() == 2 && bound.storage_bindings[0].reviewed_device == source.device &&
        bound.storage_bindings[0].current_device == actual_source.device && bound.storage_bindings[0].inode == actual_source.inode &&
        replot_filesystem(bound, source) == actual_source.storage.filesystem &&
        replot_filesystem(bound, destination) == actual_destination.storage.filesystem &&
        replot_filesystem(bound, "unbound-filesystem") == "unbound-filesystem", "verified root bindings lost current devices or changed an unbound filesystem label");
    for (auto const& drive : actual_source.storage.drives) require(physical.find("drive:" + drive) == pool, "current physical drive alias escaped its verified root pool");
    if (actual_source.storage.drives.empty()) require(physical.find("storage:unknown:" + host) == pool, "unknown current drive scope escaped conservative aliasing");

    auto invalid = bound; invalid.inventory.roots[0].device = actual_source.device;
    invalid.inventory.roots[0].durable.object.back() = invalid.inventory.roots[0].durable.object.back() == '0' ? '1' : '0';
    auto wrong_generation = invalid;
    rejected([&] { bind_replot_execution_resources(args, invalid); }, "same native root stat accepted a substituted generation before resource binding");
    rejected([&] { check_replot_execution_resources(args, wrong_generation); }, "same native root stat accepted a substituted generation after resource binding");
    invalid = bound; invalid.inventory.roots[0].durable = {}; invalid.inventory.version = 1;
    rejected([&] { bind_replot_execution_resources(args, invalid); }, "missing saved root generation normalized a changed device");
    invalid = bound; invalid.storage_bindings[0].current_device ^= UINT64_C(0x80000000);
    rejected([&] { check_replot_execution_resources(args, invalid); }, "in-process current native-device drift was silently rebound");
    invalid = bound; invalid.resources.resources[0].host = "another-physical-host";
    rejected([&] { bind_replot_execution_resources(args, invalid); }, "native root mapping crossed its reviewed physical host");
    invalid = bound; invalid.resources.resources[0].kind = ResourceKind::cpu;
    rejected([&] { bind_replot_execution_resources(args, invalid); }, "native root mapping crossed its reviewed resource kind");
    invalid = bound; invalid.inventory.roots[0].storage.filesystem = "absent-reviewed-resource";
    rejected([&] { bind_replot_execution_resources(args, invalid); }, "native root invented a missing reviewed storage resource");
    invalid = bound; invalid.resources.resources[0].aliases.clear();
    for (unsigned index = 0; index < 32; ++index) invalid.resources.resources[0].aliases.push_back("reviewed-alias-" + std::to_string(index));
    auto const full_policy = text(invalid.resources);
    bind_replot_execution_resources(args, invalid);
    require(invalid.execution_resources && invalid.execution_resources->resources[0].aliases.size() > 32 &&
        text(invalid.resources) == full_policy, "a wide runtime storage binding lost aliases or changed the saved resource policy");
    auto tiny = args; tiny.max_ram = 1;
    rejected([&] { bind_replot_execution_resources(tiny, invalid); }, "runtime storage alias expansion exceeded its memory budget");
    require(text(invalid.resources) == full_policy, "refused runtime alias expansion changed the saved resource policy");
    auto const held = base / "source-held"; fs::rename(file_io::native_path(source.path), held); fs::create_directory(file_io::native_path(source.path));
    rejected([&] { check_replot_execution_resources(args, bound); }, "replaced pinned root retained runtime resource authority");
    fs::remove(file_io::native_path(source.path)); fs::rename(held, file_io::native_path(source.path)); check_replot_execution_resources(args, bound);

    auto overlapping_destination = source; overlapping_destination.device = destination.device; overlapping_destination.storage.filesystem = destination.storage.filesystem;
    auto overlapping = input(source, overlapping_destination, reviewed); bind_replot_execution_resources(args, overlapping);
    resource_detail::Graph overlapping_pool(replot_resources(overlapping));
    require(overlapping.storage_bindings.size() == 1 && overlapping_pool.find(source_resource.id) == overlapping_pool.find(destination_resource.id) &&
        !assess_stage(replot_resources(overlapping), demand).feasible,
        "shared source/destination root left a second historical storage association with independent capacity");

    auto projection = bound; projection.inventory.roots.push_back(destination); projection.review.owned_roots = {source, destination};
    auto second_lane = projection.review.farm.directories[0]; projection.review.farm.directories[0].directory = source.path;
    projection.review.farm.directories[0].directory_identity = source.directory_identity; projection.review.farm.directories[0].filesystem = source.storage.filesystem;
    projection.review.farm.directories.push_back(second_lane); projection.review.farm.headroom = 0;
    projection.review.space = {{96, 0, 64, 32, 8}, {96, 0, 0, 0, 8}};
    projection.inventory.plots.resize(1); projection.inventory.plots[0].root = 1; projection.inventory.plots[0].identity.allocated_bytes = 32;
    projection.review.reclaim_before_bytes = 32; bind_replot_execution_resources(args, projection);
    std::vector<std::vector<uint64_t>> early;
    auto projected = [&](size_t batch, std::map<std::string, uint64_t> const& free, std::span<uint64_t const> selected)
    {
        auto const expected = projection.review.space[0].free_bytes - projection.review.space[0].metadata_allowance_bytes -
            projection.review.space[1].metadata_allowance_bytes + projection.inventory.plots[0].identity.allocated_bytes;
        require(!batch && free.size() == 1 && free.at(actual_source.storage.filesystem) == expected && selected.size() == 1 && selected[0] == 0,
            "current filesystem projection multiplied shared free space, lost a replica reserve or credited the wrong source"); return true;
    };
    require(replot_prefix_capacity(projection, projected, {actual_source.storage.filesystem}, &early).empty() &&
        early == std::vector<std::vector<uint64_t>>{{0}}, "same current filesystem could not reclaim its whole reviewed source across historical labels");
    projection.review.reclaim_before_bytes = 31;
    require(!replot_prefix_capacity(projection).empty(), "coalesced current space escaped its indivisible predelete debt cap");
}

void replot_status_receipt_evidence(fs::path const& root)
{
    using namespace group_grow::farm; using namespace grow_controller_test;
    auto const base = root / "replot-status-receipts";
    fs::create_directories(base / "source"); fs::create_directory(base / "destination");
    { std::ofstream file(base / "source" / "old.plot"); file << "old synthetic source"; }
    std::array<fs::path, 1> inventory_roots{base / "source"};
    ReplotInputs inputs; inputs.inventory = scan_farm_inventory(inventory_roots);
    auto& review = inputs.review; review.inventory_json = farm_inventory_text(inputs.inventory); review.resources_json = "{}";
    review.memory_limit_bytes = 16 * mib; review.sources = {0}; review.space.resize(1);
    auto farm = farming_format_fixture(6); farm.capacity_fill = false; farm.directories.resize(1); farm.estimate.destinations.resize(1);
    auto& directory = farm.directories.front(); directory.directory = file_io::path_text(base / "destination");
    directory.directory_identity = farming_directory_identity(base / "destination"); directory.filesystem = storage_device(base / "destination").filesystem;
    directory.extents.clear(); directory.sealed_files = 0; directory.identity_resources = 1;
    review.farm = parse_farming_state(farming_state_text(farm, true), 16 * mib);
    review.batches = {{0, 0, 0, 1, 4096, 8192, 16384, 4096}, {0, 1, 1, 0, 4096, 8192, 16384, 4096}};
    inputs.digest = stream_state::digest(replot_review_text(review));
    Arguments args; args.max_ram = 16 * mib; args.json = true;
    auto status = [&]
    {
        std::ostringstream output; auto* previous = std::cout.rdbuf(output.rdbuf()); int result;
        try { result = print_replot_status(args, inputs); } catch (...) { std::cout.rdbuf(previous); throw; }
        std::cout.rdbuf(previous); return std::pair{result, profile_detail::JsonReader(output.str()).read()};
    };
    auto absent = status(); require(!absent.first && inventory_detail::integer(absent.second, "completed_full_proof_validated_groups") == 0,
        "status without a journal reported unknown completed proof history");
    auto const output_path = group_path(base / "destination", 0, farm.job_id);
    { std::ofstream file(output_path); file << "replacement native fixture"; }
    FarmingReplotDirectory metadata(base / "destination", farm.job_id, true);
    auto const receipt_path = metadata.path / "receipt-0", journal_path = metadata.metadata.path / "grow-replot.plan";
    ReplotReceipt receipt{inputs.digest, {}, 0, 0, 1, stream_state::stamp(output_path)};
    auto const receipt_body = replot_receipt_text(receipt), receipt_digest = stream_state::digest(receipt_body);
    stream_state::atomic_save(receipt_path, receipt_body + receipt_digest + '\n', false);
    ReplotJournal journal; journal.review_digest = inputs.digest; journal.farm = farm; journal.phase = ReplotPhase::replacing;
    journal.batch = 1; journal.retired_prefix = 1; journal.receipt_digest = receipt_digest;
    auto save_journal = [&](bool existing)
    { auto const body = replot_journal_text(journal); stream_state::atomic_save(journal_path, body + stream_state::digest(body) + '\n', existing); };
    auto known = [](profile_detail::Json const& value)
    {
        auto const& outputs = inventory_detail::required_field(value, "completed_outputs").items;
        return inventory_detail::boolean(value, "completed_receipt_chain_verified") &&
            inventory_detail::integer(value, "completed_full_proof_validated_groups") == 1 && outputs.size() == 1 &&
            inventory_detail::boolean(outputs.front(), "full_proof_validated");
    };
    auto unknown = [](profile_detail::Json const& value)
    {
        if (inventory_detail::boolean(value, "completed_receipt_chain_verified") ||
            inventory_detail::required_field(value, "completed_full_proof_validated_groups").kind != profile_detail::Json::null) return false;
        for (auto const& output : inventory_detail::required_field(value, "completed_outputs").items)
            if (inventory_detail::required_field(output, "full_proof_validated").kind != profile_detail::Json::null) return false;
        return true;
    };
    save_journal(false); auto anchored = status();
    require(!anchored.first && known(anchored.second), "anchored legacy receipt lost its required-proof history");
    { std::ofstream file(output_path, std::ios::app); file << " changed"; }
    auto changed = status(); require(changed.first && known(changed.second), "changed native file erased independently anchored proof history");
    journal.receipt_digest = std::string(64, 'f'); save_journal(true);
    auto unanchored = status(); require(unanchored.first && unknown(unanchored.second), "internally valid unanchored receipts claimed completed proof evidence");
    journal.batch = 2; journal.receipt_digest = receipt_digest; save_journal(true);
    auto missing = status(); require(missing.first && unknown(missing.second), "missing zero-source receipt inherited the prior valid receipt root");
    journal.batch = 1; save_journal(true);
    stream_state::atomic_save(receipt_path, "corrupt receipt\n", true);
    auto corrupt = status(); require(corrupt.first && unknown(corrupt.second), "corrupt receipt history claimed known proof evidence");
    journal.batch = journal.retired_prefix = 0; journal.receipt_digest.clear(); journal.phase = ReplotPhase::preparing; journal.retirements.resize(1); save_journal(true);
    auto empty = status(); require(inventory_detail::integer(empty.second, "completed_full_proof_validated_groups") == 0,
        "empty journal reported unknown completed proof history");
}

void replot_status_protocol(fs::path const& root)
{
    using namespace group_grow::farm; using namespace grow_controller_test;
    auto const base = root / "replot-status"; fs::create_directories(base / "source");
    { std::ofstream file(base / "source" / "old.plot"); file << "exact old source"; }
    std::array<fs::path, 1> inventory_roots{base / "source"};
    ReplotInputs inputs; inputs.inventory = scan_farm_inventory(inventory_roots);
    auto& review = inputs.review; review.inventory_json = farm_inventory_text(inputs.inventory); review.resources_json = "{}";
    review.memory_limit_bytes = 16 * mib; review.reclaim_before_bytes = inputs.inventory.plots.front().identity.allocated_bytes;
    auto private_farm = farming_format_fixture(6); private_farm.capacity_fill = false;
#ifdef XCHPLOT2_GROUP_COMMANDS
    private_farm.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    Arguments key_args; key_args.seed = private_farm.seed; key_args.seed_owner = private_farm.seed_owner;
    key_args.farmer = private_farm.farmer; key_args.pool_ph = private_farm.pool;
    key_args.k = private_farm.config.k; key_args.strength = private_farm.config.strength; key_args.collection = private_farm.config.collection_override;
    Keys keys(key_args); private_farm.fingerprint = farming_fingerprint(keys);
#endif
    std::vector<fs::path> destinations;
    for (size_t lane = 0; lane < private_farm.directories.size(); ++lane)
    {
        auto const path = base / ("destination-" + std::to_string(lane)); fs::create_directory(path); destinations.push_back(path);
        auto& directory = private_farm.directories[lane]; directory.directory = file_io::path_text(path);
        directory.directory_identity = farming_directory_identity(path); directory.filesystem = storage_device(path).filesystem;
        directory.extents.clear(); directory.sealed_files = 0;
        inventory_detail::RootHandle pin(path); auto const native = inventory_detail::stat(pin.handle);
        InventoryRoot owner{file_io::path_text(pin.path), directory.directory_identity, storage_device(path),
            uint64_t(native.st_dev), uint64_t(native.st_ino)};
        (void)file_io::capture_durable_identity(pin.handle.fd, &owner.durable); review.owned_roots.push_back(std::move(owner));
    }
    if (std::none_of(review.owned_roots.begin(), review.owned_roots.end(), [](auto const& value)
        { return file_io::has_durable_identity(value.durable); })) review.owned_roots.clear();
    review.farm = parse_farming_state(farming_state_text(private_farm, true), 16 * mib);
    review.sources = {0}; review.space.resize(destinations.size());
    uint64_t first = 0;
    for (size_t lane = 0; lane < destinations.size(); ++lane)
        for (uint64_t ordinal = 0; ordinal < review.farm.directories[lane].layout.files; ++ordinal)
        { uint64_t const count = first ? 0 : 1; review.batches.push_back({lane, ordinal, first, count, 4096, 8192, 16384, 4096}); first += count; }
    inputs.digest = stream_state::digest(replot_review_text(review));
    Arguments args; args.max_ram = 16 * mib; args.json = true; args.chia_executable = base / "must-not-execute";
    auto status = [&]
    {
        std::ostringstream output; auto* previous = std::cout.rdbuf(output.rdbuf()); int result;
        try { result = print_replot_status(args, inputs); } catch (...) { std::cout.rdbuf(previous); throw; }
        std::cout.rdbuf(previous); return std::pair{result, output.str()};
    };
    auto fresh = status(); require(!fresh.first && fresh.second.find("\"durable_phase\":\"no-journal-found\"") != fresh.second.npos &&
        fresh.second.find("\"active_full_proof_validated\":null") != fresh.second.npos &&
        fresh.second.find("\"mode\":\"strict\"") != fresh.second.npos &&
        !fs::exists(destinations.front() / ".xchplot2"), "read-only status started a migration");
    auto const fresh_json = profile_detail::JsonReader(fresh.second).read();
    auto const& fresh_diagnosis = inventory_detail::required_field(fresh_json, "diagnosis");
    require(inventory_detail::string(fresh_diagnosis, "status") == "history-unknown" &&
        inventory_detail::string(fresh_diagnosis, "condition").find("does not establish") != std::string::npos &&
        inventory_detail::string(fresh_diagnosis, "next_safe_action").find("only if this reviewed job has never run") != std::string::npos,
        "missing migration journal was reported as authorization to start or discard prior recovery artifacts");
    args.json = false; auto fresh_human = status(); args.json = true;
    require(!fresh_human.first && fresh_human.second.find(inventory_detail::string(fresh_diagnosis, "condition")) != std::string::npos &&
        fresh_human.second.find(inventory_detail::string(fresh_diagnosis, "next_safe_action")) != std::string::npos,
        "human and JSON migration diagnostics disagree about missing private history or its safe next action");
    ReplotJournal initial; initial.review_digest = inputs.digest; initial.farm = private_farm; initial.retirements.resize(1);
    auto journals = load_replot_journals(inputs.review, inputs.digest, args.max_ram);
    publish_replot_journals(journals, initial, args.max_ram, [] {});
#ifdef XCHPLOT2_GROUP_COMMANDS
    auto const preparing = audit_replot_objects(args, inputs, journals.state, keys);
    require(!preparing.construction && preparing.publications.empty() && replot_journals_unchanged(journals) &&
        !fs::exists(farming_replot_directory(destinations.front(), private_farm.job_id, false)),
        "preparing journal audit required or created an unstarted construction namespace");
#endif
    auto advance = [&](auto change)
    { auto next = next_replot_revision(journals.state, journals.digest, change); publish_replot_journals(journals, next, args.max_ram, [] {}); };
    advance([](auto& value) { value.phase = ReplotPhase::replacing; });
    advance([](auto& value) { value.queued_publications = true; });
    advance([](auto& value) { value.completed_lanes.resize(value.farm.directories.size()); });
    advance([](auto& value) { value.bound_retirements = true; });
    auto const& source = inputs.inventory.plots.front(); auto const& source_root = inputs.inventory.roots.front();
    auto const directory_binding = bind_replot_retirement(source_root, source, private_farm.job_id, 0, {});
    advance([&](auto& value) { value.retirements[0] = {ReplotRetirement::claim_intent, true, directory_binding}; });
    auto pending = next_replot_revision(journals.state, journals.digest, [](auto& value) { value.retirements[0].state = ReplotRetirement::claimed; });
    (void)claim_replot_source(source_root, source, private_farm.job_id, 0, directory_binding, {});
    auto const claim_name = file_io::native_path(source_root.path) / replot_claim_path(private_farm.job_id, 0);
    fs::rename(claim_name, base / "held-claim");
    require(status().first, "status accepted claim intent with both native names absent");
    fs::rename(base / "held-claim", claim_name);
    auto text = replot_journal_text(pending); stage_farming_state(journals.replicas.front().path(), text + stream_state::digest(text) + '\n', false);
    auto before = load_replot_journals(inputs.review, inputs.digest, args.max_ram);
    auto claimed = status();
    require(!claimed.first && claimed.second.find("exact-claimed-object-present") != claimed.second.npos &&
        claimed.second.find("\"replica_publication_pending\":true") != claimed.second.npos &&
        claimed.second.find("\"live_service_health\":\"not-queried\"") != claimed.second.npos && replot_journals_unchanged(before),
        "status changed pending recovery, missed exact claim or queried live services");
    publish_replot_journals(before, before.state, args.max_ram, [] {}); journals = std::move(before);
    auto const original = file_io::native_path(source_root.path) / source.relative_path;
    auto const claim = file_io::native_path(source_root.path) / replot_claim_path(private_farm.job_id, 0);
    fs::rename(claim, original);
    require(!status().first, "status rejected exact rolled-back claimed source");
    (void)claim_replot_source(source_root, source, private_farm.job_id, 0, directory_binding, {}, true);
    auto const& batch = review.batches.front(); auto const final = group_path(destinations[batch.lane], batch.ordinal, private_farm.job_id);
    FarmingReplotDirectory stage_directory(final.parent_path(), private_farm.job_id, true);
    auto const stage = migration_stage_path(final.parent_path(), private_farm.job_id, 0);
    { std::ofstream file(stage); file << "verified replacement native fixture"; }
    file_io::DurableIdentity stage_owner;
    if (!review.owned_roots.empty())
    {
        inventory_detail::RootHandle pin(stage.parent_path()); inventory_detail::SourceHandle source(pin, file_io::path_text(stage.filename()));
        (void)file_io::capture_durable_identity(source.handle.fd, &stage_owner);
    }
    advance([&](auto& value)
    {
        value.verified_stage = stream_state::stamp(stage); value.verified_stage_identity = stage_owner;
        if (file_io::has_durable_identity(stage_owner)) value.verified_stage->device ^= UINT64_C(0x40000000);
    });
    int inspections = 0;
    observe_replot_publication(stage, final, [&](bool staged, bool published)
    {
        ++inspections;
        if (inspections == 1)
        {
            require(staged && !published, "status skipped the verified stage");
            fs::rename(stage, final);
        }
        auto const inspected = stream_state::stamp(staged ? stage : final);
        require(!staged && published && inspected == stream_state::stamp(final),
            "status did not inspect the renamed file");
    });
    require(inspections == 2, "status missed a rename between lookup and open");
    auto renamed = status(); require(!renamed.first && renamed.second.find("verified-object-renamed-publication-pending") != renamed.second.npos &&
        renamed.second.find("\"active_full_proof_validated\":true") != renamed.second.npos &&
        renamed.second.find("saved_verified_stage_stamp") != renamed.second.npos, "status lost verified publication rename evidence");
    fs::remove(final);
    require(status().first, "status accepted missing verified replacement");
    fs::rename(destinations.back(), base / "unavailable-destination");
    auto missing = status(); require(missing.first && missing.second.find("\"all_replicas_available\":false") != missing.second.npos,
        "status fabricated complete progress with a missing replica");
    fs::create_directory(destinations.back()); auto replaced = status();
    require(replaced.first && replaced.second.find("\"matches_reviewed_identity\":false") != replaced.second.npos,
        "status treated a replacement mountpoint as the reviewed native directory");

    ReplotLocalBindings local{inputs.digest, private_farm.job_id, "local-host", "local-user", "chia", "/config", "/executable", "/profile"};
    auto const local_text = replot_local_bindings_text(local);
    require(local_text.starts_with("ordinary-group-replot-local-v1\n") &&
        replot_local_bindings_text(parse_replot_local_bindings(local_text)) == local_text, "legacy private binding roundtrip changed bytes");
    local.compute_settings = "{\"compute_settings\":{\"schema\":1,\"options\":{\"--compute-local\":\"off\"}}}";
    auto const with_compute = replot_local_bindings_text(local);
    require(with_compute.starts_with("ordinary-group-replot-local-v2\n") &&
        replot_local_bindings_text(parse_replot_local_bindings(with_compute)) == with_compute,
        "private compute selection roundtrip changed bytes");
    auto selected_scratch = local;
    selected_scratch.destination_temp = "on";
    for (bool with_pool : {true, false})
    {
        if (!with_pool) selected_scratch.compute_settings.clear();
        auto const text = replot_local_bindings_text(selected_scratch);
        auto const restored = parse_replot_local_bindings(text);
        require(text.starts_with("ordinary-group-replot-local-v3\n") && restored.destination_temp == "on" &&
            restored.compute_settings == selected_scratch.compute_settings && replot_local_bindings_text(restored) == text,
            "private recovery lost its selected destination scratch or compute policy");
    }
    auto const tight_allowance = replot_journal_allocation(4096, 4096, 4096);
    require(!replot_local_bindings_fit(4096, 4096, local_text.size(), 4096, tight_allowance) &&
        replot_local_bindings_fit(4096, 4096, local_text.size(), 4096, tight_allowance + 65536),
        "optional local bindings consumed the legacy journal/handoff allowance or ignored spare metadata room");
    ReplotRevalidation successor{replot_review_text(review), review.inventory_json, review.resources_json, {}, journals.digest};
    auto const successor_text = replot_revalidation_text(successor);
    require(replot_revalidation_text(parse_replot_revalidation(successor_text, args.max_ram)) == successor_text, "flat successor roundtrip changed bytes");
    auto policy = next_replot_revision(journals.state, journals.digest, [](auto& value) { value.policy_digest = std::string(64, 'f'); });
    require(replot_journal_text(policy).starts_with("ordinary-group-replot-journal-v7\n") &&
        replot_journal_text(parse_replot_journal(replot_journal_text(policy), args.max_ram)) == replot_journal_text(policy), "active policy journal lost its version or bytes");
    auto reverted = policy; ++reverted.revision; reverted.parent_digest = stream_state::digest(replot_journal_text(policy)); reverted.policy_digest.clear();
    require(!valid_replot_revision(policy, reverted), "active policy silently reverted to the original review");
    require(replot_policy_activation(journals.state, journals.digest, std::string(64, 'f'), &successor), "exact reviewed successor boundary did not require activation");
    require(!replot_policy_activation(policy, stream_state::digest(replot_journal_text(policy)), policy.policy_digest, &successor), "already active policy required reactivation");
    auto binding = [&](ReplotJournal const& state, std::string const& digest, std::string const& selected, ReplotRevalidation const* review)
    { return std::string_view(replot_policy_binding(state, digest, selected, review)); };
    require(binding(journals.state, journals.digest, {}, nullptr) == "origin" &&
        binding(journals.state, journals.digest, policy.policy_digest, &successor) == "pending" &&
        binding(journals.state, std::string(64, '0'), policy.policy_digest, &successor) == "stale-boundary",
        "status confused original, matching pending and stale reviewed boundaries");
    auto const policy_digest = stream_state::digest(replot_journal_text(policy));
    require(binding(policy, policy_digest, policy.policy_digest, &successor) == "active" &&
        binding(policy, policy_digest, {}, nullptr) == "origin-with-active-successor" &&
        binding(policy, policy_digest, std::string(64, 'e'), &successor) == "different-active-policy",
        "status invented prior activation history for an unactivated sibling or ignored the active policy");
    auto next_successor = successor; next_successor.parent_policy_digest = policy.policy_digest; next_successor.journal_digest = policy_digest;
    require(binding(policy, policy_digest, std::string(64, 'e'), &next_successor) == "pending" &&
        replot_policy_activation(policy, policy_digest, std::string(64, 'e'), &next_successor),
        "next reviewed successor classification differs from exact activation authorization");
    auto rejects = [&](auto operation)
    { bool refused = false; try { operation(); } catch (std::exception const&) { refused = true; } require(refused, "invalid successor or provenance was accepted"); };
    rejects([&] { (void)parse_replot_local_bindings(with_compute.substr(0, with_compute.rfind('\n', with_compute.size() - 2) + 1)); });
    auto construction_review = successor;
    construction_review.construction = ReplotConstructionEvidence{0, "incremental", GROW_IDENTITY, std::string(64, 'b'), {1, 2, 4096, 3, 4, 5, 6}};
    auto const construction_text = replot_revalidation_text(construction_review);
    require(construction_text.starts_with("ordinary-group-replot-revalidation-v2\n") &&
        replot_revalidation_text(parse_replot_revalidation(construction_text, args.max_ram)) == construction_text &&
        parse_replot_revalidation(construction_text, args.max_ram).origin_review == successor.origin_review,
        "construction successor lost its explicit version, original bytes or exact checkpoint binding");
    auto verification_review = construction_review; verification_review.verification = ReplotVerification{ReplotVerificationMode::sampled, 1, 7};
    auto const verification_text = replot_revalidation_text(verification_review);
    auto const parsed_verification = parse_replot_revalidation(verification_text, args.max_ram);
    require(verification_text.starts_with("ordinary-group-replot-revalidation-v3\n") &&
        parsed_verification.origin_review == successor.origin_review && parsed_verification.construction == construction_review.construction &&
        parsed_verification.verification == verification_review.verification && replot_revalidation_text(parsed_verification) == verification_text,
        "verification successor changed its origin, checkpoint or explicit sample schedule");
    auto legacy_again = construction_review; legacy_again.construction.reset();
    require(successor_text.starts_with("ordinary-group-replot-revalidation-v1\n") && replot_revalidation_text(legacy_again) == successor_text,
        "optional construction authority changed legacy successor bytes");
    auto current_binding = construction_review.construction;
    validate_replot_construction_binding(construction_review.construction, current_binding);
    current_binding->inspection_digest[0] = 'c';
    rejects([&] { validate_replot_construction_binding(construction_review.construction, current_binding); });
    current_binding.reset(); rejects([&] { validate_replot_construction_binding(construction_review.construction, current_binding); });
    auto damaged_binding = construction_review; damaged_binding.construction->stage.inode = 0;
    rejects([&] { (void)replot_revalidation_text(damaged_binding); });
    rejects([&] { (void)parse_replot_revalidation(construction_text.substr(0, construction_text.find_last_of('\n', construction_text.size() - 2) + 1), args.max_ram); });
    rejects([&] { (void)replot_policy_activation(policy, stream_state::digest(replot_journal_text(policy)), {}, nullptr); });
    rejects([&] { (void)replot_policy_activation(journals.state, std::string(64, '0'), std::string(64, 'f'), &successor); });
    auto changed_inventory = inputs.inventory; changed_inventory.plots[0].reader = "chia"; changed_inventory.plots[0].reader_version = "new";
    changed_inventory.plots[0].reader_identity = std::string(64, 'a');
    std::array<uint64_t, 1> nonactive{0};
    rejects([&] { validate_replot_nonactive_provenance(inputs.inventory, changed_inventory, nonactive); });
    auto nested = successor; nested.origin_review = successor_text;
    rejects([&] { (void)replot_revalidation_text(nested); });
    auto loader_review = review; auto loader_inventory = inputs.inventory;
    loader_inventory.plots[0].workload_id = "old"; loader_review.inventory_json = farm_inventory_text(loader_inventory);
    auto loader_profile = make_profile_template({Resource{"cpu:" + loader_inventory.host, loader_inventory.host, {}, ResourceKind::cpu}},
        {{"old", 1}}, loader_inventory.captured_at, GROW_IDENTITY);
    std::ostringstream loader_resources; write_profile_json(loader_resources, loader_profile); loader_review.resources_json = loader_resources.str();
    auto const noncanonical = replot_review_text(loader_review) + '\n';
    auto const original_digest = stream_state::digest(noncanonical); auto const path = base / "original-noncanonical.plan";
    stream_state::atomic_save(path, noncanonical + original_digest + '\n', false);
    Arguments load_args; load_args.from_plan = path; load_args.max_ram = 64 * mib;
    auto loaded = load_replot_review(load_args);
    require(loaded.digest == original_digest && loaded.origin_review_body == noncanonical &&
        replot_review_text(loaded.review) != loaded.origin_review_body, "original loader canonicalized compatible reviewed bytes");
    ReplotRevalidation exact{loaded.origin_review_body, loaded.review.inventory_json, loaded.review.resources_json, {}, journals.digest};
    auto exact_parsed = parse_replot_revalidation(replot_revalidation_text(exact), load_args.max_ram);
    require(exact_parsed.origin_review == noncanonical && stream_state::digest(exact_parsed.origin_review) == original_digest,
        "successor changed the original review's bytes or journal/receipt digest");

    auto const identified_path = base / "identified-originals"; fs::create_directory(identified_path);
    { std::ofstream first(identified_path / "active.plot"), second(identified_path / "protected.plot"); first << "active native source"; second << "protected native source"; }
    std::array<fs::path, 1> identified_roots{identified_path}; auto identified = scan_farm_inventory(identified_roots);
    identified.network.available = true; identified.network.network = "test-network"; identified.network.genesis_challenge = std::string(64, 'a');
    identified.network.reader_identity = std::string(64, 'b'); identified.network.reader_version = "original-reader";
    for (size_t index = 0; index < identified.plots.size(); ++index)
    {
        auto& plot = identified.plots[index]; plot.algorithm = PlotAlgorithm::pos1; plot.container = PlotContainer::chiapos_v1; plot.k = 18;
        plot.native_identified = true; plot.reader = "chia"; plot.reader_version = "original-reader"; plot.reader_identity = std::string(64, 'b');
        plot.plot_id = std::string(64, index ? 'c' : 'd'); plot.plot_public_key = std::string(96, 'e'); plot.pool_contract_puzzle_hash = std::string(64, 'f');
        plot.status = index ? "protected" : "candidate";
    }
    auto updated = identified;
    for (auto& plot : updated.plots) { plot.reader = "gigahorse"; plot.reader_version = "updated-reader"; plot.reader_identity = std::string(64, '1'); }
    updated.network.reader_identity = std::string(64, '1'); updated.network.reader_version = "updated-reader";
    auto const identified_bytes = farm_inventory_text(identified), updated_bytes = farm_inventory_text(updated);
    validate_replot_reader_changes(identified, updated);
    require(farm_inventory_text(identified) == identified_bytes && farm_inventory_text(updated) == updated_bytes,
        "reader invariant comparison changed actual native identification metadata");
    {
        auto large = identified; auto prototype = large.plots.front(); prototype.identity.durable = {};
        large.plots.clear(); large.plots.reserve(18000);
        for (uint64_t index = 0; index < 18000; ++index)
        {
            auto plot = prototype; plot.relative_path = "large-" + std::to_string(index) + ".plot"; plot.identity.stamp.inode = index + 1;
            large.plots.push_back(std::move(plot));
        }
        Arguments large_args; large_args.max_ram = 16 * 1024 * mib;
        auto const limits = replot_inventory_limits(large_args); auto const bytes = farm_inventory_text(large, limits);
        require(bytes.size() > InventoryLimits{}.max_output_bytes, "large successor fixture did not cross the default serialization bound");
        auto current = parse_farm_inventory(bytes, limits); current.network.reader_version = "updated-reader";
        rejects([&] { validate_replot_reader_changes(large, current); });
        validate_replot_reader_changes(large, current, limits);
        require(farm_inventory_text(large, limits) == bytes, "large successor validation changed original compatible inventory bytes");
    }
    auto malformed = updated; malformed.plots.front().reader_identity.clear();
    rejects([&] { validate_replot_reader_changes(identified, malformed); });
    malformed = identified; malformed.plots.back().reader_version.clear();
    rejects([&] { validate_replot_reader_changes(malformed, updated); });
    auto changed_native = updated; ++changed_native.plots.back().identity.allocated_bytes;
    rejects([&] { validate_replot_reader_changes(identified, changed_native); });
    auto changed_count = updated; changed_count.plots.pop_back();
    rejects([&] { validate_replot_reader_changes(identified, changed_count); });
    replot_status_receipt_evidence(root);
}

void replot_group_space()
{
    using namespace grow_controller_test;
    FarmingConfig config;
    auto const identity = farming_bound_identity(config);
    auto const file_bytes = [&](uint16_t members) { return canonical_bound(identity, members); };
    auto const [receipt, staging] = replot_receipt_allowances(4096, true);
    FarmingConstruction::Lane const publication[] = {{UINT16_MAX, receipt, staging}};
    FarmingDestination drive; drive.known_device = true;
    // A nearly full k28 migration with no group or member-count overrides.
    // The input allocation and free bytes are measured independently of the
    // writer's bound and leave only enough room for ten grouped members.
    drive.capacity_bytes = 25578545152ull + 100659200 - 64 * mib - 15111225344ull - 14757056;
    auto plan = [&](bool separate = false)
        { return farming_plan(config, {drive}, 64 * mib, {}, {publication, file_bytes, separate}); };
    auto actual = plan();
    require(actual.feasible && actual.destinations.front().files == 1 && actual.destinations.front().total_members == 10 &&
        file_bytes(10) + receipt + staging <= drive.capacity_bytes && file_bytes(11) + receipt + staging > drive.capacity_bytes,
        "k28 capacity charged each shared group header once per member");
    drive.max_file_bytes = file_bytes(4);
    for (bool separate : {false, true})
    {
        drive.capacity_bytes = file_bytes(4) + file_bytes(3) + 2 * receipt + staging + (separate ? file_bytes(4) : 0);
        if (separate)
        {
            // With no file-count constraint, smaller groups can free
            // enough staging space for more members on the same drive.
            config.group_members_override = 0;
            auto const best = plan(true);
            require(best.feasible && best.destinations.front().total_members == 9 &&
                best.destinations.front().files == 9 &&
                10 * file_bytes(1) + 9 * receipt + staging <= drive.capacity_bytes,
                "separate output failed to reclaim staging space with smaller groups");
        }
        drive.max_groups = 2;
        for (auto fixed : {0, 4})
        {
            config.group_members_override = uint16_t(fixed); auto at = plan(separate);
            require(at.feasible && at.destinations.front().files == 2 && at.destinations.front().total_members == 7,
                "a balanced group or fixed tail lost a member at its exact publication bound");
            --drive.capacity_bytes;
            require(plan(separate).destinations.front().total_members < 7,
                "a grouped layout exceeded its canonical file, receipt or staging bound");
            ++drive.capacity_bytes;
        }
        drive.max_groups = UINT64_MAX;
    }
    drive.capacity_bytes = 32ull << 30; drive.max_total_members = 7;
    drive.max_file_bytes = file_bytes(4) - 1;
    auto clipped = plan();
    require(clipped.feasible && clipped.destinations.front().total_members == 7 && clipped.destinations.front().group_members == 3,
        "the exact filesystem file-size boundary lost smaller fixed groups or allowed an oversized one");
    drive.max_file_bytes = file_bytes(1) - 1;
    auto refused = plan();
    require(!refused.feasible && refused.reason.find("file-size limit is too small") != std::string::npos,
        "a filesystem smaller than the first canonical group lacked its applicable file-size diagnostic");
}
void replot_opening_group()
{
    using namespace grow_controller_test;
    ReplotOpeningCredit credit;
    for (auto bytes : {4, 7, 11}) credit.add(bytes, 10);
    require(credit.first_source == 4 && credit.before_ready() == 7,
        "an opening group credited a partial old plot or omitted a larger eligible whole plot");
    ReplotOpeningCredit off; off.add(96, 0);
    ReplotOpeningCredit sharing; sharing.add(60, 70, 10); sharing.add(30, 70, 25);
    require(sharing.after_ready == 35 && sharing.before_ready() == 25,
        "exclusive extent credit reduced the outstanding debt of a whole source");
    require(!off.before_ready() && off.first_source == 96, "replacement-first policy spent a later retirement before readiness");
    FarmingConstruction::Lane bounds[] = {{5, 2, 1, 1}};
    FarmingDestination drive; drive.known_device = true; drive.max_groups = 3;
    drive.capacity_bytes = 3 * 12 + 9 * 100 + 1; // one header and one receipt per file, plus one staging grant
    FarmingConfig config; config.k = 18;
    auto const byte_bound = [](uint16_t members) { return 10 + 100 * uint64_t(members); };
    // Keep the ordinary estimated-size constraint above this synthetic canonical bound.
    auto const unit = uint64_t(1) << 20; drive.capacity_bytes *= unit;
    bounds[0].receipt_bytes *= unit; bounds[0].staging_bytes *= unit;
    auto plan = farming_plan(config, {drive}, 32 * mib, {}, {bounds,
        [&](uint16_t members) { return byte_bound(members) * unit; }});
    auto const& layout = plan.destinations.at(0);
    require(plan.feasible && layout.opening_members == 1 && layout.files == 3 && layout.total_members == 9 &&
        layout.file_members(0) == 1 && layout.file_members(1) == 4 && layout.file_members(2) == 4,
        "first-file credit constrained the next two groups or exceeded the selected canonical capacity");
    auto state = farming_format_fixture(6); state.capacity_fill = false; state.config = config;
    state.directories.resize(1); auto& directory = state.directories.front();
    directory.identity_resources = 1; directory.layout = layout; directory.extents.clear(); directory.sealed_files = 0;
    auto const body = farming_state_text(state);
    require(body.starts_with("ordinary-group-farming-v6-opening\n") &&
        farming_state_text(parse_farming_state(body)) == body, "migration opening assignment did not survive its fixed-state round-trip");
    auto invalid = state; invalid.directories.front().layout.opening_members = 5;
    group_farm_progress_test::rejects([&] { parse_farming_state(farming_state_text(invalid)); },
        "a first group larger than the protected suffix was accepted");
    ReplotJournal journal; journal.farm = parse_farming_state(body); journal.completed_lanes.resize(1);
    uint64_t served = 0;
    for (size_t count = 0; count <= layout.files; ++count)
    {
        journal.completed_lanes.front().files = count;
        require(replot_completed_members(journal) == served && farm::replot_ready_members(state, count) == served,
            "ready or completed migration members used the usual maximum for a smaller first group");
        if (count < layout.files) served += layout.file_members(count);
    }
    --drive.capacity_bytes;
    auto smaller = farming_plan(config, {drive}, 32 * mib, {}, {bounds,
        [&](uint16_t members) { return byte_bound(members) * unit; }});
    require(smaller.feasible && smaller.destinations.front().total_members == 8 &&
        smaller.destinations.front().file_members(1) == 4 && smaller.destinations.front().file_members(2) == 3,
        "a one-byte canonical deficit failed to shrink the balanced suffix of a migration");
}
void replot_mixed_opening_cadence()
{
    using namespace grow_controller_test;
    FarmingConfig config; auto const identity = farming_bound_identity(config);
    auto const file = [&](uint16_t members) { return canonical_bound(identity, members); };
    auto const [receipt, staging] = replot_receipt_allowances(4096, true);
    FarmingConstruction::Lane const publication[] = {{72, receipt, staging, 4}, {73, receipt, staging, 73}};
    std::vector<FarmingDestination> drives(2);
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        auto& drive = drives[lane]; drive.known_device = true; drive.resource = lane;
        drive.max_groups = 3; drive.max_total_members = 190;
        drive.capacity_bytes = 2 * file(72) + file(lane ? 46 : 4) + 3 * receipt + staging;
    }
    auto state = farming_format_fixture(6); state.capacity_fill = false; state.config = config;
    state.max_groups = 3; state.max_total_members = 190;
    state.estimate = farming_plan(config, drives, 64 * mib, {}, {publication, file});
    auto const& opening = state.estimate.destinations.at(0); auto const& cadence = state.estimate.destinations.at(1);
    require(state.estimate.feasible && opening.files == 3 && !opening.fixed_members && opening.opening_members == 4 &&
        opening.file_members(1) == 72 && opening.file_members(2) == 72 && cadence.files == 3 &&
        cadence.fixed_members && !cadence.opening_members && cadence.file_members(0) == 72 &&
        cadence.file_members(1) == 72 && cadence.file_members(2) == 46,
        "k28 migration did not plan a smaller opening beside an ordinary fixed cadence");

    ReplotReview review; review.inventory_json = "{}"; review.resources_json = "{}";
    review.memory_limit_bytes = 64 * mib; review.verification = ReplotVerification{};
    review.gplot_publications = review.batch_publications = review.canonical_publications = true;
    for (size_t lane = 0; lane < drives.size(); ++lane)
    {
        auto& directory = state.directories[lane]; directory.filesystem += std::to_string(lane);
        directory.capacity_bytes = drives[lane].capacity_bytes; directory.storage = drives[lane];
        directory.layout = state.estimate.destinations[lane]; directory.extents.clear(); directory.sealed_files = 0;
        ReplotSpace space{drives[lane].capacity_bytes + review.memory_limit_bytes, 0, 0, review.memory_limit_bytes, 0};
        for (uint64_t ordinal = 0; ordinal < directory.layout.files; ++ordinal)
        {
            auto const final_bytes = file(directory.layout.file_members(ordinal));
            review.batches.push_back({lane, ordinal, review.sources.size(), 1, final_bytes, review.memory_limit_bytes, receipt, staging});
            review.sources.push_back(review.sources.size()); space.final_bound_bytes += final_bytes;
        }
        review.space.push_back(space);
    }
    auto const body = farming_state_text(state);
    require(body.starts_with("ordinary-group-farming-v6-opening\n") && farming_state_text(parse_farming_state(body)) == body,
        "mixed migration layouts changed their saved ordinary assignments");
    review.farm = parse_farming_state(farming_state_text(state, true));
    auto const review_body = replot_review_text(review);
    require(replot_review_text(parse_replot_review(review_body, 64 * mib)) == review_body, "mixed migration review changed its canonical bytes");

    ReplotJournal journal; journal.review_digest = stream_state::digest(review_body); journal.farm = state;
    journal.unlink_protocol = ReplotUnlink::last_link;
    journal.queued_publications = journal.bound_retirements = journal.canonical_publications = true;
    journal.completed_lanes.resize(drives.size());
    auto const journal_body = replot_journal_text(journal);
    require(replot_journal_text(parse_replot_journal(journal_body, 64 * mib)) == journal_body,
        "mixed migration restart changed its keyed assignments");
    auto invalid = state; invalid.directories[1].layout.opening_members = 46;
    group_farm_progress_test::rejects([&] { parse_farming_state(farming_state_text(invalid)); },
        "a single migration destination combined an opening and a fixed cadence");
    invalid = state; invalid.directories[1].layout.total_members = 144;
    group_farm_progress_test::rejects([&] { parse_farming_state(farming_state_text(invalid)); },
        "a fixed migration cadence accepted an empty terminal group");
}
void replot_reader_limited_opening()
{
    using namespace grow_controller_test;
    FarmingConfig config; auto const identity = farming_bound_identity(config);
    constexpr uint64_t free = 34358616064ull, source = 109508554752ull, workspace = 14ull << 30, journal = 14 * mib;
    auto const [receipt, staging] = replot_receipt_allowances(4096, true);
    auto file = [&](uint16_t members) { return canonical_bound(identity, members); };
    FarmingDestination drive; drive.known_device = true;
    drive.capacity_bytes = free + 1024 * source - workspace - journal - 64 * mib;
    for (auto const allowance : {0ull, 110ull << 30})
    {
        ReplotOpeningCredit credit; for (size_t i = 0; i < 1024; ++i) credit.add(source, allowance);
        auto fits = [&](uint64_t available) { return uint16_t(farming_detail::largest_fitting_extent(UINT16_MAX, [&](uint64_t members)
            { return workspace + journal + 64 * mib + file(uint16_t(members)) + receipt + staging <= available; })); };
        auto const first = fits(free + credit.before_ready());
        FarmingConstruction::Lane policy[] = {{std::max(first, fits(free + source - file(first) - receipt)), receipt, staging, first}};
        FarmingMemberRange const sampled{1, UINT16_MAX};
        auto plan = [&] { return farming_plan(config, {drive}, 64 * mib, {}, {policy, file}, sampled); };
        auto initial = plan(); auto const& narrow = initial.destinations.at(0);
        require(initial.feasible && narrow.files == 256 && narrow.total_members < 32000, "large-farm fixture missed its reader ceiling");
        uint64_t published = 0;
        for (uint64_t i = 0; i < narrow.files; ++i) published += file(narrow.file_members(i));
        auto const expanded = replot_suffix_extent(config, narrow, policy[0], drive.capacity_bytes, published, credit, identity, false);
        require(expanded > policy[0].max_members, "larger after-ready groups were not priced at the reader file-count limit");
        policy[0].max_members = expanded;
        auto complete = plan(); auto const& layout = complete.destinations.at(0);
        require(complete.feasible && layout.files <= 256 && layout.total_members > 100000 && layout.file_members(0) == first,
            "large-farm opening lost its first-group budget or left space empty at the reader ceiling");
        ReplotInputs inputs; auto& review = inputs.review; review.farm.headroom = 64 * mib; review.reclaim_before_bytes = allowance;
        FarmingDirectory lane; lane.directory = "/farm"; lane.filesystem = "local"; lane.layout = layout;
        review.farm.directories = {lane}; review.space = {{free, 1024 * source, 0, workspace, journal}};
        farm::InventoryRoot root; root.storage.filesystem = "local"; inputs.inventory.roots = {root};
        std::vector<uint64_t> ranked; ranked.reserve(1024);
        for (size_t i = 0; i < 1024; ++i)
        {
            ranked.push_back(i); inputs.inventory.plots.emplace_back();
            inputs.inventory.plots.back().identity.allocated_bytes = source;
        }
        for (uint64_t i = 0; i < layout.files; ++i)
            review.batches.push_back({0, i, 0, 0, file(layout.file_members(i)), workspace, receipt, staging});
        std::array<uint16_t, 1> suffix{expanded};
        map_replot_sources(review, inputs.inventory, ranked, 64 * mib, {}, nullptr, false, {}, suffix);
        std::vector<std::vector<uint64_t>> early;
        require(replot_prefix_capacity(inputs, {}, {}, &early).empty() && review.sources == ranked &&
            review.batches.front().sources < 8 && review.batches.front().sources > 1 &&
            std::all_of(early.begin(), early.end(), [&](auto const& files) { return files.size() <= allowance / source; }),
            "a larger suffix spent old-plot credit before readiness or exceeded the whole-file debt policy");
    }
}
void replot_capacity_prefix()
{
    replot_group_space(); replot_opening_group(); replot_mixed_opening_cadence(); replot_reader_limited_opening();
    using namespace grow_controller_test;
    require(replot_metadata_remaining(64, 0) == 64 && replot_metadata_remaining(64, 24) == 40 &&
        !replot_metadata_remaining(64, 64) && !replot_metadata_remaining(64, 80),
        "live migration metadata reservation omitted future allocations or charged current blocks twice");
    require(sum(replot_metadata_remaining(64, 24), replot_metadata_remaining(64, 8)) == 96,
        "shared-filesystem migration replicas failed to reserve every unallocated metadata allowance");
    ReplotInputs input;
    input.review.farm.headroom = 0;
    FarmingDirectory destination; destination.filesystem = "output-fs";
    input.review.farm.directories = {destination};
    input.review.space = {{96, 96, 128, 32, 8}};
    input.review.sources = {0, 1};
    input.review.batches = {{0, 0, 0, 1, 64, 32, 4, 4}, {0, 1, 1, 1, 64, 32, 4, 4}};
    farm::InventoryRoot root; root.storage.filesystem = "output-fs";
    input.inventory.roots = {root}; input.inventory.plots.resize(2);
    input.inventory.plots[0].identity.allocated_bytes = 32;
    input.inventory.plots[1].identity.allocated_bytes = 64;
    require(!replot_prefix_capacity(input).empty(),
        "replacement-first prefix spent source bytes before its mapped replacement was ready");
    input.review.reclaim_before_bytes = 36;
    auto const limited = replot_prefix_capacity(input);
    require(limited.size() == 1 && limited.front().find("Replacement group 2") != std::string::npos &&
        limited.front().find("--replot-delete-ahead allowance") != std::string::npos && limited.front().find("52 more bytes") != std::string::npos,
        "an indivisible old file did not report the actual remaining shortfall under the selected deletion allowance");
    input.review.reclaim_before_bytes = 64;
    require(replot_prefix_capacity(input).empty(),
        "ready replacement failed to release its outstanding pre-delete allowance for the next batch");
    auto receipts = input;
    for (auto& batch : receipts.review.batches) batch.receipt_allowance_bytes = 12;
    require(!replot_prefix_capacity(receipts).empty(), "later replacement ignored retained receipt allocations");
    auto elsewhere = input; elsewhere.inventory.roots[0].storage.filesystem = "other-fs";
    elsewhere.review.reclaim_before_bytes = 1024;
    require(!replot_prefix_capacity(elsewhere).empty(), "retiring another filesystem supplied output free space");
    {
        auto pooled = input;
        pooled.review.batches.resize(1);
        pooled.review.batches.front().sources = 2;
        pooled.review.reclaim_before_bytes = 32;
        pooled.inventory.plots[1].identity.allocated_bytes = 32;
        ReplotFileCapacity storage;
        FilePlacement share;
        share.pool = FilePlacement::Pool::mergerfs;
        share.policy = FilePlacement::Policy::first;
        share.identified = true;
        share.branches = {{"a", 10, 88, 0, 256}, {"b", 20, 88, 0, 256}};
        storage.destinations = {share};
        storage.source_disks = {{0, 20}, {1, 10}};
        std::vector<std::vector<uint64_t>> early;
        require(replot_prefix_capacity(pooled, {}, {}, &early, storage).empty() &&
            early == std::vector<std::vector<uint64_t>>{{1}},
            "pooled replot retired a source which could only free space on the wrong disk");
        storage.reclaim.observe(1, pooled.inventory.plots[1].identity.allocated_bytes, 0);
        require(!replot_prefix_capacity(pooled, {}, {}, &early, storage).empty(),
            "shared source extents were credited as free before the replacement was ready");
        storage.reclaim = {};
        storage.thin_room = {96};
        auto reasons = replot_prefix_capacity(pooled, {}, {}, &early, storage);
        require(reasons.size() == 1 && reasons.front().find("thin-provisioned") != std::string::npos,
            "hypothetical discards funded a replacement that would exceed physical thin-pool capacity");
    }
    auto resources = input; resources.review.space[0].free_bytes = 1024;
    std::vector<std::vector<uint64_t>> early;
    auto requires_retirement = [&](size_t batch, auto const&, std::span<uint64_t const> selected)
    { return selected.size() == 1 && selected.front() == resources.review.sources[batch]; };
    require(replot_prefix_capacity(resources, requires_retirement, {"output-fs"}, &early).empty() &&
        early == std::vector<std::vector<uint64_t>>{{0}, {1}},
        "resource-driven retirement did not use the same bounded indivisible source mapping with ample free disk space");
    resources.review.reclaim_before_bytes = 31;
    require(!replot_prefix_capacity(resources, requires_retirement, {"output-fs"}, &early).empty() && early.front().empty(),
        "resource-driven retirement exceeded the physical early-deletion cap");
    auto no_journal = input; no_journal.review.space[0].free_bytes = 7;
    no_journal.review.farm.directories[0].directory = "first plot directory";
    no_journal.review.reclaim_before_bytes = 1024;
    auto const shortfall = replot_prefix_capacity(no_journal);
    require(shortfall.size() == 1 && shortfall.front().find("first plot directory") != std::string::npos &&
        shortfall.front().find("1 more byte on") != std::string::npos,
        "missing recovery space did not identify the destination and its shortfall");
    no_journal.review.farm.directories.push_back(destination);
    no_journal.review.space.push_back(no_journal.review.space.front());
    auto const shared_shortfall = replot_prefix_capacity(no_journal);
    require(shared_shortfall.size() == 1 && shared_shortfall.front().find("9 more bytes") != std::string::npos,
        "recovery space on one filesystem did not include both directory reservations");
    no_journal.private_job_allocations = {1, 2};
    auto const direct_shortfall = replot_prefix_capacity(no_journal);
    require(direct_shortfall.size() == 1 && direct_shortfall.front().find("12 more bytes") != std::string::npos,
        "direct migration did not charge one private preparation per destination on the shared filesystem");
    auto oversized = input;
    oversized.review.batches = {{0, 0, 0, 2, 120, 0, 0, 0}};
    oversized.review.reclaim_before_bytes = 32;
    oversized.inventory.plots[0].identity.allocated_bytes = UINT64_MAX;
    oversized.inventory.plots[1].identity.allocated_bytes = 32;
    require(replot_prefix_capacity(oversized, {}, {}, &early).empty() && early == std::vector<std::vector<uint64_t>>{{1}},
        "an oversized earlier source hid a later legal indivisible predelete candidate");
    oversized.inventory.plots[0].identity.allocated_bytes = 16;
    oversized.inventory.plots[1].identity.allocated_bytes = UINT64_MAX;
    oversized.inventory.plots.push_back(oversized.inventory.plots[0]);
    oversized.review.sources.push_back(2); oversized.review.batches[0].sources = 3;
    require(replot_prefix_capacity(oversized, {}, {}, &early).empty() && early == std::vector<std::vector<uint64_t>>{{0, 2}},
        "a later fitting candidate lost remaining predelete allowance after an overflowing source");
    auto fragmented = input; fragmented.review.space[0].free_bytes = 112;
    fragmented.review.batches = {{0, 0, 0, 2, 64, 32, 0, 0}, {0, 1, 2, 0, 64, 32, 0, 0}};
    auto exact_projection = [&](size_t batch, std::map<std::string, uint64_t> const& available, std::span<uint64_t const> prospective)
    {
        auto expected = fragmented.review.space[0].free_bytes - fragmented.review.space[0].metadata_allowance_bytes;
        if (!batch)
        {
            for (auto source : prospective) expected += fragmented.inventory.plots.at(size_t(source)).identity.allocated_bytes;
            require(available.at("output-fs") == expected, "an alternative trial retained credit from an earlier rejected source");
            return std::find(prospective.begin(), prospective.end(), uint64_t(1)) != prospective.end();
        }
        for (auto const& plot : fragmented.inventory.plots) expected += plot.identity.allocated_bytes;
        expected -= fragmented.review.batches[0].final_bound_bytes;
        require(available.at("output-fs") == expected, "chosen trial release was credited more than once across the ready prefix");
        return true;
    };
    require(replot_prefix_capacity(fragmented, exact_projection, {"output-fs"}, &early).empty() &&
        early == std::vector<std::vector<uint64_t>>{{1}, {}}, "prefix admission did not retain only its feasible alternative predelete set");
}

void replot_source_selection(fs::path const& directory)
{
    using namespace grow_controller_test;
    auto parse = [](std::initializer_list<char const*> options)
    {
        std::vector<char*> command; for (auto option : options) command.push_back(const_cast<char*>(option));
        return pos2gpu::parse_group_options(int(command.size()), command.data(), "plan");
    };
    auto const options = parse({"plan", "destination", "--replot", "inventory.plan", "--replot-source-root", "old",
        "--replot-exclude-root", "protected", "--replot-max-source-files", "2", "--replot-max-source-bytes", "32",
        "--farm-adapter", "chia", "--chia-root", "config", "--chia-executable", "chia"});
    require(options.replot_source_roots == std::vector<fs::path>{fs::absolute("old")} &&
        options.replot_exclude_roots == std::vector<fs::path>{fs::absolute("protected")} &&
        options.replot_max_source_files == 2 && options.replot_max_source_bytes == 32 &&
        options.farm_adapter_set && options.chia_root_set && options.chia_executable_set && !options.farming_profile_set,
        "replot source selection or explicit local connection options changed");
    auto reject = [&](std::initializer_list<char const*> inputs)
    {
        bool rejected = false; try { (void)parse(inputs); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, "replot source selection accepted an unrelated action or empty limit");
    };
    reject({"plan", "destination", "--replot-max-source-files", "2"});
    reject({"plan", "destination", "--replot", "inventory.plan", "--replot-max-source-bytes", "0"});
    reject({"plan", "--metadata-only", "saved.plan", "--replot-source-root", "unread"});
    farm::FarmInventory inventory;
    farm::InventoryRoot first, second; first.path = file_io::path_text(directory / "old"); second.path = file_io::path_text(directory / "protected");
    inventory.roots = {first, second}; inventory.plots.resize(3);
    inventory.plots[0].root = 0; inventory.plots[0].identity.allocated_bytes = UINT64_MAX;
    inventory.plots[1].root = 0; inventory.plots[1].identity.allocated_bytes = 32;
    inventory.plots[2].root = 1; inventory.plots[2].identity.allocated_bytes = 16;
    for (auto& plot : inventory.plots) plot.workload_id = "shared-reader";
    Arguments args;
    require(replot_source_roots(args, inventory) == std::vector<bool>{true, true}, "default replot selection no longer includes all inventoried roots");
    args.replot_source_roots = {directory / "old" / ""};
    require(replot_source_roots(args, inventory) == std::vector<bool>{true, false}, "source root selector did not normalize like native inventory roots");
    args.replot_source_roots.clear(); args.replot_exclude_roots = {directory / "protected"};
    require(replot_source_roots(args, inventory) == std::vector<bool>{true, false}, "excluded source root remained eligible");
    args.replot_source_roots = args.replot_exclude_roots;
    bool rejected = false; try { (void)replot_source_roots(args, inventory); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "conflicting source-root include/exclude selectors were accepted");
    args.replot_source_roots = {directory / "unknown"};
    rejected = false; try { (void)replot_source_roots(args, inventory); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "source selector accepted an unreviewed root");
    args.replot_max_source_files = 2; args.replot_max_source_bytes = 32;
    require(limit_replot_sources(args, inventory, {0, 1, 2}) == std::vector<uint64_t>{1},
        "source byte limit split an old file, overflowed, or hid a later fitting source");
    args.replot_max_source_files = 1; args.replot_max_source_bytes = 0;
    require(limit_replot_sources(args, inventory, {2, 1}) == std::vector<uint64_t>{2}, "source file limit changed ranked order");
    require(replot_inventory_counts(inventory).front().count == inventory.plots.size(),
        "limiting retirement sources removed protected entries from farm resource accounting");
    auto const protected_root = directory / "protected";
    fs::create_directories(protected_root / "nested");
    auto const alias = directory / "protected-alias"; fs::create_directory_symlink(protected_root, alias);
    std::array<fs::path, 1> excluded{protected_root}; FarmingPathExclusions exclusions(excluded);
    require(exclusions.contains(protected_root) && exclusions.contains(alias / "nested/old.plot") &&
        !exclusions.contains(directory / "protected-other"),
        "destination exclusions missed a descendant/alias or matched only a string prefix");
    FilePlacement share;
    share.pool = FilePlacement::Pool::mergerfs;
    share.backing_directories = {directory / "other", directory};
    require(exclusions.excludes_backing(share) && !FarmingPathExclusions{}.excludes_backing(share),
        "unknown pool placement must respect explicit exclusions");
    share.identified = true;
    require(!exclusions.excludes_backing(share) && exclusions.excludes_backing(share, "protected/nested/old.plot") &&
        !exclusions.excludes_backing(share, "other/old.plot"), "pooled source exclusions lost the relative path");
    share.backing_directories.push_back(alias);
    require(exclusions.excludes_backing(share) && !exclusions.excludes_directory(directory / "other"),
        "a protected pool branch must only disqualify affected destinations and scratch");
#ifdef __linux__
    farm::inventory_detail::RootHandle mount(directory);
    auto const id = farming_mount_id(mount.handle.fd);
    require(id.has_value(), "cannot identify test mount");
    FarmingDestinationDiscovery discovery;
    discovery.identities.emplace(directory, farming_directory_identity(directory));
    discovery.mount_ids.emplace(directory, *id);
    require_discovered_mount(directory, discovery.selection(directory));
    for (bool replace_mount : {true, false})
    {
        auto selection = discovery.selection(directory);
        if (replace_mount) ++selection.second;
        else selection.first = farming_directory_identity(protected_root);
        bool refused = false;
        try { require_discovered_mount(directory, selection); }
        catch (std::runtime_error const&) { refused = true; }
        require(refused, "replaced mount or directory reached farming admission");
    }
#endif
}

void replot_review_options(fs::path const& directory)
{
    auto parse = [](std::string_view action, std::vector<std::string> options)
    {
        options.insert(options.begin(), "xchplot2"); std::vector<char*> command;
        for (auto& option : options) command.push_back(option.data());
        return pos2gpu::parse_group_options(int(command.size()), command.data(), action);
    };
    auto reject = [&](std::string_view action, std::vector<std::string> options)
    {
        bool rejected = false; try { (void)parse(action, std::move(options)); } catch (std::exception const&) { rejected = true; }
        require(rejected, "migration review/display options accepted an unrelated mode or profile");
    };
    auto const profile = directory / "resource-only.json", origin = directory / "migration.plan", ordinary = directory / "ordinary.plan";
    { std::ofstream file(profile); file << "{\"farm_resources\":{}}\n"; }
    { std::ofstream file(origin); file << "ordinary-group-replot-review-v1\n"; }
    { std::ofstream file(ordinary); file << "ordinary-group-farming-plan\n"; }
    auto const resource_only = parse("plan", {"destination", "--replot", "inventory.plan", "--harvester", profile.string(), "--compute", "off"});
    require(resource_only.farming_profile_set && !resource_only.farming_profile,
        "resource-only migration input invented an ordinary reader calibration");
    require(!resource_only.replot_verification && grow_controller_test::requested_replot_verification(resource_only).mode == ReplotVerificationMode::structural,
        "new migration review did not default to structural verification");
    auto sampled = parse("plan", {"destination", "--replot", "inventory.plan", "--replot-verification", "sampled", "--compute", "off"});
    require(grow_controller_test::requested_replot_verification(sampled) == ReplotVerification{ReplotVerificationMode::sampled, 1, 0},
        "sampled policy did not default to the initial group");
    auto periodic = parse("plan", {"destination", "--replot", "inventory.plan", "--replot-verification", "sampled",
        "--replot-proof-first-groups", "0", "--replot-proof-every-groups", "7", "--compute", "off"});
    require(grow_controller_test::requested_replot_verification(periodic) == ReplotVerification{ReplotVerificationMode::sampled, 0, 7},
        "explicit periodic-only sample schedule was changed");
    reject("plan", {"destination", "--replot", "inventory.plan", "--replot-verification", "sampled", "--replot-proof-first-groups", "0"});
    reject("plan", {"destination", "--replot", "inventory.plan", "--replot-verification", "strict", "--replot-proof-every-groups", "7"});
    reject("plan", {"destination", "--replot", "inventory.plan", "--replot-proof-first-groups", "1"});
    reject("plan", {"destination", "--replot", "inventory.plan", "--replot-verification", "unknown"});
    reject("plan", {"destination", "--replot", "inventory.plan", "--replot-verification", "sampled", "--replot-proof-first-groups", "18446744073709551616"});
    for (auto const* command : {"plan", "fill"})
    {
        reject(command, {"--from-plan", ordinary.string(), "--replot-verification", "structural"});
        auto const replay = parse(command, {"--from-plan", origin.string(), "--replot-verification", "strict", "--compute", "off"});
        require(!replay.replot && replay.replot_verification == "strict",
            "saved migration lost its verification constraint or became a new job");
    }
    reject("plan", {"--status", origin.string(), "--replot-verification", "structural"});
    reject("plan", {"destination", "--harvester", profile.string()});
    reject("plan", {"--from-plan", ordinary.string(), "--harvester", profile.string()});
    auto const saved = parse("plan", {"--from-plan", origin.string(), "--harvester", profile.string(), "--compute", "off"});
    require(!saved.farming_profile, "saved migration did not reuse resource-only profile semantics");
    {
        ReplotReview review; review.memory_limit_bytes = saved.max_ram;
        auto fresh = saved; fresh.from_plan.clear();
        require(grow_controller_test::replot_review_options(fresh, review).destination_temp == "on",
            "fresh migration discarded its selected default destination scratch");
        auto restored = grow_controller_test::replot_review_options(saved, review);
        require(restored.destination_temp == "off" && restored.temporary.empty(),
            "new scratch default widened a legacy migration review");
        auto local = saved; local.replot_local_destination_temp = "hdd";
        require(grow_controller_test::replot_review_options(local, review).destination_temp == "hdd",
            "private migration recovery lost its selected destination policy");
        auto disabled = local; disabled.destination_temp = "off"; disabled.destination_temp_set = true;
        require(grow_controller_test::replot_review_options(disabled, review).destination_temp == "off",
            "private recovery overrode an explicit destination scratch selection");
        review.owned_roots.push_back({directory.string()});
        review.scratch_directories.push_back((directory / "reviewed-scratch").string());
        restored = grow_controller_test::replot_review_options(local, review);
        require(restored.destination_temp == "off" && restored.temporary == std::vector<fs::path>{directory / "reviewed-scratch"},
            "new scratch default replaced the migration's reviewed temporary directories");
        auto explicit_policy = saved; explicit_policy.destination_temp = "on"; explicit_policy.destination_temp_set = true;
        restored = grow_controller_test::replot_review_options(explicit_policy, review);
        require(restored.destination_temp == "on" && restored.temporary.empty(),
            "saved migration option restoration discarded an explicit scratch policy");
    }
    for (auto const* resource_input : {"{\"schema\":1,\"resources\":[],\"workloads\":[]}",
        "{\"schema_version\":1,\"kind\":\"farm-inventory\",\"farm_resources\":{}}"})
    {
        { std::ofstream file(profile); file << resource_input << '\n'; }
        auto const migration = parse("plan", {"destination", "--replot", "inventory.plan", "--harvester", profile.string(), "--compute", "off"});
        auto const restored = parse("plan", {"--from-plan", origin.string(), "--harvester", profile.string(), "--compute", "off"});
        require(!migration.farming_profile && !restored.farming_profile, "raw resources or inventory wrapper invented an ordinary reader profile");
        reject("plan", {"destination", "--harvester", profile.string()});
        reject("plan", {"--from-plan", ordinary.string(), "--harvester", profile.string()});
    }
    FarmingProfile reader; reader.config.harvester_cores = 1;
    std::ostringstream combined; write_farming_profile_json(combined, reader);
    auto combined_text = combined.str(); combined_text.pop_back(); combined_text += ",\"farm_resources\":{}}";
    { std::ofstream file(profile); file << combined_text << '\n'; }
    auto const declared_reader = parse("plan", {"destination", "--replot", "inventory.plan", "--harvester", profile.string(), "--compute", "off"});
    require(declared_reader.farming_profile && declared_reader.farming_profile->config.harvester_cores == reader.config.harvester_cores,
        "combined top-level ordinary model inputs were ignored during migration");
    { std::ofstream file(profile); file << "{\"farm_resources\":{},\"farming_profile\":{\"schema_version\":1,\"model\":\"wrong\"}}\n"; }
    reject("plan", {"destination", "--replot", "inventory.plan", "--harvester", profile.string()});
    for (auto const* ordinary_input : {"{\"farm_resources\":{},\"schema_version\":1,\"model\":\"wrong\"}",
        "{\"farm_resources\":{},\"schema_version\":1}"})
    {
        { std::ofstream file(profile); file << ordinary_input << '\n'; }
        reject("plan", {"destination", "--replot", "inventory.plan", "--harvester", profile.string()});
    }
    { std::ofstream file(profile); file << "{\"resource_preparation\":{}}\n"; }
    reject("plan", {"destination", "--replot", "inventory.plan", "--harvester", profile.string()});
    auto const status = parse("fill", {"--status", origin.string(), "--json"});
    require(status.replot_status && status.from_plan == origin && !status.automatic_compute && !status.farming_profile &&
        status.chia_root.empty() && status.chia_executable.empty(), "migration status initialized local farming or compute services");
    reject("plan", {"--status", origin.string(), "--harvester", "unread-profile"});
    reject("plan", {"--status", origin.string(), "--metadata-only"});
    auto const ordinary_status = parse("plan", {"--status", ordinary.string()});
    require(ordinary_status.replot_status && ordinary_status.from_plan == ordinary && !ordinary_status.automatic_compute,
        "ordinary status initialized services or lost its selector");
    reject("plan", {"--revalidate", "--from-plan", origin.string()});
    reject("fill", {"--revalidate", "--from-plan", origin.string(), "--harvester", profile.string(), "--save-plan", "next.plan"});
}

void replot_destination_namespace(fs::path const& root)
{
    using namespace grow_controller_test; using namespace group_grow::farm;
    auto const destination = root / "replot-namespace", empty = root / "replot-empty";
    fs::create_directory(destination); fs::create_directory(empty);
    Arguments args; args.max_ram = 512 * mib;
    std::array<fs::path, 1> roots{destination};
    auto catalog = scan_farm_inventory(roots, replot_inventory_limits(args));
    replot_destination_coverage(args, catalog, empty, {});
    auto const file = destination / "opaque-farm-data";
    { std::ofstream out(file, std::ios::binary); out << "protected existing data"; }
    auto reject = [&](auto operation, char const* message)
    { bool failed = false; try { operation(); } catch (std::runtime_error const&) { failed = true; } require(failed, message); };
    reject([&] { replot_destination_coverage(args, catalog, destination, {}); },
        "migration accepted existing destination data omitted from inventory");
    catalog = scan_farm_inventory(roots, replot_inventory_limits(args));
    replot_destination_coverage(args, catalog, destination, {});
    { std::ofstream out(file, std::ios::app); out << " changed"; }
    reject([&] { replot_destination_coverage(args, catalog, destination, {}); },
        "migration accepted a changed inventoried destination object");
    catalog = scan_farm_inventory(roots, replot_inventory_limits(args));
    auto const metadata = destination / "explicit-inventory-input";
    { std::ofstream out(metadata, std::ios::binary); out << "typed caller-validated catalog fixture"; }
    std::array<ReplotMetadataFile, 1> supplied{{{metadata, stream_state::stamp(metadata)}}};
    replot_destination_coverage(args, catalog, destination, supplied, &catalog);
    require(catalog.plots.size() == 2 && replot_nonplot(catalog.plots.back()),
        "explicit typed metadata failed to retain a protected native-stamped observation");
    replot_destination_coverage(args, catalog, destination, {});
    { std::ofstream out(metadata, std::ios::app); out << " stale"; }
    reject([&] { replot_destination_coverage(args, catalog, destination, supplied); },
        "changed metadata received an unverified destination exemption");

    auto const child = destination / "child"; fs::create_directory(child);
    auto const child_file = child / "opaque"; { std::ofstream out(child_file); out << "child data"; }
    std::array<fs::path, 2> nested{child, destination}; catalog = scan_farm_inventory(nested, replot_inventory_limits(args));
    replot_destination_coverage(args, catalog, destination, {});
    auto const child_input = child / "profile.json"; { std::ofstream out(child_input); out << "typed input"; }
    reject([&] { replot_destination_coverage(args, catalog, destination, {}); },
        "parent destination ignored an unreviewed file under a selected child");
    std::array<ReplotMetadataFile, 1> child_metadata{{{child_input, stream_state::stamp(child_input)}}};
    ReplotDestinationCoverage coverage(replot_inventory_limits(args), catalog, child_metadata);
    coverage.check(destination, &catalog);
    auto const recorded_size = catalog.plots.size();
    coverage.check(child, &catalog);
    coverage.check_metadata();
    require(!coverage.local && catalog.plots.size() == recorded_size && coverage.catalog.size() == recorded_size,
        "nested destination coverage duplicated or lost a newly recorded input");
    require(catalog.plots.back().root == 0 && catalog.plots.back().relative_path == "profile.json" && replot_nonplot(catalog.plots.back()),
        "new typed metadata did not retain its most specific inventory root");
    replot_destination_coverage(args, catalog, destination, {});

    auto duplicate = catalog; auto row = duplicate.plots.back(); row.root = 1; row.relative_path = "child/profile.json";
    duplicate.plots.push_back(row);
    ReplotDestinationCoverage ambiguous(replot_inventory_limits(args), duplicate, {});
    ambiguous.check(empty);
    reject([&] { ambiguous.check(destination); }, "an overlapping root hid a repeated inventory path");
    // Long paths from another drive can fill the complete index even when
    // the relative inventory and each destination fit their grants.
    auto large = catalog; auto distant = destination; distant += "-other";
    for (unsigned i = 0; i < 15; ++i) distant /= std::string(240, 'a');
    large.roots.push_back({file_io::path_text(distant)});
    for (unsigned i = 0; i < 600; ++i)
        large.plots.push_back({large.roots.size() - 1, "entry-" + std::to_string(i)});
    auto tight = args; tight.max_ram = 32 * mib;
    ReplotDestinationCoverage bounded(replot_inventory_limits(tight), large, {});
    require(bounded.local && farm_inventory_memory(large) < bounded.limits.memory_bytes / 2,
        "long-root fixture failed to exercise the bounded destination fallback");
    bounded.check(empty);
    require(bounded.catalog.empty(), "bounded coverage retained unrelated destination paths");
    bounded.check(child);
    require(bounded.catalog.size() == 2, "bounded coverage lost a nested destination or kept its sibling");
    bounded.check(destination);
    require(bounded.catalog.size() == recorded_size, "bounded coverage lost a parent destination or kept a prefix sibling");

    { std::ofstream out(file, std::ios::app); out << "changed again"; }
    reject([&] { coverage.check(destination); }, "reused destination index skipped a changed inventoried object");
    reject([&] { bounded.check(destination); }, "bounded coverage skipped a changed inventoried object");
    { std::ofstream out(child_input, std::ios::app); out << "changed"; }
    reject([&] { coverage.check_metadata(); }, "destination coverage missed a late change to an earlier typed input");
    reject([&] { coverage.check(child); }, "reused destination index skipped a fresh metadata observation");

    auto const writers = root / "reserved-writers"; fs::create_directory(writers);
    FarmingMetadataDirectory private_metadata(writers); private_metadata.create();
    FarmingReplotDirectory private_job(writers, std::string(64, 'e'), true);
    for (auto const& path : {private_metadata.path, private_job.path})
    {
        reject([&] { require_unmanaged_group_directory(path); }, "standalone writer adopted private migration bookkeeping");
        auto fresh = args; fresh.target = path; fresh.plan_only = true;
        reject([&] { (void)farming_arguments(fresh); }, "ordinary farming adopted private migration bookkeeping");
    }
    require(fs::is_empty(private_job.path) && !fs::exists(private_metadata.path / "grow-farm.plan"),
        "reserved destination refusal changed private migration bookkeeping");
    require_unmanaged_group_directory(writers);
    { std::ofstream journal(writers / "grow-replot.plan"); journal << "legacy managed marker"; }
    reject([&] { require_unmanaged_group_directory(writers); }, "legacy migration destination lost its standalone guard");

    for (bool nested : {false, true})
    {
        auto const base = root / (nested ? "legacy-namespace-ancestor" : "legacy-namespace-member");
        auto path = base / ".xchplot2"; if (nested) path /= "lane";
        fs::create_directories(path);
        auto state = farming_format_fixture(6); state.directories.resize(1); state.estimate.destinations.resize(1);
        state.directories[0].directory = file_io::path_text(path); state.directories[0].directory_identity = farming_directory_identity(path);
        state.directories[0].identity_resources = 1;
        auto const body = farming_state_text(state), bytes = body + stream_state::digest(body) + '\n';
        stream_state::atomic_save(path / "grow-farm.plan", bytes, false);
        auto legacy = args; legacy.target = path; legacy.plan_only = true; legacy.destination_temp = "on";
        auto saved = farming_arguments(legacy);
        require(saved.saved && saved.legacy_metadata.value_or(false) && saved.directories.front() == path &&
            legacy.destination_temp == "off" && contents(path / "grow-farm.plan") == std::vector<uint8_t>(bytes.begin(), bytes.end()),
            "legacy saved job under a reserved-name ancestor could not be inspected unchanged");
        reject([&] { require_unmanaged_group_directory(path); }, "standalone writer inherited a legacy job's namespace exception");
        if (!nested)
        {
            auto const moved = root / "relocated-legacy-namespace" / ".xchplot2"; fs::create_directory(moved.parent_path()); fs::rename(path, moved);
            legacy.target = moved; legacy.relocations.emplace_back(path, moved);
            auto relocated = farming_arguments(legacy);
            require(relocated.saved && relocated.relocated.contains(0) && relocated.directories.front() == moved,
                "explicit legacy reserved-name relocation lost its saved authority");
        }
    }
}

void replot_retirement_protocol(fs::path const& root)
{
#ifdef __linux__
    using namespace group_grow::farm;
    auto const base = root / "replot-retirement"; fs::create_directory(base);
    std::string const job(64, 'd');
    auto reject = [](auto operation, char const* message)
    { bool failed = false; try { operation(); } catch (std::runtime_error const&) { failed = true; } require(failed, message); };
    auto write = [](fs::path const& path, std::string const& bytes)
    { std::ofstream out(path, std::ios::binary); out << bytes; require(bool(out), "cannot write retirement fixture"); };
    auto read = [](fs::path const& path)
    { auto bytes = contents(path); return std::string(bytes.begin(), bytes.end()); };
    auto fixture = [&](std::string const& name)
    {
        auto const directory = base / name; fs::create_directories(directory / "nested");
        // The low-level retirement protocol operates on an already-authorized
        // native object. Format eligibility is covered by inventory/controller
        // fixtures; these bytes make accidental substitution easy to detect.
        write(directory / "nested" / "source.plot", "reviewed source bytes");
        std::array<fs::path, 1> roots{directory}; auto inventory = scan_farm_inventory(roots);
        require(inventory.plots.size() == 1, "retirement fixture has an unexpected inventory");
        return inventory;
    };
    auto claim_path = [&](FarmInventory const& inventory)
    { return file_io::native_path(inventory.roots[0].path) / replot_claim_path(job, 0); };
    auto original_path = [](FarmInventory const& inventory)
    { return file_io::native_path(inventory.roots[0].path) / inventory.plots[0].relative_path; };
    std::map<std::string, std::string> bindings;
    auto binding = [&](FarmInventory const& inventory) -> std::string const&
    {
        auto const& root = inventory.roots[0];
        if (!bindings.contains(root.path)) bindings.emplace(root.path, bind_replot_retirement(root, inventory.plots[0], job, 0, {}));
        return bindings.at(root.path);
    };
    auto claim = [&](FarmInventory const& inventory)
    { return claim_replot_source(inventory.roots[0], inventory.plots[0], job, 0, binding(inventory), {}); };
    auto unlink = [&](FarmInventory const& inventory, std::function<void()> gate)
    {
        unlink_replot_claim(inventory.roots[0], inventory.plots[0], job, 0, binding(inventory), {}, gate);
        confirm_replot_retirement(inventory.roots[0], inventory.plots[0], job, 0, binding(inventory));
    };
    auto normal = fixture("normal"); auto const observed = normal.plots[0].identity;
    require(same_inventory_contents(claim(normal), observed) && !fs::exists(original_path(normal)) &&
        read(claim_path(normal)) == "reviewed source bytes", "claim lost or replaced the reviewed source");
    require(same_inventory_contents(claim(normal), observed), "claim could not recover an interrupted rename");
    reject([&] { unlink(normal, [] { throw std::runtime_error("not ready"); }); }, "retirement ignored a fresh readiness refusal");
    require(read(claim_path(normal)) == "reviewed source bytes", "failed readiness removed the claim");
    unsigned gates = 0; unlink(normal, [&] { ++gates; });
    require(gates == 1 && replot_claim_missing(normal.roots[0], normal.plots[0], job, 0), "retirement did not recheck readiness or finish its claim");

    auto changed = fixture("changed-source"); auto const original = original_path(changed);
    fs::rename(original, original.parent_path() / "saved.plot"); write(original, "reviewed source bytes");
    reject([&] { (void)claim(changed); }, "same-byte replacement inode was claimed as the old source");
    require(read(original) == "reviewed source bytes" && fs::exists(original.parent_path() / "saved.plot") &&
        !fs::exists(claim_path(changed)), "source mismatch changed a file");

    auto collision = fixture("claim-collision"); fs::create_directory(claim_path(collision).parent_path());
    require(!::chmod(claim_path(collision).parent_path().c_str(), 0700), "cannot protect fixture claim directory");
    write(claim_path(collision), "unrelated claim");
    reject([&] { (void)claim(collision); }, "claim overwrote a pre-existing file");
    require(read(claim_path(collision)) == "unrelated claim" && read(original_path(collision)) == "reviewed source bytes",
        "claim collision did not preserve both files");

    auto unprotected = fixture("unprotected-claim"); fs::create_directory(claim_path(unprotected).parent_path());
    require(!::chmod(claim_path(unprotected).parent_path().c_str(), 0755), "cannot set fixture claim permissions");
    reject([&] { (void)claim(unprotected); }, "retirement accepted a claim directory accessible to other users");
    require(fs::exists(original_path(unprotected)), "unprotected claim directory lost the original");

    auto alias = fixture("new-hardlink"); fs::create_hard_link(original_path(alias), original_path(alias).parent_path() / "alias.plot");
    reject([&] { (void)claim(alias); }, "source gained a hardlink after review but was still claimed");
    require(fs::exists(original_path(alias)), "hardlink rejection removed the source");
    auto changed_claim = fixture("changed-claim"); (void)claim(changed_claim);
    reject([&] { unlink(changed_claim, [&]
        {
            fs::rename(claim_path(changed_claim), claim_path(changed_claim).parent_path() / "saved-claim");
            write(claim_path(changed_claim), "substituted claim");
        }); }, "claim substituted during live readiness was unlinked");
    require(read(claim_path(changed_claim)) == "substituted claim" &&
        read(claim_path(changed_claim).parent_path() / "saved-claim") == "reviewed source bytes",
        "changed claim did not preserve both native objects");

    auto changed_root = fixture("changed-root"); auto const root_path = file_io::native_path(changed_root.roots[0].path);
    fs::rename(root_path, base / "old-root"); fs::create_directories(root_path / "nested"); write(original_path(changed_root), "new mount contents");
    reject([&] { (void)claim(changed_root); }, "retirement accepted a different root directory");
    require(read(original_path(changed_root)) == "new mount contents" &&
        read(base / "old-root" / "nested" / "source.plot") == "reviewed source bytes", "root mismatch removed a file");

#ifdef GROW_TEST_WRAP_PWRITE
    auto swapped = fixture("rename-substitution");
    // The controller persists the directory binding before it claims the source.
    // Its portable marker installation can itself use renameat2.
    (void)binding(swapped);
    retirement_rename_hook = [&](int parent, char const* name, int, char const*)
    {
        require(!::renameat(parent, name, parent, "saved-before-rename"), "cannot inject source substitution");
        write(original_path(swapped), "substituted source");
    };
    reject([&] { (void)claim(swapped); }, "source substituted between pin and rename was accepted");
    require(!retirement_rename_hook && read(claim_path(swapped)) == "substituted source" &&
        read(original_path(swapped).parent_path() / "saved-before-rename") == "reviewed source bytes",
        "failed native identity check did not preserve both files");

    auto moved_parent = fixture("moved-parent"); auto const moved_root = file_io::native_path(moved_parent.roots[0].path);
    fs::create_directory(moved_root / "other"); write(moved_root / "other" / "source.plot", "unrelated symlink target");
    (void)binding(moved_parent);
    retirement_rename_hook = [&](int, char const*, int, char const*)
    {
        fs::rename(moved_root / "nested", moved_root / "parked");
        fs::create_directory_symlink(moved_root / "other", moved_root / "nested");
    };
    reject([&] { (void)claim(moved_parent); }, "retirement confirmed a rename after the parent was replaced");
    require(!retirement_rename_hook &&
        read(claim_path(moved_parent)) == "reviewed source bytes" &&
        read(moved_root / "other" / "source.plot") == "unrelated symlink target",
        "retirement followed a swapped ancestor instead of its pinned parent");
    fs::remove(moved_root / "nested"); fs::rename(moved_root / "parked", moved_root / "nested");
    (void)claim(moved_parent); unlink(moved_parent, [] {});
    require(read(moved_root / "other" / "source.plot") == "unrelated symlink target", "retirement deleted through a substituted ancestor");
#endif

    for (auto const* point : {"replot-source-renamed", "replot-before-unlink", "replot-source-unlinked"})
    {
        auto interrupted = fixture(point); (void)binding(interrupted);
        auto const child = ::fork(); require(child >= 0, "cannot fork retirement recovery fixture");
        if (!child)
        {
            ::setenv("XCHPLOT2_GROW_FAILPOINT", point, 1);
            (void)claim(interrupted); unlink(interrupted, [] {}); std::_Exit(1);
        }
        int status = 0;
        require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "retirement missed its injected durability boundary");
        bool const removed = std::string_view(point) == "replot-source-unlinked";
        require(!fs::exists(original_path(interrupted)) &&
            replot_claim_missing(interrupted.roots[0], interrupted.plots[0], job, 0) == removed,
            "retirement recovery confused claimed and removed sources");
        if (!removed)
        {
            require(same_inventory_contents(claim(interrupted), interrupted.plots[0].identity), "interrupted claim lost its native identity");
            unsigned fresh = 0; unlink(interrupted, [&] { ++fresh; });
            require(fresh == 1, "recovered retirement skipped its fresh readiness check");
        }
        require(replot_claim_missing(interrupted.roots[0], interrupted.plots[0], job, 0), "retirement recovery left a source behind");
    }
#else
    (void)root;
#endif
}

void farming_saved_reads(fs::path const& root)
{
    using namespace grow_controller_test;
    // Interleaved directories and earlier cohorts can reuse a family
    // number. Compare a shared scan with independent derivations, including
    // a disabled table and a small table with frequent evictions.
    auto farm = farming_format_fixture(8);
    farm.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    auto const keys = saved_farming_keys(farm);
    for (unsigned bytes : {0, 512, 65536})
    {
        FarmingScanFamilies scan(keys, bytes);
        for (unsigned lane = 0; lane < 6; ++lane)
        {
            FarmingDirectory directory;
            directory.identity_resources = 3; directory.identity_resource = lane / 2;
            directory.layout.resource_lanes = 2; directory.layout.resource_rank = lane % 2;
            directory.layout.collection_slots = 4; directory.layout.collection_bits = 2;
            directory.cohorts.push_back(farming_cohort(farm, directory, 0));
            directory.layout_first = 6;
            directory.identity_epoch = 1;
            directory.layout.collection_base = 17;
            directory.grant_config = farm.config;
            if (lane == 2) directory.grant_config->strength = 3;
            if (lane == 4) directory.grant_config->k = 22;
            FarmingLaneIdentities identities(scan, farm, directory);
            for (uint64_t file : {1, 4, 7, 0, 6, 11, 9, 2, 1})
            {
                auto const expected = farming_identity(keys, farm, directory, file);
                std::bitset<256> present;
                require(!identities.candidate(file, present), "empty inventory selected a candidate");
                present.set(expected.params.get_meta_group());
                auto const* found = identities.candidate(file, present);
                require(found, "farm scan skipped a possible matching collection");
                same_identity(expected, *found);
            }
        }
    }
    auto reject = [](auto operation, char const* message)
    {
        bool rejected = false;
        try { operation(); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, message);
    };
    auto const state = farming_format_fixture(5);
    auto const plan = farming_state_text(state), preview = farming_preview_text(state, {}, {}, {});
    for (auto const& body : {plan, preview})
    {
        auto const path = root / (body == plan ? "bounded-farming-plan" : "bounded-farming-preview");
        auto const saved = body + stream_state::digest(body) + '\n';
        stream_state::atomic_save(path, saved);
        require(read_farming_state(path, mib).body == body, "bounded farming read changed canonical bytes");
        if (body == plan) require(load_farming_state(path, mib).job_id == state.job_id,
            "bounded private farming read changed its identity");
        else require(farming_state_text(load_farming_preview(path, mib).preview.state, true) == farming_state_text(state, true),
            "bounded preview read changed its managed layout");
        stream_state::atomic_save(path, saved.substr(0, saved.size() - 1));
        reject([&] { (void)read_farming_state(path, mib); }, "farming read accepted truncated checksum bytes");
        stream_state::atomic_save(path, saved + "extra");
        reject([&] { (void)read_farming_state(path, mib); }, "farming read accepted trailing checksum bytes");
        stream_state::atomic_save(path, saved);
        reject([&] { (void)read_farming_state(path, 16); }, "farming read ignored its read budget");
    }
}

void farming_compatibility_format(fs::path const& root)
{
    using namespace grow_controller_test;
    // Standalone host planning cannot link the reference codec. Compare
    // its projected chunk limits with the writer for every group size.
    for (unsigned members = 1; members <= UINT16_MAX; ++members)
    {
        auto const center = gsz_expected_for_g(members);
        auto const rice = gsz_rice_k_for_g(members);
        auto const limit = std::ldexp(1.0L, rice) * (63 - rice);
        FarmingConfig config;
        for (auto k : pos2gpu::plot_format::sizes)
        {
            config.k = k;
            auto const bytes = farming_detail::member_bytes(config) * members / PlotGroupFile::getChunkCountForK(k);
            require(farming_detail::shape(config, members) == (std::abs(bytes - center) < limit),
                "planner's modeled chunk limit differs from the group writer");
        }
    }
    {
        FarmingState farm;
        auto& c = farm.config;
        c.filter_bits = 8; c.future_filter_bits = 7;
        c.collection_order = FarmingCollectionOrder::consecutive;
        c.objective = FarmingObjective::automatic;
        auto& d = farm.directories.emplace_back();
        d.storage.known_device = true;
        d.storage.capacity_bytes = 20000000000000ull;
        farm.estimate = farming_plan(c, {d.storage});
        d.layout = farm.estimate.destinations.front();
        auto report = FarmingStandbyReport(farm);
        auto const& disk = report.disks.at(0);
        // The seven-bit forecast leaves 128 mutually exclusive indices.
        // They occupy eight of sixteen windows now, and all eight later.
        require(d.layout.files == 128 && disk.current.quiet == 0.5L && disk.forecast.quiet == 0 &&
            report.summary().find("1 group lookup per storage resource") != std::string::npos &&
            report.strength_comparison().find("strength 3") != std::string::npos && c.strength == 2,
            "standby report lost the forecast filter or changed the requested strength");
        DashboardFrame frame;
        report.add_to(frame, true);
        require(frame.rows[DashboardFrame::farm].size() == 2 &&
            frame.rows[DashboardFrame::farm][0].detail == report.summary(),
            "farm view omitted the policy or requested strength comparison");
        c.group_members_override = 633;
        farm.estimate = farming_plan(c, {d.storage});
        d.layout = farm.estimate.destinations.front();
        auto const fixed = FarmingStandbyReport(farm).disks.at(0);
        require(d.layout.files == 32 && fixed.current.quiet == 0.875L && fixed.forecast.quiet == 0.75L,
            "standby report ignored a fixed group size");
        c.group_members_override = 0;
        d.storage.capacity_bytes = 2000000000000ull;
        c.objective = FarmingObjective::latency;
        d.layout = farming_plan(c, {d.storage}).destinations.front();
        d.grant_config = c;
        limit_planned_farming_grant(d, {});
        require(d.layout.group_members < 71 && d.grant_config->group_members_override == d.layout.group_members,
            "live fill expanded latency-sized groups to the old HDD target");
    }
    auto reject = [](auto operation, char const* message)
    {
        bool rejected = false;
        try { operation(); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, message);
    };
    {
        auto state = farming_format_fixture(6);
        auto const original = farming_state_text(state);
        require(parse_farming_state(original).format() == "pos2-1.0", "legacy farm format changed");
        state.plot_format = pos2gpu::plot_format::current;
        auto const tagged = farming_state_text(state);
        require(tagged != original && farming_state_schema(state) == 14 &&
            farming_state_text(parse_farming_state(tagged)) == tagged, "new farm did not preserve its plot format");
        state.plot_format = "example-9";
        auto const other = farming_state_text(state);
        reject([&] { (void)parse_farming_state(other); }, "a different plot format was accepted for recovery");
        auto const inspected = parse_farming_state(other, mib, FarmingStateLoad::metadata_only);
        require(!inspected.supported_format() && inspected.format() == "example-9" &&
            farming_state_text(inspected) == other, "inspection changed a farm's plot format");
        auto malformed = tagged;
        malformed.insert(malformed.find("pos2-1.0"), "/");
        reject([&] { (void)parse_farming_state(malformed, mib, FarmingStateLoad::metadata_only); },
            "malformed format name was accepted during inspection");
    }
    for (unsigned version : {3u, 4u, 5u, 6u})
    {
        auto state = farming_format_fixture(version);
        auto const original = farming_state_text(state);
        require(farming_state_text(parse_farming_state(original)) == original,
            "farming compatibility changed canonical saved bytes");
        state.producer_build = std::string(64, 'e');
        auto const foreign = farming_state_text(state);
        if (version < 6)
        {
            bool refused = false;
            try { (void)parse_farming_state(foreign); }
            catch (LegacyFarmingPlanBuildError const& error)
            { refused = error.producer_build == state.producer_build; }
            require(refused, "legacy recovery lost its exact-build guard or original producer diagnostic");
        }
        else require(farming_state_text(parse_farming_state(foreign)) == foreign,
            "compatible farming plan did not preserve foreign producer provenance");
        auto inspected = parse_farming_state(foreign, mib, FarmingStateLoad::metadata_only);
        require(inspected.version == version && inspected.producer_build == state.producer_build &&
            farming_state_text(inspected) == foreign, "metadata inspection migrated a legacy revision");
        auto const path = root / ("foreign-farming-v" + std::to_string(version));
        stream_state::atomic_save(path, foreign + stream_state::digest(foreign) + '\n');
        auto const before = contents(path);
        require(load_farming_state(path, mib, FarmingStateLoad::metadata_only).producer_build == state.producer_build &&
            contents(path) == before, "metadata inspection changed its private source");
        if (version >= 5)
        {
            Arguments args; args.command = "plan"; args.metadata_only = args.plan_only = args.json = true;
            args.manifest = path; args.max_ram = mib;
            struct Capture
            {
                std::ostringstream text; std::streambuf* previous = std::cout.rdbuf(text.rdbuf());
                ~Capture() { std::cout.rdbuf(previous); }
            };
            auto const report = [&]
            {
                Capture capture; require(print_farming_metadata(args) == 0, "metadata report failed");
                return capture.text.str();
            }();
            auto const json = profile_detail::JsonReader(report).read();
            require(profile_detail::boolean(*profile_detail::field(json, "metadata_only")) &&
                !profile_detail::boolean(*profile_detail::field(json, "live_readiness_checked")) &&
                profile_detail::boolean(*profile_detail::field(json, "plan_compatible")) == (version >= 6) &&
                report.find(state.seed) == report.npos && report.find(state.farmer) == report.npos &&
                contents(path) == before, "metadata report exposed keys, changed its source or claimed live readiness");
        }
        auto preview_state = state;
        preview_state.profile_json.clear(); // The legacy format fixture uses opaque profile bytes.
        auto const preview = farming_preview_text(preview_state, {}, {}, {});
        if (version < 6)
            reject([&] { (void)parse_farming_preview(preview); }, "legacy preview recovery accepted a foreign producer build");
        require(parse_farming_preview(preview, mib, FarmingStateLoad::metadata_only).state.producer_build == state.producer_build,
            "metadata inspection could not read a foreign-build preview");
    }
    auto const state = farming_format_fixture(6);
    auto replace = [&](std::string const& from, std::string const& to)
    {
        auto text = farming_state_text(state); auto const at = text.find(from);
        require(at != text.npos, "missing compatibility fixture field"); text.replace(at, from.size(), to); return text;
    };
    for (auto const& text : {replace("ordinary-group-farming-v6", "ordinary-group-farming-v7"),
        replace(farming_model_identity, "unknown-farming-model"),
        replace(farming_key_derivation_identity, "unknown-farming-key-derivation")})
        for (auto mode : {FarmingStateLoad::recovery, FarmingStateLoad::metadata_only})
            reject([&] { (void)parse_farming_state(text, mib, mode); },
                "unsupported farming compatibility was accepted for recovery or inspection");
    auto partial = state; partial.directories.back().storage.opaque_backing = true;
    auto encoded = farming_state_text(partial); auto reopened = parse_farming_state(encoded);
    require(encoded.starts_with(farming_storage_schema_prefix) && farming_state_schema(reopened) == 11 &&
        reopened.version == state.version && reopened.directories.back().storage.opaque_backing &&
        std::string_view(farming_state_model(reopened)) != farming_state_model(state) &&
        std::string_view(farming_state_keys(reopened)) == farming_state_keys(state) && farming_state_text(reopened) == encoded,
        "partial storage lost its schema, model, key schedule, or canonical bytes");
    auto mislabeled = encoded;
    mislabeled.replace(0, farming_storage_schema_prefix.size(), "ordinary-group-farming-v");
    std::string_view const model = farming_state_model(partial);
    mislabeled.replace(mislabeled.find(model), model.size(), farming_state_model(state));
    reject([&] { (void)parse_farming_state(mislabeled); },
        "a historical schema and model accepted the new opaque storage field");
    auto numeric = farming_state_text(state);
    auto const key_end = numeric.find(farming_key_derivation_identity) + std::string_view(farming_key_derivation_identity).size() + 1;
    numeric.replace(key_end, numeric.find('\n', key_end) - key_end, " 0 0 0");
    for (auto mode : {FarmingStateLoad::recovery, FarmingStateLoad::metadata_only})
        reject([&] { (void)parse_farming_state(numeric, mib, mode); },
            "unsupported numeric representation was normalized during recovery or inspection");
    auto changed = state; changed.producer_build = std::string(64, 'f');
    require(!valid_farming_extent_revision(state, changed), "farming revision rewrote its producer provenance");
    for (bool opaque : {false, true}) {
        auto numbered = state;
        numbered.config.collection_order = FarmingCollectionOrder::consecutive;
        numbered.config.collection_override = 254;
        numbered.directories.front().storage.opaque_backing = opaque;
        for (auto& d : numbered.directories) {
            d.layout.collection_base = 254;
            d.layout.consecutive_collections = true;
            d.layout.collection_offset = 1;
        }
        auto const body = farming_state_text(numbered);
        auto const restored = parse_farming_state(body);
        require(farming_state_schema(restored) == 12 && farming_state_text(restored) == body &&
            restored.directories.front().layout.collection(0) == 255 && restored.directories.front().layout.collection(1) == 0 &&
            std::string_view(farming_state_keys(restored)) != farming_state_keys(state),
            "saved starting collection lost its offset, wrapping, or identity on reload");
        for (auto objective : {FarmingObjective::automatic, FarmingObjective::idle, FarmingObjective::latency})
        {
            auto policy = numbered;
            policy.config.objective = objective;
            policy.config.standby_seconds = 1200;
            policy.config.wake_ms = 350;
            auto const text = farming_state_text(policy);
            auto const saved = parse_farming_state(text);
            require(farming_state_schema(saved) == 13 && farming_state_text(saved) == text &&
                saved.config == policy.config && saved.directories.front().layout == restored.directories.front().layout &&
                std::string_view(farming_state_keys(saved)) == farming_state_keys(restored),
                "standby settings changed a saved collection assignment or failed to round-trip");
            auto unsupported = text;
            unsupported.replace(unsupported.find(farming_standby_model_identity),
                std::string_view(farming_standby_model_identity).size(), farming_state_model(restored));
            reject([&] { (void)parse_farming_state(unsupported); }, "a standby policy accepted an old farming model");
        }
        auto wrong = numbered;
        wrong.directories.front().layout.consecutive_collections = false;
        wrong.directories.front().layout.collection_offset = 0;
        reject([&] { (void)parse_farming_state(farming_state_text(wrong)); },
            "saved sequential job silently switched one drive to automatic numbering");
    }
}

void farming_joint_forecasts(fs::path const& root, fs::path const& temporary)
{
    using namespace grow_controller_test;
    auto const base = root / "joint-forecasts"; fs::create_directory(base);
    auto save = [&](fs::path const& path, FarmingPreview const& preview)
    { auto text = farming_preview_text(preview); stream_state::atomic_save(path, text + stream_state::digest(text) + '\n'); };
    auto fixture = [&](std::string const& name, char id, FarmingConfig config, uint16_t membership = 1, fs::path const& parent = {})
    {
        auto const directory = (parent.empty() ? base : parent) / name; fs::create_directory(directory);
        FarmingState state; state.job_id.assign(64, id); state.fixed_extent = state.capacity_fill = true;
        state.config = config; state.max_groups = 8; state.max_total_members = 32;
        FarmingDirectory lane; lane.directory = directory.string(); lane.directory_identity = farming_directory_identity(directory);
        lane.filesystem = storage_device(directory).filesystem; lane.capacity_bytes = 64 * mib;
        lane.storage.capacity_bytes = lane.capacity_bytes; lane.storage.resource = 0;
        lane.storage.read_bytes_per_second = 1e12L; lane.storage.read_latency_seconds = 1e-9L; lane.storage.read_concurrency = 1;
        lane.layout.files = lane.layout.families = 1; lane.layout.total_members = membership;
        lane.layout.group_members = config.group_members_override ? config.group_members_override : membership;
        lane.layout.fixed_members = bool(config.group_members_override);
        lane.layout.collection_bits = uint8_t(std::min({8u, farming_filter_bits(config), farming_filter_bits(config, true)}));
        lane.layout.collection_base = config.collection_override; lane.extents = {membership};
        state.estimate.destinations = {lane.layout};
        static_cast<FarmingAssessment&>(state.estimate) = farming_assess(config, {lane.storage}, {lane.layout}, {{membership}});
        require(state.estimate.feasible, "single-job joint fixture is infeasible");
        state.directories.push_back(std::move(lane));
        FarmingProfile profile; profile.config = config; profile.source = "fixture-" + name;
        profile.captured_at = "2026-11-03T00:00:00Z"; profile.host_name = name; set_farming_state_profile(state, profile);
        FarmingPreview preview; preview.state = std::move(state); preview.source_digest.assign(64, 'e');
        preview.source = base / (name + "-private-source");
        auto const path = base / (name + ".plan"); save(path, preview); return path;
    };
    auto options = [&](std::initializer_list<fs::path> paths)
    {
        Arguments args; args.command = "plan"; args.plan_only = args.assess_jobs = true;
        args.assessment_plans.assign(paths); args.max_ram = 64 * mib; return args;
    };
    auto reject = [&](Arguments const& args, char const* message)
    {
        bool rejected = false;
        try { (void)farming_joint_assessment(args); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, message);
    };
    FarmingConfig config; config.k = 18;
    auto const a = fixture("namespace-a", '1', config), b = fixture("namespace-b", '2', config);
    auto const before_a = contents(a), before_b = contents(b);
    auto const separate = farming_joint_assessment(options({a}));
    auto const joint = farming_joint_assessment(options({a, b}));
    require(separate.assessment.feasible && !joint.assessment.feasible &&
        joint.assessment.max_eligible_families_per_resource == 2 && joint.resources == 1 &&
        joint.sources[0].profile_source != joint.sources[1].profile_source &&
        joint.sources[0].saved.digest == read_farming_state(a, 64 * mib).digest &&
        contents(a) == before_a && contents(b) == before_b &&
        fs::is_empty(base / "namespace-a") && fs::is_empty(base / "namespace-b"),
        "joint assessment merged independent families, ignored sharing, compared provenance or wrote files");
    reject(options({a, a}), "joint assessment accepted duplicate summaries");
    auto duplicate = load_farming_preview(b, 64 * mib).preview;
    duplicate.state.job_id = load_farming_preview(a, 64 * mib).preview.state.job_id;
    duplicate.state.revision = 2; duplicate.state.parent_digest.assign(64, 'f');
    auto const duplicate_path = base / "duplicate-job.plan"; save(duplicate_path, duplicate);
    reject(options({a, duplicate_path}), "joint assessment counted revisions of the same job independently");
    auto alias = load_farming_preview(b, 64 * mib).preview;
    alias.state.directories = load_farming_preview(a, 64 * mib).preview.state.directories;
    auto const alias_path = base / "alias.plan"; save(alias_path, alias);
    reject(options({a, alias_path}), "joint assessment accepted duplicate destination aliases");

    config.max_eligible_families_per_resource = 4; config.harvester_cores = config.lookup_workers = 1;
    config.index_seconds_per_entry = 0; config.chain_seconds_per_member = 5;
    auto const cpu_a = fixture("cpu-a", '3', config), cpu_b = fixture("cpu-b", '4', config);
    auto const cpu = farming_joint_assessment(options({cpu_a, cpu_b}));
    require(!cpu.assessment.feasible && cpu.assessment.reason.find("response deadline") != std::string::npos,
        "joint assessment gave each job its own CPU grant");
    auto changed = load_farming_preview(cpu_b, 64 * mib).preview;
    ++changed.state.config.harvester_cores; changed.state.profile_metadata.reset();
    auto const changed_path = base / "different-profile.plan"; save(changed_path, changed);
    reject(options({cpu_a, changed_path}), "joint assessment normalized incompatible saved service profiles");

    config.chain_seconds_per_member = 0.004L; config.reader = FarmingReader::cached;
    config.index_cache_bytes = uint64_t(1) << (config.k - 3);
    FarmingDestination storage; storage.capacity_bytes = 64 * mib;
    FarmingDrivePlan layout; layout.files = layout.total_members = layout.group_members = layout.families = 1;
    layout.collection_bits = uint8_t(std::min({8u, farming_filter_bits(config), farming_filter_bits(config, true)}));
    config.memory_bytes = farming_assess(config, {storage}, {layout}, {{1}}).reader_memory_bytes;
    auto const memory_a = fixture("memory-a", '5', config), memory_b = fixture("memory-b", '6', config);
    auto const shared_memory = farming_joint_assessment(options({memory_a, memory_b}));
    require(!shared_memory.assessment.feasible && shared_memory.assessment.reason.find("working memory") != std::string::npos,
        "joint assessment duplicated the declared cache or reader-memory grant");

    config.reader = FarmingReader::stateless; config.memory_bytes = 512 * mib;
    auto const forecast_a = fixture("offline-a", '7', config, 2), forecast_b = fixture("offline-b", '8', config);
    auto first = load_farming_preview(forecast_a, 64 * mib).preview;
    first.state.directories[0].extents = {1}; save(forecast_a, first);
    auto second = load_farming_preview(forecast_b, 64 * mib).preview;
    second.state.directories[0].extents = {3}; save(forecast_b, second);
    fs::rename(base / "offline-a", base / "offline-a-unavailable");
    auto const offline = farming_joint_assessment(options({forecast_a, forecast_b}));
    require(offline.offline_destinations == 1 && offline.resources == 1 &&
        offline.sources[0].members == 2 && offline.sources[1].members == 3,
        "joint assessment dropped an offline forecast or a larger admitted extent");
    if (!storage_may_overlap(storage_device(base), storage_device(temporary)))
    {
        auto other = fixture("independent", '0', config, 1, temporary);
        auto const mixed = farming_joint_assessment(options({forecast_a, forecast_b, other}));
        require(mixed.resources == 2 && mixed.offline_destinations == 1 &&
            mixed.assessment.max_eligible_families_per_resource == 2,
            "an unavailable directory made two independent observed readers compete");
    }
    config.group_members_override = 2;
    auto const groups_a = fixture("group-size-a", '9', config, 2);
    config.group_members_override = 3; config.objective = FarmingObjective::latency;
    auto const groups_b = fixture("group-size-b", 'a', config, 3);
    require(farming_joint_assessment(options({groups_a, groups_b})).assessment.feasible,
        "joint assessment rejected compatible saved group-size or objective choices");

    config.group_members_override = 0; config.max_eligible_families_per_resource = 2;
    auto const grant_path = fixture("granted", 'b', config), peer_path = fixture("grant-peer", 'c', config);
    auto granted = load_farming_preview(grant_path, 64 * mib).preview;
    granted.state.version = 9; granted.state.policy_revision = granted.state.revision;
    auto& lane = granted.state.directories.front(); lane.grant_config = config; lane.grant_extents = {2, 1};
    save(grant_path, granted);
    fs::rename(base / "granted", base / "granted-offline");
    auto const delegated = farming_joint_assessment(options({grant_path, peer_path}));
    require(farming_joint_assessment(options({grant_path})).assessment.feasible && !delegated.assessment.feasible &&
        delegated.offline_destinations == 1 && delegated.resources == 1 && delegated.sources[0].files == 2 &&
        delegated.sources[0].members == 3 && delegated.assessment.max_eligible_families_per_resource == 3,
        "joint assessment freed an offline job's delegated terminal members or future file");

    config.max_eligible_families_per_resource = 8; config.chain_seconds_per_member = 0.25L;
    auto cohorts = [&](std::string const& name, char id, unsigned version, uint16_t next_members, long double old_cost)
    {
        auto const path = fixture(name, id, config, next_members);
        auto preview = load_farming_preview(path, 64 * mib).preview;
        auto& state = preview.state; state.version = version; state.policy_revision = state.revision;
        auto& d = state.directories.front();
        auto old = farming_cohort(state, d, 0); old.config.k = 28; old.config.chain_seconds_per_member = old_cost;
        old.layout.collection_bits = uint8_t(std::min({8u, farming_filter_bits(old.config), farming_filter_bits(old.config, true)}));
        d.cohorts = {old}; d.layout_first = d.policy_files = 1; d.layout.schedule = 1; d.extents = {1, next_members};
        if (version >= 9) { d.grant_config = config; d.grant_extents = d.extents; }
        auto const ordinary = farming_assess_state(state, {d.extents}, 64 * mib);
        require(ordinary.feasible, "infeasible mixed-cost job fixture");
        static_cast<FarmingAssessment&>(state.estimate) = ordinary; save(path, preview);
        auto single = farming_joint_assessment(options({path})).assessment;
        require(single.feasible && single.response_bound_seconds == ordinary.response_bound_seconds &&
            single.reader_memory_bytes == ordinary.reader_memory_bytes && single.dynamic_work_seconds_per_sp == ordinary.dynamic_work_seconds_per_sp,
            "single-summary assessment changed the source model's historical or current cohort costs");
        return std::pair{path, ordinary};
    };
    auto [current, current_cost] = cohorts("current-cohorts", 'd', 9, 4, 3);
    auto [previous, previous_cost] = cohorts("previous-cohorts", 'e', 8, 4, 3);
    auto [legacy, legacy_cost] = cohorts("legacy-cohorts", 'f', 7, 1, 1.5L);
    auto mixed = farming_joint_assessment(options({legacy, current})).assessment;
    auto reversed = farming_joint_assessment(options({current, legacy})).assessment;
    require(mixed.feasible && reversed.feasible && mixed.reader_memory_bytes == reversed.reader_memory_bytes &&
        std::abs(mixed.dynamic_work_seconds_per_sp - (current_cost.dynamic_work_seconds_per_sp + legacy_cost.dynamic_work_seconds_per_sp)) < 1e-12L &&
        mixed.dynamic_work_seconds_per_sp == reversed.dynamic_work_seconds_per_sp &&
        !farming_joint_assessment(options({previous, current})).assessment.feasible,
        "mixed summaries lost a legacy envelope, inflated current cohort costs, or duplicated harvester capacity");
    auto limited = options({a}); limited.max_ram = 3 * mib;
    require(farming_joint_assessment(limited).planning_memory_bytes <= limited.max_ram,
        "single joint source exceeded its bounded parser/model grant");
    limited.assessment_plans.push_back(b);
    reject(limited, "joint assessment applied --max-host-ram independently to each source");
    auto excessive = first; excessive.state.capacity_fill = false; excessive.state.directories[0].extents.clear();
    excessive.state.directories[0].layout.files = farming_detail::maximum_files + 1;
    excessive.state.directories[0].layout.total_members = farming_detail::maximum_files + 1;
    excessive.state.directories[0].layout.group_members = 1;
    auto const excessive_path = base / "excessive-files.plan"; save(excessive_path, excessive);
    auto tight = options({excessive_path}); tight.max_ram = 3 * mib;
    reject(tight, "joint assessment expanded a large forecast beyond its memory grant");
}

void terminal_publications(fs::path const& directory)
{
    using group_grow::ConstructionCache;
    using group_grow::PoolPublicationHistory;
    using group_grow::TerminalPublication;
    auto const kind = ConstructionCache::Kind::PoolPublication;
    auto const key = stream_state::digest("paid width, concrete resources, authenticated path and physical writers");
    auto wave = [&](unsigned age)
    {
        TerminalPublication w; w.key = key; w.started = 100;
        w.peers = {{1, 100 - age}, {2, 100 - age}, {3, 100 - age}};
        return w;
    };
    auto observe = [&](bool fresh, unsigned age, unsigned tail, unsigned peer_tail)
    {
        ConstructionCache cache(directory, kind); auto w = wave(age);
        require(!w.publish(2, 110) && !w.publish(3, 112) && !w.publish(0, 100 + tail),
            "incomplete terminal cohort supplied a durable publication");
        require(w.publish(1, 100 + peer_tail), "complete terminal cohort lost its peer");
        w.completed(cache, fresh);
    };
    PoolPublicationHistory controller;
    PoolPublicationHistory::Shape shape{28, 2, 3, {}};
    for (unsigned age : {10u, 12u}) { observe(false, age, 29, 16); observe(true, age, 18, 16); }
    auto current = wave(11);
    {
        ConstructionCache cache(directory, kind); std::array<TerminalPublication::Range, 2> ranges;
        auto const prior = current.choice(cache, &ranges);
        require(prior && *prior && ranges[0].low == 29 && ranges[1].high == 18 &&
            controller.final_group_encoded(shape, false, false, 1, 0, prior),
            "earlier durable Fresh failed to improve a Packed terminal decision");
        require(!wave(15).choice(cache), "unobserved peer phase reused terminal duration");
        auto changed = current; changed.key = stream_state::digest("changed grant or writer");
        require(!changed.choice(cache), "terminal timing crossed physical scope");
        require(controller.begin(shape, {1, false, true}, 10), "Packed live publication failed to enroll");
        controller.publish(3, 30, true);
        require(controller.begin(shape, {1, true, true}, 31), "Fresh live publication failed to enroll");
        controller.publish(3, 60, true);
        require(!controller.final_group_encoded(shape, false, false, 1, 0, prior),
            "dated evidence overrode a complete live pair");
    }
    for (unsigned i = 0; i < 24; ++i) observe(true, i % 2 ? 12 : 10, 18, 16);
    { ConstructionCache cache(directory, kind);
      require(current.choice(cache).value_or(false), "repeated winning publications evicted the other measured form"); }
    for (unsigned age : {10u, 12u}) { observe(false, age, 29, 100); observe(true, age, 18, 100); }
    { ConstructionCache cache(directory, kind);
      require(!current.choice(cache), "a peer-dominated terminal finish claimed an improvement"); }
    current.peers.clear(); current.key = stream_state::digest("subject-only");
    for (unsigned i = 0; i < 4; ++i)
    {
        {
            ConstructionCache cache(directory, kind);
            require(current.publish(0, 188), "missing subject-only Packed completion"); current.completed(cache, false);
            require(current.publish(0, 200), "missing subject-only Fresh completion"); current.completed(cache, true);
        }
        ConstructionCache cache(directory, kind); auto const prior = current.choice(cache);
        if (i < 3) require(!prior, "thin history displaced the incumbent inside its margin");
        else
        {
            PoolPublicationHistory cold;
            require(prior && !*prior && !cold.final_group_encoded(shape, true, true, 0, 0, prior),
                "repeated measured Packed finishes failed to improve an ordinary Fresh decision");
        }
    }
    auto const full = directory / "full"; std::array<std::string, 4> keys;
    for (unsigned i = 0; i < keys.size(); ++i) keys[i] = stream_state::digest(std::to_string(i));
    // The 48 worst-width records exceed the scalar cache's file bound. Every complete row carries
    // its own four pairs of 64-bit peer phases under the terminal cache's independent bound.
    std::array<uint64_t, 8> phases{}; phases.fill(UINT64_MAX - 10);
    auto store = [&](unsigned first, unsigned end)
    {
        ConstructionCache cache(full, kind);
        for (unsigned k = first; k < end; ++k) for (unsigned i = 0; i < 8; ++i)
            for (bool fresh : {false, true}) cache.completed(keys[k], fresh, UINT64_MAX - i, phases);
    };
    store(0, 3);
    auto const file = full / "pool-publication-v1";
    require(fs::file_size(file) > 8192 && fs::file_size(file) < 16384, "worst-width terminal file lost its bounded rows");
    {
        ConstructionCache cache(full, kind);
        for (unsigned k = 0; k < 3; ++k) for (bool fresh : {false, true})
            require(cache.evidence(keys[k], fresh).samples == 8 && cache.phase_evidence(keys[k], fresh, 8).low_ns == phases.back(),
                "a full terminal store lost a complete four-peer observation on reopen");
    }
    store(3, 4);
    {
        ConstructionCache cache(full, kind);
        for (bool fresh : {false, true})
            require(!cache.evidence(keys[0], fresh).samples && cache.evidence(keys[3], fresh).samples == 8 &&
                cache.phase_evidence(keys[2], fresh, 8).samples == 8, "new contexts failed to replace the oldest complete observations");
    }
    std::ifstream input(file); std::string text((std::istreambuf_iterator<char>(input)), {}); input.close();
    auto body = text.substr(65); body.erase(body.find_last_of(' ') + 1);
    { std::ofstream truncated(file, std::ios::trunc); truncated << stream_state::digest(body) << '\n' << body; }
    ConstructionCache interrupted(full, kind);
    require(!interrupted.evidence(keys[1], true).samples, "a torn peer row supplied a partial durable cohort");
}
void cached_publications(fs::path const& root)
{
    using namespace grow_controller_test;
    terminal_publications(root / "terminal-publications");
    auto const directory = root / "publication-cache";
    Arguments args; args.max_ram = 1024; group_grow::Identity plot; plot.header.k = 18; plot.header.strength = 2;
    ExternalConfig external; external.scratch.push_back({"unused fixture path", 50});
    auto const key = publication_cache_key("host/boot/dest/scratch", args, plot, 3, 1, 3, 1, 3, external);
    args.specified.insert("--cache-release");
    require(publication_cache_key("host/boot/dest/scratch", args, plot, 3, 1, 3, 1, 3, external) != key,
        "publication timings crossed a scratch cache policy change");
    args.specified.erase("--cache-release");
    auto const at = uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    {
        ConstructionCache first(directory); require(first.available(), "first private publication-cache session unavailable");
        ConstructionCache competing(directory); require(!competing.available(), "concurrent construction cache was treated as a comparable run");
        ConstructionCache routes(root / "cache-routes", ConstructionCache::Kind::Generation);
        require(routes.available(), "generation evidence competed for the whole-publication cache lock");
        routes.completed(key, true, 20, at); routes.completed(key, true, 22, at);
        first.completed(key, false, 100, at); first.completed(key, false, 102, at); first.completed(key, true, 59, at);
        require(!first.evidence(key, false).samples, "live evidence was counted again as a preceding invocation");
    }
    {
        ConstructionCache second(directory);
        ConstructionCache routes(root / "cache-routes", ConstructionCache::Kind::Generation);
        require(routes.evidence(key, true, at).low_ns == 20 && fs::exists(root / "cache-routes/generation-v1"),
            "the separate generation prior store lost its version or bounded samples");
        require(second.evidence(key, false, at).samples == 2 && !second.evidence(key, true, at).samples,
            "cross-run durable observations lost their mode or treated a lone trial as a comparison");
        second.completed(key, true, 62, at);
    }
    {
        ConstructionCache third(directory);
        auto ram = third.evidence(key, false, at), scratch = third.evidence(key, true, at);
        PublicationShape shape{3, 1};
        auto choose = [&] { return choose_construction_mode(false, shape, shape, nullptr, nullptr, false, 0, 0, ram, scratch); };
        auto const choice = choose();
        require(choice.external && choice.reason == ConstructionModeReason::prior && choice.prior_oldest_utc == at && choice.prior_samples == 4,
            "dated disjoint durable ranges failed to choose comparable external construction");
        scratch.high_ns = 101;
        require(!choose().external && choose().reason != ConstructionModeReason::prior, "overlapping prior ranges displaced the incumbent");
        ++args.max_ram;
        require(!third.evidence(publication_cache_key("host/boot/dest/scratch", args, plot, 3, 1, 3, 1, 3, external), false, at).samples &&
            !third.evidence(key, false, at + 86401).samples && !third.evidence(key, false, at - 1).samples,
            "a changed memory cap, past horizon or backward clock reused cached construction evidence");
        --args.max_ram;
        require(!third.evidence(publication_cache_key("other boot/dest/scratch", args, plot, 3, 1, 3, 1, 3, external), true).samples,
            "construction evidence crossed a host or device identity boundary");
    }
    {
        ConstructionCache changed(directory); changed.completed(key, false, 102, at);
        std::ofstream broken(directory / "publication-v1", std::ios::trunc); broken << "incomplete";
    }
    ConstructionCache interrupted(directory);
    require(interrupted.available() && !interrupted.evidence(key, false).samples, "damaged cache interrupted construction or supplied an estimate");
}
void farming_reader_scope()
{
    using namespace grow_controller_test;
    auto state = farming_format_fixture(6); state.config.collection_order = FarmingCollectionOrder::automatic;
    FarmingProfile profile; profile.config = state.config; profile.source = "foreign baseline snapshot";
    profile.host_name = "foreign harvester"; profile.captured_at = "2026-10-01T00:00:00Z";
    profile.chia_version = "foreign snapshot"; profile.inventory_available = true; profile.inventory_v1_files = 7;
    ReaderCalibrationScope scope; scope.k = state.config.k; scope.strength = state.config.strength;
    scope.reader = state.config.reader; scope.margin = std::nextafter(2.0L, 3.0L);
    scope.host_name = "local calibration machine"; scope.captured_at = "2026-11-03T00:00:00Z";
    profile.reader_calibration = scope;
    set_farming_state_profile(state, profile);
    auto const text = farming_state_text(state);
    auto const restored = parse_farming_state(text);
    auto const recovered = farming_state_profile(restored);
    auto sparse = state;
    auto sparse_profile = profile;
    sparse.config.reader = sparse_profile.config.reader = sparse_profile.reader_calibration->reader = FarmingReader::sparse;
    sparse.estimate.index_bytes = farming_index_bytes(sparse.config.reader, sparse.config.k);
    set_farming_state_profile(sparse, sparse_profile);
    auto sparse_text = farming_state_text(sparse);
    auto const sparse_copy = parse_farming_state(sparse_text);
    require(sparse_copy.config.reader == FarmingReader::sparse && farming_state_text(sparse_copy) == sparse_text,
        "saved sparse reader changed during recovery");
    auto& directory = sparse.directories.front();
    directory.layout_first = 1;
    directory.cohorts.push_back({0, sparse.config, directory.layout});
    directory.cohorts.front().config.k = 28;
    require(farming_layout_index_bytes(sparse) == 16400 + 4 * 32,
        "sparse cache forecast lost a retained cohort's original plot size");
    require(farming_index_total(sparse, [&](size_t lane) { return lane ? 0ull : 1ull; }) == 16400 &&
            farming_index_total(sparse, [&](size_t lane) { return lane ? 0ull : 3ull; }) == 16400 + 2 * 32,
        "sparse lookup assessment miscounted a retained prefix or the reserved growth files");
    sparse_text.replace(sparse_text.find(farming_sparse_model_identity), std::strlen(farming_sparse_model_identity),
        farming_state_model(state));
    require(recovered && recovered->reader_calibration == profile.reader_calibration &&
        recovered->source == profile.source &&
        recovered->host_name == profile.host_name && recovered->captured_at == profile.captured_at &&
        recovered->chia_version == profile.chia_version && recovered->inventory_v1_files == profile.inventory_v1_files &&
        farming_state_text(restored) == text, "scoped reader calibration changed across private recovery");
    std::ostringstream json; write_farming_profile_json(json, *recovered);
    std::istringstream in(json.str()); auto const exported = read_farming_profile(in);
    require(exported.reader_calibration == profile.reader_calibration,
        "re-exported farming profile lost its reader calibration scope");
    auto ranged_profile = profile;
    ranged_profile.reader_calibration->sampled_min_members = 2; ranged_profile.reader_calibration->sampled_max_members = 7;
    auto ranged = state; set_farming_state_profile(ranged, ranged_profile);
    auto const ranged_text = farming_state_text(ranged);
    require(farming_state_profile(parse_farming_state(ranged_text))->reader_calibration == ranged_profile.reader_calibration &&
        farming_state_text(parse_farming_state(ranged_text)) == ranged_text && farming_state_text(restored) == text,
        "versioned calibration scope changed saved membership, old provenance or recovery bytes");
    auto device_profile = ranged_profile;
    device_profile.reader_calibration->storage.push_back({std::string(64, 'b'), 180000000, 750000, 2});
    auto measured = ranged; set_farming_state_profile(measured, device_profile);
    auto const measured_text = farming_state_text(measured);
    require(farming_state_profile(parse_farming_state(measured_text))->reader_calibration == device_profile.reader_calibration &&
        farming_state_text(parse_farming_state(measured_text)) == measured_text,
        "per-device read measurements changed across private recovery");
    std::ostringstream membership; print_farming_membership(membership, ranged, ranged.directories.front(), true);
    require(membership.str().find("\"reader_calibration_coverage\":\"extrapolated\"") != std::string::npos,
        "planned or admitted membership outside the reader sample range was presented without its extrapolation");
    auto update = farming_update_snapshot(ranged);
    for (size_t i = 0; i < update.directories.size(); ++i) update.directories[i] = fs::absolute("scope-" + std::to_string(i));
    update.generation = 1; update.id = farming_update_id(update);
    require(parse_farming_update(farming_update_text(update)).profile == ranged.profile_metadata,
        "queued farming policy update discarded the reader's measured membership range");
    auto foreign = state; foreign.producer_build.assign(64, 'e');
    auto const foreign_text = farming_state_text(foreign);
    require(farming_state_text(parse_farming_state(foreign_text)) == foreign_text &&
        farming_state_profile(parse_farming_state(foreign_text))->reader_calibration == profile.reader_calibration,
        "compatible foreign producer changed scoped calibration or canonical bytes");
    auto reject = [](auto operation, char const* message)
    {
        bool rejected = false;
        try { operation(); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, message);
    };
    reject([&] { (void)parse_farming_state(sparse_text); }, "legacy model accepted a sparse reader");
    auto legacy = state; legacy.version = 5;
    reject([&] { (void)farming_state_text(legacy); }, "legacy farming serialization discarded a reader scope");
    reject([&] { (void)farming_state_profile(legacy); }, "legacy farming reconstruction accepted a reader scope");
    legacy.profile_metadata.reset(); auto const before = farming_state_text(legacy);
    reject([&] { set_farming_state_profile(legacy, profile); }, "scoped profile attached to a legacy farming plan");
    require(farming_state_text(legacy) == before, "rejected legacy profile attachment changed its saved state");
    auto mismatch = state; mismatch.config.k = 28;
    reject([&] { (void)farming_state_text(mismatch); }, "private state serialized reader costs for a different k");
    reject([&] { (void)farming_state_profile(mismatch); }, "private profile reconstructed reader costs for a different k");
    mismatch = state; mismatch.config.reader = FarmingReader::stateless;
    reject([&] { (void)farming_state_profile(mismatch); }, "private profile reconstructed reader costs for a different reader");
    Arguments args; args.k = profile.config.k; args.strength = profile.config.strength;
    args.farming_profile = std::make_shared<FarmingProfile const>(profile);
    require(farming_configuration(args).k == profile.config.k, "matching reader scope was rejected");
    args.k.reset();
    reject([&] { (void)farming_configuration(args); }, "k18 reader calibration silently applied to default k28");
    args.k = profile.config.k; args.farming_reader = "stateless";
    reject([&] { (void)farming_configuration(args); }, "cached reader calibration silently applied to stateless lookup");
}

void farming_legacy_format()
{
    // These literal legacy records come from the pre-existing serializer.
    // Runtime build/model identities remain pinned by their production macros.
    for (unsigned version : {3u, 4u})
    {
        auto state = farming_format_fixture(version);
        std::ostringstream expected;
        expected << "ordinary-group-farming-v" << version << '\n' << std::quoted(GROW_IDENTITY) << '\n'
            << std::quoted(farming_model_identity) << '\n' << std::quoted(std::string(64, '0')) << '\n'
            << std::quoted(std::string(64, 'a')) << " 1 \"\"\n"
            << std::quoted(std::string(64, 'b')) << " \"owner\" " << std::quoted(std::string(96, 'c')) << ' '
            << std::quoted(std::string(64, 'd')) << " 0 1\n256 32 8 16\n";
        if (version == 4) expected << "1 \"{}\"\n";
        expected << "4096\n18 2 9 8 1 1 3 4 1024 8192 8 16 2 2 1 1 0.125 0.25 8 64 2 3 4\n"
            << "1 5 6 7 8 0.5 0.25\n\"fixture\" 1 2 3 4 1\n2\n"
            << "\"/a\" \"fs\" 128 0\n\"identity-a\" 2 0 0 0\n3 2 1 4096 2 2 8 1 1 0 1\n1 0 128 0.5 1\n128 64 16 8\n";
        if (version == 4) expected << "1 \"\" 2 2 2 1 1 1\n";
        expected << "\"/b\" \"fs\" 96 1\n\"identity-b\" 2 1 0 0\n3 2 1 4096 2 2 8 1 1 0 1\n1 0 128 0.5 1\n96 48 16 8\n";
        if (version == 4) expected << "1 \"\" 2 2 2 1 1 1\n";
        auto const text = farming_state_text(state), legacy = expected.str();
        require(text == legacy && stream_state::digest(text) == stream_state::digest(legacy),
            "legacy farming serialization changed its canonical revision digest");
        auto const restored = parse_farming_state(text);
        require(restored.version == version && farming_state_text(restored) == legacy,
            "legacy farming roundtrip migrated or changed a saved revision");
        require(farming_state_text(parse_farming_state(text + '\n')) == legacy,
            "legacy noncanonical whitespace changed the canonical saved revision");
    }
}

void farming_compact_format()
{
    auto state = farming_format_fixture(5);
    state.config.collection_order = FarmingCollectionOrder::automatic;
    auto& different = state.directories.back().storage;
    different.known_device = false; different.nonrotating = true;
    different.read_bytes_per_second = 192; different.read_latency_seconds = 0.25L; different.read_concurrency = 3;
    different.max_total_members = 15; different.max_groups = 7;
    state.config.chain_seconds_per_member = std::nextafter(0.125L, 1.0L);
    state.config.index_seconds_per_entry = std::nextafter(0.25L, 1.0L);
    FarmingProfile profile; profile.config = state.config;
    profile.source = "detected"; profile.captured_at = "2026-11-03T00:00:00Z";
    profile.chia_version = "fixture version"; profile.host_name = "host é \"quoted\"";
    profile.config_status = "configuration read"; profile.inventory_status = "complete";
    profile.detected_logical_cpus = 12; profile.detected_available_memory_bytes = 32768;
    profile.inventory_available = true; profile.inventory_v1_files = 11; profile.inventory_v2_files = 12;
    profile.inventory_v2_members = 13; profile.inventory_failed_files = 14; profile.inventory_no_key_files = 15;
    profile.assumptions = {"line one\nline two", "path \\ quote \"", "Unicode é"};
    set_farming_state_profile(state, profile);
    auto const text = farming_state_text(state);
    auto restored = parse_farming_state(text);
    require(restored.version == 5 && restored.profile_json.empty() && restored.config == state.config &&
        same_farming_profile_metadata(state, restored) && farming_state_text(restored) == text,
        "compact farming roundtrip changed configuration, provenance or canonical bytes");
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
        require(restored.directories[lane].storage == state.directories[lane].storage &&
            restored.directories[lane].layout == state.directories[lane].layout &&
            restored.directories[lane].extents == state.directories[lane].extents,
            "compact storage overrides changed a heterogeneous drive or frozen assignment");
    auto const public_profile = farming_state_profile(restored);
    std::ostringstream before, after;
    write_farming_profile_json(before, profile); write_farming_profile_json(after, *public_profile);
    require(before.str() == after.str(), "compact private metadata changed public profile JSON or provenance");
    auto changed = restored;
    changed.config.lookup_workers = 7;
    require(farming_state_profile(changed)->config.lookup_workers == 7,
        "restored public profile retained a second authoritative farming configuration");
    require(farming_state_text(parse_farming_state(text + '\n')) == text,
        "compact noncanonical whitespace changed the canonical saved revision");

    auto reject = [](auto action, char const* message)
    {
        bool refused = false;
        try { action(); } catch (std::exception const&) { refused = true; }
        require(refused, message);
    };
    reject([&] { (void)farming_state_profile(restored, 1); },
        "compact profile restoration bypassed its memory budget");
    reject([&] { (void)parse_farming_state(text, text.size() * 4); },
        "compact parsing bypassed its input memory budget");
    reject([&] { auto p = profile; ++p.config.lookup_workers; set_farming_state_profile(changed, p); },
        "compact profile accepted a conflicting farming configuration");
    reject([&] { auto p = profile; p.assumptions.resize(65); set_farming_state_profile(state, p); },
        "compact profile accepted an unbounded assumption count");
    reject([&] { auto p = profile; p.assumptions = {std::string(farming_profile_metadata_bytes, 'x')};
        set_farming_state_profile(state, p); }, "compact profile accepted metadata beyond its byte bound");

    auto replace = [&](std::string const& from, std::string const& to)
    {
        auto malformed = text; auto const position = malformed.find(from);
        require(position != std::string::npos, "compact malformed-record fixture is missing");
        malformed.replace(position, from.size(), to); return malformed;
    };
    std::string const defaults = "511 1 0 128 0.5 1 128 64 16 8\n";
    reject([&] { (void)parse_farming_state(replace(defaults, "0\n")); },
        "compact storage accepted an incomplete shared record");
    reject([&] { (void)parse_farming_state(replace(defaults, "512\n")); },
        "compact storage accepted an unknown shared-field mask");
    reject([&] { (void)parse_farming_state(replace(defaults, "4294967296\n")); },
        "compact storage accepted an overflowing shared-field mask");
    reject([&] { (void)parse_farming_state(replace(defaults, "")); },
        "compact storage accepted a missing shared record");
    std::string const overrides = "511 0 1 192 0.25 3 96 48 15 7\n";
    reject([&] { (void)parse_farming_state(replace(overrides, "512\n")); },
        "compact storage accepted unknown per-drive override fields");
    reject([&] { (void)parse_farming_state(replace(overrides, "511 0 1 192 0.25 3 18446744073709551616 48 15 7\n")); },
        "compact storage accepted an overflowing per-drive field");
    auto const position = text.find(overrides);
    require(position != std::string::npos, "compact overrides are missing from the heterogeneous fixture");
    reject([&] { (void)parse_farming_state(text.substr(0, position) + "511 0 1 192\n"); },
        "compact storage accepted truncated per-drive override values");
}

void controller_wakeups()
{
    ControllerWake wake;
    auto const observed = wake.generation();
    require(!wake.wait_for(observed, std::chrono::milliseconds(0)), "idle controller fabricated a notification");
    wake.notify();
    require(wake.wait_for(observed, std::chrono::milliseconds(0)),
        "controller lost a notification between its readiness scan and wait");
    for (bool fail : {false, true})
    {
        auto const before = wake.generation();
        std::promise<void> notified, release;
        auto notification = notified.get_future(); auto released = release.get_future().share();
        std::atomic<bool> joined = false;
        auto pending = NotifiedFuture<int>::submit(wake, [fail]
        {
            if (fail) throw std::runtime_error("injected receiver failure");
            return 7;
        }, [&](auto task)
        {
            return std::async(std::launch::async, [&, task = std::move(task)]() mutable
            {
                std::exception_ptr failure;
                try { task(); } catch (...) { failure = std::current_exception(); }
                notified.set_value(); released.wait(); joined = true;
                if (failure) std::rethrow_exception(failure);
            });
        });
        bool const notified_before_return = notification.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
        bool const woken = wake.wait_for(before, std::chrono::milliseconds(0));
        bool const ready = pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        release.set_value();
        bool propagated = false;
        try { propagated = pending.get() == 7 && !fail; }
        catch (std::runtime_error const& error)
        { propagated = fail && std::string(error.what()) == "injected receiver failure"; }
        require(notified_before_return && woken && ready && propagated && joined && !pending.valid(),
            "receiver notification preceded result publication or lost failure/borrower cleanup");
    }
}

void selected_output_roots(fs::path const& root, fs::path const& published, group_grow::Identity const& identity)
{
    using namespace grow_controller_test;
    auto const parent = root / "selected-output-roots";
    auto const peer = parent / "selected", nested = parent / "archive";
    fs::create_directories(peer);
    fs::copy_file(published, peer / "plot.gplot");
    // Include a different spelling of the same directory and an offline
    // destination. The minimum scan budget leaves no room for a cache.
    std::array<fs::path, 2> const roots{parent / "offline", parent / "." / peer.filename()};
    require(!GroupOutputIndex(parent, 4096, {}, roots).size(), "nested selection needed a directory cache");
    fs::create_directory(nested);
    fs::copy_file(published, nested / "moved.gplot");
    fs::create_directory(nested / "other.external");
    GroupOutputIndex const outputs(parent, mib, {}, roots, file_io::FileUse::group, true);
    auto const located = outputs.find(identity);
    require(outputs.indexed_collections().count() == 1 && outputs.indexed_collections()[identity.header.meta_group],
        "the farm collection filter excluded a renamed group");
    require(outputs.size() == 1 && located && located->path == nested / "moved.gplot",
        "nested public discovery lost an unrelated directory or double-counted another destination");
    require(!outputs.may_have_auxiliary("plot.gplot") && outputs.may_have_auxiliary("archive/moved.gplot"),
        "nested scratch changed the inspection of sealed outputs at the root");
    fs::create_directory(parent / "other.external");
    require(GroupOutputIndex(parent, mib, {}, roots, file_io::FileUse::group, true).may_have_auxiliary("plot.gplot"),
        "a possible scratch holder next to a sealed output escaped inspection");
}

void replot_publication_names(fs::path const& root, Members input)
{
    using namespace grow_controller_test;
    auto const directory = root / "replot-publication-names"; fs::create_directory(directory);
    auto cfg = configuration(); cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = 512 * mib;
    auto const ordinary = group_path(directory, 0); direct(ordinary, input.subspan(0, 2), cfg);
    auto const before = contents(ordinary); auto const job = std::string(64, 'a');
    auto const published = group_path(directory, 0, job); fs::rename(ordinary, published);
    auto const saved = snapshot(published, 0);
    require(saved.migration_output && !saved.legacy_plot2 && published.extension() == ".gplot" &&
        group_tools::hex(saved.publication_id) == job && group_output_path(directory, saved) == published &&
        rollover_entry(directory, published, published, 512 * mib) == 0 && contents(published) == before,
        "migration publication changed bytes or lost its canonical name");
    Arguments args; args.max_ram = 512 * mib; args.workers = 1; args.max_groups = 4; args.max_total_members = 8; args.headroom = 0;
    auto fixture = [&]
    {
        FarmingRun run; run.state = farming_format_fixture(6); run.state.capacity_fill = false; run.state.job_id = job;
        run.state.directories.resize(1); auto& d = run.state.directories.front(); d.directory = directory.string();
        d.capacity_bytes = 128 * mib; d.layout.files = 1; d.layout.total_members = d.layout.group_members = 2;
        d.extents.clear(); d.sealed_files = 0; run.lanes.resize(1); run.lanes.front().outputs.push_back(saved);
        run.available = {1}; run.memory_limit = args.max_ram; run.metadata = mib; return run;
    };
    std::vector<fs::path> const directories{directory}; std::vector<StorageDevice> const devices{{"fs", {"drive"}}};
    std::vector<size_t> const physical{0}; std::map<std::string, uint64_t> const spaces{{"fs", 128 * mib}};
    auto valid = fixture(); valid.audit_outputs(args, nullptr, directories, devices, physical, spaces, 1);
    require(valid.lanes.front().ordinal == 1 && valid.maximum(args, 0) == 0,
        "complete published fixed group was scheduled for regrowth");
    auto wrong = fixture(); wrong.state.job_id = std::string(64, 'b'); bool rejected = false;
    try { wrong.audit_outputs(args, nullptr, directories, devices, physical, spaces, 1); }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected && contents(published) == before, "wrong migration output nonce was accepted or changed");
    auto const identity = GroupOutputIndex::named_identity(published);
    require(identity.has_value(), "migration publication lost its readable group header");
    selected_output_roots(root, published, *identity);
    fs::copy_file(published, ordinary); rejected = false;
    try { (void)GroupOutputIndex(directory, args.max_ram).find(*identity); }
    catch (std::runtime_error const& error) { rejected = std::string_view(error.what()).find("multiple public groups") != std::string_view::npos; }
    require(rejected && contents(ordinary) == before && contents(published) == before,
        "two public copies of the same saved group were accepted or changed");
    auto const legacy = group_path(directory, 0, job, true); fs::rename(published, legacy);
    auto const previous = snapshot(legacy, 0);
    require(previous.migration_output && previous.legacy_plot2 && legacy.extension() == ".plot2" &&
        group_output_path(directory, previous) == legacy && migration_group_path(directory, 0, job) == legacy &&
        migration_group_path(directory, 0, job, true) == published && rollover_entry(directory, legacy, legacy, args.max_ram) == 0,
        "legacy migration output lost its exact publication spelling");
    ReplotReview review; review.farm.job_id = job; review.gplot_publications = review.batch_publications = true;
    review.batches = {{0, 0}, {1, 0}};
    auto const peer = root / "replot-publication-peer"; fs::create_directory(peer);
    auto const first = reviewed_group_path(directory, review, 0), second = reviewed_group_path(peer, review, 1);
    require(first.filename() != second.filename() && reviewed_group_path(peer, review, 0).filename() == first.filename(),
        "migration publication basename collided across reviewed batches or depended on a mount path");
    fs::copy_file(legacy, second); auto const observed = snapshot(second, 0);
    require(observed.publication_batch == 1 && observed.migration_output && group_output_path(peer, observed) == second &&
        rollover_entry(peer, second, second, args.max_ram) == 0 && migration_publication_job(second) == job,
        "new migration publication lost its batch or job under ordinary discovery");
    check_farming_publication_assignment(observed, valid.state, 1);
    rejected = false;
    try { check_farming_publication_assignment(observed, valid.state, 0); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "inspection accepted a migration publication under a different reviewed batch");
    rejected = false;
    try { (void)group_grow::require_unmanaged_group_output(second); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected && contents(second) == before, "standalone writer admitted a reviewed batch publication");
}

void farming_parallel_audits(fs::path const& root, Members input)
{
    using namespace grow_controller_test;
    std::vector<fs::path> directories{root / "audit-first", root / "audit-second"};
    std::vector<StorageDevice> devices{{"first-fs", {"first-drive"}}, {"second-fs", {"second-drive"}}};
    std::vector<size_t> const physical{0, 1}, shared{0, 0};
    std::map<std::string, uint64_t> spaces{{"first-fs", 128 * mib}, {"second-fs", 128 * mib}};
    auto write_cfg = configuration(); write_cfg.capacity_bytes = 128 * mib; write_cfg.memory_limit_bytes = 512 * mib;
    for (auto const& directory : directories)
    { fs::create_directory(directory); direct(group_path(directory, 0), input.subspan(0, 2), write_cfg); }
    auto const first_path = group_path(directories[0], 0), second_path = group_path(directories[1], 0);
    auto const first_bytes = contents(first_path), second_bytes = contents(second_path);
    Arguments args; args.max_ram = 512 * mib; args.window = 65536; args.checkpoint_bytes = mib;
    args.workers = 2; args.max_groups = 4; args.max_total_members = 8; args.headroom = 0;
    auto fixture = [&]
    {
        FarmingRun run; run.state = farming_format_fixture(5); run.state.capacity_fill = false;
        run.metadata = 2 * mib; run.memory_limit = args.max_ram; run.metadata_workers = 2;
        run.lanes.resize(directories.size()); run.available.assign(directories.size(), 1);
        for (size_t lane = 0; lane < directories.size(); ++lane)
        {
            auto& d = run.state.directories[lane]; d.directory = directories[lane].string(); d.capacity_bytes = 128 * mib;
            d.layout.files = 1; d.layout.total_members = d.layout.group_members = 2;
            run.lanes[lane].outputs.push_back(snapshot(group_path(directories[lane], 0), 0));
        }
        return run;
    };
    require(!Engine::pending(first_path.string()) && Engine::pending((root / "missing-audit").string()),
        "ordinary audit probe did not distinguish a complete file from an ambiguous path");
    auto parallel = fixture();
    std::array<std::promise<void>, 2> started;
    auto first = started[0].get_future(), second = started[1].get_future();
    std::promise<void> release; auto released = release.get_future().share();
    FarmingStageSubmit submit = [&](size_t lane, std::function<void()> operation)
    {
        return std::async(std::launch::async, [&, lane, operation = std::move(operation)]
        { started[lane].set_value(); released.wait(); operation(); });
    };
    auto auditing = std::async(std::launch::async, [&]
    { parallel.audit_outputs(args, nullptr, directories, devices, physical, spaces, directories.size(), submit); });
    bool const overlap = first.wait_for(std::chrono::seconds(10)) == std::future_status::ready &&
        second.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    release.set_value(); auditing.get();
    require(overlap && parallel.planning_peak <= args.max_ram && parallel.audited.read_bytes &&
        parallel.lanes[0].completed_members == 2 && parallel.lanes[1].completed_members == 2,
        "bounded independent-drive audits lost overlap, results or RAM accounting");
    size_t submissions = 0;
    FarmingStageSubmit counted = [&](size_t, std::function<void()> operation)
    { ++submissions; return std::async(std::launch::async, std::move(operation)); };
    auto serial = fixture(); serial.audit_outputs(args, nullptr, directories, devices, shared, spaces, directories.size(), counted);
    require(!submissions && serial.audited.read_bytes == parallel.audited.read_bytes,
        "shared physical storage launched parallel audits or changed complete index coverage");
    auto small = args; small.max_ram = 96 * mib; small.window = 32 * mib;
    auto bounded = fixture(); bounded.audit_outputs(small, nullptr, directories, devices, physical, spaces, directories.size(), counted);
    require(!submissions && bounded.lanes[0].completed_members == 2 && bounded.lanes[1].completed_members == 2,
        "tight RAM rejected the original serial audit envelope or launched unadmitted peers");
    auto restore = [](fs::path const& path, std::vector<uint8_t> const& bytes)
    { std::ofstream out(path, std::ios::binary | std::ios::trunc); out.write(reinterpret_cast<char const*>(bytes.data()), bytes.size()); };
    { std::ofstream out(first_path, std::ios::binary | std::ios::app); out.put('!'); }
    require(!Engine::pending(first_path.string()), "orphan-tail fixture unexpectedly has a durable checkpoint");
    auto orphan = fixture(); orphan.audit_outputs(args, nullptr, directories, devices, physical, spaces, directories.size());
    require(orphan.lanes[0].outputs[0].pending && orphan.lanes[0].reserved_members == 2 &&
        fs::file_size(first_path) == first_bytes.size() + 1 && orphan.lanes[1].completed_members == 2,
        "parallel ordinary discovery rejected or changed an orphan initialization tail");
    restore(first_path, first_bytes);
    auto set_byte = [](fs::path const& path, size_t offset, uint8_t value)
    { std::fstream out(path, std::ios::binary | std::ios::in | std::ios::out); out.seekp(offset); out.put(char(value)); };
    set_byte(first_path, offsetof(Header, version), 0xf1);
    require(Engine::pending(first_path.string()), "finalizing marker was admitted as a complete ordinary audit");
    auto finalizing = fixture(); finalizing.audit_outputs(args, nullptr, directories, devices, physical, spaces, directories.size(), counted);
    require(!submissions && finalizing.lanes[0].outputs[0].pending,
        "finalizing recovery lost its serial admission or pending identity");
    restore(first_path, first_bytes);
    auto const child = ::fork(); require(child >= 0, "pending audit fixture fork failed");
    if (!child)
    {
        ::setenv("XCHPLOT2_GROW_FAILPOINT", "initialized", 1);
        Engine output(first_path.string(), write_cfg, true); output.confirm_identity();
        (void)output.append(input.subspan(2, 4)); std::_Exit(0);
    }
    int status = 0;
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86 &&
        Engine::pending(first_path.string()), "ordinary checkpoint footer escaped the conservative audit probe");
    auto const pending_bytes = contents(first_path);
    auto pending = fixture(); pending.state.directories[0].layout.total_members = pending.state.directories[0].layout.group_members = 6;
    pending.audit_outputs(args, nullptr, directories, devices, physical, spaces, directories.size(), counted);
    require(!submissions && pending.lanes[0].outputs[0].pending && pending.lanes[0].reserved_members == 6 &&
        contents(first_path) == pending_bytes, "pending batch audit lost its full original memory envelope or changed recovery bytes");
    restore(first_path, first_bytes);
    set_byte(first_path, offsetof(Header, version), 0xfe);
    auto corrupt = fixture(); bool rejected = false;
    try { corrupt.audit_outputs(args, nullptr, directories, devices, physical, spaces, directories.size(), counted); }
    catch (std::runtime_error const&) { rejected = true; }
    require(rejected && !submissions, "corrupt private marker bypassed serial protocol validation");
    restore(first_path, first_bytes);
    auto failing = fixture();
    std::promise<void> failed, finish_peer;
    auto failure = failed.get_future(); auto peer = finish_peer.get_future().share();
    std::atomic<bool> joined = false;
    FarmingStageSubmit fail = [&](size_t lane, std::function<void()> operation)
    {
        return std::async(std::launch::async, [&, lane, operation = std::move(operation)]
        {
            if (!lane) { peer.wait(); operation(); joined = true; return; }
            set_byte(second_path, offsetof(Header, k), 28);
            try { operation(); } catch (...) { failed.set_value(); throw; }
        });
    };
    auto failed_audit = std::async(std::launch::async, [&]
    {
        try { failing.audit_outputs(args, nullptr, directories, devices, physical, spaces, directories.size(), fail); }
        catch (std::runtime_error const& error) { return std::string(error.what()); }
        return std::string{};
    });
    bool const observed_failure = failure.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    bool const draining = failed_audit.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    finish_peer.set_value(); auto const error = failed_audit.get();
    require(observed_failure && draining && joined && error == "group index/windows/codec exceed the memory budget",
        "changed-header audit exceeded its actual-k memory bound or escaped before its peer joined");
    restore(second_path, second_bytes);

    // Live audits share the admitted codec pool, and keep inactive external
    // parsers at their serial full-envelope boundary after every lane joins.
    auto live_fixture = [&]
    { auto run = fixture(); run.staging_resources = physical; return run; };
    auto live = live_fixture();
    std::array<std::promise<void>, 2> live_started;
    auto live_first = live_started[0].get_future(), live_second = live_started[1].get_future();
    std::promise<void> live_release; auto live_released = live_release.get_future().share();
    FarmingStageSubmit live_submit = [&](size_t lane, std::function<void()> operation)
    {
        return std::async(std::launch::async, [&, lane, operation = std::move(operation)]
        { live_started[lane].set_value(); live_released.wait(); operation(); });
    };
    auto live_audit = std::async(std::launch::async, [&] { live.check({}, live.metadata, live_submit); });
    bool const live_overlap = live_first.wait_for(std::chrono::seconds(10)) == std::future_status::ready &&
        live_second.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    live_release.set_value(); live_audit.get();
    require(live_overlap && live.planning_peak > live.metadata && live.planning_peak <= live.memory_limit,
        "live independent-lane audits lost overlap or their runtime memory admission");
    auto scheduler = std::make_shared<CodecScheduler>(2);
    std::promise<void> encoding_started, encoding_release;
    auto encoding_ready = encoding_started.get_future(); auto encoding_released = encoding_release.get_future().share();
    auto encoding = scheduler->submit([&]
    {
        ChunkCodec codec(18, write_cfg.codec_bytes, scheduler);
        auto const raw = input[0].raw();
        auto const end = std::lower_bound(raw.begin(), raw.end(), 1ull << (18 + PlotGroupFile::PROOFS_PER_CHUNK_BITS));
        std::array<FragmentRegion, 1> regions{input[0].region(0, 0, size_t(end - raw.begin()))};
        codec.prepare(ChunkCodec::estimate_work(18, 0, regions[0].size()));
        (void)codec.encode(0, {}, 0, regions);
        encoding_started.set_value(); encoding_released.wait();
    });
    require(encoding_ready.wait_for(std::chrono::seconds(10)) == std::future_status::ready,
        "live audit encoder fixture did not acquire its real shared CPU permit");
    auto shared_cpu = live_fixture();
    auto shared_audit = std::async(std::launch::async, [&]
    {
        shared_cpu.check({}, shared_cpu.metadata, [&](size_t, std::function<void()> operation)
        { return scheduler->submit(std::move(operation)); });
    });
    bool const shared_progress = shared_audit.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    encoding_release.set_value(); encoding.get(); shared_audit.get();
    require(shared_progress, "live audit deadlocked with outstanding work on the real shared codec scheduler");
    submissions = 0;
    auto live_shared = live_fixture(); live_shared.staging_resources = shared;
    live_shared.check({}, live_shared.metadata, counted);
    auto live_tight = live_fixture(); live_tight.check({}, live_tight.memory_limit, counted);
    require(!submissions, "shared-storage or tight-RAM live audit launched unadmitted work");
    auto changed = live_fixture(); auto const directory_time = fs::last_write_time(directories[0]);
    set_byte(first_path, sizeof(Header), uint8_t(first_bytes[sizeof(Header)] ^ 1));
    rejected = false;
    try { changed.check({}, changed.metadata, counted); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected && fs::last_write_time(directories[0]) == directory_time,
        "live audit missed an in-place output change with an unchanged directory mtime");
    restore(first_path, first_bytes);
    auto inactive = live_fixture(); fs::create_directory(first_path.string() + ".external");
    rejected = false;
    try { inactive.check({}, inactive.metadata, counted); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "parallel live audit skipped an inactive external parser failure");
    fs::remove(first_path.string() + ".external");
    auto malformed = live_fixture();
    auto const invalid = second_path.string() + ".external.retired-invalid"; fs::create_directory(invalid);
    std::promise<void> live_failed, live_finish_peer;
    auto live_failure = live_failed.get_future(); auto live_peer = live_finish_peer.get_future().share(); joined = false;
    FarmingStageSubmit live_fail = [&](size_t lane, std::function<void()> operation)
    {
        return std::async(std::launch::async, [&, lane, operation = std::move(operation)]
        {
            if (!lane) { live_peer.wait(); operation(); joined = true; return; }
            try { operation(); } catch (...) { live_failed.set_value(); throw; }
        });
    };
    auto failed_live = std::async(std::launch::async, [&]
    {
        try { malformed.check({}, malformed.metadata, live_fail); }
        catch (std::runtime_error const& error) { return std::string(error.what()); }
        return std::string{};
    });
    bool const live_failed_ready = live_failure.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    bool const live_draining = failed_live.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    live_finish_peer.set_value(); auto const live_error = failed_live.get();
    require(live_failed_ready && live_draining && joined && live_error == "ambiguous rollover output name",
        "malformed live metadata escaped without joining its independent peer");
    fs::remove(invalid);
}

void farming_replica_staging(fs::path const& root)
{
    using namespace grow_controller_test;
    auto state = farming_format_fixture(5);
    state.directories.push_back(state.directories.back());
    std::vector<size_t> const physical{0, 0, 1};
    std::vector<uint8_t> const selected{1, 1, 1};
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
    {
        auto const directory = root / ("replica-stage-" + std::to_string(lane));
        fs::create_directory(directory); state.directories[lane].directory = directory.string();
    }
    auto body = farming_state_text(state); body += stream_state::digest(body) + '\n';
    std::vector<std::optional<stream_state::Stamp>> stamps(selected.size());
    std::promise<void> failed_submission, release;
    auto failed = failed_submission.get_future(); auto released = release.get_future().share();
    std::atomic<bool> joined = false;
    FarmingStageSubmit fail_submit = [&](size_t first, std::function<void()> operation) -> std::future<void>
    {
        if (first)
        {
            failed_submission.set_value();
            throw std::runtime_error("injected replica submission failure");
        }
        return std::async(std::launch::async, [&, operation = std::move(operation)]
        { released.wait(); operation(); joined.store(true, std::memory_order_release); });
    };
    auto worker = std::async(std::launch::async, [&]
    {
        try { stage_farming_replicas(state, physical, body, selected, stamps, 2, fail_submit); }
        catch (std::runtime_error const& error) { return std::string(error.what()); }
        return std::string{};
    });
    bool const reached = failed.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    bool const waiting = worker.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready;
    release.set_value(); auto const error = worker.get();
    require(reached && waiting && joined.load(std::memory_order_acquire) &&
        error == "injected replica submission failure", "replica staging escaped without joining submitted work");
    require(stamps[0] && stamps[1] && !stamps[2],
        "replica submission failure skipped its shared-resource chain or fabricated an unstaged stamp");
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
    {
        auto const directory = file_io::native_path(state.directories[lane].directory);
        require(!fs::exists(directory / ".xchplot2" / "grow-farm.plan"), "replica staging published before its all-staged barrier");
        if (lane < 2)
        {
            auto const bytes = contents(directory / ".xchplot2" / "grow-farm.plan.next");
            require(bytes == std::vector<uint8_t>(body.begin(), body.end()),
                "replica staging failure left an incomplete private copy");
            fs::remove(directory / ".xchplot2" / "grow-farm.plan.next");
        }
    }
    std::vector<size_t> submissions;
    std::array<std::promise<void>, 2> started;
    auto first_started = started[0].get_future(), second_started = started[1].get_future();
    std::promise<void> run_chains; auto chains_released = run_chains.get_future().share();
    std::atomic<unsigned> active{0};
    FarmingStageSubmit submit = [&](size_t first, std::function<void()> operation)
    {
        submissions.push_back(first);
        return std::async(std::launch::async, [&, first, operation = std::move(operation)]
        {
            active.fetch_add(1, std::memory_order_acq_rel); started[first ? 1 : 0].set_value();
            chains_released.wait(); operation(); active.fetch_sub(1, std::memory_order_acq_rel);
        });
    };
    auto staging = std::async(std::launch::async, [&]
    { stage_farming_replicas(state, physical, body, selected, stamps, 2, submit); });
    bool const overlap = first_started.wait_for(std::chrono::seconds(10)) == std::future_status::ready &&
        second_started.wait_for(std::chrono::seconds(10)) == std::future_status::ready && active.load(std::memory_order_acquire) == 2;
    run_chains.set_value(); staging.get();
    require(overlap && submissions == std::vector<size_t>{0, 2},
        "replica staging created parallel operations for the same physical resource");
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
    {
        auto const path = file_io::native_path(state.directories[lane].directory) / ".xchplot2" / "grow-farm.plan.next";
        require(stamps[lane] && stream_state::stamp(path) == *stamps[lane] &&
            contents(path) == std::vector<uint8_t>(body.begin(), body.end()),
            "replica all-staged barrier omitted a complete durable copy");
    }
    for (size_t lane : {0u, 1u})
        fs::remove(file_io::native_path(state.directories[lane].directory) / ".xchplot2" / "grow-farm.plan.next");
    std::promise<void> operation_failed, finish_peer;
    auto operation_failure = operation_failed.get_future(); auto peer_finished = finish_peer.get_future().share();
    joined = false;
    FarmingStageSubmit fail_operation = [&](size_t first, std::function<void()> operation)
    {
        return std::async(std::launch::async, [&, first, operation = std::move(operation)]
        {
            if (!first) { peer_finished.wait(); operation(); joined = true; return; }
            try { operation(); }
            catch (...) { operation_failed.set_value(); throw; }
        });
    };
    auto failing = std::async(std::launch::async, [&]
    {
        try { stage_farming_replicas(state, physical, body, selected, stamps, 2, fail_operation); }
        catch (std::runtime_error const& error) { return std::string(error.what()); }
        return std::string{};
    });
    bool const failed_operation = operation_failure.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    bool const joined_before_return = failing.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready;
    finish_peer.set_value(); auto const operation_error = failing.get();
    require(failed_operation && joined_before_return && joined &&
        operation_error.find("pending farming revision must be recovered") != std::string::npos,
        "replica worker failure escaped before another physical resource finished staging");

    auto capped = farming_format_fixture(5);
    auto const common = capped.directories.front(); capped.directories.resize(5, common);
    std::vector<size_t> const independent{0, 1, 2, 3, 4};
    std::vector<uint8_t> const all(independent.size(), 1);
    std::vector<std::optional<stream_state::Stamp>> capped_stamps(independent.size());
    for (size_t lane = 0; lane < capped.directories.size(); ++lane)
    {
        auto const directory = root / ("replica-capped-" + std::to_string(lane)); fs::create_directory(directory);
        auto& d = capped.directories[lane]; d.directory = directory.string(); d.resource = d.storage.resource = lane;
        d.identity_resources = independent.size(); d.identity_resource = lane;
    }
    auto capped_body = farming_state_text(capped); capped_body += stream_state::digest(capped_body) + '\n';
    std::array<std::promise<void>, 2> admitted;
    auto admitted_first = admitted[0].get_future(), admitted_second = admitted[1].get_future();
    std::promise<void> unblock, excess; auto unblocked = unblock.get_future().share(), excessive = excess.get_future().share();
    std::atomic<unsigned> running{0}, maximum{0}; std::atomic<bool> signaled{false};
    FarmingStageSubmit bounded = [&](size_t first, std::function<void()> operation)
    {
        return std::async(std::launch::async, [&, first, operation = std::move(operation)]
        {
            auto const count = running.fetch_add(1, std::memory_order_acq_rel) + 1;
            auto observed = maximum.load(std::memory_order_relaxed);
            while (observed < count && !maximum.compare_exchange_weak(observed, count, std::memory_order_relaxed)) {}
            if (first < admitted.size()) admitted[first].set_value();
            if (count > 2 && !signaled.exchange(true)) excess.set_value();
            unblocked.wait(); operation(); running.fetch_sub(1, std::memory_order_acq_rel);
        });
    };
    auto capped_work = std::async(std::launch::async, [&]
    { stage_farming_replicas(capped, independent, capped_body, all, capped_stamps, 2, bounded); });
    bool const both_admitted = admitted_first.wait_for(std::chrono::seconds(10)) == std::future_status::ready &&
        admitted_second.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    bool const over_limit = excessive.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready;
    unblock.set_value(); capped_work.get();
    require(both_admitted && !over_limit && maximum.load() == 2 && !running.load(),
        "injected replica submission exceeded its worker cap or lost independent-disk overlap");
    require(std::all_of(capped_stamps.begin(), capped_stamps.end(), [](auto const& stamp) { return stamp.has_value(); }),
        "bounded replica staging omitted a later resource chain");
    for (auto const& directory : capped.directories)
        fs::remove(file_io::native_path(directory.directory) / ".xchplot2" / "grow-farm.plan.next");
    std::promise<void> slow_started, later_started, release_slow;
    auto slow = slow_started.get_future(), later = later_started.get_future();
    auto slow_release = release_slow.get_future().share();
    FarmingStageSubmit unbalanced = [&](size_t first, std::function<void()> operation)
    {
        return std::async(std::launch::async, [&, first, operation = std::move(operation)]
        {
            if (!first) { slow_started.set_value(); slow_release.wait(); }
            if (first == 2) later_started.set_value();
            operation();
        });
    };
    auto rolling = std::async(std::launch::async, [&]
    { stage_farming_replicas(capped, independent, capped_body, all, capped_stamps, 2, unbalanced); });
    bool const refilled = slow.wait_for(std::chrono::seconds(10)) == std::future_status::ready &&
        later.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    bool const still_staging = rolling.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    release_slow.set_value(); rolling.get();
    require(refilled && still_staging,
        "replica staging left an admitted resource slot idle behind a slower independent drive");
    std::vector<size_t> attempted;
    FarmingStageSubmit conflicting = [&](size_t first, std::function<void()> operation)
    { attempted.push_back(first); return std::async(std::launch::async, std::move(operation)); };
    bool stopped = false;
    try { stage_farming_replicas(capped, independent, capped_body, all, capped_stamps, 2, conflicting); }
    catch (std::runtime_error const& error)
    { stopped = std::string(error.what()).find("pending farming revision must be recovered") != std::string::npos; }
    require(stopped && (attempted == std::vector<size_t>{0} || attempted == std::vector<size_t>{0, 1}),
        "failed bounded replica staging admitted a later resource after observing failure");
}

void farming_preview_handoff(fs::path const& root)
{
    using namespace grow_controller_test;
    {
        FarmingWriterWorkspace single, plain, striped;
        auto const ordinary = plain.reserve(256, 0);
        auto const spread = striped.reserve(256, 256);
        require(single.reserve(1, 1) == mib && ordinary < spread && spread < 256 * mib &&
            striped.forecast >= 256 * FarmingWriterWorkspace::scratch_bytes(256, true),
            "writer memory did not reflect the number of possible scratch devices");
        auto const prior = plain.topology;
        auto const extra = plain.observe(2 * mib);
        require(prior + extra == 16 * mib && !plain.observe(2 * mib) && !plain.observe(0),
            "large storage topologies lost their working space or were charged twice");
    }
    auto const directory = root / "saved-preview-handoff";
    auto const a = directory / "disk a", b = directory / "disk b", path = directory / "review.plan";
    fs::create_directories(a); fs::create_directory(b);
    Arguments options; options.command = "plan"; options.directory_farm = options.plan_only = true;
    options.target = a; options.destinations.push_back(b); options.save_plan = path;
    options.k = 18; options.group_members = 1; options.max_groups = options.max_total_members = 1;
    options.farming_max_eligible_groups = 4; options.max_ram = 512 * mib;
    options.capacity = 64 * mib;
    options.seed = std::string(64, 'a');
    options.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    options.pool_ph = std::string(64, 'c');
    auto job = farming_arguments(options);
    {
        auto reserved = options; reserved.save_plan = a / "grow-farm.plan";
        bool refused = false;
        try { (void)farming_run(reserved, nullptr, job); }
        catch (std::exception const& error) { refused = std::string(error.what()).find("filename is reserved") != std::string::npos; }
        require(refused && fs::is_empty(a), "saved preview claimed the private job recovery filename");
    }
    {
        FarmingMetadataDirectory metadata(a); metadata.create();
        auto reserved = options; reserved.save_plan = metadata.path / "preview.plan";
        bool refused = false;
        try { (void)farming_run(reserved, nullptr, job); }
        catch (std::exception const& error) { refused = std::string(error.what()).find("reserved .xchplot2") != std::string::npos; }
        require(refused && fs::is_empty(metadata.path), "reserved preview output wrote private recovery bookkeeping");
        fs::remove(metadata.path);
    }
    {
        FarmingProfile public_profile;
        public_profile.assumptions.assign(64, std::string(4096, 'x'));
        std::ostringstream json; write_farming_profile_json(json, public_profile);
        std::istringstream input(json.str());
        auto profile = std::make_shared<FarmingProfile const>(read_farming_profile(input));
        for (bool preview : {false, true})
        {
            auto oversized = options; oversized.command = preview ? "plan" : "fill";
            oversized.plan_only = preview; oversized.save_plan.clear(); oversized.farming_profile = profile;
            auto source = farming_arguments(oversized);
            bool refused = false;
            try { (void)farming_run(oversized, nullptr, source); }
            catch (std::exception const& error) { refused = std::string(error.what()).find("profile metadata exceeds its bound") != std::string::npos; }
            require(refused && fs::is_empty(a) && fs::is_empty(b),
                "oversized aggregate profile metadata reached farming publication");
        }

        public_profile.assumptions.resize(14);
        Arguments memory = options; memory.save_plan.clear(); memory.target.clear(); memory.destinations.clear();
        memory.farming_profile = std::make_shared<FarmingProfile const>(public_profile);
        for (unsigned i = 0; i < 16; ++i)
        {
            auto const destination = directory / ("serialization-memory-" + std::to_string(i));
            fs::create_directory(destination);
            if (!i) memory.target = destination;
            else memory.destinations.push_back(destination);
        }
        auto source = farming_arguments(memory);
        auto reference = farming_run(memory, nullptr, source);
        auto const text = farming_state_text(reference->state);
        // This leaves room for the search and retained inputs, but not the
        // serialization buffers that must coexist while sizing private copies.
        uint64_t progress_memory = 0;
        for (size_t lane = 0; lane < reference->state.directories.size(); ++lane)
            progress_memory = sum(progress_memory, farming_progress_memory_bound(reference->state, lane));
        if (reference->state.version >= 9)
        {
            progress_memory = sum(progress_memory, farming_control_memory_bound(reference->state));
            for (auto const& directory : source.directories)
                progress_memory = sum(progress_memory, farming_owner_memory_bound(directory));
        }
        memory.max_ram = sum(reference->metadata - progress_memory, product(text.size(), 3));
        bool refused = false;
        try { (void)farming_run(memory, nullptr, source); }
        catch (std::exception const& error) { refused = std::string(error.what()).find("reservation serialization exceeds --max-host-ram") != std::string::npos; }
        require(refused && fs::is_empty(memory.target), "private planning omitted its serialization working memory");
    }
    auto planned = farming_run(options, nullptr, job);
    require(planned->feasible() && fs::is_empty(a) && fs::is_empty(b), "saving preparation wrote destination files");
    {
        // A saved partition can have a smaller request mailbox than the
        // current planner would choose. Continuing within that grant must
        // neither resize it nor consume its space for the next policy copy.
        uint64_t const alignment = 4096;
        auto before = planned->state;
        before.revision = before.policy_revision = 2;
        before.parent_digest.assign(64, 'a');
        farming_record_parent(before, 1, before.parent_digest);
        detach_farming_member(before, 1);
        before.update_reserved_bytes = sum(farming_control_reservation(before, alignment),
            farming_update_reservation(alignment, alignment));
        auto const auxiliary = sum(sum(before.update_reserved_bytes, before.progress_reserved_bytes), before.owner_reserved_bytes);
        before.manifest_reserved_bytes = sum(auxiliary, product(farming_update_aligned(
            sum(farming_state_text(before).size(), 65 + 1024), alignment), 2));
        FarmingJob saved = job; saved.saved = before; saved.digest = stream_state::digest(farming_state_text(before));
        FarmingRun continued; continued.state = before; ++continued.state.revision;
        continued.state.parent_digest = saved.digest;
        continued.available = {1, 0}; continued.lanes.resize(2); continued.metadata = planned->metadata;
        revise_farming_policy(options, saved, continued, {}, {}, {}, {}, alignment, {});
        require(continued.state.manifest_reserved_bytes == before.manifest_reserved_bytes &&
            continued.state.update_reserved_bytes == before.update_reserved_bytes &&
            continued.state.progress_reserved_bytes == before.progress_reserved_bytes &&
            continued.state.owner_reserved_bytes == before.owner_reserved_bytes &&
            farming_revision_fits(continued.state, sum(farming_state_text(continued.state).size(), 65)),
            "independent policy continuation changed a saved metadata grant");

        // Keep the refusal when the policy itself consumes the saved margin.
        continued.state = before; ++continued.state.revision;
        continued.state.parent_digest = saved.digest;
        continued.state.manifest_reserved_bytes = auxiliary;
        bool refused = false;
        try { revise_farming_policy(options, saved, continued, {}, {}, {}, {}, alignment, {}); }
        catch (std::exception const& error) { refused = std::string(error.what()).find("detached writer's saved grant") != std::string::npos; }
        require(refused && fs::is_empty(a) && fs::is_empty(b), "oversized independent policy reached publication");
    }
    {
        auto shared = options; shared.destination_temp = "on"; shared.save_plan = directory / "scratch-review.plan";
        auto source = farming_arguments(shared);
        auto with_scratch = farming_run(shared, nullptr, source);
        require(with_scratch->state.shared_scratch_possible, "new job did not retain its destination scratch authorization");
        save_farming_review(shared, source, *with_scratch);
        Arguments restored; restored.from_plan = shared.save_plan; restored.command = "plan";
        restored.directory_farm = restored.plan_only = true; restored.max_ram = options.max_ram; restored.destination_temp = "on";
        auto preview = farming_arguments(restored);
        require(restored.destination_temp == "on" && farming_run(restored, nullptr, preview)->feasible(),
            "saved preview lost its authorized destination scratch default");
    }
    for (std::string const media : {"off", "ssd", "hdd"})
    {
        auto separate = options; separate.temporary = {directory, directory / ".", directory}; separate.destination_temp = media;
        separate.temporary_capacity = 64 * mib; separate.save_plan = directory / ("scratch-" + media + ".plan");
        auto source = farming_arguments(separate);
        auto plan = farming_run(separate, nullptr, source); save_farming_review(separate, source, *plan);
        Arguments restored; restored.from_plan = separate.save_plan; restored.command = "plan"; restored.destination_temp = "on";
        restored.directory_farm = restored.plan_only = true; restored.max_ram = options.max_ram;
        auto preview = farming_arguments(restored);
        require(restored.destination_temp == media && restored.temporary == std::vector<fs::path>{fs::canonical(directory)} &&
            restored.temporary_capacity == separate.temporary_capacity && preview.scratch == plan->state.scratch &&
            preview.scratch.directories.front().second == farming_directory_identity(directory),
            "saved preview changed explicit scratch roots, destination media or per-filesystem capacity");
        auto old = plan->state; old.version = 9;
        auto body = farming_state_text(old); old = parse_farming_state(body, options.max_ram);
        Arguments legacy; legacy.destination_temp = "on";
        (void)farming_scratch_arguments(legacy, &old);
        require(old.shared_scratch_possible && legacy.temporary.empty() && legacy.destination_temp == "off" &&
            farming_state_text(old) == body, "legacy shared scratch obligation authorized fresh roots or changed its digest");
    }
    {
        // An independent maximum-identity serialization places the metadata
        // exactly at an allocation boundary, then crosses it with one byte.
        // Key form and escaped owner/parent fields must never move that edge.
        uint64_t const alignment = 4096;
        auto boundary = planned->state; boundary.version = 4;
        boundary.pool.assign(96, '0'); boundary.seed_owner.assign(128, '"');
        boundary.parent_digest.assign(64, '0'); boundary.revision = 2;
        uint64_t const extra = sum(65, std::max(uint64_t(1024), farming_revision_margin(boundary)));
        auto const initial = farming_state_text(boundary);
        uint64_t const padding = (alignment - sum(initial.size(), extra) % alignment) % alignment;
        boundary.profile_json.append(size_t(padding), ' ');
        uint64_t const expected = product(sum(farming_state_text(boundary).size(), extra), 2);
        for (bool crossed : {false, true})
            for (bool public_key : {false, true})
                for (bool parent : {false, true})
                    for (auto const& owner : {std::string{}, std::string("owner"), std::string(128, 'x'),
                        std::string(128, '\\'), std::string(128, '"')})
                    {
                        auto state = boundary;
                        state.pool.assign(public_key ? 96 : 64, 'a'); state.pool_public_key = public_key;
                        state.seed_owner = owner; state.parent_digest = parent ? std::string(64, 'b') : "";
                        state.revision = parent ? 2 : 1;
                        if (crossed) state.profile_json.push_back(' ');
                        auto const text = farming_state_text(state);
                        uint64_t const reserved = farming_manifest_reservation(state, text.size(), alignment);
                        require(reserved == (crossed ? sum(expected, product(alignment, 2)) : expected),
                            "farming reservation changed at an allocation boundary with its key or escaped owner form");
                        state.manifest_reserved_bytes = reserved;
                        require(farming_revision_fits(state, sum(farming_state_text(state).size(), 65)),
                            "maximum escaped owner consumed the reserved revision margin");
                    }
    }
    save_farming_review(options, job, *planned);
    auto const original = contents(path);
    std::string const encoded(original.begin(), original.end());
    require(encoded.find(*options.seed) == std::string::npos && encoded.find(*options.farmer) == std::string::npos &&
        encoded.find(*options.pool_ph) == std::string::npos, "saved farming preview leaked supplied identity fields");
    auto const saved = load_farming_preview(path, options.max_ram);
    require(saved.preview.state.seed == std::string(64, '0') && saved.preview.state.seed_owner.empty() &&
        saved.preview.state.capacity_fill, "saved preview lost its keyless capacity policy");
    bool refused = false;
    try { save_farming_review(options, job, *planned); }
    catch (std::exception const&) { refused = true; }
    require(refused && contents(path) == original, "saving a farming preview replaced an existing file");

    auto inspect = [&]
    {
        Arguments args; args.command = "fill"; args.directory_farm = args.plan_only = true;
        args.from_plan = path; args.max_ram = options.max_ram; args.destination_temp = "on";
        auto source = farming_arguments(args);
        require(args.destination_temp == "off", "new scratch default widened a saved preview");
        return farming_run(args, nullptr, source);
    };
    auto reviewed = inspect();
    require(reviewed->feasible() && reviewed->admission && fs::is_empty(a) && fs::is_empty(b),
        "saved preview inspection skipped frozen assessment or wrote destination files");
    for (size_t i = 0; i < planned->state.directories.size(); ++i)
        require(reviewed->state.directories[i].layout == planned->state.directories[i].layout &&
            reviewed->state.directories[i].capacity_bytes == planned->state.directories[i].capacity_bytes &&
            reviewed->state.directories[i].extents == planned->state.directories[i].extents,
            "saved preview inspection reoptimized reviewed assignments");
    {
        Arguments changed; changed.command = "fill"; changed.directory_farm = changed.plan_only = true;
        changed.from_plan = path; changed.max_ram = options.max_ram;
        auto source = farming_arguments(changed);
        ++source.preview->preview.state.directories.front().layout.schedule;
        refused = false;
        try { (void)farming_run(changed, nullptr, source); }
        catch (std::exception const& error) { refused = std::string(error.what()).find("initial assignment differs") != std::string::npos; }
        require(refused && fs::is_empty(a) && fs::is_empty(b), "inconsistent reviewed identity schedule reached publication");
    }
    {
        Arguments changed; changed.command = "fill"; changed.directory_farm = true;
        changed.from_plan = path; changed.max_ram = options.max_ram;
        auto source = farming_arguments(changed);
        auto& state = source.preview->preview.state; state.manifest_reserved_bytes = 0;
        for (auto& destination : state.directories) destination.storage.capacity_bytes = destination.capacity_bytes;
        refused = false;
        try { (void)farming_run(changed, nullptr, source); }
        catch (std::exception const& error) { refused = std::string(error.what()).find("exceeds its reserved metadata") != std::string::npos; }
        require(refused && fs::is_empty(a) && fs::is_empty(b), "insufficient reviewed metadata reservation reached private publication");
    }

    auto const unrelated = directory / "unrelated allocation";
    {
        auto bytes = std::string(2 * mib, '\0');
        pos2gpu::read_random_bytes(reinterpret_cast<uint8_t*>(bytes.data()), bytes.size());
        stream_state::atomic_save(unrelated, bytes, false);
    }
    refused = false;
    std::string capacity_error;
    try
    {
        Arguments changed; changed.command = "fill"; changed.directory_farm = changed.plan_only = true;
        changed.from_plan = path; changed.max_ram = options.max_ram;
        auto source = farming_arguments(changed);
        // Anchor this reviewed quota to the observed unrelated allocation,
        // independently of other tests creating/removing files on this disk.
        file_io::Space space{}; file_io::Stat allocation{};
        require(!file_io::space_path(a.c_str(), &space) && !file_io::inspect_link(unrelated.c_str(), &allocation),
            "cannot inspect unrelated capacity change");
        uint64_t const available = product(space.f_bavail, space.f_frsize);
        uint64_t const occupied = std::max(uint64_t(allocation.st_size), product(uint64_t(allocation.st_blocks), 512));
        auto& state = source.preview->preview.state;
        // This case deliberately checks changed physical free space rather
        // than the handoff fixture's fixed, concurrency-independent cap.
        changed.capacity = state.capacity = 0;
        uint64_t const quota = (sum(available, occupied) - state.headroom) / state.directories.size();
        for (auto& destination : state.directories)
        {
            destination.capacity_bytes = quota;
            destination.storage.capacity_bytes = quota - state.manifest_reserved_bytes;
        }
        (void)farming_run(changed, nullptr, source);
    }
    catch (std::exception const& error) { capacity_error = error.what(); refused = capacity_error.find("capacity is no longer available") != std::string::npos; }
    require(refused && fs::is_empty(a) && fs::is_empty(b), "unrelated storage growth bypassed saved-preview capacity freshness: " + capacity_error);
    fs::remove(unrelated);

    auto const previous = directory / "old disk a";
    fs::rename(a, previous); fs::create_directory(a);
    refused = false;
    try { (void)inspect(); }
    catch (std::exception const& error) { refused = std::string(error.what()).find("storage identity or topology changed") != std::string::npos; }
    require(refused && fs::is_empty(a) && fs::is_empty(b), "replaced destination bypassed saved-preview identity freshness");
    fs::remove(a); fs::rename(previous, a);

    Arguments executing; executing.command = "fill"; executing.directory_farm = true;
    executing.from_plan = path; executing.max_ram = options.max_ram;
    // Live fill supplies private identity inputs when applying a public preview.
    executing.seed = options.seed; executing.farmer = options.farmer; executing.pool_ph = options.pool_ph;
    auto admitted = farming_arguments(executing);
    Keys owner(executing);
    auto published = farming_run(executing, &owner, admitted);
    require(published->feasible() && fs::exists(farming_metadata_path(a, "grow-farm.plan", false)) && fs::exists(farming_metadata_path(b, "grow-farm.plan", false)),
        "saved-preview execution did not use ordinary replicated publication");
    published.reset();
    refused = false;
    try { (void)inspect(); }
    catch (std::exception const& error)
    { refused = std::string(error.what()).find("conflicts with the current job policy") != std::string::npos; }
    require(refused, "fresh-job preview accepted a subsequently published job");

    auto source_options = options; source_options.save_plan = directory / "saved-job-review.plan"; source_options.destination_temp = "on";
    auto source_job = farming_arguments(source_options);
    require(source_options.destination_temp == "off", "new scratch default widened a saved job");
    {
        auto explicit_policy = options; explicit_policy.destination_temp = "on"; explicit_policy.destination_temp_set = true;
        explicit_policy.save_plan.clear();
        auto source = farming_arguments(explicit_policy);
        require(explicit_policy.destination_temp == "on", "saved job discarded an explicit scratch policy");
        std::string refusal;
        try { (void)farming_run(explicit_policy, nullptr, source); }
        catch (std::runtime_error const& error) { refusal = error.what(); }
        require(refusal.find("temporary scratch was not authorized") != std::string::npos,
            "expected the saved-job scratch policy refusal, got: " + refusal);
    }
#ifdef GROW_TEST_WRAP_PWRITE
    // Independent work has consumed half the original quota. A review of
    // the unchanged job must reopen with the same space it saw at export.
    file_io::Space free_space{};
    require(!file_io::space_path(a.c_str(), &free_space) && free_space.f_frsize,
        "cannot inspect saved-job allocation unit");
    auto& sample = group_farm_progress_test::progress_space;
    auto const blocks = sum(source_options.headroom, options.capacity / 2) / free_space.f_frsize;
    sample = {a, blocks, blocks};
#endif
    auto source_run = farming_run(source_options, nullptr, source_job);
    save_farming_review(source_options, source_job, *source_run);
    Arguments source_inspection; source_inspection.command = "fill";
    source_inspection.directory_farm = source_inspection.plan_only = true;
    source_inspection.from_plan = source_options.save_plan; source_inspection.max_ram = options.max_ram;
    auto source_review = farming_arguments(source_inspection);
    auto source_checked = farming_run(source_inspection, nullptr, source_review);
#ifdef GROW_TEST_WRAP_PWRITE
    require(sample.observations >= 2, "saved-job review missed the simulated capacity change");
    sample = {};
#endif
    require(source_checked->feasible() && source_checked->admission,
        "saved-job preview lost its own allocation allowance or frozen assessment");
    auto const source_bytes = contents(source_options.save_plan);
    stream_state::atomic_save(source_options.save_plan, std::string(source_bytes.begin(), source_bytes.end()));
    refused = false;
    try { source_review.check(); }
    catch (std::exception const& error) { refused = std::string(error.what()).find("preview changed") != std::string::npos; }
    require(refused, "changed preview stamp bypassed source admission");

    auto revised = *source_job.saved;
    ++revised.revision; revised.parent_digest = source_job.digest;
    if (revised.version >= 9) farming_record_parent(revised, revised.revision - 1, revised.parent_digest);
    auto revision = farming_state_text(revised); revision += stream_state::digest(revision) + '\n';
    stream_state::atomic_save(farming_metadata_path(a, "grow-farm.plan", false), revision);
    stream_state::atomic_save(farming_metadata_path(b, "grow-farm.plan", false), revision);
    source_inspection.target.clear(); source_inspection.destinations.clear(); source_inspection.manifest.clear();
    source_inspection.extend = false;
    auto progressed = farming_arguments(source_inspection);
    require(progressed.preview_rebased &&
        contents(farming_metadata_path(a, "grow-farm.plan", false)) == std::vector<uint8_t>(revision.begin(), revision.end()),
        "progress-only revision invalidated its compatible preview or changed saved work");
    auto legacy_preview = load_farming_preview(source_options.save_plan, options.max_ram).preview;
    legacy_preview.version = 1; legacy_preview.source_policy.clear();
    auto legacy_text = farming_preview_text(legacy_preview);
    auto const legacy_path = directory / "legacy-job-review.plan";
    stream_state::atomic_save(legacy_path, legacy_text + stream_state::digest(legacy_text) + '\n', false);
    Arguments legacy_inspection; legacy_inspection.command = "plan"; legacy_inspection.plan_only = legacy_inspection.directory_farm = true;
    legacy_inspection.from_plan = legacy_path; legacy_inspection.max_ram = options.max_ram;
    refused = false;
    try { (void)farming_arguments(legacy_inspection); }
    catch (std::exception const& error)
    { refused = std::string(error.what()).find("conflicts with the current job policy") != std::string::npos; }
    require(refused, "legacy preview lost its exact source-revision requirement");
    revised.parent_digest = stream_state::digest(farming_state_text(revised)); ++revised.revision;
    if (revised.version >= 9) farming_record_parent(revised, revised.revision - 1, revised.parent_digest);
    revised.policy_revision = revised.revision; ++revised.max_groups;
    revision = farming_state_text(revised); revision += stream_state::digest(revision) + '\n';
    stream_state::atomic_save(farming_metadata_path(a, "grow-farm.plan", false), revision);
    stream_state::atomic_save(farming_metadata_path(b, "grow-farm.plan", false), revision);
    source_inspection.target.clear(); source_inspection.destinations.clear(); source_inspection.manifest.clear();
    source_inspection.extend = false;
    refused = false;
    try { (void)farming_arguments(source_inspection); }
    catch (std::exception const& error)
    { refused = std::string(error.what()).find("conflicts with the current job policy") != std::string::npos; }
    require(refused && contents(farming_metadata_path(a, "grow-farm.plan", false)) == std::vector<uint8_t>(revision.begin(), revision.end()),
        "changed source policy was accepted or rewritten by a saved preview");

    auto text = farming_preview_text(saved.preview) + "unexpected\n";
    refused = false;
    try { (void)parse_farming_preview(text); }
    catch (std::exception const& error) { refused = std::string(error.what()).find("unexpected") != std::string::npos; }
    require(refused, "saved preview parser accepted trailing data");
}

void farming_capacity_extents(fs::path const& root)
{
    using namespace grow_controller_test;
    auto const directory = root / "capacity-extents"; fs::create_directory(directory);
    FarmingRun farm; farm.memory_limit = 512 * mib; farm.metadata = 2 * mib;
    auto& state = farm.state; state.fixed_extent = state.capacity_fill = true;
    state.config.k = 18; state.capacity = 5110000; state.headroom = 0; state.manifest_reserved_bytes = 8192;
    state.job_id = state.fingerprint = state.seed = state.pool = std::string(64, '0');
    state.farmer = std::string(96, '0');
    FarmingDestination storage; storage.capacity_bytes = state.capacity - state.manifest_reserved_bytes;
    storage.resource = 0; storage.known_device = storage.nonrotating = true;
    state.estimate = farming_plan(state.config, {storage});
    FarmingDirectory assignment; assignment.directory = directory.string(); assignment.filesystem = "test";
    assignment.capacity_bytes = state.capacity; assignment.storage = storage;
    assignment.layout = state.estimate.destinations[0]; assignment.directory_identity = "test:capacity";
    state.directories.push_back(assignment); initialize_farming_extents(state);
    farm.metadata += farming_extent_memory(state); farm.lanes.resize(1); farm.available = {1};
    auto const manifest = directory / "grow-farm.plan";
    auto text = farming_state_text(state); stream_state::atomic_save(manifest, text + stream_state::digest(text) + '\n');
    farm.manifests.emplace_back(manifest, stream_state::stamp(manifest));
    farm.lanes[0].manifest_charge = farm.lanes[0].completed_charge = snapshot(manifest, 0).charge();
    auto const original = state;
    require(state.directories[0].extents == std::vector<uint16_t>{7}, "capacity fixture forecast differs");
    require(farm.reserve_extent(0, 0, 8, farm.metadata), "feasible capacity member was not admitted");
    auto admitted = load_farming_state(manifest, farm.memory_limit);
    require(admitted.directories[0].extents == std::vector<uint16_t>{8} &&
        admitted.directories[0].layout == original.directories[0].layout &&
        valid_farming_extent_revision(original, admitted), "capacity admission changed the original assignment");
    auto child = ::fork(); require(child >= 0, "capacity revision fork failed");
    if (!child)
    {
        ::setenv("XCHPLOT2_GROW_FAILPOINT", "farm-extent-all-staged", 1);
        (void)farm.reserve_extent(0, 0, 9, farm.metadata); ::_exit(0);
    }
    int status = 0; require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
        "capacity revision interruption did not reach its durable fence");
    require(load_farming_state(manifest, farm.memory_limit).directories[0].extents == std::vector<uint16_t>{8} &&
        load_farming_state(directory / "grow-farm.plan.next", farm.memory_limit).directories[0].extents == std::vector<uint16_t>{9},
        "unpublished capacity intent replaced the previous exact extent");
    auto const pending = load_farming_state(directory / "grow-farm.plan.next", farm.memory_limit);
    require(valid_farming_extent_revision(admitted, pending), "staged capacity intent is not recoverable");
    auto moved = pending;
    moved.directories.front().bind_directory((root / "moved-capacity").string(), assignment.directory_identity, true);
    require(moved.directories.front().checkpoint_directory == assignment.directory && valid_farming_extent_revision(admitted, moved),
        "legacy relocation lost its original checkpoint root");
    auto redirected = pending;
    redirected.directories.front().checkpoint_directory = moved.directories.front().directory;
    require(!valid_farming_extent_revision(admitted, redirected), "staged capacity intent introduced an unrelated checkpoint root");
    require(!file_io::unlink_file(directory / "grow-farm.plan.next"), "cannot retire test capacity intent");
    farm.seal_extent(0, 0, 7, "capacity", farm.metadata);
    auto sealed = load_farming_state(manifest, farm.memory_limit);
    require(sealed.directories[0].sealed_files == 1 && sealed.directories[0].fill_stop == "capacity" &&
        sealed.directories[0].extents == std::vector<uint16_t>{7} && valid_farming_extent_revision(admitted, sealed),
        "rejected provisional member was not durably sealed at its actual extent");
    auto changed = sealed; changed.directories[0].extents[0] = 8;
    require(!valid_farming_extent_revision(sealed, changed), "sealed capacity membership was mutable");

    FarmingRun repeated; repeated.state = original; repeated.state.version = 4; repeated.memory_limit = farm.memory_limit;
    repeated.metadata = 2 * mib; repeated.lanes.resize(1); repeated.available = {1};
    repeated.metadata += farming_extent_memory(repeated.state);
    auto const compact = root / "compact-extents"; fs::create_directory(compact);
    repeated.state.directories[0].directory = compact.string();
    auto const compact_manifest = compact / "grow-farm.plan";
    auto save_compact = [&]
    {
        auto const body = farming_state_text(repeated.state);
        stream_state::atomic_save(compact_manifest, body + stream_state::digest(body) + '\n');
        repeated.manifests = {{compact_manifest, stream_state::stamp(compact_manifest)}};
        repeated.lanes[0].manifest_charge = repeated.lanes[0].completed_charge = snapshot(compact_manifest, 0).charge();
    };
    save_compact(); auto const initial_bytes = farming_state_text(repeated.state).size();
    repeated.seal_extent(0, 0, 7, "", repeated.metadata);
    for (size_t file = 1; file <= 200; ++file)
    {
        repeated.lanes[0].ordinal = file;
        require(repeated.reserve_extent(0, file, 1, repeated.metadata), "repeated small suffix exhausted compact metadata");
        repeated.seal_extent(0, file, 1, "", repeated.metadata);
        repeated.lanes[0].reserved_members = 0;
    }
    auto const compact_body = farming_state_text(repeated.state);
    require(compact_body.size() < initial_bytes + 128 &&
        parse_farming_state(compact_body).directories[0].extents == repeated.state.directories[0].extents,
        "equal suffix extents were not compactly preserved");
    bool memory_rejected = false;
    try { (void)parse_farming_state(compact_body, compact_body.size() * 4 + sizeof(FarmingState) + sizeof(FarmingDirectory) + 1); }
    catch (std::exception const&) { memory_rejected = true; }
    require(memory_rejected, "compact extent expansion bypassed its parsing memory budget");
    repeated.lanes[0].ordinal = repeated.state.directories[0].extents.size();
    auto const old_memory = farming_extent_memory(repeated.state);
    FarmingProfile profile; profile.config = repeated.state.config;
    std::ostringstream profile_text; write_farming_profile_json(profile_text, profile);
    repeated.state.profile_json = profile_text.str();
    auto const required = farming_state_text(repeated.state).size() + 65 + farming_revision_margin(repeated.state);
    require(required < repeated.state.manifest_reserved_bytes / 2, "metadata edge fixture has no padding room");
    repeated.state.profile_json.append(repeated.state.manifest_reserved_bytes / 2 - required + 1, ' ');
    repeated.metadata = repeated.metadata - old_memory + farming_extent_memory(repeated.state);
    save_compact(); bool metadata_rejected = false;
    auto const before_stop = repeated.state.directories[0].extents;
    require(!repeated.reserve_extent(0, repeated.lanes[0].ordinal, 1, repeated.metadata, &metadata_rejected) &&
        metadata_rejected && repeated.state.directories[0].extents == before_stop,
        "metadata capacity admission modified a rejected suffix");
    repeated.stop_filling(0, "metadata-capacity", repeated.metadata);
    auto const terminal = load_farming_state(compact_manifest, repeated.memory_limit);
    require(terminal.directories[0].fill_stop == "metadata-capacity" && terminal.directories[0].extents == before_stop,
        "metadata capacity stop did not retain a recoverable exact extent");

    FarmingRun partial; partial.memory_limit = farm.memory_limit; partial.metadata = 2 * mib;
    partial.state = original; auto shared = original.directories[0].storage;
    partial.state.estimate = farming_plan(partial.state.config, {shared, shared});
    partial.state.directories.push_back(partial.state.directories[0]);
    for (size_t lane = 0; lane < partial.state.directories.size(); ++lane)
        partial.state.directories[lane].layout = partial.state.estimate.destinations[lane];
    initialize_farming_extents(partial.state);
    partial.state.directories[1].extents[0] = 8;
    partial.metadata += farming_extent_memory(partial.state);
    partial.lanes.resize(2); partial.available = {0, 1}; partial.certify(partial.metadata);
    require(partial.admission && partial.admission->feasible, "full-job missing-member fixture was not admitted");
    auto const full_assessment = *partial.admission;
    partial.select_available();
    require(!partial.all_replicas && partial.covered(), "missing-member selection lost its full-job certificate");
    partial.certify(partial.metadata);
    require(partial.admission->dynamic_work_seconds_per_sp == full_assessment.dynamic_work_seconds_per_sp &&
        partial.admission->response_bound_seconds == full_assessment.response_bound_seconds,
        "missing-member recovery replaced the full-job assessment with a subset");
    partial.lanes[0].reserved_members = 9;
    bool new_admission_rejected = false;
    try { partial.certify(partial.metadata); }
    catch (std::exception const&) { new_admission_rejected = true; }
    require(new_admission_rejected, "missing-member recovery admitted an unreviewed larger extent");

    FarmingRun hard; hard.state = original; hard.memory_limit = farm.memory_limit; hard.metadata = 2 * mib;
    hard.state.config.group_members_override = 1;
    hard.state.config.max_eligible_families_per_resource = farming_detail::maximum_files;
    auto hard_storage = shared; hard_storage.capacity_bytes = uint64_t(1) << 50;
    hard_storage.max_groups = hard_storage.max_total_members = farming_detail::maximum_files;
    hard.state.estimate = farming_plan(hard.state.config, {hard_storage});
    require(hard.state.estimate.feasible && hard.state.estimate.destinations[0].files == farming_detail::maximum_files,
        "hard extent-count fixture did not reach its file bound");
    hard.state.directories[0].layout = hard.state.estimate.destinations[0];
    hard.state.directories[0].storage = hard_storage;
    initialize_farming_extents(hard.state); hard.lanes.resize(1); hard.available = {1};
    hard.state.directories[0].sealed_files = hard.lanes[0].ordinal = farming_detail::maximum_files;
    auto const hard_size = hard.state.directories[0].extents.size(); bool too_large = false;
    hard.memory_limit = 3 * mib;
    try { (void)hard.reserve_extent(0, hard.lanes[0].ordinal, 1, hard.metadata); }
    catch (std::runtime_error const&) { too_large = true; }
    require(too_large &&
        hard.state.directories[0].extents.size() == hard_size && hard.state.revision == original.revision,
        "assessment memory exhaustion changed the saved extent or its revision");

    auto input = members(2); auto cfg = configuration();
    auto const window_path = root / "capacity-window.gplot"; direct(window_path, Members(input).subspan(0, 1), cfg);
    auto const source_bytes = contents(window_path);
    auto small = cfg;
    {
        Engine inspect(window_path.string(), cfg, true, identity()); inspect.confirm_identity();
        small.window_bytes = inspect.largest_chunk();
    }
    {
        Construction engine(window_path.string(), small, true, identity(), "incremental"); engine.confirm_identity();
        auto const rejected = engine.append(Members(input).subspan(1), nullptr, true);
        require(!rejected.accepted && rejected.reason.find("source-window") != std::string::npos &&
            !engine.identity().pending && contents(window_path) == source_bytes,
            "new top-up window rejection started or changed a durable transaction");
        bool ordinary_rejected = false;
        try { (void)engine.append(Members(input).subspan(1)); }
        catch (WindowBudgetError const&) { ordinary_rejected = true; }
        require(ordinary_rejected && contents(window_path) == source_bytes,
            "top-up window handling changed ordinary initial-work rejection");
    }
    auto const pending_path = root / "capacity-window-pending.gplot";
    direct(pending_path, Members(input).subspan(0, 1), cfg);
    child = ::fork(); require(child >= 0, "pending window fixture fork failed");
    if (!child)
    {
        ::setenv("XCHPLOT2_GROW_FAILPOINT", "marked", 1);
        Engine output(pending_path.string(), cfg, true, identity()); output.confirm_identity();
        (void)output.append(Members(input).subspan(1)); ::_exit(0);
    }
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
        "pending window fixture did not create its durable transaction");
    auto const pending_bytes = contents(pending_path);
    ConstructionInspectionLimits inspection_limits{64 * 1024 * 1024, std::chrono::steady_clock::now() + std::chrono::seconds(30)};
    require(!::chmod(pending_path.c_str(), 0400), "cannot make ordinary checkpoint read-only");
    auto const inspected_pending = Engine::inspect(pending_path.string(), cfg, inspection_limits);
    auto const inspected_again = Engine::inspect(pending_path.string(), cfg, inspection_limits);
    require(inspected_pending.checkpoint && inspected_pending.identity.pending && inspected_pending.committed_members == 1 &&
        inspected_pending.authority_digest == inspected_again.authority_digest && contents(pending_path) == pending_bytes,
        "read-only ordinary inspection changed or did not bind its checkpoint");
    for (unsigned failure = 0; failure < 3; ++failure)
    {
        auto denied = inspection_limits; std::atomic<bool> cancelled{failure == 2}; bool refused = false;
        if (failure == 0) denied.memory_bytes = 1;
        if (failure == 1) denied.deadline = std::chrono::steady_clock::now();
        if (failure == 2) denied.cancelled = [&] { return cancelled.load(); };
        try { (void)Engine::inspect(pending_path.string(), cfg, denied); } catch (std::runtime_error const&) { refused = true; }
        require(refused && contents(pending_path) == pending_bytes, "ordinary inspection ignored its audit limits or mutated the checkpoint");
    }
    require(!::chmod(pending_path.c_str(), 0600), "cannot restore ordinary checkpoint permissions");
    {
        Engine output(pending_path.string(), cfg, true, identity()); output.confirm_identity();
        bool pending_rejected = false;
        try { (void)output.append(Members(input).subspan(1), nullptr, true); }
        catch (std::exception const&) { pending_rejected = true; }
        require(pending_rejected && output.identity().pending && contents(pending_path) == pending_bytes,
            "optional candidate rejection abandoned pending construction");
        (void)output.resume(Members(input).subspan(1));
    }
    auto const window_reference = root / "capacity-window-reference.gplot"; direct(window_reference, input, cfg);
    require(contents(pending_path) == contents(window_reference), "pending window fixture lost ordinary recovery parity");
}

void farming_extent_admission(fs::path const& root)
{
    using namespace grow_controller_test;
    auto make_farm = [&](char const* name, uint64_t files, uint64_t family_limit)
    {
        FarmingRun farm; farm.memory_limit = 512 * mib; farm.metadata = 2 * mib;
        auto& config = farm.state.config; config.k = 18; config.group_members_override = 1;
        config.collection_order = FarmingCollectionOrder::fixed; config.max_eligible_families_per_resource = family_limit;
        farm.state.fingerprint = std::string(64, '0'); farm.state.manifest_reserved_bytes = 4096;
        farm.state.job_id = farm.state.seed = farm.state.pool = std::string(64, '0');
        farm.state.farmer = std::string(96, '0');
        std::vector<FarmingDestination> destinations(2);
        std::vector<FarmingDrivePlan> layouts(2);
        for (size_t lane = 0; lane < layouts.size(); ++lane)
        {
            auto& storage = destinations[lane]; storage.capacity_bytes = 128 * mib;
            storage.resource = 0; storage.known_device = storage.nonrotating = true;
            auto& layout = layouts[lane]; layout.files = layout.total_members = files;
            layout.group_members = layout.collection_slots = 1; layout.fixed_members = true;
            layout.resource_rank = uint16_t(lane); layout.resource_lanes = 2;
            layout.families = layout.family(files - 1) + 1;
            auto const directory = root / (std::string(name) + "-" + std::to_string(lane));
            fs::create_directory(directory);
            farm.state.directories.push_back({directory.string(), "test", storage.capacity_bytes, 0, layout, storage});
            farm.state.directories.back().directory_identity = farming_directory_identity(directory);
        }
        auto const initial = farming_assess(config, destinations, layouts,
            std::vector<std::vector<uint16_t>>(2, std::vector<uint16_t>(size_t(files), 1)));
        require(initial.feasible, "frozen farming admission fixture is infeasible");
        static_cast<FarmingAssessment&>(farm.state.estimate) = initial;
        farm.state.estimate.destinations = layouts; farm.lanes.resize(2);
        return farm;
    };
    auto bounded = make_farm("bounded", 2, 4);
    {
        auto numbered = make_farm("collection-cursors", 2, 4);
        numbered.state.config.collection_order = FarmingCollectionOrder::consecutive;
        numbered.state.config.collection_override = 254;
        for (auto& d : numbered.state.directories)
        {
            d.layout.consecutive_collections = true; d.layout.collection_base = 254;
        }
        numbered.lanes[0].outputs.resize(2); numbered.lanes[1].outputs.resize(1);
        FarmingJob source; source.saved = numbered.state; source.policy_changed = true;
        auto cursors = farming_collection_cursors(source, numbered, std::array<size_t, 2>{0, 0});
        require(cursors.size() == 1 && std::get<2>(cursors.at(0)) == 3,
            "a shared collection cursor followed the last directory instead of the latest position");
        cursors = farming_collection_cursors(source, numbered, std::array<size_t, 2>{0, 1});
        require(std::get<2>(cursors.at(0)) == 3 && std::get<2>(cursors.at(1)) == 2,
            "a collection cursor crossed independent drives");
        numbered.state.config.collection_override = 0;
        require(farming_collection_cursors(source, numbered, std::array<size_t, 2>{0, 1}).empty(),
            "a changed collection base inherited a predecessor's offset");
    }
    {
        auto observed = make_farm("observed-storage", 1, 2);
        observed.available.assign(2, 1);
        auto& lane = observed.lanes[1];
        lane.read_ceiling = 1234567; lane.read_queues = 1; lane.read_latency = 0.01L;
        observed.certify(observed.metadata, true);
        auto report = [&](bool json)
        {
            Arguments args; args.command = "plan"; args.plan_only = args.verbose = true; args.json = json;
            std::ostringstream out; auto* previous = std::cout.rdbuf(out.rdbuf());
            try { print_farming_plan(observed, args); } catch (...) { std::cout.rdbuf(previous); throw; }
            std::cout.rdbuf(previous); return out.str();
        };
        auto const text = report(false), json = report(true);
        auto const forecast = json_estimate(observed.state.estimate.response_bound_seconds);
        auto const current = json_estimate(observed.admission->response_bound_seconds);
        require(current != forecast && text.find("Recorded layout response bound: " + forecast) != text.npos &&
            text.find("current admission response bound: " + current) != text.npos &&
            text.find("Storage model: 1234567 B/s") != text.npos && text.find("2 identity families") == text.npos &&
            json.find("\"response_bound_scope\":\"layout-forecast\",\"response_bound_seconds\":" + forecast) != json.npos &&
            json.find("\"response_bound_scope\":\"current-admission\"") != json.npos &&
            json.find("\"response_bound_seconds\":" + current) != json.npos &&
            json.find("\"read_bytes_per_second\":1234567") != json.npos && json.find("\"families\":2") == json.npos,
            "plan reports lost the current storage model, confused the two bounds or counted sparse family gaps");
    }
    bounded.state.fixed_extent = true;
    auto& terminal = bounded.state.directories[0].layout;
    terminal.group_members = 2; terminal.total_members = 3;
    bounded.lanes[0].ordinal = 1; bounded.lanes[0].completed_members = 2;
    Arguments options;
    require(bounded.maximum(options, 0) == 1 && bounded.file_maximum(0, 2) == 0,
        "managed recovery enlarged a partial terminal file or added an unplanned file");
    bounded.lanes[0].ordinal = 2;
    require(!bounded.maximum(options, 0), "managed recovery exceeded its saved extent");

    auto promised = make_farm("promised", 2, 4);
    promised.lanes[0].outputs.resize(2);
    for (auto& output : promised.lanes[0].outputs) output.members = 1;
    promised.lanes[0].ordinal = 2; promised.lanes[0].reserved_members = 1;
    promised.certify(promised.metadata);
    require(!promised.feasible() && promised.admission &&
        promised.admission->max_eligible_families_per_resource == 5,
        "fast-lane extension spent another lane's unbuilt forecast budget");

    auto joint = make_farm("joint", 1, 3);
    for (auto& lane : joint.lanes)
    { lane.outputs.resize(1); lane.outputs[0].members = 1; lane.ordinal = 1; }
    joint.lanes[0].reserved_members = 1; joint.certify(joint.metadata);
    require(joint.feasible() && joint.covered(), "safe first farming extension was not certified");
    auto const memory = joint.certificate_memory();
    joint.certify(joint.metadata);
    require(joint.covered() && joint.certificate_memory() == memory,
        "covered farming extent lost its reusable global certificate");
    joint.lanes[0].reserved_members = 0; joint.lanes[1].reserved_members = 1;
    joint.certify(joint.metadata);
    require(joint.feasible(), "safe alternate farming extension was not certified");
    joint.lanes[0].reserved_members = 1;
    require(!joint.covered(), "independent farming certificates were combined without a joint assessment");
    joint.certify(joint.metadata);
    require(!joint.feasible() && joint.admission->max_eligible_families_per_resource == 4,
        "joint farming reservations exceeded their frozen family constraint");

    auto saved_capacity = [&](char const* name, uint64_t limit, bool first_active = false)
    {
        auto farm = make_farm(name, 1, limit);
        farm.state.fixed_extent = farm.state.capacity_fill = true;
        farm.state.manifest_reserved_bytes = 8192;
        initialize_farming_extents(farm.state);
        farm.metadata += farming_extent_memory(farm.state);
        for (size_t lane = 0; lane < farm.lanes.size(); ++lane)
        {
            auto& current = farm.lanes[lane];
            current.outputs.resize(1); current.outputs[0].members = 1;
            bool const active = first_active && !lane;
            current.ordinal = current.completed_members = active ? 0 : 1;
            current.reserved_members = active ? 1 : 0;
            farm.state.directories[lane].sealed_files = active ? 0 : 1;
        }
        auto body = farming_state_text(farm.state); body += stream_state::digest(body) + '\n';
        for (size_t lane = 0; lane < farm.lanes.size(); ++lane)
        {
            auto const manifest = file_io::native_path(farm.state.directories[lane].directory) / "grow-farm.plan";
            stream_state::atomic_save(manifest, body);
            farm.manifests.emplace_back(manifest, stream_state::stamp(manifest));
            farm.lanes[lane].manifest_charge = farm.lanes[lane].completed_charge = snapshot(manifest, 0).charge();
        }
        return farm;
    };
    using Change = FarmingRun::ExtentChange;
    using Kind = Change::Kind;
    auto batched = saved_capacity("coalesced-compatible", 4);
    auto const before_batch = batched.state;
    std::vector<Change> additions{{Kind::reserve, 0, 1, 1}, {Kind::reserve, 1, 1, 1}};
    batched.revise_extents(additions, batched.metadata);
    require(additions[0].accepted && additions[1].accepted && batched.state.revision == before_batch.revision + 1 &&
        batched.state.parent_digest == stream_state::digest(farming_state_text(before_batch)) &&
        valid_farming_extent_revision(before_batch, batched.state) && batched.covered() && batched.feasible(),
        "compatible independent-lane farming additions did not commit one jointly admitted revision");
    for (size_t lane = 0; lane < batched.lanes.size(); ++lane)
    {
        auto const manifest = file_io::native_path(batched.state.directories[lane].directory) / "grow-farm.plan";
        auto const restored = load_farming_state(manifest, batched.memory_limit);
        require(restored.directories[lane].extents == std::vector<uint16_t>{1, 1} &&
            restored.directories[lane].layout == before_batch.directories[lane].layout &&
            farming_state_text(restored) == farming_state_text(batched.state),
            "coalesced farming publication omitted an addition or changed a frozen identity");
    }
    auto constrained = saved_capacity("coalesced-constrained", 3);
    auto const constrained_before = constrained.state;
    additions = {{Kind::reserve, 0, 1, 1}, {Kind::reserve, 1, 1, 1}};
    constrained.revise_extents(additions, constrained.metadata);
    require(additions[0].accepted && !additions[1].accepted && constrained.feasible() && constrained.covered() &&
        constrained.state.revision == constrained_before.revision + 1 &&
        constrained.state.directories[0].extents == std::vector<uint16_t>{1, 1} &&
        constrained.state.directories[1].extents == std::vector<uint16_t>{1} &&
        constrained.admission->max_eligible_families_per_resource == 3 &&
        valid_farming_extent_revision(constrained_before, constrained.state),
        "joint batch rejection lost a fitting first admission or combined incompatible certificates");
    auto const stable = farming_state_text(constrained.state);
    auto const stamps = constrained.manifests;
    for (auto changes : {std::vector<Change>{{Kind::seal, 0, 1, 1}, {Kind::reserve, 0, 2, 1}},
                         std::vector<Change>{{Kind::reserve, 0, 1, 1}, {Kind::reserve, 1, 9, 1}}})
    {
        bool refused = false;
        try { constrained.revise_extents(changes, constrained.metadata); }
        catch (std::runtime_error const&) { refused = true; }
        require(refused && farming_state_text(constrained.state) == stable && constrained.manifests == stamps,
            "duplicate or invalid coalesced transition changed a valid saved farming revision");
    }
    additions = {{Kind::reserve, 1, 1, 1}};
    bool memory_refused = false;
    try { constrained.revise_extents(additions, constrained.memory_limit); }
    catch (FarmingResourceError const& error) { memory_refused = error.memory_budget; }
    require(memory_refused && !additions[0].accepted && farming_state_text(constrained.state) == stable &&
        constrained.manifests == stamps && constrained.feasible() && constrained.covered(),
        "coalesced assessment memory failure retained a provisional admission or changed the saved revision");
    auto mixed = saved_capacity("coalesced-seal-reserve", 3, true);
    auto const mixed_before = mixed.state;
    std::vector<Change> seal_and_add{{Kind::seal, 0, 0, 1, "total-member-limit"}, {Kind::reserve, 1, 1, 1}};
    mixed.revise_extents(seal_and_add, mixed.metadata);
    require(seal_and_add[1].accepted && mixed.state.revision == mixed_before.revision + 1 &&
        mixed.state.directories[0].sealed_files == 1 && mixed.state.directories[0].fill_stop == "total-member-limit" &&
        mixed.state.directories[1].extents == std::vector<uint16_t>{1, 1} && mixed.feasible() && mixed.covered() &&
        mixed.admission->max_eligible_families_per_resource == 3 && valid_farming_extent_revision(mixed_before, mixed.state),
        "mixed completion and reservation lost the sealed lane's promised demand or joint admission");
    for (auto const& reason : {std::string("group-limit"), std::string("total-member-limit"), std::string{}})
    {
        auto limited = saved_capacity(("coalesced-metadata-" + (reason.empty() ? "capacity" : reason)).c_str(), 4);
        limited.state.manifest_reserved_bytes = 2 * (farming_state_text(limited.state).size() + 65 +
            farming_revision_margin(limited.state) - 1);
        auto body = farming_state_text(limited.state); body += stream_state::digest(body) + '\n';
        for (size_t lane = 0; lane < limited.manifests.size(); ++lane)
        {
            auto& copy = limited.manifests[lane]; stream_state::atomic_save(copy.first, body);
            copy.second = stream_state::stamp(copy.first);
            limited.lanes[lane].manifest_charge = limited.lanes[lane].completed_charge = snapshot(copy.first, 0).charge();
        }
        std::vector<Change> stop{{Kind::reserve, 0, 1, 1, reason}}; stop[0].rejected = Kind::stop;
        limited.revise_extents(stop, limited.metadata);
        require(!stop[0].accepted && stop[0].metadata_rejected &&
            limited.state.directories[0].fill_stop == (reason.empty() ? "metadata-capacity" : reason),
            "metadata fallback changed explicit terminal-limit reason precedence");
    }

    // Compact plan extents must not hide growth of the destination journal.
    auto progress_limited = make_farm("progress-bound-admission", 1, 1000000);
    progress_limited.state.version = 8; progress_limited.state.policy_revision = 1;
    progress_limited.state.identity_k = 18; progress_limited.state.headroom = 0;
    progress_limited.state.fixed_extent = progress_limited.state.capacity_fill = true;
    progress_limited.state.config.deadline_seconds = progress_limited.state.config.challenge_seconds = 1000000;
    progress_limited.state.manifest_reserved_bytes = mib;
    uint64_t alignment = 1;
    for (size_t lane = 0; lane < progress_limited.lanes.size(); ++lane)
    {
        auto& directory = progress_limited.state.directories[lane]; directory.extents = {1}; directory.sealed_files = 1;
        directory.capacity_bytes = directory.storage.capacity_bytes = 512 * mib;
        auto const path = file_io::native_path(directory.directory);
        progress_limited.locks.push_back(std::make_unique<DirectoryLock>(path));
        auto metadata = std::make_shared<FarmingMetadataDirectory>(path, false); metadata->create();
        progress_limited.metadata_directories.push_back(std::move(metadata));
        file_io::Space space{}; require(!file_io::space_path(path, &space), "cannot inspect progress-bound admission fixture");
        alignment = std::max({alignment, uint64_t(space.f_bsize), uint64_t(space.f_frsize)});
    }
    auto progress_bound = [&]
    {
        uint64_t bytes = 0;
        for (size_t lane = 0; lane < progress_limited.lanes.size(); ++lane)
            bytes = sum(bytes, farming_progress_memory_bound(progress_limited.state, lane));
        return bytes;
    };
    auto& progress_directory = progress_limited.state.directories[0];
    progress_limited.state.progress_reserved_bytes = product(farming_update_aligned(
        farming_progress_size_bound(progress_limited.state, 0), alignment), 2);
    while (true)
    {
        progress_directory.extents.push_back(1);
        if (product(farming_update_aligned(farming_progress_size_bound(progress_limited.state, 0), alignment), 2) >
            progress_limited.state.progress_reserved_bytes) { progress_directory.extents.pop_back(); break; }
        require(progress_directory.extents.size() < farming_detail::maximum_files - 1,
            "progress-bound fixture exhausted the permanent file limit");
    }
    progress_directory.extents.reserve(progress_directory.extents.size() + 1);
    for (size_t lane = 0; lane < progress_limited.lanes.size(); ++lane)
    {
        auto& directory = progress_limited.state.directories[lane]; directory.sealed_files = directory.extents.size();
        progress_limited.lanes[lane].ordinal = progress_limited.lanes[lane].completed_members = directory.sealed_files;
    }
    progress_limited.metadata = sum(progress_limited.metadata,
        sum(farming_extent_memory(progress_limited.state), progress_bound()));
    auto save_progress_parent = [&]
    {
        auto body = farming_state_text(progress_limited.state); body += stream_state::digest(body) + '\n';
        progress_limited.manifests.clear(); progress_limited.manifest_charge = 0;
        for (size_t lane = 0; lane < progress_limited.lanes.size(); ++lane)
        {
            auto const manifest = progress_limited.metadata_directories[lane]->path / "grow-farm.plan";
            stream_state::atomic_save(manifest, body);
            progress_limited.manifests.emplace_back(manifest, stream_state::stamp(manifest));
            auto& current = progress_limited.lanes[lane];
            current.manifest_charge = current.completed_charge = snapshot(manifest, 0).charge();
            progress_limited.manifest_charge = sum(progress_limited.manifest_charge, current.manifest_charge);
        }
    };
    save_progress_parent();
    auto const progress_parent = farming_state_text(progress_limited.state);
    auto const progress_stamps = progress_limited.manifests;
    auto const metadata_before_rejection = progress_limited.metadata;
    auto const next_ordinal = progress_directory.extents.size();
    std::vector<Change> progress_add{{Kind::reserve, 0, next_ordinal, 1}};
    progress_limited.revise_extents(progress_add, progress_limited.metadata);
    require(!progress_add[0].accepted && progress_add[0].metadata_rejected &&
        farming_state_text(progress_limited.state) == progress_parent && progress_limited.manifests == progress_stamps &&
        progress_limited.metadata == metadata_before_rejection &&
        !fs::exists(progress_limited.metadata_directories[0]->path / "grow-farm.progress"),
        "future grant bypassed progress bytes or retained provisional journal memory before publication");
    progress_directory.extents.push_back(1);
    progress_limited.state.progress_reserved_bytes = product(farming_update_aligned(
        farming_progress_size_bound(progress_limited.state, 0), alignment), 2);
    progress_directory.extents.pop_back(); save_progress_parent();
    auto const before_progress_memory = progress_bound();
    auto const before_progress_extents = farming_extent_memory(progress_limited.state);
    auto const before_progress_certificate = progress_limited.certificate_memory();
    auto const before_progress_metadata = progress_limited.metadata;
    progress_add = {{Kind::reserve, 0, next_ordinal, 1}};
    progress_limited.revise_extents(progress_add, progress_limited.metadata);
    require(progress_add[0].accepted && progress_limited.metadata ==
        before_progress_metadata + (progress_bound() - before_progress_memory) +
        (farming_extent_memory(progress_limited.state) - before_progress_extents) +
        (progress_limited.certificate_memory() - before_progress_certificate),
        "admitted future grant did not retain its larger journal and certificate memory allowance");

    auto saved = make_farm("saved", 1, 3);
    saved.state.version = 5; // Retain strict legacy replica-build coverage.
    auto const manifest = root / "farming-admission.plan";
    auto const text = farming_state_text(saved.state);
    stream_state::atomic_save(manifest, text + stream_state::digest(text) + '\n');
    FarmingRun resumed; resumed.state = load_farming_state(manifest, saved.memory_limit);
    resumed.memory_limit = saved.memory_limit; resumed.metadata = saved.metadata; resumed.lanes.resize(2);
    for (size_t lane = 0; lane < resumed.lanes.size(); ++lane)
    {
        require(resumed.state.directories[lane].storage.resource == 0,
            "saved farming storage lost its shared physical-resource assignment");
        resumed.lanes[lane].outputs.resize(1); resumed.lanes[lane].outputs[0].members = 1;
        resumed.lanes[lane].ordinal = 1;
    }
    resumed.lanes[0].reserved_members = 1; resumed.certify(resumed.metadata);
    require(resumed.feasible() && resumed.admission && resumed.admission->max_eligible_families_per_resource == 3,
        "resumed shared-resource farming extension was not assessed beyond its forecast");

    auto const replica = file_io::native_path(saved.state.directories.back().directory) / "grow-farm.plan";
    auto const locator = file_io::native_path(saved.state.directories.front().directory) / "grow-farm.plan";
    auto const digest = stream_state::digest(text);
    stream_state::atomic_save(locator, text + digest + '\n');
    stream_state::atomic_save(replica, text + digest + '\n');
    auto const original_replica = contents(locator);
    auto discover = [&]
    {
        Arguments args; args.plan_only = true; args.target = locator.parent_path(); args.max_ram = saved.memory_limit;
        return farming_arguments(args);
    };
    auto duplicates = discover();
    require(duplicates.saved && duplicates.digest == digest && duplicates.directories.size() == saved.state.directories.size(),
        "identical farming replicas changed the discovered job");
    auto const formatted = text + '\n';
    stream_state::atomic_save(replica, formatted + stream_state::digest(formatted) + '\n');
    auto noncanonical = discover();
    require(noncanonical.saved && noncanonical.digest == digest && !noncanonical.pending,
        "equivalent noncanonical farming replica changed the canonical revision");
    for (auto const& copy : noncanonical.copies) if (copy.stamp)
        require(copy.digest == digest, "noncanonical farming replica retained its raw checksum as revision identity");
    stream_state::atomic_save(replica, text + std::string(64, '0') + '\n');
    bool corrupt_replica = false;
    try { (void)discover(); }
    catch (std::runtime_error const& error)
    {
        auto const diagnostic = std::string_view(error.what());
        corrupt_replica = diagnostic.find("checksum mismatch") != diagnostic.npos &&
            diagnostic.find(file_io::path_text(replica)) != diagnostic.npos;
    }
    require(corrupt_replica && contents(locator) == original_replica,
        "later farming replica bypassed its checksum check");
    auto foreign_build = text;
    auto const build = std::string(GROW_IDENTITY);
    foreign_build.replace(foreign_build.find(build), build.size(), "different grow build");
    stream_state::atomic_save(replica, foreign_build + stream_state::digest(foreign_build) + '\n');
    bool foreign_replica = false;
    try { (void)discover(); }
    catch (std::runtime_error const& error)
    { foreign_replica = std::string(error.what()).find("original grow build") != std::string::npos; }
    require(foreign_replica && contents(locator) == original_replica,
        "later farming replica bypassed its saved-build validation");

    auto const exclusive_directory = root / "exclusive-farming-publication";
    fs::create_directory(exclusive_directory);
    auto const exclusive_path = exclusive_directory / "grow-farm.plan";
    FarmingJob::Copy exclusive_copy{exclusive_path, {}, {}, false};
    exclusive_copy.check();
    auto const exclusive_pending = stage_farming_state(exclusive_path, saved.state);
    auto const prepared = contents(exclusive_pending);
    bool exclusive_rejected = false;
    try { stream_state::atomic_save(exclusive_pending, "conflicting pending revision\n", false); }
    catch (std::exception const&) { exclusive_rejected = true; }
    require(exclusive_rejected && contents(exclusive_pending) == prepared,
        "exclusive farming staging replaced an existing pending revision");
    // A competing file appears after the controller validated its absence.
    std::string const competing = "concurrently saved job\n";
    stream_state::atomic_save(exclusive_path, competing);
    exclusive_rejected = false;
    try { publish_farming_state(exclusive_pending, exclusive_path, exclusive_copy.stamp.has_value()); }
    catch (std::runtime_error const&) { exclusive_rejected = true; }
    require(exclusive_rejected && contents(exclusive_pending) == prepared &&
        contents(exclusive_path) == std::vector<uint8_t>(competing.begin(), competing.end()),
        "exclusive farming publication replaced a concurrently appearing job");
    for (auto const& entry : fs::directory_iterator(exclusive_directory))
        require(entry.path() == exclusive_path || entry.path() == exclusive_pending,
            "failed exclusive farming publication retained a private temporary file");
    publish_farming_state(exclusive_pending, exclusive_path, true);
    require(contents(exclusive_path) == prepared && !fs::exists(exclusive_pending),
        "validated farming-parent replacement failed");

    auto partial = make_farm("partial-topology", 1, 3);
    for (auto& directory : partial.state.directories)
    {
        directory.directory_identity = farming_directory_identity(directory.directory);
        directory.resource = directory.storage.resource = 1;
        directory.layout.schedule = 1;
        directory.identity_resources = 2; directory.identity_resource = 1;
    }
    partial.state.estimate.destinations.clear();
    for (auto const& directory : partial.state.directories)
        partial.state.estimate.destinations.push_back(directory.layout);
    auto absent = partial.state.directories.front();
    absent.directory = (root / "offline-topology").string(); absent.directory_identity = "offline";
    absent.resource = absent.storage.resource = 0;
    absent.layout.schedule = 0; absent.layout.resource_rank = 0; absent.layout.resource_lanes = 1;
    absent.identity_resource = 0;
    absent.layout.files = absent.layout.total_members = absent.layout.families = 0;
    partial.state.directories.push_back(absent);
    partial.state.estimate.destinations.push_back(absent.layout);
    partial.state.fixed_extent = true;
    // This synthetic job bypasses farming_arguments. Supply the same
    // identity a read-only review restores before scanning for renamed files.
    partial.state.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    partial.state.fingerprint = farming_fingerprint(saved_farming_keys(partial.state));
    FarmingJob job; job.saved = partial.state;
    for (auto const& directory : partial.state.directories) job.directories.push_back(directory.directory);
    Arguments preview; preview.plan_only = true; preview.max_ram = 512 * mib;
    preview.seed = partial.state.seed; preview.farmer = partial.state.farmer; preview.pool_ph = partial.state.pool;
    preview.k = partial.state.config.k; preview.strength = partial.state.config.strength;
    auto available = farming_run(preview, nullptr, job);
    require(available->available[0] && available->available[1] && !available->available[2],
        "partial topology compared renumbered resource IDs instead of available resource relationships");
    job.saved->directories[1].resource = job.saved->directories[1].storage.resource = 0;
    bool changed_topology = false;
    try { (void)farming_run(preview, nullptr, job); }
    catch (std::runtime_error const& error)
    { changed_topology = std::string(error.what()).find("storage topology changed") != std::string::npos; }
    require(changed_topology, "offline destination bypassed changed storage topology among available members");

#ifdef GROW_TEST_WRAP_PWRITE
    for (bool pending_source : {true, false})
    {
        auto const directory = root / (pending_source ? "changed-pending" : "appeared-parent");
        auto const left = directory / "a", right = directory / "b";
        fs::create_directories(left); fs::create_directory(right);
        Arguments options; options.command = "fill"; options.directory_farm = true;
        options.target = left; options.destinations.push_back(right);
        options.k = 18; options.group_members = 1; options.collection = 0;
        options.farming_max_eligible_groups = 4;
        options.capacity = 64 * mib; options.headroom = 0; options.max_ram = 512 * mib;
        options.max_groups = options.max_total_members = 1;
        auto job = farming_arguments(options);
        auto const pending = farming_metadata_path(right, "grow-farm.plan.next", false), published = farming_metadata_path(left, "grow-farm.plan", false);
        std::promise<void> started, release;
        auto ready = started.get_future();
        producer_thread = std::this_thread::get_id();
        background_write_started = &started; background_write_release = release.get_future().share();
        background_check_target = pending.string();
        background_write_timed_out = false; background_check_after = true; hold_background_check = true;
        auto writer = std::async(std::launch::async, [&]
        {
            try
            {
                auto run = farming_run(options, nullptr, job);
                if (!run->feasible()) return run->infeasibility_reason();
            }
            catch (std::runtime_error const& error) { return std::string(error.what()); }
            return std::string{};
        });
        bool const paused = ready.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
        auto const changed = pending_source ? pending : published;
        std::string const replacement = "unrelated replacement\n";
        if (paused) stream_state::atomic_save(changed, replacement);
        release.set_value();
        auto const error = writer.get();
        hold_background_check = false; background_check_after = false; background_check_target.clear();
        background_write_started = nullptr;
        require(paused && !background_write_timed_out &&
            error.find(pending_source ? "pending farming revision changed" : "farming job appeared") != std::string::npos,
            "concurrent farming metadata change bypassed its publication audit: " + error);
        require(!fs::exists(farming_metadata_path(right, "grow-farm.plan", false)) && (!pending_source || !fs::exists(published)),
            "farming metadata conflict published part of the job before rejection");
        require(contents(changed) == std::vector<uint8_t>(replacement.begin(), replacement.end()),
            "farming publication overwrote concurrently replaced metadata");
    }
#endif
}

void output_reservations(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    auto const directory = root / "output-reservations", scratch = root / "output-reservation-scratch";
    fs::create_directory(directory); fs::create_directory(scratch);
    auto const path = directory / "external.gplot";
    cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = 512 * mib;
    ExternalConfig external; external.scratch.push_back({scratch.string(), 128 * mib});
    external.segment_bytes = mib;
    Construction engine(path.string(), cfg, false, identity(), "external", external);
    engine.confirm_identity();
    require(engine.append(input.subspan(0, 1)).accepted, "output reservation contribution did not fit");
    auto const inspected = ExternalEngine::inspect(path.string(), cfg.memory_limit_bytes);
    require(inspected.metadata_reserved_bytes >= inspected.metadata_occupied_bytes,
        "output reservation fixture exceeded its metadata envelope");
    auto output = snapshot(path, 0); output.reservation = UINT64_MAX;
    require(output_auxiliary(path, output, cfg.memory_limit_bytes).has_value(),
        "active output reservation was not discovered");
    require(output.charge() == inspected.peak_bytes,
        "active external metadata was omitted or counted twice in aggregate capacity");
    (void)output_auxiliary(path, output, cfg.memory_limit_bytes);
    require(output.charge() == inspected.peak_bytes, "repeated active inspection accumulated a reservation");

    // Keep an unrelated file in the owned namespace so ordinary handoff must
    // authenticate and retain its retired metadata, as for changed scratch.
    std::optional<fs::path> owned;
    for (auto const& entry : fs::directory_iterator(scratch))
        if (entry.is_directory()) { owned = entry.path(); break; }
    require(owned.has_value(), "output reservation fixture has no scratch namespace");
    { std::ofstream file(*owned / "preserved"); file.put('!'); }
    (void)engine.finish(); engine.release_external();
    require(!engine.scratch_cleanup_complete, "changed scratch did not retain retired metadata");
    auto const completed = snapshot(path, 0);
    output.bytes = completed.bytes; output.allocated = completed.allocated;
    std::optional<fs::path> holder;
    for (auto const& entry : fs::directory_iterator(directory))
        if (entry.path().filename().string().starts_with(path.filename().string() + ".external.retired-"))
        { holder = entry.path(); break; }
    require(holder.has_value(), "completed output has no authenticated retired holder");
    auto const retired = ExternalEngine::inspect_retired(path.string(), holder->string(), cfg.memory_limit_bytes);
    require(!output_auxiliary(path, output, cfg.memory_limit_bytes) && !output.reservation &&
        output.auxiliary == retired.metadata_reserved_bytes && output.retired == retired.metadata_reserved_bytes &&
        output.charge() == grow_add(std::max(completed.bytes, completed.allocated), retired.metadata_reserved_bytes),
        "retired metadata retained the old target peak or changed ordinary output accounting");

    auto const ordinary = directory / "ordinary.gplot";
    complete(ordinary, input.subspan(0, 1), false, cfg);
    auto plain = snapshot(ordinary, 0); plain.reservation = UINT64_MAX;
    require(!output_auxiliary(ordinary, plain, cfg.memory_limit_bytes) && !plain.reservation && !plain.auxiliary &&
        plain.charge() == std::max(plain.bytes, plain.allocated),
        "ordinary output inspection retained an unrelated reservation or metadata charge");
}

void published_retired_external_layout(fs::path const& root, Members input, Config cfg, bool legacy)
{
    using namespace grow_controller_test;
    auto const scratch = root / "published-retired-scratch"; fs::create_directory(scratch);
    auto state = farming_format_fixture(6); state.capacity_fill = false;
#ifndef GROW_TEST_WRAP_PWRITE
    state.directories.resize(1);
#else
    auto const probe_path = root / "retired-receipt-xattr-probe";
    int const probe = ::open(probe_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    require(probe >= 0, "cannot create retired receipt capability probe");
    bool const native_receipt = !::fsetxattr(probe, "user.xchplot2.retired-test", "", 0, 0);
    require(!::close(probe) && !::unlink(probe_path.c_str()), "cannot remove retired receipt capability probe");
    if (native_receipt) state.directories.push_back(state.directories.back());
#endif
    state.seed = std::string(64, 'a'); state.seed_owner.clear(); state.pool = std::string(64, '4');
    state.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    Arguments args; args.seed = state.seed; args.farmer = state.farmer; args.pool_ph = state.pool;
    args.k = state.config.k; args.strength = state.config.strength; Keys keys(args);
    std::vector<fs::path> directories;
    std::vector<fs::path> holders;
    std::vector<fs::path> runtime_roots(state.directories.size());
    std::vector<ConstructionPathBinding> root_bindings;
    cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = 512 * mib;
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
    {
        auto directory = root / ("published-retired-" + std::to_string(lane)); fs::create_directory(directory); directories.push_back(directory);
        auto& saved = state.directories[lane]; saved.directory = file_io::path_text(directory);
        saved.directory_identity = farming_directory_identity(directory);
        saved.identity_resources = state.directories.size(); saved.identity_resource = lane;
        saved.layout.files = saved.layout.total_members = saved.layout.group_members = 1;
        FarmingReplotDirectory metadata(directory, state.job_id, true, legacy);
        auto const target = migration_stage_path(directory, state.job_id, lane, legacy);
        ExternalConfig external; external.scratch.push_back({scratch.string(), 128 * mib}); external.segment_bytes = mib;
        auto construct = [&]
        {
            auto requested = initial_identity(farming_identity(keys, saved, 0));
            Construction engine(target.string(), cfg, false, requested, "external", external); engine.confirm_identity();
            require(engine.append(input.subspan(0, 1)).accepted, "published-retired fixture did not admit its member");
            if (!lane)
            {
                for (auto const& entry : fs::directory_iterator(scratch)) if (entry.is_directory())
                { std::ofstream file(entry.path() / "preserved"); file.put('!'); break; }
            }
#ifdef GROW_TEST_WRAP_PWRITE
            fail_retired_xattr = lane == 1;
#endif
            (void)engine.finish(); engine.release_external();
#ifdef GROW_TEST_WRAP_PWRITE
            fail_retired_xattr = false;
            require(engine.scratch_cleanup_complete == bool(lane), "clean and changed retired fixtures lost their distinct cleanup state");
#endif
        };
#ifdef GROW_TEST_WRAP_PWRITE
        if (lane == 2)
        {
            auto const child = ::fork(); require(child >= 0, "cannot fork retired publication receipt fixture");
            if (!child)
            { ::setenv("XCHPLOT2_GROW_FAILPOINT", "external-handoff-checkpoint-removed", 1); construct(); std::_Exit(1); }
            int status = 0; require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
                "retired publication did not stop after its inode receipt was durable");
        }
        else
#endif
            construct();
        for (auto const& entry : fs::directory_iterator(target.parent_path()))
            if (file_io::path_text(entry.path().filename()).starts_with(file_io::path_text(target.filename()) + ".external.retired-"))
                holders.push_back(entry.path());
        require(holders.size() == lane + 1, "published fixture lost its retained terminal record");
        if (lane == 2) require(!fs::exists(holders.back() / "checkpoint"), "inode receipt fixture retained its ordinary checkpoint");
        else require(fs::exists(holders.back() / "checkpoint"), "checkpoint publication fixture lost its terminal checkpoint");
        auto const published = group_path(directory, 0, state.job_id);
        require(!file_io::rename_file(target, published, false), "cannot publish external alias fixture");
        auto alias = retired_farming_publication(state, target, cfg.memory_limit_bytes, &keys, {}, nullptr, legacy);
        require(alias.has_value(), "fixed saved assignment lost its terminal publication alias");
        auto inspected = ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), *alias, cfg.memory_limit_bytes);
        require(inspected.complete && inspected.members == 1 && (lane == 2 || inspected.metadata_occupied_bytes),
            "published terminal ownership lost its metadata allocation");
        auto output = snapshot(published, 0);
        auto resolve = [&](fs::path const& original, fs::path const& requested) { return retired_farming_publication(state, original, cfg.memory_limit_bytes, &keys, requested, nullptr, legacy); };
        require(!output_auxiliary(published, output, cfg.memory_limit_bytes, {}, resolve, legacy, {}, FarmingPathExclusions{}, directory, state.job_id) &&
            output.retired == inspected.metadata_occupied_bytes && output.auxiliary_allocated == inspected.metadata_occupied_bytes,
            "ordinary fixed-farm accounting omitted published stage metadata");
        auto rejects = [&](auto operation)
        { bool rejected = false; try { operation(); } catch (std::runtime_error const&) { rejected = true; }
          require(rejected, "unreviewed terminal publication alias was accepted"); };
        require(alias->parent.has_value() != legacy, "migration alias did not retain its explicit publication parent authority");
        auto const misplaced = scratch / holders.back().filename(); fs::rename(holders.back(), misplaced);
        rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), misplaced.string(), *alias); });
        fs::rename(misplaced, holders.back());
        if (!legacy)
        {
            auto missing = *alias; missing.parent.reset();
            rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), missing); });
            auto wrong = *alias; wrong.parent->file.inode ^= UINT64_C(1);
            rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), wrong); });
            wrong = *alias; wrong.path = file_io::path_text(scratch / "unreviewed.plot2");
            rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), wrong); });
            auto const expected_root = saved.directory_identity; saved.directory_identity = "unreviewed destination";
            rejects([&] { (void)retired_farming_publication(state, target, cfg.memory_limit_bytes, &keys, {}, nullptr, legacy); });
            saved.directory_identity = expected_root;
            auto const original_parent = target.parent_path(), retained_parent = original_parent.parent_path() / "retained-stage-parent";
            fs::rename(original_parent, retained_parent); fs::create_directory(original_parent);
            fs::permissions(original_parent, fs::perms::owner_all);
            fs::rename(retained_parent / holders.back().filename(), holders.back());
            rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), *alias); });
            fs::rename(holders.back(), retained_parent / holders.back().filename()); fs::remove(original_parent);
            fs::rename(retained_parent, original_parent);
        }
        auto bad = *alias; ++bad.stamp.bytes;
        rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), bad); });
        bad = *alias; ++bad.identity.header.group_size;
        rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), bad); });
        { std::ofstream file(target); file << "reappeared original"; }
        rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), *alias); });
        fs::remove(target);
        auto const retained = directory / "original-publication"; fs::rename(published, retained);
        fs::copy_file(retained, published);
        rejects([&] { (void)retired_farming_publication(state, target, cfg.memory_limit_bytes, &keys, {}, nullptr, legacy); });
        auto const substituted = retired_farming_publication(state, target, cfg.memory_limit_bytes, &keys, published, nullptr, legacy);
        require(substituted.has_value(), "a copied header could not be examined against its terminal record");
        rejects([&] { (void)ExternalEngine::inspect_retired_published(target.string(), holders.back().string(), *substituted); });
        fs::remove(published); fs::rename(retained, published);
        auto const current = root / ("published-retired-current-" + std::to_string(lane));
        auto const relative_holder = holders.back().lexically_relative(directory);
        fs::rename(directory, current); fs::create_directory(directory); directories[lane] = runtime_roots[lane] = current;
        holders.back() = current / relative_holder;
        root_bindings.push_back({directory.string(), current.string(), saved.directory_identity});
        auto const current_stage = migration_stage_path(current, state.job_id, lane, legacy);
        auto const current_published = group_path(current, 0, state.job_id);
        auto rebound = retired_farming_publication(state, current_stage, cfg.memory_limit_bytes, &keys, {}, nullptr, legacy, runtime_roots);
        require(rebound && saved.directory == directory.string(), "retired migration runtime alias changed its immutable saved assignment");
        auto rebound_inspection = ExternalEngine::inspect_retired_published(current_stage.string(), holders.back().string(), *rebound,
            cfg.memory_limit_bytes, root_bindings);
        auto current_output = snapshot(current_published, 0);
        auto current_resolve = [&](fs::path const& original, fs::path const& requested)
        { return retired_farming_publication(state, original, cfg.memory_limit_bytes, &keys, requested, nullptr, legacy, runtime_roots); };
        require(!output_auxiliary(current_published, current_output, cfg.memory_limit_bytes, {}, current_resolve, legacy, root_bindings, FarmingPathExclusions{}, current, state.job_id) &&
            current_output.retired == rebound_inspection.metadata_occupied_bytes,
            "moved retired migration alias lost its checked native metadata reservation");
        auto wrong_roots = runtime_roots; wrong_roots[lane] = scratch;
        rejects([&] { (void)retired_farming_publication(state, migration_stage_path(scratch, state.job_id, lane, legacy),
            cfg.memory_limit_bytes, &keys, {}, nullptr, legacy, wrong_roots); });
    }
    PublishedRetirements publications{directories, [&](fs::path const& original, fs::path const& requested)
        { return retired_farming_publication(state, original, cfg.memory_limit_bytes, &keys, requested, nullptr, legacy, runtime_roots); }, state.job_id, legacy};
    ScratchPool pool(std::vector<fs::path>{scratch}, 0, 1);
    preserve_published_retired(pool, publications, cfg.memory_limit_bytes, {}, root_bindings);
    bool rejected = false; try { pool.seal_recovery(); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "another destination's preserved scratch bypassed the shared temporary cap");
}
void published_retired_external(fs::path const& root, Members input, Config cfg)
{
    for (bool legacy : {true, false})
    {
        auto const directory = root / (legacy ? "legacy-retired-publications" : "private-retired-publications");
        fs::create_directory(directory); published_retired_external_layout(directory, input, cfg, legacy);
    }
}

void farming_update_protocol(fs::path const& root, FarmingState state, uint64_t memory)
{
    using namespace grow_controller_test;
    require(!farming_update_allocation(root / "absent-update-metadata"), "read-only destination preview required private mailbox creation");
    auto const first = root / "update-first", second = root / "update-second";
    fs::create_directory(first); fs::create_directory(second);
    state.version = 8; state.applied_update.clear(); state.request_floor = 0;
    state.directories = {state.directories.front(), state.directories.front()};
    for (size_t i = 0; i < state.directories.size(); ++i)
    {
        auto& directory = state.directories[i]; auto const path = i ? second : first;
        directory.directory = file_io::path_text(path); directory.directory_identity = farming_directory_identity(path);
        FarmingMetadataDirectory metadata(path, false); metadata.create();
    }
    state.update_reserved_bytes = farming_update_reservation(farming_update_text(farming_update_snapshot(state)).size() + 4096, 4096);
    state.manifest_reserved_bytes = 2 * mib;
    auto save = [&]
    {
        auto body = farming_state_text(state); body += stream_state::digest(body) + '\n';
        for (auto const& directory : state.directories)
            stream_state::atomic_save(farming_metadata_path(file_io::native_path(directory.directory), "grow-farm.plan", false), body);
    };
    save();
    {
        auto const left = farming_metadata_path(first, "grow-farm.plan", false);
        auto const right = farming_metadata_path(second, "grow-farm.plan", false);
        auto const body = farming_state_text(state);
        auto const checksum = stream_state::digest(body);
        auto const left_stamp = stream_state::stamp(left), right_stamp = stream_state::stamp(right);
        FarmingStateReader replicas;
        require(replicas.read(left, memory, left_stamp).body == body && replicas.read(right, memory, right_stamp).stamp == right_stamp,
            "identical farming plans lost their individual stamps");
        FarmingUpdateMailbox::Poll poll(state);
        auto observe = [&] {
            FarmingUpdateMailbox current(state, false, &poll, memory);
            require(current.complete() && !current.locked(), "plan polling lost a member or became a writer");
        };
        observe();
        observe();
        auto reject = [&](std::string const& record, std::string_view reason)
        {
            stream_state::atomic_save(right, record);
            auto rejects = [&](auto read)
            {
                bool rejected = false;
                try { read(); }
                catch (std::runtime_error const& error) { rejected = std::string_view(error.what()).find(reason) != std::string_view::npos; }
                require(rejected, "a different farming replica escaped validation");
            };
            rejects(observe);
            for (bool writer : {false, true})
                rejects([&] { FarmingUpdateMailbox mailbox(state, false, writer, memory); });
        };
        auto damaged = body;
        damaged.front() ^= 1;
        reject(damaged + checksum + '\n', "checksum mismatch");
        reject(body + stream_state::digest(damaged) + '\n', "checksum mismatch");
        auto foreign = state;
        foreign.job_id.front() = foreign.job_id.front() == 'a' ? 'b' : 'a';
        auto const other = farming_state_text(foreign);
        reject(other + stream_state::digest(other) + '\n', "belongs to another job");
        save();
        observe();
    }
    auto propose = [&](uint64_t capacity, uint64_t headroom)
    {
        auto update = farming_update_snapshot(state); update.capacity = capacity; update.headroom = headroom;
        farming_update_preconditions(update, state); return update;
    };
    auto changed = propose(state.capacity + mib, state.headroom);
    for (unsigned version : {3u, 4u, 5u, FarmingUpdate::current_version})
    {
        auto update = farming_update_snapshot(state); update.version = version; update.generation = 1;
        auto const order = version >= 5 ? FarmingCollectionOrder::consecutive : FarmingCollectionOrder::fixed;
        if (version >= 6)
        {
            update.config.objective = FarmingObjective::idle;
            update.config.standby_seconds = 300;
            update.config.wake_ms = 250;
        }
        update.config.collection_order = order; update.config.collection_override = 255; update.config.collection_slots_override = 1;
        farming_update_preconditions(update, state, {"collection", "collection-slots", "collection-order"});
        update.id = farming_update_id(update);
        auto const body = farming_update_text(update);
        auto const read = parse_farming_update(body);
        auto const rebased = farming_update_rebase(read, state);
        require(body.find(version == 3 ? "\"meta-group\"" : "\"collection\"") != body.npos &&
            body.find(version == 3 ? "\"meta-slots\"" : "\"collection-slots\"") != body.npos &&
            body.find(version == 3 ? "\"fixed-meta\"" : version == 4 ? "\"fixed-collection\"" : "\"collection-order\"") != body.npos &&
            read.expected == update.expected && farming_update_text(read) == body && farming_update_id(read) == update.id &&
            rebased.config == update.config,
            "collection update lost its saved identity or failed to apply to the current plan");
    }
    auto legacy = changed; legacy.version = 2; legacy.id = std::string(64, 'f');
    auto legacy_body = farming_update_text(legacy); legacy_body += stream_state::digest(legacy_body) + '\n';
    auto const legacy_path = farming_metadata_path(first, "grow-farm.update", false);
    stream_state::atomic_save(legacy_path, legacy_body, false);
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        auto pending = mailbox.next(state);
        require(pending && pending->update.version == 2 && pending->update.id == legacy.id,
            "existing legacy waiting request was not imported");
    }
    std::ostringstream old_error;
    old_error << "ordinary-group-farming-update-error-v1\n" << std::quoted(legacy.id) << ' ' << std::quoted("legacy refusal") << '\n';
    auto error_body = old_error.str(); error_body += stream_state::digest(error_body) + '\n';
    stream_state::atomic_save(farming_metadata_path(first, "grow-farm.update.error", false), error_body, false);
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        require(mailbox.receipt(legacy.id)->status == "refused" && mailbox.receipt(legacy.id)->reason == "legacy refusal",
            "legacy terminal refusal was lost during import");
        mailbox.compact();
        require(!fs::exists(legacy_path) && mailbox.records().empty(), "acknowledged legacy request retained authority");
    }
    auto advance_policy = [&](FarmingState& after, FarmingState const& before)
    {
        after.revision = before.revision + 1; after.policy_revision = after.revision;
        after.parent_digest = stream_state::digest(farming_state_text(before));
        if (after.version >= 9) farming_record_parent(after, before.revision, after.parent_digest);
    };
    auto unrelated = state; ++unrelated.headroom; unrelated.request_floor = 7;
    advance_policy(unrelated, state);
    require(farming_policy_digest(state) == farming_policy_digest([&] { auto copy = state; copy.request_floor = 7; return copy; }()),
        "history compaction invalidated policy identity");
    auto rebased = farming_update_rebase(changed, unrelated);
    require(rebased.capacity == changed.capacity && rebased.headroom == unrelated.headroom,
        "disjoint queued fields did not rebase");
    unrelated.capacity += 2 * mib;
    bool conflict = false;
    try { (void)farming_update_rebase(changed, unrelated); }
    catch (std::runtime_error const& error) { conflict = std::string(error.what()).find("capacity-bytes") != std::string::npos; }
    require(conflict, "queued scalar conflict lacked its exact field");
    std::string replay_body, replay_id;
    auto const interrupted = farming_metadata_path(first, "grow-farm.update.floor.partial.Ab12Cd", false);
    { std::ofstream out(interrupted); out << "interrupted private replacement"; }
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        require(!fs::exists(interrupted), "interrupted atomic-save allocation was not reclaimed under its request lock");
        require(mailbox.locked() && mailbox.complete(), "complete update replicas were not locked");
        auto const first_id = mailbox.submit(changed);
        require(mailbox.submit(changed) == first_id && mailbox.receipt(first_id)->status == "accepted",
            "duplicate request changed identity or lost its durable acceptance");
        auto independent = propose(state.capacity, state.headroom + mib);
        auto const merged_id = mailbox.submit(independent);
        require(merged_id != first_id && mailbox.receipt(first_id)->status == "superseded" && mailbox.submit(independent) == merged_id,
            "compatible queued edits did not converge to one idempotent replacement");
        auto next = mailbox.next(state);
        require(next && next->update.id == merged_id && next->update.capacity == changed.capacity && next->update.headroom == independent.headroom,
            "queued replacement discarded an earlier compatible field");
        auto reset = propose(state.capacity, state.headroom);
        farming_update_preconditions(reset, state, {"capacity-bytes"});
        auto const reset_id = mailbox.submit(reset);
        next = mailbox.next(state);
        require(next && next->update.id == reset_id && next->update.capacity == state.capacity && next->update.headroom == independent.headroom,
            "explicit queued reset discarded an unrelated waiting field");
        for (auto const& record : mailbox.records()) if (record.file.update.id == reset_id)
        { replay_body = record.body; replay_id = reset_id; }
        require(mailbox.cancel() && mailbox.receipt(reset_id)->status == "cancelled" && !mailbox.actionable(),
            "cancelled requests retained actionable policy authority");
        mailbox.compact();
        require(mailbox.records().empty() && mailbox.floor(), "acknowledged terminal history did not compact");
        auto pause = farming_update_snapshot(state); pause.capacity = changed.capacity; pause.action = "pause";
        farming_update_preconditions(pause, state, {"control"});
        auto const pause_id = mailbox.submit(pause);
        auto const resume_id = mailbox.submit_control("resume");
        next = mailbox.next(state);
        auto const effective = farming_control_view(state, mailbox.records(), mailbox.control_state());
        require(next && next->update.id == pause_id && next->update.action == "pause" && next->update.capacity == changed.capacity &&
            effective.control == "active" && !resume_id.empty() && mailbox.receipt(pause_id)->status == "accepted",
            "local resume changed a separate pending policy request or lost its effective control");
        mailbox.cancel(); mailbox.compact();
        auto control = [&](std::string action, std::vector<std::string> targets)
        {
            auto update = farming_update_snapshot(state); update.action = std::move(action); update.action_destinations = std::move(targets);
            std::set<std::string> fields;
            if (update.action_destinations.empty()) fields.insert("control");
            else for (auto const& id : update.action_destinations) fields.insert("control:" + id);
            farming_update_preconditions(update, state, fields); return update;
        };
        auto const a = state.directories.front().directory_identity, b = state.directories.back().directory_identity;
        (void)mailbox.submit(control("pause", {a}));
        (void)mailbox.submit(control("drain", {b}));
        (void)mailbox.submit(control("retire", {}));
        auto resume_both = control("resume", {a, b});
        auto const full_id = mailbox.submit(resume_both);
        require(mailbox.pending().size() == farming_update_slots && mailbox.submit(resume_both) == full_id,
            "idempotent request was refused at the unresolved queue bound");
        auto paused = state; advance_policy(paused, state);
        paused.directories.front().control = "paused"; paused.directories.back().control = "draining";
        for (auto const& record : mailbox.records()) if (record.file.update.id == full_id)
            require(farming_update_rebase(record.file.update, paused).action == "resume",
                "overlapping queued controls lost their reviewed predecessor field values");
        mailbox.cancel(); mailbox.compact();
    }
    auto const offline_first = root / "update-first-offline", offline_second = root / "update-second-offline";
    fs::rename(first, offline_first); fs::create_directory(first);
    std::string pause_id, headroom_id;
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        require(mailbox.locked() && !mailbox.complete() && mailbox.manifest().parent_path().parent_path() == second,
            "missing original destination prevented another matching member from accepting intent");
        auto pause = farming_update_snapshot(state); pause.action = "pause";
        pause.action_destinations = {state.directories.front().directory_identity};
        farming_update_preconditions(pause, state);
        pause_id = mailbox.submit(pause);
        require(!mailbox.actionable() && mailbox.pending().size() == 1, "offline policy request repeatedly interrupted local progress");
    }
    fs::remove(first); fs::rename(offline_first, first); fs::rename(second, offline_second);
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        headroom_id = mailbox.submit(propose(state.capacity, state.headroom + mib));
    }
    fs::rename(offline_second, second);
    auto commit = [&](FarmingUpdate const& update)
    {
        auto const before = state;
        state.config = update.config; state.profile_metadata = update.profile;
        state.capacity = update.capacity; state.headroom = update.headroom;
        state.max_groups = update.max_groups; state.max_total_members = update.max_total_members;
        if (!update.action.empty())
        {
            if (update.action_destinations.empty()) state.control = farming_update_control(update.action);
            else for (auto& directory : state.directories)
                if (std::find(update.action_destinations.begin(), update.action_destinations.end(), directory.directory_identity) != update.action_destinations.end())
                    directory.control = farming_update_control(update.action);
        }
        advance_policy(state, before); state.applied_update = update.id; save();
    };
    {
        DirectoryLock first_writer(first), second_writer(second);
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        require(mailbox.records().size() == 2 && mailbox.actionable(), "partitioned requests were lost on convergence");
        std::set<std::string> waiting{pause_id, headroom_id};
        while (!waiting.empty())
        {
            auto next = mailbox.next(state); require(next.has_value(), "disjoint partitioned request was not replayable");
            require(waiting.erase(next->update.id) == 1, "partitioned request was applied twice");
            commit(next->update); mailbox.finish(next->update.id, "applied");
        }
        require(state.headroom == mib && state.directories.front().control == "paused" && !mailbox.next(state) &&
            mailbox.receipt(pause_id)->status == "applied" && mailbox.receipt(headroom_id)->status == "applied",
            "partitioned disjoint edits did not apply exactly once");
        mailbox.compact();
    }
    std::string conflict_first, conflict_second;
    fs::rename(first, offline_first);
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        conflict_first = mailbox.submit(propose(state.capacity + mib, state.headroom));
    }
    fs::rename(offline_first, first); fs::rename(second, offline_second);
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        conflict_second = mailbox.submit(propose(state.capacity + 2 * mib, state.headroom));
    }
    fs::rename(offline_second, second);
    {
        DirectoryLock first_writer(first), second_writer(second);
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        auto selected = mailbox.next(state);
        require(selected && selected->update.id == std::min(conflict_first, conflict_second),
            "conflicting partitions did not choose a deterministic request order");
        auto const winner = selected->update.id;
        commit(selected->update); mailbox.finish(winner, "applied");
        require(!mailbox.next(state), "conflicting partitioned changes were both applied");
        auto const loser = winner == conflict_first ? conflict_second : conflict_first;
        require(mailbox.receipt(loser)->status == "refused" && mailbox.receipt(loser)->reason.find("capacity-bytes") != std::string::npos,
            "partitioned conflict did not retain its field-specific refusal");
        mailbox.compact();
        auto contents = replay_body; contents += stream_state::digest(contents) + '\n';
        stream_state::atomic_save(farming_metadata_path(first, "grow-farm.update-" + replay_id + ".request", false), contents, false);
        require(!mailbox.next(state) && mailbox.receipt(replay_id)->status == "refused",
            "request below the acknowledged floor regained policy authority");
    }
    auto const crash_request = farming_metadata_path(first, "grow-farm.update-" + replay_id + ".request", false);
    auto const crash_partial = fs::path(file_io::path_text(crash_request) + ".partial.Ab12Cd");
    fs::create_hard_link(crash_request, crash_partial);
    auto tight = state; tight.update_reserved_bytes = 1;
    if (tight.version >= 9) advance_policy(tight, state);
    state = tight; save();
    bool bounded = false;
    {
        group_grow::FarmingUpdateMailbox mailbox(state, false, true, memory);
        require(!fs::exists(crash_partial) && fs::exists(crash_request), "interrupted immutable hard-link publication was not recoverable");
        try { (void)mailbox.submit(propose(state.capacity + mib, state.headroom)); }
        catch (FarmingUpdateSpaceError const& error) { bounded = error.required > error.available; }
    }
    require(bounded, "update mailbox bypassed its dedicated allocation allowance");
}

void farming_path_rebinding(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    auto const first = root / "native-rebind-first", second = root / "native-rebind-second";
    auto const current = root / "native-rebind-current", offline = root / "native-rebind-offline";
    fs::create_directory(first); fs::create_directory(second); fs::create_directory(first / "scratch");
    Arguments args; args.command = "fill"; args.directory_farm = true; args.target = first; args.destinations = {second};
    args.max_ram = 512 * mib; args.headroom = 0; args.capacity = 128 * mib;
    args.k = 18; args.strength = 2; args.group_members = 2; args.max_groups = 2; args.max_total_members = 4;
    args.farming_max_eligible_groups = 8; args.backend = "cpu"; args.workers = args.batch = 1;
    args.window = 65536; args.checkpoint_bytes = 65536;
    args.seed = std::string(64, 'a'); args.pool_ph = std::string(64, 'b');
    args.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    Keys keys(args); auto source = farming_arguments(args); auto initial = farming_run(args, &keys, source);
    require(initial->feasible(), "native rebind fixture was infeasible");
    auto const state = initial->state; auto const text = farming_state_text(state);
    auto const digest = stream_state::digest(text); auto const requested = initial_identity(initial->identity(keys, 0, 0));
    auto const first_plan = contents(farming_metadata_path(first, "grow-farm.plan", false));
    auto const second_plan = contents(farming_metadata_path(second, "grow-farm.plan", false)); initial.reset();
    cfg.capacity_bytes = 64 * mib; cfg.memory_limit_bytes = args.max_ram;
    auto const target = group_path(first, 0); auto const child = ::fork(); require(child >= 0, "cannot fork native rebind construction");
    if (!child)
    {
        ::setenv("XCHPLOT2_GROW_FAILPOINT", "external-run-after-checkpoint", 1);
        ExternalConfig ext; ext.segment_bytes = 65536; ext.fan_in = 2; ext.scratch.push_back({(first / "scratch").string(), 16 * mib});
        Construction output(target.string(), cfg, false, requested, "external", ext); output.confirm_identity();
        require(output.append(input.subspan(0, 1)).accepted, "native rebind contribution was rejected"); std::_Exit(0);
    }
    int status = 0; require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
        "native rebind construction did not stop at its checkpoint");
    fs::rename(first, current); fs::create_directory(first); fs::rename(second, offline);
    auto resumed = args; resumed.target.clear(); resumed.destinations.clear(); resumed.resume = resumed.allow_missing = true;
    resumed.manifest = farming_metadata_path(current, "grow-farm.plan", false);
    auto bound = farming_arguments(resumed);
    require(bound.rebound == std::set<size_t>{0} && !bound.changed && bound.directories.front() == current &&
        bound.digest == digest && farming_state_text(*bound.saved) == text,
        "persistent native identity rebinding changed the saved policy or inferred another root");
    auto partial = farming_run(resumed, &keys, bound);
    require(partial->available == std::vector<uint8_t>{1, 0} && partial->directory_path(0) == current &&
        partial->state.directories.front().directory == first.string() && partial->state.revision == state.revision &&
        partial->feasible(), "available native rebound root could not independently recover its saved grant");
    auto rebound_cfg = cfg; rebound_cfg.path_bindings = partial->construction_bindings();
    auto const moved = group_path(current, 0);
    { Construction output(moved.string(), rebound_cfg, true, requested, "external"); output.confirm_identity(); output.finish(); }
    auto const reference = root / "native-rebind-reference.gplot";
    { Engine output(reference.string(), cfg, false, requested); output.confirm_identity();
      require(output.append(input.subspan(0, 1)).accepted, "native rebind reference rejected"); }
    require(contents(moved) == contents(reference) && contents(resumed.manifest) == first_plan &&
        contents(farming_metadata_path(offline, "grow-farm.plan", false)) == second_plan && fs::is_empty(first),
        "native rebind rewrote a global replica, followed the replacement mountpoint or changed canonical bytes");
    partial.reset(); fs::rename(offline, second);
    auto returning = farming_arguments(resumed); auto recovered = farming_run(resumed, &keys, returning);
    require(returning.rebound.contains(0) && returning.digest == digest && recovered->available == std::vector<uint8_t>{1, 1} &&
        contents(resumed.manifest) == first_plan && contents(farming_metadata_path(second, "grow-farm.plan", false)) == second_plan,
        "returning peer conflicted with immutable policy after native directory rebinding");
    recovered.reset();
    auto foreign_farm = [&](fs::path const& directory, char seed)
    {
        auto foreign = args; foreign.target = directory; foreign.destinations.clear(); foreign.manifest.clear();
        foreign.seed = std::string(64, seed); Keys owner(foreign);
        auto selected = farming_arguments(foreign); auto run = farming_run(foreign, &owner, selected);
        require(run->feasible() && run->state.job_id != state.job_id, "foreign continuation fixture did not create an independent job");
    };
    foreign_farm(first, 'c'); auto const foreign_first = contents(farming_metadata_path(first, "grow-farm.plan", false));
    auto const lost_alias = root / "native-rebind-lost-alias"; fs::rename(current, lost_alias); fs::create_directory(current);
    foreign_farm(current, 'd'); auto const foreign_alias = contents(farming_metadata_path(current, "grow-farm.plan", false));
    std::array<fs::path, 2> prior_paths{current, second};
    auto strict = resumed; strict.manifest.clear(); strict.target = current; strict.destinations = {second}; bool refused = false;
    try { (void)farming_arguments(strict); } catch (std::runtime_error const&) { refused = true; }
    require(refused, "explicit user selection silently combined different farming jobs");
    auto continuation = farming_resume_arguments(resumed, state, resumed.manifest, prior_paths);
    continuation.allow_missing = true;
    auto rebound_job = farming_reload_arguments(continuation, state, prior_paths);
    require(continuation.target == second && continuation.manifest.empty() && rebound_job.directories[0] == current &&
        rebound_job.rebound.contains(0) && rebound_job.digest == digest && farming_state_text(*rebound_job.saved) == text,
        "internal continuation adopted a foreign locator or forgot its unavailable checked alias");
    auto healthy = farming_run(continuation, &keys, rebound_job);
    require(healthy->available == std::vector<uint8_t>{0, 1} && healthy->feasible(), "foreign former locator blocked the healthy peer's grant");
    auto monitor = continuation;
    monitor.harvester_logs = {{current, "first.log"}, {second, "second.log"}};
    auto const readers = farming_reader_destinations(monitor, rebound_job);
    std::array<StorageDevice, 2> disks;
    disks[0].filesystem = "first"; disks[1].filesystem = "second";
    healthy->select_available();
    auto routes = farming_reader_scopes(readers, *healthy, {{second, 1}}, disks, monitor);
    require(routes.size() == 2 && routes[0].devices.empty() && routes[1].devices.size() == 1 &&
        routes[1].devices.front().filesystem == "second" && monitor.harvester_logs.size() == 1 &&
        monitor.harvester_logs.front().first == second, "an offline reader took over its healthy peer's I/O");
    healthy.reset();
    auto const foreign_alias_root = root / "native-rebind-foreign-alias"; fs::rename(current, foreign_alias_root);
    auto absent = farming_reload_arguments(continuation, state, prior_paths); auto absent_run = farming_run(continuation, &keys, absent);
    require(absent.directories[0] == current && absent_run->available == std::vector<uint8_t>{0, 1},
        "an absent runtime alias was replaced by the historical mount path");
    absent_run.reset(); fs::rename(lost_alias, current);
    auto restored = farming_reload_arguments(continuation, state, prior_paths); auto restored_run = farming_run(continuation, &keys, restored);
    require(restored.directories[0] == current && restored_run->available == std::vector<uint8_t>{1, 1} &&
        contents(farming_metadata_path(current, "grow-farm.plan", false)) == first_plan &&
        contents(farming_metadata_path(second, "grow-farm.plan", false)) == second_plan &&
        contents(farming_metadata_path(first, "grow-farm.plan", false)) == foreign_first &&
        contents(farming_metadata_path(foreign_alias_root, "grow-farm.plan", false)) == foreign_alias,
        "native continuation convergence changed its source policy or a foreign job");
    restored_run.reset();
    auto const scope = root / "native-rebind-discovery", other_scope = root / "native-rebind-other-scope";
    auto const nested = scope / "rack", returned_first = nested / "first", returned_second = nested / "second";
    auto const unrelated = scope / "unrelated";
    fs::create_directories(nested); fs::create_directory(other_scope); fs::create_directory(unrelated);
    std::array<fs::path, 1> scopes{scope}; size_t scans = 0;
    auto discover = [&](fs::path const& requested_scope)
    {
        require(requested_scope == scope || requested_scope == other_scope, "live rediscovery escaped its original scopes");
        ++scans; FarmingDestinationDiscovery found;
        found.selected = {unrelated, first, returned_first, returned_second}; return found;
    };
    require(farming_runtime_bindings(state, prior_paths, scopes, {}, discover) ==
        std::vector<fs::path>(prior_paths.begin(), prior_paths.end()) && !scans,
        "live rediscovery scanned while every known native member was available");
    fs::rename(current, returned_first); fs::rename(foreign_alias_root, current);
    auto const unchanged_paths = std::vector<fs::path>(prior_paths.begin(), prior_paths.end());
    std::array<fs::path, 1> outside{other_scope};
    require(farming_runtime_bindings(state, prior_paths, outside, {}, discover) == unchanged_paths,
        "live rediscovery accepted a native identity outside an authorized scope");
    auto const partial_return = farming_runtime_bindings(state, prior_paths, scopes, {}, discover);
    require(partial_return == std::vector<fs::path>{returned_first, second} &&
        std::vector<fs::path>(prior_paths.begin(), prior_paths.end()) == unchanged_paths &&
        farming_state_text(state) == text && fs::is_empty(unrelated),
        "live rediscovery changed policy, an immutable binding input or an unrelated directory");
    fs::rename(second, returned_second); fs::create_directory(second);
    bool cancel_scan = false;
    auto cancelled_discovery = [&](fs::path const& requested_scope)
    { auto found = discover(requested_scope); cancel_scan = true; return found; };
    require(farming_runtime_bindings(state, prior_paths, scopes, [&] { return cancel_scan; }, cancelled_discovery) == unchanged_paths,
        "cancelled rediscovery applied a partially observed binding");
    auto const all_returned = farming_runtime_bindings(state, prior_paths, scopes, {}, discover);
    require(all_returned == std::vector<fs::path>{returned_first, returned_second},
        "live rediscovery could not recover known identities when every former path was absent or replaced");
    auto const before_no_scan = scans;
    std::array<fs::path, 1> absent_scope{scope / "absent"};
    require(farming_runtime_bindings(state, prior_paths, absent_scope, {}, discover) == unchanged_paths &&
        farming_runtime_bindings(state, all_returned, scopes, {}, discover) == all_returned && scans == before_no_scan,
        "live rediscovery enumerated an absent scope or rescanned healthy returned members");
    auto live_resume = resumed; live_resume.mounts_under.assign(scopes.begin(), scopes.end());
    auto const original_scopes = live_resume.mounts_under;
    live_resume = farming_resume_arguments(live_resume, state, resumed.manifest, all_returned);
    require(live_resume.mounts_under.empty() && original_scopes == std::vector<fs::path>(scopes.begin(), scopes.end()),
        "internal resume changed the retained discovery scopes");
    auto live_job = farming_reload_arguments(live_resume, state, all_returned);
    auto live_run = farming_run(live_resume, &keys, live_job);
    routes = farming_reader_scopes(readers, *live_run, {{returned_second, 1}, {returned_first, 0}}, disks, monitor);
    require(routes.size() == 2 && routes[0].devices.size() == 1 && routes[1].devices.size() == 1 &&
        routes[0].devices.front().filesystem == "first" && routes[1].devices.front().filesystem == "second" &&
        monitor.harvester_logs.size() == 2 && monitor.harvester_logs[0].first == returned_first &&
        monitor.harvester_logs[1].first == returned_second,
        "reader pressure or dashboard labels stayed on the old mount points after rediscovery");
    require(live_run->available == std::vector<uint8_t>{1, 1} && live_job.directories == all_returned &&
        live_job.digest == digest && farming_state_text(*live_job.saved) == text &&
        contents(farming_metadata_path(returned_first, "grow-farm.plan", false)) == first_plan &&
        contents(farming_metadata_path(returned_second, "grow-farm.plan", false)) == second_plan &&
        contents(farming_metadata_path(first, "grow-farm.plan", false)) == foreign_first &&
        contents(farming_metadata_path(current, "grow-farm.plan", false)) == foreign_alias &&
        fs::is_empty(second) && fs::is_empty(unrelated),
        "live rediscovery rewrote a global replica, adopted a foreign job or lost a returned native member");
    auto last_reported = unchanged_paths;
    live_run->reported_directories = last_reported;
    auto attempt = live_resume;
    attempt.quiet = true; attempt.report_metrics = false;
    attempt.dashboard_job = std::make_shared<DashboardJob>();
    attempt.dashboard_job->published(1, 1, DashboardJob::LaneFile{0, 0});
    std::vector<fs::path> announced;
    attempt.on_output = [&](fs::path const& path, uint16_t, uint64_t, bool) { announced.push_back(path); };
    auto limited = attempt; limited.max_ram = 1;
    bool admission_failed = false;
    try { (void)multiple_destinations(limited, &keys, live_run.get()); }
    catch (std::runtime_error const& error)
    { admission_failed = std::string_view(error.what()).find("destination metadata exceeds --max-host-ram") != std::string_view::npos; }
    require(admission_failed && announced.empty() && last_reported == unchanged_paths,
        "admission consumed a moved path before any public output was reported");
    live_run->controls.control = "paused";
    live_run->controls.destinations.resize(live_run->lanes.size(), "active");
    for (int pass = 0; pass < 2; ++pass)
        require(!multiple_destinations(attempt, &keys, live_run.get()), "paused public-prefix audit failed");
    auto const reported = attempt.dashboard_job->progress();
    require(announced == std::vector<fs::path>{group_path(returned_first, 0)} && last_reported == all_returned &&
        reported.files == 1 && reported.inherited == 1 && !reported.fresh,
        "retry omitted the moved public prefix or credited its sealed ordinal twice");
    std::copy(unchanged_paths.begin(), unchanged_paths.end(), last_reported.begin());
    attempt.dashboard_job = std::make_shared<DashboardJob>();
    attempt.dashboard_job->published(1, 0, DashboardJob::LaneFile{0, 0}, file_io::path_text(group_path(current, 0)));
    require(!multiple_destinations(attempt, &keys, live_run.get()), "moved publication audit failed");
    DashboardFrame frame; attempt.dashboard_job->fill(frame, false);
    auto const moved_progress = attempt.dashboard_job->progress();
    require(frame.latest_output == file_io::path_text(group_path(returned_first, 0)) &&
        moved_progress.files == 1 && moved_progress.fresh == 1 && !moved_progress.inherited,
        "rechecking the last published path left its former mountpoint or credited another publication");
    live_run.reset();
    auto const copied = root / "native-rebind-copy"; fs::create_directory(copied);
    FarmingJob copy; copy.saved = state; for (auto const& directory : state.directories) copy.directories.push_back(file_io::native_path(directory.directory));
    std::array<fs::path, 1> candidates{copied}; rebind_farming_directories(copy, candidates, {});
    require(copy.rebound.empty(), "another directory acquired a saved native identity without explicit relocation");
}

void farming_evolution(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    {
        StorageDevice system, destination;
        system.filesystem = destination.filesystem = "root";
        system.drives = destination.drives = {"disk"};
        require(shares_system_space(destination, system), "missed a folder on the system filesystem");
        destination.filesystem = "other";
        require(!shares_system_space(destination, system), "blocked a separate partition on the system disk");
        system.filesystem = "btrfs:pool:subvol:1";
        destination.filesystem = "btrfs:pool:subvol:2";
        require(shares_system_space(destination, system), "Btrfs subvolumes can exhaust system space");
        destination.filesystem = "btrfs:other:subvol:1";
        require(!shares_system_space(destination, system), "blocked a separate Btrfs filesystem");
        system.filesystem = "zfs:1"; system.zfs_dataset = "rpool/ROOT";
        destination.filesystem = "zfs:2"; destination.zfs_dataset = "rpool/farm";
        require(shares_system_space(destination, system), "ZFS datasets can exhaust system pool space");
        destination.zfs_dataset = "tank/farm";
        require(!shares_system_space(destination, system), "blocked a separate ZFS pool");
    }
    farming_path_rebinding(root, input, cfg);
    std::istringstream mounts("1 0 8:1 / /mnt/farm rw - ext4 /dev/a rw\n"
        "2 1 8:2 / /mnt/farm/rack/deep\\040disk rw,nosuid - xfs /dev/b rw\n"
        "3 1 8:3 / /mnt/farm/read-only ro - ext4 /dev/c ro\n");
    std::vector<std::pair<fs::path, std::string>> skipped_mounts;
    auto const paths = farming_mount_paths(mounts, &skipped_mounts);
    require(paths == std::vector<fs::path>{"/mnt/farm", "/mnt/farm/rack/deep disk"} &&
        farming_mount_within(paths[0], "/mnt/farm") && farming_mount_within(paths[1], "/mnt/farm") &&
        !farming_mount_within("/mnt/farm-other/disk", "/mnt/farm") && !farming_mount_within("/mnt", "/mnt/farm"),
        "mount selection lost escaped or nested paths, or crossed a directory boundary");
    require(!farming_mount_below(paths[0], "/mnt/farm") && farming_mount_below(paths[1], "/mnt/farm") &&
        !farming_mount_below("/mnt/farm-other/disk", "/mnt/farm") && skipped_mounts.size() == 1 &&
        skipped_mounts[0].first == "/mnt/farm/read-only" && skipped_mounts[0].second == "read-only mount",
        "positional discovery lost a skipped drive or treated the parent as its own descendant");

    auto const directory = root / "evolving-farm", added = root / "evolving-added";
    fs::create_directory(directory); fs::create_directory(added);
    Arguments args; args.command = "fill"; args.directory_farm = true; args.target = directory;
    args.max_ram = 512 * mib; args.headroom = 0; args.capacity = 64 * mib;
    args.k = 18; args.strength = 2; args.group_members = 2; args.max_groups = 3; args.max_total_members = 6;
    args.farming_max_eligible_groups = 8; args.backend = "cpu"; args.workers = args.batch = 1;
    args.seed = std::string(64, 'a'); args.pool_ph = std::string(64, 'b');
    args.farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
    Keys keys(args);
    auto job = farming_arguments(args);
    auto initial = farming_run(args, &keys, job);
    require(initial->feasible(), "evolving farm fixture was infeasible");
    farming_update_protocol(root, initial->state, args.max_ram);
    cfg.capacity_bytes = 64 * mib; cfg.memory_limit_bytes = args.max_ram;
    std::array<fs::path, 2> prefix_paths{initial->path(0, 0, initial->identity(keys, 0, 0)),
        initial->path(0, 1, initial->identity(keys, 0, 1))};
    auto const empty = file_io::native_path(publication::partial(prefix_paths.front(), true));
    { std::ofstream placeholder(empty); }
    auto const empty_stamp = stream_state::stamp(empty);
    initial->observe_progress(0, "ready");
    auto const observation = initial->progress.front()->progress.sequence;
    initial.reset();
    auto recover = args; recover.resume = true;
    auto saved_job = farming_arguments(recover);
    auto read_only = recover; read_only.plan_only = true; read_only.command = "plan";
    auto const unchanged_probe = [&](FarmingRun const& farm)
    {
        return farm.lanes.at(0).outputs.empty() &&
            stream_state::stamp(empty) == empty_stamp && !fs::exists(prefix_paths.front());
    };
    require(unchanged_probe(*farming_run(read_only, nullptr, saved_job)), "read-only preview claimed or changed an empty unverified file");
    initial = farming_run(recover, &keys, saved_job);
    require(unchanged_probe(*initial), "saved job claimed or changed an empty unverified file");
    require(initial->progress.front()->progress.sequence > observation,
        "unchanged global grant rewound its local observation sequence");
    bool occupied = false;
    try { (void)multiple_destinations(recover, &keys, initial.get()); }
    catch (std::runtime_error const& error)
    {
        auto const message = std::string_view(error.what());
        occupied = message.find("occupied by an unverified file") != message.npos &&
            message.find(file_io::path_text(empty)) != message.npos;
    }
    require(occupied && unchanged_probe(*initial), "fill failed to identify and preserve the occupied work path");
    auto const preserved = directory / "unclaimed file";
    fs::rename(empty, preserved);
    auto const preserved_stamp = stream_state::stamp(preserved);
    auto private_cfg = cfg; private_cfg.private_output = true;
    for (size_t file = 0; file < prefix_paths.size(); ++file)
    {
        Construction output(prefix_paths[file].string(), private_cfg, false, initial_identity(initial->identity(keys, 0, file)), "incremental");
        output.confirm_identity();
        require(output.append(input.subspan(0, file ? 1 : 2)).accepted, "evolving farm prefix did not fit");
        output.finish();
        require(output.publish(file), "evolving farm prefix was not published");
        prefix_paths[file] = file_io::native_path(output.path);
    }
    require(stream_state::stamp(preserved) == preserved_stamp, "new construction changed the file set aside by the operator");
    initial->seal_extent(0, 0, 2, "", initial->metadata);
    auto const before = initial->state; initial.reset();
    auto const manifest = farming_metadata_path(directory, "grow-farm.plan", false);
    auto const original = contents(manifest), first_bytes = contents(prefix_paths[0]), second_bytes = contents(prefix_paths[1]);
    auto inspect = [&](Arguments proposed)
    {
        proposed.command = "plan"; proposed.plan_only = true;
        auto source = farming_arguments(proposed);
        return farming_run(proposed, &keys, source);
    };
    auto unchanged = args; unchanged.resume = true;
    unchanged.save_plan = root / "unchanged-evolution.plan";
    {
        unchanged.plan_only = true; unchanged.command = "plan";
        auto source = farming_arguments(unchanged); auto planned = farming_run(unchanged, &keys, source);
        save_farming_review(unchanged, source, *planned);
    }
    Arguments from; from.command = "plan"; from.plan_only = from.directory_farm = true;
    from.from_plan = unchanged.save_plan; from.max_ram = args.max_ram;
    auto source = farming_arguments(from);
    require(!source.changed && farming_run(from, &keys, source)->state.revision == before.revision,
        "unchanged saved preview invented a policy revision");
    {
        auto current = args; current.target = root / "evolution-progress-review"; fs::create_directory(current.target);
        auto source = farming_arguments(current); auto writer = farming_run(current, &keys, source);
        require(writer->state.version >= 9, "new progress review fixture did not use independent grants");
        auto complete_file = [&](FarmingRun& run, uint64_t ordinal)
        {
            Construction output(group_path(current.target, ordinal).string(), cfg, false,
                initial_identity(run.identity(keys, 0, ordinal)), "incremental");
            output.confirm_identity(); require(output.append(input.subspan(0, 2)).accepted, "progress review fixture member did not fit");
            run.seal_extent(0, ordinal, 2, "", run.metadata);
        };
        complete_file(*writer, 0); writer.reset();
        auto review = current; review.command = "plan"; review.plan_only = review.resume = true;
        review.save_plan = root / "evolution-current-progress.plan";
        auto reviewed_job = farming_arguments(review); auto planned = farming_run(review, &keys, reviewed_job);
        require(planned->state.directories.front().sealed_files == 1, "review omitted authenticated local progress");
        save_farming_review(review, reviewed_job, *planned); auto const policy_revision = planned->state.policy_revision;
        planned.reset();
        auto continued = current; continued.resume = true;
        auto continued_job = farming_arguments(continued); writer = farming_run(continued, &keys, continued_job);
        complete_file(*writer, 1); auto const latest = writer->state.directories.front(); auto const revision = writer->state.revision; writer.reset();
        std::vector<std::pair<fs::path, std::vector<uint8_t>>> preserved;
        for (auto const* name : {"grow-farm.plan", "grow-farm.progress", "grow-farm.owner", "grow-farm.heartbeat"})
        {
            auto const path = farming_metadata_path(current.target, name, false);
            if (fs::exists(path)) preserved.emplace_back(path, contents(path));
        }
        for (uint64_t file = 0; file < 2; ++file) preserved.emplace_back(group_path(current.target, file), contents(group_path(current.target, file)));
        auto unchanged_files = [&]
        {
            for (auto const& [path, bytes] : preserved) require(contents(path) == bytes, "review execution changed protected metadata or payload bytes");
        };
        Arguments inspect_review; inspect_review.command = "plan"; inspect_review.plan_only = inspect_review.directory_farm = true;
        inspect_review.from_plan = review.save_plan; inspect_review.max_ram = current.max_ram;
        auto loaded = farming_arguments(inspect_review); auto accepted = farming_run(inspect_review, &keys, loaded);
        require(!loaded.policy_changed && accepted->state.revision == revision && accepted->state.policy_revision == policy_revision &&
            accepted->state.directories.front().sealed_files == latest.sealed_files && accepted->state.directories.front().extents == latest.extents,
            "stale unchanged review rewound authenticated local progress or invented a policy revision");
        accepted.reset(); unchanged_files();
        auto const saved_review = load_farming_preview(review.save_plan, current.max_ram);
        for (unsigned alteration = 0; alteration < 4; ++alteration)
        {
            auto forged = saved_review.preview; auto& destination = forged.state.directories.front();
            if (!alteration) destination.sealed_files = destination.extents.size();
            else if (alteration == 1) destination.extents.back() = 1;
            else if (alteration == 2) { destination.extents.back() = 1; destination.grant_extents.back() = 1; }
            else ++forged.state.owner_reserved_bytes;
            auto const path = root / ("evolution-forged-progress-" + std::to_string(alteration) + ".plan");
            auto body = farming_preview_text(forged); stream_state::atomic_save(path, body + stream_state::digest(body) + '\n');
            Arguments execute; execute.command = "fill"; execute.directory_farm = true; execute.from_plan = path;
            execute.max_ram = current.max_ram; execute.backend = "cpu"; execute.workers = execute.batch = 1;
            bool refused = false;
            try { auto source = farming_arguments(execute); (void)farming_run(execute, &keys, source); }
            catch (std::runtime_error const&) { refused = true; }
            require(refused, "unchanged review accepted fabricated progress or altered independent grants");
            unchanged_files();
        }
    }

    auto proposed = args; proposed.update = proposed.resume = true;
    proposed.capacity = 96 * mib; proposed.capacity_set = true;
    proposed.max_groups = 4; proposed.max_groups_set = true;
    proposed.max_total_members = 10; proposed.max_total_members_set = true;
    {
        auto const wide = inspect(proposed);
        uint64_t occupied = wide->state.manifest_reserved_bytes;
        for (auto const& output : wide->lanes.front().outputs) occupied = sum(occupied, output.charge());
        for (uint64_t remaining : {1924684, 1924685, 1928908, 1928909})
        {
            auto fixed = proposed; fixed.capacity = sum(occupied, remaining);
            auto const revision = inspect(fixed);
            auto const expected = remaining < 1928909 ? std::vector<uint16_t>{2, 2, 2} : std::vector<uint16_t>{2, 2, 2, 1};
            require(revision->feasible() && revision->state.directories.front().extents == expected,
                "a fixed-width revision charged a fractional index or lost its fitting tail");
        }
    }
    proposed.group_members = 3; proposed.strength = 3;
    std::unique_ptr<FarmingRun> revised;
    {
        DirectoryLock writer(directory);
        Construction held(prefix_paths[0].string(), cfg, true);
        revised = inspect(proposed);
    }
    auto const& after = revised->state; auto const& d = after.directories.front();
    require(revised->feasible() && after.version >= 9 && d.layout_first == 2 && d.policy_files == 2 && d.cohorts.size() == 1 &&
        d.extents == std::vector<uint16_t>{2, 2, 3, 3} && d.sealed_files == 1 && valid_farming_policy_revision(before, after),
        "future policy failed to preserve completed and active reservations");
    require(after.estimate.max_eligible_families_per_resource == 2 && farming_layout_families(d) == 2 &&
        after.estimate.index_bytes && after.estimate.cpu_utilization > 0,
        "mixed cohorts were not assessed together or lost their reported model");
    for (uint64_t file = 0; file < 2; ++file)
        same_identity(farming_identity(keys, before, before.directories.front(), file), revised->identity(keys, 0, file));
    require(revised->identity(keys, 0, 2).params.get_strength() == 3 &&
        revised->identity(keys, 0, 2).params.get_plot_group_id() != revised->identity(keys, 0, 0).params.get_plot_group_id(),
        "new parameter cohort reused an existing group identity");
    auto const text = farming_state_text(after);
    require(farming_state_text(parse_farming_state(text, args.max_ram)) == text,
        "cohort policy changed during canonical reload");
    auto progress = after; ++progress.revision; ++progress.directories.front().sealed_files;
    require(!valid_farming_policy_revision(after, progress) && valid_farming_extent_revision(after, progress),
        "ordinary cohort progress was mistaken for authority to revise policy");
    auto moved = after;
    moved.directories.front().bind_directory(added.string(), d.directory_identity, true);
    require(moved.directories.front().checkpoint_directory == d.directory && valid_farming_policy_revision(before, moved),
        "policy relocation lost its original checkpoint root");
    progress.directories.front().directory = added.string();
    require(!valid_farming_extent_revision(moved, progress), "ordinary progress dropped a relocated checkpoint root");
    auto insufficient = after; insufficient.config.max_eligible_families_per_resource = 1;
    require(!farming_assess_state(insufficient, {d.extents}, args.max_ram).feasible,
        "independently feasible cohorts bypassed the joint eligible-group budget");
    auto altered = after; ++altered.directories.front().cohorts.front().identity_epoch;
    require(!valid_farming_policy_revision(before, altered), "policy revision changed a protected identity");
    for (unsigned limit = 0; limit < 3; ++limit)
    {
        auto small = proposed;
        if (!limit) small.capacity = 1;
        else if (limit == 1) small.max_groups = 1;
        else small.max_total_members = 3;
        bool refused = false;
        try
        {
            auto reduced = inspect(small);
            require(limit && reduced->state.directories.front().extents == std::vector<uint16_t>{2, 2} &&
                reduced->state.directories.front().sealed_files == 1 && valid_farming_policy_revision(before, reduced->state),
                "lower future target changed committed reservations");
        }
        catch (std::runtime_error const&) { refused = true; }
        require(refused == !limit, "future targets and hard storage limits were not handled separately");
    }
    require(contents(manifest) == original && contents(prefix_paths[0]) == first_bytes &&
        contents(prefix_paths[1]) == second_bytes, "read-only policy review changed durable work");

    proposed.destinations = {added};
    {
        auto expansion = inspect(proposed);
        require(valid_farming_policy_revision(before, expansion->state), "new destination broke policy lineage");
        expansion->state.directories.back().checkpoint_directory = d.directory;
        require(!valid_farming_policy_revision(before, expansion->state), "new destination inherited another member's checkpoint root");
    }
    auto pending_job = farming_arguments(proposed);
    auto const id = queue_farming_update(proposed, pending_job);
    {
        group_grow::FarmingUpdateMailbox mailbox(before, false, true, args.max_ram);
        auto requests = mailbox.pending(); require(requests.size() == 1, "queued update was lost or duplicated");
        auto const& request = requests.front().file;
        require(request.update.id == id && request.update.directory_identities.size() == 2 &&
            request.update.directory_identities[1] == farming_directory_identity(added),
            "queued addition lost its native directory binding");
        auto advanced = before; ++advanced.revision; advanced.directories.front().sealed_files = 2;
        require(farming_policy_digest(advanced) == request.update.source_policy,
            "ordinary progress invalidated a queued policy request");
        auto relocated = root / "evolving-added-old"; fs::rename(added, relocated); fs::create_directory(added);
        pending_job.requested_identities = request.update.directory_identities;
        auto check = proposed; check.plan_only = true;
        bool refused = false;
        try { (void)farming_run(check, &keys, pending_job); } catch (std::runtime_error const& error)
        { refused = std::string(error.what()).find("queued destination") != std::string::npos; }
        require(refused, "queued update adopted a substituted mount directory");
        mailbox.finish(id, "refused", "replacement destination");
        require(mailbox.receipt(id)->reason == "replacement destination", "queued refusal was not retained");
        mailbox.compact();
        require(mailbox.pending().empty() && mailbox.records().empty(), "compacted request retained stale policy authority");
    }
}

void farming_active_audit(fs::path const& root, Members input, Config cfg)
{
    using namespace grow_controller_test;
    auto const directory = root / "farming-active-audit", scratch = root / "farming-active-scratch";
    fs::create_directory(directory); fs::create_directory(scratch);
    auto const previous = group_path(directory, 0), current = group_path(directory, 1);
    cfg.capacity_bytes = 128 * mib; cfg.memory_limit_bytes = 512 * mib;
    complete(previous, input.subspan(0, 1), false, cfg);
    ExternalConfig external; external.scratch.push_back({scratch.string(), 128 * mib});
    external.segment_bytes = mib;
    {
        Construction engine(current.string(), cfg, false, identity(), "external", external);
        engine.confirm_identity();
        require(engine.append(input.subspan(0, 1)).accepted, "farming audit contribution did not fit");
    }
    FarmingRun farm; farm.memory_limit = cfg.memory_limit_bytes;
    farm.state.directories.push_back({directory.string()}); farm.lanes.resize(1);
    auto& lane = farm.lanes.front(); lane.ordinal = 1;
    lane.outputs = {snapshot(previous, 0), snapshot(current, 1)};
    farm.check();
    std::array<uint8_t, 1> const active{1};

    // An inspector can load an earlier checkpoint immediately before the
    // writer durably advances it and deletes a consumed segment. Recreate
    // that reader view without depending on thread or disk timing.
    std::optional<fs::path> segment;
    // The first append writes contribution run 0 and a separate summary run.
    // Directory enumeration order varies across runner filesystems.
    for (auto const& entry : fs::recursive_directory_iterator(scratch))
        if (entry.path().filename() == "run-0-0") { segment = entry.path(); break; }
    require(segment && fs::remove(*segment), "farming audit fixture has no external segment");
    farm.check(active);
    bool rejected = false;
    try { farm.check(); }
    catch (std::runtime_error const& error)
    { rejected = std::string_view(error.what()) == "required external segment is missing"; }
    require(rejected, "inactive farming audit skipped a missing required segment");

    auto rejects = [&](char const* message)
    {
        bool rejected = false;
        try { farm.check(active); } catch (std::runtime_error const&) { rejected = true; }
        require(rejected, message);
    };
    auto const previous_work = previous.string() + ".external";
    fs::create_directory(previous_work);
    rejects("active lane skipped another group's external metadata audit");
    fs::remove(previous_work);
    auto const unexpected = current.string() + ".external.unrecognized";
    fs::create_directory(unexpected);
    rejects("active farming audit accepted an unrecognized output suffix");
    fs::remove(unexpected);
    auto const malformed = current.string() + ".external.retired-invalid";
    fs::create_directory(malformed);
    rejects("active farming audit accepted a malformed retired holder name");
    fs::remove(malformed);
    auto const unplanned = group_path(directory, 2);
    { std::ofstream output(unplanned); output.put('!'); }
    rejects("active farming audit accepted an unplanned ordinary output"); fs::remove(unplanned);

    auto const retired = current.string() + ".external.retired-" + std::string(64, 'f');
    fs::rename(current.string() + ".external", retired);
    fs::remove(fs::path(retired) / "checkpoint");
    farm.check(active);
    rejected = false;
    try { farm.check(); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "inactive farming audit skipped unauthenticated retired metadata");
    { std::ofstream output(previous, std::ios::app); output.put('!'); }
    rejects("active farming audit skipped a changed completed output");
}

void prepared_producer(fs::path const& root, Members input)
{
    using namespace grow_controller_test;
    auto const requested = identity_from(identity());
    Fixtures fixture{requested, {}, 0};
    for (uint16_t index = 0; index < 4; ++index)
    {
        auto const path = root / ("prepared-producer-member-" + std::to_string(index));
        PlotData data; data.t3_proof_fragments.assign(input[index].raw().begin(), input[index].raw().end());
        fixture.bytes = sum(fixture.bytes, PlotFile::writeData(path.string(), data, requested.params, index, requested.memo));
        fixture.paths.push_back(path);
    }
    auto const scratch = root / "prepared-producer-scratch"; fs::create_directory(scratch);
    ExternalConfig ext{{{scratch.string(), 128 * mib}}, mib, 2};
    Arguments args; args.backend = "cpu"; args.max_ram = 512 * mib; args.batch = args.max_members = 4;
    args.window = 65536; args.workers = 2; args.checkpoint_bytes = mib;
    auto scheduler = std::make_shared<CodecScheduler>(unsigned(args.workers));
    uint64_t const metadata = sum(fixture.bytes, sum(mib, CodecScheduler::memory_bytes(unsigned(args.workers))));
    auto cfg = grow_controller_test::configuration(args, 128 * mib, metadata); cfg.cpu_scheduler = scheduler;
    auto reference_cfg = cfg; reference_cfg.private_output = false;
    auto const path = root / "prepared-producer.gplot", reference = root / "prepared-producer-reference.gplot";
    { Engine engine(reference.string(), reference_cfg, false, identity()); engine.confirm_identity();
      require(engine.append(input.subspan(0, 4)).accepted, "prepared producer reference rejected"); }
    Construction construction(path.string(), cfg, false, identity(), "external", ext); construction.confirm_identity();
    auto const fixed = sum(metadata, sum(construction.memory_bytes(4, true), ExternalEngine::input_memory_bytes(cfg, 4)));
    Backend backend; Producer producer{requested, &fixture, backend, args, args.max_ram, fixed, fixed};
    auto prepared = construction.external->prepare_input(4, fragment_bound(requested.params) / sizeof(uint64_t));
    require(bool(prepared), "prepared producer reservation rejected");
    producer.fill_input(*prepared, 0, 0, "test bounded fixture member ");
    require(prepared->sealed() && backend.generated_members == 4 && producer.peak <= args.max_ram,
        "prepared fixture producer lost completion or admission");
    OrderedWriter worker([] {}); auto ready = worker.submit([&]
    { require(construction.append(*prepared, 4).accepted, "prepared Construction append rejected"); });
    ready.get(); require(construction.staged_batches == 1 && !construction.shape_recorded,
        "prepared Construction append bypassed accounting");
    prepared.reset(); construction.finish();
    require(!fs::exists(path) && fs::is_regular_file(path.string() + ".partial"),
        "prepared producer exposed its output before publication");
    construction.release_external(); construction.publish();
    require(contents(path) == contents(reference), "prepared fixture producer changed canonical group bytes");
    auto const prefix_path = root / "prepared-producer-prefix.gplot", prefix_reference = root / "prepared-producer-prefix-reference.gplot";
    Backend cpu; cpu.cpu_scheduler = scheduler;
    Producer prefix_producer{requested, nullptr, cpu, args, args.max_ram, fixed, fixed};
    { Engine engine(prefix_reference.string(), reference_cfg, false, identity()); engine.confirm_identity();
      std::array<std::vector<uint64_t>, 2> owned;
      for (uint16_t i = 0; i < owned.size(); ++i)
          owned[i] = pos2gpu::cpu::generate(requested.params.get_plot_params_for_index(i),
              unsigned(args.workers), cpu_peak(requested.params, unsigned(args.workers)));
      std::vector<Member> compact; MemberBatchHash hash(owned.size());
      require(prefix_producer.fill(compact, 0, owned.size(), 0, &hash, nullptr, "test compact CPU member ") == owned.size(),
          "compact CPU producer did not fill its batch");
      auto const k = uint8_t(requested.params.get_k());
      auto const digest = members_digest(k, owned, nullptr, [] {});
      require(hash.digest_for(compact) == digest && members_digest(k, compact, nullptr, [] {}) == digest,
          "compact CPU export changed the fragments or their recovery hash");
      require(engine.append(owned).accepted, "prepared producer prefix reference rejected"); }
    Construction prefix(prefix_path.string(), cfg, false, identity(), "external", ext); prefix.confirm_identity();
    auto prefix_input = prefix.external->prepare_input(4, fragment_bound(requested.params) / sizeof(uint64_t));
    require(bool(prefix_input), "prepared producer prefix reservation rejected"); size_t polls = 0;
    auto const generated = prefix_producer.fill_input(*prefix_input, 0, 0, "test bounded prefix member ", [&] { return ++polls == 2; });
    require(generated == 2 && prefix_input->size() == 2 && prefix_input->sealed() &&
        prefix_producer.fill_stop == Producer::FillStop::requested, "prepared producer did not seal its completed stop prefix");
    auto prefix_ready = worker.submit([&]
    { require(prefix.append(*prefix_input, 2).accepted, "prepared Construction prefix append rejected"); });
    prefix_ready.get(); prefix_input.reset(); prefix.finish();
    require(!fs::exists(prefix_path) && fs::is_regular_file(prefix_path.string() + ".partial"),
        "stopped prepared producer exposed its prefix before publication");
    prefix.release_external(); prefix.publish();
    require(contents(prefix_path) == contents(prefix_reference), "stopped prepared producer changed prefix bytes");

}

int main(int argc, char** argv) try
{
    require(argc == 1 || (argc == 2 && (std::string(argv[1]) == "--prefetch-only" ||
        std::string(argv[1]) == "--farming-audit-only" || std::string(argv[1]) == "--farming-membership-only" || std::string(argv[1]) == "--farming-controls-only" || std::string(argv[1]) == "--farming-rebinding-only" || std::string(argv[1]) == "--replot-capacity-only" || std::string(argv[1]) == "--prepared-input-only" || std::string(argv[1]) == "--cancellation-only")), "usage: grow-merge-test [--prefetch-only|--farming-audit-only|--farming-membership-only|--farming-controls-only|--farming-rebinding-only|--replot-capacity-only|--prepared-input-only|--cancellation-only]");
    bool const prefetch_only = argc == 2 && std::string(argv[1]) == "--prefetch-only";
    bool const farming_audit_only = argc == 2 && std::string(argv[1]) == "--farming-audit-only";
    test_producer_options();
    native_cpu_fragment_order();
    native_cpu_shared_index();
    native_cpu_dense_table();
    native_cpu_dense_match();
    native_cpu_budget();
    controller_wakeups();
    test_destination_temporary();
    metadata_options();
    external_batch_selection();
    phase_worker_demand();
    replot_diagnostics();
    require(filesystem_file_bound(0x4d44, 32768) == UINT32_MAX &&
        filesystem_file_bound(0x2011bab0, 32768) == uint64_t(INT64_MAX) &&
        filesystem_file_bound(0xef53, 4096) == uint64_t(UINT32_MAX) * 4096 &&
        filesystem_file_bound(0x9123683e, 4096) == uint64_t(INT64_MAX), "filesystem file-size admission differs");
    auto name = (fs::temp_directory_path() / "xchplot2-merge-XXXXXX").string();
    require(::mkdtemp(name.data()), "cannot create merge test directory");
    fs::path root(name); struct Cleanup { fs::path root; ~Cleanup() { fs::remove_all(root); } } cleanup{root};
    scratch_history_recovery(root);
    auto input = members(); auto cfg = configuration();
    if (argc == 2 && std::string(argv[1]) == "--farming-controls-only")
    {
        group_farm_control_test::run(root); return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--farming-membership-only")
    {
        group_farm_membership_test::run(root); return 0;
    }
    // Saved roots and native ownership records must agree even when the
    // test executable was invoked through a relative path such as ./test.
    auto const parent = fs::canonical(fs::absolute(argv[0]).parent_path());
    if (argc == 2 && std::string(argv[1]) == "--farming-rebinding-only")
    {
        require_disk_scratch(parent);
        auto name = (parent / "farming-rebinding-XXXXXX").string();
        require(::mkdtemp(name.data()), "cannot create farming rebinding test directory"); Cleanup bound_cleanup{fs::path(name)};
        farming_path_rebinding(bound_cleanup.root, input, cfg);
        published_retired_external(bound_cleanup.root, input, cfg);
        std::cout << "persistent farming root rebinding and external recovery checks passed\n"; return 0;
    }
    if (argc == 1 || std::string(argv[1]) == "--cancellation-only")
    {
        require_disk_scratch(parent);
        auto cancellation_name = (parent / "construction-cancellation-XXXXXX").string();
        require(::mkdtemp(cancellation_name.data()), "cannot create construction cancellation fixture");
        Cleanup cancellation_cleanup{fs::path(cancellation_name)};
        construction_cancellation(cancellation_cleanup.root, input, cfg);
        if (argc != 1) { std::cout << "construction cancellation and byte-identical recovery checks passed\n"; return 0; }
    }
    replot_source_selection(root);
    replot_review_options(root);
    replot_preview_models(root, identity());
    replot_save_diagnostics(root);
    if (argc == 1 || std::string(argv[1]) == "--replot-capacity-only")
    {
        replot_single_member_workspace(root, input, cfg);
        // Automatic destination scratch must be on disk, even when TMPDIR is in RAM.
        require_disk_scratch(parent);
        auto name = (parent / "replot-external-projection-XXXXXX").string();
        require(::mkdtemp(name.data()), "cannot create migration scratch projection test directory");
        Cleanup projection_cleanup{fs::path(name)};
        replot_external_projection(projection_cleanup.root, identity());
        temporary_admission(projection_cleanup.root, identity());
    }
    if (argc == 1) { replot_legacy_destination_metadata(root); replot_execution_resource_bindings(root); }
    if (argc == 2 && std::string(argv[1]) == "--replot-capacity-only")
    {
        replot_capacity_prefix();
        replot_status_protocol(root);
        construction_inspection_recovery(root, input, cfg);
        replot_bootstrap_inspection(root, input, cfg);
        replot_output_native_owners(root, input, cfg);
        replot_legacy_destination_metadata(root); replot_execution_resource_bindings(root);
        std::cout << "projected migration output/scratch admission checks passed\n"; return 0;
    }
    cpu_matching_lanes();
    joined_worker_cpu(input);
    if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--prepared-input-only"))
    {
        require_disk_scratch(parent);
        auto name = (parent / "prepared-producer-XXXXXX").string();
        require(::mkdtemp(name.data()), "cannot create prepared producer test directory");
        Cleanup external_cleanup{fs::path(name)}; prepared_producer(external_cleanup.root, input);
        if (argc != 1) { std::cout << "bounded fixture producer and Construction checks passed\n"; return 0; }
    }
    if (farming_audit_only)
    {
        require_disk_scratch(parent);
        auto name = (parent / "farming-audit-XXXXXX").string();
        require(::mkdtemp(name.data()), "cannot create farming audit test directory");
        Cleanup external_cleanup{fs::path(name)};
        bounded_saved_reads(external_cleanup.root);
        farming_saved_reads(external_cleanup.root);
        replot_journal_protocol(external_cleanup.root);
        replot_status_protocol(external_cleanup.root);
        replot_capacity_prefix();
        replot_destination_namespace(external_cleanup.root);
        replot_retirement_protocol(external_cleanup.root);
        replot_publication_names(external_cleanup.root, input);
        farming_compatibility_format(external_cleanup.root);
        farming_joint_forecasts(external_cleanup.root, root);
        farming_reader_scope(); cached_publications(external_cleanup.root);
        farming_legacy_format();
        farming_compact_format();
        farming_replica_staging(external_cleanup.root);
        farming_parallel_audits(external_cleanup.root, input);
        farming_capacity_extents(external_cleanup.root);
        farming_extent_admission(external_cleanup.root);
        farming_preview_handoff(external_cleanup.root);
        group_farm_progress_test::run(external_cleanup.root);
        group_farm_control_test::run(external_cleanup.root);
        group_farm_membership_test::run(external_cleanup.root);
        group_farm_progress_test::relocation(external_cleanup.root, input, cfg);
        farming_evolution(external_cleanup.root, input, cfg);
        farming_active_audit(external_cleanup.root, input, cfg);
        output_reservations(external_cleanup.root, input, cfg);
        published_retired_external(external_cleanup.root, input, cfg);
        successor_staging(external_cleanup.root, input, cfg);
        external_finish_grants(external_cleanup.root, input, cfg);
        std::cout << "farming extent admission, ownership and inactive metadata audit checks passed\n"; return 0;
    }
    writers(root); group_prefetch(root, input); destination_admission(); execution_planning();
    if (prefetch_only) { std::cout << "next-group prefetch and receiver admission checks passed\n"; return 0; }
    construction_selection(); construction_histories(); cache_frontiers(root, cfg);
    {
        // External scratch needs physical allocation, while the existing
        // same-file cases may keep using a RAM-backed temporary directory.
        require_disk_scratch(parent);
        auto name = (parent / "external-observation-XXXXXX").string();
        require(::mkdtemp(name.data()), "cannot create external observation test directory");
        Cleanup external_cleanup{fs::path(name)};
        successor_staging(external_cleanup.root, input, cfg);
        external_finish_grants(external_cleanup.root, input, cfg);
        external_batch_observations(external_cleanup.root, input, cfg);
        replot_journal_protocol(external_cleanup.root);
        replot_status_protocol(external_cleanup.root);
        replot_capacity_prefix();
        replot_destination_namespace(external_cleanup.root);
        replot_retirement_protocol(external_cleanup.root);
        replot_publication_names(external_cleanup.root, input);
        bounded_saved_reads(external_cleanup.root);
        farming_saved_reads(external_cleanup.root);
        farming_compatibility_format(external_cleanup.root);
        farming_joint_forecasts(external_cleanup.root, root);
        farming_reader_scope(); cached_publications(external_cleanup.root);
        farming_legacy_format();
        farming_compact_format();
        farming_replica_staging(external_cleanup.root);
        farming_parallel_audits(external_cleanup.root, input);
        farming_capacity_extents(external_cleanup.root);
        farming_extent_admission(external_cleanup.root);
        farming_preview_handoff(external_cleanup.root);
        group_farm_progress_test::run(external_cleanup.root);
        group_farm_control_test::run(external_cleanup.root);
        group_farm_membership_test::run(external_cleanup.root);
        group_farm_progress_test::relocation(external_cleanup.root, input, cfg);
        farming_evolution(external_cleanup.root, input, cfg);
        farming_active_audit(external_cleanup.root, input, cfg);
        output_reservations(external_cleanup.root, input, cfg);
        published_retired_external(external_cleanup.root, input, cfg);
    }
    test_construction_history(root, input, identity(), cfg); parity(root, input, cfg);
    retuning(root, input, cfg); worker_grants(root, input, cfg); placement_costs(); placement(root, cfg); packing_windows(root, cfg); packing_reads(root, cfg);
    placement_recovery(root, cfg); placement_bounds(root, cfg); layout(root, input, cfg); checkpoint_geometry(root, input, cfg);
    single_pass(root, input, cfg); fresh_payload_forecast(root, cfg);
    contribution_consumption(root, input, cfg);
    contribution_pipeline(root, cfg);
    ordinary_prefix(root, cfg); balanced_traffic(root, cfg);
    admission(root, input, cfg); recovery(root, input, cfg); construction_inspection_recovery(root, input, cfg); replot_bootstrap_inspection(root, input, cfg); replot_output_native_owners(root, input, cfg);
    auto four = root / "four-inputs"; fs::create_directory(four); cfg.merge_inputs = 4;
    cfg.memory_limit_bytes = MergeEngine::memory_bytes(18, cfg, 16);
    parity(four, input, cfg); admission(four, input, cfg); recovery(four, input, cfg);
    auto overlap = root / "overlap"; fs::create_directory(overlap);
    cfg.io_overlap = true; cfg.window_bytes = 65536; cfg.checkpoint_bytes = 1024 * 1024;
    cfg.capacity_bytes = 12 * 1024 * 1024;
    cfg.memory_limit_bytes = std::max(Engine::memory_bytes(18, cfg, 16), MergeEngine::memory_bytes(18, cfg, 16));
    parity(overlap, input, cfg);
    capacity_pressure(overlap, input, cfg);
    for (auto const* point : {"merge-pack-committed:2", "merge-layout-partial", "merge-layout-move-committed:2"})
        interruption(overlap, input, cfg, point);
    std::cout << "same-file balanced merge parity, recycling and recovery checks passed\n";
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
