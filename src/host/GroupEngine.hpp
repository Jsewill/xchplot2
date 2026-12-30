// Same-file construction of ordinary upstream v2 groups. The temporary redo
// workspace is part of the destination file and is removed before publication.
#pragma once
#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/GroupCodec.hpp"
#include "host/GroupCheckpointPolicy.hpp"
#include "host/GroupScratchBudget.hpp"
#include "host/GroupFile.hpp"
#include "host/FileReservation.hpp"
#include "host/GroupPublication.hpp"
#include "host/GroupConstructionIdentity.hpp"
#include "pos2_keygen.h"

#include <cerrno>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <syncstream>
#include <system_error>
#include <type_traits>
#include <utility>
#ifdef __linux__
#include <sys/ioctl.h>
#include <linux/falloc.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <linux/magic.h>
#include <sys/vfs.h>
#endif

#ifndef GROW_IDENTITY
#define GROW_IDENTITY "unversioned-testing-build"
#endif

namespace group_grow
{
using group_tools::require;
using Header = PlotGroupFile::Header;

struct ConstructionInterrupted : std::runtime_error
{
    ConstructionInterrupted() : std::runtime_error("interrupted; repeat the command with --resume") {}
};

[[noreturn]] inline void reservation_failed(std::string const& path, uint64_t bytes, int error)
{
    auto message = "Cannot reserve " + std::to_string(bytes) + " bytes for " + path + ": " +
        std::error_code(error, std::generic_category()).message() + ". Committed plot data is unchanged.";
#ifdef EDQUOT
    if (error == EDQUOT) message += " Check the storage quota for this account or directory before retrying.";
#endif
    if (error == ENOSPC) message += " Free space on this filesystem before retrying.";
    throw std::runtime_error(message);
}

enum class ProgressPhase : size_t { idle, generate, plan, assemble, merge, pack, layout, finalize, publish, count };
// Runtime observation only. Checkpoint stats retain their existing serialized
// representation; the reporting thread never reads a working engine's stats.
struct WorkProgress
{
    std::atomic<ProgressPhase> phase{ProgressPhase::idle};
    std::atomic<uint64_t> began_ns{0}, read_bytes{0}, written_bytes{0};
    static uint64_t now()
    { return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); }
    void begin(ProgressPhase value)
    {
        read_bytes.store(0, std::memory_order_relaxed); written_bytes.store(0, std::memory_order_relaxed);
        began_ns.store(now(), std::memory_order_relaxed); phase.store(value, std::memory_order_release);
    }
};
struct ProgressScope
{
    std::shared_ptr<WorkProgress> progress;
    ProgressPhase previous = ProgressPhase::idle;
    ProgressScope(std::shared_ptr<WorkProgress> value, ProgressPhase phase) : progress(std::move(value))
    {
        if (progress)
        {
            previous = progress->phase.load(std::memory_order_relaxed);
            progress->begin(phase);
        }
    }
    void finish()
    {
        if (!progress) return;
        if (previous == ProgressPhase::idle) progress->phase.store(previous, std::memory_order_release);
        else progress->begin(previous);
        progress.reset();
    }
    ~ProgressScope() { finish(); }
};

struct Config
{
    uint64_t capacity_bytes = uint64_t(std::numeric_limits<int64_t>::max());
    uint64_t window_bytes = 16ull * 1024 * 1024;
    uint64_t codec_bytes = 256ull * 1024 * 1024;
    uint64_t checkpoint_bytes = 256ull * 1024 * 1024;
    bool automatic_checkpoints = false;
    bool io_overlap = true;
    bool release_cache = false;
    bool private_output = false;
    // Persist an identity before a farm admits another speculative writer.
    bool identify_new_output = false;
    unsigned workers = 1;
    std::shared_ptr<CodecScheduler> cpu_scheduler;
    // Optional computation service; storage and durable acceptance stay local.
    // Its retained buffers use a separate controller-admitted RAM partition.
    std::shared_ptr<RemoteEncoder> remote_encoder;
    unsigned merge_inputs = 2;
    uint64_t memory_limit_bytes = UINT64_MAX;
    // Runtime aliases for the same persistent native directory after a mount
    // path changes. Checkpoints retain authority over every owned object.
    std::vector<ConstructionPathBinding> path_bindings;
    std::shared_ptr<WorkProgress> progress;
    // Runtime controller authority, never serialized into a checkpoint. Check
    // only before bounded work or after a recoverable transaction, and join
    // borrowed windows before allowing the exception to leave their owner.
    std::function<bool()> cancelled;
    std::shared_ptr<ScratchWriteBudget> scratch_writes;
    void check_running() const
    { if (cancelled && cancelled()) throw ConstructionInterrupted{}; }
};
struct Identity
{
    Header header{};
    std::vector<uint8_t> memo;
    uint64_t bytes = 0;
    bool pending = false;
    uint16_t old_members = 0, target_members = 0;
    uint64_t pending_peak_bytes = 0;
};
// A stopped construction is reviewed through its existing loader, never a
// writable engine. This evidence binds that inspection; the checkpoint remains
// the authority for recovery and is not copied into another mutable manifest.
struct ConstructionStamp
{
    uint64_t device = 0, inode = 0, bytes = 0, allocated = 0;
    int64_t modified = 0, changed = 0;
    uint32_t modified_ns = 0, changed_ns = 0;
    bool operator==(ConstructionStamp const&) const = default;
};
struct ConstructionInspection
{
    Identity identity;
    ConstructionCheckpointIdentity checkpoint_identity;
    ConstructionStamp target;
    std::array<uint8_t, 32> authority_digest{};
    uint64_t inspection_memory_bytes = 0, recovery_memory_bytes = 0;
    uint16_t committed_members = 0;
    bool checkpoint = false, can_append = false;
};
struct ConstructionInspectionLimits
{
    uint64_t memory_bytes = 0;
    std::chrono::steady_clock::time_point deadline{};
    std::function<bool()> cancelled;
    // Recovery reviews also validate the proposed writer's resources. Status
    // and inventory only need the memory actually used to inspect saved data.
    bool assess_recovery = true;
    void check(uint64_t retained_bytes = 0) const
    {
        require(retained_bytes <= memory_bytes, "construction inspection exceeds its memory grant");
        require(!cancelled || !cancelled(), "construction inspection was cancelled");
        require(std::chrono::steady_clock::now() < deadline, "construction inspection exceeded its time limit");
    }
};
inline ConstructionStamp construction_stamp(int fd, std::string const& path, bool directory = false)
{
    file_io::Stat opened{}, named{};
    auto valid = [&](file_io::Stat const& value)
    { return directory ? file_io::is_directory(value.st_mode) : file_io::is_regular(value.st_mode) && value.st_nlink == 1; };
    require(!file_io::inspect_fd(fd, &opened) && valid(opened) &&
        opened.st_size >= 0 && opened.st_blocks >= 0 && !(directory ? file_io::inspect_link(path.c_str(), &named) : publication::inspect(path, &named)) &&
        valid(named) && named.st_dev == opened.st_dev && named.st_ino == opened.st_ino,
        "construction target filename or links changed during inspection");
    require(uint64_t(opened.st_blocks) <= UINT64_MAX / 512, "construction allocation overflow");
#ifdef __APPLE__
    auto const modified = opened.st_mtimespec, changed = opened.st_ctimespec;
#else
    auto const modified = opened.st_mtim, changed = opened.st_ctim;
#endif
    return {uint64_t(opened.st_dev), uint64_t(opened.st_ino), uint64_t(opened.st_size), uint64_t(opened.st_blocks) * 512,
        modified.tv_sec, changed.tv_sec, uint32_t(modified.tv_nsec), uint32_t(changed.tv_nsec)};
}
struct Plan
{
    bool accepted = false;
    // Fresh planning stores proven upper bounds; apply replaces them with the
    // actual encoded sizes in place, without retaining another full table.
    bool fresh_single_pass = false;
    uint64_t final_bytes = 0, peak_file_bytes = 0, workspace_bytes = 0;
    uint64_t minimum_peak_file_bytes = 0;
    uint64_t largest_chunk_bytes = 0;
    // Used only within append(), while members and worker grants are unchanged.
    uint64_t largest_fresh_work = 0;
    uint16_t new_members = 0;
    std::string reason;
    Header header{};
    std::vector<uint64_t> sizes;
    std::array<uint8_t, 32> members_digest{};
};
struct Result
{
    uint64_t final_bytes = 0, peak_file_bytes = 0, workspace_bytes = 0;
    uint16_t members = 0;
};
struct AppendResult
{
    bool accepted = false, fresh_single_pass = false;
    uint64_t attempted_final_bytes = 0, attempted_peak_bytes = 0;
    std::string reason;
    Result result;
    // A contribution can fail at a different width than the final group.
    uint16_t unencodable_members = 0;

    static AppendResult index_limit(uint16_t members)
    { return {false, false, 0, 0, "the plot format cannot index a chunk at this group size", {}, members}; }
};
enum class WorkPhase : size_t { plan, encode, merge, pack, layout, count };
struct WindowBudgetError : std::runtime_error
{ WindowBudgetError() : std::runtime_error("chunk exceeds the recoverable source-window budget") {} };
struct PhaseStats
{
    uint64_t elapsed_ns = 0, read_ns = 0, write_ns = 0, sync_ns = 0, codec_ns = 0, decode_ns = 0;
    uint64_t read_bytes = 0, written_bytes = 0, read_calls = 0, write_calls = 0, syncs = 0;
};
struct Stats
{
    uint64_t encode_chunks = 0, sized_chunks = 0, write_calls = 0;
    uint64_t checkpoints = 0, syncs = 0, overlap_windows = 0;
    uint64_t read_calls = 0, read_bytes = 0, written_bytes = 0;
    uint64_t read_ns = 0, write_ns = 0, sync_ns = 0;
    uint64_t merge_passes = 0, reclaimed_bytes = 0, max_active_runs = 0;
    uint64_t codec_ns = 0, decode_ns = 0;
    uint64_t layout_moves = 0, layout_bytes = 0, layout_batches = 0, placed_blocks = 0;
    uint64_t contribution_workers = 0, packing_workers = 0, packing_overlap_windows = 0, merge_inputs = 0;
    std::array<PhaseStats, size_t(WorkPhase::count)> phases{};
};

// The pool receipt and controller records use this same monotonic clock. Keep
// one record per operation, even when the encoder and writer overlap windows.
class ConstructionTiming
{
public:
    struct Payload
    {
        uint64_t first_chunk, chunks, first_offset, end_offset = 0;
        uint64_t first_write = 0, last_write = 0, first_hint = 0, hints = 0, hinted_bytes = 0;
    };
    static bool enabled()
    {
        return pos2gpu::plot_runtime_options().phase_timing;
    }
    static uint64_t now() { return enabled() ? WorkProgress::now() : 0; }
    explicit ConstructionTiming(Stats const* stats = nullptr) : begin_(now()), stats_(stats)
    {
        if (begin_ && stats_)
            before_ = {.write_ns = stats_->write_ns, .sync_ns = stats_->sync_ns, .codec_ns = stats_->codec_ns,
                       .decode_ns = stats_->decode_ns, .written_bytes = stats_->written_bytes, .syncs = stats_->syncs};
    }
    template<class Path>
    void finish(char const* phase, PlotGroupId const& group, unsigned collection, Path const& target,
                size_t first, size_t members, Payload const* payload = nullptr) const noexcept
    {
        if (!begin_) return;
        auto const end = WorkProgress::now();
        int const saved = errno;
        try
        {
            std::osyncstream out(std::cerr);
            out << "[grow-construction-timing] phase=" << phase << " group_id=" << group_tools::hex(group.span())
                << " collection=" << collection << " target=" << std::quoted(file_io::path_text(file_io::native_path(target)))
                << " first_member=" << first << " members=" << members << " begin_ns=" << begin_ << " end_ns=" << end;
            if (stats_)
                out << " codec_ns=" << stats_->codec_ns - before_.codec_ns << " decode_ns=" << stats_->decode_ns - before_.decode_ns
                    << " write_ns=" << stats_->write_ns - before_.write_ns
                    << " written_bytes=" << stats_->written_bytes - before_.written_bytes
                    << " sync_ns=" << stats_->sync_ns - before_.sync_ns << " syncs=" << stats_->syncs - before_.syncs;
            if (payload)
                out << " first_chunk=" << payload->first_chunk << " chunks=" << payload->chunks
                    << " first_offset=" << payload->first_offset << " end_offset=" << payload->end_offset
                    << " first_write_begin_ns=" << payload->first_write << " last_write_end_ns=" << payload->last_write
                    << " first_writeback_request_ns=" << payload->first_hint << " writeback_requests=" << payload->hints
                    << " writeback_requested_bytes=" << payload->hinted_bytes;
            out << '\n';
        }
        catch (...) {}
        errno = saved;
    }
private:
    uint64_t begin_;
    Stats const* stats_;
    PhaseStats before_{};
};

// These measure time inside storage syscalls, including kernel waits. They do
// not claim physical device traffic: buffered reads may be served from cache.
inline uint64_t elapsed_ns(std::chrono::steady_clock::time_point begin)
{
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - begin).count());
}

// A phase observes final counters only after its codec tasks have drained.
// Phase times include storage waits; codec and decoder times are measured
// separately around their actual work.
class PhaseTimer
{
public:
    PhaseTimer(Stats& stats, WorkPhase phase, std::shared_ptr<WorkProgress> progress = {}) : stats_(stats), phase_(phase),
        progress_(std::move(progress), ProgressPhase(size_t(phase) + 2)),
        before_{0, stats.read_ns, stats.write_ns, stats.sync_ns, stats.codec_ns, stats.decode_ns,
            stats.read_bytes, stats.written_bytes, stats.read_calls, stats.write_calls, stats.syncs} {}
    ~PhaseTimer() { finish(); }
    void finish()
    {
        if (finished_) return;
        auto& value = stats_.phases[size_t(phase_)];
        value.elapsed_ns += elapsed_ns(begin_);
        value.read_ns += stats_.read_ns - before_.read_ns;
        value.write_ns += stats_.write_ns - before_.write_ns;
        value.sync_ns += stats_.sync_ns - before_.sync_ns;
        value.codec_ns += stats_.codec_ns - before_.codec_ns;
        value.decode_ns += stats_.decode_ns - before_.decode_ns;
        value.read_bytes += stats_.read_bytes - before_.read_bytes;
        value.written_bytes += stats_.written_bytes - before_.written_bytes;
        value.read_calls += stats_.read_calls - before_.read_calls;
        value.write_calls += stats_.write_calls - before_.write_calls;
        value.syncs += stats_.syncs - before_.syncs;
        progress_.finish();
        finished_ = true;
    }
private:
    Stats& stats_;
    WorkPhase phase_;
    ProgressScope progress_;
    PhaseStats before_;
    std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
    bool finished_ = false;
};

// Optional :N chooses the Nth occurrence of a durable boundary. Abrupt exits
// deliberately skip cleanup so the tests exercise the on-disk protocol.
inline void grow_failpoint(std::string const& name)
{
    char const* value = std::getenv("XCHPLOT2_GROW_FAILPOINT");
    if (!value) return;
    std::string setting(value);
    auto const colon = setting.find(':');
    if (setting.substr(0, colon) != name) return;
    static std::atomic<uint64_t> hits{0};
    auto const target = colon == setting.npos ? 1 : group_tools::number(setting.substr(colon + 1).c_str());
    if (hits.fetch_add(1, std::memory_order_relaxed) + 1 == target) std::_Exit(86);
}

// These windows are filled by a complete read or a bounded writer. Only
// expose the bytes just filled, without clearing a large buffer per run.
class TransferWindow
{
public:
    explicit TransferWindow(uint64_t size)
    {
        require(size <= SIZE_MAX, "construction window exceeds addressable memory");
        size_ = size_t(size);
        data_.reset(new uint8_t[size_]);
    }
    uint8_t* data() { return data_.get(); }
    uint8_t const* data() const { return data_.get(); }
    size_t size() const { return size_; }
    std::span<uint8_t> first(size_t count) { return std::span(data(), size_).first(count); }
private:
    std::unique_ptr<uint8_t[]> data_;
    size_t size_;
};

// Only a midpoint interruption needs two writes for the same payload window.
template<class Write>
inline void write_recoverable_window(char const* midpoint, uint64_t length, Write const& write)
{
    char const* value = std::getenv("XCHPLOT2_GROW_FAILPOINT");
    std::string_view const setting(value ? value : "");
    uint64_t begin = 0;
    if (setting.substr(0, setting.find(':')) == midpoint)
    {
        begin = length / 2;
        write(0, begin);
        grow_failpoint(midpoint);
    }
    write(begin, length - begin);
}

// A second farm writer may be interrupted while the first one checkpoints.
// Install the complete zero-member identity before exposing its working name.
inline constexpr uint8_t incremental_bootstrap_version = 0xf0;
inline bool bootstrap_version(uint8_t version)
{ return version == incremental_bootstrap_version || version == 0xf2 || version == 0xf4; }

#ifdef __linux__
inline void verify_group_bootstrap(int fd, Identity const& initial)
{
    Header header{};
    std::array<uint8_t, UINT8_MAX> memo{};
    file_io::Stat info{};
    auto expected = initial.header;
    expected.chunk_index_offset = sizeof(Header) + initial.memo.size();
    require(!file_io::inspect_publication_fd(fd, &info) && info.st_size == file_io::Offset(expected.chunk_index_offset) &&
        file_io::read_at(fd, &header, sizeof(header), 0) == file_io::Count(sizeof(header)) && bootstrap_version(header.version),
        "the interrupted farm marker is not a fresh group identity; preserve both names");
    expected.version = header.version;
    require(!expected.group_size && expected.memo_length == initial.memo.size() && !std::memcmp(&header, &expected, sizeof(header)) &&
        file_io::read_at(fd, memo.data(), expected.memo_length, sizeof(header)) == file_io::Count(expected.memo_length) &&
        std::equal(initial.memo.begin(), initial.memo.end(), memo.begin()),
        "the interrupted farm marker differs from the saved assignment; preserve both names");
}
#endif

inline int create_group_target(std::string const& path, Config const& config, Identity const& initial, uint8_t version)
{
    auto const flags = file_io::read_write | file_io::close_on_exec | file_io::no_follow;
    if (!config.identify_new_output)
        return publication::open(path, flags | file_io::create | file_io::exclusive, config.private_output, 0600);
    require(initial.header.magic == PlotGroupFile::MAGIC && !initial.header.group_size &&
        initial.memo.size() == initial.header.memo_length, "invalid fresh farm group identity");
    auto const target = file_io::native_path(path);
    file_io::Stat occupied{};
    if (!file_io::inspect_link(target, &occupied)) { errno = EEXIST; return -1; }
    if (errno != ENOENT) return -1;
#ifdef __linux__
    publication::check_publication_support(target);
#endif
    auto const work = file_io::native_path(publication::partial(target, true));
    pos2gpu::PlotOutputTemp temporary(work, pos2gpu::OutputAccess::destination);
    auto header = initial.header;
    header.version = version;
    header.chunk_index_offset = sizeof(Header) + initial.memo.size();
    std::array<uint8_t, sizeof(Header) + UINT8_MAX> marker{};
    std::memcpy(marker.data(), &header, sizeof(header));
    std::copy(initial.memo.begin(), initial.memo.end(), marker.begin() + sizeof(header));
    auto const bytes = sizeof(header) + initial.memo.size();
    require(std::fwrite(marker.data(), 1, bytes, temporary.file) == bytes, "cannot write fresh farm group identity");
#ifdef __linux__
    auto const writer = farm_metadata_detail::PublicationFile::writer(temporary.file);
    farm::inventory_detail::Handle lock(::fcntl(::fileno(temporary.file), F_DUPFD_CLOEXEC, 0));
    require(lock.fd >= 0 && !file_io::lock_file(lock.fd, file_io::lock_exclusive | file_io::lock_nonblocking),
        "cannot lock the fresh farm group identity");
#endif
    file_io::Stat expected{};
    temporary.sync_and_close(&expected);
    grow_failpoint("farm-target-prepared");
#ifdef __linux__
    // A linked bootstrap must retain the same durable move receipt as a
    // completed group until its sole surviving name has been synced.
    temporary.renamed = true;
    try { publication::rename(temporary.path, file_io::path_text(work), &lock.fd); }
    catch (...)
    {
        // A failed directory sync can leave both links, or leave the old
        // temporary name free for reuse. Only discard our single-link marker.
        file_io::Stat named{};
        if (!file_io::inspect_publication_link(temporary.path, &named) && named.st_nlink == 1 &&
            writer.matches_name(AT_FDCWD, temporary.path.c_str(), named)) file_io::unlink_file(temporary.path);
        throw;
    }
    // Hand the locked open file description directly to the engine.
    // Closing and reopening creates a gap in ownership, and another
    // reference to the old description can keep our own flock alive.
    file_io::Stat named{}, held{};
    require(!file_io::inspect_publication_link(work, &named) && file_io::is_regular(named.st_mode) &&
        named.st_nlink == 1 && writer.matches_name(AT_FDCWD, work.c_str(), named) &&
        !file_io::inspect_publication_fd(lock.fd, &held),
        "fresh farm group changed before its writer acquired it: " + file_io::path_text(work));
    if (!file_io::same_file(held, named))
    {
        // A mergerfs rename can give the surviving name a new FUSE inode.
        require(bool(writer.backing), "fresh farm group no longer names the open file: " + file_io::path_text(work));
        lock = publication::linked_move::lock_mergerfs_name(AT_FDCWD, work.c_str(), writer, true);
    }
    auto const fd = std::exchange(lock.fd, -1);
#else
    if (file_io::publish_temporary_file(file_io::native_path(temporary.path), work)) return -1;
    temporary.renamed = true;
    file_io::sync_directory(work.parent_path(), "fresh farm group directory", 0);
    auto const fd = file_io::open_file(work, flags, 0600, file_io::FileUse::group_plot);
    if (fd < 0) return fd;
#endif
    file_io::Stat opened{};
    std::array<uint8_t, sizeof(Header) + UINT8_MAX> observed{};
    if (file_io::inspect_publication_fd(fd, &opened) ||
#ifdef __linux__
        !writer.matches_fd(fd, opened) ||
#else
        !file_io::same_file(expected, opened) ||
#endif
        opened.st_nlink != 1 ||
        opened.st_size != expected.st_size || file_io::read_at(fd, observed.data(), bytes, 0) != file_io::Count(bytes) ||
        !std::equal(marker.begin(), marker.begin() + bytes, observed.begin()))
    {
        file_io::close_file(fd);
        throw std::runtime_error("fresh farm group changed before its writer acquired it: " + file_io::path_text(work));
    }
    grow_failpoint("farm-target-identified");
    return fd;
}

// Window workers only overlap encoding with I/O. If the process runs out
// of threads, use the existing serial window loop and checkpoint order.
template<class Worker, class... Args>
std::unique_ptr<Worker> try_window_worker(Args&&... args)
{
    try { return std::make_unique<Worker>(std::forward<Args>(args)...); }
    catch (std::system_error const& error)
    {
        if (error.code() != std::errc::resource_unavailable_try_again) throw;
        return {};
    }
}

class BufferedFreshInput;

class Engine
{
public:
    Engine(std::string path, Config config, bool resume = false,
           std::optional<Identity> initial = std::nullopt);
    ~Engine();
    Engine(Engine const&) = delete;
    Engine& operator=(Engine const&) = delete;

    Identity const& identity() const { return identity_; }
    // Conservative, fixed-memory admission probe. Ambiguous reads and private
    // markers keep the existing serial recovery envelope. An orphan tail can
    // still be discovered while decoding an otherwise ordinary index.
    static bool pending(std::string const& path);
    static ConstructionInspection inspect(std::string const& path, Config config, ConstructionInspectionLimits const& limits,
        std::optional<Identity> const& initial = {});
    static uint64_t inspection_memory_bytes(uint8_t k)
    { return uint64_t(PlotGroupFile::getChunkCountForK(k)) * 32 + 65536; }
    static uint64_t memory_bytes(uint8_t k, Config const& config, uint16_t batch_members = 1,
                                 uint16_t wide_members = 0, uint16_t compact_members = 0);
    uint64_t memory_bytes(uint16_t batch_members = 1, uint16_t wide_members = 0,
                          uint16_t compact_members = 0) const
    { return memory_bytes(identity_.header.k, config_, batch_members, wide_members, compact_members); }
    uint64_t memory_bytes(Members members) const;
    Plan plan(Members members, MemberBatchHash const* hash = nullptr);
    std::optional<Plan> plan_fresh(Members members, MemberBatchHash const* hash = nullptr,
                                   uint64_t* rejected_minimum = nullptr);
    Result apply(Plan& plan, Members members);
    AppendResult append(Members members, MemberBatchHash const* hash = nullptr, bool reject_window = false);
    template <typename Receive>
    std::optional<AppendResult> append_fresh_stream(uint16_t members, uint64_t fragment_bound, Receive&& receive);
    std::optional<AppendResult> append_buffered_fresh(BufferedFreshInput const&);
    Result resume(Members members, MemberBatchHash const* hash = nullptr);
    int& publication_handle() { return fd_; }
    void confirm_identity();
#ifdef XCHPLOT2_CUDA_AJ
    static constexpr uint64_t early_output_bytes = 9792ull << 20;
    void reserve_fresh_output();
#endif
    Stats const& stats() const { return stats_; }
    // Set between operations. Backward rewriting reports the first durably
    // consumed chunk after its codec readers have stopped borrowing that tail.
    void consumed(std::function<void(uint64_t)> callback) { consumed_ = std::move(callback); }
    // Called by the writer after a fresh file has an accepted durable plan and
    // completed payload windows. The remaining service is a wall-time forecast.
    void fresh_write(std::function<void(uint64_t, long double)> observe) { fresh_write_ = std::move(observe); }
    // The farm accounts allocated blocks as well as the logical end of the checkpoint.
    uint64_t fresh_storage_bytes(uint64_t final_bytes, bool allocated = false) const;
    static uint64_t checkpoint_storage_bound(uint64_t bytes, uint64_t window, uint64_t alignment);
    static uint64_t single_member_workspace_bytes(uint64_t final_bound, uint64_t alignment);
    uint64_t checkpoint_bytes() const { return config_.checkpoint_bytes; }
    uint64_t fastest_checkpoint() const { return fastest_checkpoint_; }
    void seed_checkpoint(uint64_t bytes)
    {
        if (config_.automatic_checkpoints && !identity_.pending && !identity_.old_members && bytes)
            config_.checkpoint_bytes = std::min(bytes, PackingCheckpointHistory::maximum_bytes);
    }
    unsigned encoding_workers() const { return active_workers_; }
    // The owner calls between operations, after joining any borrowed windows.
    // Workers share codec_bytes; task descriptors retain their own small reserve.
    void set_workers(unsigned workers)
    {
        auto cfg = config_; cfg.workers = workers;
        require(workers && memory_bytes(identity_.header.k, cfg) <= config_.memory_limit_bytes,
            "ordinary worker grant exceeds memory admission");
        if (workers == config_.workers) return;
        planned_window_.reset(); encoder_.reset(); config_.workers = active_workers_ = workers;
    }
    uint64_t largest_chunk() const
    { return old_sizes_.empty() ? 0 : *std::max_element(old_sizes_.begin(), old_sizes_.end()); }
    void retune(uint64_t window, uint64_t checkpoint)
    {
        require(!identity_.pending && window && checkpoint, "only a complete ordinary group can change its I/O budgets");
        planned_window_.reset(); encoder_.reset();
        source_.reset(); source_size_ = 0;
        config_.window_bytes = window;
        config_.checkpoint_bytes = checkpoint;
    }

private:
    struct ReadOnly {};
    Engine(std::string path, Config config, ReadOnly, ConstructionInspectionLimits const& limits, std::optional<Identity> const& initial, ConstructionStamp& target,
           std::array<uint8_t, 32>& authority);
    static constexpr uint8_t construction_version = incremental_bootstrap_version, finalizing_version = 0xf1;
    static constexpr size_t record_bytes = 1024;
    static uint64_t recovery_storage_bytes(uint64_t payload, uint64_t alignment, uint64_t last_record);
    static constexpr size_t max_tasks = 65536;
    // Even an empty chunk uses codec scratch. Admission can turn overlap
    // off, so use the entire codec budget for this upper bound.
    static size_t codec_task_limit(uint8_t k, Config const& config)
    {
        auto const base = ChunkCodec::estimate_base();
        auto const cost = ChunkCodec::estimate_work(k, 0, 0) - base;
        auto const room = config.codec_bytes - std::min(config.codec_bytes, base);
        return size_t(std::min({uint64_t(max_tasks), PlotGroupFile::getChunkCountForK(k),
            std::max<uint64_t>(1, room / cost)}));
    }
    // One region per member per task. Keep room for at least one complete
    // chunk even for the largest batch and a very small read window.
    static uint64_t region_limit(Config const& config)
    { return std::max<uint64_t>(max_tasks, config.window_bytes / sizeof(FragmentRegion)); }
    size_t task_limit(size_t members) const
    {
        auto const tasks = codec_task_limit(identity_.header.k, config_);
        return members ? size_t(std::min<uint64_t>(tasks, region_limit(config_) / members)) : tasks;
    }
    static constexpr size_t digest_words = member_digest_words;
    struct Record;
    static ConstructionCompatibility checkpoint_compatibility();
    struct Window
    {
        uint64_t first = 0, count = 0, source_begin = 0;
        std::vector<ChunkInput> tasks;
        std::vector<FragmentRegion> regions;
        std::vector<uint64_t> sizes;
        std::vector<EncodedBlock> blocks;
    };
    // One bounded producer, reused across windows. Joining on unwind keeps
    // borrowed member spans alive even when the writer or encoder fails.
    class WindowWorker
    {
    public:
        WindowWorker(Engine& engine, Members members) : engine_(engine), members_(members),
            thread_([this] { run(); }) {}
        ~WindowWorker()
        {
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            ready_.notify_one();
            thread_.join();
        }
        std::future<std::unique_ptr<Window>> encode(uint64_t first, uint64_t count, uint64_t source,
                                                    uint64_t compact_work = 0, uint64_t lane_extra = 0)
        {
            std::packaged_task<std::unique_ptr<Window>()> task([this, first, count, source, compact_work, lane_extra]
            { return engine_.encode_owned(first, count, source, members_, compact_work, lane_extra); });
            auto future = task.get_future();
            {
                std::lock_guard lock(mutex_);
                require(!task_.valid(), "window encoder queue is full");
                task_ = std::move(task);
            }
            ready_.notify_one();
            return future;
        }
    private:
        void run()
        {
            for (;;)
            {
                std::packaged_task<std::unique_ptr<Window>()> task;
                {
                    std::unique_lock lock(mutex_);
                    ready_.wait(lock, [this] { return stopping_ || task_.valid(); });
                    if (stopping_ && !task_.valid()) return;
                    task = std::move(task_);
                }
                task();
            }
        }
        Engine& engine_;
        Members members_;
        std::mutex mutex_;
        std::condition_variable ready_;
        std::packaged_task<std::unique_ptr<Window>()> task_;
        bool stopping_ = false;
        std::thread thread_;
    };
    std::string path_;
    Config config_;
    ConstructionInspectionLimits const* inspection_limits_ = nullptr;
    Identity identity_;
    int fd_ = -1;
    uint64_t device_ = 0, inode_ = 0;
    uint64_t record_alignment_ = record_bytes, fastest_checkpoint_ = 0;
    bool created_ = false, finalizing_ = false;
    bool initialization_orphan_ = false, confirmed_ = false;
    uint64_t fresh_header_bytes_ = 0;
#ifdef XCHPLOT2_CUDA_AJ
    // Private tmpfs only. This descriptor owns the receipt, which never
    // survives closing the file or transferring a checkpoint.
    std::future<uint64_t> warm_space_;
    uint64_t warm_bytes_ = 0;
    uint64_t held_space()
    {
        if (warm_space_.valid()) warm_bytes_ = warm_space_.get();
        if (!warm_bytes_) return 0;
        check_path();
        file_io::Stat info{};
        require(!file_io::inspect_fd(fd_, &info) && info.st_nlink == 1 &&
                uint64_t(info.st_dev) == device_ && uint64_t(info.st_ino) == inode_ &&
                info.st_blocks >= 0 && uint64_t(info.st_blocks) >= warm_bytes_ / 512 &&
                info.st_size >= 0 && uint64_t(info.st_size) <= fresh_header_bytes_ + 65536,
                "fresh reservation changed before admission");
        return warm_bytes_;
    }
#endif
    std::vector<uint64_t> old_sizes_;
    std::vector<FragmentBoundaries> member_boundaries_;
    // The encoder alone borrows this source window. Completed codec output
    // owns its bytes, so the next encode can reuse the buffer during writes.
    std::unique_ptr<uint8_t[]> source_;
    uint64_t source_begin_ = 0, source_size_ = 0;
    std::unique_ptr<Record> record_;
    std::unique_ptr<ParallelEncoder> encoder_;
    // The last sizing window is also the first backward rewrite window. Keep
    // its encoded blocks in the existing codec allocation until apply starts.
    // It is a runtime optimization only; recovery can always regenerate it.
    std::unique_ptr<Window> planned_window_;
    std::array<uint8_t, 32> planned_digest_{};
    bool cow_filesystem_ = false;
    bool overlap_ = false;
    unsigned active_workers_ = 0;
    mutable Stats stats_{};
    std::function<void(uint64_t)> consumed_;
    std::function<void(uint64_t, long double)> fresh_write_;
    // Only immutable, uniquely identified compact members may reuse this digest.
    // Public apply/resume compare the complete identity sequence every time.
    mutable std::unique_ptr<uint64_t[]> digest_ids_;
    mutable size_t digest_count_ = 0;
    mutable std::array<uint8_t, 32> digest_{};

    void read_at(uint64_t offset, std::span<uint8_t> bytes) const;
    std::span<uint8_t const> source_window(uint64_t offset, uint64_t bytes, bool reverse);
    void write_at(uint64_t offset, std::span<uint8_t const> bytes) const;
    static void copy_blocks(std::span<uint8_t> destination, std::span<EncodedBlock const> blocks)
    {
        for (auto const& block : blocks)
        {
            require(block.bytes.size() <= destination.size(), "encoded output block size mismatch");
            std::copy(block.bytes.begin(), block.bytes.end(), destination.begin());
            destination = destination.subspan(block.bytes.size());
        }
        require(destination.empty(), "encoded output block size mismatch");
    }
    void write_blocks(uint64_t offset, std::span<EncodedBlock const> blocks,
                      uint64_t begin, uint64_t length) const;
    void sync() const;
    void start_fresh_writeback(uint64_t begin, uint64_t end, ConstructionTiming::Payload* trace = nullptr) const
    {
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
        // Leave the final partial page writable by the next sequential window.
        uint64_t const aligned = end - end % record_alignment_;
        if (config_.io_overlap && aligned > begin)
        {
            if (trace && ConstructionTiming::enabled())
            {
                if (!trace->hints) trace->first_hint = WorkProgress::now();
                ++trace->hints; trace->hinted_bytes += aligned - begin;
            }
            file_io::start_writeback(fd_, begin, aligned - begin);
        }
#else
        (void)begin; (void)end; (void)trace;
#endif
    }
    void release_clean(uint64_t begin, uint64_t end) const;
    uint64_t file_bytes() const;
    void check_path() const;
    void discover(bool allow_resume, std::optional<Identity> const& initial,
                  std::array<uint8_t, 32>* authority = nullptr);
    uint64_t preallocate(uint64_t end, uint64_t minimum);
    void checkpoint(Record& record);
    void tune_checkpoint(PackingCheckpointHistory& history, uint64_t bytes, uint64_t elapsed,
                         uint64_t checkpoint_ns, uint64_t remaining);
    uint64_t record_offset(uint64_t storage_bytes, unsigned slot) const;
    void replay(Record& record);
    void rewrite(Plan const& plan, Members members, Record& record);
    Result finish(Plan const& plan);
    Result create(Plan& plan, Members members, Record& record, uint64_t compact_work = 0);
    Result apply_prepared(Plan& plan, Members members, uint64_t compact_work = 0);
    template <typename Receive>
    std::optional<AppendResult> write_fresh_stream(uint16_t members, uint64_t fragment_bound, Receive&& receive);
    struct FreshSpaceLimit { char const* reason = nullptr; uint64_t required = 0, available = 0; };
    bool admit_fresh_space(Plan& plan, uint64_t payload_end, FreshSpaceLimit* limit = nullptr);
    void initialize_prepared(Plan& plan);
    Result finish_fresh(Plan& plan, Record const& record);
    std::unique_ptr<Window> encode_owned(uint64_t first, uint64_t count, uint64_t source_begin, Members members,
                                         uint64_t compact_work = 0, uint64_t lane_extra = 0);
    void retain_planned_window(uint64_t first, uint64_t source_begin, std::span<EncodedBlock const> blocks,
                               std::span<uint64_t const> sizes, std::array<uint8_t, 32> const& digest);
    uint64_t load_index(Header const& header, uint64_t bytes, std::vector<uint64_t>& sizes) const;
    void scan_sizes(Header const& header, uint64_t first, uint64_t count, uint64_t begin,
                    uint64_t end, std::vector<uint64_t>& sizes) const;
    void prepare_members(Members members, uint16_t first);
    uint64_t window_codec_bytes() const { return config_.codec_bytes / (overlap_ ? 2 : 1); }
    void reset_encoding();
    void admit_chunk(uint64_t work);
    void prepare_encoding(uint64_t edge, bool reverse, Members members, uint64_t stop = UINT64_MAX);
    std::array<uint8_t, 32> digest_members(Members members, MemberBatchHash const* hash = nullptr) const;
    uint64_t window_count(uint64_t edge, bool reverse, Members members, uint64_t stop = UINT64_MAX);
    std::span<EncodedBlock const> encode_window(uint64_t first, uint64_t count, uint64_t source_begin,
                       std::span<uint64_t const> source_sizes, Members members,
                       std::vector<ChunkInput>& tasks,
                       std::vector<FragmentRegion>& regions,
                       std::span<uint64_t> sizes, bool size_only = false, bool reverse = false);
};

inline std::array<uint8_t, 32> grow_digest(std::span<uint8_t const> bytes, CodecScheduler* scheduler = nullptr)
{
    CodecScheduler::Lease compute(scheduler);
    struct sha256 context;
    std::array<uint8_t, 32> result{};
    sha256_init(&context);
    if (!bytes.empty()) sha256_update(&context, bytes.data(), bytes.size());
    sha256_sum(&context, result.data());
    return result;
}
inline uint64_t grow_add(uint64_t a, uint64_t b)
{
    return file_io::add_offset(a, b);
}
#ifdef __linux__
using file_io::extent_map_unavailable;
using file_io::inspect_file_extents;

inline uint32_t growth_filesystem(int fd)
{
    struct statfs fs{};
    if (::fstatfs(fd, &fs)) throw std::system_error(errno, std::generic_category(), "cannot inspect construction filesystem");
    return uint32_t(fs.f_type);
}
inline bool filesystem_can_share_extents(uint32_t type)
{
    // Local RAM filesystems cannot reflink an extent. Missing FIEMAP
    // support there does not imply a second copy of the entire group.
    return type != TMPFS_MAGIC && type != RAMFS_MAGIC &&
        type != MSDOS_SUPER_MAGIC && type != file_io::exfat_magic;
}

inline bool growth_needs_cow_headroom(int fd)
{
    auto const type = growth_filesystem(fd);
    if (type == BTRFS_SUPER_MAGIC) return true;
    if (!filesystem_can_share_extents(type)) return false;
    // Reopened journals also need overwrite headroom on shares that conceal
    // the backing filesystem. A zero-count query asks for the extent count.
    struct fiemap query{};
    query.fm_length = 1; query.fm_flags = FIEMAP_FLAG_SYNC;
    if (!::ioctl(fd, FS_IOC_FIEMAP, &query)) return false;
    int const error = errno;
    if (!extent_map_unavailable(error)) throw std::system_error(error, std::generic_category(), "cannot inspect construction extent sharing");
    return true;
}

// Keep rejecting extents positively identified as shared. When the mapping
// API is unavailable, return the complete prefix that might need a CoW copy.
inline uint64_t possible_shared_prefix(int fd, uint64_t bytes, char const* shared, char const* unavailable)
{
    auto const mapped = inspect_file_extents(fd, bytes, FIEMAP_FLAG_SYNC, [&](auto const& extent) {
        require(!(extent.fe_flags & FIEMAP_EXTENT_SHARED), shared);
    }, unavailable);
    return !mapped && filesystem_can_share_extents(growth_filesystem(fd)) ? bytes : 0;
}
#endif
inline std::array<uint8_t, 32> construction_digest(ConstructionInspection const& inspected,
    std::array<uint8_t, 32> const& checkpoint, std::string_view protocol)
{
    struct sha256 context; sha256_init(&context);
    sha256_update(&context, reinterpret_cast<uint8_t const*>(protocol.data()), protocol.size());
    sha256_update(&context, checkpoint.data(), checkpoint.size());
    auto number = [&](uint64_t value)
    {
        std::array<uint8_t, 8> bytes{};
        for (auto& byte : bytes) { byte = uint8_t(value); value >>= 8; }
        sha256_update(&context, bytes.data(), bytes.size());
    };
    auto const& stamp = inspected.target;
    for (auto value : {stamp.device, stamp.inode, stamp.bytes, stamp.allocated,
        uint64_t(stamp.modified), uint64_t(stamp.changed), uint64_t(stamp.modified_ns), uint64_t(stamp.changed_ns)}) number(value);
    auto const& header = inspected.identity.header;
    sha256_update(&context, reinterpret_cast<uint8_t const*>(&header), sizeof(header));
    if (!inspected.identity.memo.empty()) sha256_update(&context, inspected.identity.memo.data(), inspected.identity.memo.size());
    number(inspected.checkpoint); number(inspected.committed_members); number(inspected.can_append);
    std::array<uint8_t, 32> result{}; sha256_sum(&context, result.data()); return result;
}

struct Engine::Record
{
    std::array<char, 16> magic{};
    uint64_t sequence = 0;
    uint32_t format = 2;
    uint8_t pending = 0, fresh = 0;
    Header original{}, target{};
    uint64_t original_bytes = 0, final_bytes = 0, storage_bytes = 0, record_alignment = 0;
    uint64_t redo_offset = 0, redo_capacity = 0, redo_bytes = 0, redo_chunks = 0;
    uint64_t remaining = 0, old_frontier = 0, new_frontier = 0;
    uint64_t largest_chunk = 0;
    std::array<uint8_t, 255> memo{};
    std::array<uint8_t, 32> members_digest{}, redo_digest{};
    std::array<char, 64> build{};
};

inline ConstructionCompatibility Engine::checkpoint_compatibility()
{
    return construction_compatibility({sizeof(Record), alignof(Record), offsetof(Record, sequence), offsetof(Record, format),
        offsetof(Record, pending), offsetof(Record, fresh), offsetof(Record, original), offsetof(Record, target),
        offsetof(Record, original_bytes), offsetof(Record, final_bytes), offsetof(Record, storage_bytes),
        offsetof(Record, record_alignment), offsetof(Record, redo_offset), offsetof(Record, redo_capacity),
        offsetof(Record, redo_bytes), offsetof(Record, redo_chunks), offsetof(Record, remaining),
        offsetof(Record, old_frontier), offsetof(Record, new_frontier), offsetof(Record, largest_chunk),
        offsetof(Record, memo), offsetof(Record, members_digest), offsetof(Record, redo_digest), offsetof(Record, build)});
}

inline bool Engine::pending(std::string const& path)
{
    int fd = publication::open(path.c_str(), file_io::read_only | file_io::close_on_exec | file_io::no_follow);
    if (fd < 0) return true;
    struct Close { int fd; ~Close() { file_io::close_file(fd); } } close{fd};
    file_io::Stat info{}; file_io::Space allocation{}; long const page = file_io::page_size();
    if (file_io::inspect_fd(fd, &info) || !file_io::is_regular(info.st_mode) || info.st_size < file_io::Offset(sizeof(Header)) ||
        file_io::space_fd(fd, &allocation) || page <= 0 || info.st_blksize <= 0) return true;
    auto read = [&](uint64_t offset, std::span<uint8_t> bytes)
    {
        while (!bytes.empty())
        {
            auto n = file_io::read_at(fd, bytes.data(), bytes.size(), file_io::Offset(offset));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            offset += uint64_t(n); bytes = bytes.subspan(size_t(n));
        }
        return true;
    };
    Header header{};
    if (!read(0, {reinterpret_cast<uint8_t*>(&header), sizeof(header)}) ||
        header.magic != PlotGroupFile::MAGIC || header.version != PlotGroupFile::FORMAT_VERSION) return true;
    uint64_t const alignment = std::max({uint64_t(record_bytes), uint64_t(page), uint64_t(info.st_blksize),
        uint64_t(allocation.f_bsize), uint64_t(allocation.f_frsize)});
    if (uint64_t(info.st_size) < alignment + record_bytes) return false;
    uint64_t const last = (uint64_t(info.st_size) - record_bytes) / alignment * alignment;
    for (uint64_t offset : {last - alignment, last})
    {
        std::array<uint8_t, record_bytes> bytes{};
        if (!read(offset, bytes)) return true;
        auto const digest = grow_digest(std::span(bytes).first(record_bytes - 32));
        if (std::equal(digest.begin(), digest.end(), bytes.end() - 32) &&
            !std::memcmp(bytes.data(), "XCHPLOT2GROWv1\0\0\0", 16)) return true;
    }
    return false;
}

inline Engine::Engine(std::string path, Config config, bool allow_resume,
                      std::optional<Identity> initial)
    : path_(std::move(path)), config_(config), active_workers_(config.workers)
{
    require(config_.window_bytes && config_.window_bytes <= SIZE_MAX && config_.codec_bytes && config_.checkpoint_bytes &&
            config_.workers && config_.capacity_bytes <= uint64_t(INT64_MAX), "invalid growth budget");
    reset_encoding();
    if (initial && !allow_resume)
    {
        fd_ = create_group_target(path_, config_, *initial, construction_version);
        created_ = fd_ >= 0;
    }
    else fd_ = publication::open(path_.c_str(), file_io::read_write | file_io::close_on_exec | file_io::no_follow);
    if (fd_ < 0 && errno == ENOENT && initial)
    {
        fd_ = create_group_target(path_, config_, *initial, construction_version);
        created_ = fd_ >= 0;
    }
    require(fd_ >= 0, "cannot open growth target: " + path_ + ": " + std::strerror(errno));
    try
    {
        require(file_io::lock_file(fd_, file_io::lock_exclusive | file_io::lock_nonblocking) == 0, "growth target is already in use");
        file_io::Stat info{};
        require(file_io::inspect_fd(fd_, &info) == 0 && file_io::is_regular(info.st_mode) && info.st_nlink == 1,
                "growth target must be a regular file with one link");
        device_ = info.st_dev;
        inode_ = info.st_ino;
        file_io::Space allocation{};
        long const page_size = file_io::page_size();
        require(file_io::space_fd(fd_, &allocation) == 0 && allocation.f_bsize && info.st_blksize > 0 && page_size > 0,
                "cannot determine recovery record alignment");
        record_alignment_ = std::max({uint64_t(record_bytes), uint64_t(info.st_blksize),
            uint64_t(allocation.f_bsize), uint64_t(allocation.f_frsize), uint64_t(page_size)});
#ifdef __linux__
        cow_filesystem_ = growth_needs_cow_headroom(fd_);
#endif
        if (created_ && config_.identify_new_output) fresh_header_bytes_ = sizeof(Header) + initial->memo.size();
        discover(allow_resume, initial);
    }
    catch (...)
    {
        if (created_ && file_bytes() == fresh_header_bytes_) {
            file_io::Stat named{};
            if (!publication::inspect(path_, &named) && uint64_t(named.st_dev) == device_ && uint64_t(named.st_ino) == inode_)
                publication::remove(path_);
        }
        file_io::close_file(fd_);
        fd_ = -1;
        throw;
    }
}
#ifdef XCHPLOT2_CUDA_AJ
inline void Engine::reserve_fresh_output()
{
    if (!created_ || identity_.pending || identity_.old_members || !config_.private_output ||
        config_.remote_encoder || cow_filesystem_ || config_.capacity_bytes < (10ull << 30) ||
        warm_space_.valid() || warm_bytes_ || growth_filesystem(fd_) != TMPFS_MAGIC) return;
    file_io::Space allocation{};
    if (file_io::space_fd(fd_, &allocation) || !allocation.f_frsize ||
        allocation.f_bavail < (12ull << 30) / allocation.f_frsize) return;

    // KEEP_SIZE leaves the original EOF intact. No credit on failure.
    try
    {
        warm_space_ = std::async(std::launch::async, [fd = fd_]() -> uint64_t {
            int status;
            do { status = file_io::allocate_file(fd, file_io::keep_size, 0, file_io::Offset(early_output_bytes)); }
            while (status && errno == EINTR);
            return status ? 0 : early_output_bytes;
        });
    }
    catch (std::system_error const&) {}
    catch (std::bad_alloc const&) {}
}
#endif

inline Engine::~Engine()
{
    if (fd_ >= 0)
    {
#ifdef __linux__
#ifdef XCHPLOT2_CUDA_AJ
        if (warm_space_.valid()) warm_space_.wait();
#endif
        // The controller has finished with this synced group. Release its
        // cached pages so completed files do not consume the next group's RAM.
        // Advice is best effort; retain cache while a group is still growing.
        if (stats_.syncs && !identity_.pending && !finalizing_)
            (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
        if (created_ && file_bytes() == fresh_header_bytes_)
        {
            file_io::Stat info{};
            if (publication::inspect(path_.c_str(), &info) == 0 && uint64_t(info.st_dev) == device_ &&
                uint64_t(info.st_ino) == inode_) publication::remove(path_.c_str());
        }
        file_io::close_file(fd_);
    }
}
inline Engine::Engine(std::string path, Config config, ReadOnly, ConstructionInspectionLimits const& limits, std::optional<Identity> const& initial, ConstructionStamp& target,
                      std::array<uint8_t, 32>& authority)
    : path_(std::move(path)), config_(config), inspection_limits_(&limits)
{
    limits.check(65536);
    require(config_.window_bytes && config_.window_bytes <= SIZE_MAX && config_.codec_bytes && config_.checkpoint_bytes &&
        config_.workers && config_.capacity_bytes <= uint64_t(INT64_MAX), "invalid growth budget");
    if (limits.assess_recovery)
        require(config_.codec_bytes >= ChunkCodec::estimate_base(), "codec budget cannot hold one worker");
    fd_ = publication::open(path_.c_str(), file_io::read_only | file_io::close_on_exec | file_io::no_follow);
    require(fd_ >= 0, "cannot inspect growth target: " + path_);
    try
    {
        target = construction_stamp(fd_, path_); auto const& before = target;
        device_ = before.device; inode_ = before.inode;
        file_io::Stat info{}; file_io::Space allocation{}; long const page = file_io::page_size();
        require(!file_io::inspect_fd(fd_, &info) && !file_io::space_fd(fd_, &allocation) &&
            allocation.f_bsize && info.st_blksize > 0 && page > 0, "cannot inspect growth record alignment");
        record_alignment_ = std::max({uint64_t(record_bytes), uint64_t(info.st_blksize),
            uint64_t(allocation.f_bsize), uint64_t(allocation.f_frsize), uint64_t(page)});
        discover(true, initial, &authority);
        if (limits.assess_recovery)
            require(!record_ || record_->largest_chunk <= config_.window_bytes,
                "saved growth chunks exceed the current window grant; restore a compatible window before recovery");
        require(before.bytes <= config_.capacity_bytes && identity_.bytes <= config_.capacity_bytes,
            "saved growth workspace exceeds capacity");
        require(construction_stamp(fd_, path_) == before, "growth target changed during inspection");
    }
    catch (...) { file_io::close_file(fd_); fd_ = -1; throw; }
}
inline ConstructionInspection Engine::inspect(std::string const& path, Config config, ConstructionInspectionLimits const& limits,
                                              std::optional<Identity> const& initial)
{
    ConstructionInspection result; std::array<uint8_t, 32> authority{};
    Engine engine(path, config, ReadOnly{}, limits, initial, result.target, authority); result.identity = engine.identity_;
    result.checkpoint = bool(engine.record_); result.committed_members = engine.identity_.old_members;
    if (engine.record_) result.checkpoint_identity = construction_checkpoint_identity(
        "xchplot2-grow-" + std::to_string(engine.record_->format), construction_build_text(engine.record_->build),
        engine.record_->format == 1, checkpoint_compatibility());
    result.can_append = !engine.identity_.pending;
    result.inspection_memory_bytes = inspection_memory_bytes(result.identity.header.k);
    if (limits.assess_recovery)
        result.recovery_memory_bytes = memory_bytes(result.identity.header.k, config,
            uint16_t(result.identity.target_members - result.identity.old_members), 0,
            uint16_t(result.identity.target_members - result.identity.old_members));
    result.authority_digest = construction_digest(result, authority, "ordinary");
    require(construction_stamp(engine.fd_, path) == result.target, "growth target changed during inspection"); return result;
}
inline uint64_t Engine::file_bytes() const
{
    file_io::Stat info{};
    require(file_io::inspect_fd(fd_, &info) == 0 && info.st_size >= 0, "cannot inspect growth target size");
    return uint64_t(info.st_size);
}
inline void Engine::check_path() const
{
    file_io::Stat info{};
    require(publication::inspect(path_.c_str(), &info) == 0 && file_io::is_regular(info.st_mode) && info.st_nlink == 1 &&
                uint64_t(info.st_dev) == device_ && uint64_t(info.st_ino) == inode_,
            "growth target filename or links changed while open");
}
inline void Engine::read_at(uint64_t offset, std::span<uint8_t> bytes) const
{
    config_.check_running();
    if (inspection_limits_) inspection_limits_->check();
    grow_add(offset, bytes.size());
    while (!bytes.empty())
    {
        if (inspection_limits_) inspection_limits_->check();
        auto const begin = std::chrono::steady_clock::now();
        auto const n = file_io::read_at(fd_, bytes.data(), std::min(bytes.size(), size_t(file_io::max_transfer)), file_io::Offset(offset));
        stats_.read_ns += elapsed_ns(begin); ++stats_.read_calls;
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "cannot read growth target: " + std::string(std::strerror(errno)));
        stats_.read_bytes += uint64_t(n);
        if (config_.progress) config_.progress->read_bytes.fetch_add(uint64_t(n), std::memory_order_relaxed);
        offset += uint64_t(n);
        bytes = bytes.subspan(size_t(n));
    }
}
inline std::span<uint8_t const> Engine::source_window(uint64_t offset, uint64_t bytes, bool reverse)
{
    if (!bytes) return {};
    config_.check_running();
    uint64_t const begin = sizeof(Header) + identity_.memo.size(), end = grow_add(offset, bytes);
    uint64_t const limit = reverse ? end :
        (record_ && identity_.pending ? record_->old_frontier : uint64_t(identity_.header.chunk_index_offset));
    require(offset >= begin && end <= limit && bytes <= config_.window_bytes, "invalid growth source window");
    if (offset < source_begin_ || end - source_begin_ > source_size_)
    {
        // Codec admission may use only a fraction of the I/O window. Read
        // adjacent source bytes together, including during backward growth,
        // without another allocation or copying them into each codec task.
        uint64_t const first = reverse ? end - std::min(config_.window_bytes, end - begin) : offset;
        uint64_t const count = reverse ? end - first : std::min(config_.window_bytes, limit - first);
        if (!source_) source_.reset(new uint8_t[size_t(config_.window_bytes)]);
        uint64_t kept_begin = first, kept_end = first;
        if (source_size_)
        {
            uint64_t const lo = std::max(first, source_begin_), hi = std::min(first + count, source_begin_ + source_size_);
            if (lo < hi)
            {
                std::memmove(source_.get() + size_t(lo - first), source_.get() + size_t(lo - source_begin_), size_t(hi - lo));
                kept_begin = lo; kept_end = hi;
            }
        }
        source_size_ = 0;
        if (kept_begin > first) read_at(first, {source_.get(), size_t(kept_begin - first)});
        if (kept_end < first + count)
            read_at(kept_end, {source_.get() + size_t(kept_end - first), size_t(first + count - kept_end)});
        source_begin_ = first; source_size_ = count;
    }
    return {source_.get() + size_t(offset - source_begin_), size_t(bytes)};
}
inline void Engine::write_at(uint64_t offset, std::span<uint8_t const> bytes) const
{
    grow_add(offset, bytes.size());
    while (!bytes.empty())
    {
        auto const begin = std::chrono::steady_clock::now();
        auto const n = file_io::write_at(fd_, bytes.data(), std::min(bytes.size(), size_t(file_io::max_transfer)), file_io::Offset(offset));
        stats_.write_ns += elapsed_ns(begin);
        ++stats_.write_calls;
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "cannot write growth target; retain this file and resume after resolving: " +
                       std::string(std::strerror(errno)));
        stats_.written_bytes += uint64_t(n);
        if (config_.progress) config_.progress->written_bytes.fetch_add(uint64_t(n), std::memory_order_relaxed);
        offset += uint64_t(n);
        bytes = bytes.subspan(size_t(n));
    }
}
inline void Engine::write_blocks(uint64_t offset, std::span<EncodedBlock const> blocks,
                                 uint64_t begin, uint64_t length) const
{
    grow_add(offset, length);
    uint64_t const end = grow_add(begin, length);
    // POSIX guarantees at least 16 vectors. Borrow codec blocks without another
    // window-sized copy, and handle partial writes just as write_at does.
    std::array<file_io::IoVec, 16> vectors{};
    size_t count = 0, buffered = 0;
    uint64_t written = 0, block_begin = 0;
    auto flush = [&]
    {
        size_t first = 0;
        while (first < count)
        {
            auto const started = std::chrono::steady_clock::now();
            auto const n = file_io::writev_at(fd_, vectors.data() + first, int(count - first), file_io::Offset(offset));
            stats_.write_ns += elapsed_ns(started);
            ++stats_.write_calls;
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "cannot write growth target; retain this file and resume after resolving: " +
                           std::string(std::strerror(errno)));
            stats_.written_bytes += uint64_t(n);
            if (config_.progress) config_.progress->written_bytes.fetch_add(uint64_t(n), std::memory_order_relaxed);
            offset += uint64_t(n);
            written += uint64_t(n);
            size_t used = size_t(n);
            while (first < count && used >= vectors[first].iov_len)
            {
                used -= vectors[first].iov_len;
                ++first;
            }
            if (used)
            {
                vectors[first].iov_base = static_cast<uint8_t*>(vectors[first].iov_base) + used;
                vectors[first].iov_len -= used;
            }
        }
        count = buffered = 0;
    };
    for (auto const& block : blocks)
    {
        uint64_t const block_end = grow_add(block_begin, block.bytes.size());
        uint64_t const lo = std::max(begin, block_begin), hi = std::min(end, block_end);
        if (lo < hi)
        {
            auto bytes = block.bytes.subspan(size_t(lo - block_begin), size_t(hi - lo));
            while (!bytes.empty())
            {
                size_t const size = std::min(bytes.size(), size_t(file_io::max_transfer) - buffered);
                vectors[count++] = {const_cast<uint8_t*>(bytes.data()), size};
                buffered += size;
                bytes = bytes.subspan(size);
                if (count == vectors.size() || buffered == size_t(file_io::max_transfer)) flush();
            }
        }
        block_begin = block_end;
    }
    flush();
    require(written == length, "encoded output block size mismatch");
}
inline void Engine::sync() const
{
    int result;
    auto const begin = std::chrono::steady_clock::now();
    do { result = file_io::flush(fd_); } while (result && errno == EINTR);
    stats_.sync_ns += elapsed_ns(begin);
    require(result == 0, "cannot sync growth target; retain this file for resume");
    ++stats_.syncs;
}
inline void Engine::release_clean(uint64_t begin, uint64_t end) const
{
    if (config_.release_cache) file_io::release_clean(fd_, begin, end, record_alignment_);
}
inline uint64_t Engine::memory_bytes(uint8_t k, Config const& config, uint16_t batch_members,
                                     uint16_t wide_members, uint16_t compact_members)
{
    require(pos2gpu::supported_plot_k(k), "invalid group k for memory admission");
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(k);
    // Fixed chunk-size tables, bounded source windows, aggregate codec scratch,
    // the packed index and its replacement writer, task descriptors and spans.
    uint64_t const lanes = config.io_overlap ? 2 : 1;
    uint64_t result = grow_add(grow_add(config.window_bytes, config.window_bytes), config.codec_bytes);
    result = grow_add(result, chunks * (sizeof(uint64_t) * 4));
    // Bounded logical-fragment decode buffer plus conservative SHA/FFI stack.
    result = grow_add(result, digest_words * sizeof(uint64_t) + 4096);
    // Count tasks and member regions separately. Rounding a window down to
    // whole chunks must never lower the estimate when a member is added.
    uint64_t const tasks = codec_task_limit(k, config);
    uint64_t const regions = std::min(tasks * batch_members, region_limit(config));
    uint64_t const encoding = lanes * (tasks * (sizeof(ChunkInput) + sizeof(uint64_t) * 4) +
        regions * sizeof(FragmentRegion) + std::min<uint64_t>(tasks, config.workers) * sizeof(EncodedBlock));
    // Fresh sizing and incoming encoded windows use their own limits.
    uint64_t const sizing = std::min<uint64_t>(chunks, max_tasks);
    uint64_t const sizing_bytes = 2 * sizing * sizeof(uint64_t) +
        std::min<uint64_t>(sizing, config.workers) * batch_members * sizeof(FragmentRegion);
    uint64_t const validating = std::min<uint64_t>(chunks, fresh_group_window_chunks) *
        (sizeof(ChunkInput) + sizeof(uint64_t));
    result = grow_add(result, std::max({encoding, sizing_bytes, validating}));
    require(compact_members <= batch_members && wide_members <= batch_members - compact_members,
            "invalid member storage counts");
    result = grow_add(result, uint64_t(batch_members) * sizeof(FragmentBoundaries));
    result = grow_add(result, uint64_t(batch_members - compact_members) * (chunks + 1) * sizeof(uint32_t));
    result = grow_add(result, uint64_t(wide_members) * (chunks + 1) * (sizeof(size_t) - sizeof(uint32_t)));
    if (compact_members == batch_members)
        result = grow_add(result, uint64_t(batch_members) * sizeof(uint64_t));
    result = grow_add(result, ParallelEncoder::memory_bytes(config.workers, !config.cpu_scheduler));
    return grow_add(result, sizeof(Engine) + sizeof(Record) + sizeof(WindowWorker) + record_bytes * 2 +
        PackingCheckpointHistory::memory_bytes() + sizeof(DurableWriteHistory));
}

inline uint64_t Engine::memory_bytes(Members members) const
{
    require(members.size() <= UINT16_MAX, "invalid memory-admission membership");
    uint16_t compact = 0, wide = 0;
    for (size_t i = 0; i < members.size(); ++i)
    {
        auto const member = members[i];
        if (member.compact()) ++compact;
        else if (member.size() > UINT32_MAX) ++wide;
    }
    return memory_bytes(uint16_t(members.size()), wide, compact);
}

inline uint64_t Engine::load_index(Header const& header, uint64_t bytes, std::vector<uint64_t>& sizes) const
{
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(header.k);
    require(header.group_size && header.chunk_index_offset >= sizeof(Header) + header.memo_length &&
        header.chunk_index_offset < bytes, "invalid group index bounds");
    uint64_t const available = std::min(bytes - header.chunk_index_offset, chunks * 8);
    std::vector<uint8_t> packed(size_t(available), 0);
    read_at(header.chunk_index_offset, packed);
    sizes.resize(size_t(chunks));
    uint64_t position = 0, payload = sizeof(Header) + header.memo_length;
    auto bit = [&]()
    {
        require(position / 8 < packed.size(), "truncated group index");
        bool const value = (packed[size_t(position / 8)] >> (position % 8)) & 1;
        ++position;
        return value;
    };
    unsigned const rice = unsigned(gsz_rice_k_for_g(header.group_size));
    uint64_t const expected = gsz_expected_for_g(header.group_size);
    require(rice < 63, "invalid group index parameter");
    for (auto& size : sizes)
    {
        config_.check_running();
        if (inspection_limits_) inspection_limits_->check();
        bool const negative = bit();
        uint64_t remainder = 0;
        for (unsigned i = 0; i < rice; ++i) remainder |= uint64_t(bit()) << i;
        uint64_t quotient = 0;
        while (bit()) { ++quotient; require(quotient + rice + 2 <= 64, "invalid group index unary"); }
        uint64_t const magnitude = (quotient << rice) | remainder;
        require(!negative || magnitude < expected, "invalid group index delta");
        size = negative ? expected - magnitude : grow_add(expected, magnitude);
        check_gsz_size(size, header.group_size);
        payload = grow_add(payload, size);
        require(payload <= header.chunk_index_offset, "group index exceeds payload");
    }
    require(payload == header.chunk_index_offset, "group index does not cover payload");
    BitWriter canonical;
    gsz_encode(sizes, header.group_size, canonical);
    auto const index = canonical.asBytes();
    require(index.size() <= packed.size() && std::equal(index.begin(), index.end(), packed.begin()),
            "group index is not canonical");
    return index.size();
}

inline void Engine::discover(bool allow_resume, std::optional<Identity> const& initial,
                             std::array<uint8_t, 32>* authority)
{
    uint64_t const bytes = file_bytes();
    static_assert(sizeof(Record) + sizeof(ConstructionCompatibility) <= record_bytes - 32);
    auto valid_header = [&](Header const& header)
    {
        require(header.magic == PlotGroupFile::MAGIC && pos2gpu::supported_plot_parameters(header.k, header.strength),
            "invalid ordinary upstream group identity");
        if (inspection_limits_) inspection_limits_->check(inspection_memory_bytes(header.k));
        if (!inspection_limits_ || inspection_limits_->assess_recovery)
            require(memory_bytes(header.k, config_, 0) <= config_.memory_limit_bytes,
                "group index/windows/codec exceed the memory budget");
    };
    if (bytes >= grow_add(record_alignment_, record_bytes))
    {
        for (unsigned slot = 0; slot < 2; ++slot)
        {
            std::array<uint8_t, record_bytes> packed{};
            read_at(record_offset(bytes, slot), packed);
            auto const checksum = grow_digest(std::span(packed).first(record_bytes - 32));
            if (!std::equal(checksum.begin(), checksum.end(), packed.end() - 32)) continue;
            Record candidate{};
            std::memcpy(&candidate, packed.data(), sizeof(candidate));
            if (std::string_view(candidate.magic.data(), candidate.magic.size()) !=
                std::string_view("XCHPLOT2GROWv1\0\0\0", 16)) continue;
            check_construction_format(candidate.format == 1 || candidate.format == 2, "growth");
            if (candidate.format == 1) check_construction_build(candidate.build, GROW_IDENTITY, "growth");
            else
            {
                ConstructionCompatibility compatibility{};
                std::memcpy(&compatibility, packed.data() + sizeof(candidate), sizeof(compatibility));
                check_construction_compatibility(compatibility, checkpoint_compatibility(), "growth");
            }
            require(candidate.storage_bytes == bytes &&
                    candidate.record_alignment == record_alignment_,
                    "invalid growth checkpoint format or length");
            if (!record_ || candidate.sequence > record_->sequence)
            {
                record_ = std::make_unique<Record>(candidate);
                if (authority) *authority = checksum;
            }
        }
    }
    if (record_)
    {
        require(allow_resume, "in-progress group is not farmable; use --resume");
        auto const& saved = *record_;
        valid_header(saved.original);
        valid_header(saved.target);
        uint64_t const start = sizeof(Header) + saved.original.memo_length;
        uint64_t const chunks = PlotGroupFile::getChunkCountForK(saved.target.k);
        uint16_t const pending_members = saved.remaining ?
            uint16_t(saved.target.group_size - saved.original.group_size) : 0;
        // Discovery has no incoming payload yet. Charge every pending task
        // descriptor and recovery buffer; exact storage admission follows in
        // prepare_members before allocating boundaries or replaying mutations.
        if (!inspection_limits_ || inspection_limits_->assess_recovery)
            require(memory_bytes(saved.target.k, config_, pending_members, 0, pending_members) <=
                config_.memory_limit_bytes, "saved batch metadata exceeds memory budget");
        require(saved.original.version == PlotGroupFile::FORMAT_VERSION &&
            saved.target.version == PlotGroupFile::FORMAT_VERSION &&
            saved.target.group_size > saved.original.group_size &&
            saved.target.memo_length == saved.original.memo_length &&
            saved.original.group_id == saved.target.group_id && saved.original.k == saved.target.k &&
            saved.original.strength == saved.target.strength && saved.original.meta_group == saved.target.meta_group &&
            saved.pending <= 1 && saved.fresh <= 1 &&
            (!saved.fresh || (!saved.original.group_size && !saved.pending && !saved.redo_bytes && !saved.redo_chunks)) &&
            saved.final_bytes <= bytes && saved.redo_offset <= record_offset(bytes, 0) &&
            saved.redo_offset == saved.target.chunk_index_offset &&
            saved.redo_capacity == record_offset(bytes, 0) - saved.redo_offset &&
            saved.redo_bytes <= saved.redo_capacity &&
            saved.remaining <= chunks && saved.redo_chunks <= chunks - saved.remaining &&
            saved.original.chunk_index_offset >= start && saved.target.chunk_index_offset >= start &&
            saved.final_bytes > saved.target.chunk_index_offset &&
            (saved.original.group_size ? saved.original_bytes > saved.original.chunk_index_offset :
                saved.original_bytes == 0 && saved.original.chunk_index_offset == start) &&
            saved.original_bytes <= bytes && saved.old_frontier >= start && saved.new_frontier >= start &&
            saved.old_frontier <= saved.original.chunk_index_offset &&
            saved.new_frontier <= saved.target.chunk_index_offset && saved.new_frontier >= saved.old_frontier &&
            (!saved.pending || (saved.redo_chunks && saved.redo_bytes &&
                saved.redo_bytes <= saved.target.chunk_index_offset - saved.new_frontier)),
            "inconsistent growth checkpoint");
        identity_ = {saved.original,
            std::vector<uint8_t>(saved.memo.begin(), saved.memo.begin() + saved.original.memo_length),
            saved.original_bytes, true, saved.remaining ? saved.original.group_size : saved.target.group_size,
            saved.target.group_size, bytes};
        return;
    }
    if (bytes == fresh_header_bytes_)
    {
        require(initial.has_value(), "empty target needs its group identity");
        identity_ = *initial;
        valid_header(identity_.header);
        require(identity_.header.group_size == 0 && identity_.memo.size() <= 255 &&
            identity_.header.memo_length == identity_.memo.size(), "invalid new group identity");
        identity_.header.version = PlotGroupFile::FORMAT_VERSION;
        identity_.header.chunk_index_offset = sizeof(Header) + identity_.memo.size();
        identity_.bytes = 0;
        identity_.old_members = identity_.target_members = 0;
        old_sizes_.assign(size_t(PlotGroupFile::getChunkCountForK(identity_.header.k)), 0);
        return;
    }
    require(bytes >= sizeof(Header), "truncated group header");
    Header header{};
    read_at(0, {reinterpret_cast<uint8_t*>(&header), sizeof(header)});
    valid_header(header);
    require(header.version == PlotGroupFile::FORMAT_VERSION || header.version == finalizing_version ||
            (allow_resume && header.version == construction_version && !header.group_size),
            "unrecognized or damaged construction header; valid checkpoint required");
    require((header.group_size || header.version == construction_version) && bytes >= sizeof(Header) + header.memo_length,
            "invalid group membership or memo");
    std::vector<uint8_t> memo(header.memo_length);
    read_at(sizeof(Header), memo);
    if (header.version == construction_version && !header.group_size)
    {
        require(header.chunk_index_offset == sizeof(Header) + memo.size(), "invalid initial construction marker");
        header.version = PlotGroupFile::FORMAT_VERSION;
        identity_ = {header, std::move(memo), 0, true, 0, 0, bytes};
        initialization_orphan_ = true;
        old_sizes_.assign(size_t(PlotGroupFile::getChunkCountForK(header.k)), 0);
        return;
    }
    if (header.version == finalizing_version)
    {
        require(allow_resume, "payload-complete construction is not farmable; use --resume");
        header.version = PlotGroupFile::FORMAT_VERSION;
        identity_ = {header, std::move(memo), bytes, true, header.group_size, header.group_size, bytes};
        finalizing_ = true;
        return;
    }
    uint64_t const canonical_bytes = grow_add(header.chunk_index_offset, load_index(header, bytes, old_sizes_));
    require(canonical_bytes == bytes || allow_resume,
            "group has trailing bytes; --resume may discard an interrupted initialization tail");
    if (canonical_bytes != bytes)
    {
        // No target byte was overwritten before a valid checkpoint existed.
        // Verify the full original index above before removing an orphan tail.
        initialization_orphan_ = true;
    }
    identity_ = {header, std::move(memo), canonical_bytes, initialization_orphan_,
        header.group_size, header.group_size, initialization_orphan_ ? bytes : 0};
}

inline void Engine::confirm_identity()
{
    check_path();
    require(identity_.bytes <= config_.capacity_bytes &&
        (!identity_.pending || identity_.pending_peak_bytes <= config_.capacity_bytes),
        "existing construction exceeds supplied capacity");
    confirmed_ = true;
}

inline void Engine::prepare_members(Members members, uint16_t first)
{
    CodecScheduler::Lease compute(config_.cpu_scheduler.get(), 1, [&] { config_.check_running(); });
    require(!members.empty() && members.size() <= size_t(UINT16_MAX - first), "invalid incoming membership");
    uint8_t const k = identity_.header.k;
    uint64_t const end = 1ull << (k * 2);
    uint64_t const range = 1ull << (k + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
    size_t const chunks = size_t(PlotGroupFile::getChunkCountForK(k));
    bool immutable = true;
    for (size_t i = 0; i < members.size(); ++i) immutable = immutable && members[i].compact();
    if (!immutable || digest_count_ != members.size())
    {
        digest_ids_.reset();
        digest_count_ = 0;
    }
    // Release obsolete allocations before narrowing admission. Compact members
    // lend their own immutable boundary arrays; raw members retain the existing
    // sorted sweep and count-dependent wide-index fallback.
    if (member_boundaries_.size() != members.size())
        std::vector<FragmentBoundaries>().swap(member_boundaries_);
    for (size_t i = 0; i < member_boundaries_.size(); ++i)
    {
        auto const view = members[i];
        if (view.compact() || member_boundaries_[i].storage_bytes() >
                FragmentBoundaries::allocation_bytes(chunks, view.size()))
            member_boundaries_[i].clear();
    }
    require(memory_bytes(members) <= config_.memory_limit_bytes,
            "batch descriptors exceed the memory budget");
    if (member_boundaries_.empty()) member_boundaries_.resize(members.size());
    for (size_t member = 0; member < members.size(); ++member)
    {
        config_.check_running();
        auto const view = members[member];
        if (view.compact())
        {
            require(view.k() == k && !view.empty(), "invalid packed incoming member");
            member_boundaries_[member] = {};
            continue;
        }
        auto const fragments = view.raw();
        require(!fragments.empty() && fragments.back() < end,
                "empty, unsorted or out-of-range incoming member");
        auto& boundaries = member_boundaries_[member];
        boundaries.reset(chunks, fragments.size());
        boundaries.set(0, 0);
        size_t chunk = 0;
        uint64_t chunk_end = range;
        for (size_t i = 0; i < fragments.size(); ++i)
        {
            if (i % digest_words == 0) config_.check_running();
            require(fragments[i] < end && (!i || fragments[i] >= fragments[i - 1]),
                    "empty, unsorted or out-of-range incoming member");
            while (fragments[i] >= chunk_end)
            {
                boundaries.set(++chunk, i);
                chunk_end += range;
            }
        }
        for (size_t i = chunk + 1; i <= chunks; ++i) boundaries.set(i, fragments.size());
    }
}
inline std::array<uint8_t, 32> Engine::digest_members(Members members, MemberBatchHash const* hash) const
{
    ConstructionTiming timing;
    auto timed = [&](auto const& value)
    {
        timing.finish("append_hash", identity_.header.group_id, identity_.header.meta_group, path_,
            identity_.old_members, members.size());
        return value;
    };
    CodecScheduler::Lease compute(config_.cpu_scheduler.get(), 1, [&] { config_.check_running(); });
    bool same = digest_count_ != 0 && digest_count_ == members.size();
    for (size_t i = 0; same && i < members.size(); ++i)
        same = members[i].compact() && members[i].immutable_id() == digest_ids_[i];
    if (same) return timed(digest_);
    auto remember = [&](std::array<uint8_t, 32> const& digest)
    {
        bool immutable = !members.empty();
        for (size_t i = 0; i < members.size(); ++i)
            immutable = immutable && members[i].compact() && members[i].immutable_id();
        if (immutable)
        {
            if (digest_count_ != members.size())
            {
                digest_ids_.reset();
                digest_count_ = 0;
                digest_ids_.reset(new uint64_t[members.size()]);
            }
            for (size_t i = 0; i < members.size(); ++i) digest_ids_[i] = members[i].immutable_id();
            digest_ = digest;
            digest_count_ = members.size();
        }
        else
        {
            digest_ids_.reset();
            digest_count_ = 0;
        }
        return digest;
    };
    return timed(remember(members_digest(identity_.header.k, members, hash, [&] { config_.check_running(); })));
}

inline std::span<EncodedBlock const> Engine::encode_window(uint64_t first, uint64_t count, uint64_t source_begin,
    std::span<uint64_t const> source_sizes, Members members,
    std::vector<ChunkInput>& tasks, std::vector<FragmentRegion>& regions,
    std::span<uint64_t> sizes, bool size_only, bool reverse)
{
    uint64_t total = 0;
    for (auto size : source_sizes) total = grow_add(total, size);
    auto const limit = task_limit(members.size());
    require(count <= limit && count == sizes.size() && total <= config_.window_bytes,
            "group source window exceeds budget");
    auto const source = source_window(source_begin, total, reverse);
    tasks.clear();
    regions.clear();
    // The sizing pass reuses these vectors. A writer-owned window is
    // encoded only once and needs exactly the selected number of tasks.
    auto const reserve = size_only ? limit : size_t(count);
    tasks.reserve(reserve);
    regions.reserve(reserve * members.size());
    uint64_t source_offset = 0;
    for (uint64_t i = 0; i < count; ++i)
    {
        uint64_t const chunk = first + i;
        auto const region_start = regions.size();
        for (size_t member = 0; member < members.size(); ++member)
        {
            auto const view = members[member];
            auto const& boundaries = member_boundaries_[member];
            regions.push_back(view.compact() ? view.region(chunk) : view.region(chunk,
                boundaries[size_t(chunk)], boundaries[size_t(chunk + 1)] - boundaries[size_t(chunk)]));
        }
        auto const size = source_sizes.empty() ? 0 : source_sizes[size_t(i)];
        tasks.push_back({chunk, std::span<uint8_t const>(source).subspan(size_t(source_offset), size_t(size)),
            identity_.old_members, std::span<FragmentRegion const>(regions).subspan(region_start, members.size())});
        source_offset += size;
    }
    if (!encoder_) encoder_ = std::make_unique<ParallelEncoder>(identity_.header.k, active_workers_, config_.codec_bytes, config_.cpu_scheduler);
    auto const begin = std::chrono::steady_clock::now();
    if (size_only)
    {
        encoder_->measure(tasks, sizes);
        stats_.codec_ns += elapsed_ns(begin);
        stats_.sized_chunks += count;
        return {};
    }
    auto const result = encoder_->encode(tasks, sizes, overlap_);
    stats_.codec_ns += elapsed_ns(begin);
    stats_.encode_chunks += count;
    return result;
}

inline void Engine::reset_encoding()
{
    planned_window_.reset(); encoder_.reset();
    source_size_ = 0;
    overlap_ = config_.io_overlap && config_.codec_bytes / 2 >= ChunkCodec::estimate_base();
    active_workers_ = unsigned(std::min<uint64_t>(config_.workers,
        window_codec_bytes() / ChunkCodec::estimate_base()));
    require(active_workers_, "codec budget cannot hold one worker");
}

inline void Engine::retain_planned_window(uint64_t first, uint64_t source_begin,
    std::span<EncodedBlock const> blocks, std::span<uint64_t const> sizes, std::array<uint8_t, 32> const& digest)
{
    planned_window_ = std::make_unique<Window>();
    planned_window_->first = first; planned_window_->count = sizes.size(); planned_window_->source_begin = source_begin;
    planned_window_->blocks.assign(blocks.begin(), blocks.end());
    planned_window_->sizes.assign(sizes.begin(), sizes.end());
    planned_digest_ = digest;
}

inline void Engine::prepare_encoding(uint64_t edge, bool reverse, Members members, uint64_t stop)
{
    // Admission may reduce workers or disable overlap. Discover that decision
    // before borrowing any encoder output, then keep it fixed during I/O.
    reset_encoding();
    if (reverse)
        while (edge) edge -= window_count(edge, true, members);
    else
        while (edge < std::min<uint64_t>(old_sizes_.size(), stop))
            edge += window_count(edge, false, members, stop);
}

inline void Engine::admit_chunk(uint64_t work)
{
    uint64_t budget = window_codec_bytes();
    if (overlap_ && work > budget && work <= config_.codec_bytes)
    {
        // Preserve admission for a chunk that fits the aggregate budget but
        // cannot coexist with a borrowed previous output.
        overlap_ = false;
        budget = config_.codec_bytes;
        encoder_.reset();
    }
    if (work > budget / active_workers_)
    {
        require(work <= budget, "one group chunk exceeds the codec window budget");
        active_workers_ = unsigned(budget / work);
        encoder_.reset();
    }
}

inline uint64_t Engine::window_count(uint64_t edge, bool reverse, Members members, uint64_t stop)
{
    config_.check_running();
    uint64_t const chunks = old_sizes_.size();
    uint64_t const limit = std::min<uint64_t>(task_limit(members.size()),
        reverse ? edge : std::min(chunks, stop) - edge);
    uint64_t const baseline = ChunkCodec::estimate_base();
    std::vector<uint64_t> costs;
    costs.reserve(size_t(limit));
    uint64_t source_bytes = 0, variable = 0, largest = 0;
    while (costs.size() < limit)
    {
        uint64_t const chunk = reverse ? edge - costs.size() - 1 : edge + costs.size();
        uint64_t incoming = 0;
        for (size_t member = 0; member < members.size(); ++member)
        {
            auto const view = members[member];
            auto const& boundaries = member_boundaries_[member];
            incoming = grow_add(incoming, view.compact()
                ? view.boundary(size_t(chunk + 1)) - view.boundary(size_t(chunk))
                : boundaries[size_t(chunk + 1)] - boundaries[size_t(chunk)]);
        }
        uint64_t const work = ChunkCodec::estimate_work(identity_.header.k, old_sizes_[size_t(chunk)], incoming);
        admit_chunk(work);
        if (costs.empty() && old_sizes_[size_t(chunk)] > config_.window_bytes) throw WindowBudgetError();
        uint64_t const available = window_codec_bytes() - uint64_t(active_workers_) * baseline;
        if (old_sizes_[size_t(chunk)] > config_.window_bytes - source_bytes ||
            work - baseline > available - variable) break;
        source_bytes += old_sizes_[size_t(chunk)];
        variable += work - baseline;
        largest = std::max(largest, work - baseline);
        costs.push_back(work - baseline);
    }
    require(!costs.empty(), "codec/window budget cannot admit a group chunk");
    if (reverse) std::reverse(costs.begin(), costs.end());
    size_t count = costs.size();
    // ParallelEncoder splits consecutive chunks evenly. If only the final
    // partial round overflows a lane, keep the complete rounds that fit
    // even at the largest cost, instead of discarding half the window.
    auto const lane_budget = window_codec_bytes() / active_workers_;
    auto const guaranteed = ((lane_budget - baseline) / largest) * active_workers_;
    while (true)
    {
        if (count <= guaranteed) return count;
        size_t const workers = std::min<size_t>(active_workers_, count);
        size_t const per_worker = count / workers + (count % workers != 0);
        bool fits = true;
        for (size_t begin = 0; begin < count; begin += per_worker)
        {
            uint64_t estimate = baseline;
            for (size_t i = begin; i < std::min(count, begin + per_worker); ++i)
                estimate += costs[(reverse ? costs.size() - count : 0) + i];
            fits = fits && estimate <= lane_budget;
        }
        if (fits) return count;
        count = std::max<size_t>(size_t(guaranteed), count / 2);
    }
}

inline Plan Engine::plan(Members members, MemberBatchHash const* hash)
{
    config_.check_running();
    PhaseTimer timing(stats_, WorkPhase::plan, config_.progress);
    require(confirmed_, "caller must confirm requested identity and budgets before planning");
    require(!identity_.pending, "pending construction requires resume with its saved batch");
    prepare_members(members, identity_.old_members);
    check_path();
    require(file_bytes() == std::max(identity_.bytes, fresh_header_bytes_), "growth target size changed");
    reset_encoding();
    Plan result;
    result.new_members = uint16_t(identity_.old_members + members.size());
    result.header = identity_.header;
    result.header.group_size = result.new_members;
    result.members_digest = digest_members(members, hash);
    uint64_t const chunks = old_sizes_.size();
    result.sizes.resize(size_t(chunks));
    std::vector<ChunkInput> tasks;
    std::vector<FragmentRegion> regions;
    uint64_t old_offset = sizeof(Header) + identity_.memo.size(), new_offset = old_offset;
    for (uint64_t first = 0; first < chunks;)
    {
        config_.check_running();
        uint64_t const count = window_count(first, false, members);
        bool const last = first + count == chunks;
        auto const blocks = encode_window(first, count, old_offset,
            std::span<uint64_t const>(old_sizes_).subspan(size_t(first), size_t(count)), members,
            tasks, regions, std::span(result.sizes).subspan(size_t(first), size_t(count)), !last);
        if (last)
            retain_planned_window(first, old_offset, blocks,
                std::span(result.sizes).subspan(size_t(first), size_t(count)), result.members_digest);
        for (uint64_t i = first; i < first + count; ++i)
        {
            auto const size = result.sizes[size_t(i)];
            if (size > config_.window_bytes) throw WindowBudgetError();
            result.largest_chunk_bytes = std::max(result.largest_chunk_bytes, size);
            old_offset = grow_add(old_offset, old_sizes_[size_t(i)]);
            new_offset = grow_add(new_offset, size);
            require(new_offset >= old_offset, "unsafe backward rewrite: a new prefix is shorter");
        }
        first += count;
    }
    require(old_offset == identity_.header.chunk_index_offset, "old payload bounds changed");
    result.header.chunk_index_offset = new_offset;
    result.final_bytes = grow_add(new_offset, ChunkIndexSize(result.new_members).bytes(result.sizes));
    uint64_t const needed = std::max(grow_add(new_offset, result.largest_chunk_bytes), identity_.bytes);
    uint64_t const journal_end = recovery_storage_bytes(needed, record_alignment_, record_bytes);
    result.peak_file_bytes = std::max(result.final_bytes, journal_end);
    result.minimum_peak_file_bytes = result.peak_file_bytes;
    result.workspace_bytes = result.peak_file_bytes - result.final_bytes;
    result.accepted = result.peak_file_bytes <= config_.capacity_bytes;
    if (!result.accepted) result.reason = result.final_bytes > config_.capacity_bytes ?
        "final output exceeds capacity" : "same-file recovery workspace exceeds capacity";
    // The exact minimum above decides admission. When spare space permits,
    // bound the redo workspace by one I/O window so overlapping transactions
    // can commit many chunks with the same durability barriers.
    uint64_t const journal_padding = grow_add(grow_add(record_alignment_, record_alignment_), record_bytes);
    // A fresh target has no old payload. Its redo window can never hold more
    // than the entire new payload, even when sizing fell back to the exact plan.
    uint64_t const redo_window = identity_.old_members ? config_.window_bytes : std::min(config_.window_bytes, new_offset);
    if (result.accepted && journal_padding <= uint64_t(INT64_MAX) - new_offset &&
        redo_window <= uint64_t(INT64_MAX) - new_offset - journal_padding)
    {
        uint64_t const wanted = std::max(grow_add(new_offset, redo_window), identity_.bytes);
        uint64_t const peak = std::max(result.final_bytes, recovery_storage_bytes(wanted, record_alignment_, record_bytes));
        if (peak <= config_.capacity_bytes && peak > result.peak_file_bytes)
        {
            file_io::Space space{};
            require(file_io::space_fd(fd_, &space) == 0 && space.f_frsize,
                    "cannot inspect optional redo allocation headroom");
            uint64_t needed = peak - identity_.bytes;
            if (cow_filesystem_)
            {
                if (redo_window > (uint64_t(INT64_MAX) - needed) / 2) return result;
                needed += redo_window * 2;
            }
            uint64_t const blocks = needed / space.f_frsize + (needed % space.f_frsize != 0);
            if (blocks <= space.f_bavail)
            {
                result.peak_file_bytes = peak;
                result.workspace_bytes = peak - result.final_bytes;
            }
        }
    }
    return result;
}

inline std::optional<Plan> Engine::plan_fresh(Members members, MemberBatchHash const* hash, uint64_t* rejected_minimum)
{
    if (rejected_minimum) *rejected_minimum = 0;
    config_.check_running();
    require(confirmed_, "caller must confirm requested identity and budgets before planning");
    if (identity_.pending || identity_.old_members) return std::nullopt;
    PhaseTimer timing(stats_, WorkPhase::plan, config_.progress);
    prepare_members(members, 0);
    check_path();
    require(file_bytes() == fresh_header_bytes_ && identity_.bytes == 0, "fresh growth target size changed");
    reset_encoding();
    Plan result;
    result.fresh_single_pass = true;
    result.new_members = uint16_t(members.size());
    result.header = identity_.header;
    result.header.group_size = result.new_members;
    result.members_digest = digest_members(members, hash);
    size_t const chunks = old_sizes_.size();
    result.sizes.resize(chunks);
    ConstructionTiming sizing;
    // The encoder is still idle. Use its admitted task space to measure
    // disjoint chunk ranges and keep admission in original chunk order.
    auto* const scheduler = config_.cpu_scheduler.get();
    size_t const lanes = scheduler && scheduler->can_overlap()
        ? std::min<size_t>({active_workers_, scheduler->workers(), chunks, max_tasks}) : 1;
    // Bound cancellation latency to at most max_tasks member regions per lane.
    size_t const window = std::min({chunks, max_tasks, lanes * std::max<size_t>(1, max_tasks / members.size())});
    std::vector<FragmentRegion> regions(lanes * members.size());
    std::vector<uint64_t> work(window);
    uint64_t offset = sizeof(Header) + identity_.memo.size();

    // A capacity probe may have much less than a member left. Raw counts
    // only decide whether to inspect the deltas. Reject only on a proven
    // lower bound after removing duplicates, just like a streamed contribution.
    // A fresh checkpoint commits to this width. Prove that the entire size
    // interval fits its index before writing it. Larger groups may need a
    // lower bound even with abundant disk space.
    ChunkIndexSize const index(result.new_members);
    uint64_t minimum = offset;
    std::vector<uint64_t> lower;
    if (!index.can_encode(1)) lower.resize(window);
    else if (rejected_minimum)
    {
        uint64_t fragments = 0;
        for (size_t i = 0; i < members.size(); ++i) fragments = grow_add(fragments, members[i].size());
        unsigned const bits = identity_.header.k - 7 + ChunkCodec::symbol_bit_range().first;
        if (fragments / 8 > config_.capacity_bytes / bits) lower.resize(window);
    }
    for (size_t first = 0; first < chunks; first += window)
    {
        config_.check_running();
        size_t const count = std::min<size_t>(window, chunks - first);
        auto measure = [&](size_t task, size_t begin, size_t end)
        {
            auto range = std::span(regions).subspan(task * members.size(), members.size());
#ifdef XCHPLOT2_CUDA_AJ
            // Avoid sharing cache lines between adjacent workers' descriptor rows.
            alignas(64) std::array<FragmentRegion, 10> local_row;
            if (identity_.header.k == 28 && members.size() == local_row.size())
                range = std::span<FragmentRegion>(local_row);
#endif
            for (size_t i = begin; i < end; ++i)
            {
                size_t const chunk = first + i;
                uint64_t incoming = 0;
                for (size_t member = 0; member < members.size(); ++member)
                {
                    auto const view = members[member];
                    auto const& boundaries = member_boundaries_[member];
                    range[member] = view.compact() ? view.region(chunk) : view.region(chunk,
                        boundaries[chunk], boundaries[chunk + 1] - boundaries[chunk]);
                    incoming = grow_add(incoming, range[member].size());
                }
                work[i] = ChunkCodec::estimate_work(identity_.header.k, 0, incoming);
                if (lower.empty()) result.sizes[chunk] = ChunkCodec::fresh_bound(identity_.header.k, chunk, range);
                else
                {
                    auto const summary = ChunkCodec::fresh_summary(identity_.header.k, chunk, range);
                    auto const bounds = ChunkCodec::size_bounds(summary);
                    lower[i] = bounds.first;
                    result.sizes[chunk] = bounds.second;
                }
            }
        };
        if (lanes == 1)
        {
            CodecScheduler::Lease compute(scheduler, 1, [&] { config_.check_running(); });
            measure(0, 0, count);
        }
        else scheduler->run_ranges(count, count / lanes + (count % lanes != 0), measure);
        for (size_t i = 0; i < count; ++i)
        {
            admit_chunk(work[i]);
            result.largest_fresh_work = std::max(result.largest_fresh_work, work[i]);
            if (!lower.empty()) minimum = grow_add(minimum, lower[i]);
            uint64_t const bound = result.sizes[first + i];
            if (bound > config_.window_bytes || !index.can_encode(bound) ||
                (!lower.empty() && !index.can_encode(lower[i]))) return std::nullopt;
            result.largest_chunk_bytes = std::max(result.largest_chunk_bytes, bound);
            offset = grow_add(offset, bound);
        }
        if (rejected_minimum && !lower.empty() && minimum > config_.capacity_bytes)
        {
            *rejected_minimum = minimum;
            return std::nullopt;
        }
    }
    sizing.finish("fresh_bound", identity_.header.group_id, identity_.header.meta_group, path_, 0, members.size());
    if (!admit_fresh_space(result, offset)) return std::nullopt;
    return result;
}

inline uint64_t Engine::recovery_storage_bytes(uint64_t payload, uint64_t alignment, uint64_t last_record)
{
    auto const rem = payload % alignment;
    auto const aligned = grow_add(payload, rem ? alignment - rem : 0);
    return grow_add(grow_add(aligned, alignment), last_record);
}

inline uint64_t Engine::fresh_storage_bytes(uint64_t final_bytes, bool allocated) const
{
    return recovery_storage_bytes(final_bytes, record_alignment_, allocated ? record_alignment_ : record_bytes);
}

inline uint64_t Engine::checkpoint_storage_bound(uint64_t bytes, uint64_t window, uint64_t alignment)
{
    // One redo window and two aligned records can coexist with the payload.
    alignment = std::max<uint64_t>(record_bytes, alignment);
    return recovery_storage_bytes(grow_add(bytes, std::min(bytes, window)), alignment, alignment);
}

inline uint64_t Engine::single_member_workspace_bytes(uint64_t final_bound, uint64_t alignment)
{
    alignment = std::max<uint64_t>(record_bytes, alignment);
    auto const file = checkpoint_storage_bound(final_bound, final_bound, alignment);
    // preallocate() on a filesystem with unknown extent sharing allows for
    // two overwrite windows and two record blocks in addition to the file.
    auto const cow = grow_add(grow_add(file, file), grow_add(alignment, alignment));
    return grow_add(file - final_bound, cow);
}

inline bool Engine::admit_fresh_space(Plan& result, uint64_t offset, FreshSpaceLimit* limit)
{
    auto decline = [&](char const* reason, uint64_t required, uint64_t available)
    {
        if (limit) *limit = {reason, required, available};
        return false;
    };
    uint64_t const chunks = old_sizes_.size();
    result.header.chunk_index_offset = offset;
    // Every canonical size code is at most a machine word (check_gsz_size).
    result.final_bytes = grow_add(offset, chunks * sizeof(uint64_t));
    result.peak_file_bytes = fresh_storage_bytes(result.final_bytes);
    result.minimum_peak_file_bytes = result.peak_file_bytes;
    result.workspace_bytes = result.peak_file_bytes - result.final_bytes;
    if (result.peak_file_bytes > config_.capacity_bytes)
        return decline("file_capacity", result.peak_file_bytes, config_.capacity_bytes);
    file_io::Space space{};
    uint64_t reserved = 0;
#ifdef XCHPLOT2_CUDA_AJ
    reserved = held_space();
#endif
    require(file_io::space_fd(fd_, &space) == 0 && space.f_frsize, "cannot inspect fresh allocation headroom");
    uint64_t const reserve = cow_filesystem_ ? 2 * record_alignment_ : 0;
    uint64_t const available = std::min<uint64_t>(space.f_bavail, UINT64_MAX / space.f_frsize) * space.f_frsize;
    if (cow_filesystem_ && config_.automatic_checkpoints)
    {
        auto const reserved_peak = grow_add(result.peak_file_bytes, reserve);
        if (available <= reserved_peak) return decline("checkpoint_reserve", reserved_peak, available);
        config_.checkpoint_bytes = std::min(config_.checkpoint_bytes, available - reserved_peak);
    }
    uint64_t const needed = grow_add(result.peak_file_bytes,
        cow_filesystem_ ? grow_add(config_.checkpoint_bytes, reserve) : 0);
    uint64_t const additional = needed - std::min(needed, reserved);
    uint64_t const blocks = additional / space.f_frsize + (additional % space.f_frsize != 0);
    if (blocks > space.f_bavail) return decline("filesystem_space", additional, available);
    result.accepted = true;
    return true;
}

inline uint64_t Engine::preallocate(uint64_t end, uint64_t minimum)
{
    check_path();
    uint64_t const original = file_bytes();
    require(minimum >= original && end >= minimum && end <= config_.capacity_bytes, "construction exceeds capacity");
#ifdef __linux__
    uint64_t const shared = possible_shared_prefix(fd_, original,
        "shared/reflinked target extents require explicit unsharing before growth", "cannot inspect existing file sharing before growth");
    if (shared)
    {
        cow_filesystem_ = true; end = minimum;
        file_io::Space space{};
        require(!file_io::space_fd(fd_, &space) && space.f_frsize, "cannot inspect copy-on-write working space");
        uint64_t const window = std::min(config_.window_bytes, end);
        uint64_t const needed = grow_add(grow_add(end - original, shared),
            grow_add(grow_add(window, window), grow_add(record_alignment_, record_alignment_)));
        require(needed / space.f_frsize + (needed % space.f_frsize != 0) <= space.f_bavail,
            "filesystem cannot report extent sharing. Free space for a copy of the existing group and its recovery workspace");
    }
#endif
#if defined(__linux__) || defined(_WIN32)
    if (end)
    {
        int status;
        uint64_t begin = 0;
#ifdef XCHPLOT2_CUDA_AJ
        begin = std::min(end, held_space());
        warm_bytes_ = 0;
        if (begin && ConstructionTiming::enabled())
            std::fprintf(stderr, "[grow-compact-reserved] prefix=%llu tail=%llu\n",
                         static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin));
#endif
        do { status = begin == end ? 0 :
            file_io::allocate_file(fd_, file_io::keep_size, file_io::Offset(begin), file_io::Offset(end - begin)); }
        while (status && errno == EINTR);
        if (status && pos2gpu::unsupported_reservation(errno))
        {
            // Fresh targets have a durable bootstrap. Existing groups can
            // recover an unfinished extension from their untouched ordinary index.
            end = minimum;
            try
            {
                require(pos2gpu::reserve_private_file(fd_, end, [&](uint64_t offset, auto data, size_t bytes) {
                    config_.check_running();
                    write_at(offset, {data, bytes});
                }), "cannot confirm physical workspace for incremental growth. Select a destination that supports reserving disk blocks");
            }
            catch (...)
            {
                if (file_bytes() > original)
                {
                    require(!file_io::resize_file(fd_, file_io::Offset(original)),
                        "could not trim the incomplete allocation. Retain the group and resume it on this filesystem");
                    sync();
                }
                throw;
            }
            status = 0;
        }
        if (status && errno == ENOSPC && minimum < end)
        {
            // An opportunistic larger journal must not reject an exact fit.
            // Discard only new allocations beyond the unchanged logical EOF,
            // then physically reserve the already-admitted minimum instead.
            do { status = file_io::allocate_file(fd_, file_io::punch_hole | file_io::keep_size,
                                      file_io::Offset(original), file_io::Offset(end - original)); }
            while (status && errno == EINTR);
            if (status && pos2gpu::unsupported_reservation(errno))
            {
                // A true shrink releases speculative extents past EOF on
                // filesystems without hole punching. Only the recoverable
                // tail changes, even if the process stops between these calls.
                status = file_io::resize_file(fd_, file_io::Offset(original + 1));
                if (!status) status = file_io::resize_file(fd_, file_io::Offset(original));
            }
            require(status == 0, "cannot release the optional redo allocation. Free disk space or retry with a smaller --checkpoint-bytes value");
            end = minimum;
            do { status = file_io::allocate_file(fd_, file_io::keep_size, 0, file_io::Offset(end)); }
            while (status && errno == EINTR);
        }
        if (status) reservation_failed(path_, end, errno);
        sync();
    }
#else
    (void)end;
    throw std::runtime_error("same-file growth requires supported native physical allocation");
#endif
    grow_failpoint("allocated");
    return end;
}

inline uint64_t Engine::record_offset(uint64_t storage_bytes, unsigned slot) const
{
    require(slot < 2 && storage_bytes >= grow_add(record_alignment_, record_bytes),
            "invalid recovery record placement");
    uint64_t const last = (storage_bytes - record_bytes) / record_alignment_ * record_alignment_;
    require(last >= record_alignment_, "recovery records overlap file header");
    return slot ? last : last - record_alignment_;
}

inline void Engine::checkpoint(Record& record)
{
    require(record.sequence < UINT64_MAX, "growth checkpoint sequence overflow");
    check_path();
    ++record.sequence;
    std::array<uint8_t, record_bytes> packed{};
    std::memcpy(packed.data(), &record, sizeof(record));
    if (record.format == 2)
    {
        auto const compatibility = checkpoint_compatibility();
        std::memcpy(packed.data() + sizeof(record), &compatibility, sizeof(compatibility));
    }
    auto const checksum = grow_digest(std::span(packed).first(record_bytes - 32));
    std::copy(checksum.begin(), checksum.end(), packed.end() - 32);
    uint64_t const offset = record_offset(record.storage_bytes, unsigned(record.sequence % 2));
    // Exercise a torn checkpoint while leaving the other generation intact.
    write_recoverable_window("checkpoint-partial", record_bytes, [&](size_t begin, size_t count)
    { write_at(offset + begin, std::span(packed).subspan(begin, count)); });
    sync();
    ++stats_.checkpoints;
}

inline Result Engine::apply(Plan& plan, Members members)
{
    require(confirmed_, "caller must confirm requested identity and budgets before mutation");
    require(!identity_.pending && plan.accepted && plan.peak_file_bytes <= config_.capacity_bytes,
            "growth plan is not accepted");
    prepare_members(members, identity_.old_members);
    require(plan.new_members == identity_.old_members + members.size() &&
        plan.members_digest == digest_members(members) && plan.sizes.size() == old_sizes_.size(),
        "incoming members changed after sizing");
    // A caller may have changed the worker budget since sizing.
    if (plan.fresh_single_pass) prepare_encoding(0, false, members);
    return apply_prepared(plan, members);
}

inline AppendResult Engine::append(Members members, MemberBatchHash const* hash, bool reject_window)
{
    std::optional<Plan> plan;
    try
    {
        uint64_t minimum = 0;
        plan = plan_fresh(members, hash, &minimum);
        if (minimum) return {false, false, minimum, minimum, "final output exceeds capacity", {}};
        if (!plan) plan = this->plan(members, hash);
    }
    catch (UnencodableChunkSize const& error)
    {
        // Only sizing can reject a candidate. Once apply starts, every
        // failure must go through normal transaction recovery.
        return AppendResult::index_limit(error.members);
    }
    catch (WindowBudgetError const& error)
    {
        // Sizing has not created a durable transaction. Exceptions during
        // apply retain their ordinary pending-work recovery behavior.
        if (!reject_window) throw;
        return {false, false, 0, 0, error.what(), {}};
    }
    AppendResult result{plan->accepted, plan->fresh_single_pass,
        plan->final_bytes, plan->peak_file_bytes, plan->reason, {}};
    // plan_fresh already admitted every chunk before any encoder output
    // was borrowed. No caller can change the workers or members between
    // phases here. Public apply and resume repeat admission independently.
    if (plan->accepted)
    {
        // Only a local, immutable, compact batch can materialize each
        // worker's input row directly from the admitted members.
        uint64_t work = plan->fresh_single_pass && !config_.remote_encoder ? plan->largest_fresh_work : 0;
        for (size_t i = 0; work && i < members.size(); ++i)
            if (!members[i].compact() || !members[i].immutable_id()) work = 0;
        result.result = apply_prepared(*plan, members, work);
    }
    return result;
}

inline Result Engine::apply_prepared(Plan& plan, Members members, uint64_t compact_work)
{
    config_.check_running();
    PhaseTimer timing(stats_, WorkPhase::encode, config_.progress);
    initialize_prepared(plan);
    if (plan.fresh_single_pass) return create(plan, members, *record_, compact_work);
    rewrite(plan, members, *record_);
    return finish(plan);
}

inline void Engine::initialize_prepared(Plan& plan)
{
    auto saved = std::make_unique<Record>();
    std::memcpy(saved->magic.data(), "XCHPLOT2GROWv1\0\0\0", saved->magic.size());
    saved->original = identity_.header;
    saved->target = plan.header;
    saved->original_bytes = identity_.bytes;
    saved->final_bytes = plan.final_bytes;
    saved->storage_bytes = plan.peak_file_bytes;
    saved->record_alignment = record_alignment_;
    saved->redo_offset = plan.header.chunk_index_offset;
    saved->redo_capacity = record_offset(plan.peak_file_bytes, 0) - saved->redo_offset;
    saved->remaining = plan.sizes.size();
    saved->old_frontier = identity_.header.chunk_index_offset;
    saved->new_frontier = plan.header.chunk_index_offset;
    saved->largest_chunk = plan.largest_chunk_bytes;
    saved->fresh = plan.fresh_single_pass;
    if (saved->fresh)
    {
        require(identity_.old_members == 0, "single-pass creation requires an empty source");
        saved->new_frontier = saved->old_frontier;
    }
    std::copy(identity_.memo.begin(), identity_.memo.end(), saved->memo.begin());
    saved->members_digest = plan.members_digest;
    auto const build = std::string_view(GROW_IDENTITY);
    std::copy_n(build.begin(), std::min(build.size(), saved->build.size()), saved->build.begin());
    if (!identity_.old_members)
    {
        // Give interrupted initialization a durable identity before extending
        // the file or creating a journal. There is no old payload to preserve.
        Header marker = identity_.header;
        marker.version = construction_version;
        write_at(0, {reinterpret_cast<uint8_t const*>(&marker), sizeof(marker)});
        write_at(sizeof(Header), identity_.memo);
        sync();
        file_io::sync_directory(file_io::native_path(publication::path(path_)).parent_path(), "construction parent directory", 0);
        grow_failpoint("bootstrap");
    }
    plan.peak_file_bytes = preallocate(plan.peak_file_bytes,
        plan.minimum_peak_file_bytes ? plan.minimum_peak_file_bytes : plan.peak_file_bytes);
    plan.workspace_bytes = plan.peak_file_bytes - plan.final_bytes;
    saved->storage_bytes = plan.peak_file_bytes;
    saved->redo_capacity = record_offset(plan.peak_file_bytes, 0) - saved->redo_offset;
    try
    {
        require(file_io::resize_file(fd_, file_io::Offset(plan.peak_file_bytes)) == 0, "cannot extend allocated construction file");
        checkpoint(*saved);
    }
    catch (...)
    {
        // A normal initialization failure has not changed a single old byte.
        // If killed here, explicit resume verifies the old index and trims tail.
        file_io::resize_file(fd_, file_io::Offset(std::max(identity_.bytes, fresh_header_bytes_)));
        sync();
        throw;
    }
    record_ = std::move(saved);
    identity_.pending = true;
    identity_.target_members = plan.new_members;
    identity_.pending_peak_bytes = plan.peak_file_bytes;
    grow_failpoint("initialized");
    if (identity_.old_members)
    {
        write_at(offsetof(Header, version), std::span<uint8_t const>(&construction_version, 1));
        sync();
    }
    grow_failpoint("marked");
}

inline std::unique_ptr<Engine::Window> Engine::encode_owned(uint64_t first, uint64_t count,
                                                         uint64_t source_begin, Members members, uint64_t compact_work,
                                                         uint64_t lane_extra)
{
    auto window = std::make_unique<Window>();
    window->first = first;
    window->count = count;
    window->source_begin = source_begin;
    window->sizes.resize(size_t(count));
    if (compact_work)
    {
        require(!source_begin && !identity_.old_members && first < old_sizes_.size() &&
            count <= old_sizes_.size() - first && count <= task_limit(members.size()), "invalid compact window bounds");
        window->regions.resize(std::min<size_t>(active_workers_, count) * members.size());
        if (!encoder_) encoder_ = std::make_unique<ParallelEncoder>(identity_.header.k, active_workers_,
            config_.codec_bytes, config_.cpu_scheduler);
        auto const begin = std::chrono::steady_clock::now();
        auto const blocks = encoder_->encode_fresh_compact(first, members, window->sizes, window->regions,
                                                           compact_work, overlap_, lane_extra);
        stats_.codec_ns += elapsed_ns(begin);
        stats_.encode_chunks += count;
        window->blocks.assign(blocks.begin(), blocks.end());
        return window;
    }
    auto const blocks = encode_window(first, count, source_begin,
        std::span<uint64_t const>(old_sizes_).subspan(size_t(first), size_t(count)), members,
        window->tasks, window->regions, window->sizes, false, true);
    window->blocks.assign(blocks.begin(), blocks.end());
    return window;
}

inline void Engine::tune_checkpoint(PackingCheckpointHistory& history, uint64_t bytes, uint64_t elapsed,
                                    uint64_t checkpoint_ns, uint64_t remaining)
{
    if (!config_.automatic_checkpoints || !bytes) return;
    // A deliberate terminal interval can finish a group before its nominal
    // byte threshold. Its entire durable tail is a valid measured interval.
    bool const terminal_trial = !remaining && history.trial_bytes && bytes > history.trial_from;
    history.add({bytes, elapsed, checkpoint_ns, 0, config_.checkpoint_bytes, terminal_trial});
    if (auto best = history.fastest_completed_interval()) fastest_checkpoint_ = best;
    if (!remaining) return;
    uint64_t ceiling = PackingCheckpointHistory::maximum_bytes;
    if (cow_filesystem_)
    {
        file_io::Space space{};
        if (file_io::space_fd(fd_, &space) || !space.f_frsize) return;
        auto const available = std::min<uint64_t>(space.f_bavail, UINT64_MAX / space.f_frsize) * space.f_frsize;
        uint64_t const reserve = 2 * record_alignment_;
        if (available <= reserve) return;
        ceiling = std::min(ceiling, available - reserve);
    }
    config_.checkpoint_bytes = history.select(config_.checkpoint_bytes, ceiling, remaining, true);
}

inline Result Engine::create(Plan& plan, Members members, Record& record, uint64_t compact_work)
{
    ConstructionTiming payload(&stats_);
    uint64_t const chunks = old_sizes_.size();
    ConstructionTiming::Payload writes{chunks - record.remaining, record.remaining, record.new_frontier};
    uint64_t const payload_bound = record.target.chunk_index_offset;
    // Reserve each lane against its worst admitted chunk. Skewed batches
    // still fit. Neither the total codec grant nor the window cap increases.
    uint64_t uniform = 0, lane_extra = 0;
    if (compact_work)
    {
        auto const base = ChunkCodec::estimate_base();
        auto const lane = window_codec_bytes() / active_workers_;
        require(compact_work > base && compact_work <= lane, "invalid compact work bound");
        uint64_t per_lane = (lane - base) / (compact_work - base);
#ifdef XCHPLOT2_CUDA_AJ
        // Only the fresh compact path passes compact_work. Start with empty
        // buffers. Sizing already admitted all immutable rows and captured
        // their maximum unmodified estimate_work(k, 0, incoming).
        if (!encoder_ && identity_.header.k == 28 &&
            PlotGroupFile::PROOFS_PER_CHUNK_BITS == 6 && members.size() == 10 && sizeof(size_t) == 8)
        {
            auto const zero = ChunkCodec::estimate_work(28, 0, 0);
            auto const n = compact_work >= zero ? (compact_work - zero) / 64 : 0;
            // Limit every product below to wide arithmetic on a 32-bit row
            // count. Unusual batches fall back to the general admission.
            if (n >= 10 && n <= UINT32_MAX && ChunkCodec::estimate_work(28, 0, n) == compact_work)
            {
                // A chunk spans ten adjacent 34-bit ranges. Quotients sum
                // to at most floor(total delta / (178 * 2^20)).
                constexpr uint64_t unary = ((10ull << 34) - 1) / (178ull << 20);
                uint64_t const low = (21 * n + unary + 7) / 8;
                uint64_t const ans = POS2_FSE_compressBound(size_t(n));
                if (ans <= n + (n >> 7) + 1024)
                {
                    // High, low and FSE scratch are reused after each chunk.
                    // Only coalesced output grows with the number of chunks.
                    // Capacities grow by at most 1.5x the requested maximum.
                    // Old plus replacement is at most 2.5x. Reserve 3x.
                    // Overlap separately grants the preceding output a half.
                    uint64_t const fixed = 3 * (n + low + ans);
                    uint64_t const each = 3 * (10 + low + ans);
                    uint64_t const trial = (lane - base > fixed) ? (lane - base - fixed) / each : 0;
                    if (trial > per_lane)
                    {
                        per_lane = trial;
                        lane_extra = fixed;
                        compact_work = base + each;
                        if (ConstructionTiming::enabled())
                            std::fprintf(stderr, "[grow-compact-bound] rows=%llu base=%llu lane=%llu chunks_per_lane=%llu\n",
                                static_cast<unsigned long long>(n), static_cast<unsigned long long>(base),
                                static_cast<unsigned long long>(lane), static_cast<unsigned long long>(per_lane));
                    }
                }
            }
        }
#endif
        require(per_lane <= UINT64_MAX / active_workers_, "compact lane count overflow");
        uniform = std::min<uint64_t>(task_limit(members.size()), per_lane * active_workers_);
        require(uniform, "empty compact window");
    }
    auto batch_count = [&](uint64_t first)
    {
        if (!compact_work) return window_count(first, false, members);
        config_.check_running();
        return std::min(uniform, chunks - first);
    };
    std::future<std::unique_ptr<Window>> pending;
    auto worker = overlap_ ? try_window_worker<WindowWorker>(*this, members) : nullptr;
    auto next = record;
    PackingCheckpointHistory checkpoint_history;
    auto interval = std::chrono::steady_clock::now();
    uint64_t buffered = 0, writeback = record.new_frontier;
    bool observed_payload = false, observed_checkpoint = false;
    uint64_t timed_chunks = 0, timed_ns = 0, checkpoint_sync_ns = 0;
    uint64_t checkpoint_write_ns = stats_.write_ns;
    DurableWriteHistory durable_writes;
    long double reported_service = 0;
    auto report_write = [&](long double remaining_ns)
    {
        file_io::Stat file{};
        if (file_io::inspect_fd(fd_, &file) || file.st_blocks < 0 || uint64_t(file.st_blocks) > UINT64_MAX / 512) return;
        fresh_write_(std::max(record.storage_bytes, uint64_t(file.st_blocks) * 512), remaining_ns);
    };
#ifdef _WIN32
    std::unique_ptr<uint8_t[]> output;
#endif
    while (next.remaining)
    {
        config_.check_running();
        uint64_t const first = chunks - next.remaining;
        bool const first_payload = first == writes.first_chunk;
        bool const observe = fresh_write_ && !observed_checkpoint;
        bool const measure = observe && !first_payload;
        auto const window_start = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto window = pending.valid() ? pending.get() :
            encode_owned(first, batch_count(first), 0, members, compact_work, lane_extra);
        uint64_t const count = window->count;
        auto const sizes = std::span(plan.sizes).subspan(size_t(first), size_t(count));
        std::copy(window->sizes.begin(), window->sizes.end(), sizes.begin());
        uint64_t following_count = 0;
        if ((worker || (observe && first_payload)) && first + count < chunks)
        {
            uint64_t const following = first + count;
            following_count = batch_count(following);
            if (worker)
            {
                pending = worker->encode(following, following_count, 0, compact_work, lane_extra);
                ++stats_.overlap_windows;
            }
        }
        uint64_t offset = next.new_frontier;
        for (uint64_t size : sizes)
        {
            require(size <= config_.window_bytes && size <= payload_bound - offset,
                    "fresh encoding exceeded its admitted bound");
            offset += size;
        }
        uint64_t const length = offset - next.new_frontier;
#ifdef _WIN32
        // Windows writes and waits on each span. Gather a fresh codec window
        // into the admitted output buffer for a single write.
        if (window->blocks.size() > 1 && length <= config_.window_bytes)
        {
            if (!output) output.reset(new uint8_t[size_t(config_.window_bytes)]);
            std::span<uint8_t> bytes{output.get(), size_t(length)};
            copy_blocks(bytes, window->blocks);
            window->blocks.resize(1);
            window->blocks.front() = {0, size_t(count), bytes};
        }
#endif
        auto const before_write = stats_.write_ns;
        if (first_payload) writes.first_write = ConstructionTiming::now();
        write_recoverable_window("direct-target-partial", length, [&](uint64_t begin, uint64_t size)
        {
            write_blocks(next.new_frontier + begin, window->blocks, begin, size);
        });
        // A two-window file has no steady window to measure before the last
        // write. Keep its conservative first-write signal. Longer files can
        // wait for one sample after the encoder and pipeline have warmed.
        long double short_write_ns = 0;
        if (observe && first_payload && following_count && following_count == next.remaining - count &&
            length && stats_.write_ns > before_write)
        {
            short_write_ns = static_cast<long double>(stats_.write_ns - before_write) * following_count / count;
            report_write(short_write_ns);
        }
        if (next.remaining == count) writes.last_write = ConstructionTiming::now();
        buffered = grow_add(buffered, offset - next.new_frontier);
        next.new_frontier = offset;
        next.remaining -= count;
        bool const flush = buffered >= config_.checkpoint_bytes || !next.remaining;
        uint64_t window_ns = 0;
        if (flush)
        {
            auto const flushing = std::chrono::steady_clock::now();
            if (measure) window_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(flushing - window_start).count());
            auto const before_sync = stats_.sync_ns;
            sync();
            grow_failpoint("direct-target");
            checkpoint(next);
            if (observe && next.remaining && stats_.sync_ns > before_sync)
            {
                checkpoint_sync_ns = stats_.sync_ns - before_sync;
                if (short_write_ns) report_write(short_write_ns + checkpoint_sync_ns);
            }
            else if (fresh_write_ && observed_checkpoint && next.remaining && durable_writes.add(buffered,
                stats_.write_ns - checkpoint_write_ns, stats_.sync_ns - before_sync, std::chrono::steady_clock::now()) &&
                std::abs(durable_writes.service - reported_service) > reported_service * construction_margin(1))
            {
                // Cached payload windows can finish long before the drive
                // settles. Reprice only completed bulk write/flush intervals.
                auto const bytes_per_chunk = static_cast<long double>(buffered) / (record.remaining - next.remaining);
                auto const payload = static_cast<long double>(timed_ns) * next.remaining / timed_chunks;
                report_write(std::max(payload + (stats_.sync_ns - before_sync),
                    durable_writes.service * bytes_per_chunk * next.remaining));
                reported_service = durable_writes.service;
            }
            checkpoint_write_ns = stats_.write_ns;
            release_clean(record.new_frontier, next.new_frontier);
            auto const cost = elapsed_ns(flushing);
            tune_checkpoint(checkpoint_history, buffered, elapsed_ns(interval), cost, next.remaining ? payload_bound - next.new_frontier : 0);
            interval = std::chrono::steady_clock::now();
            record = next;
            buffered = 0; writeback = next.new_frontier;
            grow_failpoint("direct-committed");
        }
        else if (config_.io_overlap && next.new_frontier - writeback >= config_.window_bytes)
        {
            // Start writing completed pages while the next chunks are encoded.
            // Only the data sync and checkpoint above advance the durable frontier.
            start_fresh_writeback(writeback, next.new_frontier, &writes);
            writeback = next.new_frontier;
        }
        if (measure && next.remaining)
        {
            timed_chunks += count;
            timed_ns += flush ? window_ns : elapsed_ns(window_start);
            if (timed_ns && (!observed_payload || (flush && checkpoint_sync_ns)))
            {
                // Elapsed payload work already includes overlapping encode
                // and I/O waits. Only the final checkpoint is priced separately:
                // it cannot overlap another window and tuning may change the rest.
                report_write(static_cast<long double>(timed_ns) * next.remaining / timed_chunks + checkpoint_sync_ns);
                // A checkpoint can precede the first steady payload window.
                // Its cheap flush cannot stand in for the next durable write.
                observed_checkpoint = observed_payload && checkpoint_sync_ns != 0;
                observed_payload = true;
            }
        }
    }
    writes.end_offset = next.new_frontier;
    payload.finish("fresh_payload", identity_.header.group_id, identity_.header.meta_group, path_, 0, members.size(), &writes);
    return finish_fresh(plan, record);
}

inline Result Engine::finish_fresh(Plan& plan, Record const& record)
{
    plan.header.chunk_index_offset = record.new_frontier;
    plan.final_bytes = grow_add(plan.header.chunk_index_offset, ChunkIndexSize(plan.new_members).bytes(plan.sizes));
    require(plan.final_bytes <= record.final_bytes, "fresh index exceeded its admitted bound");
    plan.workspace_bytes = plan.peak_file_bytes - plan.final_bytes;
    grow_failpoint("payload");
    return finish(plan);
}

// A future stream owns only private RAM. The destination's ordinary writer
// still admits its manifest and uses the same durable stream transaction.
class BufferedFreshInput
{
public:
    BufferedFreshInput(uint8_t k, uint16_t members, uint64_t fragment_bound, uint64_t payload_limit,
        uint64_t window, uint64_t codec_limit, std::shared_ptr<CodecScheduler> scheduler = {})
        : k_(k), members_(members), fragment_bound_(fragment_bound),
          payload_limit_(payload_limit), window_(window), codec_limit_(codec_limit), scheduler_(std::move(scheduler)),
          sizes_(PlotGroupFile::getChunkCountForK(k))
    {
        require(members && fragment_bound && fragment_bound <= UINT64_MAX / members && !sizes_.empty(),
            "invalid buffered fresh shape");
    }
    BufferedFreshInput(BufferedFreshInput const&) = delete;
    BufferedFreshInput& operator=(BufferedFreshInput const&) = delete;

    static uint64_t memory_bytes(uint8_t k, uint64_t payload, uint64_t window, uint64_t codec)
    {
        // Before the manifest, allow one decoder for the largest chunk that
        // can fit the buffer. The decoder is released before writer adoption.
        auto const largest = std::min({payload, window, uint64_t(UINT32_MAX)});
        auto const scratch = std::min(codec, ChunkCodec::estimate_work(k, largest, 0));
        return grow_add(sizeof(BufferedFreshInput) + sizeof(ChunkCodec),
            grow_add(grow_add(payload, scratch), PlotGroupFile::getChunkCountForK(k) * sizeof(uint32_t)));
    }
    uint64_t resident_bytes() const
    {
        require(sealed_, "buffered fresh group has not finished validation");
        return grow_add(sizeof(*this) + sizes_.capacity() * sizeof(uint32_t), capacity_);
    }

    bool begin(uint64_t payload, uint64_t largest, std::array<uint8_t, 32> const& digest)
    {
        require(!data_ && !sealed_ && payload && largest && largest <= payload && payload <=
            sizes_.size() * std::min<uint64_t>(largest, UINT64_MAX / sizes_.size()), "invalid buffered fresh manifest");
        if (payload > std::min<uint64_t>(payload_limit_, SIZE_MAX) || largest > std::min<uint64_t>(window_, UINT32_MAX)) return false;
        auto const scratch = ChunkCodec::estimate_work(k_, largest, 0);
        if (scratch > codec_limit_) return false;
        validator_ = std::make_unique<ChunkCodec>(k_, scratch);
        data_.reset(new uint8_t[size_t(payload)]);
        capacity_ = payload; largest_ = largest; digest_ = digest;
        return true;
    }

    bool append(uint64_t ordinal, std::span<std::span<uint8_t const> const> chunks, uint16_t members,
                std::function<void()> const& wait_check = {}, uint64_t* validation_ns = nullptr)
    {
        require(validator_ && !sealed_ && members == members_ && ordinal == next_ && !chunks.empty() &&
            chunks.size() <= std::min(sizes_.size() - next_, fresh_group_window_chunks), "invalid buffered fresh window");
        std::optional<CodecScheduler::Lease> cpu;
        if (scheduler_)
        {
            cpu.emplace(*scheduler_, std::try_to_lock, wait_check);
            if (!*cpu) return false;
        }
        auto const started = validation_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto const limit = fragment_bound_ * members_;
        for (auto bytes : chunks)
        {
            if (wait_check) wait_check();
            require(bytes.size() > 1 && bytes.size() <= std::min(largest_, capacity_ - used_), "invalid buffered fresh chunk");
            auto* const stored = data_.get() + used_;
            std::copy(bytes.begin(), bytes.end(), stored);
            auto const count = validator_->validate(next_, {stored, bytes.size()}, members);
            require(count <= limit - symbols_, "buffered fresh group exceeds admitted fragment count");
            symbols_ += count;
            largest_validated_ = std::max<uint64_t>(largest_validated_, bytes.size());
            used_ += bytes.size(); sizes_[next_++] = uint32_t(bytes.size());
        }
        if (validation_ns) *validation_ns += elapsed_ns(started);
        return true;
    }

    void seal()
    {
        require(validator_ && next_ == sizes_.size(), "buffered fresh group is incomplete");
        validator_.reset(); scheduler_.reset(); sealed_ = true;
    }

private:
    friend class Engine;
    template <typename Begin, typename Append> void receive(Begin const& begin, Append const& append) const
    {
        if (!begin(used_, largest_validated_, digest_)) return;
        std::array<std::span<uint8_t const>, fresh_group_window_chunks> chunks;
        uint64_t offset = 0;
        for (size_t first = 0; first < sizes_.size();)
        {
            auto const count = std::min(chunks.size(), sizes_.size() - first);
            for (size_t i = 0; i < count; ++i)
            {
                auto const bytes = sizes_[first + i];
                chunks[i] = {data_.get() + offset, bytes}; offset += bytes;
            }
            append(first, std::span(chunks).first(count)); first += count;
        }
    }

    uint8_t k_;
    uint16_t members_;
    uint64_t fragment_bound_, payload_limit_, window_, codec_limit_;
    uint64_t symbols_ = 0;
    std::shared_ptr<CodecScheduler> scheduler_;
    std::vector<uint32_t> sizes_;
    std::unique_ptr<ChunkCodec> validator_;
    std::unique_ptr<uint8_t[]> data_;
    std::array<uint8_t, 32> digest_{};
    uint64_t capacity_ = 0, largest_ = 0, used_ = 0, largest_validated_ = 0;
    size_t next_ = 0;
    bool sealed_ = false;
};

template <typename Receive>
inline std::optional<AppendResult> Engine::append_fresh_stream(uint16_t members, uint64_t fragment_bound, Receive&& receive)
{
    return write_fresh_stream(members, fragment_bound, [&](auto& begin, auto& append) { receive(begin, append); });
}

inline std::optional<AppendResult> Engine::append_buffered_fresh(BufferedFreshInput const& input)
{
    require(input.sealed_ && input.data_ && input.used_ && input.used_ <= input.capacity_,
        "cannot publish an unvalidated fresh input");
    require(input.k_ == identity_.header.k && input.sizes_.size() == old_sizes_.size(),
        "buffered fresh group does not match the writer's shape");
    return write_fresh_stream(input.members_, input.fragment_bound_, input);
}

// Both sources use the ordinary forward checkpoint and canonical member
// digest. Recovery can regenerate the group with any compatible producer.
template <typename Receive>
inline std::optional<AppendResult> Engine::write_fresh_stream(uint16_t members, uint64_t fragment_bound, Receive&& receive)
{
    constexpr bool validated_input = std::is_same_v<std::remove_cvref_t<Receive>, BufferedFreshInput>;
    require(confirmed_ && !identity_.pending && !identity_.old_members && members && fragment_bound,
        "streamed fresh construction requires a confirmed empty group");
    config_.check_running(); check_path();
    Plan plan;
    plan.header = identity_.header; plan.header.group_size = plan.new_members = members;
    plan.fresh_single_pass = true; plan.sizes.resize(old_sizes_.size());
    auto const chunks = plan.sizes.size();
    require(fragment_bound <= (UINT64_MAX - chunks * 1024) / members / sizeof(uint64_t),
        "fresh group fragment bound exceeds byte accounting");
    uint64_t const max_symbols = fragment_bound * members;
    if constexpr (validated_input)
        require(receive.symbols_ <= max_symbols, "fresh group exceeds admitted fragment count");
    auto const start = sizeof(Header) + identity_.memo.size();
    uint64_t ordinal = 0, symbols = 0, offset = start;
    std::vector<uint8_t> output;
    std::unique_ptr<ParallelEncoder> validator;
    std::vector<ChunkInput> tasks;
    std::vector<uint64_t> counts;
    size_t const page = size_t(std::max(1L, file_io::page_size()));
    size_t const write_window = std::max<size_t>(1, config_.window_bytes / page) * page;
    auto const window_limit = std::min<size_t>(write_window, config_.window_bytes);
    PackingCheckpointHistory history;
    std::optional<PhaseTimer> timing;
    std::optional<ConstructionTiming> payload_timing;
    ConstructionTiming::Payload writes{0, chunks, start};
    auto interval = std::chrono::steady_clock::now();
    auto flush = [&]
    {
        if (output.empty()) return;
        if (offset == start) writes.first_write = ConstructionTiming::now();
        write_at(offset, output);
        writes.last_write = ConstructionTiming::now();
        start_fresh_writeback(offset, offset + output.size(), &writes);
        offset += output.size(); output.clear();
    };
    auto begin = [&](uint64_t payload, uint64_t largest, std::array<uint8_t, 32> const& digest)
    {
        config_.check_running();
        require(!record_ && payload && largest && largest <= payload && payload <= chunks * std::min<uint64_t>(largest, UINT64_MAX / chunks),
            "invalid fresh group manifest");
        auto decline = [&](char const* reason, uint64_t required, uint64_t available) noexcept
        {
            if (ConstructionTiming::enabled()) try
            {
                std::osyncstream(std::cerr) << "[grow-construction-timing] phase=fresh_manifest_declined"
                    << " at_ns=" << ConstructionTiming::now() << " group_id=" << group_tools::hex(identity_.header.group_id.span())
                    << " collection=" << unsigned(identity_.header.meta_group) << " k=" << unsigned(plan.header.k)
                    << " members=" << members << " reason=" << reason << " required_bytes=" << required
                    << " allowed_bytes=" << available << " payload_bytes=" << payload << " largest_chunk_bytes=" << largest
                    << " capacity_bytes=" << config_.capacity_bytes << " window_bytes=" << config_.window_bytes
                    << " codec_bytes=" << config_.codec_bytes << '\n';
            }
            catch (...) {} // Timing cannot alter admission.
            return false;
        };
        // The public fragment bound and per-chunk coding overhead cap even a
        // peer's provisional allocation before any destination file is extended.
        if (largest > config_.window_bytes) return decline("chunk_window", largest, config_.window_bytes);
        auto const max_payload = max_symbols * sizeof(uint64_t) + chunks * 1024;
        if (payload > max_payload) return decline("fragment_bound", payload, max_payload);
        FreshSpaceLimit space;
        if (!admit_fresh_space(plan, grow_add(start, payload), &space))
            return decline(space.reason, space.required, space.available);
        plan.members_digest = digest; plan.largest_chunk_bytes = largest;
        if constexpr (!validated_input)
        {
            auto const work = ChunkCodec::estimate_work(plan.header.k, largest, 0);
            if (work > config_.codec_bytes) return decline("codec_budget", work, config_.codec_bytes);
            unsigned const lanes = unsigned(std::min<uint64_t>(config_.workers, config_.codec_bytes / work));
            validator = std::make_unique<ParallelEncoder>(plan.header.k, lanes, config_.codec_bytes, config_.cpu_scheduler);
            tasks.reserve(std::min(chunks, fresh_group_window_chunks));
            counts.reserve(std::min(chunks, fresh_group_window_chunks));
        }
        output.reserve(size_t(config_.window_bytes));
        timing.emplace(stats_, WorkPhase::encode, config_.progress);
        payload_timing.emplace(&stats_);
        initialize_prepared(plan);
        interval = std::chrono::steady_clock::now();
        return true;
    };
    auto window = [&](uint64_t first, std::span<std::span<uint8_t const> const> batch)
    {
        config_.check_running();
        require(record_ && first == ordinal && !batch.empty() && batch.size() <= chunks - ordinal,
            "fresh group chunks must arrive once in order");
        require(batch.size() <= fresh_group_window_chunks, "fresh group receive window exceeds admission");
        if constexpr (!validated_input) { tasks.resize(batch.size()); counts.resize(batch.size()); }
        uint64_t available = plan.header.chunk_index_offset - offset - output.size();
        for (size_t i = 0; i < batch.size(); ++i)
        {
            auto bytes = batch[i];
            require(bytes.size() > 1 && bytes.size() <= plan.largest_chunk_bytes && bytes.size() <= available,
                    "fresh group chunk exceeds manifest");
            available -= bytes.size();
            if constexpr (!validated_input) tasks[i] = {first + i, bytes, members, {}};
        }
        if constexpr (!validated_input)
        {
            auto const validating = std::chrono::steady_clock::now();
            validator->validate(tasks, counts); stats_.decode_ns += elapsed_ns(validating);
        }
        for (size_t i = 0; i < batch.size(); ++i)
        {
            if constexpr (!validated_input)
            {
                symbols = grow_add(symbols, counts[i]);
                require(symbols <= max_symbols, "fresh group exceeds admitted fragment count");
            }
            auto bytes = batch[i]; plan.sizes[ordinal++] = bytes.size();
            while (!bytes.empty())
            {
                auto const room = window_limit - offset % window_limit - output.size();
                auto part = bytes.first(std::min<size_t>(bytes.size(), room));
                output.insert(output.end(), part.begin(), part.end()); bytes = bytes.subspan(part.size());
                if (part.size() == room) flush();
            }
        }
        auto const buffered = offset + output.size() - record_->new_frontier;
        if (buffered >= config_.checkpoint_bytes || ordinal == chunks)
        {
            auto const flushing = std::chrono::steady_clock::now();
            flush(); sync(); grow_failpoint("direct-target");
            auto next = *record_; next.new_frontier = offset; next.remaining = chunks - ordinal;
            // Keep at least the last window replayable until the authenticated
            // task End has confirmed complete delivery.
            if (next.remaining)
            {
                checkpoint(next); release_clean(record_->new_frontier, offset); *record_ = next;
                grow_failpoint("direct-committed");
            }
            auto const cost = elapsed_ns(flushing);
            tune_checkpoint(history, buffered, elapsed_ns(interval), cost, next.remaining ? plan.header.chunk_index_offset - offset : 0);
            interval = std::chrono::steady_clock::now();
        }
    };
    if constexpr (validated_input) receive.receive(begin, window);
    else receive(begin, window);
    if (!record_) return std::nullopt;
    require(ordinal == chunks && output.empty(), "fresh group stream is incomplete");
    auto next = *record_; next.remaining = 0; next.new_frontier = offset;
    checkpoint(next); release_clean(record_->new_frontier, offset); *record_ = next;
    writes.end_offset = offset;
    payload_timing->finish("fresh_stream_payload", identity_.header.group_id, identity_.header.meta_group, path_, 0, members, &writes);
    return AppendResult{true, true, plan.final_bytes, plan.peak_file_bytes, {}, finish_fresh(plan, *record_)};
}

inline void Engine::rewrite(Plan const& plan, Members members, Record& record)
{
    // Sizing already visited every chunk and fixed the worker/overlap grant
    // before retaining its last output. Recovery still performs admission
    // before borrowing the first regenerated window.
    bool const reuse = encoder_ && planned_window_ && planned_digest_ == plan.members_digest &&
        planned_window_->first + planned_window_->count == record.remaining;
    if (!reuse) prepare_encoding(record.remaining, true, members);
    std::future<std::unique_ptr<Window>> pending;
    auto worker = overlap_ ? try_window_worker<WindowWorker>(*this, members) : nullptr;
    std::vector<uint64_t> old_prefix, new_prefix;
    auto const limit = task_limit(members.size());
    old_prefix.reserve(limit + 1);
    new_prefix.reserve(limit + 1);
    auto durable = record;
    uint64_t buffered = 0;
    // Source reads and buffered writes each have one admitted I/O window,
    // even without codec overlap. Output copies release borrowed codec storage.
    std::unique_ptr<uint8_t[]> output;
    uint64_t output_begin = 0, output_bytes = 0;
    auto check_cow_space = [&](uint64_t bytes, bool redo)
    {
        if (!cow_filesystem_) return;
        file_io::Space space{};
        require(file_io::space_fd(fd_, &space) == 0 && space.f_frsize,
                "cannot inspect copy-on-write working space");
        uint64_t const needed = grow_add(redo ? grow_add(bytes, bytes) : bytes,
                                        grow_add(record_alignment_, record_alignment_));
        uint64_t const blocks_needed = needed / space.f_frsize + (needed % space.f_frsize != 0);
        require(space.f_bavail >= blocks_needed,
            "copy-on-write filesystem needs bounded overwrite headroom; free space and --resume this file");
    };
    auto flush_output = [&]
    {
        if (!output_bytes) return;
        check_cow_space(output_bytes, false);
        check_path();
        std::span<uint8_t const> const bytes{output.get() + size_t(config_.window_bytes - output_bytes), size_t(output_bytes)};
        write_recoverable_window("direct-target-partial", bytes.size(), [&](uint64_t begin, uint64_t size)
        {
            write_at(output_begin + begin, bytes.subspan(size_t(begin), size_t(size)));
        });
        output_bytes = 0;
    };
    auto write_direct = [&](uint64_t offset, std::span<EncodedBlock const> blocks, uint64_t length)
    {
        if (length > config_.window_bytes)
        {
            flush_output();
            check_cow_space(length, false);
            check_path();
            write_recoverable_window("direct-target-partial", length, [&](uint64_t begin, uint64_t size)
            {
                write_blocks(offset + begin, blocks, begin, size);
            });
            return;
        }
        if (output_bytes && (length > config_.window_bytes - output_bytes || grow_add(offset, length) != output_begin))
            flush_output();
        if (!output) output.reset(new uint8_t[size_t(config_.window_bytes)]);
        auto* destination = output.get() + size_t(config_.window_bytes - output_bytes - length);
        copy_blocks({destination, size_t(length)}, blocks);
        output_begin = offset; output_bytes += length;
    };
    PackingCheckpointHistory checkpoint_history;
    auto interval = std::chrono::steady_clock::now();
    auto commit_direct = [&]
    {
        if (!buffered) return;
        auto const flushing = std::chrono::steady_clock::now();
        flush_output();
        sync();
        grow_failpoint("direct-target");
        checkpoint(record);
        release_clean(record.old_frontier, durable.old_frontier);
        release_clean(record.new_frontier, durable.new_frontier);
        auto const cost = elapsed_ns(flushing);
        tune_checkpoint(checkpoint_history, buffered, elapsed_ns(interval), cost,
            record.new_frontier - (sizeof(Header) + identity_.memo.size()));
        interval = std::chrono::steady_clock::now();
        durable = record;
        if (consumed_) consumed_(record.remaining);
        buffered = 0;
        grow_failpoint("direct-committed");
    };
    while (record.remaining)
    {
        config_.check_running();
        std::unique_ptr<Window> window;
        if (planned_window_) window = std::move(planned_window_);
        else if (pending.valid()) window = pending.get();
        else
        {
            uint64_t const count = window_count(record.remaining, true, members);
            uint64_t const first = record.remaining - count;
            uint64_t bytes = 0;
            for (uint64_t i = first; i < record.remaining; ++i) bytes += old_sizes_[size_t(i)];
            window = encode_owned(first, count, record.old_frontier - bytes, members);
        }
        auto const count = window->count, first = window->first, source_begin = window->source_begin;
        auto const& actual = window->sizes;
        auto const& blocks = window->blocks;
        old_prefix.assign(size_t(count + 1), 0);
        new_prefix.assign(size_t(count + 1), 0);
        for (uint64_t i = 0; i < count; ++i)
        {
            require(actual[size_t(i)] == plan.sizes[size_t(first + i)], "nondeterministic group encoding");
            old_prefix[size_t(i + 1)] = grow_add(old_prefix[size_t(i)], old_sizes_[size_t(first + i)]);
            new_prefix[size_t(i + 1)] = grow_add(new_prefix[size_t(i)], actual[size_t(i)]);
        }
        uint64_t const destination_begin = record.new_frontier - new_prefix.back();
        require(destination_begin >= source_begin, "unsafe window prefix");
        if (worker && first)
        {
            uint64_t const following_count = window_count(first, true, members);
            uint64_t const following = first - following_count;
            uint64_t bytes = 0;
            for (uint64_t i = following; i < first; ++i) bytes += old_sizes_[size_t(i)];
            uint64_t const following_source = source_begin - bytes;
            pending = worker->encode(following, following_count, following_source);
            ++stats_.overlap_windows;
        }
        auto transfer = [&](uint64_t destination, uint64_t begin, uint64_t length)
        {
            write_blocks(destination, blocks, begin, length);
        };
        auto digest = [&](uint64_t begin, uint64_t length)
        {
            struct sha256 context;
            std::array<uint8_t, 32> result{};
            sha256_init(&context);
            for (auto const& block : blocks)
            {
                uint64_t const block_begin = new_prefix[block.begin], block_end = new_prefix[block.end];
                uint64_t const lo = std::max(begin, block_begin), hi = std::min(begin + length, block_end);
                if (lo < hi) sha256_update(&context, block.bytes.data() + size_t(lo - block_begin), size_t(hi - lo));
            }
            sha256_sum(&context, result.data());
            return result;
        };
        if (destination_begin >= record.old_frontier && destination_begin < durable.old_frontier)
            commit_direct();
        if (destination_begin >= durable.old_frontier)
        {
            // The entire target window lies beyond every unread old byte. Its
            // old source remains available until the advanced checkpoint is
            // durable, so a crash can regenerate this window without redo.
            write_direct(destination_begin, blocks, new_prefix.back());
            auto next = record;
            next.pending = 0;
            next.redo_bytes = next.redo_chunks = 0;
            next.remaining = first;
            next.old_frontier = source_begin;
            next.new_frontier = destination_begin;
            record = next;
            buffered = grow_add(buffered, new_prefix.back());
            if (buffered >= config_.checkpoint_bytes || !record.remaining) commit_direct();
            continue;
        }
        commit_direct();
        for (uint64_t end = count; end;)
        {
            config_.check_running();
            uint64_t begin = end;
            while (begin && new_prefix[size_t(end)] - new_prefix[size_t(begin - 1)] <= record.redo_capacity) --begin;
            require(begin < end, "recovery workspace cannot hold one encoded chunk");
            uint64_t const bytes = new_prefix[size_t(end)] - new_prefix[size_t(begin)];
            check_cow_space(bytes, true);
            check_path();
            auto next = record;
            next.pending = 1;
            next.remaining = first + begin;
            next.old_frontier = source_begin + old_prefix[size_t(begin)];
            next.new_frontier = destination_begin + new_prefix[size_t(begin)];
            next.redo_bytes = bytes;
            next.redo_chunks = end - begin;
            next.redo_digest = digest(new_prefix[size_t(begin)], bytes);
            require(next.new_frontier >= next.old_frontier, "unsafe transaction prefix");
            transfer(record.redo_offset, new_prefix[size_t(begin)], bytes);
            grow_failpoint("redo-written");
            sync();
            grow_failpoint("redo");
            checkpoint(next);
            record = next;
            grow_failpoint("pending");
            write_recoverable_window("target-partial", bytes, [&](uint64_t offset, uint64_t length)
            { transfer(record.new_frontier + offset, new_prefix[size_t(begin)] + offset, length); });
            sync();
            grow_failpoint("target");
            record.pending = 0;
            checkpoint(record);
            release_clean(record.old_frontier, durable.old_frontier);
            release_clean(record.new_frontier, grow_add(record.new_frontier, bytes));
            durable = record;
            if (consumed_) consumed_(record.remaining);
            grow_failpoint("committed");
            end = begin;
        }
    }
    commit_direct();
    require(record.old_frontier == sizeof(Header) + identity_.memo.size() &&
            record.new_frontier == record.old_frontier, "incomplete reverse rewrite");
    grow_failpoint("payload");
}

inline void Engine::replay(Record& record)
{
    config_.check_running();
    if (!record.pending) return;
    require(record.redo_bytes && record.new_frontier <= record.target.chunk_index_offset &&
        record.redo_bytes <= record.target.chunk_index_offset - record.new_frontier,
        "invalid pending redo bounds");
    TransferWindow buffer(std::min(config_.window_bytes, record.redo_bytes));
    struct sha256 context;
    std::array<uint8_t, 32> checksum{};
    sha256_init(&context);
    for (uint64_t position = 0; position < record.redo_bytes;)
    {
        config_.check_running();
        auto const bytes = std::min<uint64_t>(buffer.size(), record.redo_bytes - position);
        read_at(record.redo_offset + position, buffer.first(size_t(bytes)));
        sha256_update(&context, buffer.data(), size_t(bytes));
        position += bytes;
    }
    sha256_sum(&context, checksum.data());
    require(checksum == record.redo_digest, "pending redo checksum mismatch; preserve this file");
    for (uint64_t position = 0; position < record.redo_bytes;)
    {
        config_.check_running();
        auto const bytes = std::min<uint64_t>(buffer.size(), record.redo_bytes - position);
        read_at(record.redo_offset + position, buffer.first(size_t(bytes)));
        write_at(record.new_frontier + position, buffer.first(size_t(bytes)));
        position += bytes;
        grow_failpoint("replay-partial");
    }
    sync();
    grow_failpoint("replayed");
    record.pending = 0;
    checkpoint(record);
}

inline void Engine::scan_sizes(Header const& header, uint64_t first, uint64_t count,
    uint64_t begin, uint64_t end, std::vector<uint64_t>& sizes) const
{
    require(begin <= end && end <= file_bytes(), "invalid reconstruction bounds");
    ChunkCodec codec(header.k, config_.codec_bytes, config_.cpu_scheduler);
    std::vector<uint8_t> buffer(size_t(std::min(config_.window_bytes, end - begin)));
    uint64_t offset = begin, buffered_begin = begin, buffered_end = begin;
    for (uint64_t chunk = first; chunk < first + count; ++chunk)
    {
        config_.check_running();
        auto refill = [&]
        {
            buffered_begin = offset;
            uint64_t const bytes = std::min(config_.window_bytes, end - offset);
            require(bytes, "truncated chunk reconstruction");
            read_at(offset, std::span(buffer).first(size_t(bytes)));
            buffered_end = offset + bytes;
        };
        if (offset >= buffered_end) refill();
        size_t size = 0;
        try { size = codec.scan(chunk,
            std::span<uint8_t const>(buffer).subspan(size_t(offset - buffered_begin), size_t(buffered_end - offset)),
            header.group_size); }
        catch (...)
        {
            if (offset == buffered_begin || buffered_end == end) throw;
            refill();
            size = codec.scan(chunk, std::span<uint8_t const>(buffer).first(size_t(buffered_end - offset)),
                              header.group_size);
        }
        require(size && size <= end - offset, "reconstructed chunk exceeds payload");
        sizes[size_t(chunk)] = size;
        offset += size;
    }
    require(offset == end, "reconstructed chunks do not cover saved frontier");
}

inline Result Engine::resume(Members members, MemberBatchHash const* hash)
{
    config_.check_running();
    PhaseTimer timing(stats_, WorkPhase::encode, config_.progress);
    require(confirmed_, "caller must confirm requested identity and budgets before recovery");
    require(identity_.pending, "no saved construction requires resume");
    check_path();
    source_.reset(); source_size_ = 0;
    Plan plan;
    if (initialization_orphan_)
    {
        require(members.empty(), "orphan initialization recovery needs no incoming batch");
        uint64_t const peak = file_bytes();
        if (!identity_.bytes && config_.identify_new_output)
            fresh_header_bytes_ = sizeof(Header) + identity_.memo.size();
        auto const retained = std::max(identity_.bytes, fresh_header_bytes_);
        require(file_io::resize_file(fd_, file_io::Offset(retained)) == 0, "cannot remove orphan initialization tail");
        sync();
        initialization_orphan_ = false;
        identity_.pending = false;
        identity_.pending_peak_bytes = 0;
        return {identity_.bytes, peak, peak - identity_.bytes, identity_.header.group_size};
    }
    if (finalizing_)
    {
        require(members.empty(), "payload-complete recovery needs no incoming batch");
        plan.header = identity_.header;
        plan.new_members = plan.header.group_size;
        plan.sizes.resize(size_t(PlotGroupFile::getChunkCountForK(plan.header.k)));
        encoder_.reset();
        scan_sizes(plan.header, 0, plan.sizes.size(), sizeof(Header) + identity_.memo.size(),
                   plan.header.chunk_index_offset, plan.sizes);
        plan.final_bytes = grow_add(plan.header.chunk_index_offset, ChunkIndexSize(plan.new_members).bytes(plan.sizes));
        plan.peak_file_bytes = file_bytes();
        plan.workspace_bytes = plan.peak_file_bytes > plan.final_bytes ? plan.peak_file_bytes - plan.final_bytes : 0;
        require(plan.final_bytes <= file_bytes(), "payload-complete file is shorter than its canonical index");
        return finish(plan);
    }
    require(record_ && record_->storage_bytes <= config_.capacity_bytes,
            "saved construction exceeds the supplied capacity");
    auto& record = *record_;
    if (record.remaining || !members.empty())
    {
        prepare_members(members, record.original.group_size);
        require(record.target.group_size == record.original.group_size + members.size() &&
                digest_members(members, hash) == record.members_digest,
                "regenerated incoming batch does not match saved identity/digest");
    }
    encoder_.reset();
    uint64_t const chunks = PlotGroupFile::getChunkCountForK(record.target.k);
    old_sizes_.assign(size_t(chunks), 0);
    plan.sizes.assign(size_t(chunks), 0);
    plan.header = record.target;
    plan.new_members = record.target.group_size;
    plan.final_bytes = record.final_bytes;
    plan.peak_file_bytes = record.storage_bytes;
    plan.workspace_bytes = record.storage_bytes - record.final_bytes;
    plan.members_digest = record.members_digest;
    plan.accepted = true;
    if (record.fresh)
    {
        plan.fresh_single_pass = true;
        uint64_t const completed = chunks - record.remaining;
        scan_sizes(record.target, 0, completed, sizeof(Header) + identity_.memo.size(),
                   record.new_frontier, plan.sizes);
        prepare_encoding(completed, false, members);
        return create(plan, members, record);
    }
    if (record.remaining)
    {
        require(record.original.group_size || record.old_frontier == sizeof(Header) + identity_.memo.size(),
                "invalid empty-source frontier");
        if (record.original.group_size)
            scan_sizes(record.original, 0, record.remaining, sizeof(Header) + identity_.memo.size(),
                       record.old_frontier, old_sizes_);
    }
    if (record.pending)
        scan_sizes(record.target, record.remaining, record.redo_chunks, record.redo_offset,
                   record.redo_offset + record.redo_bytes, plan.sizes);
    uint64_t const suffix_first = record.remaining + (record.pending ? record.redo_chunks : 0);
    if (suffix_first < chunks)
        scan_sizes(record.target, suffix_first, chunks - suffix_first,
                   record.new_frontier + (record.pending ? record.redo_bytes : 0),
                   record.target.chunk_index_offset, plan.sizes);
    {
    std::vector<ChunkInput> tasks;
    std::vector<FragmentRegion> regions;
    uint64_t old_offset = sizeof(Header) + identity_.memo.size(), new_offset = old_offset;
    reset_encoding();
    for (uint64_t first = 0; first < record.remaining;)
    {
        uint64_t const count = window_count(first, false, members, record.remaining);
        bool const last = first + count == record.remaining;
        auto const blocks = encode_window(first, count, old_offset,
            std::span<uint64_t const>(old_sizes_).subspan(size_t(first), size_t(count)), members,
            tasks, regions, std::span(plan.sizes).subspan(size_t(first), size_t(count)), !last);
        if (last)
            retain_planned_window(first, old_offset, blocks,
                std::span(plan.sizes).subspan(size_t(first), size_t(count)), plan.members_digest);
        for (uint64_t i = first; i < first + count; ++i)
        {
            old_offset = grow_add(old_offset, old_sizes_[size_t(i)]);
            new_offset = grow_add(new_offset, plan.sizes[size_t(i)]);
            require(new_offset >= old_offset, "unsafe reconstructed prefix");
        }
        first += count;
    }
    require(old_offset == record.old_frontier && new_offset == record.new_frontier,
            "regenerated batch does not reproduce saved frontier");
    require(grow_add(plan.header.chunk_index_offset, ChunkIndexSize(plan.new_members).bytes(plan.sizes)) == plan.final_bytes,
            "reconstructed index length differs from exact plan");
    }
    // Redo replay uses the source-window reservation for its copy buffer.
    if (record.pending) { source_.reset(); source_size_ = 0; }
    replay(record);
    rewrite(plan, members, record);
    return finish(plan);
}

inline Result Engine::finish(Plan const& plan)
{
    ConstructionTiming commit(&stats_);
    config_.check_running();
    check_path();
    Header marker = plan.header;
    marker.version = finalizing_version;
    auto const header_bytes = std::span<uint8_t const>(reinterpret_cast<uint8_t const*>(&marker), sizeof(marker));
    // Footer checkpoints remain authoritative until this complete marker has
    // reached storage. Afterwards the payload alone can reconstruct its index.
    write_recoverable_window("final-header-partial", header_bytes.size(), [&](size_t begin, size_t count)
    { write_at(begin, header_bytes.subspan(begin, count)); });
    sync();
    grow_failpoint("finalizing");
    if (record_)
    {
        // An aligned footer can extend beyond the final index. Retire both
        // generations before reusing redo bytes, so recovery never selects an
        // older surviving checkpoint after the index erased its newer peer.
        std::array<uint8_t, 16> retired{};
        unsigned const latest = unsigned(record_->sequence % 2);
        write_at(record_offset(record_->storage_bytes, 1 - latest), retired);
        grow_failpoint("retire-partial");
        write_at(record_offset(record_->storage_bytes, latest), retired);
        grow_failpoint("retire-partial");
        sync();
        grow_failpoint("retired");
    }
    BitWriter index;
    gsz_encode(plan.sizes, plan.new_members, index);
    auto const bytes = index.asBytes();
    require(grow_add(plan.header.chunk_index_offset, bytes.size()) == plan.final_bytes,
            "final canonical index length mismatch");
    write_recoverable_window("index-partial", bytes.size(), [&](size_t begin, size_t count)
    { write_at(plan.header.chunk_index_offset + begin, bytes.subspan(begin, count)); });
    sync();
    grow_failpoint("index");
    require(file_io::resize_file(fd_, file_io::Offset(plan.final_bytes)) == 0, "cannot trim same-file recovery workspace");
    sync();
    grow_failpoint("truncated");
    uint8_t const version = PlotGroupFile::FORMAT_VERSION;
    write_at(offsetof(Header, version), {&version, 1});
    sync();
    commit.finish("file_commit", plan.header.group_id, plan.header.meta_group, path_, 0, plan.new_members);
    grow_failpoint("published");
    identity_.header = plan.header;
    identity_.bytes = plan.final_bytes;
    identity_.pending = false;
    identity_.old_members = identity_.target_members = plan.new_members;
    identity_.pending_peak_bytes = 0;
    old_sizes_ = plan.sizes;
    record_.reset();
    source_.reset(); source_size_ = 0;
    finalizing_ = false;
    config_.check_running();
    return {plan.final_bytes, plan.peak_file_bytes, plan.workspace_bytes, plan.new_members};
}
} // namespace group_grow
