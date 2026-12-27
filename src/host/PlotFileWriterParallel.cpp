// Parallel plot publication, proof verification and reader calibration.

#include "host/PlotParameters.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotOutputTemp.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/Cancel.hpp"
#include "host/CpuReplay.hpp"
#include "host/NumaTopology.hpp"
#include "host/HostMemory.hpp"
#include "host/BoundedProofSampling.hpp"
#include "host/VerifyCandidateSearch.hpp"
#include "host/BatchPlotter.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"

#include "gpu/AsyncErrorLog.hpp"

#include "plot/ChunkCompression.hpp"
#include "plot/PlotData.hpp"
#include "plot/PlotFile.hpp"
#include "host/GroupFormat.hpp"
#include "host/GroupProofIndex.hpp"
#include "plot/PlotIO.hpp"
#include "plot/Plotter.hpp"
#include "pos/ProofParams.hpp"
#include "pos/ProofValidator.hpp"
#include "prove/Prover.hpp"
#include "solve/Solver.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <condition_variable>
#include <chrono>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <limits>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include "host/WindowsFile.hpp"
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace pos2gpu {

namespace {

std::filesystem::path plot_storage_path(std::string const& filename)
{
    return private_storage_path(group_grow::file_io::native_path(filename));
}

// Process-global worker pool for plot-file FSE compression.
//
// Every write_plot_file_parallel() call routes its per-chunk tasks
// through this single pool. In a multi-GPU work-queue batch each GPU
// worker runs its own consumer thread, and each consumer used to call
// std::async with hardware_concurrency() tasks — so N concurrent
// writers spawned N × core_count OS threads, destructively
// oversubscribing the host. With the shared pool the total number of
// compression threads is capped at the available logical CPU count regardless of
// N; concurrent writers' tasks simply queue and drain through the same
// workers (work-conserving — a lone writer still gets every core).
//
// Re-entrancy is safe: the BatchPlotter consumer threads that call
// write_plot_file_parallel() are not pool workers. Each compression
// task only scans and encodes its own contiguous fragment range.
class WriterThreadPool {
public:
    static WriterThreadPool& instance() {
        static WriterThreadPool pool;
        return pool;
    }

    // Keep the same output buffer splits even when compressing on the caller.
    unsigned default_tasks() const noexcept { return default_tasks_; }

    std::future<void> submit(std::function<void()> fn) {
        auto task = std::make_shared<std::packaged_task<void()>>(std::move(fn));
        std::future<void> fut = task->get_future();
        if (workers_.empty()) {
            (*task)();
            return fut;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.emplace([task] { (*task)(); });
        }
        cv_.notify_one();
        return fut;
    }

private:
    WriterThreadPool() {
        workers_.reserve(default_tasks_);
        try {
            for (unsigned i = 0; i < default_tasks_; ++i) workers_.emplace_back([this] { worker_loop(); });
        } catch (std::system_error const& error) {
            // The pool starts before the batch team. A partial pool could
            // hold every remaining thread slot while waiting for producers.
            stop();
            if (error.code() != std::errc::resource_unavailable_try_again) throw;
            workers_.clear();
        } catch (...) {
            stop();
            throw;
        }
    }

    ~WriterThreadPool() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }

    void worker_loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop();
            }
            job();
        }
    }

    std::mutex                        mu_;
    std::condition_variable           cv_;
    std::queue<std::function<void()>> queue_;
    unsigned const                    default_tasks_ = std::max(1u, available_cpu_threads());
    std::vector<std::thread>          workers_;
    bool                              stop_ = false;
};

// Wait for ALL futures before propagating any failure. Rethrowing on
// the first failed future (plain `for (f : tasks) f.get()`) would
// unwind the caller's frame while sibling tasks are still queued or
// running — and those tasks capture the caller's stack locals by
// reference, so a single std::bad_alloc in one task would turn into
// use-after-free writes in every other. Drain everything, then rethrow
// the first stored exception.
void wait_all_rethrow_first(std::vector<std::future<void>>& tasks)
{
    std::exception_ptr first;
    for (auto& f : tasks) {
        try { f.get(); }
        catch (...) { if (!first) first = std::current_exception(); }
    }
    if (first) std::rethrow_exception(first);
}

// Find just the splits between compression tasks. The workers check
// every row as they scan their chunks. Input order is still untrusted
// here, so bisect within the unassigned suffix without requiring the
// partitioning precondition of std::lower_bound.
size_t split_fragments(std::span<uint64_t const> fragments, size_t first, uint64_t limit)
{
    size_t last = fragments.size();
    while (first < last) {
        auto const mid = first + (last - first) / 2;
        if (fragments[mid] < limit) first = mid + 1;
        else last = mid;
    }
    return first;
}

// Check structure before a reader can allocate from file-controlled lengths.
// This scans the small index and length prefixes, not every compressed payload.
template<class Read>
bool read_raw_identity(Read const& read, BatchEntry const* expected, uint8_t& k, uint8_t& memo_size)
{
    char magic[4];
    uint8_t version = 0, strength = 0, group = 0;
    uint16_t index = 0;
    std::array<uint8_t, 32> id{};
    if (!read(magic, 4) || std::memcmp(magic, PlotFile::MAGIC, 4) != 0 ||
        !read(&version, 1) || version != PlotFile::FORMAT_VERSION ||
        !read(id.data(), id.size()) || !read(&k, 1) || !read(&strength, 1) ||
        !read(&index, sizeof(index)) || !read(&group, 1) || !read(&memo_size, 1)) return false;
    if (!supported_plot_parameters(k, strength) || (expected && memo_size != expected->memo.size())) return false;
    std::vector<uint8_t> memo(memo_size);
    if (memo_size && !read(memo.data(), memo.size())) return false;
    return !expected || (expected->raw && id == expected->group_id && k == expected->k &&
        strength == expected->strength && index == expected->plot_index &&
        group == expected->collection && memo == expected->memo);
}

bool valid_raw_structure(std::filesystem::path const& path, uint64_t size, BatchEntry const* expected, bool interruptible = false)
{
    if (size < 51 + (expected ? expected->memo.size() : 0)) return false;
    std::ifstream in(path, std::ios::binary);
    // Resume bounds every read against the observed size. An I/O failure
    // inside those bounds cannot authorize replacement of an existing file.
    // Verification can encounter a short header. Propagate actual read
    // failures even when there is no saved identity to compare.
    in.exceptions(expected ? std::ios::badbit | std::ios::failbit : std::ios::badbit);
    auto read = [&](void* data, size_t bytes) {
        in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
        return bool(in);
    };
    uint8_t k = 0, memo_size = 0;
    if (!read_raw_identity(read, expected, k, memo_size)) return false;
    uint64_t count = 0;
    if (!read(&count, sizeof(count)) || count == 0 || count > (1ULL << (k - PlotFile::CHUNK_SPAN_RANGE_BITS)))
        return false;
    uint64_t const header_end = 51 + memo_size + count * sizeof(uint64_t);
    if (header_end > size) return false;
    std::vector<uint64_t> offsets(count);
    if (!read(offsets.data(), offsets.size() * sizeof(uint64_t))) return false;
    uint64_t end = header_end;
    for (auto offset : offsets) {
        if (interruptible && cancel_requested()) return false;
        if (offset != end || offset > size || size - offset < sizeof(uint64_t)) return false;
        in.seekg(static_cast<std::streamoff>(offset));
        uint64_t length = 0;
        if (!read(&length, sizeof(length)) || length > size - offset - sizeof(length)) return false;
        end = offset + sizeof(length) + length;
    }
    return end == size;
}

bool valid_group_structure(std::string const& filename, BatchEntry const* expected, uint64_t size = 0);

bool group_identity_matches(auto const& header, BatchEntry const& entry,
                            std::vector<uint8_t> const& memo)
{
    return !entry.raw && header.group_id == PlotGroupId(entry.group_id) && header.k == entry.k &&
        header.strength == entry.strength && header.meta_group == entry.collection && memo == entry.memo;
}

// A matching single-member header and memo identify an output even if its
// payload or chunk index needs repair. Inspect the descriptor held for rename.
group_grow::farm::inventory_detail::Handle open_plot_destination(
    std::string const& filename, BatchEntry const& entry, bool lock, group_grow::file_io::Stat& held)
{
    namespace io = group_grow::file_io;
    using group_grow::farm_metadata_detail::require;
    auto const use = io::FileUse::ordinary;
    io::Stat current{};
    if (io::inspect_link(filename, &current, use)) {
        require(errno == ENOENT, "Cannot inspect plot destination: " + filename);
        return {};
    }
    require(io::is_regular(current.st_mode), "Plot destination is not a regular file: " + filename);
    int flags = io::read_only | io::close_on_exec | io::no_follow;
#ifndef _WIN32
    flags |= O_NONBLOCK;  // an exchanged FIFO must not block admission
#endif
    int const fd = io::open_file(filename, flags, 0600, use);
    require(fd >= 0, "Cannot open plot destination: " + filename);
    group_grow::farm::inventory_detail::Handle target(fd);
    if (lock) {
#ifdef __linux__
        // Linux emulates server-managed NFS flock with a whole-file range
        // lock. Only its exclusive lock requires a writable descriptor.
        struct statfs volume{};
        if (::fstatfs(target.fd, &volume))
            throw std::filesystem::filesystem_error("inspect plot destination filesystem", io::native_path(filename), {errno, std::generic_category()});
        if (volume.f_type == NFS_SUPER_MAGIC) {
            int const writable = io::open_file(filename, flags | io::read_write, 0600, use);
            if (writable < 0)
                throw std::filesystem::filesystem_error("open NFS plot for writable replacement", io::native_path(filename), {errno, std::generic_category()});
            target = group_grow::farm::inventory_detail::Handle(writable);
            require(!io::inspect_fd(target.fd, &held, use) && io::same_file(held, current),
                "Plot destination changed before acquiring its NFS lock: " + filename);
        }
#endif
        if (io::lock_file(target.fd, io::lock_exclusive | io::lock_nonblocking, use)) {
            int const error = errno;
            if (error == EAGAIN || error == EBUSY)
                throw std::runtime_error("Plot destination is already in use: " + filename);
            throw std::filesystem::filesystem_error("lock plot destination for replacement", io::native_path(filename), {error, std::generic_category()});
        }
    }
    require(!io::inspect_fd(target.fd, &held, use) && io::same_file(held, current),
        "Plot destination changed during inspection: " + filename);
    io::Offset offset = 0;
    auto read = [&](void* data, size_t bytes) {
        auto const n = io::read_at(target.fd, data, bytes, offset);
        if (n != static_cast<io::Count>(bytes)) return false;
        offset += n;
        return true;
    };
    bool matches = false;
    if (entry.raw) {
        uint8_t k = 0, memo_size = 0;
        matches = read_raw_identity(read, &entry, k, memo_size);
    } else {
        PlotGroupFile::Header header{};
        if (read(&header, sizeof(header)) && header.magic == PlotGroupFile::MAGIC &&
            header.version == PlotGroupFile::FORMAT_VERSION) {
            require(header.group_size <= 1, "Cannot replace a multi-member group with a single plot: " + filename);
            std::vector<uint8_t> memo(header.memo_length);
            matches = header.group_size == 1 && (memo.empty() || read(memo.data(), memo.size())) &&
                group_identity_matches(header, entry, memo);
        }
    }
    require(matches, "Cannot identify the occupied destination as this plot (format, identity or memo differs): " +
        filename + "; preserve the file and choose a different output name or move it aside before retrying");
    return target;
}

void compress_group_chunk(std::vector<uint8_t>& output, std::span<uint64_t const>& rows,
    uint64_t start, uint64_t end, uint8_t k, FSE_CTable const* table,
    std::vector<uint8_t>& high, std::vector<uint8_t>& ans, std::vector<uint64_t>& low)
{
    high.clear();
    low.clear();
    // A delta stays within one chunk, so its upper part fits in a 32-bit word.
    static_assert(PlotGroupFile::PROOFS_PER_CHUNK_BITS + 8 <= 32);
    uint32_t const low_bits = k - 8;
    uint64_t const low_mask = (1ull << low_bits) - 1;
    uint64_t previous = start, packed_word = 0;
    uint32_t packed_bits = 0;
    // Check ordering and consume exactly this chunk while packing its deltas.
    size_t consumed = 0;
    for (auto fragment : rows) {
        if (fragment >= end) break;
        if (fragment < previous) [[unlikely]] throw std::invalid_argument("proof fragments must be sorted");
        ++consumed;
        if (fragment == previous && consumed > 1) [[unlikely]] continue;
        auto const delta = fragment - previous;
        previous = fragment;
        auto const upper = uint32_t(delta >> low_bits);
        auto const quotient = upper / 178;
        uint32_t const width = quotient + 1 + low_bits;
        if (width > 64) [[unlikely]]
            throw std::invalid_argument("unencodable group fragment delta");
        uint64_t const value = (((1ull << quotient) - 1) << low_bits) | (delta & low_mask);
        packed_word |= value << packed_bits;
        uint32_t const remaining = 64 - packed_bits;
        if (width >= remaining) {
            low.push_back(packed_word);
            packed_word = width > remaining ? value >> remaining : 0;
            packed_bits = width - remaining;
        } else packed_bits += width;
        high.push_back(uint8_t(upper % 178));
    }
    if (!consumed) throw std::invalid_argument("group chunk has no proof fragments");
    rows = rows.subspan(consumed);
    size_t const low_bytes = low.size() * sizeof(uint64_t) + (packed_bits + 7) / 8;
    if (packed_bits) low.push_back(packed_word);
    auto const bound = POS2_FSE_compressBound(high.size());
    if (ans.size() < bound) ans.resize(bound);
    size_t const size = POS2_FSE_compress_usingCTable(
        ans.data(), ans.size(), high.data(), high.size(), table);
    if (size == 0 || POS2_FSE_isError(size))
        throw std::runtime_error("cannot compress group chunk");
    uint64_t leb = size;
    do {
        output.push_back(uint8_t(leb & 0x7f) | (leb > 0x7f ? 0x80 : 0));
        leb >>= 7;
    } while (leb);
    output.insert(output.end(), ans.begin(), ans.begin() + size);
    static_assert(std::endian::native == std::endian::little, "group bit fields require a little-endian host");
    auto const bytes = std::span(reinterpret_cast<uint8_t const*>(low.data()), low_bytes);
    output.insert(output.end(), bytes.begin(), bytes.end());
}

std::vector<std::vector<uint8_t>> compress_plot_chunks(
    std::span<uint64_t const> t3_fragments, uint64_t first_chunk, uint64_t range_per_chunk,
    uint8_t k, bool raw, unsigned thread_count, std::span<uint64_t> chunk_sizes,
    std::function<void()> const& check_cancelled)
{
    if (t3_fragments.empty() || !range_per_chunk)
        throw std::invalid_argument("empty proof fragment range");
    auto const last_chunk = t3_fragments.back() / range_per_chunk;
    if (last_chunk < first_chunk || last_chunk - first_chunk >= chunk_sizes.size())
        throw std::invalid_argument("proof fragments must be sorted");
    uint64_t const range_chunks = last_chunk + 1 - first_chunk;
    uint64_t const tasks_n = std::min<uint64_t>(thread_count, range_chunks);
    uint64_t const chunks_per_task = (range_chunks + tasks_n - 1) / tasks_n;
    std::vector<std::vector<uint8_t>> compressed(tasks_n);
    {
        // FSE only reads the finished table. Scratch stays local to each task.
        FSE_CTable const* table = nullptr;
        if (!raw) {
            static auto const shared = group_tools::compression_table();
            table = shared.get();
        }
        auto& pool = WriterThreadPool::instance();
        std::vector<std::future<void>> tasks;
        tasks.reserve(tasks_n);
        // Also drain already-submitted work if a later submission throws.
        struct Drain {
            std::vector<std::future<void>>& tasks;
            ~Drain() { for (auto& task : tasks) if (task.valid()) task.wait(); }
        } drain{tasks};
        size_t first = 0;
        for (uint64_t task = 0, begin = 0; begin < range_chunks;
             ++task, begin += chunks_per_task) {
            auto const end = std::min(begin + chunks_per_task, range_chunks);
            auto const last = end == range_chunks ? t3_fragments.size() :
                split_fragments(t3_fragments, first, (first_chunk + end) * range_per_chunk);
            auto const rows = t3_fragments.subspan(first, last - first);
            first = last;
            tasks.emplace_back(pool.submit([&, task, begin, end, rows] {
                auto& output = compressed[task];
                output.reserve(rows.size() * (k + 2) / 8
                    + (end - begin) * 8);
                std::vector<uint8_t> high, ans;
                std::vector<uint64_t> low;
                auto remaining = rows;
                for (uint64_t i = begin; i < end; ++i) {
                    if (check_cancelled && (i - begin) % 256 == 0) check_cancelled();
                    auto const start = (first_chunk + i) * range_per_chunk;
                    auto const offset = output.size();
                    if (raw) {
                        size_t count = 0;
                        auto previous = start;
                        while (count < remaining.size() && remaining[count] < start + range_per_chunk) {
                            if (remaining[count] < previous) throw std::invalid_argument("proof fragments must be sorted");
                            previous = remaining[count++];
                        }
                        auto const chunk = ChunkCompressor::compressProofFragments(
                            remaining.first(count), start, k - PlotFile::MINUS_STUB_BITS);
                        remaining = remaining.subspan(count);
                        uint64_t const size = chunk.size();
                        auto const* bytes = reinterpret_cast<uint8_t const*>(&size);
                        output.insert(output.end(), bytes, bytes + sizeof(size));
                        output.insert(output.end(), chunk.begin(), chunk.end());
                    } else {
                        compress_group_chunk(output, remaining, start, start + range_per_chunk,
                            k, table, high, ans, low);
                    }
                    chunk_sizes[i] = output.size() - offset;
                }
                if (!remaining.empty()) throw std::invalid_argument("proof fragments must be sorted");
            }));
        }
        wait_all_rethrow_first(tasks);
    }
    return compressed;
}

} // namespace

// Construct the pool on the CALLING thread. See the header for why the caller's
// identity matters: on Linux the pool's workers inherit the constructing
// thread's nice value, and BatchPlotter deliberately nices its CPU worker down.
// Whoever touches the pool first therefore decides the priority of every GPU
// worker's FSE, and there is no way to raise it back afterwards.
void warm_writer_pool()
{
    (void)WriterThreadPool::instance();
}

std::array<uint8_t, 32> plot_id_for_group(
    std::array<uint8_t, 32> const& group_id, uint16_t index, uint8_t collection)
{
    std::array<uint8_t, 32> id{};
    posCalculatePlotIdForIndex(group_id, id, index, collection);
    return id;
}

bool plot_file_matches(std::string const& filename, BatchEntry const& expected, group_grow::file_io::Stat* observed)
{
    try { validate_batch_entry(expected); }
    catch (std::invalid_argument const&) { return false; }
    namespace io = group_grow::file_io;
    io::Stat file{};
    if (io::inspect_link(filename, &file, io::FileUse::ordinary)) {
        if (errno == ENOENT) return false;
        throw std::filesystem::filesystem_error("inspect plot for resume", io::native_path(filename), {errno, std::generic_category()});
    }
    if (!io::is_regular(file.st_mode)) return false;
    try {
        bool const matches = expected.raw ? valid_raw_structure(plot_storage_path(filename), file.st_size, &expected)
                                          : valid_group_structure(filename, &expected, file.st_size);
        if (!matches) return false;
    } catch (std::bad_alloc const&) {
        throw std::runtime_error("Not enough RAM to read the plot index. Free memory and retry: " + filename);
    } catch (std::exception const& error) {
        throw std::runtime_error("Cannot read plot for resume: " + filename + ": " + error.what());
    }
    if (observed) *observed = file;
    return true;
}

void check_plot_destination(std::string const& filename, BatchEntry const& expected)
{
    group_grow::file_io::Stat held{};
    (void)open_plot_destination(filename, expected, false, held);
}

using ConsumeWindow = std::function<void(std::span<uint64_t const>)>;
struct FragmentWindows {
    std::function<void(ConsumeWindow const&)> visit;
    uint64_t maximum;
    bool generating = false;
    std::chrono::steady_clock::duration const* merge = nullptr;
};

static size_t write_plot_file(
    std::string const& filename,
    std::span<uint64_t const> t3_fragments,
    FragmentWindows const& windows,
    BatchEntry const& entry,
    unsigned thread_count,
    std::function<void()> const& check_cancelled,
    PlotVisibleCallback const& on_visible, PlotStageTimes* stages,
    std::function<void()> const& on_consumed = {})
{
    check_gpu_output();
    if (check_cancelled) check_cancelled();
    namespace io = group_grow::file_io;
    auto directory_lock = group_grow::lock_unmanaged_group_output(io::native_path(filename), &entry);
#ifndef _WIN32
    auto parent = io::native_path(filename).parent_path();
    if (parent.empty()) parent = ".";
    // An existing ordinary farm manages the coordinator lock itself. Hold
    // the destination directory through rename and fsync in either case.
    if (directory_lock.fd < 0) {
        directory_lock.fd = io::open_file(parent, io::read_only | io::directory | io::close_on_exec);
        if (directory_lock.fd < 0)
            throw std::filesystem::filesystem_error("open plot publication directory", parent, {errno, std::generic_category()});
    }
    io::Stat parent_identity{};
    if (io::inspect_fd(directory_lock.fd, &parent_identity))
        throw std::filesystem::filesystem_error("inspect plot publication directory", parent, {errno, std::generic_category()});
    auto check_parent = [&] {
        if (directory_lock.fd >= 0) group_grow::check_farming_directory_lock(directory_lock.fd, directory_lock.sentinel);
        io::Stat named{};
        if (io::inspect_path(parent, &named) || !io::same_file(parent_identity, named))
            throw std::runtime_error("Plot publication directory changed: " + io::path_text(parent));
    };
#endif
    uint8_t const k = static_cast<uint8_t>(entry.k);
    auto const& memo = entry.memo;
    const auto maximum = windows.visit ? windows.maximum : t3_fragments.empty() ? 0 : t3_fragments.back();
    if ((!windows.visit && t3_fragments.empty()) || (maximum >> (2 * k)))
        throw std::invalid_argument("empty plot or proof fragment exceeds the plot's bit width");

    using Clock = std::chrono::steady_clock;
    bool const report = plot_runtime_options().phase_timing;
    bool const timing = report || stages;
    auto const now = [timing] { return timing ? Clock::now() : Clock::time_point{}; };
    if (thread_count == 0)
        thread_count = WriterThreadPool::instance().default_tasks();
    uint64_t const range_per_chunk = 1ull << (k + (entry.raw
        ? PlotFile::CHUNK_SPAN_RANGE_BITS : PlotGroupFile::PROOFS_PER_CHUNK_BITS));
    uint64_t const num_chunks = maximum / range_per_chunk + 1;
    if (!entry.raw && num_chunks != PlotGroupFile::getChunkCountForK(k))
        throw std::invalid_argument("incomplete group fragment range");
    auto const phase_begin = now();
    // A windowed group can append its index bits as each range drains.
    // Raw offsets are written at the front, so retain those sizes.
    std::vector<uint64_t> chunk_sizes(windows.visit && !entry.raw ? 0 : num_chunks);
    BitWriter group_index;
    Clock::duration compression{}, export_sort{}, generation{};
    std::vector<std::vector<uint8_t>> compressed;
    if (!windows.visit) {
        compressed = compress_plot_chunks(t3_fragments, 0, range_per_chunk, k, entry.raw,
                                          thread_count, chunk_sizes, check_cancelled);
        if (timing) compression = Clock::now() - phase_begin;
        // All compression tasks have joined. Only encoded bytes and
        // chunk sizes are needed for the write and durability barrier.
        if (on_consumed) on_consumed();
    }

    // Exclusive temporary file in the destination directory. Keep its open
    // descriptor through the durability barrier; never reopen a pathname.
    std::vector<char> iobuf(size_t{4} << 20);
    PlotOutputTemp temporary(group_grow::file_io::native_path(filename), OutputAccess::destination);
    if (std::setvbuf(temporary.file, iobuf.data(), _IOFBF, iobuf.size()) != 0)
        throw std::runtime_error("Failed to buffer " + temporary.path);
    size_t bytes_written = 0;
    auto write = [&](void const* data, size_t bytes) {
        if (bytes && std::fwrite(data, 1, bytes, temporary.file) != bytes) {
            int const error = errno;
            throw std::system_error(error ? error : EIO, std::generic_category(), "write " + temporary.path);
        }
        bytes_written += bytes;
    };
    auto write_payload = [&](auto& parts) {
        for (auto& chunk : parts) {
            if (check_cancelled) check_cancelled();
            write(chunk.data(), chunk.size());
            // No writer reads this part again. Let the next member use the
            // memory while slow destinations drain the remaining parts.
            std::vector<uint8_t>().swap(chunk);
        }
    };
    // Raw v2 stores its offsets before the payload. A group stores its index
    // at the end and its index position in the header. Reserve only the prefix
    // in the exclusive temporary file while sorted windows are consumed.
    const auto prefix = entry.raw ? 51 + memo.size() + num_chunks * sizeof(uint64_t)
                                  : sizeof(PlotGroupFile::Header) + memo.size();
    auto seek_prefix = [&](long position) {
        if (std::fseek(temporary.file, position, SEEK_SET))
            throw std::system_error(errno, std::generic_category(), "seek " + temporary.path);
    };
    if (windows.visit) {
        seek_prefix(long(prefix)); // At most one raw offset per 2^16 expected fragments.
        uint64_t first_chunk = 0;
        auto const before_windows = now();
        Clock::duration drains{};
        windows.visit([&](auto window) {
            auto const begin = now();
            if (window.empty()) throw std::invalid_argument("empty proof fragment range");
            auto const end_chunk = window.back() / range_per_chunk + 1;
            if (end_chunk <= first_chunk || end_chunk > num_chunks)
                throw std::invalid_argument("proof fragments must be sorted");
            if (!entry.raw) chunk_sizes.resize(end_chunk - first_chunk);
            auto sizes = std::span(chunk_sizes).subspan(entry.raw ? first_chunk : 0, end_chunk - first_chunk);
            auto parts = compress_plot_chunks(window, first_chunk, range_per_chunk, k, entry.raw,
                                              thread_count, sizes, check_cancelled);
            if (!entry.raw) gsz_encode(sizes, 1, group_index);
            if (timing) compression += Clock::now() - begin;
            first_chunk = end_chunk;
            write_payload(parts);
            if (timing) drains += Clock::now() - begin;
        });
        if (first_chunk != num_chunks) throw std::runtime_error("incomplete plot fragment range");
        if (timing) {
            auto const source = Clock::now() - before_windows - drains;
            if (windows.generating) {
                if (windows.merge) export_sort = *windows.merge;
                generation = source - export_sort;
            } else export_sort = source;
        }
    }
    uint8_t const strength = uint8_t(entry.strength);
    uint8_t const collection = uint8_t(entry.collection);
    uint8_t const memo_size = uint8_t(memo.size());
    uint64_t group_offset = prefix;
    if (!entry.raw) {
        if (windows.visit) {
            group_offset += bytes_written;
            auto const bytes = group_index.asBytes();
            write(bytes.data(), bytes.size());
        } else {
            auto const begin = now();
            gsz_encode(chunk_sizes, 1, group_index);
            for (auto size : chunk_sizes) group_offset += size;
            if (timing) compression += Clock::now() - begin;
        }
    }
    if (windows.visit) seek_prefix(0);
    if (entry.raw) {
        write("pos2", 4);
        uint8_t const version = PlotFile::FORMAT_VERSION;
        write(&version, 1);
        write(entry.group_id.data(), entry.group_id.size());
        write(&k, 1);
        write(&strength, 1);
        uint16_t const index = uint16_t(entry.plot_index);
        write(&index, sizeof(index));
        write(&collection, 1);
        write(&memo_size, 1);
        write(memo.data(), memo.size());
        write(&num_chunks, sizeof(num_chunks));
        uint64_t offset = prefix;
        for (auto size : chunk_sizes) {
            write(&offset, sizeof(offset));
            offset += size;
        }
    } else {
        PlotGroupFile::Header const header{PlotGroupFile::MAGIC,
            PlotGroupFile::FORMAT_VERSION, PlotGroupId(entry.group_id),
            k, strength, 1, collection, group_offset, memo_size};
        write(&header, sizeof(header));
        write(memo.data(), memo.size());
    }
    if (!windows.visit) {
        write_payload(compressed);
        if (!entry.raw) {
            auto const bytes = group_index.asBytes();
            write(bytes.data(), bytes.size());
        }
    }
    PublishedPlotFile written;
    PlotOutputTemp::CloseTimings close_times;
    auto const flush_begin = now();
    if (on_visible) temporary.sync_for_publication(written, timing ? &close_times : nullptr);
    else temporary.sync_and_close(nullptr, timing ? &close_times : nullptr);

    // Serialize ordinary replacements in this process. Grow and other
    // processes use the native file lock, including across final -> .partial.
    using group_grow::farm_metadata_detail::require;
    auto const use = io::FileUse::ordinary;
    group_grow::require_unmanaged_group_output(io::native_path(filename), &entry);
    static std::mutex publish_mutex;
    std::unique_lock publish_lock(publish_mutex);
    io::Stat held{}, current{};
    auto const target = open_plot_destination(filename, entry, true, held);
    io::Stat pending{};
    if (group_grow::publication::existing_sibling(io::native_path(filename), ".partial", "group.partial", pending, use))
        require(!io::is_regular(pending.st_mode), "Group construction is pending; resume its owning job: " + filename);
    // An output that appeared after an absent-target check must be inspected
    // before it can be replaced. Leave the competing publication intact.
    if (target.fd >= 0) require(!io::inspect_link(filename, &current, use) && io::same_file(held, current) &&
        held.st_size == current.st_size && io::same_time(io::modified_time(held), io::modified_time(current)),
        "Plot destination changed before publication: " + filename);
    check_gpu_output();
    if (check_cancelled) check_cancelled();
#ifndef _WIN32
    check_parent();
#endif
    if (io::publish_temporary_file(io::native_path(temporary.path), io::native_path(filename), target.fd >= 0)) {
        int const error = errno;
        char const* action = "publish complete plot";
#ifndef _WIN32
        if (target.fd < 0 && (error == ENOTSUP || error == ENOSYS || error == EPERM))
            action = "cannot publish the complete plot here. Choose a writable destination with exclusive rename or hard links";
#endif
        throw std::filesystem::filesystem_error(action, io::native_path(filename), {error, std::generic_category()});
    }
    temporary.renamed = true;
#ifdef _WIN32
    written.confirm_rename(io::native_path(filename));
#endif
    publish_lock.unlock();
    Clock::duration callback{};
    if (on_visible) {
        auto const begin = now();
        on_visible(entry, std::move(written));
        if (timing) callback = Clock::now() - begin;
    }
#ifndef _WIN32
    // Windows rename_file already publishes with write-through.
    io::sync_and_close(std::exchange(directory_lock.fd, -1), parent, "plot publication directory");
    check_parent();
#endif
    if (stages) {
        const auto elapsed = Clock::now() - phase_begin - callback;
        stages->compression = std::chrono::duration<double>(compression).count();
        stages->generation += std::chrono::duration<double>(generation).count();
        stages->sort += std::chrono::duration<double>(export_sort).count();
        stages->publication = std::chrono::duration<double>(elapsed - generation - export_sort - compression).count();
    }
    if (report) {
        auto const close = close_times.closed - close_times.closing;
        // Publication includes identity checks, the name change and directory durability.
        auto const publish = Clock::now() - close_times.synced - close - callback;
        auto const ns = [](Clock::duration d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); };
        int const saved = errno;
        try {
            std::ostringstream line;
            line << "[phase-timing][writer] target=" << std::quoted(filename)
                << " written_bytes=" << bytes_written << " compression_ns=" << ns(compression);
            if (windows.generating) line << " generation_ns=" << ns(generation);
            line << " export_sort_ns=" << ns(export_sort)
                << " write_ns=" << ns(flush_begin - phase_begin - generation - compression - export_sort)
                << " flush_ns=" << ns(close_times.flushed - flush_begin)
                << " file_sync_ns=" << ns(close_times.synced - close_times.flushed) << " close_ns=" << ns(close)
                << " publish_ns=" << ns(publish) << '\n';
            static std::mutex timing_mutex;
            std::lock_guard lock(timing_mutex);
            std::cerr << line.str();
        } catch (...) { } // Diagnostics cannot fail a completed publication.
        errno = saved;
    }
    return bytes_written;
}


size_t write_plot_file_parallel(
    std::string const& filename, std::span<uint64_t const> fragments, BatchEntry const& entry,
    unsigned threads, std::function<void()> const& check, PlotVisibleCallback const& on_visible, PlotStageTimes* stages,
    std::function<void()> const& on_consumed)
{
    validate_batch_entry(entry);
    return write_plot_file(filename, fragments, {}, entry, threads, check, on_visible, stages, on_consumed);
}

static size_t write_fragment_buckets(std::string const& filename, BatchEntry const& entry, unsigned threads,
    cpu::FragmentBuckets& buckets, std::function<void()> const& check, PlotVisibleCallback const& on_visible,
    PlotStageTimes* stages)
{
    using Clock = std::chrono::steady_clock;
    unsigned const bits = entry.raw ? PlotFile::CHUNK_SPAN_RANGE_BITS : PlotGroupFile::PROOFS_PER_CHUNK_BITS;
    uint64_t const range = uint64_t{1} << (entry.k + bits);
    uint64_t const chunks = uint64_t{1} << (entry.k - bits);
    // In addition to the two 8-byte sort rows, reserve 64 bytes per window row
    // for concurrent low fields, high/FSE buffers and growing encoded output.
    // The persistent chunk sizes, window boundaries and encoded prefixes also
    // fit in the sort grant. Skew can instead use the ordinary whole-span writer.
    const auto bins = buckets.destination_window(chunks * 128, range, 64);
    if (!bins) {
        auto const sorting = stages ? Clock::now() : Clock::time_point{};
        auto fragments = buckets.collect(check);
        if (stages) stages->sort = std::chrono::duration<double>(Clock::now() - sorting).count();
        return write_plot_file(filename, fragments, {}, entry, threads, check, on_visible, stages);
    }
    if (!buckets.size()) throw std::invalid_argument("empty plot or proof fragment exceeds the plot's bit width");
    auto visit = [&](ConsumeWindow const& consume) { buckets.visit(bins, check, consume); };
    return write_plot_file(filename, {}, {visit, buckets.maximum()}, entry, threads, check, on_visible, stages);
}

size_t write_cpu_plot_file(
    std::string const& filename, BatchEntry const& entry, unsigned threads, uint64_t ram_bytes,
    std::function<void()> const& check, PlotVisibleCallback const& on_visible, PlotStageTimes* stages,
    CpuLaneCounts* used)
{
    // A failed GPU setup can retry on this thread. These fragments are
    // generated from scratch, so keep the original queue's errors separate.
    ScopedAsyncErrors cpu_errors(std::make_shared<AsyncErrorLog>());
    validate_batch_entry(entry);
    auto const params = PlotProofParams::create_raw(PlotId(entry.plot_id.data()), uint8_t(entry.k), uint8_t(entry.strength));
    using Clock = std::chrono::steady_clock;
    auto const start = stages ? Clock::now() : Clock::time_point{};
    auto buckets = cpu::generate_streaming(params, threads, ram_bytes, check);
    if (stages) stages->generation = std::chrono::duration<double>(Clock::now() - start).count();
    auto const bytes = write_fragment_buckets(filename, entry, threads, buckets, check, on_visible, stages);
    if (used) *used = {buckets.generation_lanes, buckets.sort_lanes};
    return bytes;
}

namespace {
template<class Visit>
uint64_t read_replay(replay::Generate const& generate, replay::Plan const& plan,
                     std::function<void()> const& check, Visit visit)
{
    auto const runs = plan.runs_per_range();
    auto const units = plan.tiled_readback ? replay::tiles : replay::bands;
    auto const shift = plan.tiled_readback ? replay::tile_shift : 52;
    auto const width = plan.ordered() ? units : plan.width;
    if (!runs || runs > replay::sections || !width || width > units ||
        (plan.tiled_readback && (!plan.packed() || plan.sliced())))
        throw std::logic_error("invalid GPU replay traversal");
    unsigned next = 0;
    uint64_t total = 0;
    std::array<uint64_t, replay::sections> expected{}, seen{};
    generate([&](unsigned run, unsigned band, std::span<uint64_t const> values, uint64_t count) {
        if (check) check();
        check_gpu_output();
        // A traversal emits one range of bands from every run. Each
        // run must have the same total when its next range is rebuilt.
        if (next >= runs * units) throw std::runtime_error("out-of-order GPU replay band");
        auto const start = next / (width * runs) * width;
        auto const size = std::min(width, units - start);
        auto const offset = next - start * runs;
        if (run != offset / size || band != start + offset % size)
            throw std::runtime_error("out-of-order GPU replay band");
        ++next;
        if (!band) expected[run] = count;
        if (!count || expected[run] != count || values.size() > count - seen[run])
            throw std::runtime_error("inconsistent GPU replay fragment count");
        seen[run] += values.size();
        if (band + 1 == units && seen[run] != count)
            throw std::runtime_error("incomplete GPU replay pass");
        if (values.empty() ? runs == 1 && !plan.tiled_readback :
            (values.front() >> shift) != band || (values.back() >> shift) != band ||
            !std::is_sorted(values.begin(), values.end()))
            throw std::runtime_error("invalid sorted GPU replay band");
        total += values.size();
        visit(run, band, values, count);
    });
    check_gpu_output();
    if (next != runs * units) throw std::runtime_error("incomplete GPU replay output");
    return total;
}

uint64_t visit_ordered(replay::Generate const& generate, replay::Plan const& plan,
                       std::function<void()> const& check, replay::Consume const& consume)
{
    return read_replay(generate, plan, check, [&](unsigned, unsigned band, auto values, uint64_t total) {
        // Each slice covers complete raw and group chunks. Bound the
        // encoder's live output while the matching tables are resident.
        constexpr uint64_t step = uint64_t{1} << replay::tile_shift;
        for (uint64_t end = (uint64_t(band) << 52) + step; !values.empty(); end += step) {
            auto const n = plan.tiled_readback ? values.size() :
                size_t(std::lower_bound(values.begin(), values.end(), end) - values.begin());
            if (n > replay::tile_rows) throw std::length_error("GPU replay exceeds the writer window");
            if (n) consume(values.first(n), total);
            values = values.subspan(n);
        }
    });
}

void save_replay_band(cpu::Layout& layout, unsigned band, std::span<uint64_t const> values,
                      cpu::detail::SortedRun& bins, uint64_t& retained, uint64_t allowance)
{
    if (values.empty()) return;
    auto const shift = 2 * layout.k - layout.bucket_bits;
    auto const width = layout.buckets / replay::bands;
    // Each band contains whole writer bins. Keep one allocation alive
    // until the last of its bins has been consumed, as on CPU replay.
    auto const align = layout.slab_bytes / sizeof(uint32_t);
    auto const words = (values.size() + align - 1) / align * align;
    retained += words * sizeof(uint32_t);
    if (retained > allowance) throw std::length_error("GPU replay run exceeds its RAM allowance");
    std::shared_ptr<uint32_t[]> region = cpu::table_rows<uint32_t>(words, layout.pages);
    std::vector<uint64_t> escapes;
    auto const* row = values.data();
    for (unsigned i = band * width; i < (band + 1) * width; ++i) {
        auto const* end = std::lower_bound(row, values.data() + values.size(), uint64_t(i + 1) << shift);
        if (row == end) continue;
        auto& bin = bins[i];
        bin.count = uint32_t(end - row);
        bin.words = {region, region.get() + (row - values.data())};
        if (escapes.size() < bin.count) escapes.resize(bin.count);
        auto const n = bin.encode(uint64_t(i) << shift, {row, end}, escapes.data());
        retained += n * sizeof(uint64_t);
        if (retained > allowance) throw std::length_error("GPU replay deltas exceed their RAM allowance");
        bin.wide.assign(escapes.begin(), escapes.begin() + n);
        row = end;
    }
}

using ReplayClock = std::chrono::steady_clock;

uint64_t visit_replay(replay::Generate const& generate, replay::Plan const& plan, unsigned threads,
                      std::function<void()> const& check, replay::Consume const& consume,
                      ReplayClock::duration* sorting = nullptr)
{
    if (plan.ordered()) return visit_ordered(generate, plan, check, consume);
    auto const runs = plan.runs_per_range();
    if (!runs || !plan.width || plan.width > replay::bands) throw std::logic_error("invalid GPU replay traversal");
    auto const allowance = replay::sections * replay::quarter_bytes * plan.width / runs / replay::bands;
    auto layout = cpu::Layout::low_memory(threads);
    auto const shift = 2 * layout.k - layout.bucket_bits;
    auto const bins_per_band = layout.buckets / replay::bands;
    auto const bins = layout.buckets / replay::tiles;
    std::vector<cpu::detail::SortedRun> saved(runs - 1, cpu::detail::SortedRun(layout.buckets));
    cpu::detail::Work work(layout.lanes, check);
    uint64_t retained = 0, previous = 0;
    std::vector<size_t> ends(bins + 1), offsets(bins + 1);
    std::unique_ptr<uint64_t[]> merged;
    return read_replay(generate, plan, check, [&](unsigned run, unsigned band, auto values, uint64_t count) {
        if (!band && count > layout.bound - previous)
            throw std::length_error("GPU replay exceeds the fragment limit");
        if (run + 1 != runs) {
            if (!band) previous += count;
            if (band % plan.width == 0) retained = layout.buckets * sizeof(SortedBin);
            save_replay_band(layout, band, values, saved[run], retained, allowance);
            return;
        }
        // The last run supplies a sorted tail and the exact member
        // size. Merge one complete chunk range at a time, including
        // bins for which only the earlier runs supplied any rows.
        if (!merged) merged = std::make_unique_for_overwrite<uint64_t[]>(replay::tile_rows);
        for (unsigned base = band * bins_per_band; base < (band + 1) * bins_per_band; base += bins) {
            auto const start = sorting ? ReplayClock::now() : ReplayClock::time_point{};
            for (unsigned i = 0; i < bins; ++i) {
                auto const end = uint64_t(base + i + 1) << shift;
                ends[i + 1] = std::lower_bound(values.begin() + ends[i], values.end(), end) - values.begin();
                offsets[i + 1] = offsets[i] + ends[i + 1] - ends[i];
                for (auto const& prior : saved) offsets[i + 1] += prior[base + i].count;
            }
            if (offsets.back() > replay::tile_rows) throw std::length_error("GPU replay exceeds the writer window");
            work.parallel(bins, [&](unsigned, size_t i) {
                auto const n = ends[i + 1] - ends[i];
                auto rows = std::span(merged.get() + offsets[i], offsets[i + 1] - offsets[i]);
                auto const first = rows.size() - n;
                if (n) std::copy_n(values.data() + ends[i], n, rows.data() + first);
                cpu::detail::merge_saved(saved, unsigned(base + i), shift, rows, first, work);
            });
            if (sorting) *sorting += ReplayClock::now() - start;
            if (offsets.back()) consume({merged.get(), offsets.back()}, previous + count);
            values = values.subspan(ends.back());
        }
    });
}

} // namespace

uint64_t replay::visit(Generate const& generate, Plan const& plan, std::function<void()> const& check, Consume const& consume)
{
    // The consumer owns the group codec team. Merge on the producing
    // thread so a waiting tile cannot be blocked by its own CPU lease.
    return visit_replay(generate, plan, 1, check, consume);
}

size_t write_replayed_plot_file(std::string const& filename, BatchEntry const& entry, replay::Plan const& plan,
    replay::Generate const& generate, unsigned threads, std::function<void()> const& check,
    PlotVisibleCallback const& on_visible, PlotStageTimes* stages)
{
    validate_batch_entry(entry);
    if (entry.k != 28) throw std::invalid_argument("GPU replay requires k28");
    constexpr uint64_t maximum = (uint64_t{1} << 56) - 1;
    ReplayClock::duration sorting{};
    auto const measure = stages || plot_runtime_options().phase_timing;
    auto visit = [&](ConsumeWindow const& consume) {
        visit_replay(generate, plan, threads, check, [&](auto tile, uint64_t) { consume(tile); },
                     measure ? &sorting : nullptr);
    };
    return write_plot_file(filename, {}, {visit, maximum, true, &sorting}, entry, threads, check, on_visible, stages);
}

namespace {
struct ProofCheck {
    uint16_t member;
    std::span<QualityChain const> chains;
};

void verify_chains(PlotGroupParams const& group, std::array<uint8_t, 32> const& challenge,
                   ProofCheck check, unsigned lanes, VerifyCandidateSearch& search)
{
    auto const params = group.get_plot_params_for_index(check.member);
    Solver solver(params, lanes);
    Solver::CandidateFilter const filter = [&](std::span<uint32_t const> mask, unsigned shift,
        std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes) {
        return search.filter(params.get_plot_id().span(), params.get_k(), shift, mask, xs, hashes);
    };
    ProofFragmentCodec codec(params);
    ProofValidator validator(group, check.member);
    for (auto const& chain : check.chains) {
        check_plot_cancelled();
        std::array<uint32_t, TOTAL_T1_PAIRS_IN_PROOF> x_bits{};
        size_t index = 0;
        for (auto fragment : chain.chain_links)
            for (auto x : codec.get_x_bits_from_proof_fragment(fragment)) x_bits.at(index++) = x;
        bool valid = false;
        for (auto const& proof : solver.solve(x_bits, {}, filter)) {
            check_plot_cancelled();
            auto const links = validator.validate_full_proof(proof, challenge);
            if (links && *links == chain.chain_links) { valid = true; break; }
        }
        if (!valid) throw std::runtime_error("Quality chain has no valid full proof");
    }
}

} // namespace

VerifyResult verify_plot_file(std::string const& filename, size_t n_trials, bool full, VerifyDevices const& devices,
                              VerifyProgress const& progress)
try
{
    VerifyResult res;
    if (n_trials == 0 || cancel_requested()) return res;
    namespace io = group_grow::file_io;
    auto const path = plot_storage_path(filename);
    // A single-file check follows links. Check the target again after the
    // sample, since the reader can finish on a file that has been replaced.
    auto inspect = [&](io::Stat& info) {
#ifdef _WIN32
        return io::inspect_link(io::resolved_path(path), &info, io::FileUse::ordinary);
#else
        return io::inspect_path(path, &info);
#endif
    };
    io::Stat before{};
    if (inspect(before)) {
        if (errno == ENOENT || errno == ENOTDIR)
            throw std::runtime_error("Plot file not found: " + filename);
        throw std::filesystem::filesystem_error("inspect plot file", path, {errno, std::generic_category()});
    }
    if (!io::is_regular(before.st_mode))
        throw std::runtime_error("Expected a regular plot file: " + filename);
    std::unique_ptr<GroupProver> group;
    std::unique_ptr<Prover> raw;
    auto const storage = io::path_text(path);
    try {
        if (before.st_size >= io::Offset(sizeof(PlotGroupFile::Header))) {
            group = std::make_unique<GroupProver>(storage);
            auto& file = group->getPlotGroup();
            res.member_count = file.getInfo().group_size;
            file.setChunkLocator(verification_detail::GroupProofIndex(file, UINT64_MAX, [] {
                if (cancel_requested()) throw PlotInterrupted();
            }));
        }
    } catch (PlotInterrupted const&) {
        return res;
    } catch (std::system_error const&) {
        throw;
    } catch (std::bad_alloc const&) {
        throw VerifyResourcesUnavailable("Not enough RAM to read the plot index. Free memory and retry: " + filename);
    } catch (std::exception const& error) {
        if (group) throw std::runtime_error("Cannot check the group index of " + filename + ": " + error.what());
    }
    if (!group) {
        // Raw files and ordinary groups have distinct magic bytes. Preserve
        // the raw reader even for files with a nonstandard extension.
        bool const valid = valid_raw_structure(path, before.st_size, nullptr, true);
        if (cancel_requested()) return res;
        if (!valid) {
            std::ifstream input(path, std::ios::binary);
            if (!input)
                throw std::runtime_error("Cannot open plot for reading: " + filename);
            input.exceptions(std::ios::badbit);
            // Consult the prefix only after both supported readers decline
            // the file. Never apply this version's layout to a different one.
            char magic[4];
            uint8_t version;
            if (input.read(magic, sizeof(magic)) && input.read(reinterpret_cast<char*>(&version), 1)) {
                bool const grouped = std::string_view(magic, sizeof(magic)) == PlotGroupFile::MAGIC_STR;
                bool const raw_file = !std::memcmp(magic, PlotFile::MAGIC, sizeof(magic));
                auto const supported = grouped ? PlotGroupFile::FORMAT_VERSION : PlotFile::FORMAT_VERSION;
                if ((grouped || raw_file) && version != supported)
                    throw VerifyUnsupportedFormat("The " + std::string(grouped ? "group" : "raw plot") +
                        " header reports version " + std::to_string(version) + ". This build reads version " +
                        std::to_string(supported) + ". Keep the file and check it with a compatible build: " + filename);
            }
            throw std::runtime_error("Invalid, obsolete, or truncated plot header/chunk layout: " + filename);
        }
        raw = std::make_unique<Prover>(storage);
        res.member_count = 1;
        res.first_member = raw->getPlotProofParams().get_plot_index();
    }
    bool const grouped = bool(group);
    auto const group_params = grouped ? group->getPlotGroup().getGroupProofParams() : raw->getGroupParams();

    auto const first = group_params.get_plot_params_for_index(0);
    std::copy_n(first.get_plot_id().span().begin(), res.member_zero_id.size(), res.member_zero_id.begin());

    std::vector<size_t> member_proofs(res.member_count);
    size_t sampled = 0;
    if (progress) progress(0, 0, res.member_count);
    std::optional<VerifyCandidateSearch> candidate_search;
    if (full) {
        try {
            candidate_search.emplace(devices, res);
        } catch (PlotInterrupted const&) {
            return res;
        }
    }
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<uint64_t> dist;
    // Resolving the CPU quota can involve reading the entire mount table.
    // Follow live changes without repeating that walk for every member.
    unsigned lanes = 0, concurrency = 1;
    std::vector<ProofCheck> checks;
    std::chrono::steady_clock::time_point refresh{};
    for (size_t i = 0; i < n_trials; ++i) {
        if (cancel_requested()) return res;
        std::array<uint8_t, 32> challenge{};
        for (size_t j = 0; j < 32; j += 8) {
            uint64_t const v = dist(gen);
            std::memcpy(challenge.data() + j, &v, 8);
        }
        std::vector<PlotQualityChains> qualities;
        if (grouped) qualities = group->prove(challenge);
        else qualities.push_back({raw->prove(challenge), raw->getPlotProofParams().get_plot_index()});
        size_t count = 0;
        auto flush = [&] {
            candidate_search->check(checks.size(), lanes, [&](size_t i, unsigned threads, VerifyCandidateSearch& search) {
                verify_chains(group_params, challenge, checks[i], threads, search);
            });
            if (lanes == 1) concurrency = 1;
            checks.clear();
            if (progress && res.member_count > 1) progress(res.trials, sampled, res.member_count);
        };
        try {
            for (auto const& member : qualities) {
                check_plot_cancelled();
                if (member.quality_chains.empty()) continue;
                auto& found = member_proofs.at(size_t(member.plot_index) - res.first_member);
                count += member.quality_chains.size();
                if (!found) ++sampled;
                found += member.quality_chains.size();
                if (!full) continue;
                std::span<QualityChain const> chains = member.quality_chains;
                while (!chains.empty()) {
                    auto const now = std::chrono::steady_clock::now();
                    if (checks.empty() && (!lanes || now >= refresh)) {
                        lanes = std::max(1u, available_cpu_threads());
                        if (res.member_count > 1 && !candidate_search->uses_gpu())
                            concurrency = verification_detail::cpu_proof_concurrency(lanes, group_params.get_k(),
                                group_grow::profile_detail::available_memory());
                        refresh = now + std::chrono::seconds(1);
                    }
                    size_t const take = concurrency == 1 ? chains.size() : 1;
                    checks.push_back({member.plot_index, chains.first(take)});
                    chains = chains.subspan(take);
                    if (checks.size() == concurrency) flush();
                }
            }
            if (!checks.empty()) flush();
        } catch (PlotInterrupted const&) {
            return res;
        }
        ++res.trials;
        res.members_sampled = sampled;
        if (full && count) {
            res.full_proofs_validated += count;
            // A cancelled trial may already have advanced some member counts.
            // Commit the minimum with the other completed-trial totals.
            if (sampled == res.member_count)
                res.min_full_proofs_per_member = *std::min_element(member_proofs.begin(), member_proofs.end());
        }
        res.proofs_found += count;
        if (count) ++res.challenges_with_proof;
        if (progress) progress(res.trials, sampled, res.member_count);
    }
    io::Stat after{};
    if (inspect(after) || !io::same_file(before, after) || before.st_size != after.st_size ||
        !io::same_time(io::modified_time(before), io::modified_time(after)) ||
        !io::same_time(io::changed_time(before), io::changed_time(after)))
        throw std::runtime_error("Plot changed while checking it. Retry after publication: " + filename);
    return res;
}
catch (std::ios_base::failure const& error)
{
    throw std::runtime_error("Cannot read plot " + filename + ": " + error.what());
}
catch (std::bad_alloc const&)
{
    throw VerifyResourcesUnavailable("Not enough RAM to finish verification. Free memory and retry.");
}
catch (std::system_error const& error)
{
    if (!verification_detail::resource_shortage(error)) throw;
    throw VerifyResourcesUnavailable("The system could not provide enough memory or threads to verify the plot. "
        "Close other tasks or raise the process limit and retry.");
}

namespace {
uint64_t calibration_add(uint64_t left, uint64_t right)
{
    if (right > UINT64_MAX - left) throw std::runtime_error("calibration byte or timing count overflow");
    return left + right;
}
uint64_t calibration_product(uint64_t count, uint64_t width)
{
    if (width && count > UINT64_MAX / width) throw std::runtime_error("calibration allocation bound overflow");
    return count * width;
}
std::optional<uint64_t> calibration_cpu_now()
{
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!::GetThreadTimes(::GetCurrentThread(), &created, &exited, &kernel, &user)) return {};
    ULARGE_INTEGER k{}, u{}; k.LowPart = kernel.dwLowDateTime; k.HighPart = kernel.dwHighDateTime;
    u.LowPart = user.dwLowDateTime; u.HighPart = user.dwHighDateTime;
    return calibration_product(calibration_add(k.QuadPart, u.QuadPart), 100);
#elif defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec value{};
    if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) || value.tv_sec < 0 || value.tv_nsec < 0) return {};
    return calibration_add(calibration_product(uint64_t(value.tv_sec), 1000000000), uint64_t(value.tv_nsec));
#else
    return {};
#endif
}
template <typename Operation>
uint64_t calibration_measure(ReaderCalibrationPhase& phase, Operation&& operation)
{
    auto const cpu_begin = calibration_cpu_now();
    auto const begin = std::chrono::steady_clock::now();
    operation();
    auto const wall = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - begin).count());
    auto const cpu_end = calibration_cpu_now();
    ++phase.calls; phase.wall_ns = calibration_add(phase.wall_ns, wall);
    phase.max_wall_ns = std::max(phase.max_wall_ns, wall);
    if (!cpu_begin || !cpu_end || *cpu_end < *cpu_begin) phase.cpu_measured = false;
    else
    {
        auto const cpu = *cpu_end - *cpu_begin;
        phase.cpu_ns = calibration_add(phase.cpu_ns, cpu); phase.max_cpu_ns = std::max(phase.max_cpu_ns, cpu);
    }
    return wall;
}
PlotGroupFile open_group_file(std::string const& filename)
{
    return PlotGroupFile::open(group_grow::file_io::path_text(plot_storage_path(filename)));
}
bool valid_group_structure(std::string const& filename, BatchEntry const* expected, uint64_t size)
{
    if (expected && size < sizeof(PlotGroupFile::Header) + expected->memo.size()) return false;
    bool opened = false;
    try {
        auto file = open_group_file(filename);
        opened = true;
        if (expected && (file.getInfo().memo_length != expected->memo.size() ||
            !group_identity_matches(file.getInfo(), *expected, file.readMemo()))) return false;
        (void)verification_detail::GroupProofIndex(file, UINT64_MAX, {});
        return true;
    } catch (std::system_error const&) {
        throw;
    } catch (std::invalid_argument const&) {
        return false;
    } catch (std::runtime_error const&) {
        if (!expected || opened) return false;
        // The reference reader reports both open failure and invalid header
        // as runtime_error. Only a readable, rejected header permits repair.
        std::ifstream in(plot_storage_path(filename), std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        PlotGroupFile::Header header{};
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (header.magic == PlotGroupFile::MAGIC && header.version == PlotGroupFile::FORMAT_VERSION &&
            header.group_size && header.chunk_index_offset < size) throw;
        return false;
    }
}
uint64_t proof_reader_memory(uint64_t index_memory, uint64_t largest_chunk, uint16_t members)
{
    auto const sets = calibration_product(NUM_CHALLENGE_SETS, calibration_add(
        calibration_product(largest_chunk, 24),
        calibration_product(members, sizeof(std::vector<ProofFragment>))));
    return calibration_add(1024 * 1024, calibration_add(index_memory, sets));
}
} // namespace

void check_plot_file_structure_bounded(std::string const& filename, uint64_t memory_bytes,
    std::function<void()> const& check_cancelled)
{
    if (!memory_bytes) throw std::invalid_argument("invalid structural plot verification memory cap");
    if (check_cancelled) check_cancelled();
    auto file = open_group_file(filename);
    (void)verification_detail::GroupProofIndex(file, memory_bytes, check_cancelled);
}

VerifyResult verify_plot_file_bounded(std::string const& filename, BoundedVerifyBudget const& budget,
    uint64_t memory_bytes, std::function<void()> const& check_cancelled, unsigned cpu_threads)
{
    if (!budget.max_challenges || !budget.full_proofs || budget.full_proofs > budget.max_challenges)
        throw std::invalid_argument("invalid bounded plot verification challenge or solve budget");
    if (check_cancelled) check_cancelled();
    GroupProver group(group_grow::file_io::path_text(plot_storage_path(filename)));
    auto& file = group.getPlotGroup();
    verification_detail::GroupProofIndex verified(file, memory_bytes, check_cancelled);
    if (proof_reader_memory(verified.memory_bytes(), verified.largest_chunk_bytes(), file.getInfo().group_size) > memory_bytes)
        throw std::runtime_error("group reader buffers exceed the worker memory cap");
    file.setChunkLocator(std::move(verified));
    auto const params = file.getGroupProofParams();
    std::random_device entropy;
    std::mt19937_64 random(entropy());
    auto result = verification_detail::sample(budget, random,
        [&](auto const& challenge) { return group.prove(challenge); },
        [&](auto const& challenge, auto const& member, auto const& chain)
        {
            auto const member_params = params.get_plot_params_for_index(member.plot_index);
            ProofFragmentCodec codec(member_params);
            std::array<uint32_t, TOTAL_T1_PAIRS_IN_PROOF> x_bits{};
            size_t index = 0;
            for (auto fragment : chain.chain_links)
                for (auto x : codec.get_x_bits_from_proof_fragment(fragment)) x_bits.at(index++) = x;
            if (index != x_bits.size()) throw std::runtime_error("Sampled quality chain has an invalid proof width");
            if (check_cancelled) check_cancelled();
            Solver solver(member_params, cpu_threads ? cpu_threads : std::max(1u, available_cpu_threads()));
            ProofValidator validator(params, member.plot_index);
            for (auto const& proof : solver.solve(x_bits)) {
                if (check_cancelled) check_cancelled();
                auto const links = validator.validate_full_proof(proof, challenge);
                if (links && *links == chain.chain_links) return;
            }
            throw std::runtime_error("Sampled quality chain has no valid full proof");
        }, check_cancelled);
    result.member_count = file.getInfo().group_size;
    return result;
}

ReaderCalibrationResult calibrate_plot_reader(std::string const& filename, uint64_t samples,
    uint64_t memory_bytes, std::function<void()> const& check_cancelled)
{
    if (!samples || samples > 1024 || !memory_bytes)
        throw std::invalid_argument("invalid reader calibration sample count or memory cap");
    auto require = [](bool condition, char const* message)
    { if (!condition) throw std::runtime_error(message); };
    auto room = [&](uint64_t bytes)
    { require(bytes <= memory_bytes && bytes <= SIZE_MAX, "reader calibration buffers exceed the worker memory cap"); };
    auto check = [&] { if (check_cancelled) check_cancelled(); };
    check(); ReaderCalibrationResult result;
    std::optional<verification_detail::GroupProofIndex> index;
    calibration_measure(result.index_probe, [&]
    {
        auto file = open_group_file(filename);
        index.emplace(file, memory_bytes, check_cancelled);
        auto const& info = file.getInfo();
        result.k = info.k; result.strength = info.strength; result.members = info.group_size;
        result.chunks = file.getChunkCount(); result.index_bytes = info.chunk_index_compressed_size;
        result.largest_chunk_bytes = index->largest_chunk_bytes();
    });
    result.index_probe.logical_requested_bytes = calibration_add(sizeof(PlotGroupFile::Header), result.index_bytes);
    // Preserve the reference reader's cold and retained measurements. The
    // independent storage probe keeps its own validated, packed index.
    auto const reference_memory = calibration_add(result.index_bytes, calibration_product(result.chunks, sizeof(uint64_t)));
    room(proof_reader_memory(calibration_add(index->memory_bytes(), reference_memory),
        result.largest_chunk_bytes, result.members));
    std::vector<uint8_t> transfer(65536);
    auto const path = plot_storage_path(filename);
    auto const storage_name = group_grow::file_io::path_text(path);
    std::ifstream storage(path, std::ios::binary);
    storage.exceptions(std::ios::failbit | std::ios::badbit);
    std::mt19937_64 fresh_random(0), retained_random(1);
    auto next_challenge = [](std::mt19937_64& random)
    {
        std::array<uint8_t, 32> value{};
        for (size_t i = 0; i < value.size(); i += sizeof(uint64_t))
        { auto const word = random(); std::memcpy(value.data() + i, &word, sizeof(word)); }
        return value;
    };
    // At most 16 KiB of samples inside the fixed worker reservation.
    std::vector<uint64_t> fresh_times(samples), distinct_times(samples);
    uint64_t const range_per_chunk = uint64_t(1) << (result.k + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
    auto requested_bytes = [&](auto const& selected)
    {
        uint64_t requested = 0;
        for (auto const& range : selected.fragment_set_ranges)
        {
            require(range.end >= range.start, "invalid calibration challenge range");
            auto const first = range.start / range_per_chunk, last = range.end / range_per_chunk;
            require(last < result.chunks, "calibration challenge range exceeds plot");
            for (auto chunk = first; chunk <= last; ++chunk)
            {
                auto const [offset, end] = (*index)(chunk);
                requested = calibration_add(requested, end - offset);
            }
        }
        return requested;
    };
    for (uint64_t sample = 0; sample < samples; ++sample)
    {
        check();
        auto const challenge = next_challenge(fresh_random);
        std::unique_ptr<GroupProver> prover;
        auto const open_ns = calibration_measure(result.fresh_open, [&] { prover = std::make_unique<GroupProver>(storage_name); });
        result.fresh_open.logical_requested_bytes = calibration_add(result.fresh_open.logical_requested_bytes, sizeof(PlotGroupFile::Header));
        auto const params = prover->getPlotGroup().getGroupProofParams();
        auto const selected = ChallengeSetSelector::selectChallengeSets(params, challenge);
        auto const requested = requested_bytes(selected);
        std::vector<PlotQualityChains> qualities;
        fresh_times[sample] = calibration_add(open_ns, calibration_measure(result.first_lookup, [&] { qualities = prover->prove(challenge); }));
        result.first_lookup.logical_requested_bytes = calibration_add(result.first_lookup.logical_requested_bytes,
            calibration_add(requested, result.index_bytes));
        qualities.clear(); qualities.shrink_to_fit();
        check();
        calibration_measure(result.retained_lookup, [&] { qualities = prover->prove(challenge); });
        result.retained_lookup.logical_requested_bytes = calibration_add(result.retained_lookup.logical_requested_bytes, requested);
        for (auto const& member : qualities) result.quality_chains = calibration_add(result.quality_chains, member.quality_chains.size());
        qualities.clear(); qualities.shrink_to_fit();
        check();
        auto const distinct = next_challenge(retained_random);
        auto const distinct_bytes = requested_bytes(ChallengeSetSelector::selectChallengeSets(params, distinct));
        distinct_times[sample] = calibration_measure(result.distinct_lookup, [&] { qualities = prover->prove(distinct); });
        result.distinct_lookup.logical_requested_bytes = calibration_add(result.distinct_lookup.logical_requested_bytes, distinct_bytes);
        qualities.clear(); qualities.shrink_to_fit(); prover.reset();
        result.logical_lookup_bytes = calibration_add(result.logical_lookup_bytes,
            calibration_add(calibration_product(requested, 2), distinct_bytes));
        // Independent read-only storage observations retain repeated requests
        // across ranges. OS caching is deliberately left uncontrolled.
        for (auto const& range : selected.fragment_set_ranges)
        {
            auto const first = range.start / range_per_chunk, last = range.end / range_per_chunk;
            for (auto chunk = first; chunk <= last; ++chunk)
            {
                check(); auto const [offset, end] = (*index)(chunk);
                calibration_measure(result.storage_reads, [&]
                {
                    storage.seekg(std::streamoff(offset));
                    for (auto remaining = end - offset; remaining;)
                    {
                        auto const bytes = std::min<uint64_t>(remaining, transfer.size());
                        storage.read(reinterpret_cast<char*>(transfer.data()), std::streamsize(bytes)); remaining -= bytes;
                    }
                });
                result.storage_bytes = calibration_add(result.storage_bytes, end - offset);
                result.storage_reads.logical_requested_bytes = result.storage_bytes;
            }
        }
        ++result.samples;
    }
    auto distribution = [](std::vector<uint64_t>& times)
    {
        std::sort(times.begin(), times.end());
        auto rank = [&](size_t percent) { return times[(times.size() * percent - 1) / 100]; };
        return ReaderCalibrationLatency{rank(50), rank(95), rank(99), times.back()};
    };
    result.fresh_latency = distribution(fresh_times); result.distinct_latency = distribution(distinct_times);
    check(); return result;
}

std::vector<uint64_t> read_plot_file_fragments(std::string const& filename)
{
    auto const path = plot_storage_path(filename);
    auto const storage = group_grow::file_io::path_text(path);
    if (valid_group_structure(filename, nullptr)) {
        auto group = PlotGroupFile::open(storage);
        if (group.getInfo().group_size != 1)
            throw std::invalid_argument("flat fragment reads require a single-plot group");
        auto data = group.readProofsInRange({0, (1ull << (2 * group.getInfo().k)) - 1});
        return std::move(data.front());
    }
    if (!valid_raw_structure(path, std::filesystem::file_size(path), nullptr))
        throw std::runtime_error("Invalid raw plot layout: " + filename);
    PlotFile::PlotFileContents contents = PlotFile::readAllChunkedData(storage);
    std::vector<uint64_t> flat;
    size_t total = 0;
    for (auto const& chunk : contents.data.proof_fragments_chunks) total += chunk.size();
    flat.reserve(total);
    for (auto const& chunk : contents.data.proof_fragments_chunks) {
        flat.insert(flat.end(), chunk.begin(), chunk.end());
    }
    return flat;
}

std::vector<uint64_t> native_cpu_fragments(uint8_t const* plot_id, uint8_t k, uint8_t strength,
    unsigned threads, uint64_t ram_bytes, std::function<void()> const& check)
{
    return cpu::generate(PlotProofParams::create_raw(PlotId(plot_id), k, strength), threads, ram_bytes, check);
}

std::vector<uint64_t> run_cpu_plotter_to_fragments(
    uint8_t const* plot_id_32,
    uint8_t k,
    uint8_t strength,
    uint8_t testnet,
    bool    verbose)
{
    if (testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    auto const params = PlotProofParams::create_raw(PlotId(plot_id_32), k, strength);
    struct CancelProgress final : IProgressSink {
        bool on_event(ProgressEvent const&) noexcept override { return !cancel_requested(); }
    } progress;
    Plotter::Options opts{};
    opts.validate = false;
    opts.verbose  = verbose;
    opts.sink = &progress;
    Plotter plotter(params);
    PlotData plot = plotter.run(opts);
    check_plot_cancelled();
    return std::move(plot.t3_proof_fragments);
}

} // namespace pos2gpu
