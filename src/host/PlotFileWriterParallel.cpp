// PlotFileWriterParallel.cpp — body of the parallel plot writer + CPU
// plotter wrapper.
//
// This is the SOLE TU in pos2-gpu that includes pos2-chip's plot/* and
// pos/ProofParams.hpp headers. That chain transitively pulls in
// pos/aes/soft_aes.hpp, which defines `soft_aesenc` / `soft_aesdec`
// without `inline`. If more than one TU saw those definitions, the
// final link would fail with multiple-definition errors. By keeping all
// pos2-chip-touching code here and exposing only a raw-byte / vector API
// to the rest of pos2-gpu, we sidestep the issue without patching
// pos2-chip.

#include "host/PlotParameters.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotOutputTemp.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/Cancel.hpp"
#include "host/CpuTables.hpp"
#include "host/NumaTopology.hpp"
#include "host/BoundedProofSampling.hpp"
#include "host/VerifyCandidateSearch.hpp"
#include "host/BatchPlotter.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"

#include "gpu/AsyncErrorLog.hpp"

#include "plot/ChunkCompression.hpp"
#include "plot/PlotData.hpp"
#include "plot/PlotFile.hpp"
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
#include <cmath>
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
// compression threads is fixed at the available logical CPU count regardless of
// N; concurrent writers' tasks simply queue and drain through the same
// workers (work-conserving — a lone writer still gets every core).
//
// Re-entrancy is safe: the BatchPlotter consumer threads that call
// write_plot_file_parallel() are not pool workers, and a single
// write_plot_file_parallel() call's two parallel regions (chunkify,
// then compress) run sequentially, never nested.
class WriterThreadPool {
public:
    static WriterThreadPool& instance() {
        static WriterThreadPool pool;
        return pool;
    }

    std::size_t size() const noexcept { return workers_.size(); }

    std::future<void> submit(std::function<void()> fn) {
        auto task = std::make_shared<std::packaged_task<void()>>(std::move(fn));
        std::future<void> fut = task->get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.emplace([task] { (*task)(); });
        }
        cv_.notify_one();
        return fut;
    }

private:
    WriterThreadPool() {
        unsigned const n = std::max(1u, available_cpu_threads());
        workers_.reserve(n);
        try {
            for (unsigned i = 0; i < n; ++i) workers_.emplace_back([this] { worker_loop(); });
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

// Chunk boundary table for the already-sorted fragment array. Chunk i
// covers value range [i*R, (i+1)*R) where R = range_per_chunk; a single
// O(N) sweep records where each chunk starts. The fragments themselves
// are NOT copied — ChunkCompressor::compressProofFragments takes a
// span, so each chunk is compressed straight out of the (often pinned)
// source buffer. The previous implementation materialised every chunk
// into its own std::vector first: a full extra pass over ~2 GB at k=28
// plus thousands of allocations, on the consumer thread that gates
// plot completion.
std::vector<std::size_t> chunk_boundaries_span(
    std::span<uint64_t const> t3_fragments, uint64_t range_per_chunk, uint64_t first_chunk)
{
    if (range_per_chunk == 0) {
        throw std::invalid_argument("range_per_chunk must be > 0");
    }
    if (t3_fragments.empty()) return {};

    uint64_t const max_value = t3_fragments.back();
    if (t3_fragments.front() < first_chunk * range_per_chunk || max_value < t3_fragments.front())
        throw std::invalid_argument("proof fragments must be sorted");
    std::size_t const num_spans = static_cast<std::size_t>(max_value / range_per_chunk + 1 - first_chunk);

    std::vector<std::size_t> boundaries(num_spans + 1);
    boundaries[0] = 0;
    std::size_t ci          = 0;
    uint64_t    chunk_end   = (first_chunk + 1) * range_per_chunk;
    std::size_t const N     = t3_fragments.size();
    for (std::size_t i = 0; i < N; ++i) {
        if (t3_fragments[i] > max_value || (i && t3_fragments[i] < t3_fragments[i - 1]))
            throw std::invalid_argument("proof fragments must be sorted");
        while (t3_fragments[i] >= chunk_end) {
            boundaries[++ci] = i;
            chunk_end += range_per_chunk;
        }
    }
    for (std::size_t c = ci + 1; c <= num_spans; ++c) boundaries[c] = N;
    return boundaries;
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
    if (!read(magic, 4) || std::memcmp(magic, "pos2", 4) != 0 ||
        !read(&version, 1) || version != PlotFile::FORMAT_VERSION ||
        !read(id.data(), id.size()) || !read(&k, 1) || !read(&strength, 1) ||
        !read(&index, sizeof(index)) || !read(&group, 1) || !read(&memo_size, 1)) return false;
    if (!supported_plot_parameters(k, strength)) return false;
    std::vector<uint8_t> memo(memo_size);
    if (memo_size && !read(memo.data(), memo.size())) return false;
    return !expected || (expected->raw && id == expected->group_id && k == expected->k &&
        strength == expected->strength && index == expected->plot_index &&
        group == expected->collection && memo == expected->memo);
}

bool valid_raw_structure(std::string const& filename, BatchEntry const* expected, bool interruptible = false)
{
    std::error_code ec;
    auto const path = plot_storage_path(filename);
    uint64_t const size = std::filesystem::file_size(path, ec);
    if (ec || size < 51) return false;
    std::ifstream in(path, std::ios::binary);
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

bool valid_group_structure(std::string const& filename, BatchEntry const* expected);

bool group_identity_matches(PlotGroupFile::Header const& header, BatchEntry const& entry,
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

bool valid_plot_structure(std::string const& filename, BatchEntry const* expected)
{
    return valid_group_structure(filename, expected) || valid_raw_structure(filename, expected);
}

// Same table as upstream PlotGroupFile::createFSECTable and the existing
// contrib group assembler. A compression task owns its table and buffers.
auto group_compression_table()
{
    std::array<short, 256> norm{};
    std::array<double, 178> weights{};
    double total = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = std::exp(-double(i) / 256.0);
        total += weights[i];
    }
    int assigned = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        norm[i] = std::max(short(1), short(weights[i] / total * 2048 + 0.5));
        assigned += norm[i];
    }
    norm[0] += short(2048 - assigned);
    std::unique_ptr<FSE_CTable, decltype(&POS2_FSE_freeCTable)> table(
        POS2_FSE_createCTable(177, 11), POS2_FSE_freeCTable);
    if (!table || POS2_FSE_isError(POS2_FSE_buildCTable(table.get(), norm.data(), 177, 11)))
        throw std::runtime_error("cannot build group compression table");
    return table;
}

void compress_group_chunk(std::vector<uint8_t>& output, std::span<uint64_t const> fragments,
    uint64_t start, uint8_t k, FSE_CTable const* table,
    std::vector<uint8_t>& high, std::vector<uint8_t>& ans, std::vector<uint64_t>& low)
{
    if (fragments.empty()) throw std::invalid_argument("group chunk has no proof fragments");
    high.clear();
    low.clear();
    // A delta stays within one chunk, so its upper part fits in a 32-bit word.
    static_assert(PlotGroupFile::PROOFS_PER_CHUNK_BITS + 8 <= 32);
    uint32_t const low_bits = k - 8;
    uint64_t const low_mask = (1ull << low_bits) - 1;
    uint64_t previous = start, packed_word = 0;
    uint32_t packed_bits = 0;
    bool first = true;
    for (auto fragment : fragments) {
        if (!first && fragment == previous) continue;
        first = false;
        auto const delta = fragment - previous;
        previous = fragment;
        auto const upper = uint32_t(delta >> low_bits);
        auto const quotient = upper / 178;
        uint32_t const width = quotient + 1 + low_bits;
        if (width > 64)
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
    size_t const low_bytes = low.size() * sizeof(uint64_t) + (packed_bits + 7) / 8;
    if (packed_bits) low.push_back(packed_word);
    ans.resize(POS2_FSE_compressBound(high.size()));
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
    auto const boundaries = chunk_boundaries_span(t3_fragments, range_per_chunk, first_chunk);
    uint64_t const range_chunks = boundaries.size() - 1;
    uint64_t const tasks_n = std::min<uint64_t>(thread_count, range_chunks);
    uint64_t const chunks_per_task = (range_chunks + tasks_n - 1) / tasks_n;
    std::vector<std::vector<uint8_t>> compressed(tasks_n);
    {
        auto& pool = WriterThreadPool::instance();
        std::vector<std::future<void>> tasks;
        tasks.reserve(tasks_n);
        // Also drain already-submitted work if a later submission throws.
        struct Drain {
            std::vector<std::future<void>>& tasks;
            ~Drain() { for (auto& task : tasks) if (task.valid()) task.wait(); }
        } drain{tasks};
        for (uint64_t task = 0, begin = 0; begin < range_chunks;
             ++task, begin += chunks_per_task) {
            auto const end = std::min(begin + chunks_per_task, range_chunks);
            tasks.emplace_back(pool.submit([&, task, begin, end] {
                auto& output = compressed[task];
                output.reserve((boundaries[end] - boundaries[begin]) * (k + 2) / 8
                    + (end - begin) * 8);
                auto table = raw ? decltype(group_compression_table())(
                    nullptr, POS2_FSE_freeCTable) : group_compression_table();
                std::vector<uint8_t> high, ans;
                std::vector<uint64_t> low;
                for (uint64_t i = begin; i < end; ++i) {
                    if (check_cancelled && (i - begin) % 256 == 0) check_cancelled();
                    auto const fragments = t3_fragments.subspan(boundaries[i],
                        boundaries[i + 1] - boundaries[i]);
                    auto const offset = output.size();
                    if (raw) {
                        auto const chunk = ChunkCompressor::compressProofFragments(
                            fragments, (first_chunk + i) * range_per_chunk, k - PlotFile::MINUS_STUB_BITS);
                        uint64_t const size = chunk.size();
                        auto const* bytes = reinterpret_cast<uint8_t const*>(&size);
                        output.insert(output.end(), bytes, bytes + sizeof(size));
                        output.insert(output.end(), chunk.begin(), chunk.end());
                    } else {
                        compress_group_chunk(output, fragments, (first_chunk + i) * range_per_chunk,
                            k, table.get(), high, ans, low);
                    }
                    chunk_sizes[first_chunk + i] = output.size() - offset;
                }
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
    if (io::inspect_link(filename, &file, io::FileUse::ordinary) || !io::is_regular(file.st_mode) ||
        !valid_plot_structure(filename, &expected)) return false;
    if (observed) *observed = file;
    return true;
}

void check_plot_destination(std::string const& filename, BatchEntry const& expected)
{
    group_grow::file_io::Stat held{};
    (void)open_plot_destination(filename, expected, false, held);
}

static size_t write_plot_file(
    std::string const& filename,
    std::span<uint64_t const> t3_fragments,
    cpu::FragmentBuckets* buckets,
    BatchEntry const& entry,
    unsigned thread_count,
    std::function<void()> const& check_cancelled,
    PlotVisibleCallback const& on_visible, PlotStageTimes* stages)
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
    const auto maximum = buckets ? buckets->maximum() : t3_fragments.empty() ? 0 : t3_fragments.back();
    if ((buckets ? !buckets->size() : t3_fragments.empty()) || (maximum >> (2 * k)))
        throw std::invalid_argument("empty plot or proof fragment exceeds the plot's bit width");

    using Clock = std::chrono::steady_clock;
    bool const report = plot_runtime_options().phase_timing;
    bool const timing = report || stages;
    auto const now = [timing] { return timing ? Clock::now() : Clock::time_point{}; };
    if (thread_count == 0)
        thread_count = static_cast<unsigned>(WriterThreadPool::instance().size());
    uint64_t const range_per_chunk = 1ull << (k + (entry.raw
        ? PlotFile::CHUNK_SPAN_RANGE_BITS : PlotGroupFile::PROOFS_PER_CHUNK_BITS));
    uint64_t const num_chunks = maximum / range_per_chunk + 1;
    if (!entry.raw && num_chunks != PlotGroupFile::getChunkCountForK(k))
        throw std::invalid_argument("incomplete group fragment range");
    auto const phase_begin = now();
    std::vector<uint64_t> chunk_sizes(num_chunks);
    Clock::duration compression{}, export_sort{};
    std::vector<std::vector<uint8_t>> compressed;
    if (!buckets) {
        compressed = compress_plot_chunks(t3_fragments, 0, range_per_chunk, k, entry.raw,
                                          thread_count, chunk_sizes, check_cancelled);
        if (timing) compression = Clock::now() - phase_begin;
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
    auto write_payload = [&](auto const& compressed) {
        for (auto const& chunk : compressed) {
            if (check_cancelled) check_cancelled();
            write(chunk.data(), chunk.size());
        }
    };
    // Raw v2 stores its offsets before the payload. A group stores its index
    // at the end and its index position in the header. Reserve only the prefix
    // in the exclusive temporary file while CPU sort windows are consumed.
    const auto prefix = entry.raw ? 51 + memo.size() + num_chunks * sizeof(uint64_t)
                                  : sizeof(PlotGroupFile::Header) + memo.size();
    auto seek_prefix = [&](long position) {
        if (std::fseek(temporary.file, position, SEEK_SET))
            throw std::system_error(errno, std::generic_category(), "seek " + temporary.path);
    };
    if (buckets) {
        seek_prefix(long(prefix)); // At most one raw offset per 2^16 expected fragments.
        uint64_t first_chunk = 0;
        auto const before_windows = now();
        Clock::duration drains{};
        buckets->visit(buckets->window_bins(range_per_chunk), check_cancelled, [&](auto window) {
            auto const begin = now();
            auto parts = compress_plot_chunks(window, first_chunk, range_per_chunk, k, entry.raw,
                                              thread_count, chunk_sizes, check_cancelled);
            if (timing) compression += Clock::now() - begin;
            first_chunk = window.back() / range_per_chunk + 1;
            write_payload(parts);
            if (timing) drains += Clock::now() - begin;
        });
        if (timing) export_sort = Clock::now() - before_windows - drains;
    }
    uint8_t const strength = uint8_t(entry.strength);
    uint8_t const collection = uint8_t(entry.collection);
    uint8_t const memo_size = uint8_t(memo.size());
    BitWriter group_index;
    if (!entry.raw) {
        auto const begin = now();
        gsz_encode(chunk_sizes, 1, group_index);
        if (timing) compression += Clock::now() - begin;
        if (buckets) {
            auto const bytes = group_index.asBytes();
            write(bytes.data(), bytes.size());
        }
    }
    if (buckets) seek_prefix(0);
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
        uint64_t offset = sizeof(PlotGroupFile::Header) + memo.size();
        for (auto size : chunk_sizes) offset += size;
        PlotGroupFile::Header const header{PlotGroupFile::MAGIC,
            PlotGroupFile::FORMAT_VERSION, PlotGroupId(entry.group_id),
            k, strength, 1, collection, offset, memo_size};
        write(&header, sizeof(header));
        write(memo.data(), memo.size());
    }
    if (!buckets) {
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
        stages->sort += std::chrono::duration<double>(export_sort).count();
        stages->publication = std::chrono::duration<double>(elapsed - export_sort - compression).count();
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
                << " written_bytes=" << bytes_written << " compression_ns=" << ns(compression)
                << " export_sort_ns=" << ns(export_sort) << " write_ns=" << ns(flush_begin - phase_begin - compression - export_sort)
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
    unsigned threads, std::function<void()> const& check, PlotVisibleCallback const& on_visible, PlotStageTimes* stages)
{
    validate_batch_entry(entry);
    return write_plot_file(filename, fragments, nullptr, entry, threads, check, on_visible, stages);
}

size_t write_cpu_plot_file(
    std::string const& filename, BatchEntry const& entry, unsigned threads, uint64_t ram_bytes,
    std::function<void()> const& check, PlotVisibleCallback const& on_visible, PlotStageTimes* stages)
{
    // A failed GPU setup can retry on this thread. These fragments are
    // generated from scratch, so keep the original queue's errors separate.
    ScopedAsyncErrors cpu_errors(std::make_shared<AsyncErrorLog>());
    validate_batch_entry(entry);
    auto const params = PlotProofParams::create_raw(PlotId(entry.plot_id.data()), uint8_t(entry.k), uint8_t(entry.strength));
    using Clock = std::chrono::steady_clock;
    auto const start = stages ? Clock::now() : Clock::time_point{};
    auto buckets = cpu::generate_buckets(params, threads, ram_bytes, check);
    if (stages) stages->generation = std::chrono::duration<double>(Clock::now() - start).count();
    unsigned const bits = entry.raw ? PlotFile::CHUNK_SPAN_RANGE_BITS : PlotGroupFile::PROOFS_PER_CHUNK_BITS;
    uint64_t const range = uint64_t{1} << (entry.k + bits);
    uint64_t const chunks = uint64_t{1} << (entry.k - bits);
    // In addition to the two 8-byte sort rows, reserve 64 bytes per window row
    // for concurrent low fields, high/FSE buffers and growing encoded output.
    // The persistent chunk sizes, window boundaries and encoded prefixes also
    // fit in the sort grant. Skew can instead use the ordinary whole-span writer.
    if (!buckets.fits_destination(chunks * 128, buckets.window_bins(range), 80)) {
        auto const sorting = stages ? Clock::now() : Clock::time_point{};
        auto fragments = buckets.collect(check);
        if (stages) stages->sort = std::chrono::duration<double>(Clock::now() - sorting).count();
        return write_plot_file(filename, fragments, nullptr, entry, threads, check, on_visible, stages);
    }
    return write_plot_file(filename, {}, &buckets, entry, threads, check, on_visible, stages);
}

VerifyResult verify_plot_file(std::string const& filename, size_t n_trials, bool full, VerifyDevices const& devices)
{
    VerifyResult res;
    if (n_trials == 0 || cancel_requested()) return res;
    auto const path = plot_storage_path(filename);
    auto const status = std::filesystem::status(path);
    if (!std::filesystem::exists(status))
        throw std::runtime_error("Plot file not found: " + filename);
    if (!std::filesystem::is_regular_file(status))
        throw std::runtime_error("Expected a regular plot file: " + filename);
    bool const grouped = valid_group_structure(filename, nullptr);
    bool const valid_structure = grouped || valid_raw_structure(filename, nullptr, true);
    if (cancel_requested()) return res;
    if (!valid_structure) {
        if (!std::ifstream(path, std::ios::binary))
            throw std::runtime_error("Cannot open plot for reading: " + filename);
        throw std::runtime_error("Invalid, obsolete, or truncated plot header/chunk layout: " + filename);
    }
    std::unique_ptr<GroupProver> group;
    std::unique_ptr<Prover> raw;
    auto const storage = group_grow::file_io::path_text(path);
    if (grouped) group = std::make_unique<GroupProver>(storage);
    else raw = std::make_unique<Prover>(storage);
    auto const group_params = grouped
        ? PlotGroupParams(group->getPlotGroup().getInfo().group_id,
            group->getPlotGroup().getInfo().k, group->getPlotGroup().getInfo().strength,
            group->getPlotGroup().getInfo().meta_group)
        : raw->getGroupParams();

    auto const first = group_params.get_plot_params_for_index(0);
    std::copy_n(first.get_plot_id().span().begin(), res.member_zero_id.size(), res.member_zero_id.begin());
    if (grouped) res.member_count = group->getPlotGroup().getInfo().group_size;
    else res.first_member = raw->getPlotProofParams().get_plot_index();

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
        for (auto const& member : qualities) {
            if (cancel_requested()) return res;
            count += member.quality_chains.size();
            if (!full || member.quality_chains.empty()) continue;
            auto const params = group_params.get_plot_params_for_index(member.plot_index);
            Solver solver(params, std::max(1u, available_cpu_threads()));
            Solver::CandidateFilter const filter = [&](std::span<uint32_t const> mask, unsigned shift,
                std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes) {
                return candidate_search->filter(params.get_plot_id().span(), params.get_k(), shift, mask, xs, hashes);
            };
            ProofFragmentCodec codec(params);
            ProofValidator validator(group_params, member.plot_index);
            for (auto const& chain : member.quality_chains) {
                if (cancel_requested()) return res;
                std::array<uint32_t, TOTAL_T1_PAIRS_IN_PROOF> x_bits{};
                size_t index = 0;
                for (auto fragment : chain.chain_links)
                    for (auto x : codec.get_x_bits_from_proof_fragment(fragment)) x_bits.at(index++) = x;
                bool valid = false;
                Solver::SolveResult proofs;
                try {
                    proofs = solver.solve(x_bits, {}, filter);
                } catch (PlotInterrupted const&) {
                    return res;
                }
                for (auto const& proof : proofs) {
                    if (cancel_requested()) return res;
                    auto const links = validator.validate_full_proof(proof, challenge);
                    if (links && *links == chain.chain_links) { valid = true; break; }
                }
                if (!valid) throw std::runtime_error("Quality chain has no valid full proof");
            }
        }
        ++res.trials;
        if (full) res.full_proofs_validated += count;
        res.proofs_found += count;
        if (count) ++res.challenges_with_proof;
    }
    return res;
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
struct CanonicalGroupIndex
{
    PlotGroupFile::Header header{};
    std::vector<uint64_t> offsets;
    uint64_t chunks = 0, index_bytes = 0, largest_chunk_bytes = 0;
};
CanonicalGroupIndex read_canonical_group_index(std::string const& filename, uint64_t memory_bytes,
    std::function<void()> const& check_cancelled, BatchEntry const* entry = nullptr)
{
    auto require = [](bool condition, char const* message)
    { if (!condition) throw std::runtime_error(message); };
    auto room = [&](uint64_t bytes)
    { require(bytes <= memory_bytes && bytes <= SIZE_MAX, "group index buffers exceed the worker memory cap"); };
    if (check_cancelled) check_cancelled();
    CanonicalGroupIndex index; auto& header = index.header; auto& offsets = index.offsets;
    constexpr uint64_t fixed_bytes = 1024 * 1024;
    auto const path = plot_storage_path(filename);
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    input.read(reinterpret_cast<char*>(&header), sizeof(header));
    require(header.magic == PlotGroupFile::MAGIC && header.version == PlotGroupFile::FORMAT_VERSION && header.group_size,
        "verification requires a complete ordinary v2 group");
    PlotProofParams::validate_input_args(header.k, header.strength);
    require(header.k >= 18 && header.k <= 28 && !(header.k & 1), "unsupported verification plot k");
    if (entry) {
        // A grown group still contains member zero of the original job.
        std::vector<uint8_t> memo(header.memo_length);
        input.read(reinterpret_cast<char*>(memo.data()), memo.size());
        require(group_identity_matches(header, *entry, memo),
            "group identity differs from the manifest");
    }
    uint64_t const begin = sizeof(header) + header.memo_length;
    auto const size = std::filesystem::file_size(path);

    index.chunks = PlotGroupFile::getChunkCountForK(header.k);
    require(header.chunk_index_offset >= begin && header.chunk_index_offset < size &&
        size - header.chunk_index_offset <= calibration_product(index.chunks, 16), "invalid group index bounds");
    index.index_bytes = size - header.chunk_index_offset;
    // Covers packed input, decoded offsets and canonical re-encoding's
    // vector growth, then the retained offsets beside the actual reader.
    room(calibration_add(fixed_bytes, calibration_add(index.index_bytes, calibration_product(index.chunks, 32))));
    std::vector<uint64_t> packed(size_t((index.index_bytes + 7) / 8));
    offsets.resize(size_t(index.chunks));
    input.seekg(std::streamoff(header.chunk_index_offset));
    input.read(reinterpret_cast<char*>(packed.data()), std::streamsize(index.index_bytes));
    BitReader bits(packed, size_t(index.index_bytes * 8));
    gsz_decode(offsets, header.group_size, bits);
    uint64_t end = begin;
    auto const expected = gsz_expected_for_g(header.group_size);
    unsigned const rice = unsigned(gsz_rice_k_for_g(header.group_size));
    require(rice < 63, "invalid group index parameter");
    for (auto bytes : offsets)
    {
        require(bytes && bytes <= header.chunk_index_offset - end, "group index does not cover payload");
        auto const magnitude = bytes < expected ? expected - bytes : bytes - expected;
        require((magnitude >> rice) <= 62 - rice, "group index code exceeds its bound");
        index.largest_chunk_bytes = std::max(index.largest_chunk_bytes, bytes); end += bytes;
    }
    require(end == header.chunk_index_offset, "group index does not cover payload");
    BitWriter canonical; gsz_encode(offsets, header.group_size, canonical);
    auto const encoded = canonical.asBytes();
    require(encoded.size() == index.index_bytes && std::equal(encoded.begin(), encoded.end(),
        reinterpret_cast<uint8_t const*>(packed.data())), "group plot has a noncanonical index or unfinished tail");
    uint64_t offset = begin;
    for (auto& bytes : offsets) { auto const next = offset + bytes; bytes = offset; offset = next; }
    if (check_cancelled) check_cancelled();
    return index;
}
bool valid_group_structure(std::string const& filename, BatchEntry const* expected)
{
    try { (void)read_canonical_group_index(filename, UINT64_MAX, {}, expected); return true; }
    catch (std::exception const&) { return false; }
}
} // namespace

void check_plot_file_structure_bounded(std::string const& filename, uint64_t memory_bytes,
    std::function<void()> const& check_cancelled)
{
    if (!memory_bytes) throw std::invalid_argument("invalid structural plot verification memory cap");
    (void)read_canonical_group_index(filename, memory_bytes, check_cancelled);
}

VerifyResult verify_plot_file_bounded(std::string const& filename, BoundedVerifyBudget const& budget,
    uint64_t memory_bytes, std::function<void()> const& check_cancelled, unsigned cpu_threads)
{
    if (!budget.max_challenges || !budget.full_proofs || budget.full_proofs > budget.max_challenges)
        throw std::invalid_argument("invalid bounded plot verification challenge or solve budget");
    if (check_cancelled) check_cancelled();
    // Release the shared structural probe before the reader allocates its index.
    {
        auto const index = read_canonical_group_index(filename, memory_bytes, check_cancelled);
        auto const index_memory = calibration_add(index.index_bytes, calibration_product(index.chunks, 32));
        auto const sets_memory = calibration_product(NUM_CHALLENGE_SETS, calibration_add(
            calibration_product(index.largest_chunk_bytes, 24),
            calibration_product(index.header.group_size, sizeof(std::vector<ProofFragment>))));
        if (calibration_add(1024 * 1024, calibration_add(index_memory, sets_memory)) > memory_bytes)
            throw std::runtime_error("group reader buffers exceed the worker memory cap");
    }
    GroupProver group(group_grow::file_io::path_text(plot_storage_path(filename)));
    auto const& info = group.getPlotGroup().getInfo();
    PlotGroupParams const params(info.group_id, info.k, info.strength, info.meta_group);
    std::random_device entropy;
    std::mt19937_64 random(entropy());
    return verification_detail::sample(budget, random,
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
    PlotGroupFile::Header header{};
    std::vector<uint64_t> offsets;
    constexpr uint64_t fixed_bytes = 1024 * 1024;
    calibration_measure(result.index_probe, [&]
    {
        auto index = read_canonical_group_index(filename, memory_bytes, check_cancelled);
        header = index.header; offsets = std::move(index.offsets);
        result.k = header.k; result.strength = header.strength; result.members = header.group_size;
        result.chunks = index.chunks; result.index_bytes = index.index_bytes; result.largest_chunk_bytes = index.largest_chunk_bytes;
    });
    result.index_probe.logical_requested_bytes = calibration_add(sizeof(header), result.index_bytes);
    // The same per-chunk encoded-size bound used by the reference verifier,
    // retained across every selected set. Chainer itself is bounded by the OS
    // worker cap/deadline, not by average or sampled fragment counts.
    auto const index_memory = calibration_add(result.index_bytes, calibration_product(result.chunks, 32));
    auto const sets_memory = calibration_product(NUM_CHALLENGE_SETS, calibration_add(
        calibration_product(result.largest_chunk_bytes, 24),
        calibration_product(header.group_size, sizeof(std::vector<ProofFragment>))));
    room(calibration_add(fixed_bytes, calibration_add(index_memory, sets_memory)));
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
    uint64_t const range_per_chunk = uint64_t(1) << (header.k + PlotGroupFile::PROOFS_PER_CHUNK_BITS);
    auto requested_bytes = [&](auto const& selected)
    {
        uint64_t requested = 0;
        for (auto const& range : selected.fragment_set_ranges)
        {
            require(range.end > range.start, "invalid calibration challenge range");
            auto const first = range.start / range_per_chunk, last = (range.end - 1) / range_per_chunk;
            require(last < result.chunks, "calibration challenge range exceeds plot");
            for (auto chunk = first; chunk <= last; ++chunk)
            {
                auto const end = chunk + 1 == result.chunks ? header.chunk_index_offset : offsets[size_t(chunk + 1)];
                requested = calibration_add(requested, end - offsets[size_t(chunk)]);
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
        result.fresh_open.logical_requested_bytes = calibration_add(result.fresh_open.logical_requested_bytes, sizeof(header));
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
            auto const first = range.start / range_per_chunk, last = (range.end - 1) / range_per_chunk;
            for (auto chunk = first; chunk <= last; ++chunk)
            {
                check(); auto const offset = offsets[size_t(chunk)];
                auto const end = chunk + 1 == result.chunks ? header.chunk_index_offset : offsets[size_t(chunk + 1)];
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
    auto const storage = group_grow::file_io::path_text(plot_storage_path(filename));
    if (valid_group_structure(filename, nullptr)) {
        auto group = PlotGroupFile::open(storage);
        if (group.getInfo().group_size != 1)
            throw std::invalid_argument("flat fragment reads require a single-plot group");
        auto data = group.readProofsInRange({0, (1ull << (2 * group.getInfo().k)) - 1});
        return std::move(data.front());
    }
    if (!valid_raw_structure(filename, nullptr))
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
