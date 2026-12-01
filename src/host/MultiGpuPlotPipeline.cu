// Native CUDA single-plot sharding. Each match bucket and Xs position is
// computed once. Radix-sorted key ranges are exchanged before the next table.
#include "host/MultiGpuPlotPipeline.hpp"

#include "gpu/AesGpu.cuh"
#include "gpu/CudaPeerAccess.hpp"
#include "gpu/T1Kernel.cuh"
#include "gpu/T2Kernel.cuh"
#include "gpu/T3Kernel.cuh"
#include "gpu/XsKernel.cuh"
#include "host/Cancel.hpp"
#include "host/PlotParameters.hpp"
#include "host/PoolSizing.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <future>
#include <memory>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <type_traits>
#include <vector>

namespace pos2gpu {
namespace {

cudaStream_t const stream = cudaStreamPerThread;

template<class T>
struct DeviceFree {
    int device = 0;
    void operator()(T* ptr) const noexcept
    {
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
        (void)cudaFree(ptr);
        if (previous != device) (void)cudaSetDevice(previous);
    }
};

template<class T>
using Buffer = std::unique_ptr<T, DeviceFree<T>>;

template<class T>
Buffer<T> allocate(size_t count)
{
    int device;
    check_cuda(cudaGetDevice(&device), "query shard allocation device");
    T* ptr = nullptr;
    if (count) check_cuda(cudaMalloc(&ptr, count * sizeof(T)), "allocate shard device buffer");
    return Buffer<T>(ptr, DeviceFree<T>{device});
}

void drain() { check_cuda(cudaStreamSynchronize(stream), "finish CUDA shard work"); }

// All receivers finish reading their inputs before a source buffer is recycled,
// including when another participant fails. Each logical rank owns one stream.
template<class Work>
void on_shards(std::vector<int> const& devices, Work&& work)
{
    check_plot_cancelled();
    std::map<int, std::mutex> physical;
    for (auto id : devices) physical.try_emplace(id);
    std::vector<std::future<void>> workers;
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        workers.emplace_back(std::async(std::launch::async, [&, rank] {
            // A virtual pair shares per-device constant memory, including the
            // T3 Feistel key written during prepare. Real GPUs work in parallel.
            std::lock_guard lock(physical.at(devices[rank]));
            bind_current_device(devices[rank]);
            try { work(rank); drain(); }
            catch (...) { (void)cudaStreamSynchronize(stream); throw; }
        }));
    }
    for (auto& worker : workers) worker.get();
}

uint64_t partition(uint64_t total, size_t rank, size_t n)
{
    return (total / n) * rank + (total % n) * rank / n;
}

// Use a bounded portable window for explicit host bounce and for a pair that
// has no peer link. Each receiving rank owns its window throughout the phase.
class Transfer {
    void* window_ = nullptr;
    size_t window_size_ = 0;
    static constexpr size_t window_bytes = 8u << 20;
public:
    ~Transfer() { if (window_) (void)cudaFreeHost(window_); }
    template<class T>
    void copy(T* dst, int to, T const* src, int from, size_t count, CudaPeerAccess const& peers)
    {
        if (!count) return;
        auto bytes = count * sizeof(T);
        if (peers.direct(to, from)) {
            if (to == from)
                check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "copy local shard");
            else
                check_cuda(cudaMemcpyPeerAsync(dst, to, src, from, bytes, stream), "copy CUDA peer shard");
            return;
        }
        if (!window_) {
            window_size_ = std::min(window_bytes, bytes);
            check_cuda(cudaHostAlloc(&window_, window_size_, cudaHostAllocPortable), "allocate shard transfer window");
        }
        auto* out = reinterpret_cast<unsigned char*>(dst);
        auto const* in = reinterpret_cast<unsigned char const*>(src);
        while (bytes) {
            auto const chunk = std::min(window_size_, bytes);
            bind_current_device(from);
            check_cuda(cudaMemcpyAsync(window_, in, chunk, cudaMemcpyDeviceToHost, stream), "read shard transfer window");
            drain();
            bind_current_device(to);
            check_cuda(cudaMemcpyAsync(out, window_, chunk, cudaMemcpyHostToDevice, stream), "write shard transfer window");
            drain();
            out += chunk;
            in += chunk;
            bytes -= chunk;
        }
    }
};

struct NoValue {};
template<class Key, class Value>
struct Rows {
    size_t count = 0;
    Buffer<Key> keys;
    Buffer<Value> values;
    Rows() = default;
    explicit Rows(size_t n) : count(n), keys(allocate<Key>(n))
    {
        if constexpr (!std::is_same_v<Value, NoValue>) values = allocate<Value>(n);
    }
};

template<class K, class V>
void sort_local(Rows<K,V>& rows, int bits)
{
    if (rows.count < 2) return;
    Rows<K,V> alternate(rows.count);
    cub::DoubleBuffer<K> keys(rows.keys.get(), alternate.keys.get());
    cub::DoubleBuffer<V> vals(rows.values.get(), alternate.values.get());
    auto sort = [&](void* scratch, size_t& bytes) {
        if constexpr (std::is_same_v<V, NoValue>)
            return cub::DeviceRadixSort::SortKeys(scratch, bytes, keys, rows.count, 0, bits, stream);
        else
            return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, vals, rows.count, 0, bits, stream);
    };
    size_t bytes = 0;
    check_cuda(sort(nullptr, bytes), "size shard radix sort");
    auto scratch = allocate<unsigned char>(std::max<size_t>(1, bytes));
    check_cuda(sort(scratch.get(), bytes), "sort CUDA shard");
    drain();
    if (keys.Current() == alternate.keys.get()) rows.keys.swap(alternate.keys);
    if constexpr (!std::is_same_v<V, NoValue>)
        if (vals.Current() == alternate.values.get()) rows.values.swap(alternate.values);
}

template<class Key>
__global__ void key_cuts(Key const* keys, size_t count, uint64_t domain, size_t n, uint64_t* cuts)
{
    size_t const rank = threadIdx.x + blockIdx.x * blockDim.x;
    if (rank > n) return;
    uint64_t const boundary = (domain / n) * rank + (domain % n) * rank / n;
    size_t lo = 0, hi = count;
    while (lo < hi) {
        auto const mid = lo + (hi - lo) / 2;
        if (uint64_t(keys[mid]) < boundary) lo = mid + 1;
        else hi = mid;
    }
    cuts[rank] = lo;
}

// Gather one contiguous key interval from every source and sort the interval
// on its owner. Concatenating the owners now gives the globally sorted table.
template<class K, class V>
void distributed_sort(std::vector<Rows<K,V>>& sources, std::vector<int> const& devices, int bits, CudaPeerAccess const& peers)
{
    size_t const n = devices.size();
    std::vector<std::vector<uint64_t>> cuts(n, std::vector<uint64_t>(n + 1));
    on_shards(devices, [&](size_t r) {
        sort_local(sources[r], bits);
        auto boundaries = allocate<uint64_t>(n + 1);
        key_cuts<<<1, unsigned(n + 1), 0, stream>>>(sources[r].keys.get(), sources[r].count, uint64_t{1} << bits, n, boundaries.get());
        check_cuda(cudaGetLastError(), "partition sorted shard");
        check_cuda(cudaMemcpyAsync(cuts[r].data(), boundaries.get(), (n + 1) * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream), "read shard partitions");
        drain();
        if (cuts[r].front() != 0 || cuts[r].back() != sources[r].count) throw std::runtime_error("shard sort key outside its radix domain");
    });
    std::vector<Rows<K,V>> owners(n);
    on_shards(devices, [&](size_t r) {
        size_t count = 0;
        for (auto const& source : cuts) count += source[r+1] - source[r];
        owners[r] = Rows<K,V>(count);
        Transfer transfer;
        size_t offset = 0;
        for (size_t s = 0; s < n; ++s) {
            size_t const first = cuts[s][r], len = cuts[s][r+1] - first;
            if (!len) continue;
            transfer.copy(owners[r].keys.get() + offset, devices[r], sources[s].keys.get() + first, devices[s], len, peers);
            if constexpr (!std::is_same_v<V, NoValue>)
                transfer.copy(owners[r].values.get() + offset, devices[r], sources[s].values.get() + first, devices[s], len, peers);
            offset += len;
        }
    });
    sources = std::move(owners);
    on_shards(devices, [&](size_t r) { sort_local(sources[r], bits); });
}

template<class T, class Source>
Buffer<T> replicate(std::vector<int> const& devices, size_t rank, std::vector<size_t> const& sizes, Source source, CudaPeerAccess const& peers)
{
    auto out = allocate<T>(std::accumulate(sizes.begin(), sizes.end(), size_t{0}));
    Transfer transfer;
    size_t offset = 0;
    for (size_t s = 0; s < devices.size(); ++s) {
        if (!sizes[s]) continue;
        transfer.copy(out.get() + offset, devices[rank], source(s), devices[s], sizes[s], peers);
        offset += sizes[s];
    }
    drain();
    return out;
}

template<class Row>
std::vector<size_t> row_sizes(std::vector<Row> const& rows)
{
    std::vector<size_t> sizes;
    for (auto const& shard : rows) sizes.push_back(shard.count);
    return sizes;
}

struct MatchRange { uint32_t begin, end; uint64_t capacity; };
template<class Params>
MatchRange match_range(Params const& params, size_t rank, size_t n, uint64_t capacity)
{
    uint32_t const buckets = uint32_t{1} << (params.num_section_bits + params.num_match_key_bits);
    auto const lo = uint32_t(partition(buckets, rank, n)), hi = uint32_t(partition(buckets, rank + 1, n));
    uint64_t const share = (capacity * (hi - lo) + buckets - 1) / buckets;
    return {lo, hi, std::min(capacity, share + share / 4 + 1024)};
}

template<class Prepare, class Match>
size_t run_match(MatchRange range, Prepare prepare, Match match)
{
    auto counter = allocate<uint64_t>(1);
    size_t bytes = 0;
    check_cuda(prepare(nullptr, &bytes, counter.get()), "size shard match index");
    auto index = allocate<unsigned char>(bytes);
    check_cuda(prepare(index.get(), &bytes, counter.get()), "prepare shard match index");
    check_cuda(match(index.get(), counter.get()), "match CUDA bucket range");
    uint64_t count = 0;
    check_cuda(cudaMemcpyAsync(&count, counter.get(), sizeof(count), cudaMemcpyDeviceToHost, stream), "read shard match count");
    drain();
    if (count > range.capacity) throw std::runtime_error("CUDA shard match exceeded its output capacity");
    return count;
}

template<class Row>
size_t total_count(std::vector<Row> const& rows, size_t capacity)
{
    size_t total = 0;
    for (auto const& row : rows) total += row.count;
    if (total > capacity) throw std::runtime_error("CUDA sharded match exceeded table capacity");
    return total;
}

__global__ void pack_t2_key(uint32_t const* mi, uint32_t const* xbits, uint64_t* packed, size_t n)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) packed[i] = (uint64_t(mi[i]) << 32) | xbits[i];
}
__global__ void unpack_t2_key(uint64_t const* packed, uint32_t* mi, uint32_t* xbits, size_t n)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { mi[i] = uint32_t(packed[i] >> 32); xbits[i] = uint32_t(packed[i]); }
}

} // namespace

GpuPipelineResult run_cuda_sharded(GpuPipelineConfig const& cfg, std::vector<int> const& devices, bool host_bounce)
{
    validate_plot_parameters(cfg.k, cfg.strength);
    if (cfg.testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    auto const t1 = make_t1_params(cfg.k, cfg.strength);
    auto const t2 = make_t2_params(cfg.k, cfg.strength);
    auto const t3 = make_t3_params(cfg.k, cfg.strength);
    size_t const n = devices.size();
    if (!n || n > (size_t{1} << (t1.num_section_bits + t1.num_match_key_bits)))
        throw std::invalid_argument("sharded plotting needs at least one device and one T1 bucket per shard");
    std::set<int> const physical(devices.begin(), devices.end());
    for (int device : physical) {
        if (device < 0) throw std::invalid_argument("shard device ids must be non-negative");
        bind_current_device(device);
        initialize_aes_tables();
    }
    CudaPeerAccess peers(!host_bounce);
    for (int accessing : physical)
        for (int peer : physical) (void)peers.enable(accessing, peer);
    size_t const xs_count = size_t{1} << cfg.k;
    auto const cap = match_phase_capacity(cfg.k, t1.num_section_bits);
    auto const* id = cfg.plot_id.data();
    GpuPipelineResult result;

    std::vector<Rows<uint32_t,uint32_t>> xs(n);
    on_shards(devices, [&](size_t r) {
        auto const begin = partition(xs_count, r, n), end = partition(xs_count, r + 1, n);
        xs[r] = Rows<uint32_t,uint32_t>(end - begin);
        check_cuda(launch_xs_gen_range(id, cfg.k, false, begin, end, xs[r].keys.get(), xs[r].values.get(), stream), "generate shard Xs");
    });
    distributed_sort(xs, devices, cfg.k, peers);
    auto sizes = row_sizes(xs);
    std::vector<Buffer<XsCandidateGpu>> packed_xs(n);
    on_shards(devices, [&](size_t r) {
        packed_xs[r] = allocate<XsCandidateGpu>(sizes[r]);
        if (sizes[r]) check_cuda(launch_xs_pack(xs[r].keys.get(), xs[r].values.get(), packed_xs[r].get(), sizes[r], stream), "pack shard Xs");
    });
    xs.clear();

    std::vector<Rows<uint32_t,uint64_t>> table1(n);
    on_shards(devices, [&](size_t r) {
        auto input = replicate<XsCandidateGpu>(devices, r, sizes, [&](size_t s) { return packed_xs[s].get(); }, peers);
        auto const range = match_range(t1, r, n, cap);
        auto& out = table1[r];
        out = Rows<uint32_t,uint64_t>(range.capacity);
        out.count = run_match(range,
            [&](void* index, size_t* bytes, uint64_t* count) { return launch_t1_match_prepare(t1, input.get(), xs_count, count, index, bytes, stream); },
            [&](void* index, uint64_t* count) { return launch_t1_match_range(id, t1, input.get(), xs_count, out.values.get(), out.keys.get(), count, range.capacity, index, range.begin, range.end, stream); });
    });
    packed_xs.clear();
    result.t1_count = total_count(table1, cap);
    if (!result.t1_count) return result;
    distributed_sort(table1, devices, cfg.k, peers);
    sizes = row_sizes(table1);

    // Sorting (match_info, x_bits) keys carries metadata without a second
    // device permutation; match_info is the primary key consumed by T3.
    std::vector<Rows<uint64_t,uint64_t>> table2(n);
    on_shards(devices, [&](size_t r) {
        auto keys = replicate<uint32_t>(devices, r, sizes, [&](size_t s) { return table1[s].keys.get(); }, peers);
        auto meta = replicate<uint64_t>(devices, r, sizes, [&](size_t s) { return table1[s].values.get(); }, peers);
        auto const range = match_range(t2, r, n, cap);
        auto& out = table2[r];
        out = Rows<uint64_t,uint64_t>(range.capacity);
        auto mi = allocate<uint32_t>(range.capacity), xbits = allocate<uint32_t>(range.capacity);
        out.count = run_match(range,
            [&](void* index, size_t* bytes, uint64_t* count) { return launch_t2_match_prepare(id, t2, keys.get(), result.t1_count, count, index, bytes, stream); },
            [&](void* index, uint64_t* count) { return launch_t2_match_range(id, t2, meta.get(), keys.get(), result.t1_count, out.values.get(), mi.get(), xbits.get(), count, range.capacity, index, range.begin, range.end, stream); });
        if (out.count) {
            pack_t2_key<<<unsigned((out.count + 255) / 256),256,0,stream>>>(mi.get(), xbits.get(), out.keys.get(), out.count);
            check_cuda(cudaGetLastError(), "pack shard T2 sort keys");
            drain();
        }
    });
    table1.clear();
    result.t2_count = total_count(table2, cap);
    if (!result.t2_count) return result;
    distributed_sort(table2, devices, cfg.k + 32, peers);
    sizes = row_sizes(table2);
    std::vector<Buffer<uint32_t>> mi(n), xbits(n);
    on_shards(devices, [&](size_t r) {
        mi[r] = allocate<uint32_t>(sizes[r]);
        xbits[r] = allocate<uint32_t>(sizes[r]);
        if (sizes[r]) {
            unpack_t2_key<<<unsigned((sizes[r] + 255) / 256),256,0,stream>>>(table2[r].keys.get(), mi[r].get(), xbits[r].get(), sizes[r]);
            check_cuda(cudaGetLastError(), "unpack shard T2 sort keys");
            drain();
        }
        table2[r].keys.reset();
    });

    std::vector<Rows<uint64_t,NoValue>> fragments(n);
    on_shards(devices, [&](size_t r) {
        auto keys = replicate<uint32_t>(devices, r, sizes, [&](size_t s) { return mi[s].get(); }, peers);
        auto bits = replicate<uint32_t>(devices, r, sizes, [&](size_t s) { return xbits[s].get(); }, peers);
        auto meta = replicate<uint64_t>(devices, r, sizes, [&](size_t s) { return table2[s].values.get(); }, peers);
        auto const range = match_range(t3, r, n, cap);
        auto& out = fragments[r];
        out = Rows<uint64_t,NoValue>(range.capacity);
        out.count = run_match(range,
            [&](void* index, size_t* bytes, uint64_t* count) { return launch_t3_match_prepare(id, t3, keys.get(), result.t2_count, count, index, bytes, stream); },
            [&](void* index, uint64_t* count) { return launch_t3_match_range(id, t3, meta.get(), bits.get(), keys.get(), result.t2_count, reinterpret_cast<T3PairingGpu*>(out.keys.get()), count, range.capacity, index, range.begin, range.end, stream); });
    });
    table2.clear(); mi.clear(); xbits.clear();
    result.t3_count = total_count(fragments, cap);
    distributed_sort(fragments, devices, 2 * cfg.k, peers);
    auto const counts = row_sizes(fragments);
    std::vector<size_t> offsets(n);
    std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), size_t{0});
    result.t3_fragments_storage.resize(result.t3_count);
    on_shards(devices, [&](size_t r) {
        if (counts[r]) check_cuda(cudaMemcpyAsync(result.t3_fragments_storage.data() + offsets[r], fragments[r].keys.get(), counts[r] * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream), "read sorted shard fragments");
    });
    return result;
}

} // namespace pos2gpu
