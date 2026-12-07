#include "host/VerifyCandidateSearch.hpp"

#include <array>
#include <iostream>

namespace {

constexpr int offline = 3, failing = 4, interrupted = 5;
using Range = std::pair<uint64_t, uint64_t>;
std::array<std::vector<Range>, 6> calls;

void check(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class Operation>
bool rejects(Operation operation, char const* message)
{
    try { operation(); }
    catch (std::runtime_error const& e) { return std::string(e.what()).find(message) != std::string::npos; }
    return false;
}

}

namespace pos2gpu {

// Stand-ins for independent GPUs. Record the requested ranges, including
// partial output from a worker that fails after discovering candidates.
struct GpuSolverFilter::Impl { int device; };

GpuSolverFilter::GpuSolverFilter(int device) : impl_(std::make_unique<Impl>(Impl{device}))
{
    if (device == offline) throw std::runtime_error("device offline");
}

GpuSolverFilter::~GpuSolverFilter() = default;

void GpuSolverFilter::filter(std::span<uint8_t const, 32> id, unsigned k, unsigned shift,
    std::span<uint32_t const> mask, uint64_t begin, uint64_t end,
    std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes)
{
    calls.at(impl_->device).emplace_back(begin, end);
    check(end <= (uint64_t{1} << k) && begin <= end, "range outside candidate domain");
    xs.clear();
    hashes.clear();
    for (uint64_t x = begin; x < end; ++x) {
        uint32_t const hash = uint32_t(x) ^ id.front();
        uint32_t const bit = hash >> shift;
        if (!(mask[bit / 32] & (uint32_t{1} << (bit % 32)))) continue;
        xs.push_back(uint32_t(x));
        hashes.push_back(hash);
        if (impl_->device == failing) throw std::runtime_error("candidate read failed");
        if (impl_->device == interrupted) throw PlotInterrupted{};
    }
}

} // namespace pos2gpu

int main() try
{
    using namespace pos2gpu;
    constexpr unsigned k = 18, shift = 1;
    constexpr uint32_t count = uint32_t{1} << k;
    std::array<uint8_t, 32> id{1};
    std::vector<uint32_t> mask((count >> shift) / 32, 1), xs, hashes, expected_xs, expected_hashes;
    for (uint32_t base = 0; base < count; base += 32u << shift) {
        expected_xs.insert(expected_xs.end(), {base, base + 1});
        expected_hashes.insert(expected_hashes.end(), {base + 1, base});
    }
    auto filter = [&](VerifyCandidateSearch& search) { return search.filter(id, k, shift, mask, xs, hashes); };
    auto complete = [&] { return xs == expected_xs && hashes == expected_hashes; };

    VerifyResult healthy;
    VerifyCandidateSearch all({{2, 0, 1}, false}, healthy);
    check(filter(all) && complete(), "uneven GPU ranges lost candidates, hashes, or order");
    check(healthy.proof_gpu_devices == std::vector<int>{2, 0, 1} && healthy.device_warnings.empty() &&
        !healthy.cpu_candidate_searches, "healthy search reported the wrong devices");

    calls = {};
    VerifyResult reduced;
    VerifyCandidateSearch retry({{2, failing, 0}, true}, reduced);
    check(filter(retry) && complete(), "failed shard left partial or duplicate results");
    check(calls[2] == std::vector<Range>{{0, count / 3}, {0, count / 2}} &&
        calls[failing] == std::vector<Range>{{count / 3, 2 * count / 3}} &&
        calls[0] == std::vector<Range>{{2 * count / 3, count}, {count / 2, count}},
        "surviving devices did not repeat the complete search");
    check(filter(retry) && complete() && calls[failing].size() == 1, "removed device was used on a later search");
    check(reduced.proof_gpu_devices == std::vector<int>{2, 0} && !reduced.cpu_candidate_searches &&
        reduced.device_warnings.size() == 1, "retry reported partial work as a completed GPU search");

    xs = {91}; hashes = {73};
    auto untouched = [&] { return xs == std::vector<uint32_t>{91} && hashes == std::vector<uint32_t>{73}; };
    VerifyResult fallback;
    VerifyCandidateSearch lost({{offline, failing}, true}, fallback);
    check(!filter(lost) && untouched() && fallback.cpu_candidate_searches == 1 &&
        fallback.proof_gpu_devices.empty() && fallback.device_warnings.size() == 2,
        "CPU fallback received or credited an incomplete GPU result");

    VerifyResult strict;
    check(rejects([&] { VerifyCandidateSearch failed({{offline}, false}, strict); }, "device offline"),
        "GPU-only selection suppressed an initialization error");
    VerifyCandidateSearch required({{2, failing}, false}, strict);
    check(rejects([&] { filter(required); }, "candidate read failed") && untouched() &&
        strict.proof_gpu_devices.empty() && !strict.cpu_candidate_searches,
        "GPU-only selection accepted a partial search or fell back to CPU");

    VerifyResult cancelled;
    VerifyCandidateSearch stopped({{0, interrupted}, true}, cancelled);
    try { filter(stopped); throw std::runtime_error("cancelled shard accepted"); }
    catch (PlotInterrupted const&) {}
    check(untouched() && cancelled.device_warnings.empty() && cancelled.proof_gpu_devices.empty() &&
        !cancelled.cpu_candidate_searches, "cancelled shard triggered fallback or published results");
    std::cout << "Full proof candidate dispatch, retry, fallback and cancellation passed\n";
}
catch (std::exception const& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
