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

void cpu_recovery()
{
    using namespace pos2gpu::verification_detail;
    constexpr uint64_t gib = 1ull << 30;
    check(cpu_proof_concurrency(12, 28, 0) == 1 && cpu_proof_concurrency(2, 28, 32 * gib) == 1 &&
        cpu_proof_concurrency(12, 28, 2 * gib) == 2 && cpu_proof_concurrency(12, 28, 8 * gib) == 3 &&
        cpu_proof_concurrency(8, 18, 16 * gib) == 8, "CPU proof concurrency ignored the host limits");

    // Both thread creation and a solver allocation can fail inside a helper.
    // Only the serial retry's completed checks should enter the totals.
    for (bool memory : {false, true}) {
        unsigned lanes = 4;
        auto const total = cpu_checks(2, lanes, [&](size_t i, unsigned threads) -> size_t {
            if (threads == 1) return i + 1;
            if (!i) return 100;
            if (memory) throw std::bad_alloc();
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        });
        check(total == 3 && lanes == 1, "verification retry reused counts or retained excess workers");
    }
    unsigned lanes = 4;
    try {
        cpu_checks(2, lanes, [](size_t, unsigned) -> size_t {
            throw std::system_error(std::make_error_code(std::errc::io_error));
        });
        check(false, "verification hid a read error");
    } catch (std::system_error const& error) {
        check(lanes == 4 && error.code() == std::errc::io_error, "a read error was retried as a resource failure");
    }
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
    cpu_recovery();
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

    for (auto device : {offline, failing}) {
        calls = {};
        VerifyResult result;
        VerifyCandidateSearch session({{device}, true}, result);
        check(session.uses_gpu() == (device == failing), "verification kept an unavailable device active");
        unsigned lanes = 4;
        std::vector<unsigned> attempts;
        session.check(1, lanes, [&](size_t, unsigned threads, VerifyCandidateSearch& search) {
            attempts.push_back(threads);
            check(!filter(search) && untouched(), "failed GPU left partial candidates for the CPU");
            if (threads == 1) return;
            if (device == offline) throw std::bad_alloc();
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        });
        check(attempts == std::vector<unsigned>{4, 1} && lanes == 1 && !session.uses_gpu() &&
            result.cpu_candidate_searches == 1 && result.proof_gpu_devices.empty() &&
            result.device_warnings.size() == 1 && calls[failing].size() == size_t(device == failing),
            "serial retry reused failed GPU work, lost its warning, or counted a partial CPU check");
        try {
            session.check(1, lanes, [&](size_t, unsigned, VerifyCandidateSearch& search) {
                filter(search);
                throw std::bad_alloc();
            });
            check(false, "a serial allocation failure was hidden");
        } catch (std::bad_alloc const&) {}
        check(result.cpu_candidate_searches == 1, "a failed serial check changed completed counts");
    }

    VerifyResult strict;
    check(rejects([&] { VerifyCandidateSearch failed({{offline}, false}, strict); }, "device offline"),
        "GPU-only selection suppressed an initialization error");
    VerifyCandidateSearch required({{2, failing}, false}, strict);
    unsigned lanes = 4;
    auto run = [&](VerifyCandidateSearch& session) {
        session.check(1, lanes, [&](size_t, unsigned, VerifyCandidateSearch& search) { filter(search); });
    };
    check(rejects([&] { run(required); }, "candidate read failed") && lanes == 4 && untouched() &&
        strict.proof_gpu_devices.empty() && !strict.cpu_candidate_searches,
        "GPU-only selection accepted a partial search or fell back to CPU");

    VerifyResult cancelled;
    VerifyCandidateSearch stopped({{0, interrupted}, true}, cancelled);
    try { run(stopped); throw std::runtime_error("cancelled shard accepted"); }
    catch (PlotInterrupted const&) {}
    check(lanes == 4 && untouched() && cancelled.device_warnings.empty() && cancelled.proof_gpu_devices.empty() &&
        !cancelled.cpu_candidate_searches, "cancelled shard triggered fallback or published results");

    VerifyCandidateSearch gpu_only({{2}, false}, strict);
    gpu_only.check(1, lanes, [&](size_t, unsigned threads, VerifyCandidateSearch& search) {
        check(filter(search) && complete(), "serial solver retry bypassed the required GPU");
        if (threads > 1) throw std::bad_alloc();
    });
    check(lanes == 1 && strict.proof_gpu_devices == std::vector<int>{2} && !strict.cpu_candidate_searches,
        "serial solver retry changed the GPU-only policy");
    std::cout << "Full proof candidate dispatch, retry, fallback and cancellation passed\n";
}
catch (std::exception const& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
