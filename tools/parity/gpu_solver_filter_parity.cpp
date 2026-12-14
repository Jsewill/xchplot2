#include "ParityCommon.hpp"
#include "gpu/GpuSolverFilter.hpp"
#include "host/Cancel.hpp"
#include "solve/Solver.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(pos2gpu::GpuSolverFilter& gpu, uint8_t k)
{
    uint32_t const end = uint32_t{1} << k;
    uint32_t const split = end / 3 + 1;
    PlotGroupParams group(PlotGroupId(pos2gpu::parity::derive_plot_id(17)), k, 3, 255);
    auto const member = group.get_plot_params_for_index(65535);
    ProofCore core(member);
    Solver solver(member);
    unsigned const shift = 3;
    solver.setBitmaskShift(shift);
    std::vector<uint32_t> targets, mask;
    for (auto x : {0u, split - 1, split, end - 1}) targets.push_back(core.hashing.g(x));
    solver.buildX1Bitmask(targets, mask);

    std::vector<uint32_t> expected_xs, expected_hashes;
    solver.filterX2Candidates(mask, 1, expected_xs, expected_hashes);
    if (expected_xs.empty() || expected_xs.front() != 0 || expected_xs.back() != end - 1)
        throw std::runtime_error("CPU filter missed a selected boundary");

    std::vector<uint32_t> xs, hashes;
    auto check_range = [&](uint32_t begin, uint32_t limit) {
        gpu.filter(member.get_plot_id().span(), k, shift, mask, begin, limit, xs, hashes);
        auto const first = std::lower_bound(expected_xs.begin(), expected_xs.end(), begin);
        auto const last = std::lower_bound(first, expected_xs.end(), limit);
        auto const first_hash = expected_hashes.begin() + (first - expected_xs.begin());
        if (!std::equal(xs.begin(), xs.end(), first, last) ||
            !std::equal(hashes.begin(), hashes.end(), first_hash, first_hash + (last - first)))
            throw std::runtime_error("GPU candidates or full hashes differ in range [" +
                std::to_string(begin) + ", " + std::to_string(limit) + ")");
    };
    check_range(0, split);
    check_range(split, end);
    check_range(split, split);

    // Change keys on the same device. A fully populated mask forces a dense
    // transfer across tiles at k=28 without retaining the whole x domain.
    auto const direct = PlotProofParams::create_raw(PlotId(pos2gpu::parity::derive_plot_id(7)), k, 2);
    mask.assign(end / 32, UINT32_MAX);
    uint32_t const begin = end - std::min(end, (uint32_t{1} << 22) + 257);
    auto check_dense = [&](PlotProofParams const& params, uint32_t first, uint32_t last) {
        ProofCore reference(params);
        gpu.filter(params.get_plot_id().span(), k, 0, mask, first, last, xs, hashes);
        if (xs.size() != last - first || hashes.size() != xs.size())
            throw std::runtime_error("GPU dropped candidates from a fully occupied mask");
        for (uint32_t x = first; x < last; ++x) {
            if (xs[x - first] != x || hashes[x - first] != reference.hashing.g(x))
                throw std::runtime_error("GPU candidate order or full hash differs at x=" + std::to_string(x));
        }
    };
    check_dense(direct, begin, end);
    if (k == 28) {
        // Leave holes before the gather boundary. The next group may not
        // fit even though a few output slots in the first batch are free.
        ProofCore reference(direct);
        auto const skipped = reference.hashing.g(begin);
        mask[skipped >> 5] &= ~(1u << (skipped & 31));
        gpu.filter(direct.get_plot_id().span(), k, 0, mask, begin, end, xs, hashes);
        size_t at = 0;
        for (uint32_t x = begin; x < end; ++x) {
            auto const hash = reference.hashing.g(x);
            if (hash == skipped) continue;
            if (xs.at(at) != x || hashes.at(at) != hash)
                throw std::runtime_error("GPU candidate list shifted at a partial gather boundary");
            ++at;
        }
        if (at != xs.size() || at != hashes.size()) throw std::runtime_error("unexpected partial gather length");
    }
    pos2gpu::request_cancel();
    try {
        gpu.filter(direct.get_plot_id().span(), k, 0, mask, begin, end, xs, hashes);
        throw std::runtime_error("GPU candidate search ignored cancellation");
    } catch (pos2gpu::PlotInterrupted const&) {
        pos2gpu::reset_cancel_for_tests();
    }
    std::fill(mask.begin(), mask.end(), 0);
    gpu.filter(direct.get_plot_id().span(), k, 0, mask, 0, 257, xs, hashes);
    if (!xs.empty() || !hashes.empty()) throw std::runtime_error("GPU returned candidates for an empty mask");
    // An identical range can reuse hashes as its mask changes. A new member
    // in that same range must use its own keys.
    std::fill(mask.begin(), mask.end(), UINT32_MAX);
    check_dense(direct, 0, 257);
    check_dense(member, 0, 257);
}

} // namespace

int main(int argc, char** argv) try
{
    pos2gpu::GpuSolverFilter gpu(argc > 1 ? std::stoi(argv[1]) : 0);
    for (uint8_t k : {18, 22, 28}) {
        std::cout << "Checking GPU solver filter at k=" << unsigned(k) << std::endl;
        check(gpu, k);
    }
    std::cout << "GPU solver candidate parity passed\n";
}
catch (std::exception const& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
