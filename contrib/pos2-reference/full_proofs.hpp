#pragma once

#include "pos/ProofValidator.hpp"
#include "prove/Prover.hpp"
#include "solve/Solver.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <thread>

// Reconstruct every quality chain returned for these fixed challenges.
inline size_t verify_member_proofs(GroupProver& prover, PlotGroupParams const& group, uint16_t member,
                                   unsigned threads = std::thread::hardware_concurrency())
{
    auto const params = group.get_plot_params_for_index(member);
    Solver solver(params, threads);
    ProofFragmentCodec codec(params);
    ProofValidator validator(group, member);
    size_t validated = 0;
    for (uint8_t trial = 0; trial < 32; ++trial) {
        std::array<uint8_t, 32> challenge{};
        challenge.back() = trial;
        for (auto const& qualities : prover.prove(challenge, member)) {
            if (qualities.plot_index != member) throw std::runtime_error("unexpected proof member index");
            for (auto const& quality : qualities.quality_chains) {
                std::array<uint32_t, TOTAL_XS_IN_PROOF / 2> x_bits{};
                size_t offset = 0;
                for (auto fragment : quality.chain_links)
                    for (auto x : codec.get_x_bits_from_proof_fragment(fragment))
                        x_bits.at(offset++) = x;
                if (offset != x_bits.size()) throw std::runtime_error("incomplete quality chain");
                auto const proofs = solver.solve(x_bits);
                bool const valid = std::any_of(proofs.begin(), proofs.end(), [&](auto const& proof) {
                    auto const links = validator.validate_full_proof(proof, challenge);
                    return links && *links == quality.chain_links;
                });
                if (!valid) throw std::runtime_error("quality chain has no valid full proof");
                ++validated;
            }
        }
    }
    if (!validated) throw std::runtime_error("no full proof in 32 challenges");
    return validated;
}
