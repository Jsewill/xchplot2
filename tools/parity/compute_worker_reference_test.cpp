// Compiled with the ORIGINAL upstream include root, outside the worker overlay.
#include "plot/Plotter.hpp"
#include "plot/TableConstructorGeneric.hpp"
#include <array>
#include <vector>

uint64_t worker_original_capacity(uint8_t k, uint8_t strength)
{
    auto const params = PlotProofParams::create_raw(PlotId(std::array<uint8_t, 32>{}), k, strength);
    return max_pairs_per_section_possible(params) * params.get_num_sections();
}

std::vector<uint64_t> worker_original_reference(uint8_t k, uint8_t strength,
    std::array<uint8_t, 32> const& id)
{
    Plotter::Options options{};
    options.validate = false; options.verbose = false;
    return Plotter(PlotProofParams::create_raw(PlotId(id), k, strength)).run(options).t3_proof_fragments;
}
