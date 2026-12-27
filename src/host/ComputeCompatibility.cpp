// Compatibility is an explicit contract; the source hash is provenance.
#include "host/ComputeWorker.hpp"
#include "host/PlotParameters.hpp"
#include <bit>
#include <climits>

// Change the affected identity when its wire semantics, canonical output or
// interpretation changes. Generation includes coencoded contributions, so it
// also requires the codec contract. Resource profiles and supported task kinds
// are negotiated separately by the broker, not encoded in these identities.
#ifndef GROW_COMPUTE_TASK_IDENTITY
#define GROW_COMPUTE_TASK_IDENTITY "compute-task-3"
#endif
#ifndef GROW_COMPUTE_CODEC_IDENTITY
static_assert(pos2gpu::plot_format::current == pos2gpu::plot_format::pos2_1_0,
    "Review the shared packing codec identity for the new plot layout");
#define GROW_COMPUTE_CODEC_IDENTITY "ordinary-group-chunk-codec-1"
#endif
#ifndef GROW_COMPUTE_REPRESENTATION_IDENTITY
#define GROW_COMPUTE_REPRESENTATION_IDENTITY "packed-fields-le-1"
#endif

namespace group_grow
{
std::string worker_compatibility(pool::Kind kind)
{
    // The network uses explicit-width integers. The canonical group codec's
    // bit fields require little-endian octets, as enforced by GroupCodec.
    static_assert(CHAR_BIT == 8 && std::endian::native == std::endian::little);
    static_assert(sizeof(uint64_t) == 8 && sizeof(uint32_t) == 4 && sizeof(uint16_t) == 2);
    std::string result = GROW_COMPUTE_TASK_IDENTITY ":" GROW_COMPUTE_REPRESENTATION_IDENTITY ":" GROW_COMPUTE_CODEC_IDENTITY;
    if (kind != pool::Kind::Pack) {
#ifdef GROW_COMPUTE_GENERATION_IDENTITY
        result += ":" GROW_COMPUTE_GENERATION_IDENTITY;
#else
        result.append(":").append(pos2gpu::plot_format::current).append("-generation-1");
#endif
    }
    return result;
}
std::string worker_producer_build()
{
#ifdef GROW_COMPUTE_PRODUCER_BUILD
    return GROW_COMPUTE_PRODUCER_BUILD;
#else
    return {};
#endif
}
} // namespace group_grow
