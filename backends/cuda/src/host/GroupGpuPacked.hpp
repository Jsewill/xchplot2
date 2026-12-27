// Native CUDA compact transfer kernels use the shared group layout.
#pragma once
#include "host/GroupPacked.hpp"

namespace group_grow::detail
{
void launch_validate_packed_fragments(int k, uint64_t const* source, uint64_t count,
                                      uint64_t* scratch, void* stream);
void launch_pack_fragment_words(int k, uint64_t const* source, uint64_t count,
                                uint64_t word_offset, uint64_t words, uint64_t* destination, void* stream);
} // namespace group_grow::detail
