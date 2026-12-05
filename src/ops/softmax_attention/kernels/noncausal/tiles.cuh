#pragma once
#include <cstdint>

namespace ninfer::ops::detail {
struct alignas(16) NoncausalAttentionTile {
    std::int32_t q0;
    std::int32_t begin;
    std::int32_t end;
    std::int32_t reserved;
};

static_assert(sizeof(NoncausalAttentionTile) == 16);

template <int QueryRows>
__global__ void packed_attention_prepare_tiles_kernel(const std::int32_t* cu_seqlens,
                                                      std::int32_t segments,
                                                      NoncausalAttentionTile* tiles,
                                                      std::int32_t max_tiles, std::int32_t tokens) {
    for (int tile = static_cast<int>(threadIdx.x); tile < max_tiles;
         tile += static_cast<int>(blockDim.x)) {
        tiles[tile] = {-1, 0, 0, 0};
    }
    __syncthreads();
    for (int segment = threadIdx.x; segment < segments; segment += blockDim.x) {
        const int begin = cu_seqlens[segment];
        const int end   = cu_seqlens[segment + 1];
        if (begin < 0 || end <= begin || end > tokens) { continue; }
        // Reserve [floor(begin/R)+s, floor(end/R)+s+1) for segment s.
        // It holds ceil((end-begin)/R) descriptors, fits the existing capacity
        // bound ceil(T/R)+S-1, and requires no device prefix sum. Gaps stay inert.
        int next = begin / QueryRows + segment;
        for (int q0 = begin; q0 < end && next < max_tiles; q0 += QueryRows) {
            tiles[next++] = {q0, begin, end, 0};
        }
    }
}

} // namespace ninfer::ops::detail
