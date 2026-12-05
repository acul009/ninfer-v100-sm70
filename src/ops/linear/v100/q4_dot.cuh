#pragma once

#include "ops/common/cuda/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail::volta {

// Adjacent lanes read adjacent packed bytes in each group of 64 weights.
__device__ __forceinline__ float q4_g64_dot(const __nv_bfloat16* input, const void* weights,
                                            const void* scales, std::int64_t row, int columns) {
    const auto* codes = static_cast<const std::uint8_t*>(weights) + row * (columns / 2);
    const auto* scale = static_cast<const __half*>(scales) + row * (columns / 64);
    const int lane    = threadIdx.x % 32;
    float sum         = 0;
    for (int i = 0; i < columns; i += 64) {
        const int byte   = codes[i / 2 + lane];
        const int lo     = ((byte & 15) ^ 8) - 8;
        const int hi     = ((byte >> 4) ^ 8) - 8;
        const float pair = lo * __bfloat162float(input[i + 2 * lane]) +
                           hi * __bfloat162float(input[i + 2 * lane + 1]);
        sum = fmaf(pair, __half2float(scale[i / 64]), sum);
    }
    return common::warp_reduce_sum(sum);
}
} // namespace ninfer::ops::detail::volta
