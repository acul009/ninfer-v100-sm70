#pragma once

#include "ops/common/cuda/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail::volta {

// One warp computes one output. Each G32 dot uses the stored FP16 scale in FP32.
__device__ __forceinline__ float q8_g32_dot(const __nv_bfloat16* input, const std::int8_t* codes,
                                           const __half* scales, std::int64_t row, int columns) {
    const auto base = row * columns;
    const int lane = threadIdx.x % 32;
    float result = 0;
    for (int i = 0; i < columns; i += 32) {
        const float product = __bfloat162float(input[i + lane]) * float(codes[base + i + lane]);
        const float group = common::warp_reduce_sum(product);
        if (!lane) result = fmaf(group, __half2float(scales[(base + i) / 32]), result);
    }
    return result;
}

} // namespace ninfer::ops::detail::volta
