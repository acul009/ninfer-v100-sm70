#pragma once

#include "ops/common/cuda/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail::volta {

// Eight lanes cover a G32 group. Each lane loads four signed codes and four
// BF16 activations, accumulates in FP32, then applies their common FP16 scale.
__device__ __forceinline__ float q8_g32_dot(const __nv_bfloat16* input, const std::int8_t* codes,
                                            const __half* scales, std::int64_t row, int columns) {
    const auto* packed_codes = reinterpret_cast<const char4*>(codes + row * columns);
    const auto* packed_input = reinterpret_cast<const uint2*>(input);
    const auto* row_scales   = scales + row * (columns / 32);
    const int lane           = threadIdx.x % 32;
    float sum                = 0.0f;
    for (int pack = lane; pack < columns / 4; pack += 32) {
        const char4 q = packed_codes[pack];
        const uint2 x = packed_input[pack];
        float dot     = float(q.x) * __uint_as_float(x.x << 16);
        dot           = fmaf(float(q.y), __uint_as_float(x.x & 0xffff0000u), dot);
        dot           = fmaf(float(q.z), __uint_as_float(x.y << 16), dot);
        dot           = fmaf(float(q.w), __uint_as_float(x.y & 0xffff0000u), dot);
        sum           = fmaf(dot, __half2float(row_scales[pack / 8]), sum);
    }
    return common::warp_reduce_sum(sum);
}

} // namespace ninfer::ops::detail::volta
