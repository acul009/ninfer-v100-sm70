#pragma once
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::volta {
template <bool Fp8>
__device__ __forceinline__ float dot(const __nv_bfloat16* input, const void* weights,
                                     const __nv_bfloat16* scales, std::int64_t row, int columns) {
    float total = 0;
    for (std::int64_t k = threadIdx.x % 32; k < columns; k += 32) {
        const auto i = row * columns + k;
        float weight;
        if constexpr (Fp8)
            weight = common::decode_e4m3(static_cast<const std::uint8_t*>(weights)[i]);
        else
            weight = __bfloat162float(static_cast<const __nv_bfloat16*>(weights)[i]);
        total = fmaf(weight, __bfloat162float(input[k]), total);
    }
    for (int step = 16; step; step /= 2) total += __shfl_down_sync(0xffffffffu, total, step);
    if constexpr (Fp8) total *= __bfloat162float(scales[row]);
    return total;
}

} // namespace ninfer::ops::detail::volta
