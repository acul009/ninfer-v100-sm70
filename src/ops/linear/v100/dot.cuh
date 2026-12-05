#pragma once
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::volta {
template <bool Fp8>
__device__ __forceinline__ float dot(const __nv_bfloat16* input, const void* weights,
                                     const __nv_bfloat16* scales, std::int64_t row, int columns) {
    const int lane    = threadIdx.x % 32;
    const auto* codes = static_cast<const std::uint8_t*>(weights) + row * columns;
    float total       = 0.0F;
    if (Fp8 && columns % 4 == 0 && reinterpret_cast<std::uintptr_t>(codes) % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(input) % 8 == 0) {
        float odd = 0.0F;
        for (std::int64_t k = lane * 4; k < columns; k += 32 * 4) {
            const unsigned packed   = common::load_vec<unsigned>(codes + k);
            const uint2 activations = common::load_vec<uint2>(input + k);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const unsigned activation = pair == 0 ? activations.x : activations.y;
                const auto lo             = static_cast<std::uint8_t>(packed >> (16 * pair));
                const auto hi             = static_cast<std::uint8_t>(packed >> (16 * pair + 8));
                total = fmaf(common::decode_e4m3(lo), __uint_as_float(activation << 16), total);
                odd = fmaf(common::decode_e4m3(hi), __uint_as_float(activation & 0xffff0000u), odd);
            }
        }
        total += odd;
    } else {
        for (std::int64_t k = lane; k < columns; k += 32) {
            float weight;
            if constexpr (Fp8)
                weight = common::decode_e4m3(codes[k]);
            else
                weight =
                    __bfloat162float(static_cast<const __nv_bfloat16*>(weights)[row * columns + k]);
            total = fmaf(weight, __bfloat162float(input[k]), total);
        }
    }
    for (int step = 16; step; step /= 2) total += __shfl_down_sync(0xffffffffu, total, step);
    if constexpr (Fp8) total *= __bfloat162float(scales[row]);
    return total;
}

} // namespace ninfer::ops::detail::volta
