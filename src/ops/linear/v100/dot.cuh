#pragma once
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::volta {
// Convert four native-layout E4M3FN codes together. Each byte contributes the
// high and low bytes of an FP16 encoding scaled by 2^-8; PRMT interleaves them.
__device__ __forceinline__ void decode_fp8_quad(unsigned codes, float (&values)[4]) {
    const unsigned magnitude = codes & 0x7f7f7f7fu;
    // Adding one sets bit 7 only for the reserved magnitudes, without byte carries.
    const unsigned nan      = (magnitude + 0x01010101u) & 0x80808080u;
    const unsigned high     = ((magnitude & 0x7e7e7e7eu) >> 1) | (codes & 0x80808080u);
    const unsigned nan_high = high ^ (nan >> 1) ^ (nan >> 7);
    const unsigned low      = ((codes << 7) & 0x80808080u) ^ nan;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const unsigned bits  = __byte_perm(low, nan_high, pair == 0 ? 0x5140 : 0x7362);
        values[2 * pair]     = __half2float(__ushort_as_half(bits)) * 256.0f;
        values[2 * pair + 1] = __half2float(__ushort_as_half(bits >> 16)) * 256.0f;
    }
}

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
            float decoded[4];
            decode_fp8_quad(packed, decoded);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const unsigned activation = pair == 0 ? activations.x : activations.y;
                total = fmaf(decoded[2 * pair], __uint_as_float(activation << 16), total);
                odd   = fmaf(decoded[2 * pair + 1], __uint_as_float(activation & 0xffff0000u), odd);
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

// Only the output-owning lane calls this recovery. The representable answer
// may be finite even if FP32 overflows before cancellation or row scaling.
static __device__ __noinline__ float fp8_projection_wide(const __nv_bfloat16* input,
                                                         const std::uint8_t* codes,
                                                         float scale, int columns) {
    double sum = 0.;
    for (int k = 0; k < columns; ++k)
        sum += double(__bfloat162float(input[k])) * double(common::decode_e4m3(codes[k]));
    return static_cast<float>(sum * double(scale));
}

__device__ __forceinline__ float finish_fp8_projection(float value, const __nv_bfloat16* input,
                                                       const void* weights, const void* scales,
                                                       std::int64_t row, int columns) {
    if (isfinite(value)) return value;
    const auto* codes = static_cast<const std::uint8_t*>(weights) + row * columns;
    const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(scales)[row]);
    return fp8_projection_wide(input, codes, scale, columns);
}
} // namespace ninfer::ops::detail::volta
