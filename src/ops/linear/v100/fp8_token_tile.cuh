#pragma once

#include "ops/linear/v100/dot.cuh"
#include "ops/linear/v100/projection.h"

namespace ninfer::ops::detail::volta {

// Dispatch only complete tiles with naturally aligned vector loads.
template <bool IncludePrefill = false, class Launch>
bool dispatch_fp8_token_tile(const Tensor& x, const Weight& w, Launch launch) {
    if (w.qtype != QType::FP8_E4M3FN_ROW_BF16 || w.k % 4 ||
        reinterpret_cast<std::uintptr_t>(w.qdata) % 4 ||
        reinterpret_cast<std::uintptr_t>(x.data) % 8)
        return false;
    switch (x.ne[1]) {
    case 2:
        launch.template operator()<2>();
        break;
    case 3:
    case 6:
        launch.template operator()<3>();
        break;
    case 128:
        if constexpr (!IncludePrefill) return false;
        [[fallthrough]];
    case 4:
    case 8:
        launch.template operator()<4>();
        break;
    case 5:
        launch.template operator()<5>();
        break;
    default:
        return false;
    }
    return true;
}

template <int Tokens>
__device__ __forceinline__ void fp8_tile_dot(const __nv_bfloat16* input, const std::uint8_t* codes,
                                             const __nv_bfloat16* scales, std::int64_t row,
                                             int columns, float (&totals)[Tokens]) {
    float odd[Tokens]{};
#pragma unroll
    for (int t = 0; t < Tokens; ++t) totals[t] = 0.0F;
    codes += row * columns;
    for (std::int64_t k = (threadIdx.x % 32) * 4; k < columns; k += 128) {
        const unsigned packed = common::load_vec<unsigned>(codes + k);
        float weights[4];
        decode_fp8_quad(packed, weights);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint2 a = common::load_vec<uint2>(input + std::int64_t(t) * columns + k);
            totals[t]     = fmaf(weights[0], __uint_as_float(a.x << 16), totals[t]);
            odd[t]        = fmaf(weights[1], __uint_as_float(a.x & 0xffff0000u), odd[t]);
            totals[t]     = fmaf(weights[2], __uint_as_float(a.y << 16), totals[t]);
            odd[t]        = fmaf(weights[3], __uint_as_float(a.y & 0xffff0000u), odd[t]);
        }
    }
    const float scale = __bfloat162float(scales[row]);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        totals[t] += odd[t];
#pragma unroll
        for (int step = 16; step; step /= 2)
            totals[t] += __shfl_down_sync(0xffffffffu, totals[t], step);
        totals[t] *= scale;
    }
}

template <int Tokens, ProjectionOutput Mode>
__global__ void project_token_tile(const __nv_bfloat16* input, const std::uint8_t* codes,
                                   const __nv_bfloat16* scales, int columns, int first_row,
                                   int rows, __nv_bfloat16* dst, const __nv_bfloat16* bias,
                                   float limit) {
    const std::int64_t row = std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int first_token = blockIdx.y * Tokens;
    input += std::int64_t(first_token) * columns;
    float gate[Tokens], up[Tokens];
    fp8_tile_dot(input, codes, scales, first_row + row, columns, gate);
    if constexpr (Mode == ProjectionOutput::SwiGLU)
        fp8_tile_dot(input, codes, scales, first_row + row + rows, columns, up);
    if (threadIdx.x % 32) return;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const auto* token = input + std::int64_t(t) * columns;
        float value = finish_fp8_projection(gate[t], token, codes, scales, first_row + row, columns);
        if (bias) value += __bfloat162float(bias[first_row + row]);
        if constexpr (Mode == ProjectionOutput::SwiGLU) {
            float u = finish_fp8_projection(up[t], token, codes, scales,
                                            first_row + row + rows, columns);
            if (bias) u += __bfloat162float(bias[first_row + row + rows]);
            if (limit > 0) {
                value = fminf(value, limit);
                u     = fminf(fmaxf(u, -limit), limit);
            }
            value = value / (1.f + expf(-value)) * u;
        }
        const auto idx = std::int64_t(first_token + t) * rows + row;
        if constexpr (Mode == ProjectionOutput::Add) value += __bfloat162float(dst[idx]);
        dst[idx] = __float2bfloat16_rn(value);
    }
}
} // namespace ninfer::ops::detail::volta
