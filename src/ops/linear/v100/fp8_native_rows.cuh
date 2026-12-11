#pragma once

#include "ops/linear/v100/dot.cuh"
#include "ops/linear/v100/projection.h"

namespace ninfer::ops::detail::volta::native_rows {

// Native-layout FP8 contraction: sixteen code bytes per lane and one output
// row per warp. Reuse decoded weights across token tiles and activations across
// gate/up planes; retain output-owned recovery and complete epilogues.
inline constexpr int code_bytes = 16;
inline constexpr int output_rows = 1;

template <int Bytes, int Rows, int Tokens, ProjectionOutput Mode>
__global__ void project(const __nv_bfloat16* input, const std::uint8_t* codes,
                        const __nv_bfloat16* scales, int columns, int first_row, int rows,
                        __nv_bfloat16* dst, const __nv_bfloat16* bias, float limit) {
    static_assert(Bytes == 8 || Bytes == 16);
    static_assert(Rows == 1 || Rows == 2);
    static_assert(Tokens >= 1 && Tokens <= 5);
    constexpr int projections = Mode == ProjectionOutput::SwiGLU ? 2 : 1;
    const int lane = threadIdx.x % 32;
    const std::int64_t row0 =
        (std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * Rows;
    if (row0 >= rows) return;
    const int first_token = blockIdx.y * Tokens;
    input += std::int64_t(first_token) * columns;
    float even[Rows][projections][Tokens]{}, odd[Rows][projections][Tokens]{};
    for (std::int64_t k = lane * Bytes; k < columns; k += 32 * Bytes) {
        // One activation load is shared by all output rows and gate/up planes.
        uint4 activation[Tokens][Bytes / 8];
#pragma unroll
        for (int t = 0; t < Tokens; ++t)
#pragma unroll
            for (int chunk = 0; chunk < Bytes / 8; ++chunk)
                activation[t][chunk] = common::load_vec<uint4>(
                    input + std::int64_t(t) * columns + k + chunk * 8);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (row0 + r >= rows) continue;
#pragma unroll
            for (int p = 0; p < projections; ++p) {
                const auto row = first_row + row0 + r + std::int64_t(p) * rows;
                unsigned words[Bytes / 4];
                if constexpr (Bytes == 8) {
                    const uint2 packed = common::load_vec<uint2>(codes + row * columns + k);
                    words[0] = packed.x;
                    words[1] = packed.y;
                } else {
                    const uint4 packed = common::load_vec<uint4>(codes + row * columns + k);
                    words[0] = packed.x;
                    words[1] = packed.y;
                    words[2] = packed.z;
                    words[3] = packed.w;
                }
#pragma unroll
                for (int group = 0; group < Bytes / 4; ++group) {
                    float weights[4];
                    decode_fp8_quad(words[group], weights);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        const uint4 a = activation[t][group / 2];
                        const unsigned lo = group % 2 == 0 ? a.x : a.z;
                        const unsigned hi = group % 2 == 0 ? a.y : a.w;
                        even[r][p][t] = fmaf(weights[0], __uint_as_float(lo << 16), even[r][p][t]);
                        odd[r][p][t] =
                            fmaf(weights[1], __uint_as_float(lo & 0xffff0000u), odd[r][p][t]);
                        even[r][p][t] = fmaf(weights[2], __uint_as_float(hi << 16), even[r][p][t]);
                        odd[r][p][t] =
                            fmaf(weights[3], __uint_as_float(hi & 0xffff0000u), odd[r][p][t]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (row0 + r >= rows) continue;
#pragma unroll
        for (int p = 0; p < projections; ++p) {
            const auto row = first_row + row0 + r + std::int64_t(p) * rows;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float total = even[r][p][t] + odd[r][p][t];
#pragma unroll
                for (int step = 16; step; step /= 2)
                    total += __shfl_down_sync(0xffffffffu, total, step);
                even[r][p][t] = total * __bfloat162float(scales[row]);
            }
        }
        if (!lane) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const auto row = first_row + row0 + r;
                const auto* x = input + std::int64_t(t) * columns;
                float value = finish_fp8_projection(even[r][0][t], x, codes, scales, row, columns);
                if (bias) value += __bfloat162float(bias[row]);
                if constexpr (Mode == ProjectionOutput::SwiGLU) {
                    float up = finish_fp8_projection(even[r][1][t], x, codes, scales,
                                                      row + rows, columns);
                    if (bias) up += __bfloat162float(bias[row + rows]);
                    if (limit > 0) {
                        value = fminf(value, limit);
                        up = fminf(fmaxf(up, -limit), limit);
                    }
                    value = value / (1.f + expf(-value)) * up;
                }
                const auto index = std::int64_t(first_token + t) * rows + row0 + r;
                if constexpr (Mode == ProjectionOutput::Add) value += __bfloat162float(dst[index]);
                dst[index] = __float2bfloat16_rn(value);
            }
        }
    }
}

inline bool try_launch(const Tensor& x, const Weight& w, int first_row, const Tensor& out,
                        cudaStream_t stream, const Tensor* bias, ProjectionOutput mode, float limit) {
    if (w.qtype != QType::FP8_E4M3FN_ROW_BF16 || x.ne[1] < 1 || x.ne[1] > 8 || x.ne[1] == 7 ||
        w.k % code_bytes || reinterpret_cast<std::uintptr_t>(w.qdata) % code_bytes ||
        reinterpret_cast<std::uintptr_t>(x.data) % 16)
        return false;
    auto launch = [&]<int Tokens, ProjectionOutput Mode>() {
        constexpr int warps = 8;
        const dim3 grid((static_cast<unsigned>(out.ne[0]) + warps * output_rows - 1) /
                            (warps * output_rows), x.ne[1] / Tokens);
        project<code_bytes, output_rows, Tokens, Mode><<<grid, warps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const __nv_bfloat16*>(w.scales), w.k, first_row, out.ne[0],
            static_cast<__nv_bfloat16*>(out.data),
            bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr,
            limit);
    };
    auto widths = [&]<ProjectionOutput Mode>() {
        switch (x.ne[1]) {
        case 2: return launch.template operator()<2, Mode>();
        case 3:
        case 6: return launch.template operator()<3, Mode>();
        case 4:
        case 8: return launch.template operator()<4, Mode>();
        case 5: return launch.template operator()<5, Mode>();
        default: return launch.template operator()<1, Mode>();
        }
    };
    switch (mode) {
    case ProjectionOutput::Bf16: widths.template operator()<ProjectionOutput::Bf16>(); break;
    case ProjectionOutput::Add: widths.template operator()<ProjectionOutput::Add>(); break;
    case ProjectionOutput::SwiGLU: widths.template operator()<ProjectionOutput::SwiGLU>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
} // namespace ninfer::ops::detail::volta::native_rows
