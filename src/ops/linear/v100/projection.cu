#include "ops/linear/v100/projection.h"
#include "ops/linear/v100/dot.cuh"
#include "ops/linear/v100/fp8_token_tile.cuh"
#include "ops/linear/v100/fp8_prefill.cuh"
#include "ops/linear/v100/fp8_native_rows.cuh"
#include "ops/linear/v100/q4_dot.cuh"
#include "ops/linear/v100/q8_dot.cuh"

namespace ninfer::ops::detail::volta {
namespace {
constexpr int warps = 8;

template <QType Format>
__device__ float projection_dot(const __nv_bfloat16* input, const void* weights, const void* scales,
                                std::int64_t row, int columns) {
    if constexpr (Format == QType::Q8_G32_FP16)
        return q8_g32_dot(input, static_cast<const std::int8_t*>(weights),
                          static_cast<const __half*>(scales), row, columns);
    else if constexpr (Format == QType::Q4_G64_FP16)
        return q4_g64_dot(input, weights, scales, row, columns);
    else {
        constexpr bool fp8 = Format == QType::FP8_E4M3FN_ROW_BF16;
        const float value = dot<fp8>(
            input, weights, static_cast<const __nv_bfloat16*>(scales), row, columns);
        if constexpr (fp8)
            if (threadIdx.x % 32 == 0)
                return finish_fp8_projection(value, input, weights, scales, row, columns);
        return value;
    }
}

template <QType Format, ProjectionOutput Mode>
__global__ void project(const __nv_bfloat16* input, const void* weights, const void* scales,
                        int columns, int first_row, int rows, int tokens, void* output,
                        const __nv_bfloat16* bias, float limit) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * warps + threadIdx.x / 32;
    if (row >= rows) return;
    for (std::int64_t t = blockIdx.y; t < tokens; t += gridDim.y) {
        const auto* x = input + t * columns;
        float total   = projection_dot<Format>(x, weights, scales, first_row + row, columns);
        if (bias) total += __bfloat162float(bias[first_row + row]);
        if constexpr (Mode == ProjectionOutput::SwiGLU) {
            float up = projection_dot<Format>(x, weights, scales, first_row + row + rows, columns);
            if (bias) up += __bfloat162float(bias[first_row + row + rows]);
            if (limit > 0) {
                total = fminf(total, limit);
                up    = fminf(fmaxf(up, -limit), limit);
            }
            total = total / (1.f + expf(-total)) * up;
        }
        if (!(threadIdx.x % 32)) {
            const auto idx = t * rows + row;
            auto* dst      = static_cast<__nv_bfloat16*>(output);
            if constexpr (Mode == ProjectionOutput::Add) total += __bfloat162float(dst[idx]);
            dst[idx] = __float2bfloat16_rn(total);
        }
    }
}
} // namespace

void validate_projection_profile(QType format, int rows, int columns) {
    if ((format != QType::FP8_E4M3FN_ROW_BF16 && format != QType::BF16 &&
         format != QType::Q8_G32_FP16 && format != QType::Q4_G64_FP16) ||
        rows <= 0 || columns <= 0 || (format == QType::Q8_G32_FP16 && columns % 32) ||
        (format == QType::Q4_G64_FP16 && columns % 64))
        throw std::invalid_argument("V100 linear: unsupported projection format or dimensions");
}

void project_rows(const Tensor& x, const Weight& w, int first_row, const Tensor& out,
                  cudaStream_t stream, const Tensor* bias, ProjectionOutput mode, float limit) {
    if (dense_prefill::try_launch(x, w, first_row, out, stream, bias, mode)) return;
    if (native_rows::try_launch(x, w, first_row, out, stream, bias, mode, limit)) return;
    const dim3 grid((static_cast<unsigned>(out.ne[0]) + warps - 1) / warps,
                    std::min(x.ne[1], 65535));
    auto launch = [&]<QType Format, ProjectionOutput Mode>() {
        project<Format, Mode><<<grid, warps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales, w.k, first_row, out.ne[0],
            x.ne[1], out.data, bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr,
            limit);
    };
    auto dispatch = [&]<ProjectionOutput Mode>() {
        if (dispatch_fp8_token_tile<true>(x, w, [&]<int Tokens>() {
                const dim3 tile_grid(grid.x, x.ne[1] / Tokens);
                project_token_tile<Tokens, Mode><<<tile_grid, warps * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const __nv_bfloat16*>(w.scales), w.k, first_row, out.ne[0],
                    static_cast<__nv_bfloat16*>(out.data),
                    bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, limit);
            }))
            return;
        if (w.qtype == QType::BF16)
            launch.template operator()<QType::BF16, Mode>();
        else if (w.qtype == QType::Q4_G64_FP16)
            launch.template operator()<QType::Q4_G64_FP16, Mode>();
        else if (w.qtype == QType::Q8_G32_FP16)
            launch.template operator()<QType::Q8_G32_FP16, Mode>();
        else
            launch.template operator()<QType::FP8_E4M3FN_ROW_BF16, Mode>();
    };
    switch (mode) {
    case ProjectionOutput::Bf16:
        dispatch.template operator()<ProjectionOutput::Bf16>();
        break;
    case ProjectionOutput::Add:
        dispatch.template operator()<ProjectionOutput::Add>();
        break;
    case ProjectionOutput::SwiGLU:
        dispatch.template operator()<ProjectionOutput::SwiGLU>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::volta
