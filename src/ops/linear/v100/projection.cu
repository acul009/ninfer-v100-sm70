#include "ops/linear/v100/projection.h"
#include "ops/linear/v100/dot.cuh"

namespace ninfer::ops::detail::volta {
namespace {
constexpr int warps = 8;

template <bool Fp8, ProjectionOutput Mode>
__global__ void project(const __nv_bfloat16* input, const void* weights,
                        const __nv_bfloat16* scales, int columns, int first_row, int rows,
                        int tokens, void* output, const __nv_bfloat16* bias, float limit) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * warps + threadIdx.x / 32;
    if (row >= rows) return;
    for (std::int64_t t = blockIdx.y; t < tokens; t += gridDim.y) {
        const auto* x = input + t * columns;
        float total   = dot<Fp8>(x, weights, scales, first_row + row, columns);
        if (bias) total += __bfloat162float(bias[first_row + row]);
        if constexpr (Mode == ProjectionOutput::SwiGLU) {
            float up = dot<Fp8>(x, weights, scales, first_row + row + rows, columns);
            if (bias) up += __bfloat162float(bias[first_row + row + rows]);
            if (limit > 0) {
                total = fminf(total, limit);
                up    = fminf(fmaxf(up, -limit), limit);
            }
            total = total / (1.f + expf(-total)) * up;
        }
        if (!(threadIdx.x % 32)) {
            const auto idx = t * rows + row;
            auto* dst = static_cast<__nv_bfloat16*>(output);
            if constexpr (Mode == ProjectionOutput::Add) total += __bfloat162float(dst[idx]);
            dst[idx] = __float2bfloat16_rn(total);
        }
    }
}
} // namespace

void validate_projection_profile(QType format, int rows, int columns) {
    if ((format != QType::FP8_E4M3FN_ROW_BF16 && format != QType::BF16) || rows <= 0 ||
        columns <= 0)
        throw std::invalid_argument(
            "V100 linear requires a positive BF16 or row-scaled FP8 matrix");
}

void project_rows(const Tensor& x, const Weight& w, int first_row, const Tensor& out,
                  cudaStream_t stream, const Tensor* bias, ProjectionOutput mode, float limit) {
    const dim3 grid((static_cast<unsigned>(out.ne[0]) + warps - 1) / warps,
                    std::min(x.ne[1], 65535));
    auto launch = [&]<bool Fp8, ProjectionOutput Mode>() {
        project<Fp8, Mode><<<grid, warps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), w.qdata,
            static_cast<const __nv_bfloat16*>(w.scales), w.k, first_row, out.ne[0], x.ne[1],
            out.data, bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, limit);
    };
    auto dispatch = [&]<ProjectionOutput Mode>() {
        if (w.qtype == QType::BF16)
            launch.template operator()<false, Mode>();
        else
            launch.template operator()<true, Mode>();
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
