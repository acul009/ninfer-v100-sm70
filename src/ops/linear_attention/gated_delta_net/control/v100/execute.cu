#include "ops/linear_attention/gated_delta_net/control/execute.h"
#include "ops/linear_attention/gated_delta_net/control/kernels/gemv.cuh"
#include "ops/linear_attention/gated_delta_net/control/kernels/norm.cuh"
#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail::gdn_control {
namespace {
constexpr int kColumns = 4;
constexpr int kThreads = 128;

template <int Heads, int Hidden>
void project(const Tensor& x, const Weights& weights, const Tensor& a_log, const Tensor& dt_bias,
             GdnControlOutputs out, cudaStream_t stream) {
    const auto* a = static_cast<const __nv_bfloat16*>(weights.first->qdata);
    const auto* b = weights.second ? static_cast<const __nv_bfloat16*>(weights.second->qdata)
                                   : a + Heads * Hidden;
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    auto* gate = static_cast<float*>(out.g.data);
    auto* beta = static_cast<float*>(out.beta.data);
    for (std::int64_t start = 0; start < x.ne[1]; start += kColumns * 65535) {
        const int count = std::min<std::int64_t>(x.ne[1] - start, kColumns * 65535);
        const dim3 grid(2 * Heads, (count + kColumns - 1) / kColumns);
        tiled_gemv_kernel<Heads, Hidden, kColumns, kThreads><<<grid, kThreads, 0, stream>>>(
            input + start * Hidden, a, b, static_cast<const float*>(a_log.data),
            static_cast<const float*>(dt_bias.data), gate + start * Heads, beta + start * Heads,
            count);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int Heads, int Hidden>
void project_normalized(const Tensor& x, const Tensor& gain, float eps, const Weights& weights,
                        const Tensor& a_log, const Tensor& dt_bias, GdnNormControlOutputs out,
                        cudaStream_t stream) {
    const auto* a = static_cast<const __nv_bfloat16*>(weights.first->qdata);
    const auto* b = weights.second ? static_cast<const __nv_bfloat16*>(weights.second->qdata)
                                   : a + Heads * Hidden;
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    auto* normalized = static_cast<__nv_bfloat16*>(out.normalized.data);
    auto* gate = static_cast<float*>(out.control.g.data);
    auto* beta = static_cast<float*>(out.control.beta.data);
    for (std::int64_t start = 0; start < x.ne[1]; start += kColumns * 65535) {
        const int count = std::min<std::int64_t>(x.ne[1] - start, kColumns * 65535);
        const dim3 grid(Heads, (count + kColumns - 1) / kColumns);
        norm_simt_kernel<kColumns, kThreads, Hidden, Heads><<<grid, kThreads, 0, stream>>>(
            input + start * Hidden, static_cast<const __nv_bfloat16*>(gain.data), a, b,
            static_cast<const float*>(a_log.data), static_cast<const float*>(dt_bias.data),
            normalized + start * Hidden, gate + start * Heads, beta + start * Heads, count, eps);
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace

Plan select_projection_plan(Geometry, std::int32_t columns) {
    validate_interval(columns, columns);
    return {Kernel::TiledGemv, kColumns};
}

NormPlan select_norm_plan(Geometry geometry, std::int32_t columns) {
    if (geometry.input_rows == 2560)
        throw std::invalid_argument("gdn_control: unsupported norm geometry");
    return {NormKernel::Simt, select_projection_plan(geometry, columns), {}};
}

std::size_t capacity(Geometry geometry, bool norm, std::int32_t first, std::int32_t last) {
    validate_interval(first, last);
    if (norm) (void)select_norm_plan(geometry, first);
    return 0;
}

void execute_projection(const Tensor& x, const Weights& weights, const Tensor& a_log,
                        const Tensor& dt_bias, GdnControlOutputs out, Plan, Scratch,
                        CudaExecutionView execution) {
    switch (weights.geometry.input_rows) {
    case 2048: return project<32, 2048>(x, weights, a_log, dt_bias, out, execution.stream());
    case 2560: return project<48, 2560>(x, weights, a_log, dt_bias, out, execution.stream());
    case 5120: return project<48, 5120>(x, weights, a_log, dt_bias, out, execution.stream());
    default: throw std::logic_error("gdn_control: missing Volta projection geometry");
    }
}

void execute_norm(const Tensor& x, const Tensor& norm_weight, float eps, const Weights& weights,
                  const Tensor& a_log, const Tensor& dt_bias, GdnNormControlOutputs out,
                  NormPlan, Scratch, CudaExecutionView execution) {
    if (weights.geometry.input_rows == 5120)
        project_normalized<48, 5120>(x, norm_weight, eps, weights, a_log, dt_bias, out,
                                     execution.stream());
    else
        project_normalized<32, 2048>(x, norm_weight, eps, weights, a_log, dt_bias, out,
                                     execution.stream());
}
} // namespace ninfer::ops::detail::gdn_control
