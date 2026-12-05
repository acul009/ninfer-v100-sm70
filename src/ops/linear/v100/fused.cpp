#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/linear/split/operands.h"
#include "ops/linear/v100/projection.h"

#include <cmath>

namespace ninfer::ops {
namespace {
namespace volta = detail::volta;

void fused(const Tensor& x, const Weight& w, const Tensor* bias, Tensor& out, LinearPolicy policy,
           MemoryArena* workspace, CudaExecutionView execution, volta::ProjectionOutput mode,
           float limit) {
    (void)linear_workspace_capacity_bytes(w.qtype, w.n, w.k, policy, x.ne[1], x.ne[1]);
    const bool swiglu = mode == volta::ProjectionOutput::SwiGLU;
    if ((swiglu && w.n % 2) || out.ne[0] != (swiglu ? w.n / 2 : w.n))
        throw std::invalid_argument("V100 fused linear: invalid output rows");
    if (workspace && workspace->device() != execution.device())
        throw std::invalid_argument("V100 fused linear: workspace is on another device");
    std::span<const Tensor> outputs(&out, 1);
    detail::linear_split::validate_operands(x, {w}, outputs, execution);
    if (bias) detail::linear_split::validate_bias(*bias, w.n, outputs, execution);
    volta::project_rows(x, w, 0, out, execution.stream(), bias, mode, limit);
}

float clamp_limit(float limit) {
    if (!std::isfinite(limit) || limit <= 0)
        throw std::invalid_argument("linear_swiglu: invalid clamp limit");
    return limit;
}
} // namespace

std::size_t linear_add_workspace_capacity_bytes(QType q, int n, int k, LinearPolicy policy,
                                                int first, int last) {
    return linear_workspace_capacity_bytes(q, n, k, policy, first, last);
}

std::size_t linear_add_workspace_capacity_bytes(QType q, int n, int k, int first, int last) {
    return linear_add_workspace_capacity_bytes(q, n, k, LinearPolicy::A16Only, first, last);
}

void linear_add(const Tensor& x, const Weight& w, Tensor& y, LinearPolicy policy, MemoryArena& ws,
                CudaExecutionView exec) {
    fused(x, w, nullptr, y, policy, &ws, exec, volta::ProjectionOutput::Add, 0);
}

void linear_add(const Tensor& x, const Weight& w, Tensor& y, MemoryArena& ws,
                CudaExecutionView exec) {
    linear_add(x, w, y, LinearPolicy::A16Only, ws, exec);
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType q, int n, int k, LinearPolicy policy,
                                                   int first, int last) {
    if (n % 2) throw std::invalid_argument("linear_swiglu: gate/up rows must be even");
    return linear_workspace_capacity_bytes(q, n, k, policy, first, last);
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType q, int n, int k, int first, int last) {
    return linear_swiglu_workspace_capacity_bytes(q, n, k, LinearPolicy::A16Only, first, last);
}

std::size_t linear_swiglu_bias_workspace_capacity_bytes(QType q, int n, int k, LinearPolicy policy,
                                                        int first, int last) {
    return linear_swiglu_workspace_capacity_bytes(q, n, k, policy, first, last);
}

void linear_swiglu(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy pol, MemoryArena& ws,
                   CudaExecutionView exec) {
    fused(x, w, nullptr, out, pol, &ws, exec, volta::ProjectionOutput::SwiGLU, 0);
}

void linear_swiglu(const Tensor& x, const Weight& w, Tensor& out, MemoryArena& ws,
                   CudaExecutionView exec) {
    linear_swiglu(x, w, out, LinearPolicy::A16Only, ws, exec);
}

void linear_swiglu(const Tensor& x, const Weight& w, Tensor& out, float limit, LinearPolicy pol,
                   MemoryArena& ws, CudaExecutionView exec) {
    fused(x, w, nullptr, out, pol, &ws, exec, volta::ProjectionOutput::SwiGLU, clamp_limit(limit));
}

void linear_swiglu(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out, float limit,
                   LinearPolicy pol, MemoryArena& ws, CudaExecutionView exec) {
    fused(x, w, &bias, out, pol, &ws, exec, volta::ProjectionOutput::SwiGLU, clamp_limit(limit));
}

void linear_swiglu(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out, float limit,
                   CudaExecutionView exec) {
    fused(x, w, &bias, out, LinearPolicy::A16Only, nullptr, exec, volta::ProjectionOutput::SwiGLU,
          clamp_limit(limit));
}
} // namespace ninfer::ops
