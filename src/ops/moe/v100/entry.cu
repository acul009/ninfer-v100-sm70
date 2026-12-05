#include "ops/common/quant/nvfp4.h"
#include "ops/common/quant/fp8.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/resolve.cuh"
#include "ops/moe/kernels/cuda/launch.h"
#include "ops/moe/operands.h"
#include "ops/moe/workspace.h"

#include <cuda_bf16.h>

namespace ninfer::ops {
namespace {
namespace kernel = detail::moe_cuda;
namespace fp4    = kernel::block_scaled::nvfp4;
using BF         = __nv_bfloat16;
using Shape      = kernel::SwiGLUH2048I512E256K8;
constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
constexpr int chunk = 128, warps = 4;
constexpr unsigned full = 0xffffffffu;

struct Matrix {
    fp4::Matrix packed{};
    const unsigned char* fp8{};
    const BF* scale{};

    __device__ float value(int row, int k, int width) const {
        if (fp8) return common::decode_e4m3(fp8[row * width + k]);
        unsigned byte      = packed.codes[(row * width + k) / 2];
        unsigned code      = (byte >> ((k & 1) * 4)) & 15;
        const float lut[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        float mag          = lut[code & 7];
        return (code & 8 ? -mag : mag) *
               common::decode_e4m3(packed.scales[common::nvfp4_scale_byte_offset(row, k / 16, width)]);
    }

    __device__ float scale_dot(float sum, int row) const {
        return fp8 ? sum * __bfloat162float(scale[row]) : sum / packed.divisor;
    }
};

Matrix shared_matrix(const Weight& w) {
    return {{}, static_cast<const unsigned char*>(w.qdata), static_cast<const BF*>(w.scales)};
}

__device__ float sum(float v) {
    for (int d = 16; d; d /= 2) v += __shfl_down_sync(full, v, d);
    return v;
}

__global__ void score(const BF* x, const BF* control, float* scores, bool shared_only) {
    int row = blockIdx.x * warps + threadIdx.x / 32;
    if (shared_only) row += E;
    if (row > E) return;
    float v = 0;
    for (int k = threadIdx.x % 32; k < H; k += 32)
        v = fmaf(__bfloat162float(control[row * H + k]), __bfloat162float(x[blockIdx.y * H + k]),
                 v);
    v = sum(v);
    if (!(threadIdx.x % 32)) scores[blockIdx.y * (E + 1) + row] = v;
}

__global__ void select(const float* scores, int* ids, float* coeff, float* shared,
                       kernel::TokenValidity validity) {
    const int t       = blockIdx.x;
    const bool active = validity.contains(t);
    scores += t * (E + 1);
    shared[t] = active ? 1.f / (1.f + expf(-scores[E])) : 0;
    if (!ids) return;
    ids += t * K;
    coeff += t * K;
    int winners[K];
    for (int i = 0; i < K; ++i) winners[i] = -1;
    if (active) {
        for (int e = 0; e < E; ++e) {
            int pos = K;
            while (pos && (winners[pos - 1] < 0 || scores[e] > scores[winners[pos - 1]])) --pos;
            if (pos < K) {
                for (int i = K - 1; i > pos; --i) winners[i] = winners[i - 1];
                winners[pos] = e;
            }
        }
    }
    float total = 0;
    for (int i = 0; i < K; ++i) {
        ids[i]   = winners[i];
        coeff[i] = active ? expf(scores[winners[i]] - scores[winners[0]]) : 0;
        total += coeff[i];
    }
    if (active)
        for (int i = 0; i < K; ++i) coeff[i] /= total;
}

struct Assignments {
    const int* ids;
    const float* coefficients;
    const int* mask;
    const float* shared_coefficients;
    ExpertSubsetKind subset;
    int routed_slots;

    __device__ int slots() const { return routed_slots + (shared_coefficients != nullptr); }

    __device__ bool matrix(int token, int slot, ExpertMatrixDeviceView bank, Matrix shared,
                           Matrix& m) const {
        if (slot == routed_slots) {
            m = shared;
            return true;
        }
        int id = ids[token * K + slot];
        if (!kernel::expert_in_subset(subset, mask, id)) return false;
        m.packed = fp4::resolve<true>(bank, id);
        return m.packed.codes != nullptr;
    }
};

__global__ void product(const BF* x, ExpertMatrixDeviceView bank, Matrix shared, Assignments a,
                        kernel::TokenValidity valid, float* intermediate) {
    const int row = blockIdx.x * warps + threadIdx.x / 32, t = blockIdx.y, slot = blockIdx.z;
    Matrix m{};
    if (!valid.contains(t)) return;
    if (!a.matrix(t, slot, bank, shared, m)) {
        // Gate/up and down may publish independent absent-entry sentinels.
        if (!(threadIdx.x % 32)) intermediate[(t * a.slots() + slot) * I + row] = 0;
        return;
    }
    float gate = 0, up = 0;
    for (int k = threadIdx.x % 32; k < H; k += 32) {
        float v = __bfloat162float(x[t * H + k]);
        gate    = fmaf(m.value(row, k, H), v, gate);
        up      = fmaf(m.value(row + I, k, H), v, up);
    }
    gate = m.scale_dot(sum(gate), row);
    up   = m.scale_dot(sum(up), row + I);
    if (!(threadIdx.x % 32))
        intermediate[(t * a.slots() + slot) * I + row] = gate / (1.f + expf(-gate)) * up;
}

__global__ void project_down(const float* intermediate, ExpertMatrixDeviceView bank, Matrix shared,
                             Assignments a, kernel::TokenValidity valid, void* output, bool bf16,
                             bool add) {
    const int row = blockIdx.x * warps + threadIdx.x / 32, t = blockIdx.y, idx = t * H + row;
    const bool active = valid.contains(t);
    if (!active && add) return;
    float total      = 0;
    bool contributed = false;
    for (int slot = 0; active && slot < a.slots(); ++slot) {
        Matrix m{};
        if (!a.matrix(t, slot, bank, shared, m)) continue;
        float dot = 0;
        for (int k = threadIdx.x % 32; k < I; k += 32)
            dot = fmaf(m.value(row, k, I), intermediate[(t * a.slots() + slot) * I + k], dot);
        const float coefficient =
            slot == a.routed_slots ? a.shared_coefficients[t] : a.coefficients[t * K + slot];
        total       = fmaf(m.scale_dot(sum(dot), row), coefficient, total);
        contributed = true;
    }
    if (threadIdx.x % 32 || (add && !contributed)) return;
    if (bf16) {
        auto* y = static_cast<BF*>(output);
        y[idx]  = __float2bfloat16_rn(add ? total + __bfloat162float(y[idx]) : total);
    } else
        static_cast<float*>(output)[idx] = total;
}

void check_route(RouteProfile p) {
    if (p.hidden != H || p.experts != E || p.top_k != K)
        throw std::invalid_argument("V100 MoE requires H2048 E256 K8");
}

void check_experts(const RoutedSwiGLUProfile& p) {
    check_route({p.ffn.hidden, p.experts, p.top_k});
    detail::validate_expert_profile(p);
    if (p.ffn.gate_up_type != QType::NVFP4)
        throw std::invalid_argument("V100 MoE requires NVFP4 experts");
}

enum class Operation { Route, Routed, Complete };

struct Storage {
    Tensor scores, hidden, shared;
    ExpertRoutes routes;
};

template <class Arena>
Storage allocate(Arena& arena, Operation op, int n, ExpertSubsetKind subset, bool shared) {
    Storage s;
    if (op != Operation::Routed) s.scores = arena.alloc(DType::FP32, {E + 1, n});
    if (op == Operation::Complete) {
        if (subset != ExpertSubsetKind::None) s.routes = detail::allocate_routes(arena, K, n);
        s.shared = arena.alloc(DType::FP32, {n});
    }
    const int slots = (subset == ExpertSubsetKind::None ? 0 : K) + int(shared);
    if (op != Operation::Route && slots) s.hidden = arena.alloc(DType::FP32, {I, slots, n});
    return s;
}

std::size_t capacity(Operation op, int first, int last, ExpertSubsetKind subset, bool shared) {
    detail::validate_interval(first, last);
    detail::validate_subset_kind(subset);
    WorkspaceLayoutBuilder layout;
    allocate(layout, op, std::min(chunk, last), subset, shared);
    return layout.peak_bytes(1);
}

template <class F>
void slices(MemoryArena& arena, int n, F run) {
    for (std::int64_t start = 0; start < n; start += chunk) {
        auto scope = arena.scope();
        run(static_cast<int>(start), std::min(chunk, n - static_cast<int>(start)));
    }
}

void route(const Tensor& x, const Weight& control, ExpertRoutes routes, Tensor shared,
           Tensor scores, kernel::TokenValidity validity, int n, CudaExecutionView exec) {
    bool shared_only = !routes.ids.data;
    score<<<dim3(shared_only ? 1 : (E + warps) / warps, n), warps * 32, 0, exec.stream()>>>(
        static_cast<const BF*>(x.data), static_cast<const BF*>(control.qdata),
        static_cast<float*>(scores.data), shared_only);
    CUDA_CHECK(cudaGetLastError());
    select<<<n, 1, 0, exec.stream()>>>(
        static_cast<const float*>(scores.data), static_cast<int*>(routes.ids.data),
        static_cast<float*>(routes.coefficients.data), static_cast<float*>(shared.data), validity);
    CUDA_CHECK(cudaGetLastError());
}

void experts(const Tensor& x, const CudaSwiGLUExperts& weights, ExpertRoutes routes,
             ExpertSubset subset, const SwiGLUWeights* shared, Tensor coefficient, MoeEpilogue mode,
             Tensor out, Tensor intermediate, kernel::TokenValidity validity, int n,
             CudaExecutionView exec) {
    Assignments a{static_cast<const int*>(routes.ids.data),
                  static_cast<const float*>(routes.coefficients.data),
                  static_cast<const int*>(subset.mask.data),
                  static_cast<const float*>(coefficient.data),
                  subset.kind,
                  subset.kind == ExpertSubsetKind::None ? 0 : K};
    int slots = a.routed_slots + int(shared != nullptr);
    if (!slots) {
        if (mode == MoeEpilogue::Write) kernel::launch_zero(out, exec);
        return;
    }
    auto* mid = static_cast<float*>(intermediate.data);
    product<<<dim3(I / warps, n, slots), warps * 32, 0, exec.stream()>>>(
        static_cast<const BF*>(x.data), weights.bank.gate_up,
        shared ? shared_matrix(shared->gate_up.weight) : Matrix{}, a, validity, mid);
    CUDA_CHECK(cudaGetLastError());
    project_down<<<dim3(H / warps, n), warps * 32, 0, exec.stream()>>>(
        mid, weights.bank.down, shared ? shared_matrix(shared->down.weight) : Matrix{}, a, validity,
        out.data, out.dtype == DType::BF16, mode == MoeEpilogue::AddResidual);
    CUDA_CHECK(cudaGetLastError());
}

ExpertRoutes slice_routes(const ExpertRoutes& routes, int start, int n) {
    return {routes.ids.slice(1, start, n), routes.coefficients.slice(1, start, n)};
}

std::size_t routed_capacity(const RoutedSwiGLUProfile& p, const SwiGLUProfile* shared,
                            ExpertSubsetKind subset, DType type, MoeEpilogue mode, int first,
                            int last) {
    check_experts(p);
    detail::validate_output(type, mode);
    if (shared) detail::validate_scaled_shared_profile(*shared, p);
    return capacity(Operation::Routed, first, last, subset, shared != nullptr);
}

void routed(const Tensor& x, const RoutedSwiGLUProfile& p, const CudaSwiGLUExperts& w,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& out, MemoryArena& workspace, CudaExecutionView exec) {
    detail::MoeOperands operands("routed_swiglu", exec);
    int tokens = operands.input(x, p.ffn.hidden);
    operands.output(out, p.ffn.hidden, tokens, mode);
    operands.subset(subset, p.experts);
    if (subset.kind != ExpertSubsetKind::None) {
        operands.routes(routes, p.top_k, tokens, false);
        operands.experts(w, p);
    }
    std::optional<SwiGLUProfile> sp;
    if (shared) {
        sp = swiglu_profile(shared->weights);
        operands.shared(shared->weights, *sp);
        operands.coefficient(shared->coefficients, tokens, false);
    }
    auto scope = workspace.scope();
    auto bytes =
        routed_capacity(p, sp ? &*sp : nullptr, subset.kind, out.dtype, mode, tokens, tokens);
    MemoryArena scratch(bytes ? workspace.alloc_bytes(bytes)
                              : MemorySpan{nullptr, 0, workspace.device()});
    operands.workspace(scratch.storage());
    operands.finish();
    slices(scratch, tokens, [&](int start, int n) {
        auto s = allocate(scratch, Operation::Routed, n, subset.kind, shared != nullptr);
        experts(x.slice(1, start, n), w,
                subset.kind == ExpertSubsetKind::None ? ExpertRoutes{}
                                                      : slice_routes(routes, start, n),
                subset, shared ? &shared->weights : nullptr,
                shared ? shared->coefficients.slice(0, start, n) : Tensor{}, mode,
                out.slice(1, start, n), s.hidden, {}, n, exec);
    });
}
} // namespace

std::size_t topk_softmax_route_workspace_capacity_bytes(const RouteProfile& p, int first,
                                                        int last) {
    check_route(p);
    return capacity(Operation::Route, first, last, ExpertSubsetKind::All, false);
}

void topk_softmax_route(const Tensor& x, const RouteProfile& p, const Weight& w,
                        ExpertRoutes& routes, Tensor& shared, MoeTokenValidity validity,
                        MemoryArena& workspace, CudaExecutionView exec) {
    detail::MoeOperands operands("topk_softmax_route", exec);
    int tokens = operands.input(x, p.hidden);
    operands.validity(validity, tokens);
    operands.control(w, p);
    operands.routes(routes, p.top_k, tokens, true);
    operands.coefficient(shared, tokens, true);
    auto scope = workspace.scope();
    MemoryArena scratch(
        workspace.alloc_bytes(topk_softmax_route_workspace_capacity_bytes(p, tokens, tokens)));
    operands.workspace(scratch.storage());
    operands.finish();
    slices(scratch, tokens, [&](int start, int n) {
        auto s = allocate(scratch, Operation::Route, n, ExpertSubsetKind::All, false);
        route(x.slice(1, start, n), w, slice_routes(routes, start, n), shared.slice(0, start, n),
              s.scores, kernel::token_validity(validity, start), n, exec);
    });
}

std::size_t routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& p,
                                                   ExpertSubsetKind subset, DType type,
                                                   MoeEpilogue mode, int first, int last) {
    return routed_capacity(p, nullptr, subset, type, mode, first, last);
}

std::size_t routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& p,
                                                   const SwiGLUProfile& shared,
                                                   ExpertSubsetKind subset, DType type,
                                                   MoeEpilogue mode, int first, int last) {
    return routed_capacity(p, &shared, subset, type, mode, first, last);
}

void routed_swiglu(const Tensor& x, const RoutedSwiGLUProfile& p, const CudaSwiGLUExperts& w,
                   const ExpertRoutes& routes, ExpertSubset subset, MoeEpilogue mode, Tensor& out,
                   MemoryArena& workspace, CudaExecutionView exec) {
    routed(x, p, w, routes, subset, nullptr, mode, out, workspace, exec);
}

void routed_swiglu(const Tensor& x, const RoutedSwiGLUProfile& p, const CudaSwiGLUExperts& w,
                   const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm& shared,
                   MoeEpilogue mode, Tensor& out, MemoryArena& workspace, CudaExecutionView exec) {
    routed(x, p, w, routes, subset, &shared, mode, out, workspace, exec);
}

std::size_t topk_softmax_swiglu_moe_workspace_capacity_bytes(const MoeProfile& p,
                                                             ExpertSubsetKind subset,
                                                             MoeEpilogue mode, int first,
                                                             int last) {
    check_experts(p.routed);
    detail::validate_scaled_shared_profile(p.shared, p.routed);
    detail::validate_output(DType::BF16, mode);
    return capacity(Operation::Complete, first, last, subset, true);
}

void topk_softmax_swiglu_moe(const Tensor& x, const MoeProfile& p, const MoeWeights& w,
                             ExpertSubset subset, MoeEpilogue mode, Tensor& out,
                             MoeTokenValidity validity, MemoryArena& workspace,
                             CudaExecutionView exec, const MoeExecutionHints&) {
    detail::MoeOperands operands("topk_softmax_swiglu_moe", exec);
    if (out.dtype != DType::BF16)
        throw std::invalid_argument("complete MoE requires BF16 destination");
    int tokens = operands.input(x, p.routed.ffn.hidden);
    operands.validity(validity, tokens);
    operands.control(w.control, {p.routed.ffn.hidden, p.routed.experts, p.routed.top_k});
    operands.output(out, p.routed.ffn.hidden, tokens, mode);
    operands.subset(subset, p.routed.experts);
    if (subset.kind != ExpertSubsetKind::None) operands.experts(w.routed, p.routed);
    operands.shared(w.shared, p.shared);
    auto scope = workspace.scope();
    MemoryArena scratch(workspace.alloc_bytes(
        topk_softmax_swiglu_moe_workspace_capacity_bytes(p, subset.kind, mode, tokens, tokens)));
    operands.workspace(scratch.storage());
    operands.finish();
    slices(scratch, tokens, [&](int start, int n) {
        auto s     = allocate(scratch, Operation::Complete, n, subset.kind, true);
        auto input = x.slice(1, start, n);
        auto valid = kernel::token_validity(validity, start);
        route(input, w.control, s.routes, s.shared, s.scores, valid, n, exec);
        experts(input, w.routed, s.routes, subset, &w.shared, s.shared, mode,
                out.slice(1, start, n), s.hidden, valid, n, exec);
    });
}
} // namespace ninfer::ops
