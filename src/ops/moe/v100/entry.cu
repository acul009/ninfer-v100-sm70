#include "ops/common/quant/nvfp4.h"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/numeric/fp32_fp16x3.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/resolve.cuh"
#include "ops/moe/kernels/cuda/launch.h"
#include "ops/moe/operands.h"
#include "ops/moe/workspace.h"

#include <cuda_bf16.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <mma.h>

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

    // Each lane consumes eight adjacent columns. A warp reads 128 contiguous code bytes
    // and uses each decoded group scale for the eight nibbles in its word.
    template <int Width>
    __device__ __forceinline__ float dot8(int row, int k, const float (&input)[8],
                                          float acc) const {
        if (fp8) {
            const uint2 words = *reinterpret_cast<const uint2*>(fp8 + row * Width + k);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                unsigned word  = pair < 2 ? words.x : words.y;
                float2 weights = common::fp8_code2_to_float2(word >> (16 * (pair & 1)));
                acc            = fmaf(weights.x, input[2 * pair], acc);
                acc            = fmaf(weights.y, input[2 * pair + 1], acc);
            }
        } else {
            unsigned codes =
                *reinterpret_cast<const unsigned*>(packed.codes + (row * Width + k) / 2);
            float scale = common::decode_e4m3(
                packed.scales[common::nvfp4_scale_byte_offset(row, k / 16, Width)]);
#pragma unroll
            for (int group = 0; group < 2; ++group) {
                unsigned nibbles = codes >> (16 * group);
                // The low byte of every E2M1 value in binary16 is zero.
                unsigned high = __byte_perm(0x3e3c3800u, 0x46444240u, nibbles & 0x7777u);
                high |= __byte_perm(nibbles << 4, nibbles, 0x5140) & 0x80808080u;
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    unsigned bits = __byte_perm(0, high, pair == 0 ? 0x5040 : 0x7060);
                    __half2_raw halves;
                    halves.x = bits;
                    halves.y = bits >> 16;
                    float2 w = __half22float2(__half2(halves));
                    acc = fmaf(w.x * scale, input[4 * group + pair * 2], acc);
                    acc = fmaf(w.y * scale, input[4 * group + pair * 2 + 1], acc);
                }
            }
        }
        return acc;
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

constexpr int select_threads = 128;

__global__ void select(const float* scores, int* ids, float* coeff, float* shared,
                       kernel::TokenValidity validity) {
    constexpr int per_thread = E / select_threads;
    using Sort               = cub::BlockRadixSort<float, select_threads, per_thread, int>;
    __shared__ typename Sort::TempStorage scratch;
    __shared__ float top_scores[K], weights[K];

    const int t = blockIdx.x, lane = threadIdx.x;
    const bool active = validity.contains(t);
    scores += t * (E + 1);
    if (lane == 0) shared[t] = active ? 1.f / (1.f + expf(-scores[E])) : 0;
    if (!ids) return;
    if (!active) {
        if (lane < K) {
            ids[t * K + lane]   = -1;
            coeff[t * K + lane] = 0;
        }
        return;
    }

    // BlockRadixSort is stable. Present equal scores in ascending expert-ID order.
    float logits[per_thread];
    int experts[per_thread];
#pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        int id     = lane * per_thread + j;
        logits[j]  = scores[id] == 0.f ? 0.f : scores[id];
        experts[j] = id;
    }
    Sort(scratch).SortDescendingBlockedToStriped(logits, experts);
    if (lane < K) {
        ids[t * K + lane] = experts[0];
        top_scores[lane]  = logits[0];
    }
    __syncthreads();
    if (lane < K) weights[lane] = expf(top_scores[lane] - top_scores[0]);
    __syncthreads();
    if (lane < K) {
        float total = 0.f;
#pragma unroll
        for (int j = 0; j < K; ++j) total += weights[j];
        coeff[t * K + lane] = weights[lane] / total;
    }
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

template <bool SharedOnly = false>
__global__ void product(const BF* x, ExpertMatrixDeviceView bank, Matrix shared, Assignments a,
                        kernel::TokenValidity valid, float* intermediate) {
    const int row = blockIdx.x * warps + threadIdx.x / 32, t = blockIdx.y,
              slot = SharedOnly ? a.routed_slots : int(blockIdx.z);
    Matrix m{};
    if (!valid.contains(t)) return;
    if (!a.matrix(t, slot, bank, shared, m)) {
        // Gate/up and down may publish independent absent-entry sentinels.
        if (!(threadIdx.x % 32)) intermediate[(t * a.slots() + slot) * I + row] = 0;
        return;
    }
    float gate = 0, up = 0;
    for (int k = 8 * (threadIdx.x % 32); k < H; k += 8 * 32) {
        uint4 words      = *reinterpret_cast<const uint4*>(x + t * H + k);
        unsigned pairs[] = {words.x, words.y, words.z, words.w};
        float values[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j * 2]     = __uint_as_float(pairs[j] << 16);
            values[j * 2 + 1] = __uint_as_float(pairs[j] & 0xffff0000u);
        }
        gate = m.dot8<H>(row, k, values, gate);
        up   = m.dot8<H>(row + I, k, values, up);
    }
    gate = m.scale_dot(sum(gate), row);
    up   = m.scale_dot(sum(up), row + I);
    if (!(threadIdx.x % 32))
        intermediate[(t * a.slots() + slot) * I + row] = gate / (1.f + expf(-gate)) * up;
}

#include "ops/moe/v100/prefill_nvfp4.cuh"
#include "ops/moe/v100/prefill.cuh"
#include "ops/moe/v100/prefill_down.cuh"

template <bool Projected>
__device__ __forceinline__ void project_row(const float* intermediate, ExpertMatrixDeviceView bank, Matrix shared,
                             Assignments a, kernel::TokenValidity valid, void* output, bool bf16,
                             bool add, DownProjection projection, int row, int t) {
    const int idx = t * H + row;
    const bool active = valid.contains(t);
    if (!active && add) return;
    float total      = 0;
    bool contributed = false;
    for (int slot = 0; active && slot < a.slots(); ++slot) {
        Matrix m{};
        if (!a.matrix(t, slot, bank, shared, m)) continue;
        bool precomputed = false;
        float contribution = 0.F;
        if constexpr (Projected) {
            if (projection.slots > 1 || slot == a.routed_slots) {
                const int plane = down_plane(t, slot, projection.slots);
                if (projection.safe[plane]) {
                    contribution = projection.values[plane * H + row];
                    // A compensated projection can overflow despite finite hidden.
                    // This is warp-uniform: each warp owns exactly one output row.
                    precomputed = isfinite(contribution);
                }
            }
        }
        if (!precomputed) {
            float dot = 0.F;
            const float* x = intermediate + (t * a.slots() + slot) * I;
            for (int k = 8 * (threadIdx.x % 32); k < I; k += 8 * 32) {
                float4 lo      = *reinterpret_cast<const float4*>(x + k);
                float4 hi      = *reinterpret_cast<const float4*>(x + k + 4);
                float values[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                dot            = m.dot8<I>(row, k, values, dot);
            }
            contribution = m.scale_dot(sum(dot), row);
        }
        const float coefficient =
            slot == a.routed_slots ? a.shared_coefficients[t] : a.coefficients[t * K + slot];
        total       = fmaf(contribution, coefficient, total);
        contributed = true;
    }
    if (threadIdx.x % 32 || (add && !contributed)) return;
    if (bf16) {
        auto* y = static_cast<BF*>(output);
        y[idx]  = __float2bfloat16_rn(add ? total + __bfloat162float(y[idx]) : total);
    } else
        static_cast<float*>(output)[idx] = total;
}

template <bool Projected>
__global__ void project_down(const float* intermediate, ExpertMatrixDeviceView bank, Matrix shared,
                             Assignments a, kernel::TokenValidity valid, void* output, bool bf16,
                             bool add, DownProjection projection) {
    project_row<Projected>(intermediate, bank, shared, a, valid, output, bf16, add, projection,
                           blockIdx.x * warps + threadIdx.x / 32, blockIdx.y);
}

// One warp joins 32 adjacent coordinates of one token. A slot owner
// publishes a plane or a sentinel. Only unresolved coordinates are repaired.
__global__ void join_contiguous(const float* intermediate, ExpertMatrixDeviceView bank,
                                Matrix shared, Assignments a, kernel::TokenValidity valid,
                                void* output, bool bf16, bool add, DownProjection projection) {
    static_assert(K + 1 <= 32 && H % (warps * 32) == 0);
    const int lane = threadIdx.x % 32, t = blockIdx.y;
    const int first = blockIdx.x * warps * 32 + (threadIdx.x / 32) * 32;
    const int idx = t * H + first + lane;
    const bool active = valid.contains(t);
    if (!active && add) return;
    constexpr int absent = -1, unsafe = -2;
    int plane = absent;
    float coefficient = 0.F;
    if (active && lane < a.slots()) {
        Matrix m{};
        if (a.matrix(t, lane, bank, shared, m)) {
            const int p = down_plane(t, lane, projection.slots);
            plane = projection.safe[p] ? p : unsafe;
            coefficient = lane == a.routed_slots ? a.shared_coefficients[t]
                                                  : a.coefficients[t * K + lane];
        }
    }
    float total = 0.F;
    bool contributed = false, repair = false;
    for (int slot = 0; active && slot < a.slots(); ++slot) {
        const int p = __shfl_sync(full, plane, slot);
        if (p == absent) continue;
        if (p == unsafe) {
            repair = true;
            break;
        }
        const float value = projection.values[p * H + first + lane];
        repair |= !isfinite(value);
        total = fmaf(value, __shfl_sync(full, coefficient, slot), total);
        contributed = true;
    }
    // A nonfinite cell or an unsafe plane must go through the original
    // warp-uniform row path. No speculative output has been written.
    unsigned pending = __ballot_sync(full, repair);
    while (pending) {
        const int row = first + __ffs(pending) - 1;
        project_row<true>(intermediate, bank, shared, a, valid, output, bf16, add, projection,
                          row, t);
        pending &= pending - 1;
    }
    if (repair || (add && !contributed)) return;
    if (bf16) {
        auto* y = static_cast<BF*>(output);
        y[idx]  = __float2bfloat16_rn(add ? total + __bfloat162float(y[idx]) : total);
    } else {
        static_cast<float*>(output)[idx] = total;
    }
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
    PrefillStorage prefill;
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
    if (op != Operation::Route && slots) {
        s.hidden = arena.alloc(DType::FP32, {I, slots, n});
        s.prefill = allocate_prefill(arena, n, subset, shared);
    }
    return s;
}

std::size_t capacity(Operation op, int first, int last, ExpertSubsetKind subset, bool shared) {
    detail::validate_interval(first, last);
    detail::validate_subset_kind(subset);
    const std::array boundaries{prefill_shared_min_tokens, prefill_routed_min_tokens};
    return detail::interval_capacity(first, last, boundaries, prefill_window, [&](int n) {
        WorkspaceLayoutBuilder layout;
        const int width = op == Operation::Route ? chunk : prefill_slice_tokens(n, subset, shared);
        allocate(layout, op, std::min(width, n), subset, shared);
        return layout.peak_bytes(1);
    });
}

template <class F>
void slices(MemoryArena& arena, int n, int width, F run) {
    for (std::int64_t start = 0; start < n; start += width) {
        auto scope = arena.scope();
        run(static_cast<int>(start), std::min(width, n - static_cast<int>(start)));
    }
}

void route(const Tensor& x, const Weight& control, ExpertRoutes routes, Tensor shared,
           Tensor scores, kernel::TokenValidity validity, int n, CudaExecutionView exec) {
    bool shared_only = !routes.ids.data;
    score<<<dim3(shared_only ? 1 : (E + warps) / warps, n), warps * 32, 0, exec.stream()>>>(
        static_cast<const BF*>(x.data), static_cast<const BF*>(control.qdata),
        static_cast<float*>(scores.data), shared_only);
    CUDA_CHECK(cudaGetLastError());
    select<<<n, select_threads, 0, exec.stream()>>>(
        static_cast<const float*>(scores.data), static_cast<int*>(routes.ids.data),
        static_cast<float*>(routes.coefficients.data), static_cast<float*>(shared.data), validity);
    CUDA_CHECK(cudaGetLastError());
}

void experts(const Tensor& x, const CudaSwiGLUExperts& weights, ExpertRoutes routes,
             ExpertSubset subset, const SwiGLUWeights* shared, Tensor coefficient, MoeEpilogue mode,
             Tensor out, Tensor intermediate, const PrefillStorage& prefill,
             kernel::TokenValidity validity, int n, CudaExecutionView exec) {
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
    if (prefill.exponents.data) {
        const auto matrix = shared ? shared_matrix(shared->gate_up.weight) : Matrix{};
        launch_prefill_product(x, weights, matrix, a, validity, prefill, n, mid, exec);
    } else {
        product<false><<<dim3(I / warps, n, slots), warps * 32, 0, exec.stream()>>>(
            static_cast<const BF*>(x.data), weights.bank.gate_up,
            shared ? shared_matrix(shared->gate_up.weight) : Matrix{}, a, validity, mid);
        CUDA_CHECK(cudaGetLastError());
    }
    const auto down = shared ? shared_matrix(shared->down.weight) : Matrix{};
    if (prefill.down_projection.data) {
        launch_prefill_down(weights, down, a, validity, prefill, n, mid, exec);
        const DownProjection projection{
            static_cast<const float*>(prefill.down_projection.data),
            static_cast<const int*>(prefill.down_safe.data), prefill.down_slots};
        if (projection.slots == slots) {
            join_contiguous<<<dim3(H / (warps * 32), n), warps * 32, 0, exec.stream()>>>(
                mid, weights.bank.down, down, a, validity, out.data, out.dtype == DType::BF16,
                mode == MoeEpilogue::AddResidual, projection);
        } else {
            project_down<true><<<dim3(H / warps, n), warps * 32, 0, exec.stream()>>>(
                mid, weights.bank.down, down, a, validity, out.data, out.dtype == DType::BF16,
                mode == MoeEpilogue::AddResidual, projection);
        }
    } else {
        project_down<false><<<dim3(H / warps, n), warps * 32, 0, exec.stream()>>>(
            mid, weights.bank.down, down, a, validity, out.data, out.dtype == DType::BF16,
            mode == MoeEpilogue::AddResidual, {});
    }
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
    slices(scratch, tokens, prefill_slice_tokens(tokens, subset.kind, shared != nullptr),
           [&](int start, int n) {
        auto s = allocate(scratch, Operation::Routed, n, subset.kind, shared != nullptr);
        experts(x.slice(1, start, n), w,
                subset.kind == ExpertSubsetKind::None ? ExpertRoutes{}
                                                      : slice_routes(routes, start, n),
                subset, shared ? &shared->weights : nullptr,
                shared ? shared->coefficients.slice(0, start, n) : Tensor{}, mode,
                out.slice(1, start, n), s.hidden, s.prefill, {}, n, exec);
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
    slices(scratch, tokens, chunk, [&](int start, int n) {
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
    slices(scratch, tokens, prefill_slice_tokens(tokens, subset.kind, true),
           [&](int start, int n) {
        auto s     = allocate(scratch, Operation::Complete, n, subset.kind, true);
        auto input = x.slice(1, start, n);
        auto valid = kernel::token_validity(validity, start);
        route(input, w.control, s.routes, s.shared, s.scores, valid, n, exec);
        experts(input, w.routed, s.routes, subset, &w.shared, s.shared, mode,
                out.slice(1, start, n), s.hidden, s.prefill, valid, n, exec);
    });
}
} // namespace ninfer::ops
