#include "ops/softmax_attention/sliding_window/launch.h"
#include "ops/common/host/operands.h"
#include "ops/common/cuda/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace ninfer::ops::detail {
namespace {

enum class Mode { Symmetric, Causal, Block };

template <Mode M>
__global__ void attend(const __nv_bfloat16* query, const __nv_bfloat16* keys,
                       const __nv_bfloat16* values, const int* sequence, const int* valid,
                       const std::int64_t* key_offsets, const std::int64_t* value_offsets,
                       const __nv_bfloat16* cached_keys, const __half* cached_values,
                       int padded, int heads, int kv_heads, int tokens, int window,
                       float scale, __nv_bfloat16* output) {
    constexpr int dim = 128;
    const int head = blockIdx.x % heads, token = blockIdx.x / heads;
    const int batch = blockIdx.y, lane = threadIdx.x;
    const auto column = std::int64_t(batch) * tokens + token;
    const auto base = (column * heads + head) * dim;
    const int live = valid[batch];
    if (token >= live) {
        for (int j = 0; j < 4; ++j) output[base + lane + 32 * j] = __float2bfloat16_rn(0.F);
        return;
    }
    const int kv = head / (heads / kv_heads);
    const int length = M == Mode::Block ? sequence[batch] : sequence[std::int64_t(batch) * tokens];
    const int first = max(0, M == Mode::Block ? length - window : length + token - window + 1);
    const int end = length + (M == Mode::Causal ? token + 1 : live);
    const auto cache_head = std::int64_t(kv) * padded * dim;
    float q[4], accum[4]{};
    for (int j = 0; j < 4; ++j) q[j] = __bfloat162float(query[base + lane + 32 * j]);
    float maximum = -CUDART_INF_F, sum = 0;
    for (int i = first; i < end; ++i) {
        const bool committed = i < length;
        const auto cache_index = cache_head + (i % window) * dim;
        const auto tmp = ((std::int64_t(batch) * tokens + i - length) * kv_heads + kv) * dim;
        const auto* key = committed ? cached_keys + key_offsets[batch] / 2 + cache_index : keys + tmp;
        float dot = 0;
        for (int j = 0; j < 4; ++j) dot = fmaf(q[j], __bfloat162float(key[lane + 32 * j]), dot);
        dot = __shfl_sync(0xffffffff, common::warp_reduce_sum(dot), 0) * scale;
        const float next = fmaxf(maximum, dot);
        const float old = expf(maximum - next), weight = expf(dot - next);
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            const float v = committed
                ? __half2float(cached_values[value_offsets[batch] / 2 + cache_index + d])
                : __bfloat162float(values[tmp + d]);
            accum[j] = fmaf(weight, v, old * accum[j]);
        }
        maximum = next;
        sum = sum * old + weight;
    }
    for (int j = 0; j < 4; ++j) output[base + lane + 32 * j] = __float2bfloat16_rn(accum[j] / sum);
}

template <Mode M>
void launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& sequence,
            const Tensor& valid, float scale, const ConstCyclicKVCacheLayerView& cache,
            const SlidingWindowLaunchShape& plan, Tensor& out, cudaStream_t stream) {
    attend<M><<<dim3(plan.tokens * plan.geometry.query_heads, q.ne[3]), 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), static_cast<const int*>(sequence.data),
        static_cast<const int*>(valid.data), static_cast<const std::int64_t*>(cache.k.records.byte_offsets.data),
        static_cast<const std::int64_t*>(cache.v.records.byte_offsets.data),
        common::operand::state_field_base<const __nv_bfloat16>(cache.k),
        common::operand::state_field_base<const __half>(cache.v), cache.padded_capacity,
        plan.geometry.query_heads, plan.geometry.kv_heads, plan.tokens, plan.window, scale,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_sliding_window_attention(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& sequence, const Tensor& valid,
    float scale, const ConstCyclicKVCacheLayerView& cache, const SlidingWindowLaunchShape& plan,
    Tensor&, Tensor&, Tensor&, Tensor& out, cudaStream_t stream) {
    launch<Mode::Symmetric>(q, k, v, sequence, valid, scale, cache, plan, out, stream);
}

void launch_causal_sliding_window_attention(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& sequence, const Tensor& valid,
    float scale, const ConstCyclicKVCacheLayerView& cache, const CausalSlidingWindowAttentionPlan& plan,
    Tensor&, Tensor&, Tensor&, Tensor& out, cudaStream_t stream) {
    launch<Mode::Causal>(q, k, v, sequence, valid, scale, cache, plan, out, stream);
}

void launch_block_sliding_window_attention(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& sequence, const Tensor& valid,
    float scale, const ConstCyclicKVCacheLayerView& cache, const BlockSlidingWindowAttentionPlan& plan,
    Tensor&, Tensor&, Tensor&, Tensor& out, cudaStream_t stream) {
    launch<Mode::Block>(q, k, v, sequence, valid, scale, cache, plan, out, stream);
}

} // namespace ninfer::ops::detail
