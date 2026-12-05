#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

#include <math_constants.h>

namespace ninfer::ops::detail::qsa {
namespace {

// Warps traverse disjoint rows for a head. Combine their online softmax statistics
// at a common maximum before applying the output gate.
constexpr int warps = 8;

template <class Arguments>
__global__ void attend(Arguments a, int heads, int ratio) {
    const auto q    = a.begin + blockIdx.x;
    const int head  = blockIdx.y;
    const int kv    = head / ratio;
    const int lane  = threadIdx.x % 32;
    const int warp  = threadIdx.x / 32;
    const auto base = (q * heads + head) * 256;
    const auto work = a.work(q);
    if (!work.size) {
        a.out[base + threadIdx.x] = __float2bfloat16_rn(0.F);
        return;
    }
    float query[8], value[8]{};
    for (int j = 0; j < 8; ++j) query[j] = __bfloat162float(a.query[base + lane + 32 * j]);

    float maximum = -CUDART_INF_F, sum = 0;
    for (int i = warp; i < work.size; i += warps) {
        const int block = i / 4 < work.count ? a.ids[q * 512 + i / 4] : work.complete;
        const auto page = a.tables[std::int64_t(a.table_row(q)) * a.table_stride + block / 16];
        const int row   = 4 * (block % 16) + i % 4;
        const auto* key = reinterpret_cast<const __nv_bfloat16*>(a.key.data + page +
                                                                 kv * a.key.head + row * a.key.row);
        const auto* v   = reinterpret_cast<const __half*>(a.value.data + page + kv * a.value.head +
                                                          row * a.value.row);
        float dot       = 0;
        for (int j = 0; j < 8; ++j) dot = fmaf(query[j], __bfloat162float(key[lane + 32 * j]), dot);
        for (int delta = 16; delta; delta /= 2) dot += __shfl_down_sync(0xffffffff, dot, delta);
        const float score  = __shfl_sync(0xffffffff, dot, 0) / 16.F;
        const float next   = fmaxf(maximum, score);
        const float old    = expf(maximum - next);
        const float weight = expf(score - next);
        sum                = sum * old + weight;
        for (int j = 0; j < 8; ++j)
            value[j] = fmaf(weight, __half2float(v[lane + 32 * j]), old * value[j]);
        maximum = next;
    }
    __shared__ float maxima[warps], sums[warps], factors[warps];
    __shared__ float partial[warps][256];
    if (lane == 0) {
        maxima[warp] = maximum;
        sums[warp]   = sum;
    }
    for (int j = 0; j < 8; ++j) partial[warp][lane + 32 * j] = value[j];
    __syncthreads();
    if (warp == 0) {
        float peak = lane < warps ? maxima[lane] : -CUDART_INF_F;
        for (int d = warps / 2; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        const float factor = lane < warps ? expf(maxima[lane] - peak) : 0.F;
        float denom        = lane < warps ? sums[lane] * factor : 0.F;
        for (int d = warps / 2; d; d /= 2) denom += __shfl_xor_sync(0xffffffff, denom, d);
        if (lane < warps) factors[lane] = factor / denom;
    }
    __syncthreads();
    float result = 0.F;
    for (int w = 0; w < warps; ++w) result = fmaf(partial[w][threadIdx.x], factors[w], result);
    const auto index = base + threadIdx.x;
    const float gate = __bfloat162float(a.gate[index]);
    a.out[index]     = __float2bfloat16_rn(result / (1.F + expf(-gate)));
}

} // namespace

template <class Arguments>
void launch_sparse_gqa_instance(Arguments a, KvCacheStorage, HeadCounts heads, ContextBucket,
                                SparseGqaPlan, int queries, bool, CudaExecutionView execution) {
    attend<<<dim3(queries, heads.query), warps * 32, 0, execution.stream()>>>(
        a, heads.query, heads.query / heads.kv);
}

template void launch_sparse_gqa_instance(SparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);
template void launch_sparse_gqa_instance(RaggedSparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);

} // namespace ninfer::ops::detail::qsa
