#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa/v100/geometry.h"
#include "ops/softmax_attention/qsa/sparse_gqa/v100/prefill.h"

#include <math_constants.h>

#include <type_traits>

namespace ninfer::ops::detail::qsa {
namespace {

// Warps traverse disjoint rows for a head. Combine their online softmax statistics
// at a common maximum before applying the output gate.
constexpr int warps = 8;

// Wide vector loads give every lane eight adjacent dimensions of a 256-wide row.
// Preserve natural element alignment for legal offset and strided page views.
template <bool Adjacent, class Element>
__device__ __forceinline__ void read_fragment(const Element* row, int lane, float (&values)[8]) {
    if constexpr (Adjacent) {
        if (reinterpret_cast<std::uintptr_t>(row) % alignof(uint4) == 0) {
            uint4 v          = *reinterpret_cast<const uint4*>(row + lane * 8);
            unsigned words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (std::is_same_v<Element, __half>) {
                    values[2 * j]     = __half2float(__ushort_as_half(words[j]));
                    values[2 * j + 1] = __half2float(__ushort_as_half(words[j] >> 16));
                } else {
                    values[2 * j]     = __uint_as_float(words[j] << 16);
                    values[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
                }
            }
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) values[j] = float(row[Adjacent ? lane * 8 + j : lane + 32 * j]);
}

template <bool Adjacent, class Arguments>
__device__ __forceinline__ void attend_rows(Arguments a, SparseGqaWork work, std::int64_t q,
                                            std::int64_t base, int kv, int lane, int first, int end,
                                            float& maximum, float& sum, float (&value)[8]) {
    float query[8];
    read_fragment<Adjacent>(a.query + base, lane, query);

    for (int i = first; i < end; i += warps) {
        const int block = i / 4 < work.count ? a.ids[q * 512 + i / 4] : work.complete;
        const auto page = a.tables[std::int64_t(a.table_row(q)) * a.table_stride + block / 16];
        const int row   = 4 * (block % 16) + i % 4;
        const auto* key = reinterpret_cast<const __nv_bfloat16*>(a.key.data + page +
                                                                 kv * a.key.head + row * a.key.row);
        const auto* v   = reinterpret_cast<const __half*>(a.value.data + page + kv * a.value.head +
                                                          row * a.value.row);
        float key_values[8];
        read_fragment<Adjacent>(key, lane, key_values);
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(query[j], key_values[j], dot);
        for (int delta = 16; delta; delta /= 2) dot += __shfl_down_sync(0xffffffff, dot, delta);
        const float score  = __shfl_sync(0xffffffff, dot, 0) / 16.F;
        const float next   = fmaxf(maximum, score);
        const float old    = expf(maximum - next);
        const float weight = expf(score - next);
        sum                = sum * old + weight;
        float v_values[8];
        read_fragment<Adjacent>(v, lane, v_values);
#pragma unroll
        for (int j = 0; j < 8; ++j) value[j] = fmaf(weight, v_values[j], old * value[j]);
        maximum = next;
    }
}

template <bool Partial, class Arguments>
__global__ void attend(Arguments a, int heads, int ratio) {
    const auto q    = a.begin + blockIdx.x;
    const int head  = blockIdx.y;
    const int kv    = head / ratio;
    const int lane  = threadIdx.x % 32;
    const int warp  = threadIdx.x / 32;
    const auto base = (q * heads + head) * 256;
    const auto work = a.work(q);
    int first = 0, end = work.size;
    std::int64_t stat = 0;
    if constexpr (Partial) {
        const int split = blockIdx.z;
        first           = work.size * split / a.splits;
        end             = work.size * (split + 1) / a.splits;
        stat            = ((std::int64_t(split) * a.batch * a.tokens + q) * heads + head);
    }
    if (first == end) {
        if constexpr (Partial) {
            if (threadIdx.x == 0) {
                a.maximum[stat] = -CUDART_INF_F;
                a.sum[stat]     = 0.F;
            }
            a.numerator[stat * 256 + threadIdx.x] = 0.F;
        } else {
            a.out[base + threadIdx.x] = __float2bfloat16_rn(0.F);
        }
        return;
    }
    // Two thousand selected rows is typical for long-history decode. Base the choice
    // on live work so replay can cross a context bucket using the same launch signature.
    const bool adjacent = gridDim.x <= 4 && work.size >= 1024;
    float maximum = -CUDART_INF_F, sum = 0.F, value[8]{};
    if (adjacent)
        attend_rows<true>(a, work, q, base, kv, lane, first + warp, end, maximum, sum, value);
    else
        attend_rows<false>(a, work, q, base, kv, lane, first + warp, end, maximum, sum, value);
    __shared__ float maxima[warps], sums[warps], factors[warps];
    __shared__ float partial[warps][256];
    if (lane == 0) {
        maxima[warp] = maximum;
        sums[warp]   = sum;
    }
    for (int j = 0; j < 8; ++j) partial[warp][adjacent ? lane * 8 + j : lane + 32 * j] = value[j];
    __syncthreads();
    if (warp == 0) {
        float peak = lane < warps ? maxima[lane] : -CUDART_INF_F;
        for (int d = warps / 2; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        const float factor = lane < warps ? expf(maxima[lane] - peak) : 0.F;
        float denom        = lane < warps ? sums[lane] * factor : 0.F;
        for (int d = warps / 2; d; d /= 2) denom += __shfl_xor_sync(0xffffffff, denom, d);
        if constexpr (Partial) {
            if (lane == 0) {
                a.maximum[stat] = peak;
                a.sum[stat]     = denom;
            }
            if (lane < warps) factors[lane] = factor;
        } else {
            if (lane < warps) factors[lane] = factor / denom;
        }
    }
    __syncthreads();
    float result = 0.F;
    for (int w = 0; w < warps; ++w) result = fmaf(partial[w][threadIdx.x], factors[w], result);
    if constexpr (Partial) {
        a.numerator[stat * 256 + threadIdx.x] = result;
    } else {
        const auto index = base + threadIdx.x;
        const float gate = __bfloat162float(a.gate[index]);
        a.out[index]     = __float2bfloat16_rn(result / (1.F + expf(-gate)));
    }
}

// V100 uses natural exponentials. The producer emits an unnormalized FP32 vector
// in each split's local maximum frame, including a neutral state for empty splits.
__global__ void merge(SparseGqaArguments a, int heads) {
    const auto q      = a.begin + blockIdx.x;
    const auto row    = q * heads + blockIdx.y;
    const auto stride = std::int64_t(a.batch) * a.tokens * heads;
    __shared__ float factor[volta::partitions];
    __shared__ float denominator;
    if (threadIdx.x == 0) {
        float maximum = -CUDART_INF_F;
#pragma unroll
        for (int s = 0; s < volta::partitions; ++s) {
            const auto idx = row + s * stride;
            if (a.sum[idx] > 0.F) maximum = fmaxf(maximum, a.maximum[idx]);
        }
        float mass = 0.F;
#pragma unroll
        for (int s = 0; s < volta::partitions; ++s) {
            const auto idx    = row + s * stride;
            const float local = a.sum[idx];
            factor[s]         = local > 0.F ? expf(a.maximum[idx] - maximum) : 0.F;
            mass              = fmaf(factor[s], local, mass);
        }
        denominator = mass;
    }
    __syncthreads();
    const auto index = row * 256 + threadIdx.x;
    if (denominator == 0.F) {
        a.out[index] = __float2bfloat16_rn(0.F);
        return;
    }
    float result = 0.F;
#pragma unroll
    for (int s = 0; s < volta::partitions; ++s)
        result = fmaf(a.numerator[index + s * stride * 256], factor[s], result);
    const float gate = __bfloat162float(a.gate[index]);
    a.out[index]     = __float2bfloat16_rn((result / denominator) / (1.F + expf(-gate)));
}

__global__ void idle_merge() {}

} // namespace

template <class Arguments>
void launch_sparse_gqa_instance(Arguments a, KvCacheStorage, HeadCounts heads, ContextBucket,
                                SparseGqaPlan plan, int queries, bool,
                                CudaExecutionView execution) {
    const dim3 grid(queries, heads.query);
    if constexpr (std::is_same_v<Arguments, SparseGqaArguments>) {
        if (plan.instance == SparseGqaInstance::Mma) {
            launch_sparse_gqa_prefill(a, queries, execution);
            return;
        }
        if (plan.partial) {
            attend<true>
                <<<dim3(queries, heads.query, plan.splits), warps * 32, 0, execution.stream()>>>(
                    a, heads.query, heads.query / heads.kv);
            merge<<<grid, 256, 0, execution.stream()>>>(a, heads.query);
            return;
        }
    }
    attend<false>
        <<<grid, warps * 32, 0, execution.stream()>>>(a, heads.query, heads.query / heads.kv);
    if (plan.merge_node) {
        // Preserve the second graph node when a captured small-query request changes bucket.
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(execution.stream(), &status));
        if (status == cudaStreamCaptureStatusActive) idle_merge<<<1, 1, 0, execution.stream()>>>();
    }
}

template void launch_sparse_gqa_instance(SparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);
template void launch_sparse_gqa_instance(RaggedSparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);

} // namespace ninfer::ops::detail::qsa
