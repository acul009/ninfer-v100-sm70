#include "ops/common/cuda/reduce.cuh"
#include "ops/linear/topk/dispatch.h"
#include "ops/linear/topk/keys/dispatch.h"
#include "ops/linear/v100/dot.cuh"
#include "ops/linear/v100/fp8_token_tile.cuh"
#include "ops/linear/v100/q4_dot.cuh"

namespace ninfer::ops::detail {
namespace {
// Keep at most 2048 * 128 candidate rows across the batch. Small decode
// batches can cover the entire vocabulary in one producer launch.
int row_window(int columns) { return (2048 * 128 / columns / 16) * 16; }

template <QType Format>
__global__ void score_keys(const __nv_bfloat16* x, const void* weight, const __nv_bfloat16* scales,
                           int k, int rows, int begin, int domain, std::uint64_t* keys) {
    const int row0 = blockIdx.x * 16, warp = threadIdx.x / 32, t = blockIdx.y;
    for (int i = warp; i < 16; i += 8) {
        const int row     = row0 + i;
        std::uint64_t key = 0;
        if (row < rows && begin + row < domain) {
            const auto* input = x + std::int64_t(t) * k;
            float score;
            if constexpr (Format == QType::Q4_G64_FP16)
                score = volta::q4_g64_dot(input, weight, scales, row, k);
            else
                score = volta::dot<(Format == QType::FP8_E4M3FN_ROW_BF16)>(input, weight, scales,
                                                                           row, k);
            key = common::score_id_order_key(score, begin + row);
        }
        if (!(threadIdx.x % 32)) keys[(std::int64_t(t) * gridDim.x + blockIdx.x) * 16 + i] = key;
    }
}

template <int Tokens>
__global__ void score_fp8_tile(const __nv_bfloat16* input, const std::uint8_t* codes,
                               const __nv_bfloat16* scales, int k, int rows, int begin, int domain,
                               std::uint64_t* keys) {
    const int first_token = blockIdx.y * Tokens;
    input += std::int64_t(first_token) * k;
    for (int i = threadIdx.x / 32; i < 16; i += 8) {
        const int row    = blockIdx.x * 16 + i;
        const bool valid = row < rows && begin + row < domain;
        float scores[Tokens]{};
        if (valid) volta::fp8_tile_dot(input, codes, scales, row, k, scores);
        if (!(threadIdx.x % 32)) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const auto idx = (std::int64_t(first_token + t) * gridDim.x + blockIdx.x) * 16 + i;
                keys[idx]      = valid ? common::score_id_order_key(scores[t], begin + row) : 0;
            }
        }
    }
}

void produce(const Tensor& x, const Weight& head, int begin, int domain,
             const LinearTopKWorkspace& scratch, cudaStream_t stream) {
    if (volta::dispatch_fp8_token_tile(x, head, [&]<int Tokens>() {
            const dim3 grid(scratch.producer_groups, x.ne[1] / Tokens);
            score_fp8_tile<Tokens><<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint8_t*>(head.qdata),
                static_cast<const __nv_bfloat16*>(head.scales), head.k, head.n, begin, domain,
                static_cast<std::uint64_t*>(scratch.partial_keys.data));
        })) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(scratch.producer_groups, x.ne[1]);
    const auto launch = [&]<QType Format>() {
        score_keys<Format><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), head.qdata,
            static_cast<const __nv_bfloat16*>(head.scales), head.k, head.n, begin, domain,
            static_cast<std::uint64_t*>(scratch.partial_keys.data));
    };
    if (head.qtype == QType::BF16)
        launch.template operator()<QType::BF16>();
    else if (head.qtype == QType::Q4_G64_FP16)
        launch.template operator()<QType::Q4_G64_FP16>();
    else
        launch.template operator()<QType::FP8_E4M3FN_ROW_BF16>();
    CUDA_CHECK(cudaGetLastError());
}

void full_head(const Tensor& x, const Weight& weight, const Tensor*,
               const LinearTopKWorkspace& scratch, cudaStream_t stream) {
    produce(x, weight, scratch.row_begin, kLinearTopKFullValidRows, scratch, stream);
}

void shard(const Tensor& x, const Weight& weight, int begin, int domain,
           const topk_keys::Workspace& scratch, cudaStream_t stream) {
    produce(x, weight, begin, domain, scratch.candidates, stream);
}
} // namespace

LinearTopKProfile select_linear_topk_profile(QType format, int rows, int columns) {
    if (rows == kLinearTopKFullRows && format == QType::FP8_E4M3FN_ROW_BF16) {
        if (columns == 2048) return LinearTopKProfile::Fp8Full2048;
        if (columns == 5120) return LinearTopKProfile::Fp8Full;
    }
    if (rows == kLinearTopKFullRows && columns == 2048 && format == QType::Q4_G64_FP16)
        return LinearTopKProfile::Q4Full2048;
    throw std::invalid_argument("V100 linear_topk: unsupported head");
}

int linear_topk_large_threshold(LinearTopKProfile) { return std::numeric_limits<int>::max(); }

LinearTopKPlan select_linear_topk(LinearTopKProfile, int columns) {
    if (columns <= 0 || columns > 128)
        throw std::invalid_argument("V100 linear_topk: invalid column count");
    return {full_head, 16, row_window(columns)};
}

namespace topk_keys {
int large_threshold(QType) { return std::numeric_limits<int>::max(); }

Plan select(QType type, int rows, int k, LinearPolicy policy, int columns) {
    if (rows < 1 || k < 1 || !valid_linear_policy(policy) || columns < 1 || columns > 128 ||
        (type != QType::BF16 && type != QType::FP8_E4M3FN_ROW_BF16))
        throw std::invalid_argument("V100 linear_topk keys: unsupported projection profile");
    return {shard, 16, false, nullptr, row_window(columns)};
}
} // namespace topk_keys
} // namespace ninfer::ops::detail
