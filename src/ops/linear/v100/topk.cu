#include "ops/common/cuda/reduce.cuh"
#include "ops/linear/topk/dispatch.h"
#include "ops/linear/topk/keys/dispatch.h"
#include "ops/linear/v100/dot.cuh"

namespace ninfer::ops::detail {
namespace {
constexpr int window = 2048;

template <bool Fp8>
__global__ void score_keys(const __nv_bfloat16* x, const void* weight, const __nv_bfloat16* scales,
                           int k, int rows, int begin, int domain, std::uint64_t* keys) {
    const int row0 = blockIdx.x * 16, warp = threadIdx.x / 32, t = blockIdx.y;
    for (int i = warp; i < 16; i += 8) {
        const int row     = row0 + i;
        std::uint64_t key = 0;
        if (row < rows && begin + row < domain) {
            const float score = volta::dot<Fp8>(x + std::int64_t(t) * k, weight, scales, row, k);
            key               = common::score_id_order_key(score, begin + row);
        }
        if (!(threadIdx.x % 32)) keys[(std::int64_t(t) * gridDim.x + blockIdx.x) * 16 + i] = key;
    }
}

void produce(const Tensor& x, const Weight& head, int begin, int domain,
             const LinearTopKWorkspace& scratch, cudaStream_t stream) {
    const dim3 grid(scratch.producer_groups, x.ne[1]);
    const auto launch = [&]<bool Fp8>() {
        score_keys<Fp8><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), head.qdata,
            static_cast<const __nv_bfloat16*>(head.scales), head.k, head.n, begin, domain,
            static_cast<std::uint64_t*>(scratch.partial_keys.data));
    };
    if (head.qtype == QType::BF16)
        launch.template operator()<false>();
    else
        launch.template operator()<true>();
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
    throw std::invalid_argument("V100 linear_topk: unsupported head");
}

int linear_topk_large_threshold(LinearTopKProfile) { return std::numeric_limits<int>::max(); }

LinearTopKPlan select_linear_topk(LinearTopKProfile, int columns) {
    if (columns <= 0 || columns > 128)
        throw std::invalid_argument("V100 linear_topk: invalid column count");
    return {full_head, 16, window};
}

std::size_t linear_topk_capacity(LinearTopKProfile profile, int rows, int first, int last) {
    if (first <= 0 || last < first) throw std::invalid_argument("linear_topk: invalid interval");
    int columns = std::min(last, 128);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::I64, {16, columns}, 256);
    (void)allocate_linear_topk_workspace(layout, std::min(rows, window), columns, 16);
    return layout.peak_bytes();
}

namespace topk_keys {
int large_threshold(QType) { return std::numeric_limits<int>::max(); }

Plan select(QType type, int rows, int k, LinearPolicy policy, int columns) {
    if (rows < 1 || k < 1 || !valid_linear_policy(policy) || columns < 1 || columns > 128 ||
        (type != QType::BF16 && type != QType::FP8_E4M3FN_ROW_BF16))
        throw std::invalid_argument("V100 linear_topk keys: unsupported projection profile");
    return {shard, 16, false, nullptr, window};
}
} // namespace topk_keys
} // namespace ninfer::ops::detail
