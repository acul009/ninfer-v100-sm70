#include "ops/softmax_attention/qsa/indexer/select.cuh"

namespace ninfer::ops::detail::qsa {
namespace {

// Four warps per CTA independently score four compressed keys against every index head.
template <class Args>
__global__ void score(Args a) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto jobs = std::int64_t(a.width) * a.batch * a.columns;
    for (auto job = std::int64_t(blockIdx.x) * 4 + warp; job < jobs;
         job += std::int64_t(gridDim.x) * 4) {
        const int slot = job / a.columns, g = job % a.columns;
        const int visible = a.visible(slot);
        if (visible <= kIndexerSelected || g >= visible) continue;
        const auto* key = a.key(indexer_segment(a, slot, slot / a.width), g);
        const auto* query = a.query + a.column(slot) * kIndexHeads * kIndexHeadDim;
        float result = 0;
        for (int h = 0; h < kIndexHeads; ++h) {
            float dot = 0;
            for (int d = lane; d < kIndexHeadDim; d += 32)
                dot = fmaf(__bfloat162float(query[h * kIndexHeadDim + d]),
                           __bfloat162float(key[d]), dot);
            for (int delta = 16; delta; delta /= 2)
                dot += __shfl_down_sync(0xffffffff, dot, delta);
            result += fmaxf(0.f, dot);
        }
        if (!lane) a.scores[job] = result;
    }
}

} // namespace

template <class Args>
void launch_indexer_windows(Args input, IndexerPlan plan, std::size_t, std::size_t,
                            CudaExecutionView execution, std::span<const std::int32_t>) {
    const auto stream = execution.stream();
    for_each_indexer_window(input, plan, [&](Args a) {
        const auto p = select_indexer_window(plan, a.width, a.batch,
                                             execution.multiprocessor_count(), false);
        if (!plan.partitions) {
            if constexpr (Args::ragged)
                indexer_select_all_ragged_kernel<<<p.select_workers, 256, 0, stream>>>(a);
            else
                launch_indexer_select_all(a, p.select_workers, stream);
        } else {
            score<<<p.score_workers, 128, 0, stream>>>(a);
            if (plan.partitions == 1) {
                launch_indexer_single_select<6, 2>(a, p.select_workers, stream);
            } else {
                const auto blocks = a.width * a.batch * plan.partitions;
                indexer_partition_select<kIndexerPartition, 6, 2><<<blocks, 256, 0, stream>>>(a);
                launch_indexer_finish<6, 2, kIndexerPartition, 64>(a, stream);
            }
        }
    });
}

template void launch_indexer_windows(IndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);
template void launch_indexer_windows(RaggedIndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);

} // namespace ninfer::ops::detail::qsa
