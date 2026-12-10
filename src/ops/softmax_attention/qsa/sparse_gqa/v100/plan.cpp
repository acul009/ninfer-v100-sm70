#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa/v100/geometry.h"

namespace ninfer::ops::detail::qsa {

namespace {
constexpr int max_split_queries = 2;
constexpr SparseGqaPlan direct{4, 1, SparseGqaInstance::Simt, false};
} // namespace

std::int64_t sparse_gqa_direct_queries(HeadCounts, int) { return max_split_queries + 1; }

int sparse_gqa_long_direct_tokens(ContextBucket) { return 0; }

SparseGqaPlan select_sparse_gqa_plan(KvCacheStorage storage, int tokens, int batch,
                                     HeadCounts heads, ContextBucket bucket, int) {
    if (storage == KvCacheStorage::BFloat16 && batch == 1 && tokens >= 64 &&
        heads.query == 16 && heads.kv == 2)
        return {32, 1, SparseGqaInstance::Mma, false};
    if (storage != KvCacheStorage::BFloat16 || batch != 1 || tokens > max_split_queries ||
        heads.query != 16 || heads.kv != 2)
        return direct;
    auto plan = direct;
    if (bucket >= ContextBucket::K32 && bucket <= ContextBucket::K128) {
        plan.splits  = volta::partitions;
        plan.partial = true;
    }
    plan.merge_node = true;
    return plan;
}

SparseGqaPackedWindows sparse_gqa_packed_windows(KvCacheStorage, HeadCounts, ContextBucket, bool) {
    return {kSparseGqaSlab};
}

SparseGqaPlan select_sparse_gqa_packed_window_plan(KvCacheStorage, int, int, int, HeadCounts,
                                                   ContextBucket, int) {
    return direct;
}

std::uint64_t sparse_gqa_launch_signature(KvCacheStorage, HeadCounts, ContextBucket,
                                          SparseGqaPlan plan, SparseGqaLaunchShape shape) {
    return std::uint64_t(shape.queries) | (std::uint64_t(plan.splits - 1) << 32);
}

} // namespace ninfer::ops::detail::qsa
