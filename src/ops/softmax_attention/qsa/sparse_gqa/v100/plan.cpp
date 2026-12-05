#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {

std::int64_t sparse_gqa_direct_queries(HeadCounts, int) { return 1; }
int sparse_gqa_long_direct_tokens(ContextBucket) { return 0; }

SparseGqaPlan select_sparse_gqa_plan(KvCacheStorage, int, int, HeadCounts, ContextBucket, int) {
    return {4, 1, SparseGqaInstance::Simt, false};
}

SparseGqaPackedWindows sparse_gqa_packed_windows(KvCacheStorage, HeadCounts, ContextBucket, bool) {
    return {kSparseGqaSlab};
}

SparseGqaPlan select_sparse_gqa_packed_window_plan(KvCacheStorage storage, int width, int, int,
                                                    HeadCounts heads, ContextBucket bucket, int sms) {
    return select_sparse_gqa_plan(storage, width, 1, heads, bucket, sms);
}

std::uint64_t sparse_gqa_launch_signature(KvCacheStorage, HeadCounts, ContextBucket, SparseGqaPlan,
                                          SparseGqaLaunchShape shape) {
    return shape.queries;
}

} // namespace ninfer::ops::detail::qsa
