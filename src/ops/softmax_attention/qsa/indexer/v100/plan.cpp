#include "ops/softmax_attention/qsa/indexer/plan.h"

namespace ninfer::ops::detail::qsa {

int indexer_workspace_breakpoint(int, ContextBucket) { return 0; }

IndexerPlan select_indexer_plan(int tokens, int batch, ContextBucket bucket) {
    const auto slots = std::int64_t(tokens) * batch;
    const int capacity = slots <= kIndexerGraphPatchMaxSlots ? int(slots) : kIndexerMaxWindowQueries;
    const int rows = batch;
    const int width = std::min(tokens, std::max(1, capacity / rows));
    const int cols  = context_bucket_tokens(bucket) / 4;
    const int parts =
        cols <= kIndexerSelected ? 0 : (cols + kIndexerPartition - 1) / kIndexerPartition;
    return {width, width * rows, cols, parts, rows, false, slots <= kIndexerGraphPatchMaxSlots ? 3 : 0};
}

IndexerWindowPlan select_indexer_window(IndexerPlan plan, int width, int batch, int sms, bool,
                                        int) {
    const auto slots = std::int64_t(width) * batch;
    return {1, indexer_workers(8, sms, slots * (plan.columns / 4)), indexer_workers(4, sms, slots),
            1, IndexerScore::Simt32};
}

} // namespace ninfer::ops::detail::qsa
