#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {

void launch_sparse_gqa_prefill(SparseGqaArguments arguments, int queries,
                               CudaExecutionView execution);

} // namespace ninfer::ops::detail::qsa
