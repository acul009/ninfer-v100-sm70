#include "ops/gated_residual/mix/bf16/launch.h"
#include "ops/gated_residual/mix/v100/kernel.cuh"

namespace ninfer::ops::detail::hc::mix::bf16 {
Plan select_plan(Kind, std::int32_t) { return {Down::Gemv, Up::Gemv}; }

std::size_t capacity(Weights weights, std::int32_t first, std::int32_t last) {
    describe_weights(weights);
    validate_interval(first, last);
    return layout(weights.kind, last, 1).bytes;
}

void launch(Kind kind, Operands o, Plan, Scratch scratch, CudaExecutionView e) {
    using volta::Bf16;
    const auto* d = static_cast<const Bf16*>(o.down);
    volta::launch(volta::Dense{d}, volta::Dense{static_cast<const Bf16*>(o.up)},
                  {kind == Kind::Block ? d + kRank * kResidualWidth : nullptr},
                  static_cast<const Bf16*>(o.normalized), kWidth, kRank, o.columns,
                  static_cast<Bf16*>(scratch.activation), static_cast<Bf16*>(o.output), o.injection,
                  e.stream());
}
} // namespace ninfer::ops::detail::hc::mix::bf16
