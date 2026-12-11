#pragma once

#include "ops/linear_attention/gated_delta_net/control/operands.h"
#include "ops/linear_attention/gated_delta_net/input_conv/operands.h"
#include "ninfer/ops/gdn_input_conv.h"

namespace ninfer::ops::detail::gdn_input::v100 {

// Joint-operation route only. Native projection operands remain unchanged; both
// the interval capacity query and execution use this metadata-only selection.
inline bool joint_control_supported(const WeightProfile& input,
                                    gdn_control::Geometry control, Batch batch) {
    return input.format == Format::Fp8 && input.geometry.input_rows == 2048 &&
           input.geometry.query_rows == 2048 && input.geometry.key_rows == 2048 &&
           input.geometry.value_rows == 4096 && control.heads == 32 &&
           control.input_rows == 2048 && batch.rows > 0 && batch.rows <= 32 &&
           (batch.tokens == 1 || batch.tokens == 2 || batch.tokens == 4 || batch.tokens == 8);
}

// Caller has validated the full joint Op, including source/destination aliases.
// Zero caller scratch and no retained resources; all writes use the supplied stream.
void launch_joint_control(const Tensor& x, const Weight& input, const Tensor& convolution,
                          ConstStateFieldView source, GdnConvDestination destination,
                          const Tensor& valid, GdnConvOutputs out, const Weight& control_weights,
                          GdnConvControl control, Batch batch, cudaStream_t stream);

} // namespace ninfer::ops::detail::gdn_input::v100
