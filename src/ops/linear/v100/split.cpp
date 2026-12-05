#include "ops/linear/split/dispatch.h"
#include "ops/linear/v100/projection.h"

namespace ninfer::ops::detail::linear_split {
namespace {
void launch(const Tensor& input, Weights weights, std::span<const Tensor> outputs, MemoryArena*,
            cudaStream_t stream) {
    int first = 0;
    for (const auto& out : outputs) {
        volta::project_rows(input, weights.first, first, out, stream);
        first += out.ne[0];
    }
}

void launch_bias(const Tensor& input, const Weight& weight, const Tensor& bias,
                 std::span<const Tensor> outputs, LinearPolicy, MemoryArena*, cudaStream_t stream) {
    int first = 0;
    for (const auto& out : outputs) {
        volta::project_rows(input, weight, first, out, stream, &bias);
        first += out.ne[0];
    }
}

template <class Range, class Rows>
const SplitShape& select(ProjectionProfile profile, Range segments, Rows rows) {
    if (profile.second || !valid_linear_policy(profile.first.policy))
        throw std::invalid_argument(
            "V100 linear_split requires a single projection parent with a valid policy");
    volta::validate_projection_profile(profile.first.qtype, profile.first.n, profile.first.k);
    int remaining = profile.first.n;
    for (const auto& segment : segments) {
        int count = rows(segment);
        if (count <= 0 || count > remaining)
            throw std::invalid_argument("linear_split: invalid segment");
        remaining -= count;
    }
    if (remaining) throw std::invalid_argument("linear_split: outputs must cover the parent rows");
    static constexpr SplitShape shape{0, 0, {}, launch};
    return shape;
}
} // namespace

const SplitShape& select_split_shape(ProjectionProfile p, std::span<const int> rows) {
    return select(p, rows, [](int n) { return n; });
}

const SplitShape& select_split_shape(ProjectionProfile p, std::span<const Tensor> outputs) {
    return select(p, outputs, [](const Tensor& output) { return output.ne[0]; });
}

const SplitBiasShape& select_split_bias_shape(QType type, int n, int k, LinearPolicy policy,
                                              std::span<const int> rows) {
    select_split_shape({{type, n, k, policy}, {}}, rows);
    static constexpr SplitBiasShape shape{0, 0, {}, launch_bias};
    return shape;
}

const SplitBiasShape& select_split_bias_shape(QType type, int n, int k, LinearPolicy policy,
                                              std::span<const Tensor> outputs) {
    select_split_shape({{type, n, k, policy}, {}}, outputs);
    static constexpr SplitBiasShape shape{0, 0, {}, launch_bias};
    return shape;
}
} // namespace ninfer::ops::detail::linear_split
