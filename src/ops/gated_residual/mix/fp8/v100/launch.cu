#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/mix/fp8/v100/prefill.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
template <int Rank>
std::size_t capacity(LinearPolicy, LinearPolicy, bool, int, int last) {
    // Both routes grow monotonically, and the large route starts above the small-route peak.
    if (prefill::selected(Rank, last)) return prefill::layout(last).bytes;
    return std::size_t(last) * Rank * sizeof(float);
}

volta::RowScaled matrix(const Weight& w) {
    return {static_cast<const std::uint8_t*>(w.qdata),
            reinterpret_cast<const volta::Bf16*>(w.scales)};
}

void launch(Weights w, const Tensor& z, Tensor& x, Tensor* j, Workspace workspace,
            CudaExecutionView e) {
    using volta::Bf16;
    const int rank = w.down.weight.n;
    const auto down = matrix(w.down.weight), up = matrix(w.up.weight);
    const volta::Dense inj{w.injection ? static_cast<const Bf16*>(w.injection->qdata) : nullptr};
    const auto* input = static_cast<const Bf16*>(z.data);
    auto* out = static_cast<Bf16*>(x.data);
    auto* coeff = j ? static_cast<float*>(j->data) : nullptr;
    if (prefill::selected(rank, z.ne[2])) {
        prefill::launch(down, up, inj, input, z.ne[2], workspace, out, coeff, e.stream());
        return;
    }
    const auto mem = workspace.reserve(std::size_t(z.ne[2]) * rank * sizeof(float));
    volta::launch(down, up, inj, input, z.ne[0], rank, z.ne[2], static_cast<float*>(mem.data),
                  out, coeff, e.stream());
}
} // namespace

const Implementation& implementation(LinearProfile down, LinearProfile up) {
    static constexpr Implementation entries[]{{2048, 256, capacity<256>, launch},
                                              {5120, 640, capacity<640>, launch}};
    for (const auto& entry : entries)
        if (down.n == entry.rank && down.k == entry.width * kStreams && up.n == down.k &&
            up.k == entry.rank)
            return entry;
    throw std::invalid_argument("hc_mix FP8: unsupported down/up geometry");
}
} // namespace ninfer::ops::detail::hc::mix::fp8
