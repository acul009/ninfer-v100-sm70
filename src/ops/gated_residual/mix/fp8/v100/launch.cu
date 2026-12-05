#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/mix/v100/kernel.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
template <int Rank>
std::size_t capacity(LinearPolicy, LinearPolicy, bool, int, int last) {
    return std::size_t(last) * Rank * sizeof(volta::Bf16);
}

volta::RowScaled matrix(const Weight& w) {
    return {reinterpret_cast<const __nv_fp8_e4m3*>(w.qdata),
            reinterpret_cast<const volta::Bf16*>(w.scales)};
}

void launch(Weights w, const Tensor& z, Tensor& x, Tensor* j, Workspace workspace,
            CudaExecutionView e) {
    using volta::Bf16;
    const int rank = w.down.weight.n;
    const auto mem = workspace.reserve(std::size_t(z.ne[2]) * rank * sizeof(Bf16));
    volta::launch(matrix(w.down.weight), matrix(w.up.weight),
                  {w.injection ? reinterpret_cast<const Bf16*>(w.injection->qdata) : nullptr},
                  static_cast<const Bf16*>(z.data), z.ne[0], rank, z.ne[2],
                  static_cast<Bf16*>(mem.data), static_cast<Bf16*>(x.data),
                  j ? static_cast<float*>(j->data) : nullptr, e.stream());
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
