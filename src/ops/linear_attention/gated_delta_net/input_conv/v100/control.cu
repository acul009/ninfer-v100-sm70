#include "ops/linear_attention/gated_delta_net/input_conv/v100_control.h"
#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/control_output.cuh"
#include "ops/linear/v100/dot.cuh"
#include "ops/common/numeric/math.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::gdn_input::v100 {
namespace {
constexpr int kInputRows = 2048, kChannels = 8192, kValueRows = 4096;
constexpr int kProjectedRows = kChannels + kValueRows, kHeads = 32, kWarps = 4;

struct Inputs {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const __nv_bfloat16* scales;
    const __nv_bfloat16* control_weights;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

// Projection and control rows share one launch but have independent warps. No
// inter-CTA dependency or shared scratch: a channel reads its complete initial
// history before publishing, so exact own-row update aliases remain valid.
template <int Tokens, class Publish>
__global__ void joint_control_kernel(Inputs in,
                                     GdnConvOutput<GdnConvGeometry<kValueRows>, Tokens, Publish> out) {
    const int row = blockIdx.x * kWarps + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int batch = blockIdx.y;
    const auto* x = in.x + std::int64_t(batch) * Tokens * kInputRows;
    if (row >= kProjectedRows) {
        const int control_row = row - kProjectedRows;
        if (control_row >= 2 * kHeads) return;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            // BF16 represented operands contract in FP32, with no BF16 a/b
            // projection boundary. Controls cover every physical column even
            // when the convolution's valid count is zero.
            const float dot = volta::dot<false>(x + t * kInputRows, in.control_weights,
                                                nullptr, control_row, kInputRows);
            if (!lane) {
                const int head = control_row % kHeads;
                const auto index = (std::int64_t(batch) * Tokens + t) * kHeads + head;
                const bool decay = control_row < kHeads;
                const float value = finish_control_output(
                    dot, x + t * kInputRows,
                    in.control_weights + std::int64_t(control_row) * kInputRows, kInputRows,
                    decay, in.a_log[head], in.dt_bias[head]);
                if (decay) in.g[index] = value;
                else in.beta[index] = value;
            }
        }
        return;
    }

    float projected[Tokens];
    // T8 uses two four-token contractions, bounding the live decode/activation
    // tile. All eight projected values are finished before convolution reads or
    // publishes any history; the public temporal/state contract is unchanged.
    constexpr int Tile = Tokens <= 4 ? Tokens : 4;
    static_assert(Tokens % Tile == 0);
#pragma unroll
    for (int begin = 0; begin < Tokens; begin += Tile) {
        const auto* first = x + begin * kInputRows;
        float partial[Tile];
        if (!volta::try_fp8_tile_dot16(first, in.codes, in.scales, row, kInputRows, partial)) {
            // Legal input/code offsets need not satisfy the wider loads. Keep
            // the prior aligned-four-byte or scalar contraction in that case.
#pragma unroll
            for (int t = 0; t < Tile; ++t)
                partial[t] = volta::dot<true>(first + t * kInputRows, in.codes, in.scales,
                                              row, kInputRows);
        }
        if (!lane) {
#pragma unroll
            for (int t = 0; t < Tile; ++t)
                projected[begin + t] = volta::finish_fp8_projection(
                    partial[t], first + t * kInputRows, in.codes, in.scales, row, kInputRows);
        }
    }
    if (!lane) {
        out.conv.batch_row = batch;
        // Z has a full physical write domain, unlike masked Q/K/V. The
        // convolution adapter resolves the batch offset for Q/K/V and history.
        out.z += std::int64_t(batch) * Tokens * kValueRows;
        out.store_row(row, projected);
    }
}

template <int Tokens, class Publish>
void launch(const Tensor& x, const Weight& input, const Tensor& convolution,
            ConstStateFieldView source, const Tensor& valid, GdnConvOutputs out,
            const Weight& control_weights, GdnConvControl control, Publish publish,
            int batch, cudaStream_t stream) {
    const Inputs in{static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(input.qdata),
                    static_cast<const __nv_bfloat16*>(input.scales),
                    static_cast<const __nv_bfloat16*>(control_weights.qdata),
                    static_cast<const float*>(control.a_log.data),
                    static_cast<const float*>(control.dt_bias.data),
                    static_cast<float*>(control.out.g.data),
                    static_cast<float*>(control.out.beta.data)};
    auto output = make_gdn_conv_output<GdnConvGeometry<kValueRows>, Tokens>(
        convolution, source, valid, out.query, out.key, out.value, out.z, publish);
    joint_control_kernel<Tokens><<<dim3((kProjectedRows + 2 * kHeads) / kWarps, batch),
                                   kWarps * 32, 0, stream>>>(in, output);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_joint_control(const Tensor& x, const Weight& input, const Tensor& convolution,
                          ConstStateFieldView source, GdnConvDestination destination,
                          const Tensor& valid, GdnConvOutputs out, const Weight& control_weights,
                          GdnConvControl control, Batch batch, cudaStream_t stream) {
    const auto run = [&]<int Tokens>(auto publish) {
        launch<Tokens>(x, input, convolution, source, valid, out, control_weights, control,
                       publish, batch.rows, stream);
    };
    if (auto* state = std::get_if<StateFieldView>(&destination)) {
        const HistoryDestination dst{state->records.storage.data,
                                     static_cast<const std::int64_t*>(state->records.byte_offsets.data),
                                     nullptr, state->field.tensor.region.offset, 0};
        return run.template operator()<1>(make_snapshot_history_publish(dst, kChannels));
    }
    const RecordColumnPublish publish{
        static_cast<__nv_bfloat16*>(std::get<Tensor>(destination).data), kChannels, batch.tokens};
    switch (batch.tokens) {
    case 2: return run.template operator()<2>(publish);
    case 4: return run.template operator()<4>(publish);
    case 8: return run.template operator()<8>(publish);
    default: throw std::logic_error("V100 joint GDN control received an unplanned width");
    }
}
} // namespace ninfer::ops::detail::gdn_input::v100
