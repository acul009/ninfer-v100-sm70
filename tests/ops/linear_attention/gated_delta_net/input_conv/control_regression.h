#pragma once
#include "support.h"
#include "../control/support.h"
#include "ninfer/ops/gdn_input_conv.h"
#include "ops/state_fixture.h"
#include <array>
#if defined(NINFER_V100_GDN_HMMA) && NINFER_V100_GDN_HMMA
#include "ops/linear/prepared_fixture.h"
#endif

namespace ninfer::test::gdn_input_conv {
using input_projection::GuardedBf16Tensor;
// Actual joint Op, with an independent FP64 represented-input full-formula oracle.
// Scenario0 overflows individual FP32 products before exact cancellation;
// scenario1 overflows expf(89) although the complete decay is finite;
// scenario2 underflows softplus(-110) while its product with exp(110) is -1.
// Scenarios3/4 amplify subnormal expf/softplus factors into ordinary finite outputs.
inline int run_control_extreme(int tokens, int scenario, bool prepared = false) {
    constexpr int hidden = 2048, channels = 8192, values = 4096, heads = 32, batch = 2;
    if ((tokens != 1 && tokens != 2 && tokens != 8) || scenario < 0 || scenario > 4)
        throw std::invalid_argument("invalid joint control regression shape");
    const int columns = tokens * batch;
    auto packed = quantized_weight::make_patterned_weight(
        QType::FP8_E4M3FN_ROW_BF16, channels + values, hidden, 911U);
    std::fill_n(packed.payload.begin(), packed.code_plane_bytes, std::uint8_t(0));
    for (int row = 0; row < channels + values; ++row)
        quantized_weight::detail::store_u16_le(packed.payload, packed.scale_plane_offset + 2 * row, 0x3f80);
    input_projection::DevicePackedWeight native(std::move(packed));
    auto input_weight = native.view();
#if defined(NINFER_V100_GDN_HMMA) && NINFER_V100_GDN_HMMA
    std::unique_ptr<linear_suite::PreparedFp8Fixture> bank;
    if (prepared) {
        bank = std::make_unique<linear_suite::PreparedFp8Fixture>(input_weight, native.host.payload);
        input_weight = bank->borrow(input_weight);
    }
#else
    if (prepared) throw std::invalid_argument("prepared control regression needs HMMA build");
#endif
    const ops::SingleProjectionWeight projection{input_weight, ops::LinearPolicy::A16Only};
    gdn_control::Fixture ctrl({heads, hidden}, {columns}, false);
    std::fill(ctrl.x.begin(), ctrl.x.end(), 0.f);
    std::fill(ctrl.weights.a.begin(), ctrl.weights.a.end(), 0.f);
    std::fill(ctrl.weights.b.begin(), ctrl.weights.b.end(), 0.f);
    constexpr std::array logs{0.f, 89.f, 110.f, -100.f, 88.f};
    constexpr std::array biases{0.f, 0.f, -110.f, 1.e38f, -100.f};
    std::fill(ctrl.a_log.begin(), ctrl.a_log.end(), logs[scenario]);
    std::fill(ctrl.dt_bias.begin(), ctrl.dt_bias.end(), biases[scenario]);
    if (scenario == 0) {
        for (int column = 0; column < columns; ++column)
            ctrl.x[std::size_t(column) * hidden] = ctrl.x[std::size_t(column) * hidden + 1] = 0x1p64f;
        for (int head = 0; head < heads; ++head) {
            const auto first = std::size_t(head) * hidden;
            ctrl.weights.a[first] = ctrl.weights.b[first] = 0x1p64f;
            ctrl.weights.a[first + 1] = ctrl.weights.b[first + 1] = -0x1p64f;
        }
    }
    ctrl.weights.upload();
    ctrl.upload();
    const auto reference = gdn_control::projection_reference(ctrl);
    // These are mathematical checks on the independent oracle, not alternate tolerances.
    for (double value : reference.g)
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::runtime_error("control regression reference must be finite FP32 representable");
    auto conv = to_device(std::vector<std::uint16_t>(channels * 4, 0));
    auto state = to_device(std::vector<std::uint16_t>(channels * 3 * batch, 0));
    const Tensor conv_tensor(conv.span(), DType::BF16, {channels, 4});
    RecordStateFixture history(Tensor(state.span(), DType::BF16, {channels, 3, batch}), 2);
    auto offsets = history.record_offsets(std::array<std::int32_t, batch>{0, 1});
    offsets[1] = -1; // Zero-valid row must still receive every physical control/Z write.
    auto selectors = to_device(offsets);
    const Tensor selected(selectors.span(), DType::I64, {batch});
    const std::vector<std::int32_t> extents{tokens, 0};
    auto device_valid = to_device(extents);
    const Tensor valid(device_valid.span(), DType::I32, {batch});
    GuardedBf16Tensor query(2048, columns), key(2048, columns), value(values, columns), z(values, columns);
    GuardedBf16Tensor record(channels, columns);
    const auto shape = [&](GuardedBf16Tensor& tensor, int rows) { return tensor.tensor().view({rows, tokens, batch}); };
    const ops::GdnConvOutputs outputs{shape(query, 2048), shape(key, 2048), shape(value, values), shape(z, values)};
    const auto capacity = ops::gdn_input_proj_conv_control_workspace_capacity_bytes(
        ops::projection_profile(projection), ops::projection_profile(ctrl.weights.prepared), batch, tokens, tokens);
    auto& context = cuda_environment().context;
    DeviceBuffer scratch(context.device(), std::max<std::size_t>(256, capacity));
    MemoryArena arena(scratch.span());
    const ops::GdnConvDestination destination = tokens == 1
        ? ops::GdnConvDestination(history.view(selected))
        : ops::GdnConvDestination(shape(record, channels));
    ops::gdn_input_proj_conv_control(ctrl.input.view({hidden, tokens, batch}), projection,
        conv_tensor, history.view(selected), destination, valid, outputs,
        {ctrl.weights.prepared, ctrl.a_log_tensor, ctrl.dt_bias_tensor, ctrl.outputs},
        arena, context.execution_view());
    context.synchronize();
    const std::string label = "joint control extreme T=" + std::to_string(tokens) + " f=" + std::to_string(scenario);
    int failures = gdn_control::verify_projection(label, ctrl, reference);
    failures += ctrl.check(label);
    failures += native.verify_preserved(label);
    failures += history.verify_guards(label);
    for (const auto* tensor : {&query, &key, &value, &z}) {
        for (auto bits : tensor->bits())
            if (bf16_to_f32(bits) != 0.f) { std::cerr << label << " zero FP8 projection differs from zero\n"; ++failures; break; }
        failures += tensor->verify_guards(label);
    }
    if (tokens != 1) failures += record.verify_guards(label);
    if (arena.used() || arena.peak_used() > capacity) { std::cerr << label << " workspace contract\n"; ++failures; }
#if defined(NINFER_V100_GDN_HMMA) && NINFER_V100_GDN_HMMA
    if (bank) failures += bank->verify();
#endif
    return failures;
}
} // namespace ninfer::test::gdn_input_conv
