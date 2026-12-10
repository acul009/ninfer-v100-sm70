#pragma once

#include "support.h"

namespace ninfer::test::hc::mix::fp8 {

// The existing full FP64 oracle decodes these represented matrices and applies
// both nonlinearities. The expected values do not reproduce the private packing.
enum class RangeCase { Compensated, Mixed, Cancellation, LowestBit, Injection };

inline int represented_range(RangeCase pattern, int columns) {
    Weights w(Pattern::Zero, 2048, 256);
    std::vector<float> z(std::size_t(w.total) * Catalog);
    const auto set_scale = [](quantized_weight::PackedWeight& matrix, int row, float scale) {
        quantized_weight::detail::store_u16_le(matrix.payload, matrix.scale_plane_offset + 2 * row,
                                               f32_to_bf16(scale));
    };
    if (pattern == RangeCase::Injection) {
        w.inject.bits[0] = f32_to_bf16(2.f);
        w.inject.bits[1] = f32_to_bf16(-2.f);
        for (int c = 0; c < Catalog; ++c) {
            z[c * w.total] = 0x1p127f;
            z[c * w.total + 1] = 0x1p127f;
        }
    } else if (pattern == RangeCase::Cancellation || pattern == RangeCase::LowestBit) {
        // SiLU(128.03125) and SiLU(128) differ by 1/32 to FP32 accuracy.
        // A single FP16 or BF16 staging word loses the entire gate signal.
        w.down.payload[0] = w.down.payload[1] = w.down.payload[w.total] = 0x70;
        set_scale(w.down, 0, 4.f);
        set_scale(w.down, 1, 4.f);
        w.up.payload[0] = 0x38;
        w.up.payload[1] = 0xb8;
        const bool lowest = pattern == RangeCase::LowestBit;
        if (lowest) {
            // Both rows now receive 128.03125; only row zero receives
            // an extra 2^-16, one FP32 ULP at this magnitude.
            w.down.payload[w.total + 1] = w.down.payload[2] = 0x70;
        }
        set_scale(w.up, 0, lowest ? 65536.f : 32.f);
        for (int c = 0; c < Catalog; ++c) {
            z[c * w.total] = 1.f;
            z[c * w.total + 1] = 0x1p-12f;
            if (lowest) z[c * w.total + 2] = 0x1p-23f;
        }
    } else if (pattern == RangeCase::Compensated) {
        // The unscaled dot exceeds FLT_MAX. The represented weights are small
        // and the dot, SiLU, four stream gates and injection are all finite.
        std::fill_n(w.down.payload.begin(), w.total, std::uint8_t(0x7e));
        set_scale(w.down, 0, 0x1p-125f);
        for (int r = 0; r < w.total; ++r) {
            w.up.payload[std::size_t(r) * w.rank] = 0x38;
            set_scale(w.up, r, 0x1p-10f);
        }
        for (int c = 0; c < Catalog; ++c)
            std::fill_n(z.begin() + c * w.total, w.total, c % 3 == 2 ? 0x1p127f : (c % 2 ? 0x1p115f : 0x1p114f));
        for (int s = 0; s < 4; ++s) w.inject.bits[s * w.total + s * w.width] = f32_to_bf16(0x1p-115f);
    } else {
        // Alternating well-scaled and wide-range rows share one physical tile.
        // Dropping the small z or u changes the gate on the largest output.
        w.down.payload[1] = 0x38;
        w.down.payload[w.total] = 0x38;
        w.up.payload[0] = 0x38;
        set_scale(w.up, 0, 0x1p23f);
        for (int c = 0; c < Catalog; ++c) {
            z[c * w.total] = c % 3 == 2 ? 0x1p30f : 1.f;
            z[c * w.total + 1] = 0x1p-20f;
        }
        w.inject.bits[1] = f32_to_bf16(0x1p20f);
    }
    const auto refresh = [](const auto& represented, auto& decoded, int n, int k) {
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < k; ++c)
                decoded[std::size_t(r) * k + c] = quantized_weight::logical_weight_fp64(represented, r, c);
    };
    refresh(w.down, w.wd, w.rank, w.total);
    refresh(w.up, w.wu, w.total, w.rank);
    w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
    w.du.copy_from_host(w.up.payload.data(), w.du.bytes());
    w.dj.copy_from_host(w.inject.bits.data(), w.dj.bytes());

    auto ref = reference(w, z);
    auto e = cuda_environment().context.execution_view();
    Fixture fixture(w, columns, false, ops::LinearPolicy::A16Only);
    fixture.upload(z, e.stream());
    fixture.invoke(e);
    cuda_synchronize(e.stream());
    return fixture.check(z, ref, "HC represented range " + std::to_string(int(pattern)) +
                                 " columns=" + std::to_string(columns));
}
} // namespace ninfer::test::hc::mix::fp8
