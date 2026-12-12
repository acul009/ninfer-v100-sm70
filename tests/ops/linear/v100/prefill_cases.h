#pragma once

#include "ops/linear/projection/runner.h"
#include "ops/linear/split/runner.h"

namespace ninfer::test::dense_prefill {

// Keep every reference output O(1), so a lost tiny activation or overflowed
// weight scale is observable under the regular A16 criterion.
inline quantized_weight::PackedWeight exponent_weights(int n, int k, std::uint32_t seed) {
    auto w = linear_weights::make_fp8_weight(n, k, seed);
    std::fill_n(w.payload.begin(), std::size_t(n) * k, 0);
    for (int r = 0; r < n; ++r) {
        auto* codes = w.payload.data() + std::size_t(r) * k;
        const std::uint8_t one = r & 4 ? 0xb8 : 0x38;
        std::uint16_t scale = 0x3f80;
        switch (r % 4) {
        case 0:
            codes[0] = codes[32] = codes[64] = one;
            break;
        case 1:
            codes[k - 3] = one;
            scale = (127 + 100) << 7;
            break;
        case 2:
            codes[k - 2] = one;
            scale = (127 - 100) << 7;
            break;
        case 3:
            codes[k - 1] = r & 4 ? 0x81 : 0x01; // ±2^-9 E4M3FN subnormal
            scale = (127 + 2) << 7;
            break;
        }
        quantized_weight::detail::store_u16_le(w.payload, w.scale_plane_offset + 2 * r, scale);
    }
    return w;
}

inline std::vector<std::uint16_t> exponent_inputs(int k, int t, std::uint32_t) {
    std::vector<std::uint16_t> input(std::size_t(k) * t);
    for (int token = 0; token < t; ++token) {
        auto* x = input.data() + std::size_t(token) * k;
        x[0] = 0x4300;  // 128
        x[32] = 0x3d00; // 1/32
        x[64] = 0xc300; // -128
        x[k - 1] = 0x437f; // 255
        if (token % 32 == 31 || token == t - 1) {
            x[k - 3] = (127 - 100) << 7;
            x[k - 2] = (127 + 100) << 7;
        }
    }
    return input;
}

inline std::vector<int> token_samples(int t) {
    return {0, 1, 15, 16, 30, 31, 32, 63, 64, 95, 96, t - 2, t - 1};
}

// Four rows isolate finite results that require a raw dot wider than FP32.
// The standard oracle independently decodes native codes and scales first.
inline quantized_weight::PackedWeight overflow_weights(int n, int k, std::uint32_t seed) {
    auto w = linear_weights::make_fp8_weight(n, k, seed);
    std::fill_n(w.payload.begin(), std::size_t(n) * k, 0);
    for (int r = 0; r < 4; ++r) {
        auto* codes = w.payload.data() + std::size_t(r) * k;
        codes[0] = r == 2 ? 0xfe : 0x7e; // -448 or +448
        if (r == 1 || r == 3) codes[4] = 0xfe;
        if (r == 3) codes[8] = 0x38;
        quantized_weight::detail::store_u16_le(w.payload, w.scale_plane_offset + 2 * r, 2u << 7);
    }
    return w;
}

inline std::vector<std::uint16_t> overflow_inputs(int k, int t, std::uint32_t) {
    std::vector<std::uint16_t> input(std::size_t(k) * t);
    for (int token : {0, t - 1}) {
        auto* x = input.data() + std::size_t(token) * k;
        x[0] = x[4] = x[8] = 254u << 7; // 2^127
    }
    return input;
}

// The public runner may generate the maximum T and test its prefixes. Depend
// only on token index so individual and grouped runs exercise identical masks.
inline std::vector<std::uint16_t> mixed_overflow_inputs(int k, int t, std::uint32_t) {
    std::vector<std::uint16_t> input(std::size_t(k) * t);
    for (int token = 0; token < t; ++token) {
        auto* x = input.data() + std::size_t(token) * k;
        if (token == 1 || token == 2 || token == 4 || token == 7) {
            const auto huge = std::uint16_t((254u << 7) | ((token & 1) << 15));
            x[0] = x[4] = x[8] = huge;
        } else {
            x[0] = std::uint16_t(((127 + 116) << 7) | (token << 3));
        }
    }
    return input;
}

inline void add_cases(linear_suite::Suite& suite) {
    constexpr auto fp8 = QType::FP8_E4M3FN_ROW_BF16;
    constexpr auto a16 = ops::LinearPolicy::A16Only;
    const std::array<linear::Invocation, 3> exponents{{
        {127}, {128}, {129, linear::CallForm::Policy, a16, true}}};
    linear::ShapeCase range{2048, 4096, 2503U, linear::Comparison::Sampled, true, exponents};
    range.activation_generator = exponent_inputs;
    range.column_sampler = token_samples;
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed, exponent_weights, range);

    // Row, shared-weight two-token, and tensor-core prefill/tail routes.
    const std::array<linear::Invocation, 3> overflow_calls{{{1}, {2}, {129}}};
    linear::ShapeCase overflow{2048, 4096, 2543U, linear::Comparison::Sampled, true, overflow_calls};
    overflow.activation_generator = overflow_inputs;
    overflow.row_sampler = [](int n) { return std::vector{0, 1, 2, 3, n - 1}; };
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed, overflow_weights, overflow);

    const std::array<linear::Invocation, 3> mixed_calls{{
        {2}, {4}, {8, linear::CallForm::Policy, a16, true}}};
    linear::ShapeCase mixed{4, 16, 2551U, linear::Comparison::Sampled, true, mixed_calls};
    mixed.activation_generator = mixed_overflow_inputs;
    // The cancellation rows stay O(1) for both ordinary and recovered tokens.
    mixed.row_sampler = [](int) { return std::vector{1, 3}; };
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed, overflow_weights, mixed);

    // GDN split parent. The second segment checks native FP8 rows and scale
    // addresses after a nonzero row offset. QSA places two fast segments
    // between differently sized ordinary segments in the same parent.
    for (std::vector<int> rows : {std::vector{8192, 4096},
                                  std::vector{512, 512, 128, 4096, 4096, 512}}) {
        std::vector<linear_split::Region> regions;
        int n = 0;
        for (int size : rows) {
            regions.push_back({n, size});
            n += size;
        }
        linear_split::Profile p{2048, {{fp8, n, 2509U}}, rows, regions,
                                {1.0 / 256, 1.0 / 256, 2.0 / 256}};
        p.binding = linear_split::Binding::ProjectionInputs;
        p.zero_workspace = true;
        linear_split::add_profile(suite, p, {{.t = 129, .graph = true, .input_seed = 2521U,
                                              .changed_seed = 2531U,
                                              .columns = linear_split::Columns::Seven}});
    }
    const std::array<linear::Invocation, 1> long_prefill{{{2023}}};
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed, linear_weights::make_fp8_weight,
                      {2048, 4096, 2539U, linear::Comparison::Sampled, true, long_prefill});

    // Production Tensor Core geometries with complete/tail prefill blocks. Keep
    // the independent represented-input oracle and existing A16 criterion.
    const std::array<linear::Invocation, 6> pipeline_calls{{
        {31}, {32, linear::CallForm::Policy, a16, true}, {63},
        {129, linear::CallForm::Policy, a16, true}, {255}, {4097}}};
    for (const auto& shape : {std::pair{8192, 2048}, std::pair{4096, 2048},
                              std::pair{2048, 4096}}) {
        linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed,
                          linear_weights::make_fp8_weight,
                          {shape.first, shape.second, 2579U, linear::Comparison::Sampled,
                           true, pipeline_calls});
    }
}
} // namespace ninfer::test::dense_prefill
