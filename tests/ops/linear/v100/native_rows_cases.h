#pragma once

#include "ops/linear/add/runner.h"
#include "ops/linear/projection/runner.h"
#include "ops/linear/split/runner.h"
#include "ops/linear/swiglu/runner.h"
#include "ops/linear/v100/prefill_cases.h"

namespace ninfer::test::native_fp8_rows {
inline void add_cases(linear_suite::Suite& suite) {
    constexpr auto fp8 = QType::FP8_E4M3FN_ROW_BF16;
    constexpr auto a16 = ops::LinearPolicy::A16Only;
    // Full independent represented-input references cover an odd output-row
    // count, selected short widths and unchanged warm routes.
    const std::array<linear::Invocation, 9> widths{{
        {1}, {2}, {4}, {8, linear::CallForm::Policy, a16, true}, {3}, {6}, {7}, {47}, {63}}};
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed,
                      linear_weights::make_fp8_weight,
                      {17, 256, 2707U, linear::Comparison::Full, true, widths});
    // K divisible by four but not eight exercises the existing narrower route;
    // the token stride also prevents assuming every input column is 16B aligned.
    const std::array<linear::Invocation, 2> fallback{{{2}, {8}}};
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed,
                      linear_weights::make_fp8_weight,
                      {17, 260, 2711U, linear::Comparison::Full, true, fallback});

    const std::array<linear_add::Invocation, 4> add{{
        {1}, {2}, {4}, {8, a16, linear_add::GraphReplay::OriginalNegative}}};
    linear_add::add_cases(suite, fp8,
                          {17, 256, 2713U, add, linear_add::FixturePattern::Hashed,
                           linear_add::Samples::All, linear_add::Samples::All});
    constexpr std::array swiglu_widths{1, 2, 4, 8};
    constexpr std::array swiglu_graph{8};
    for (float limit : {0.0F, 1.0F})
        linear_swiglu::add_profile(suite, {fp8, 34, 256, 17, 2719U, a16, limit},
                                   swiglu_widths, swiglu_graph);

    // Segments use parent row origins 0,3. Bias must use the parent origin while
    // output addressing uses each local segment width, including an odd tail.
    linear_split::Profile split{256, {{fp8, 17, 2729U}}, {3, 14}, {{0, 3}, {3, 14}},
                                 {1.0 / 256, 1.0 / 256, 2.0 / 256}};
    split.bias = true;
    split.zero_workspace = true;
    linear_split::add_profile(suite, split,
                              {{.t = 2, .input_seed = 2731U, .full_rows = true},
                               {.t = 8, .graph = true, .input_seed = 2731U,
                                .changed_seed = 2741U, .full_rows = true}});

    // Existing extreme recipes are independent packed-weight/input fixtures:
    // finite results require wide recovery, interleaved with ordinary rows and
    // tokens. Odd N ensures recovery also preserves the final warp footprint.
    const std::array<linear::Invocation, 4> extreme{{
        {1}, {2}, {4}, {8, linear::CallForm::Policy, a16, true}}};
    linear::ShapeCase overflow{5, 16, 2749U, linear::Comparison::Full, true, extreme};
    overflow.activation_generator = dense_prefill::mixed_overflow_inputs;
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed,
                      dense_prefill::overflow_weights, overflow);
}
} // namespace ninfer::test::native_fp8_rows
