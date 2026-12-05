#include "ops/linear/projection/runner.h"
#include "ops/linear/add/runner.h"
#include "ops/linear/swiglu/runner.h"
#include "ops/linear/split/runner.h"

int main(int argc, char** argv) {
    using namespace ninfer;
    using namespace ninfer::test;
    using Policy       = ops::LinearPolicy;
    constexpr auto fp8 = QType::FP8_E4M3FN_ROW_BF16;
    linear_suite::Suite suite;
    std::vector<linear::Invocation> calls{{1, linear::CallForm::A16Convenience},
                                          {2},
                                          {5, linear::CallForm::Policy, Policy::AllowA8, true},
                                          {33}};
    for (int k : {2048, 4096})
        linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed,
                          linear_weights::make_fp8_weight,
                          {2048, k, 883U, linear::Comparison::Sampled, true, calls});
    linear::add_shape(suite, QType::BF16, linear::ActivationRecipe::Hashed,
                      linear_weights::make_bf16_weight,
                      {10240, 2048, 347U, linear::Comparison::Sampled, true, calls});
    std::vector<linear::Invocation> head{{1, linear::CallForm::A16Convenience}};
    linear::add_shape(suite, fp8, linear::ActivationRecipe::Hashed, linear_weights::make_fp8_weight,
                      {248320, 2048, 887U, linear::Comparison::Sampled, false, head});
    for (std::vector<int> segments : {std::vector{512, 512, 128, 4096, 4096, 512},
                                      std::vector{8192, 4096}, std::vector{512, 512, 128}}) {
        int start = 0;
        std::vector<linear_split::Region> regions;
        for (int count : segments) {
            regions.push_back({start, count});
            start += count;
        }
        linear_split::Profile p{
            2048, {{fp8, start, 457U}}, segments, regions, {1.0 / 256, 1.0 / 256, 2.0 / 256}};
        p.binding        = linear_split::Binding::ProjectionInputs;
        p.zero_workspace = true;
        linear_split::add_profile(suite, p,
                                  {{.t = 1, .input_seed = 461U},
                                   {.t            = 5,
                                    .policy       = Policy::AllowA8,
                                    .graph        = true,
                                    .input_seed   = 463U,
                                    .changed_seed = 467U},
                                   {.t = 33, .input_seed = 469U},
                                   {.t = 0, .workspace_intervals = true},
                                   {.t = 0, .validate_operands = true}});
    }
    for (QType type : {fp8, QType::BF16}) {
        const std::array<linear_add::Invocation, 2> add_calls{
            {{2}, {7, Policy::AllowA8, linear_add::GraphReplay::OriginalNegative}}};
        linear_add::add_cases(suite, type, {512, 2048, 586U, add_calls});
        constexpr std::array tokens{1, 5, 17};
        constexpr std::array graph{5};
        linear_swiglu::add_profile(suite, {type, 1024, 2048, 512, 971U, Policy::A16Only}, tokens,
                                   graph);
    }
    return suite.main(argc, argv);
}
