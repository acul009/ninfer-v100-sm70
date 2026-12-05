#include "ops/gated_residual/norm_combine/launch.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::hc {
namespace {
template <int Width>
void launch(Form form, Operands o, CudaExecutionView e) {
    switch (form) {
    case Form::ExpandNorm:
        return launch_norm_rows<Width, Form::ExpandNorm>(o, e);
    case Form::GroupedNorm:
        return launch_norm_rows<Width, Form::GroupedNorm>(o, e);
    case Form::Combine:
        return launch_combine<Width, Form::Combine>(o, e);
    case Form::CombineNorm:
        return launch_norm_rows<Width, Form::CombineNorm>(o, e);
    case Form::AddNorm:
        return launch_norm_rows<Width, Form::AddNorm>(o, e);
    }
    throw std::logic_error("gated residual: invalid form");
}

using Implementation = void (*)(Form, Operands, CudaExecutionView);

Implementation implementation(int width) {
    switch (width) {
    case 2048:
        return launch<2048>;
    case 2560:
        return launch<2560>;
    case 5120:
        return launch<5120>;
    default:
        throw std::invalid_argument("gated residual: unsupported residual width");
    }
}
} // namespace

void validate_norm_combine_width(int width) { (void)implementation(width); }

void launch_norm_combine(Form form, Operands o, CudaExecutionView e) {
    implementation(o.width)(form, o, e);
}
} // namespace ninfer::ops::detail::hc
