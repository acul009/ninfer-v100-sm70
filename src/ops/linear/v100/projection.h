#pragma once

#include "ninfer/ops/linear.h"

namespace ninfer::ops::detail::volta {
enum class ProjectionOutput { Bf16, Add, SwiGLU };
void validate_projection_profile(QType format, int rows, int columns);
void project_rows(const Tensor& x, const Weight& w, int first_row, const Tensor& out,
                  cudaStream_t stream, const Tensor* bias = nullptr,
                  ProjectionOutput mode = ProjectionOutput::Bf16, float limit = 0);
} // namespace ninfer::ops::detail::volta
