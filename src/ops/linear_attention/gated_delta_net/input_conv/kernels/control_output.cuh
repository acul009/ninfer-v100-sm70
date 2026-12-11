#pragma once

#include "ops/common/numeric/math.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include <cfloat>

namespace ninfer::ops::detail::gdn_input {
// Exceptional recovery belongs to the GDN output, not the shared contraction.
// Only the output-owning lane calls this; no allocation or warp collective.
static __device__ __noinline__ double control_dot_wide(
    const __nv_bfloat16* input, const __nv_bfloat16* row, int columns) {
    double sum = 0.;
    for (int k = 0; k < columns; ++k)
        sum += double(__bfloat162float(input[k])) * double(__bfloat162float(row[k]));
    return sum;
}

static __device__ __noinline__ float control_decay_wide(double dot, float a_log, float bias) {
    const double s = dot + double(bias);
    // log(softplus(s)) avoids an overflowing exp(a_log), or an underflowing
    // softplus(s), before their mathematically representable product is formed.
    const double log_softplus = s > 40. ? log(s)
                                : s < -40. ? s : log(log1p(exp(s)));
    return static_cast<float>(-exp(double(a_log) + log_softplus));
}

__device__ __forceinline__ float finish_control_output(
    float dot, const __nv_bfloat16* input, const __nv_bfloat16* row, int columns,
    bool decay, float a_log, float bias) {
    if (!isfinite(dot)) {
        const double wide = control_dot_wide(input, row, columns);
        if (decay) return control_decay_wide(wide, a_log, bias);
        const double e = exp(-fabs(wide));
        return static_cast<float>(wide >= 0. ? 1. / (1. + e) : e / (1. + e));
    }
    if (!decay) return common::sigmoid(dot);
    const float s = dot + bias;
    const float a = expf(a_log);
    const float soft = common::softplus(s);
    const float value = -a * soft;
    if (isfinite(s) && isfinite(a) && isfinite(soft) && isfinite(value) && a >= FLT_MIN && soft >= FLT_MIN)
        return value;
    return control_decay_wide(double(dot), a_log, bias);
}
} // namespace ninfer::ops::detail::gdn_input
