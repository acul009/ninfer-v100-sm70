#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ninfer::ops::common {
struct Fp16x3 {
    __half high, middle, low;
    bool exact;
};

// Stored components have weights 1, 2^-11 and 2^-22. Combine the two largest
// magnitudes first so their cancellation cannot erase the remaining small term.
// The FP64 operations also avoid discarding low bits at two FP32 add boundaries.
__device__ __forceinline__ float combine_fp16x3(float high, float middle, float low) {
    const double a = high, b = double(middle) * 0x1p-11, c = double(low) * 0x1p-22;
    const double x = fabs(a), y = fabs(b), z = fabs(c);
    if (x <= y && x <= z) return __double2float_rn(__dadd_rn(__dadd_rn(b, c), a));
    if (y <= z) return __double2float_rn(__dadd_rn(__dadd_rn(a, c), b));
    return __double2float_rn(__dadd_rn(__dadd_rn(a, b), c));
}

// to_half and from_half are inverse, positive normal FP32 powers of two chosen
// for the input row. Only finite, exactly recoverable FP32 inputs are admitted.
__device__ __forceinline__ Fp16x3 pack_fp32_fp16x3(float original, float to_half, float from_half) {
    const float scaled = __fmul_rn(original, to_half);
    const __half high = __float2half_rn(scaled);
    const float h = __half2float(high);
    const float mid_input = __fmul_rn(__fsub_rn(scaled, h), 0x1p11f);
    const __half middle = __float2half_rn(mid_input);
    const float m = __half2float(middle);
    const float low_input = __fmul_rn(__fsub_rn(mid_input, m), 0x1p11f);
    const __half low = __float2half_rn(low_input);
    const float l = __half2float(low);
    if (original == 0.f) return {high, high, high, true}; // preserve signed zero
    // Each subtraction is exact for an admitted rounded component (Sterbenz);
    // the final scaled residual must be represented exactly by the third half.
    // Inverse scaling separately verifies that normalization preserved original.
    if (isfinite(original) && isfinite(h) && isfinite(m) && isfinite(l) && l == low_input &&
        __float_as_uint(__fmul_rn(scaled, from_half)) == __float_as_uint(original) &&
        combine_fp16x3(h, m, l) == scaled) {
        return {high, middle, low, true};
    }
    const auto zero = __float2half_rn(0.f);
    return {zero, zero, zero, false};
}
} // namespace ninfer::ops::common
