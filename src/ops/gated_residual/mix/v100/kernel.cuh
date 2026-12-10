#pragma once

#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::hc::mix::volta {
using Bf16 = __nv_bfloat16;

struct Dense {
    const Bf16* values;

    __device__ float value(std::int64_t index) const { return float(values[index]); }

    __device__ float scale(int) const { return 1.f; }
};

struct RowScaled {
    const std::uint8_t* codes;
    const Bf16* scales;

    __device__ float value(std::int64_t index) const { return common::decode_e4m3(codes[index]); }

    __device__ float scale(int row) const { return float(scales[row]); }
};

// Called only by the output lane. The original operands remain available when an
// unscaled FP32 intermediate overflows before its represented row multiplier.
template <class Matrix, class Input>
__device__ float finish_projection(float result, Matrix w, int row, int width,
                                   const Input* input, float factor = 1.f) {
    if (isfinite(result)) return result;
    double sum = 0.;
    for (int k = 0; k < width; ++k)
        sum += double(w.value(std::int64_t(row) * width + k)) * double(float(input[k]));
    return float(sum * (double(w.scale(row)) * double(factor)));
}

template <class Matrix, class Input>
__device__ float dot(Matrix matrix, int row, int width, const Input* input) {
    float sum = 0.f;
    for (int k = threadIdx.x % 32; k < width; k += 32)
        sum = fmaf(matrix.value(std::int64_t(row) * width + k), float(input[k]), sum);
    for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
    float result = sum * matrix.scale(row);
    if constexpr (std::is_same_v<Matrix, RowScaled>)
        if (threadIdx.x % 32 == 0) result = finish_projection(result, matrix, row, width, input);
    return result;
}

template <class Matrix>
__device__ float down_row(Matrix weights, int row, int width, const Bf16* input, float* sums) {
    float partial = 0.f;
    for (int k = threadIdx.x; k < width; k += blockDim.x)
        partial = fmaf(weights.value(std::int64_t(row) * width + k), float(input[k]), partial);
    return common::block_reduce_sum<256>(partial, sums) * weights.scale(row);
}

__device__ __forceinline__ void write_injection(Dense weights, int row, int width, const Bf16* input,
                                float* sums, float* output) {
    const float b = down_row(weights, row, width, input, sums) * .25f;
    if (threadIdx.x == 0)
        *output = 2.f * common::sigmoid(finish_projection(b, weights, row, width, input, .25f));
}

template <class Matrix, class Activation>
__global__ void down(Matrix weights, Dense injection, const Bf16* input, int width, int rank,
                     Activation* activation, float* coefficients) {
    __shared__ float sums[8];
    const auto token = std::int64_t(blockIdx.x);
    const int row    = blockIdx.y;
    const auto* z    = input + token * width * 4;
    if (row < rank) {
        float a = down_row(weights, row, width * 4, z, sums) * .25f;
        if (threadIdx.x == 0) {
            if constexpr (std::is_same_v<Matrix, RowScaled>)
                a = finish_projection(a, weights, row, width * 4, z, .25f);
            activation[token * rank + row] = common::silu(a);
        }
    } else {
        write_injection(injection, row - rank, width * 4, z, sums, coefficients + (token * 4 + (row - rank)));
    }
}

template <class Matrix, class Activation>
__global__ void up(Matrix weights, const Activation* activation, const Bf16* input, int width, int rank,
                   Bf16* output) {
    const auto token  = std::int64_t(blockIdx.x);
    const int feature = blockIdx.y * 4 + threadIdx.x / 32;
    if (feature >= width) return;
    constexpr bool fp8 = std::is_same_v<Matrix, RowScaled>;
    float sum = 0.f;
    for (int stream = 0; stream < 4; ++stream) {
        const int row = stream * width + feature;
        const float g = dot(weights, row, rank, activation + token * rank);
        if (threadIdx.x % 32 == 0)
            sum += common::sigmoid(g) * ((fp8 ? .25f : 1.f) * float(input[token * width * 4 + row]));
    }
    if (threadIdx.x % 32 == 0) output[token * width + feature] = sum * (fp8 ? 1.f : .25f);
}

// Two verification tokens use the same FP8 row. Keep the original lane assignment,
// FMA sequence, and shuffle tree independently for each token.
template <class Activation>
static __global__ void up_pair(RowScaled weights, const Activation* activation, const Bf16* input,
                               int width, int rank, Bf16* output) {
    const int lane    = threadIdx.x % 32;
    const int feature = blockIdx.x * 4 + threadIdx.x / 32;
    if (feature >= width) return;
    float sum0 = 0.f, sum1 = 0.f;
    for (int stream = 0; stream < 4; ++stream) {
        const int row = stream * width + feature;
        float dot0 = 0.f, dot1 = 0.f;
        for (int k = lane; k < rank; k += 32) {
            const float weight = weights.value(std::int64_t(row) * rank + k);
            dot0               = fmaf(weight, float(activation[k]), dot0);
            dot1               = fmaf(weight, float(activation[rank + k]), dot1);
        }
        for (int offset = 16; offset; offset /= 2) {
            dot0 += __shfl_down_sync(0xffffffff, dot0, offset);
            dot1 += __shfl_down_sync(0xffffffff, dot1, offset);
        }
        if (lane == 0) {
            const float scale = weights.scale(row);
            const float g0 = finish_projection(dot0 * scale, weights, row, rank, activation);
            const float g1 = finish_projection(dot1 * scale, weights, row, rank, activation + rank);
            sum0 += common::sigmoid(g0) * (.25f * float(input[row]));
            sum1 += common::sigmoid(g1) * (.25f * float(input[4 * width + row]));
        }
    }
    if (lane == 0) {
        output[feature]         = sum0;
        output[width + feature] = sum1;
    }
}

template <class Matrix, class Activation>
void launch(Matrix d, Matrix u, Dense injection, const Bf16* z, int width, int rank, int columns,
            Activation* activation, Bf16* output, float* coefficients, cudaStream_t stream) {
    down<<<dim3(columns, rank + (coefficients ? 4 : 0)), 256, 0, stream>>>(
        d, injection, z, width, rank, activation, coefficients);
    CUDA_CHECK(cudaGetLastError());
    if constexpr (std::is_same_v<Matrix, RowScaled>) {
        if (columns == 2 && width == 2048 && rank == 256) {
            up_pair<<<(width + 3) / 4, 128, 0, stream>>>(u, activation, z, width, rank, output);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    up<<<dim3(columns, (width + 3) / 4), 128, 0, stream>>>(u, activation, z, width, rank, output);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::hc::mix::volta
