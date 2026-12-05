#pragma once

#include "ops/common/numeric/math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace ninfer::ops::detail::hc::mix::volta {
using Bf16 = __nv_bfloat16;

struct Dense {
    const Bf16* values;

    __device__ float value(std::int64_t index) const { return float(values[index]); }

    __device__ float scale(int) const { return 1.f; }
};

struct RowScaled {
    const __nv_fp8_e4m3* codes;
    const Bf16* scales;

    __device__ float value(std::int64_t index) const { return float(codes[index]); }

    __device__ float scale(int row) const { return float(scales[row]); }
};

template <class Matrix>
__device__ float dot(Matrix matrix, int row, int width, const Bf16* input) {
    float sum = 0.f;
    for (int k = threadIdx.x % 32; k < width; k += 32)
        sum = fmaf(matrix.value(std::int64_t(row) * width + k), float(input[k]), sum);
    for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
    return sum * matrix.scale(row);
}

template <class Matrix>
__global__ void down(Matrix weights, Dense injection, const Bf16* input, int width, int rank,
                     Bf16* activation, float* coefficients) {
    const auto token = std::int64_t(blockIdx.x);
    const int row    = blockIdx.y * 4 + threadIdx.x / 32;
    const auto* z    = input + token * width * 4;
    if (row < rank) {
        const float a = dot(weights, row, width * 4, z) * .25f;
        if (threadIdx.x % 32 == 0) activation[token * rank + row] = common::silu(a);
    } else if (coefficients && row < rank + 4) {
        const float b = dot(injection, row - rank, width * 4, z);
        if (threadIdx.x % 32 == 0)
            coefficients[token * 4 + row - rank] = 2.f * common::sigmoid(b * .25f);
    }
}

template <class Matrix>
__global__ void up(Matrix weights, const Bf16* activation, const Bf16* input, int width, int rank,
                   Bf16* output) {
    const auto token  = std::int64_t(blockIdx.x);
    const int feature = blockIdx.y * 4 + threadIdx.x / 32;
    if (feature >= width) return;
    float sum = 0.f;
    for (int stream = 0; stream < 4; ++stream) {
        const int row = stream * width + feature;
        const float g = dot(weights, row, rank, activation + token * rank);
        if (threadIdx.x % 32 == 0)
            sum += common::sigmoid(g) * float(input[token * width * 4 + row]);
    }
    if (threadIdx.x % 32 == 0) output[token * width + feature] = sum * .25f;
}

template <class Matrix>
void launch(Matrix d, Matrix u, Dense injection, const Bf16* z, int width, int rank, int columns,
            Bf16* activation, Bf16* output, float* coefficients, cudaStream_t stream) {
    down<<<dim3(columns, (rank + (coefficients ? 4 : 0) + 3) / 4), 128, 0, stream>>>(
        d, injection, z, width, rank, activation, coefficients);
    CUDA_CHECK(cudaGetLastError());
    up<<<dim3(columns, (width + 3) / 4), 128, 0, stream>>>(u, activation, z, width, rank, output);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::hc::mix::volta
