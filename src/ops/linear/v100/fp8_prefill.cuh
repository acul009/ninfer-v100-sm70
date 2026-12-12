#pragma once

#include "ops/linear/v100/dot.cuh"
#include "ops/linear/v100/projection.h"

#include <mma.h>

namespace ninfer::ops::detail::volta::dense_prefill {

// Each CTA owns the complete K reduction for 32 tokens and 64 output rows.
// FP8 bytes stay in their native row-major backing. Both operand tiles and the
// output tile are CTA-local and require no arena storage or stream state.
constexpr int token_tile = 32;
constexpr int row_tile = 64;
constexpr int depth_tile = 32;
constexpr int shared_stride = depth_tile + 8;
constexpr int threads = 128;

// Keep the next native weight tile in registers while the current shared
// operands are consumed. The caller only prefetches a complete valid K tile.
struct WeightTile {
    unsigned codes[4];
};

__device__ __forceinline__ void load_weight_tile(
    WeightTile& tile, const std::uint8_t* weights, int depth,
    int first_output, int first_row, int k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j * threads;
        const int row = i / (depth_tile / 4);
        const int column = (i % (depth_tile / 4)) * 4;
        tile.codes[j] = common::load_vec<unsigned>(
            weights + std::int64_t(first_row + first_output + row) * depth + k + column);
    }
}

__device__ __forceinline__ unsigned stage_input(unsigned bf16, bool& unsafe) {
    // BF16 * 2^8 is exactly representable as a normal half for original
    // exponents -22..7. Signed zeros are exact. Recompute other inputs from
    // their original words, including BF16 subnormals and non-finite values.
    const unsigned magnitude = bf16 & 0x7fffu;
    const unsigned sign = bf16 & 0x8000u;
    if (magnitude == 0) return sign;
    if (magnitude < (105u << 7) || magnitude >= (135u << 7)) {
        unsafe = true;
        return 0;
    }
    return sign | ((magnitude - (104u << 7)) << 3);
}

__device__ __forceinline__ unsigned stage_pair(unsigned packed, bool& unsafe) {
    const unsigned first = stage_input(packed & 0xffffu, unsafe);
    const unsigned second = stage_input(packed >> 16, unsafe);
    return first | (second << 16);
}

__global__ void project_prefill(const __nv_bfloat16* input, const std::uint8_t* weights,
                                const __nv_bfloat16* scales, int depth, int first_row, int rows,
                                int tokens, __nv_bfloat16* dst) {
    namespace wmma = nvcuda::wmma;
    __shared__ __align__(32) __half a[token_tile][shared_stride];
    __shared__ __align__(32) __half b[row_tile][shared_stride];
    __shared__ __align__(32) float result[token_tile][row_tile];
    __shared__ unsigned unsafe_tokens;
    const int first_token = blockIdx.y * token_tile;
    const int first_output = blockIdx.x * row_tile;
    const int warp = threadIdx.x / 32;

    if (threadIdx.x == 0) unsafe_tokens = 0;
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sums[2];
    for (auto& sum : sums) wmma::fill_fragment(sum, 0.f);

    // Every thread always stages the same token rows. Accumulate rare outlier
    // bits in registers and combine them just once after all HMMA work.
    unsigned unsafe = 0;
    WeightTile current{};
    load_weight_tile(current, weights, depth, first_output, first_row, 0);
    for (int k = 0; k < depth; k += depth_tile) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = threadIdx.x + j * threads;
            const int token = i / (depth_tile / 4);
            const int column = (i % (depth_tile / 4)) * 4;
            uint2 packed{};
            if (first_token + token < tokens)
                packed = common::load_vec<uint2>(
                    input + std::int64_t(first_token + token) * depth + k + column);
            bool bad = false;
            const unsigned lo = stage_pair(packed.x, bad);
            const unsigned hi = stage_pair(packed.y, bad);
            *reinterpret_cast<uint2*>(&a[token][column]) = make_uint2(lo, hi);
            if (bad) unsafe |= 1u << token;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = threadIdx.x + j * threads;
            const int row = i / (depth_tile / 4);
            const int column = (i % (depth_tile / 4)) * 4;
            float decoded[4];
            decode_fp8_quad(current.codes[j], decoded);
            // Every finite E4M3FN value is exactly normal-half representable
            // or zero. Row scaling and exceptional finish remain in FP32/FP64.
            auto* target = reinterpret_cast<__half2*>(&b[row][column]);
            target[0] = __floats2half2_rn(decoded[0], decoded[1]);
            target[1] = __floats2half2_rn(decoded[2], decoded[3]);
        }
        __syncthreads();
        WeightTile next{};
        const bool has_next = k + depth_tile < depth;
        if (has_next)
            load_weight_tile(next, weights, depth, first_output, first_row, k + depth_tile);
#pragma unroll
        for (int inner = 0; inner < depth_tile; inner += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> weight;
            wmma::load_matrix_sync(weight, &b[warp * 16][inner], shared_stride);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> activation;
                wmma::load_matrix_sync(activation, &a[j * 16][inner], shared_stride);
                wmma::mma_sync(sums[j], activation, weight, sums[j]);
            }
        }
        __syncthreads();
        if (has_next) current = next;
    }
    if (unsafe) atomicOr(&unsafe_tokens, unsafe);
#pragma unroll
    for (int j = 0; j < 2; ++j)
        wmma::store_matrix_sync(&result[j * 16][warp * 16], sums[j], row_tile, wmma::mem_row_major);
    __syncthreads();
    const unsigned bad = unsafe_tokens;
    const int valid = min(token_tile, tokens - first_token);
    for (int i = threadIdx.x; i < valid * row_tile; i += threads) {
        const int token = i / row_tile, row = i % row_tile;
        if ((bad & (1u << token)) == 0) {
            const float dot_product = result[token][row] * 0x1p-8f;
            const int weight_row = first_row + first_output + row;
            const float scale = __bfloat162float(scales[weight_row]);
            const auto* x = input + std::int64_t(first_token + token) * depth;
            const float value = finish_fp8_projection(dot_product * scale, x, weights, scales,
                                                      weight_row, depth);
            dst[std::int64_t(first_token + token) * rows + first_output + row] =
                __float2bfloat16_rn(value);
        }
    }

    for (unsigned remaining = bad; remaining; remaining &= remaining - 1) {
        const int token = first_token + __ffs(remaining) - 1;
        const auto* x = input + std::int64_t(token) * depth;
        for (int row = warp; row < row_tile; row += threads / 32) {
            const int weight_row = first_row + first_output + row;
            const float sum = dot<true>(x, weights, scales, weight_row, depth);
            if (threadIdx.x % 32 == 0) {
                const float value = finish_fp8_projection(sum, x, weights, scales, weight_row, depth);
                dst[std::int64_t(token) * rows + first_output + row] = __float2bfloat16_rn(value);
            }
        }
    }
}

inline bool try_launch(const Tensor& x, const Weight& w, int first_row, const Tensor& out,
                       cudaStream_t stream, const Tensor* bias, ProjectionOutput mode) {
    const int tokens = x.ne[1], rows = out.ne[0];
    if (tokens < 128 || tokens > 65535 * token_tile || w.qtype != QType::FP8_E4M3FN_ROW_BF16 ||
        bias || mode != ProjectionOutput::Bf16)
        return false;
    const bool input_projection = w.k == 2048 && (rows == 8192 || rows == 4096);
    const bool output_projection = w.k == 4096 && rows == 2048;
    if (!input_projection && !output_projection) return false;
    const dim3 grid(rows / row_tile, (tokens + token_tile - 1) / token_tile);
    project_prefill<<<grid, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const __nv_bfloat16*>(w.scales),
        w.k, first_row, rows, tokens, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
    return true;
}
} // namespace ninfer::ops::detail::volta::dense_prefill
