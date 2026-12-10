#pragma once

#include "ops/gated_residual/mix/v100/kernel.cuh"
#include "ops/common/numeric/fp32_fp16x3.cuh"
#include <mma.h>
#include <algorithm>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {
using volta::Bf16;
using volta::RowScaled;
constexpr int Width = 2048, Streams = 4, Rank = 256, Flat = Width * Streams;
constexpr int MinTokens = 128, Window = 512, Splits = 8;
constexpr int Threads = 128, TokenTile = 16, WeightTile = 64, Chunk = 64, Stride = Chunk + 8;
constexpr int Unsafe = 1000;
static_assert(Flat % (Splits * Chunk) == 0 && Rank % Chunk == 0);
static_assert(3 * Rank <= Flat);

inline bool selected(int rank, int tokens) { return rank == Rank && tokens >= MinTokens; }

struct Layout {
    LayoutRegion packed, exponents, partials, u;
    std::size_t bytes;
};

inline Layout layout(int extent) {
    const std::size_t n = std::min(extent, Window);
    LayoutBuilder b;
    auto packed = b.add(n * Flat * sizeof(__half), 256, "HC scaled activations");
    auto exponents = b.add(n * sizeof(int), 256, "HC activation exponents");
    auto partials = b.add(n * Rank * Splits * sizeof(float), 256, "HC down partials");
    auto u = b.add(n * Rank * sizeof(float), 256, "HC SiLU");
    return {packed, exponents, partials, u, b.finish()};
}

__device__ __forceinline__ float power2(int e) {
    return __uint_as_float(static_cast<unsigned>(e + 127) << 23);
}

template <int K, class Input>
__global__ void pack(const Input* input, __half* packed, int* exponents) {
    const int t = blockIdx.x;
    input += t * K;
    packed += t * K;
    float largest = 0.f;
    for (int k = threadIdx.x; k < K; k += Threads)
        largest = fmaxf(largest, fabsf(float(input[k])));
    largest = common::warp_max(largest);
    __shared__ float maxima[Threads / 32];
    __shared__ int exponent;
    if (threadIdx.x % 32 == 0) maxima[threadIdx.x / 32] = largest;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (auto v : maxima) m = fmaxf(m, v);
        exponent = !isfinite(m) ? Unsafe : (m > 0.f ? ilogbf(m) - 14 : 0);
        if (exponent < -126 || exponent > 126) exponent = Unsafe;
    }
    __syncthreads();
    const float to_half = exponent == Unsafe ? 1.f : power2(-exponent);
    const float from_half = exponent == Unsafe ? 1.f : power2(exponent);
    bool safe = exponent != Unsafe;
    for (int k = threadIdx.x; k < K; k += Threads) {
        const float value = float(input[k]);
        if constexpr (std::is_same_v<Input, float>) {
            const auto v = common::pack_fp32_fp16x3(value, to_half, from_half);
            packed[k] = v.high;
            packed[gridDim.x * K + k] = v.middle;
            packed[2 * gridDim.x * K + k] = v.low;
            safe = safe && v.exact;
        } else {
            const __half h = __float2half_rn(__fmul_rn(value, to_half));
            const float stored = __half2float(h);
            const bool ok = isfinite(stored) && (value == 0.f || fabsf(stored) >= 0x1p-14f) &&
                            __fmul_rn(stored, from_half) == value;
            packed[k] = ok ? h : __float2half_rn(0.f);
            safe = safe && ok;
        }
    }
    const int all_safe = __syncthreads_and(safe);
    if (threadIdx.x == 0) exponents[t] = all_safe ? exponent : Unsafe;
}

__device__ __forceinline__ float scaled_dot(float dot, float row_scale, int exponent) {
    // Avoid overflow in dot * 2^exponent before the represented row multiplier.
    int weight_exponent;
    const float mantissa = frexpf(row_scale, &weight_exponent);
    return scalbnf(dot * mantissa, exponent + weight_exponent);
}

// A rare token with values spanning a range too wide for normal half.
// Products remain wide through application of the represented row multiplier.
template <int K, class Input>
__device__ float original_dot(const Input* input, RowScaled w, int row, double multiplier) {
    double sum = 0.;
    for (int k = threadIdx.x % 32; k < K; k += 32)
        sum += double(float(input[k])) * double(w.value(row * K + k));
    return float(common::warp_reduce_sum(sum) * (double(w.scale(row)) * multiplier));
}

template <bool Up>
__global__ void contract(RowScaled weights, const __half* packed, int tokens,
                         const int* exponents, const Bf16* original, const float* u,
                         float* partials, Bf16* out) {
    namespace wm = nvcuda::wmma;
    constexpr int K = Up ? Rank : Flat;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int t0 = blockIdx.x * TokenTile;
    const int n0 = blockIdx.y * (Up ? 16 : WeightTile);
    const int first = Up ? 0 : blockIdx.z * (Flat / Splits);
    const int end = first + (Up ? K : Flat / Splits);
    __shared__ __align__(32) __half a[TokenTile][Stride];
    __shared__ __align__(32) __half middle[Up ? TokenTile : 1][Stride];
    __shared__ __align__(32) __half low[Up ? TokenTile : 1][Stride];
    __shared__ __align__(32) __half b[WeightTile][Stride];
    __shared__ __align__(32) float result[4][TokenTile][16];
    wm::fragment<wm::accumulator, 16, 16, 16, float> sums, mid_sums, low_sums;
    wm::fill_fragment(sums, 0.f);
    if constexpr (Up) {
        wm::fill_fragment(mid_sums, 0.f);
        wm::fill_fragment(low_sums, 0.f);
    }
    for (int k0 = first; k0 < end; k0 += Chunk) {
        for (int i = threadIdx.x; i < TokenTile * Chunk; i += Threads) {
            const int t = t0 + i / Chunk;
            a[i / Chunk][i % Chunk] = t < tokens ? packed[t * K + k0 + i % Chunk]
                                                 : __float2half_rn(0.f);
            if constexpr (Up) {
                middle[i / Chunk][i % Chunk] = t < tokens ? packed[(tokens + t) * K + k0 + i % Chunk]
                                                          : __float2half_rn(0.f);
                low[i / Chunk][i % Chunk] = t < tokens ? packed[(2 * tokens + t) * K + k0 + i % Chunk]
                                                       : __float2half_rn(0.f);
            }
        }
        for (int i = threadIdx.x; i < WeightTile * Chunk; i += Threads) {
            const int n = i / Chunk;
            const int row = Up ? (n / 16 * Width + n0 + n % 16) : n0 + n;
            b[n][i % Chunk] = __float2half_rn(weights.value(row * K + k0 + i % Chunk));
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < Chunk; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
            wm::load_matrix_sync(fa, &a[0][kk], Stride);
            wm::load_matrix_sync(fb, &b[warp * 16][kk], Stride);
            wm::mma_sync(sums, fa, fb, sums);
            if constexpr (Up) {
                wm::load_matrix_sync(fa, &middle[0][kk], Stride);
                wm::mma_sync(mid_sums, fa, fb, mid_sums);
                wm::load_matrix_sync(fa, &low[0][kk], Stride);
                wm::mma_sync(low_sums, fa, fb, low_sums);
            }
        }
        __syncthreads();
    }
    if constexpr (Up)
        for (int i = 0; i < sums.num_elements; ++i)
            sums.x[i] = common::combine_fp16x3(sums.x[i], mid_sums.x[i], low_sums.x[i]);
    wm::store_matrix_sync(&result[warp][0][0], sums, 16, wm::mem_row_major);
    __syncthreads();
    if constexpr (!Up) {
        for (int i = lane; i < TokenTile * 16; i += 32) {
            const int t = t0 + i / 16, row = n0 + warp * 16 + i % 16;
            if (t < tokens)
                partials[(int(blockIdx.z) * tokens + t) * Rank + row] = result[warp][i / 16][i % 16];
        }
    } else {
        for (int i = threadIdx.x; i < TokenTile * 16; i += Threads) {
            const int t = t0 + i / 16, feature = n0 + i % 16;
            if (t >= tokens || exponents[t] == Unsafe) continue;
            float collapsed = 0.f;
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                const int row = s * Width + feature;
                const float g = scaled_dot(result[s][i / 16][i % 16], weights.scale(row), exponents[t]);
                collapsed += common::sigmoid(g) * (.25f * float(original[t * Flat + row]));
            }
            out[t * Width + feature] = collapsed;
        }
        const int probe = t0 + int(threadIdx.x);
        if (__syncthreads_or(threadIdx.x < TokenTile && probe < tokens && exponents[probe] == Unsafe)) {
            for (int t = t0; t < t0 + TokenTile && t < tokens; ++t) {
                if (exponents[t] != Unsafe) continue;
                for (int f = warp; f < 16; f += Threads / 32) {
                    const int feature = n0 + f;
                    float collapse = 0.f;
                    for (int s = 0; s < Streams; ++s) {
                        const int row = s * Width + feature;
                        const float g = original_dot<Rank>(u + t * Rank, weights, row, 1.);
                        if (lane == 0) collapse += common::sigmoid(g) * (.25f * float(original[t * Flat + row]));
                    }
                    if (lane == 0) out[t * Width + feature] = collapse;
                }
            }
        }
    }
}

__global__ void finish_down(RowScaled weights, const Bf16* z, int tokens, const float* partials,
                            const int* exponents, float* u) {
    const int t = blockIdx.x;
    if (exponents[t] == Unsafe) {
        for (int r = threadIdx.x / 32; r < Rank; r += Threads / 32) {
            const float a = original_dot<Flat>(z + t * Flat, weights, r, .25);
            if (threadIdx.x % 32 == 0) u[t * Rank + r] = common::silu(a);
        }
        return;
    }
    for (int r = threadIdx.x; r < Rank; r += Threads) {
        float sum = 0.f;
        for (int p = 0; p < Splits; ++p) sum += partials[(p * tokens + t) * Rank + r];
        const float a = scaled_dot(sum, weights.scale(r), exponents[t] - 2);
        u[t * Rank + r] = common::silu(a);
    }
}

__global__ void injection(volta::Dense w, const Bf16* z, float* j) {
    __shared__ float sums[8];
    const int t = blockIdx.x, s = blockIdx.y;
    volta::write_injection(w, s, Flat, z + t * Flat, sums, j + t * Streams + s);
}

inline void launch(RowScaled down, RowScaled up, volta::Dense inj, const Bf16* z, int tokens,
                   Workspace workspace, Bf16* output, float* j, cudaStream_t stream) {
    const auto l = layout(tokens);
    const auto backing = workspace.reserve(l.bytes);
    auto* packed = static_cast<__half*>(l.packed.bind(backing).data);
    auto* exp = static_cast<int*>(l.exponents.bind(backing).data);
    auto* parts = static_cast<float*>(l.partials.bind(backing).data);
    auto* u = static_cast<float*>(l.u.bind(backing).data);
    for (std::int64_t start = 0; start < tokens; start += Window) {
        const int n = std::min(Window, int(tokens - start));
        const auto* slice = z + start * Flat;
        auto* out = output + start * Width;
        if (j) {
            injection<<<dim3(n, Streams), 256, 0, stream>>>(inj, slice, j + start * Streams);
            CUDA_CHECK(cudaGetLastError());
        }
        pack<Flat><<<n, Threads, 0, stream>>>(slice, packed, exp);
        CUDA_CHECK(cudaGetLastError());
        const int blocks = (n + TokenTile - 1) / TokenTile;
        contract<false><<<dim3(blocks, Rank / WeightTile, Splits), Threads, 0, stream>>>(
            down, packed, n, exp, slice, nullptr, parts, nullptr);
        CUDA_CHECK(cudaGetLastError());
        finish_down<<<n, Threads, 0, stream>>>(down, slice, n, parts, exp, u);
        CUDA_CHECK(cudaGetLastError());
        pack<Rank><<<n, Threads, 0, stream>>>(u, packed, exp);
        CUDA_CHECK(cudaGetLastError());
        contract<true><<<dim3(blocks, Width / 16), Threads, 0, stream>>>(
            up, packed, n, exp, slice, u, nullptr, out);
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
