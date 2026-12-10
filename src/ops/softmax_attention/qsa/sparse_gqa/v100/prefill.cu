#include "ops/softmax_attention/qsa/sparse_gqa/v100/prefill.h"
#include "ops/softmax_attention/qsa/sparse_gqa/v100/tensor_tile.cuh"

#include <math_constants.h>

namespace ninfer::ops::detail::qsa {
namespace {

constexpr int warps = 4, threads = warps * 32, width = 256, heads = 8, key_tile = 32;
constexpr unsigned full = 0xffffffffu;

struct Shared {
    __align__(16) __half query[heads][width + 8];
    __align__(16) __half keys[key_tile][width + 8];
    float partial[warps][key_tile][heads];
    float weights[heads][key_tile];
    __align__(16) __half probability[2][heads][key_tile + 8];
    float maximum[heads], mass[heads], decay[heads];
    float inverse_probability[heads], inverse_residual[heads];
    int query_exponent[heads], key_exponent[key_tile];
    int query_unsafe, tile_unsafe, pv_unsafe;
};

__device__ float warp_max(float x) {
    for (int d = 16; d; d /= 2) x = fmaxf(x, __shfl_xor_sync(full, x, d));
    return x;
}

__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_xor_sync(full, x, d);
    return x;
}

__device__ float power_of_two(int e) { return __uint_as_float(unsigned(e + 127) << 23); }

__device__ bool bounded_exponent(int e) { return e >= -126 && e <= 126; }

__device__ int staging_exponent(float maximum) {
    // A subnormal positive maximum needs e>=134, which the bounded staging
    // route rejects. Zero is staged exactly without rescaling.
    return maximum == 0.F ? 0 : 134 - int((__float_as_uint(maximum) >> 23) & 255);
}

__device__ float rescale(float value, int exponent) {
    return bounded_exponent(exponent) ? value * power_of_two(exponent)
                                      : scalbnf(value, exponent);
}

template <class Element>
__device__ const Element* selected_row(SparseGqaArguments a, SparseGqaWork work,
                                       std::int64_t q, int kv, int i, SparseGqaPage plane) {
    const int block = i / 4 < work.count ? a.ids[q * 512 + i / 4] : work.complete;
    const auto page = a.tables[std::int64_t(a.table_row(q)) * a.table_stride + block / 16];
    return reinterpret_cast<const Element*>(plane.data + page + kv * plane.head +
                                            (4 * (block % 16) + i % 4) * plane.row);
}

// The inverse check uses the original BF16 value. Checking only the scaled float
// would miss a very small value lost during a downward power-of-two shift.
__device__ void stage_row(const __nv_bfloat16* source, __half* target, int lane,
                           int& exponent, int* unsafe) {
    float values[8], maximum = 0.F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        values[j] = source ? __bfloat162float(source[lane + 32 * j]) : 0.F;
        maximum   = fmaxf(maximum, fabsf(values[j]));
    }
    maximum     = warp_max(maximum);
    const int e = staging_exponent(maximum);
    const bool bounded = bounded_exponent(e);
    const float scale = bounded ? power_of_two(e) : 0.F;
    const float inverse = bounded ? power_of_two(-e) : 0.F;
    if (!lane) exponent = bounded ? e : 0;
    bool lost = !bounded;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const auto half = __float2half_rn(values[j] * scale);
        lost |= __half2float(half) * inverse != values[j];
        target[lane + 32 * j] = half;
    }
    if (__any_sync(full, lost) && !lane) atomicExch(unsafe, 1);
}

__device__ bool normal_or_zero(__half x, float source) {
    if (source == 0.F) return __half2float(x) == 0.F;
    const unsigned exponent = __half_as_ushort(x) & 0x7c00u;
    return exponent != 0 && exponent != 0x7c00u;
}

__device__ void stage_probability(Shared& s, int h, int lane) {
    const float p = s.weights[h][lane];
    const int ep = staging_exponent(warp_max(p));
    const bool bounded_p = bounded_exponent(ep);
    const float scale = bounded_p ? power_of_two(ep) : 0.F;
    const float scaled = p * scale;
    const auto high = __float2half_rn(scaled);
    const float residual = scaled - __half2float(high);
    const int er = staging_exponent(warp_max(fabsf(residual)));
    const bool bounded_r = bounded_exponent(er);
    const float scaled_residual = residual * (bounded_r ? power_of_two(er) : 0.F);
    const auto low = __float2half_rn(scaled_residual);
    const bool unsafe = !bounded_p || !bounded_r || !normal_or_zero(high, scaled) ||
                        !normal_or_zero(low, scaled_residual) ||
                        (p != 0.F && scaled == 0.F) ||
                        (residual != 0.F && scaled_residual == 0.F);
    s.probability[0][h][lane] = high;
    s.probability[1][h][lane] = low;
    if (!lane) {
        s.inverse_probability[h] = bounded_p ? power_of_two(-ep) : 0.F;
        s.inverse_residual[h] = bounded_r ? power_of_two(-er) : 0.F;
    }
    if (__any_sync(full, unsafe) && !lane) atomicExch(&s.pv_unsafe, 1);
}

__device__ unsigned pair(__half lo, __half hi) {
    return unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
}

__device__ uint4 value_fragment(const Shared& s, int d, int k) {
    // The QK key tile is dead here and has been overwritten by selected FP16 V.
    return make_uint4(pair(s.keys[k][d], s.keys[k + 1][d]),
                       pair(s.keys[k + 2][d], s.keys[k + 3][d]),
                       pair(s.keys[k + 4][d], s.keys[k + 5][d]),
                       pair(s.keys[k + 6][d], s.keys[k + 7][d]));
}

__device__ void simt_scores(SparseGqaArguments a, SparseGqaWork work, std::int64_t q,
                             int kv, int begin, int count, Shared& s) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int h = warp; h < heads; h += warps) {
        const auto* query = a.query + (q * 16 + kv * heads + h) * width;
        float values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) values[j] = __bfloat162float(query[lane + 32 * j]);
        for (int i = 0; i < count; ++i) {
            const auto* key = selected_row<__nv_bfloat16>(a, work, q, kv, begin + i, a.key);
            float dot = 0.F;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dot = fmaf(values[j], __bfloat162float(key[lane + 32 * j]), dot);
            for (int d = 16; d; d /= 2) dot += __shfl_down_sync(full, dot, d);
            if (!lane) s.partial[0][i][h] = dot / 16.F;
        }
    }
}

__global__ __launch_bounds__(threads) void prefill(SparseGqaArguments a) {
    const auto q = a.begin + blockIdx.x;
    const int kv = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto work = a.work(q);
    if (!work.size) {
        for (int h = 0; h < heads; ++h)
            for (int d = threadIdx.x; d < width; d += threads)
                a.out[(q * 16 + kv * heads + h) * width + d] = __float2bfloat16_rn(0.F);
        return;
    }

    __shared__ Shared s;
    if (threadIdx.x == 0) s.query_unsafe = 0;
    __syncthreads();
    for (int h = warp; h < heads; h += warps) {
        stage_row(a.query + (q * 16 + kv * heads + h) * width, s.query[h], lane,
                  s.query_exponent[h], &s.query_unsafe);
        if (!lane) {
            s.maximum[h] = -CUDART_INF_F;
            s.mass[h]    = 0.F;
        }
    }
    __syncthreads();
    float numerator[2][8]{};
    for (int begin = 0; begin < work.size; begin += key_tile) {
        const int count = min(key_tile, work.size - begin);
        if (threadIdx.x == 0) {
            s.tile_unsafe = s.query_unsafe;
            s.pv_unsafe = 0;
        }
        // Also retires every consumer of the previous tile's weights.
        __syncthreads();
        for (int i = warp; i < key_tile; i += warps) {
            const auto* key = i < count
                                  ? selected_row<__nv_bfloat16>(a, work, q, kv, begin + i, a.key)
                                  : nullptr;
            stage_row(key, s.keys[i], lane, s.key_exponent[i], &s.tile_unsafe);
        }
        __syncthreads();
        const bool tensor_safe = s.tile_unsafe == 0;
        if (tensor_safe) {
            float partial[8]{};
#pragma unroll
            for (int k = 0; k < width / warps; k += 8) {
                const int d = warp * (width / warps) + k;
                const auto keys = *reinterpret_cast<const uint4*>(s.keys[lane] + d);
                const auto query =
                    *reinterpret_cast<const uint4*>(s.query[volta::input_head(lane)] + d);
                volta::key_head_mma(partial, keys, query);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s.partial[warp][volta::output_key(lane, j)][volta::output_head(lane, j)] =
                    partial[j];
        }
        __syncthreads();
        if (tensor_safe) {
            for (int h = warp; h < heads; h += warps) {
                if (lane >= count) continue;
                float dot = s.partial[0][lane][h];
                for (int w = 1; w < warps; ++w) dot += s.partial[w][lane][h];
                const float score =
                    rescale(dot, -s.query_exponent[h] - s.key_exponent[lane] - 4);
                s.partial[0][lane][h] = score;
                if (!isfinite(score)) atomicExch(&s.tile_unsafe, 1);
            }
        }
        __syncthreads();
        if (s.tile_unsafe) simt_scores(a, work, q, kv, begin, count, s);
        __syncthreads();
        for (int h = warp; h < heads; h += warps) {
            float score = -CUDART_INF_F;
            if (lane < count) score = s.partial[0][lane][h];
            const float maximum = fmaxf(s.maximum[h], warp_max(score));
            const float decay = s.mass[h] == 0.F ? 0.F : expf(s.maximum[h] - maximum);
            const float weight = lane < count ? expf(score - maximum) : 0.F;
            const float mass = warp_sum(weight);
            s.weights[h][lane] = weight;
            if (!lane) {
                s.maximum[h] = maximum;
                s.mass[h]    = fmaf(decay, s.mass[h], mass);
                s.decay[h]   = decay;
            }
        }
        __syncthreads();
        for (int h = warp; h < heads; h += warps) stage_probability(s, h, lane);
        // QK no longer borrows the key staging. Reuse it for V without a global
        // decoded cache or another scratch allocation.
        for (int i = warp; i < key_tile; i += warps) {
            const auto* value = i < count
                                    ? selected_row<__half>(a, work, q, kv, begin + i, a.value)
                                    : nullptr;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s.keys[i][lane + 32 * j] = value ? value[lane + 32 * j]
                                                : __float2half_rn(0.F);
        }
        __syncthreads();
        if (s.pv_unsafe) {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + f * 32 + volta::output_key(lane, j);
                    const int h = volta::output_head(lane, j);
                    float tile = 0.F;
                    for (int i = 0; i < count; ++i)
                        tile = fmaf(s.weights[h][i], __half2float(s.keys[i][d]), tile);
                    numerator[f][j] = fmaf(s.decay[h], numerator[f][j], tile);
                }
            }
        } else {
            float high[2][8]{}, low[2][8]{};
#pragma unroll
            for (int k = 0; k < key_tile; k += 8) {
                const int h = volta::input_head(lane);
                const auto ph = *reinterpret_cast<const uint4*>(s.probability[0][h] + k);
                const auto pl = *reinterpret_cast<const uint4*>(s.probability[1][h] + k);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const auto value = value_fragment(s, warp * 64 + f * 32 + lane, k);
                    volta::key_head_mma(high[f], value, ph);
                    volta::key_head_mma(low[f], value, pl);
                }
            }
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int h = volta::output_head(lane, j);
                    const float tile =
                        fmaf(low[f][j], s.inverse_residual[h], high[f][j]) *
                        s.inverse_probability[h];
                    numerator[f][j] = fmaf(s.decay[h], numerator[f][j], tile);
                }
        }
        // Every warp must finish consuming the PV decision before the next tile
        // resets its shared fallback flag and reuses the staging storage.
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = warp * 64 + f * 32 + volta::output_key(lane, j);
            const int h = volta::output_head(lane, j);
            const auto index = (q * 16 + kv * heads + h) * width + d;
            const float value = numerator[f][j] / s.mass[h];
            const float gate  = __bfloat162float(a.gate[index]);
            a.out[index] = __float2bfloat16_rn(value / (1.F + expf(-gate)));
        }
    }
}

} // namespace

void launch_sparse_gqa_prefill(SparseGqaArguments arguments, int queries,
                               CudaExecutionView execution) {
    prefill<<<dim3(queries, 2), threads, 0, execution.stream()>>>(arguments);
}

} // namespace ninfer::ops::detail::qsa
