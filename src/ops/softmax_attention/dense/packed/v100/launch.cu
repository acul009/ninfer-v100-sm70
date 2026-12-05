#include "ops/softmax_attention/dense/packed/launch.h"
#include "ops/softmax_attention/dense/packed/plan.h"
#include "ops/softmax_attention/dense/plain/launch.h"
#include "ops/softmax_attention/kernels/noncausal/tiles.cuh"
#include "core/device.h"

#include <cuda_bf16.h>
#include <math_constants.h>

namespace ninfer::ops::detail {
namespace {
constexpr int warps = 8;

struct Input {
    const __nv_bfloat16* data;
    std::int64_t stride;

    __device__ const __nv_bfloat16* row(int token, int head, int width) const {
        return data + token * stride + head * width;
    }
};

Input input(const Tensor& tensor) {
    return {static_cast<const __nv_bfloat16*>(tensor.data),
            tensor.nb[2] / std::int64_t(sizeof(__nv_bfloat16))};
}

template <int D>
__global__ void attend(Input q, Input k, Input v, const NoncausalAttentionTile* tiles,
                       int segment_length, __nv_bfloat16* out) {
    int t          = blockIdx.x, begin, end;
    const int head = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (tiles) {
        auto tile = tiles[t];
        if (tile.q0 < 0 || blockIdx.z >= tile.end - tile.q0) return;
        t     = tile.q0 + blockIdx.z;
        begin = tile.begin;
        end   = tile.end;
    } else {
        begin = t / segment_length * segment_length;
        end   = begin + segment_length;
    }
    constexpr int parts = (D + 31) / 32;
    float query[parts]{}, acc[parts]{};
    for (int p = 0; p < parts; ++p) {
        int d = p * 32 + lane;
        if (d < D) query[p] = __bfloat162float(q.row(t, head, D)[d]);
    }
    float maximum = -CUDART_INF_F, mass = 0;
    for (std::int64_t key = std::int64_t(begin) + warp; key < end; key += warps) {
        float score = 0;
        for (int p = 0; p < parts; ++p) {
            int d = p * 32 + lane;
            if (d < D) score = fmaf(query[p], __bfloat162float(k.row(key, head, D)[d]), score);
        }
        for (int step = 16; step; step /= 2) score += __shfl_down_sync(0xffffffffu, score, step);
        score = __shfl_sync(0xffffffffu, score, 0) * (D == 64 ? 0.125f : 0.11785113019775792073f);
        float next = fmaxf(maximum, score);
        float prev = expf(maximum - next), weight = expf(score - next);
        mass = fmaf(prev, mass, weight);
        for (int p = 0; p < parts; ++p) {
            int d = p * 32 + lane;
            if (d < D)
                acc[p] = fmaf(weight, __bfloat162float(v.row(key, head, D)[d]), prev * acc[p]);
        }
        maximum = next;
    }
    __shared__ float maxima[warps], masses[warps], values[warps][D];
    if (!lane) {
        maxima[warp] = maximum;
        masses[warp] = mass;
    }
    for (int p = 0; p < parts; ++p)
        if (p * 32 + lane < D) values[warp][p * 32 + lane] = acc[p];
    __syncthreads();
    if (warp) return;
    maximum = maxima[0];
    for (int w = 1; w < warps; ++w) maximum = fmaxf(maximum, maxima[w]);
    float total[parts]{};
    mass = 0;
    for (int w = 0; w < warps; ++w) {
        float weight = expf(maxima[w] - maximum);
        mass         = fmaf(weight, masses[w], mass);
        for (int p = 0; p < parts; ++p)
            if (p * 32 + lane < D) total[p] = fmaf(weight, values[w][p * 32 + lane], total[p]);
    }
    for (int p = 0; p < parts; ++p)
        if (p * 32 + lane < D)
            out[(std::int64_t(t) * 16 + head) * D + p * 32 + lane] =
                __float2bfloat16_rn(total[p] / mass);
}

void launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* tiles, int query_rows,
            int segment_length, Tensor& out, cudaStream_t stream) {
    const dim3 grid(tiles ? tiles->ne[1] : q.ne[2], 16, query_rows);
    const auto run = [&]<int D>() {
        attend<D><<<grid, warps * 32, 0, stream>>>(
            input(q), input(k), input(v),
            tiles ? static_cast<const NoncausalAttentionTile*>(tiles->data) : nullptr,
            segment_length, static_cast<__nv_bfloat16*>(out.data));
    };
    if (q.ne[0] == 64)
        run.template operator()<64>();
    else
        run.template operator()<72>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_plain_attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                            cudaStream_t s) {
    launch(q, k, v, nullptr, 1, q.ne[2], out, s);
}

void launch_packed_attention_uniform(const Tensor& q, const Tensor& k, const Tensor& v, int length,
                                     Tensor& out, cudaStream_t s) {
    launch(q, k, v, nullptr, 1, length, out, s);
}

void launch_packed_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& cu,
                             Tensor* tiles, Tensor& out, cudaStream_t s) {
    if (!tiles) return launch_plain_attention(q, k, v, out, s);
    int rows     = packed_query_rows(q.ne[0], q.ne[2], cu.ne[0] - 1);
    auto prepare = [&]<int Rows>() {
        packed_attention_prepare_tiles_kernel<Rows><<<1, 256, 0, s>>>(
            static_cast<const int*>(cu.data), cu.ne[0] - 1,
            static_cast<NoncausalAttentionTile*>(tiles->data), tiles->ne[1], q.ne[2]);
    };
    switch (rows) {
    case 16:
        prepare.template operator()<16>();
        break;
    case 32:
        prepare.template operator()<32>();
        break;
    case 64:
        prepare.template operator()<64>();
        break;
    case 128:
        prepare.template operator()<128>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
    launch(q, k, v, tiles, rows, 0, out, s);
}
} // namespace ninfer::ops::detail
