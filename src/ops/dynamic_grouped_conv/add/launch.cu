#include "ops/common/host/launch.h"
#include "ops/dynamic_grouped_conv/add/launch.h"
#include "ops/dynamic_grouped_conv/add/finish.cuh"
#include "core/platform.h"
#include "core/device.h"
#if NINFER_TARGET_V100
#include "ops/linear/v100/q8_dot.cuh"
#else
#include "ops/linear/kernels/q8/q8_schedule.cuh"
#include "ops/linear/kernels/q8/q8_launch.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/q8/q8_sliced_k_launch.cuh"
#endif
#include <cuda_bf16.h>
#include <array>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail::dynamic_grouped_conv::add {
namespace {

#if NINFER_TARGET_V100
__global__ void project_simt(const __nv_bfloat16* input, const std::int8_t* codes,
                             const __half* scales, int rows, int columns, __nv_bfloat16* out) {
    const int row = blockIdx.y * 8 + threadIdx.x / 32;
    const auto token = std::int64_t(blockIdx.x);
    const float value = volta::q8_g32_dot(input + token * columns, codes, scales, row, columns);
    if (threadIdx.x % 32 == 0) out[token * rows + row] = __float2bfloat16_rn(value);
}
#else
template <int InputRows, int TileColumns>
constexpr auto select_tiled_schedule() {
    constexpr int Warps =
        InputRows <= 4096 ? (TileColumns <= 40 ? 8 : 4) : (TileColumns <= 32 ? 8 : 4);
    constexpr Cache Activation =
        InputRows <= 4096 && ((TileColumns > 24 && TileColumns <= 40) || TileColumns > 48)
            ? Cache::cg
            : Cache::ca;
    using Schedule = Q8A16SlicedKMmaSchedule<TileColumns, Warps, 1, Warps == 8 ? 2 : 3,
                                             Q8ScaleAccess::Shared, Activation>;
    return Schedule{};
}

template <int InputRows, int TileColumns>
void tiled_projection(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = decltype(select_tiled_schedule<InputRows, TileColumns>());
    LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    launch_q8_a16_sliced_k_mma<
        typename Schedule::template with_problem<InputRows, TileColumns, false>>(
        q8_linear_operands(x, weight), output, LinearIdentityEpilogue{}, stream);
    CUDA_CHECK(cudaGetLastError());
}

// Live columns stay dynamic; only the eight-column MMA accumulator layout is specialized.
template <int C, std::size_t... I>
constexpr auto make_launchers(std::index_sequence<I...>) {
    return std::array<Q8Launch, sizeof...(I)>{
        &tiled_projection<C, 8 * (1 + static_cast<int>(I))>...};
}

constexpr auto k2048  = make_launchers<2048>(std::make_index_sequence<11>{});
constexpr auto k4096  = make_launchers<4096>(std::make_index_sequence<11>{});
constexpr auto k6144  = make_launchers<6144>(std::make_index_sequence<11>{});
constexpr auto k17408 = make_launchers<17408>(std::make_index_sequence<11>{});

Q8Launch select_tiled_projection(int input_rows, int tile_index) {
    switch (input_rows) {
    case 2048:
        return k2048[tile_index];
    case 4096:
        return k4096[tile_index];
    case 6144:
        return k6144[tile_index];
    case 17408:
        return k17408[tile_index];
    }
    throw std::logic_error("linear dynamic grouped conv add: missing tiled projection");
}

#endif

template <int Hidden>
__global__ void finish_kernel(const __nv_bfloat16* projected, const __nv_bfloat16* base,
                              const __nv_bfloat16* delta, __nv_bfloat16* residual, int width,
                              int column_offset) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x, col = column_offset + blockIdx.y;
    if (row >= Hidden) return;
    const auto index = std::int64_t(col) * Hidden + row;
    finish_value<Hidden>(row, col, width, __bfloat162float(projected[index]),
                         col % width ? __bfloat162float(projected[index - Hidden]) : 0.0f, base,
                         delta, residual);
}

template <int Hidden>
void launch_finish(const Tensor& projected, const Tensor& base, const Tensor& delta,
                   Tensor& residual, int width, int tokens, cudaStream_t stream) {
    common::for_each_token_slice(tokens, 1, [&](int offset, int count) {
        const dim3 grid((Hidden + 255) / 256, count);
        finish_kernel<Hidden>
            <<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(projected.data),
                                       static_cast<const __nv_bfloat16*>(base.data),
                                       static_cast<const __nv_bfloat16*>(delta.data),
                                       static_cast<__nv_bfloat16*>(residual.data), width, offset);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch(Plan plan, const Tensor& x, const Weight& weight, const Tensor& base,
            const Tensor& delta, Tensor& residual, Tensor& projected, cudaStream_t stream) {
    const int tokens  = x.ne[1] * x.ne[2];
    const int hidden  = residual.ne[0];
#if NINFER_TARGET_V100
    project_simt<<<dim3(tokens, hidden / 8), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::int8_t*>(weight.qdata),
        static_cast<const __half*>(weight.scales), hidden, weight.k,
        static_cast<__nv_bfloat16*>(projected.data));
    CUDA_CHECK(cudaGetLastError());
#else
    const Tensor flat = x.view({x.ne[0], tokens});
    Tensor result     = projected.view({hidden, tokens});
    if (plan.projection == Projection::TiledMma)
        select_tiled_projection(x.ne[0], plan.tile_index)(flat, weight, result, stream);
    else
        launch_q8_a16_mma_r64x32_t64_k128_a1(flat, weight, result, stream);
#endif
    if (hidden == 2048)
        launch_finish<2048>(projected, base, delta, residual, x.ne[1], tokens, stream);
    else
        launch_finish<5120>(projected, base, delta, residual, x.ne[1], tokens, stream);
}
#if NINFER_TARGET_SPARK
void launch_h2048_finish(const Tensor& projected, const Tensor& base, const Tensor& delta,
                         Tensor& residual, cudaStream_t stream) {
    launch_finish<2048>(projected, base, delta, residual, projected.ne[1],
                        projected.ne[1] * projected.ne[2], stream);
}
#endif
} // namespace ninfer::ops::detail::dynamic_grouped_conv::add
