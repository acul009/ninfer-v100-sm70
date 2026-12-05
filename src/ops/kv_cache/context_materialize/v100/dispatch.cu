#include "ops/kv_cache/context_materialize/epilogue.cuh"

#include "ops/linear/v100/q8_dot.cuh"
#include "ops/linear/v100/dot.cuh"

#include <climits>

namespace ninfer::ops::detail {
namespace {
using namespace context_kv;

template <bool Quantized>
__global__ void materialize(const __nv_bfloat16* context, const int* positions, const int* counts,
                            const int* token_to_seq, DeviceLayers layers, int width, int hidden,
                            int min_count, int max_count) {
    const int packed = blockIdx.x;
    const int column = token_to_seq ? packed : context_column(packed, width, max_count);
    const int request = token_to_seq ? token_to_seq[column] : column / width;
    if (!token_to_seq && (counts[request] < min_count || counts[request] > max_count ||
                          column % width >= counts[request])) return;

    const bool value = blockIdx.z >= kLayers;
    const auto layer = layers.layer[blockIdx.z % kLayers];
    const int head = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const auto* input = context + std::int64_t(column) * hidden;
    const auto* codes = value ? layer.value_codes : layer.key_codes;
    const auto* scales = reinterpret_cast<const __half*>(value ? layer.value_scales : layer.key_scales);
    __shared__ float key[kHeadDim];
    for (int d = warp; d < kHeadDim; d += blockDim.x / 32) {
        const int row = head * kHeadDim + d;
        float result;
        if constexpr (Quantized)
            result = volta::q8_g32_dot(input, reinterpret_cast<const std::int8_t*>(codes),
                                       scales, row, hidden);
        else
            result = volta::dot<false>(input, codes, nullptr, row, hidden);
        if (!lane) {
            if (value) store_value(row, column, layer.offsets[request], positions, layer, result);
            else key[d] = result;
        }
    }
    if (!value) {
        __syncthreads();
        if (!warp)
            store_key_head(key, layer, positions, layer.offsets, column, request, head,
                           layers.epsilon, layers.frequencies);
    }
}

template <bool Quantized>
void launch(const Tensor& x, const Tensor& positions, const Tensor& counts, const Tensor* segments,
            const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
            const ContextKVMaterializeProfile& profile, ContextKVMaterializeExecutionEnvelope env,
            const Tensor&, cudaStream_t stream) {
    materialize<Quantized><<<dim3(env.max_count * x.ne[2], profile.kv_heads, 2 * kLayers),
                             256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const int*>(positions.data),
        static_cast<const int*>(counts.data), segments ? static_cast<const int*>(segments->data) : nullptr,
        make_device_layers(layers, profile), x.ne[1], profile.hidden_size, env.min_count, env.max_count);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

ContextKVMaterializeSchedule q8_context_kv_materialize_schedule(int) {
    static constexpr ContextKVMaterializeImplementation route{INT32_MAX, launch<true>, false};
    return {&route, 1};
}

ContextKVMaterializeSchedule bf16_context_kv_materialize_schedule() {
    static constexpr ContextKVMaterializeImplementation route{INT32_MAX, launch<false>, false};
    return {&route, 1};
}

} // namespace ninfer::ops::detail
