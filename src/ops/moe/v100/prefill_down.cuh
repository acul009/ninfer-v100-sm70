#pragma once

// Precomputed down projections remain FP32 before coefficients
// and the existing final output cast. Included in the same private MoE TU.
struct DownProjection {
    const float* values = nullptr;
    const int* safe = nullptr;
    int slots = 0;
};

__device__ __forceinline__ int down_plane(int token, int slot, int slots) {
    return token * slots + (slots > 1 ? slot : 0);
}

__global__ void prepare_prefill_down(const float* hidden, ExpertMatrixDeviceView bank,
                                    Assignments a, kernel::TokenValidity valid, int planes,
                                    int* exponents, int* safe, __half* high,
                                    __half* middle, __half* low) {
    const int plane = blockIdx.x, token = plane / planes;
    const int slot = planes > 1 ? plane % planes : a.routed_slots;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (!valid.contains(token)) {
        if (threadIdx.x == 0) { exponents[plane] = 0; safe[plane] = 0; }
        return;
    }
    if (slot < a.routed_slots) {
        const int expert = a.ids[token * K + slot];
        if (!kernel::expert_in_subset(a.subset, a.mask, expert) ||
            !fp4::resolve<true>(bank, expert).codes) {
            if (threadIdx.x == 0) { exponents[plane] = 0; safe[plane] = 0; }
            return;
        }
    }
    // Excluded/absent slots above may have no initialized hidden payload.
    const float* row = hidden + (token * a.slots() + slot) * I;
    float largest = 0.F;
    bool finite = true;
    for (int k = threadIdx.x; k < I; k += warps * 32) {
        const float value = row[k];
        finite = finite && isfinite(value);
        largest = fmaxf(largest, fabsf(value));
    }
    for (int d = 16; d; d /= 2)
        largest = fmaxf(largest, __shfl_down_sync(full, largest, d));
    __shared__ float maxima[warps];
    __shared__ int exponent;
    if (lane == 0) maxima[warp] = largest;
    if (!__syncthreads_and(finite)) {
        if (threadIdx.x == 0) { exponents[plane] = 0; safe[plane] = 0; }
        return;
    }
    if (threadIdx.x == 0) {
        largest = 0.F;
        for (int w = 0; w < warps; ++w) largest = fmaxf(largest, maxima[w]);
        exponent = largest == 0.F ? 0 : ilogbf(largest) - 14;
        exponents[plane] = exponent;
    }
    __syncthreads();
    if (exponent < -126 || exponent > 126) {
        if (threadIdx.x == 0) safe[plane] = 0;
        return;
    }
    const float to_half = prefill_power_of_two(-exponent);
    const float from_half = prefill_power_of_two(exponent);
    bool represented = true;
    for (int k = threadIdx.x; k < I; k += warps * 32) {
        const float original = row[k];
        const auto packed = common::pack_fp32_fp16x3(original, to_half, from_half);
        // The shared codec verifies exact original reconstruction and the last
        // residual bit. Unrepresentable rows keep the original FP32 SIMT path.
        represented = represented && packed.exact;
        high[plane * I + k] = packed.high;
        middle[plane * I + k] = packed.middle;
        low[plane * I + k] = packed.low;
    }
    const int all_represented = __syncthreads_and(represented);
    if (threadIdx.x == 0) safe[plane] = all_represented;
}

template <bool Shared>
__global__ void prefill_down_kernel(ExpertMatrixDeviceView bank, Matrix shared, Assignments a,
                                   const __half* high, const __half* middle, const __half* low,
                                   const int* exponents, const int* safe, int planes,
                                   const int* counts, const int* offsets,
                                   const int* assignments, const int* jobs,
                                   int n, float* projected) {
    constexpr int columns = 64;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int first = blockIdx.x * columns;
    __shared__ int tokens[prefill_rows], slots[prefill_rows];
    __shared__ int rows, expert;
    if (threadIdx.x == 0) {
        if constexpr (Shared) {
            rows = min(prefill_rows, n - int(blockIdx.y) * prefill_rows);
            for (int item = 0; item < rows; ++item) {
                tokens[item] = blockIdx.y * prefill_rows + item;
                slots[item] = a.routed_slots;
            }
        } else if (blockIdx.y >= jobs[E]) {
            rows = 0;
        } else {
            int lo = 0, hi = E;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) / 2;
                if (jobs[mid] <= int(blockIdx.y)) lo = mid;
                else hi = mid;
            }
            expert = lo;
            const int begin = (int(blockIdx.y) - jobs[lo]) * prefill_rows;
            rows = min(prefill_rows, counts[lo] - begin);
            for (int item = 0; item < rows; ++item) {
                const int assignment = assignments[offsets[lo] + begin + item];
                tokens[item] = assignment / K;
                slots[item] = assignment % K;
            }
        }
    }
    __syncthreads();
    if (!rows) return;
    const bool live = threadIdx.x < rows &&
        safe[down_plane(tokens[threadIdx.x], slots[threadIdx.x], planes)];
    if (!__syncthreads_or(live)) return;
    Matrix m = shared;
    if constexpr (!Shared) {
        m = {};
        m.packed = fp4::resolve<true>(bank, expert);
        if (!m.packed.codes) return; // Preparation made all of these slots unsafe.
    }
    __shared__ __align__(32) __half high_tile[prefill_rows][prefill_stride];
    __shared__ __align__(32) __half middle_tile[prefill_rows][prefill_stride];
    __shared__ __align__(32) __half low_tile[prefill_rows][prefill_stride];
    __shared__ __align__(32) __half weight_tile[warps][16][prefill_stride];
    __shared__ __align__(32) float result[warps][prefill_rows][16];
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                          nvcuda::wmma::row_major> hi_input, mid_input, lo_input;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                          nvcuda::wmma::col_major> weight;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> hi_acc, mid_acc, lo_acc;
    nvcuda::wmma::fill_fragment(hi_acc, 0.F);
    nvcuda::wmma::fill_fragment(mid_acc, 0.F);
    nvcuda::wmma::fill_fragment(lo_acc, 0.F);
    const int weight_first = first + warp * 16;
    for (int k0 = 0; k0 < I; k0 += prefill_k) {
        for (int cell = threadIdx.x; cell < prefill_rows * prefill_k; cell += warps * 32) {
            const int item = cell / prefill_k, column = cell % prefill_k;
            const int plane = item < rows ? down_plane(tokens[item], slots[item], planes) : -1;
            const bool active = plane >= 0 && safe[plane];
            high_tile[item][column] = active ? high[plane * I + k0 + column] : __float2half_rn(0.F);
            middle_tile[item][column] = active
                ? middle[plane * I + k0 + column] : __float2half_rn(0.F);
            low_tile[item][column] = active ? low[plane * I + k0 + column] : __float2half_rn(0.F);
        }
        if constexpr (!Shared) {
            static_assert(!Shared && prefill_k == 16 && prefill_stride % 8 == 0);
            const int row = lane / 2, column = (lane % 2) * 8;
            prefill_nvfp4_word<I>(m.packed.codes, m.packed.scales,
                                    weight_first + row, k0 + column,
                                    &weight_tile[warp][row][column]);
        } else {
            for (int cell = lane; cell < 16 * prefill_k; cell += 32)
                weight_tile[warp][cell / prefill_k][cell % prefill_k] =
                    prefill_weight<I>(m, weight_first + cell / prefill_k, k0 + cell % prefill_k);
        }
        __syncthreads();
        nvcuda::wmma::load_matrix_sync(hi_input, &high_tile[0][0], prefill_stride);
        nvcuda::wmma::load_matrix_sync(mid_input, &middle_tile[0][0], prefill_stride);
        nvcuda::wmma::load_matrix_sync(lo_input, &low_tile[0][0], prefill_stride);
        nvcuda::wmma::load_matrix_sync(weight, &weight_tile[warp][0][0], prefill_stride);
        nvcuda::wmma::mma_sync(hi_acc, hi_input, weight, hi_acc);
        nvcuda::wmma::mma_sync(mid_acc, mid_input, weight, mid_acc);
        nvcuda::wmma::mma_sync(lo_acc, lo_input, weight, lo_acc);
        __syncthreads();
    }
#pragma unroll
    for (int element = 0; element < hi_acc.num_elements; ++element)
        hi_acc.x[element] = common::combine_fp16x3(
            hi_acc.x[element], mid_acc.x[element], lo_acc.x[element]);
    nvcuda::wmma::store_matrix_sync(&result[warp][0][0], hi_acc, 16,
                                   nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int cell = threadIdx.x; cell < rows * columns; cell += warps * 32) {
        const int item = cell / columns, column = cell % columns;
        const int plane = down_plane(tokens[item], slots[item], planes);
        if (!safe[plane]) continue;
        const int row = first + column;
        projected[plane * H + row] = prefill_rescale(
            m, result[column / 16][item][column % 16], row, exponents[plane]);
    }
}

void launch_prefill_down(const CudaSwiGLUExperts& weights, Matrix shared, Assignments a,
                         kernel::TokenValidity valid, const PrefillStorage& storage,
                         int n, const float* hidden, CudaExecutionView exec) {
    auto* high = static_cast<__half*>(storage.down_high.data);
    auto* middle = static_cast<__half*>(storage.down_middle.data);
    auto* low = static_cast<__half*>(storage.down_low.data);
    auto* exponents = static_cast<int*>(storage.down_exponents.data);
    auto* safe = static_cast<int*>(storage.down_safe.data);
    auto* output = static_cast<float*>(storage.down_projection.data);
    prepare_prefill_down<<<n * storage.down_slots, warps * 32, 0, exec.stream()>>>(
        hidden, weights.bank.down, a, valid, storage.down_slots, exponents, safe, high, middle, low);
    CUDA_CHECK(cudaGetLastError());
    if (storage.down_slots > 1) {
        const int max_jobs = (K * n + prefill_rows - 1) / prefill_rows + E;
        prefill_down_kernel<false>
            <<<dim3(H / 64, max_jobs), warps * 32, 0, exec.stream()>>>(
                weights.bank.down, {}, a, high, middle, low, exponents, safe, storage.down_slots,
                static_cast<const int*>(storage.counts.data),
                static_cast<const int*>(storage.offsets.data),
                static_cast<const int*>(storage.assignments.data),
                static_cast<const int*>(storage.jobs.data), n, output);
        CUDA_CHECK(cudaGetLastError());
    }
    if (a.shared_coefficients) {
        prefill_down_kernel<true>
            <<<dim3(H / 64, (n + prefill_rows - 1) / prefill_rows),
               warps * 32, 0, exec.stream()>>>(
                {}, shared, a, high, middle, low, exponents, safe, storage.down_slots,
                nullptr, nullptr, nullptr, nullptr, n, output);
        CUDA_CHECK(cudaGetLastError());
    }
}
