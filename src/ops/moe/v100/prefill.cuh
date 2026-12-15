#pragma once

// Private SM70 prefill contractions. Gate/up retains FP32 SwiGLU; down
// projections stay FP32 through coefficient reduction until the final cast.
constexpr int prefill_shared_min_tokens = 128;
constexpr int prefill_routed_min_tokens = 512;
constexpr int prefill_window = 2048;
constexpr int prefill_rows = 16;
constexpr int prefill_columns = 32;
constexpr int prefill_k = 16;
constexpr int prefill_stride = 24;

bool shared_prefill(int n, bool shared) {
    return shared && n >= prefill_shared_min_tokens;
}

bool routed_prefill(int n, ExpertSubsetKind subset) {
    return subset != ExpertSubsetKind::None && n >= prefill_routed_min_tokens;
}

int prefill_slice_tokens(int n, ExpertSubsetKind subset, bool shared) {
    return shared_prefill(n, shared) || routed_prefill(n, subset) ? prefill_window : chunk;
}

struct PrefillStorage {
    Tensor exponents, safe;
    Tensor counts, offsets, cursors, assignments, jobs;
    Tensor down_high, down_middle, down_low, down_exponents, down_safe, down_projection;
    int down_slots = 0;
};

template <class Arena>
PrefillStorage allocate_prefill(Arena& arena, int n, ExpertSubsetKind subset, bool shared) {
    PrefillStorage s;
    if (!shared_prefill(n, shared) && !routed_prefill(n, subset)) return s;
    s.exponents = arena.alloc(DType::I32, {n});
    s.safe      = arena.alloc(DType::I32, {n});
    if (routed_prefill(n, subset)) {
        s.counts      = arena.alloc(DType::I32, {E});
        s.offsets     = arena.alloc(DType::I32, {E + 1});
        s.cursors     = arena.alloc(DType::I32, {E});
        s.assignments = arena.alloc(DType::I32, {K, n});
        s.jobs        = arena.alloc(DType::I32, {E + 1});
    }
    const bool routed_down = routed_prefill(n, subset);
    if (routed_down || shared_prefill(n, shared)) {
        s.down_slots = routed_down ? K + int(shared) : 1;
        s.down_high = arena.alloc(DType::FP16, {I, s.down_slots, n});
        s.down_middle = arena.alloc(DType::FP16, {I, s.down_slots, n});
        s.down_low = arena.alloc(DType::FP16, {I, s.down_slots, n});
        s.down_exponents = arena.alloc(DType::I32, {s.down_slots, n});
        s.down_safe = arena.alloc(DType::I32, {s.down_slots, n});
        s.down_projection = arena.alloc(DType::FP32, {H, s.down_slots, n});
    }
    return s;
}

// Called only for -126<=exponent<=126, so both a factor and its inverse
// are normal FP32 powers of two. Unrepresentable factors use SIMT instead.
__device__ __forceinline__ float prefill_power_of_two(int exponent) {
    return __uint_as_float(static_cast<unsigned>(exponent + 127) << 23);
}

__global__ void prepare_prefill_input(const BF* x, kernel::TokenValidity valid,
                                      int* exponents, int* safe) {
    const int token = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (!valid.contains(token)) {
        if (threadIdx.x == 0) {
            exponents[token] = 0;
            safe[token]      = 0;
        }
        return;
    }
    float largest = 0.F;
    for (int k = threadIdx.x; k < H; k += warps * 32)
        largest = fmaxf(largest, fabsf(__bfloat162float(x[token * H + k])));
    for (int d = 16; d; d /= 2)
        largest = fmaxf(largest, __shfl_down_sync(full, largest, d));
    __shared__ float maxima[warps];
    __shared__ int exponent;
    if (lane == 0) maxima[warp] = largest;
    __syncthreads();
    if (threadIdx.x == 0) {
        largest = 0.F;
        for (int w = 0; w < warps; ++w) largest = fmaxf(largest, maxima[w]);
        exponent = largest == 0.F ? 0 : ilogbf(largest) - 14;
        exponents[token] = exponent;
    }
    __syncthreads();
    if (exponent < -126 || exponent > 126) {
        if (threadIdx.x == 0) safe[token] = 0;
        return;
    }
    const float to_half = prefill_power_of_two(-exponent);
    const float from_half = prefill_power_of_two(exponent);
    bool exact = true;
    for (int k = threadIdx.x; k < H; k += warps * 32) {
        const float original = __bfloat162float(x[token * H + k]);
        const auto half = __float2half_rn(__fmul_rn(original, to_half));
        // Checking the full inverse also detects underflow in the first product.
        exact = exact && __fmul_rn(__half2float(half), from_half) == original;
    }
    const int all_exact = __syncthreads_and(exact);
    if (threadIdx.x == 0) safe[token] = all_exact;
}

__global__ void count_prefill_assignments(Assignments a, kernel::TokenValidity valid,
                                         int n, int* counts) {
    const int assignment = blockIdx.x * blockDim.x + threadIdx.x;
    if (assignment >= K * n) return;
    const int token = assignment / K;
    if (!valid.contains(token)) return;
    const int expert = a.ids[assignment];
    if (kernel::expert_in_subset(a.subset, a.mask, expert)) atomicAdd(counts + expert, 1);
}

__global__ void scan_prefill_assignments(const int* counts, int* offsets, int* cursors,
                                        int* jobs) {
    using Scan = cub::BlockScan<int, E>;
    __shared__ typename Scan::TempStorage temporary;
    const int e = threadIdx.x, count = counts[e];
    int offset;
    Scan(temporary).ExclusiveSum(count, offset);
    offsets[e] = offset;
    cursors[e] = offset;
    if (e == E - 1) offsets[E] = offset + count;
    __syncthreads();
    const int tiles = (count + prefill_rows - 1) / prefill_rows;
    int job;
    Scan(temporary).ExclusiveSum(tiles, job);
    jobs[e] = job;
    if (e == E - 1) jobs[E] = job + tiles;
}

__global__ void fill_prefill_assignments(Assignments a, kernel::TokenValidity valid,
                                        int n, int* cursors, int* assignments) {
    const int assignment = blockIdx.x * blockDim.x + threadIdx.x;
    if (assignment >= K * n) return;
    const int token = assignment / K;
    if (!valid.contains(token)) return;
    const int expert = a.ids[assignment];
    if (kernel::expert_in_subset(a.subset, a.mask, expert))
        assignments[atomicAdd(cursors + expert, 1)] = assignment;
}

template <int Width>
__device__ __forceinline__ __half prefill_weight(Matrix m, int row, int k) {
    return __float2half_rn(common::decode_e4m3(m.fp8[row * Width + k]));
}

__device__ __forceinline__ float prefill_rescale(Matrix m, float acc, int row, int exponent) {
    int scale_exponent;
    if (m.fp8) {
        const float mantissa = frexpf(__bfloat162float(m.scale[row]), &scale_exponent);
        return scalbnf(acc * mantissa, exponent + scale_exponent);
    }
    const float mantissa = frexpf(m.packed.divisor, &scale_exponent);
    return scalbnf(acc / mantissa, exponent - scale_exponent);
}

__device__ void prefill_simt_product(const BF* x, Matrix m, const int* tokens,
                                    const int* slots, int rows, int first,
                                    int total_slots, float* intermediate) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int task = warp; task < rows * prefill_columns; task += warps) {
        const int row = first + task % prefill_columns, item = task / prefill_columns;
        const int token = tokens[item];
        if (token < 0) continue;
        float gate = 0.F, up = 0.F;
        for (int k = lane * 8; k < H; k += 32 * 8) {
            float input[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) input[j] = __bfloat162float(x[token * H + k + j]);
            gate = m.dot8<H>(row, k, input, gate);
            up   = m.dot8<H>(row + I, k, input, up);
        }
        gate = m.scale_dot(sum(gate), row);
        up   = m.scale_dot(sum(up), row + I);
        if (lane == 0)
            intermediate[(token * total_slots + slots[item]) * I + row] =
                gate / (1.F + expf(-gate)) * up;
    }
}

template <bool Shared>
__global__ void prefill_product_kernel(const BF* x, ExpertMatrixDeviceView bank, Matrix shared,
                                       Assignments a, kernel::TokenValidity valid,
                                       const int* exponents, const int* safe, const int* counts,
                                       const int* offsets, const int* assignments, const int* jobs,
                                       int n, float* intermediate) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int first = blockIdx.x * prefill_columns;
    constexpr bool Pair = !Shared;
    constexpr int tile_rows = Pair ? 2 * prefill_rows : prefill_rows;
    __shared__ int tokens[tile_rows], slots[tile_rows];
    __shared__ float input_scales[tile_rows];
    __shared__ int rows, all_safe, expert;
    if (Pair ? warp == 0 : threadIdx.x == 0) {
        if constexpr (!Pair) all_safe = 1;
        if constexpr (Shared) {
            rows = min(prefill_rows, n - int(blockIdx.y) * prefill_rows);
            for (int item = 0; item < rows; ++item) {
                const int token = blockIdx.y * prefill_rows + item;
                tokens[item] = valid.contains(token) ? token : -1;
                slots[item]  = a.routed_slots;
                if (tokens[item] >= 0 && !safe[token]) all_safe = 0;
                input_scales[item] = tokens[item] >= 0 && safe[token]
                    ? prefill_power_of_two(-exponents[token]) : 1.F;
            }
        } else {
            if (blockIdx.y >= jobs[E]) {
                if (lane == 0) rows = 0;
            } else {
                int lo = 0, hi = E;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) / 2;
                    if (jobs[mid] <= int(blockIdx.y)) lo = mid;
                    else hi = mid;
                }
                if (lane == 0) expert = lo;
                const int local = int(blockIdx.y) - jobs[lo];
                const int begin = (local & ~1) * prefill_rows;
                const int available = min(tile_rows, counts[lo] - begin);
                // Both CTAs inspect the same immutable assignment pair. Only
                // the even local job may own a pair, and only for 32 safe rows.
                const bool present = lane < available;
                const int id = present ? assignments[offsets[lo] + begin + lane] : 0;
                const int token = id / K;
                const bool exact = present && safe[token];
                const unsigned mask = __ballot_sync(full, exact);
                const bool paired = mask == full;
                const int start = (local & 1) * prefill_rows;
                const int count = paired ? (start ? 0 : tile_rows)
                                         : min(prefill_rows, available - start);
                if (lane == 0) {
                    rows = count;
                    const unsigned own = (1u << min(prefill_rows, count)) - 1;
                    all_safe = ((mask >> start) & own) == own;
                }
                const int item = lane - start;
                if (item >= 0 && item < count) {
                    tokens[item] = token;
                    slots[item] = id % K;
                    input_scales[item] = exact ? prefill_power_of_two(-exponents[token]) : 1.F;
                }
            }
        }
    }
    __syncthreads();
    if (!rows) return;
    // Inert rows must not read even an expert's representation. A shared tile
    // can contain no live token when validity masks a packed sequence tail.
    const bool live = threadIdx.x < rows && tokens[threadIdx.x] >= 0;
    if (!__syncthreads_or(live)) return;
    Matrix m = shared;
    if constexpr (!Shared) {
        m = {};
        m.packed = fp4::resolve<true>(bank, expert);
        if (!m.packed.codes) {
            for (int cell = threadIdx.x; cell < rows * prefill_columns; cell += warps * 32) {
                const int item = cell / prefill_columns, row = first + cell % prefill_columns;
                intermediate[(tokens[item] * a.slots() + slots[item]) * I + row] = 0.F;
            }
            return;
        }
    }
    if (!all_safe || rows < 8) {
        prefill_simt_product(x, m, tokens, slots, rows, first, a.slots(), intermediate);
        return;
    }

    __shared__ __align__(32) __half activation[tile_rows][prefill_stride];
    __shared__ __align__(32) __half weights[warps][16][prefill_stride];
    __shared__ __align__(32) float result[warps][tile_rows][16];
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                          nvcuda::wmma::row_major> input;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                          nvcuda::wmma::col_major> weight;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> accumulator, second;
    nvcuda::wmma::fill_fragment(accumulator, 0.F);
    const bool paired = Pair && rows == tile_rows;
    if (paired) nvcuda::wmma::fill_fragment(second, 0.F);
    const int weight_first = first + (warp / 2) * 16 + (warp % 2) * I;
    for (int k0 = 0; k0 < H; k0 += prefill_k) {
        for (int cell = threadIdx.x; cell < (paired ? tile_rows : prefill_rows) * prefill_k; cell += warps * 32) {
            const int item = cell / prefill_k, column = cell % prefill_k;
            const int token = item < rows ? tokens[item] : -1;
            activation[item][column] = token < 0
                ? __float2half_rn(0.F)
                : __float2half_rn(__fmul_rn(__bfloat162float(x[token * H + k0 + column]),
                                           input_scales[item]));
        }
        if constexpr (!Shared) {
            static_assert(!Shared && prefill_k == 16 && prefill_stride % 8 == 0);
            const int row = lane / 2, column = (lane % 2) * 8;
            prefill_nvfp4_word<H>(m.packed.codes, m.packed.scales,
                                    weight_first + row, k0 + column,
                                    &weights[warp][row][column]);
        } else {
            for (int cell = lane; cell < 16 * prefill_k; cell += 32) {
                const int row = cell / prefill_k, column = cell % prefill_k;
                weights[warp][row][column] = prefill_weight<H>(m, weight_first + row, k0 + column);
            }
        }
        __syncthreads();
        nvcuda::wmma::load_matrix_sync(input, &activation[0][0], prefill_stride);
        nvcuda::wmma::load_matrix_sync(weight, &weights[warp][0][0], prefill_stride);
        nvcuda::wmma::mma_sync(accumulator, input, weight, accumulator);
        if (paired) {
            nvcuda::wmma::load_matrix_sync(input, &activation[tile_rows / 2][0], prefill_stride);
            nvcuda::wmma::mma_sync(second, input, weight, second);
        }
        __syncthreads();
    }
    if (paired)
        nvcuda::wmma::store_matrix_sync(&result[warp][tile_rows / 2][0], second, 16,
                                        nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&result[warp][0][0], accumulator, 16,
                                   nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int cell = threadIdx.x; cell < rows * prefill_columns; cell += warps * 32) {
        const int item = cell / prefill_columns, column = cell % prefill_columns;
        const int token = tokens[item];
        if (token < 0) continue;
        const int pair = 2 * (column / 16), row = first + column;
        const float gate = prefill_rescale(m, result[pair][item][column % 16], row,
                                           exponents[token]);
        const float up = prefill_rescale(m, result[pair + 1][item][column % 16], row + I,
                                         exponents[token]);
        intermediate[(token * a.slots() + slots[item]) * I + row] =
            gate / (1.F + expf(-gate)) * up;
    }
}

void launch_prefill_product(const Tensor& x, const CudaSwiGLUExperts& weights, Matrix shared,
                            Assignments a, kernel::TokenValidity valid,
                            const PrefillStorage& storage, int n, float* intermediate,
                            CudaExecutionView exec) {
    const auto* input = static_cast<const BF*>(x.data);
    auto* exponents   = static_cast<int*>(storage.exponents.data);
    auto* safe        = static_cast<int*>(storage.safe.data);
    prepare_prefill_input<<<n, warps * 32, 0, exec.stream()>>>(input, valid, exponents, safe);
    CUDA_CHECK(cudaGetLastError());
    const bool use_routed = routed_prefill(n, a.subset);
    const bool use_shared = shared_prefill(n, a.shared_coefficients != nullptr);
    if (a.routed_slots && !use_routed) {
        product<false><<<dim3(I / warps, n, a.routed_slots), warps * 32, 0, exec.stream()>>>(
            input, weights.bank.gate_up, {}, a, valid, intermediate);
        CUDA_CHECK(cudaGetLastError());
    }
    if (use_routed) {
        auto* counts = static_cast<int*>(storage.counts.data);
        auto* offsets = static_cast<int*>(storage.offsets.data);
        auto* cursors = static_cast<int*>(storage.cursors.data);
        auto* assignments = static_cast<int*>(storage.assignments.data);
        auto* jobs = static_cast<int*>(storage.jobs.data);
        CUDA_CHECK(cudaMemsetAsync(counts, 0, E * sizeof(int), exec.stream()));
        const int blocks = (K * n + 255) / 256;
        count_prefill_assignments<<<blocks, 256, 0, exec.stream()>>>(a, valid, n, counts);
        CUDA_CHECK(cudaGetLastError());
        scan_prefill_assignments<<<1, E, 0, exec.stream()>>>(counts, offsets, cursors, jobs);
        CUDA_CHECK(cudaGetLastError());
        fill_prefill_assignments<<<blocks, 256, 0, exec.stream()>>>(a, valid, n, cursors,
                                                                  assignments);
        CUDA_CHECK(cudaGetLastError());
        const int max_jobs = (K * n + prefill_rows - 1) / prefill_rows + E;
        prefill_product_kernel<false>
            <<<dim3(I / prefill_columns, max_jobs), warps * 32, 0, exec.stream()>>>(
                input, weights.bank.gate_up, {}, a, valid, exponents, safe, counts, offsets,
                assignments, jobs, n, intermediate);
        CUDA_CHECK(cudaGetLastError());
    }
    if (use_shared) {
        prefill_product_kernel<true>
            <<<dim3(I / prefill_columns, (n + prefill_rows - 1) / prefill_rows),
               warps * 32, 0, exec.stream()>>>(input, {}, shared, a, valid, exponents, safe,
                                             nullptr, nullptr, nullptr, nullptr, n, intermediate);
        CUDA_CHECK(cudaGetLastError());
    } else if (a.shared_coefficients) {
        product<true><<<dim3(I / warps, n, 1), warps * 32, 0, exec.stream()>>>(
            input, {}, shared, a, valid, intermediate);
        CUDA_CHECK(cudaGetLastError());
    }
}
