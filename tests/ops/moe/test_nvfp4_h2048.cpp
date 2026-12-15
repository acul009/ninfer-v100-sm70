#include "core/buffer.h"
#include "core/platform.h"
#include "ninfer/ops/moe.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/suite.h"

#include <array>
#include <map>

namespace ninfer::test {
namespace {
constexpr int H = 2048, I = 512, E = 256, K = 8, Slots = 8;
using ops::ExpertSubsetKind;
using ops::LinearPolicy;
using ops::MoeEpilogue;
using quantized_weight::PackedWeight;
namespace codec             = quantized_weight::detail;
constexpr auto row_type     = QType::FP8_E4M3FN_ROW_BF16;
constexpr auto block_layout = QuantLayout::BlockScaleK16M128x4;
constexpr ReductionCriterion kA16{0.012, 1e-6, 0.008};
constexpr ReductionCriterion kA8{0.08, 1e-7, 0.12};
constexpr ReductionCriterion kA4{0.25, 1e-7, 0.35};

struct Matrix {
    std::array<PackedWeight, 2> packed;
    std::array<std::vector<float>, 2> decoded;
    DeviceBuffer device, indices, scalars, offsets, indexed_scalars;
    std::array<float, Slots> divisors{};
    std::size_t stride;

    Matrix(int n, int k, bool row, unsigned seed) {
        for (int p = 0; p < int(packed.size()); ++p) {
            packed[p] = quantized_weight::make_patterned_weight(
                row ? row_type : QType::NVFP4, n, k, seed + p,
                {.weight_scale = row ? 0.F : 1.F, .input_scale = row ? 0.F : 1.F});
            auto& w = packed[p];
            parallel_elements(w.code_plane_bytes, [&](std::size_t b) {
                unsigned code = codec::mix64(b + seed + p * 74821ULL) & 255;
                if (row && (code & 127) == 127) --code;
                w.payload[b] = code;
            });
            if (row) {
                for (int r = 0; r < n; ++r)
                    codec::store_u16_le(w.payload, w.scale_plane_offset + r * 2,
                                        f32_to_bf16(.00010F + ((r + seed) % 7) * .00002F));
            }
            auto& values = decoded[p];
            values.resize(std::size_t(n) * k);
            parallel_elements(values.size(), [&](std::size_t b) {
                values[b] = quantized_weight::logical_weight_fp64(w, b / k, b % k);
            });
        }
        stride          = packed[0].scale_plane_offset + packed[0].scale_plane_bytes;
        const auto cuda = cuda_environment().context.device();
        device          = DeviceBuffer(cuda, (row ? 1 : Slots) * stride);
        if (row) {
            device.copy_from_host(packed[0].payload.data(), stride);
            return;
        }
        for (int s = 0; s < Slots; ++s) {
            divisors[s] = (n == 2 * I ? 5.F : 3.F) + .25F * (s + 1);
            device.copy_from_host(packed[s % 2].payload.data(), stride, s * stride);
        }
        std::vector<std::uint32_t> map(E);
        std::vector<std::uint64_t> offset(E);
        std::vector<float> scale(E);
        for (int e = 0; e < E; ++e) {
            map[e]    = e % Slots;
            offset[e] = map[e] * stride;
            scale[e]  = divisors[map[e]];
        }
        indices         = to_device(map);
        scalars         = to_device(std::vector<float>(divisors.begin(), divisors.end()));
        offsets         = to_device(offset);
        indexed_scalars = to_device(scale);
    }

    const float* row(int slot, int row_index) const {
        return decoded[slot % 2].data() + std::size_t(row_index) * packed[0].weight.k;
    }

    ExpertMatrixDeviceView bank(bool indexed) const {
        const auto* codes = static_cast<const std::byte*>(device.data());
        ExpertMatrixDeviceView view{
            .codes        = codes,
            .scales       = codes + packed[0].scale_plane_offset,
            .code_stride  = stride,
            .scale_stride = stride,
            .offsets      = indexed ? static_cast<const std::uint64_t*>(offsets.data()) : nullptr,
            .matrix_scales =
                static_cast<const float*>(indexed ? indexed_scalars.data() : scalars.data()),
            .matrix_scale_stride = 1,
            .indexed_storage     = indexed ? device.span() : ConstMemorySpan{},
            .format              = QType::NVFP4,
            .layout              = block_layout,
            .expert_indices = indexed ? nullptr : static_cast<const std::uint32_t*>(indices.data()),
            .physical_count = Slots};
        return view;
    }

    Weight weight() const { return packed[0].device_weight(device.span()); }
};

struct InputPattern {
    std::vector<float> x;
    std::array<int, K> ids;
    std::array<float, K> alpha;
    float beta;
};

enum class InputRange { Normal, Large, Wide, SingleUnsafe };

struct Fixture {
    Matrix gu{2 * I, H, false, 211}, down{H, I, false, 533};
    Matrix shared_gu{2 * I, H, true, 111}, shared_down{H, I, true, 515};
    DeviceBuffer control;
    Weight control_weight;
    std::array<InputPattern, 64> patterns, base_patterns;
    InputRange input_range = InputRange::Normal;
    std::map<std::pair<int, int>, std::vector<double>> references;
    std::vector<int> rows;

    Fixture() {
        // Test every row residue in a 128-row scale tile plus distant feature panels.
        for (int r = 0; r < 128; ++r) rows.push_back((r % 16) * 128 + r);
        rows.push_back(H - 1);
        std::vector<float> router((E + 1) * H);
        for (int e = 0; e <= E; ++e) router[e * H + e] = 2.F;
        control                = to_device_bf16(router);
        control_weight         = {.qtype = QType::BF16, .layout = QuantLayout::Contiguous};
        control_weight.device  = control.device();
        control_weight.payload = control_weight.qdata = control.data();
        control_weight.payload_bytes                  = control.size();
        control_weight.ndim                           = 2;
        control_weight.n = control_weight.shape[0] = control_weight.padded_shape[0] = E + 1;
        control_weight.k = control_weight.shape[1] = control_weight.padded_shape[1] = H;
        for (int p = 0; p < int(patterns.size()); ++p) {
            auto& pattern = patterns[p];
            pattern.x.resize(H);
            fill_uniform(pattern.x, 390 + p, -.75F, .75F);
            round_to_bf16(pattern.x);
            std::fill_n(pattern.x.begin(), E, -.125F);
            for (int c = E + 64; c < E + 128; ++c) pattern.x[c] = 0;
            pattern.x[H - 1] = -.875F;
            pattern.x[E]     = (p % 9 - 4) / 8.F;
            for (int rank = 0; rank < K; ++rank) {
                const int id  = p < 32 ? (p * K + rank) : rank * 17;
                pattern.x[id] = .75F - (rank / 2) / 16.F;
            }
            // Full BF16 control projection, lower-ID tie break, then top-k softmax.
            std::array<double, E> logits;
            std::array<int, E> order;
            for (int e = 0; e < E; ++e) {
                logits[e] = 2. * pattern.x[e];
                order[e]  = e;
            }
            std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
                return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
            });
            double denominator = 0;
            for (int j = 0; j < K; ++j)
                denominator += std::exp(logits[order[j]] - logits[order[0]]);
            for (int j = 0; j < K; ++j) {
                pattern.ids[j]   = order[j];
                pattern.alpha[j] = std::exp(logits[order[j]] - logits[order[0]]) / denominator;
            }
            pattern.beta = 1. / (1. + std::exp(-2. * pattern.x[E]));
        }
        base_patterns = patterns;
    }

    void set_range(InputRange range) {
        if (range == input_range) return;
        patterns = base_patterns;
        references.clear();
        input_range = range;
        if (range == InputRange::Normal) return;
        if (range == InputRange::SingleUnsafe) {
            // Reserve pattern 32 as a copy of pattern 0 with unchanged routes.
            patterns[32] = patterns[0];
            patterns[32].x[E + 513] = std::ldexp(1.F, -80);
            return;
        }
        // These feature columns do not affect the router's diagonal control.
        // Large finite inputs require more range than FP16; the fused reference
        // also produces FP32 SwiGLU intermediates outside FP16's finite domain.
        for (auto& pattern : patterns) {
            pattern.x[E + 512] = std::ldexp(1.F, range == InputRange::Large ? 17 : 24);
            if (range == InputRange::Wide) pattern.x[E + 513] = std::ldexp(1.F, -80);
        }
    }

    const std::vector<double>& contribution(int pattern, int slot) {
        auto [it, insert] = references.try_emplace({pattern, slot});
        if (!insert) return it->second;
        const auto& up            = slot < 0 ? shared_gu : gu;
        const auto& dn            = slot < 0 ? shared_down : down;
        const int physical        = std::max(0, slot);
        const double gu_divisor   = slot < 0 ? 1. : up.divisors[physical];
        const double down_divisor = slot < 0 ? 1. : dn.divisors[physical];
        const auto& x             = patterns[pattern].x;
        std::array<double, I> activation;
        parallel_rows(I, 2ULL * H * I, [&](int first, int last) {
            for (int r = first; r < last; ++r) {
                const auto* gate   = up.row(physical, r);
                const auto* update = up.row(physical, r + I);
                double g = 0, u = 0;
                for (int k = 0; k < H; ++k) {
                    g += double(gate[k]) * x[k];
                    u += double(update[k]) * x[k];
                }
                g /= gu_divisor;
                activation[r] = (g / (1. + std::exp(-g))) * (u / gu_divisor);
            }
        });
        auto& output = it->second;
        output.resize(rows.size());
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const auto* weights = dn.row(physical, rows[r]);
            for (int k = 0; k < I; ++k) output[r] += weights[k] * activation[k];
            output[r] /= down_divisor;
        }
        return output;
    }
};

enum class LowPrecisionProjection { Both, GateUp, Down };
enum class BankEntries { Present, Absent, PoisonMasked };

struct Case {
    int tokens;
    bool hotspot, complete, shared, a4, a8;
    ExpertSubsetKind subset = ExpertSubsetKind::All;
    DType type              = DType::BF16;
    MoeEpilogue epilogue    = MoeEpilogue::Write;
    bool validity = false, empty_mask = false, indexed = false;
    LowPrecisionProjection low_precision = LowPrecisionProjection::Both;
    BankEntries bank_entries             = BankEntries::Present;
    bool single_expert                   = false;
    InputRange input_range               = InputRange::Normal;
};

ops::MoeProfile profile(const Case& test) {
    const auto routed = test.a4 ? LinearPolicy::AllowA4 : LinearPolicy::A16Only;
    const auto shared = test.a8 ? LinearPolicy::AllowA8 : LinearPolicy::A16Only;
    const bool gate   = test.low_precision != LowPrecisionProjection::Down;
    const bool down   = test.low_precision != LowPrecisionProjection::GateUp;
    return {{{H, I, QType::NVFP4, QType::NVFP4, block_layout, block_layout,
              gate ? routed : LinearPolicy::A16Only, down ? routed : LinearPolicy::A16Only},
             E,
             K},
            {H, I, row_type, row_type, QuantLayout::RowScale, QuantLayout::RowScale,
             gate ? shared : LinearPolicy::A16Only, down ? shared : LinearPolicy::A16Only}};
}

auto calibration(float value) {
    return ops::ActivationCalibrationView::broadcast(ops::ActivationScaleOperation::Divide, value);
}

std::size_t capacity(const Case& c, const ops::MoeProfile& p, int first, int last) {
    if (c.complete)
        return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(p, c.subset, c.epilogue, first,
                                                                     last);
    if (c.shared)
        return ops::routed_swiglu_workspace_capacity_bytes(p.routed, p.shared, c.subset, c.type,
                                                           c.epilogue, first, last);
    return ops::routed_swiglu_workspace_capacity_bytes(p.routed, c.subset, c.type, c.epilogue,
                                                       first, last);
}

int run(Fixture& f, const Case& c, const std::string& label) {
    f.set_range(c.input_range);
    const auto p             = profile(c);
    auto& context            = cuda_environment().context;
    const auto execution     = context.execution_view();
    constexpr float residual = .015625F;
    const int t = c.tokens, elements = H * t;
    const int width = t == 1 ? 1 : t == 4100 ? 5 : 4;
    std::vector<float> x(elements), alpha(t * K), beta(t), initial(elements, residual);
    std::vector<int> ids(t * K), mask(E), pattern(t), valid((t + width - 1) / width, width);
    for (int e = 0; e < E; ++e)
        mask[e] = c.empty_mask ? (c.subset == ExpertSubsetKind::MaskZeros) : (e % 3 == 0);
    if (c.validity) {
        if (t % width) throw std::logic_error("validity fixture requires full padded rows");
        for (int r = 0; r < t / width; ++r) valid[r] = t == 1 ? 1 : r % (width + 1);
    }
    for (int token = 0; token < t; ++token) {
        const int index = token == 0 && c.input_range == InputRange::SingleUnsafe
            ? 32 : (token % 32) + (c.hotspot ? 32 : 0);
        pattern[token]  = index;
        const auto& in  = f.patterns[index];
        std::copy(in.x.begin(), in.x.end(), x.begin() + token * H);
        std::copy(in.alpha.begin(), in.alpha.end(), alpha.begin() + token * K);
        std::copy(in.ids.begin(), in.ids.end(), ids.begin() + token * K);
        if (c.single_expert) {
            std::fill_n(ids.begin() + token * K, K, -1);
            ids[token * K + token % K] = 11;
        } else if (!c.complete && token % 19 == 18) {
            ids[token * K + K - 1]   = -1;
            alpha[token * K + K - 1] = 9.F; // An absent assignment ignores its coefficient.
        }
        beta[token] = in.beta;
    }
    auto dx = to_device_bf16(x), did = to_device(ids), da = to_device(alpha), db = to_device(beta);
    auto dm = to_device(mask), dv = to_device(valid);
    auto dy = c.type == DType::BF16 ? to_device_bf16(initial) : to_device(initial);
    DeviceBuffer scratch(context.device(), capacity(c, p, t, t));
    if (c.bank_entries == BankEntries::Absent)
        cuda_check(cudaMemsetAsync(scratch.data(), 0xff, scratch.size(), execution.stream()),
                   "poison absent-expert scratch");
    MemoryArena arena(scratch.span());
    Tensor input(dx.span(), DType::BF16, {H, t}), output(dy.span(), c.type, {H, t});
    const ops::ExpertRoutes routes{Tensor(did.span(), DType::I32, {K, t}),
                                   Tensor(da.span(), DType::FP32, {K, t})};
    const ops::ExpertSubset subset{c.subset, Tensor(dm.span(), DType::I32, {E})};
    const ops::MoeTokenValidity validity{
        c.validity ? Tensor(dv.span(), DType::I32, {t / width}) : Tensor{}, width};
    const ops::SwiGLUWeights shared{{f.shared_gu.weight(), p.shared.gate_up_policy},
                                    {f.shared_down.weight(), p.shared.down_policy}};
    auto gate_bank = f.gu.bank(c.indexed);
    auto down_bank = f.down.bank(c.indexed);
    DeviceBuffer gate_addressing, down_addressing;
    const auto absent = [&](int expert, bool down) {
        return c.bank_entries == BankEntries::Absent && expert % 4 == int(down);
    };
    if (c.bank_entries != BankEntries::Present) {
        const auto set_addressing = [&](ExpertMatrixDeviceView& bank, DeviceBuffer& buffer,
                                        bool down) {
            if (c.indexed) {
                std::vector<std::uint64_t> offsets(E);
                for (int e = 0; e < E; ++e)
                    offsets[e] =
                        absent(e, down) ? kExpertAbsentOffset : (e % Slots) * bank.code_stride;
                buffer       = to_device(offsets);
                bank.offsets = static_cast<const std::uint64_t*>(buffer.data());
            } else {
                std::vector<std::uint32_t> slots(E);
                for (int e = 0; e < E; ++e) {
                    if (c.bank_entries == BankEntries::PoisonMasked && !mask[e]) {
                        slots[e] = UINT32_MAX - 1; // Invalid slot, distinct from the absent marker.
                    } else {
                        slots[e] = absent(e, down) ? UINT32_MAX : e % Slots;
                    }
                }
                buffer              = to_device(slots);
                bank.expert_indices = static_cast<const std::uint32_t*>(buffer.data());
            }
        };
        set_addressing(gate_bank, gate_addressing, false);
        set_addressing(down_bank, down_addressing, true);
    }
    const ops::CudaSwiGLUExperts experts{
        {gate_bank, down_bank, E, context.device()},
        {ops::allows_a4(p.routed.ffn.gate_up_policy) ? calibration(714.F)
                                                     : ops::ActivationCalibrationView{},
         ops::allows_a4(p.routed.ffn.down_policy) ? calibration(521.F)
                                                  : ops::ActivationCalibrationView{}}};
    const ops::ScaledSwiGLUTerm term{shared, Tensor(db.span(), DType::FP32, {t})};
    const auto call = [&] {
        if (c.complete)
            ops::topk_softmax_swiglu_moe(input, p, {f.control_weight, experts, shared}, subset,
                                         c.epilogue, output, validity, arena, execution);
        else if (c.shared)
            ops::routed_swiglu(input, p.routed, experts, routes, subset, term, c.epilogue, output,
                               arena, execution);
        else
            ops::routed_swiglu(input, p.routed, experts, routes, subset, c.epilogue, output, arena,
                               execution);
    };
    const auto verify = [&] {
        cuda_check(cudaStreamSynchronize(execution.stream()), "finish h2048 MoE");
        std::vector<double> got, expected;
        std::vector<std::uint16_t> bf16;
        std::vector<float> fp32;
        if (c.type == DType::BF16)
            bf16 = from_device<std::uint16_t>(dy, elements);
        else
            fp32 = from_device<float>(dy, elements);
        const auto included = [&](int e) {
            return e >= 0 && (c.subset == ExpertSubsetKind::All ||
                              (c.subset == ExpertSubsetKind::MaskOnes && mask[e]) ||
                              (c.subset == ExpertSubsetKind::MaskZeros && !mask[e]));
        };
        const bool every_token = c.validity || c.input_range == InputRange::SingleUnsafe ||
                                 c.bank_entries == BankEntries::Absent;
        const int step = every_token ? 1 : std::max(1, t / 24);
        for (int token = 0; token < t; ++token) {
            if (c.validity && token % width >= valid[token / width]) {
                const auto bits = c.epilogue == MoeEpilogue::Write ? 0 : f32_to_bf16(residual);
                if (!std::all_of(bf16.begin() + token * H, bf16.begin() + (token + 1) * H,
                                 [&](auto value) { return value == bits; })) {
                    std::cerr << label << ": invalid token changed destination incorrectly\n";
                    return 1;
                }
                continue;
            }
            if (token % step && token != t - 1 && token != 4096) continue;
            std::vector<double> ref(f.rows.size(), c.epilogue == MoeEpilogue::Write ? 0 : residual);
            if (c.shared)
                for (std::size_t r = 0; r < ref.size(); ++r)
                    ref[r] += beta[token] * f.contribution(pattern[token], -1)[r];
            for (int j = 0; j < K; ++j) {
                const int a = token * K + j, e = ids[a];
                if (!included(e) || absent(e, false) || absent(e, true)) continue;
                const auto& expert = f.contribution(pattern[token], e % Slots);
                for (std::size_t r = 0; r < ref.size(); ++r) ref[r] += alpha[a] * expert[r];
            }
            for (std::size_t r = 0; r < ref.size(); ++r) {
                const int i = token * H + f.rows[r];
                got.push_back(c.type == DType::BF16 ? codec::bf16_to_f32(bf16[i]) : fp32[i]);
                expected.push_back(ref[r]);
            }
        }
        if (c.validity) {
            std::size_t live = 0;
            for (int columns : valid) live += columns;
            if (got.size() != live * f.rows.size() || (live && got.empty())) {
                std::cerr << label << ": incomplete live-token reference coverage\n";
                return 1;
            }
            if (!live) return 0; // Every inactive word was checked above.
        }
        const bool routed_a4 = c.a4 && c.subset != ExpertSubsetKind::None && !c.empty_mask;
        return verify_reduction(label, got, expected,
                                routed_a4          ? kA4
                                : c.shared && c.a8 ? kA8
                                                   : kA16);
    };
    const bool small_graph = c.complete && t <= 16 && c.subset != ExpertSubsetKind::None;
    if (!c.validity && !small_graph) {
        call();
        return verify();
    }
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda_check(cudaStreamBeginCapture(execution.stream(), cudaStreamCaptureModeThreadLocal),
               "capture h2048 MoE");
    call();
    cuda_check(cudaStreamEndCapture(execution.stream(), &graph), "end h2048 capture");
    if (NINFER_TARGET_RTX5090 && small_graph) {
        std::size_t count = 0;
        cuda_check(cudaGraphGetNodes(graph, nullptr, &count), "count small-batch graph nodes");
        std::vector<cudaGraphNode_t> nodes(count);
        cuda_check(cudaGraphGetNodes(graph, nodes.data(), &count), "inspect small-batch graph");
        int kernels = 0, memsets = 0;
        for (auto node : nodes) {
            cudaGraphNodeType type;
            cuda_check(cudaGraphNodeGetType(node, &type), "inspect small-batch node type");
            kernels += type == cudaGraphNodeTypeKernel;
            memsets += type == cudaGraphNodeTypeMemset;
        }
        if (kernels != 4 || memsets) {
            cudaGraphDestroy(graph);
            std::cerr << label << " captured " << kernels << " kernels and " << memsets
                      << " memsets\n";
            return 1;
        }
    }
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate MoE");
    cuda_check(cudaGraphLaunch(executable, execution.stream()), "partial-valid replay");
    int failures = verify();
    if (c.validity) {
        std::fill(valid.begin(), valid.end(), 0);
        dv.copy_from_host(valid.data(), dv.size());
        const std::vector<std::uint16_t> reset(elements, f32_to_bf16(residual));
        dy.copy_from_host(reset.data(), dy.size());
        cuda_check(cudaGraphLaunch(executable, execution.stream()), "zero-valid replay");
        failures += verify();
        std::fill(valid.begin(), valid.end(), width);
        dv.copy_from_host(valid.data(), dv.size());
        dy.copy_from_host(reset.data(), dy.size());
        cuda_check(cudaGraphLaunch(executable, execution.stream()), "full-valid replay");
        failures += verify();
    }
    cuda_check(cudaGraphExecDestroy(executable), "release executable");
    cuda_check(cudaGraphDestroy(graph), "release graph");
    return failures;
}

enum class SharedCase { Cancellation, LowestBit, HalfSubnormal, UnsafePlane };

int test_shared_cancellation(SharedCase test_case = SharedCase::Cancellation) {
    const bool lowest_bit = test_case == SharedCase::LowestBit;
    const bool unsafe = test_case == SharedCase::UnsafePlane;
    const bool tiny = test_case == SharedCase::HalfSubnormal || unsafe;
    Fixture fixture;
    const auto set_shared = [](Matrix& matrix, auto fill, float scale = 1.F) {
        auto& packed = matrix.packed[0];
        std::fill(packed.payload.begin(), packed.payload.end(), std::uint8_t{0});
        for (int row = 0; row < packed.weight.n; ++row)
            codec::store_u16_le(packed.payload, packed.scale_plane_offset + row * 2,
                                f32_to_bf16(scale));
        fill(packed.payload);
        auto& values = matrix.decoded[0];
        parallel_elements(values.size(), [&](std::size_t index) {
            values[index] = quantized_weight::logical_weight_fp64(
                packed, index / packed.weight.k, index % packed.weight.k);
        });
        matrix.device.copy_from_host(packed.payload.data(), matrix.stride);
    };
    set_shared(fixture.shared_gu, [lowest_bit, tiny](auto& bytes) {
        // Exact E4M3FN codes:128=0x70,1=0x38. All row scales are1.
        bytes[2]           = 0x70;
        bytes[H + 2]       = 0x70;
        bytes[I * H]       = 0x38;
        if (!tiny) bytes[I * H + 1] = 0x38;
        bytes[(I + 1) * H + (tiny ? 3 : 0)] = 0x38;
        if (lowest_bit) {
            bytes[I * H + 3] = 0x38;
            bytes[(I + 1) * H + 1] = 0x38;
        }
    });
    set_shared(fixture.shared_down, [tiny](auto& bytes) {
        for (int row = 0; row < H; ++row) {
            if (!tiny) bytes[row * I] = 0x38;
            bytes[row * I + 1] = tiny ? 0x38 : 0xb8; // Exact E4M3FN +1 or -1.
        }
    }, tiny ? std::ldexp(1.F, unsafe ? 54 : 31) : (lowest_bit ? 65536.F : 1.F));
    for (auto& pattern : fixture.patterns) {
        std::fill(pattern.x.begin(), pattern.x.end(), 0.F);
        pattern.x[0] = pattern.x[2] = 1.F;
        pattern.x[1] = tiny ? 0.F : std::ldexp(1.F, -12);
        if (lowest_bit) pattern.x[3] = std::ldexp(1.F, -23);
        if (tiny) pattern.x[3] = std::ldexp(1.F, unsafe ? -61 : -38);
        pattern.beta = 1.F;
    }
    fixture.base_patterns = fixture.patterns;
    // The independent represented-input oracle preserves a small difference:
    // default hidden128.03125-128 gives0.03125; lowest-bit hidden
    //128.03126525878906-128.03125, scaled by65536 in down weights, gives1.
    // The subnormal case has hidden128 and2^-31; only the second down
    // weight is nonzero, with represented row scale2^31, giving output1.
    // Its GU input and down hidden normalize to minimum half2^-24.
    // UnsafePlane instead gives [128, 2^-54, ...]. Normalization by 2^7
    // leaves 2^-47, below the smallest positive third component 2^-46.
    // The original FP32 activation times the represented row scale 2^54 gives 1.
    // No private staging cast enters the full fused FP64 reference.
    const Case test{128, false, false, true, false, false, ExpertSubsetKind::None,
                    DType::FP32};
    if (unsafe) return run(fixture, test, "shared/prefill-cancellation/unsafe-plane/a16");
    if (tiny) return run(fixture, test, "shared/prefill-cancellation/half-subnormal/a16");
    return run(fixture, test, lowest_bit ? "shared/prefill-cancellation/lowest-fp32-bit/a16"
                                          : "shared/prefill-cancellation/a16");
}

int test_capacity() {
    for (bool complete : {false, true})
        for (bool a4 : {false, true})
            for (auto subset : {ExpertSubsetKind::None, ExpertSubsetKind::MaskOnes,
                                ExpertSubsetKind::MaskZeros, ExpertSubsetKind::All}) {
                const Case c{1, false, complete, true, a4, a4, subset};
                const auto p = profile(c);
                for (int boundary :
                     {2, 9, 12, 16, 17, 33, 49, 128, 256, 257, 512, 1024, 2048, 4096, 4097}) {
                    const int first   = std::max(1, boundary - 2);
                    const auto result = capacity(c, p, first, boundary + 1);
                    for (int t = first; t <= boundary + 1; ++t)
                        if (result < capacity(c, p, t, t)) return 1;
                    if (capacity(c, p, 1, 4098) < result) return 1;
                }
            }
    return 0;
}

int test_rejections(Fixture& f) {
    const Case c{1, false, true, true, true, true};
    auto p             = profile(c);
    const auto invalid = [](auto&& func) {
        try {
            func();
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    int failures              = 0;
    auto bad                  = p;
    bad.shared.gate_up_layout = QuantLayout::RowSplit;
    failures += !invalid([&] { capacity(c, bad, 1, 1); });
    bad        = p;
    bad.shared = {
        H, I, QType::Q8_G32_FP16, QType::Q8_G32_FP16, QuantLayout::RowSplit, QuantLayout::RowSplit};
    failures += !invalid([&] { capacity(c, bad, 1, 1); });
    Case routed_shared     = c;
    routed_shared.complete = false;
    failures += !invalid([&] { capacity(routed_shared, bad, 1, 1); });
    bad = p;
    bad.routed.ffn.intermediate += 32;
    failures += !invalid([&] { capacity(c, bad, 1, 1); });
    const auto context = cuda_environment().context.execution_view();
    auto in            = to_device_bf16(std::vector<float>(H, .125F));
    auto out           = to_device_bf16(std::vector<float>(H));
    Tensor x(in.span(), DType::BF16, {H, 1}), y(out.span(), DType::BF16, {H, 1});
    DeviceBuffer scratch(in.device(), capacity(c, p, 1, 1));
    MemoryArena arena(scratch.span());
    ops::MoeWeights weights{f.control_weight,
                            {{f.gu.bank(false), f.down.bank(false), E, in.device()}, {}},
                            {{f.shared_gu.weight(), p.shared.gate_up_policy},
                             {f.shared_down.weight(), p.shared.down_policy}}};
    const auto launch = [&] {
        ops::topk_softmax_swiglu_moe(x, p, weights, {}, MoeEpilogue::Write, y, {}, arena, context);
    };
    failures += !invalid(launch);
    weights.routed.activation_calibration.gate_up = calibration(714.F);
    failures += !invalid(launch);
    weights.routed.activation_calibration.down = calibration(521.F);
    weights.routed.bank.down.layout            = QuantLayout::RowScale;
    failures += !invalid(launch);
    return failures;
}

} // namespace

void add_nvfp4_h2048_cases(OpSuite& suite) {
    const std::string prefix = "moe/nvfp4_h2048/";
    suite.add(prefix + "capacity", test_capacity, {{"format", "nvfp4_h2048"}});
    suite.add(prefix + "shared/prefill-cancellation/a16", [] { return test_shared_cancellation(); },
              {{"format", "nvfp4_h2048"}, {"policy", "a16"}, {"execution", "eager"}});
    suite.add(prefix + "shared/prefill-cancellation/half-subnormal/a16",
              [] { return test_shared_cancellation(SharedCase::HalfSubnormal); },
              {{"format", "nvfp4_h2048"}, {"policy", "a16"}, {"execution", "eager"}});
    suite.add(prefix + "shared/prefill-cancellation/unsafe-plane/a16",
              [] { return test_shared_cancellation(SharedCase::UnsafePlane); },
              {{"format", "nvfp4_h2048"}, {"policy", "a16"}, {"execution", "eager"}});
    suite.add(prefix + "shared/prefill-cancellation/lowest-fp32-bit/a16",
              [] { return test_shared_cancellation(SharedCase::LowestBit); },
              {{"format", "nvfp4_h2048"}, {"policy", "a16"}, {"execution", "eager"}});
    std::vector<OpCase> catalogue;
    std::vector<std::pair<Case, std::string>> cases;
    const auto add = [&](Case c, std::string id = {}) {
        if (id.empty()) {
            id = std::string(c.complete ? "complete"
                             : c.shared ? "routed-shared"
                                        : "routed") +
                 "/t" + std::to_string(c.tokens) + (c.hotspot ? "/hotspot" : "/balanced") +
                 (c.a4 ? "/a4" : "/a16") + (c.a8 ? "-a8" : "-a16");
        }
        catalogue.push_back({prefix + id,
                             {{"format", "nvfp4_h2048"},
                              {"policy", c.a4 ? "a4" : "a16"},
                              {"execution", c.validity ? "graph" : "eager"}}});
        cases.emplace_back(c, prefix + id);
    };
    for (int t :
         {1, 2, 8, 9, 11, 12, 16, 17, 32, 33, 48, 49, 127, 128, 511, 512, 2048, 4096, 4097}) {
        add({t, false, false, false, true, false, ExpertSubsetKind::All, DType::FP32});
        add({t, true, true, true, true, true});
    }
    for (int t = 1; t <= 16; ++t) {
        add({t, false, true, true, false, false}, "complete/small/a16/t" + std::to_string(t));
        add({t, false, true, true, true, true}, "complete/small/a4/t" + std::to_string(t));
    }
    for (int t : {16, 4096}) {
        Case one{t, false, false, true, true, true, ExpertSubsetKind::All, DType::FP32};
        one.single_expert = true;
        add(one, "routed/one-expert/t" + std::to_string(t));
    }
    Case sparse{1024, true, false, true, true, true, ExpertSubsetKind::MaskOnes, DType::FP32};
    sparse.empty_mask = true;
    add(sparse, "routed/unified/empty-mask");
    sparse.empty_mask   = false;
    sparse.bank_entries = BankEntries::Absent;
    add(sparse, "routed/unified/absent-slots");
    sparse.tokens  = 4096;
    sparse.hotspot = false;
    sparse.subset  = ExpertSubsetKind::All;
    add(sparse, "routed/persistent/absent-slots");
    for (int t : {747, 748}) {
        Case one{t, false, false, true, false, false, ExpertSubsetKind::All, DType::FP32};
        one.single_expert = true;
        add(one, "routed/a16/one-expert/t" + std::to_string(t));
    }
    add({8192, true, true, true, true, true});
    add({8192, false, true, true, false, false});
    add({16, true, true, true, false, false});
    add({129, false, false, true, true, false, ExpertSubsetKind::All, DType::FP32});
    add({129, true, false, true, false, true, ExpertSubsetKind::All, DType::FP32});
    for (int t : {1, 4, 64, 256, 1024, 4096})
        add({t, true, false, false, false, false, ExpertSubsetKind::All, DType::FP32});
    for (auto subset :
         {ExpertSubsetKind::None, ExpertSubsetKind::MaskOnes, ExpertSubsetKind::MaskZeros}) {
        const auto name = std::to_string(int(subset));
        add({8, true, true, true, true, true, subset, DType::BF16, MoeEpilogue::Write, true},
            "validity/write/" + name);
        add({132, false, true, true, true, false, subset, DType::BF16, MoeEpilogue::AddResidual,
             true, subset == ExpertSubsetKind::MaskZeros},
            "validity/residual/" + name);
        add({17, true, false, true, false, true, subset, DType::BF16, MoeEpilogue::AddResidual,
             false, false, true},
            "indexed/residual/" + name);
    }
    add({32, true, true, true, true, true, ExpertSubsetKind::All, DType::BF16,
         MoeEpilogue::AddResidual, true},
        "validity/residual/all");
    // The small contraction must honor both address maps before reading weights.
    for (bool indexed : {false, true}) {
        Case absent{4, false, false, false, false, false, ExpertSubsetKind::All, DType::FP32};
        absent.indexed      = indexed;
        absent.bank_entries = BankEntries::Absent;
        add(absent, indexed ? "routed/vector/absent-offset" : "routed/vector/absent-slot");
        absent.complete = absent.shared = absent.a4 = absent.a8 = true;
        absent.type                                             = DType::BF16;
        add(absent, indexed ? "complete/small/absent-offset" : "complete/small/absent-slot");
    }
    Case masked{4, false, false, false, false, false, ExpertSubsetKind::MaskOnes, DType::FP32};
    masked.bank_entries = BankEntries::PoisonMasked;
    add(masked, "routed/vector/poisoned-masked-slots");
    masked.complete = masked.shared = masked.a4 = masked.a8 = true;
    masked.type                                             = DType::BF16;
    add(masked, "complete/small/poisoned-masked-slots");
    for (auto low : {LowPrecisionProjection::GateUp, LowPrecisionProjection::Down}) {
        Case mixed{4, false, true, true, true, true};
        mixed.low_precision = low;
        add(mixed, low == LowPrecisionProjection::GateUp ? "complete/small/mixed-gate"
                                                         : "complete/small/mixed-down");
    }

    Case fallback{33, true, false, false, true, false, ExpertSubsetKind::All, DType::FP32};
    fallback.indexed      = true;
    fallback.bank_entries = BankEntries::Absent;
    add(fallback, "routed/indexed/allow-a4-fallback");
    add({1, false, true, true, true, true, ExpertSubsetKind::None}, "complete/decode/shared-only");
    add({32, false, true, true, true, true}, "complete/t32/distinct-experts");
    add({24, false, true, true, true, true}, "complete/t24/distinct-experts");
    for (int t : {48, 49})
        add({t, true, false, true, false, true, ExpertSubsetKind::None},
            "shared/a8-boundary/t" + std::to_string(t));
    add({132, false, true, true, true, true, ExpertSubsetKind::MaskOnes, DType::BF16,
         MoeEpilogue::AddResidual, true},
        "validity/residual/fp8-a8-tail");
    add({4, true, true, true, true, true, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write,
         true},
        "validity/write/all");
    add({5, false, false, false, false, false, ExpertSubsetKind::None, DType::BF16,
         MoeEpilogue::AddResidual},
        "routed/none/residual");
    add({33, true, false, true, true, true, ExpertSubsetKind::MaskOnes, DType::FP32,
         MoeEpilogue::Write, false, true},
        "routed/empty-mask/shared");
    add({33, true, false, true, true, true, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write,
         false, false, false, LowPrecisionProjection::GateUp},
        "routed/mixed-gate-up-policy");
    add({65, true, false, true, true, true, ExpertSubsetKind::All, DType::FP32, MoeEpilogue::Write,
         false, false, false, LowPrecisionProjection::Down},
        "routed/mixed-down-policy");
    add({4096, false, true, true, false, false}, "complete/prefill/a16-a16");
    add({1, false, true, true, false, false}, "complete/decode/a16-a16");
    add({64, false, true, true, false, false});
    add({65, false, true, true, false, false});
    add({3, false, false, true, false, false, ExpertSubsetKind::None, DType::FP32},
        "routed/none/shared/fp32");
    add({1, true, true, true, true, true, ExpertSubsetKind::All, DType::BF16,
         MoeEpilogue::AddResidual, true},
        "validity/decode/residual");
    add({8192, false, true, true, true, true}, "complete/prefill/t8192");
    add({8200, false, true, true, true, true, ExpertSubsetKind::MaskOnes, DType::BF16,
         MoeEpilogue::Write, true},
        "validity/sliced/write");
    // Boundaries protect both actual short calls and final short prefill slices.
    for (int t : {127, 128, 129, 511, 512, 513})
        add({t, false, true, true, false, false},
            "complete/prefill-boundary/a16/t" + std::to_string(t));
    // Independent full-Op checks for a real partial prompt and both sides of
    // a 2048-token window. Exact T2048 already exists in the broad profile cases.
    for (int t : {2023, 2047, 2049})
        add({t, false, true, true, false, false},
            "complete/prefill-window/a16/t" + std::to_string(t));
    for (auto range : {InputRange::Large, InputRange::Wide}) {
        const std::string name = range == InputRange::Large ? "large" : "wide";
        Case shared_range{129, false, false, true, false, false, ExpertSubsetKind::None,
                          DType::FP32};
        shared_range.input_range = range;
        add(shared_range, "shared/prefill-range/" + name);
        Case routed_range{513, false, true, true, false, false};
        routed_range.input_range = range;
        add(routed_range, "complete/prefill-range/" + name);
    }
    add({512, false, true, true, false, false, ExpertSubsetKind::All, DType::BF16,
         MoeEpilogue::AddResidual, true},
        "validity/prefill-grouped/residual");
    // Exercise indexed gate/up and down absence through grouped prefill, not only
    // the small-token route. T513 also leaves a final one-token slice.
    for (int t : {512, 513}) {
        Case absent{t, false, false, true, false, false, ExpertSubsetKind::All, DType::FP32};
        absent.indexed      = true;
        absent.bank_entries = BankEntries::Absent;
        add(absent, "routed/prefill/indexed-absent/t" + std::to_string(t));
    }
    Case masked_prefill{512, false, true, true, false, false, ExpertSubsetKind::MaskOnes};
    masked_prefill.bank_entries = BankEntries::PoisonMasked;
    add(masked_prefill, "complete/prefill/poisoned-masked-slots");
    // Each expert sees 32 assignments. Exactly one input is unsafe, in
    // whichever half the device places token 0. Check every token.
    Case one_unsafe{1024, false, true, true, false, false};
    one_unsafe.input_range = InputRange::SingleUnsafe;
    add(one_unsafe, "complete/prefill/a16/one-unsafe-token");
    Case paired{1056, false, true, true, false, false, ExpertSubsetKind::All,
                DType::BF16, MoeEpilogue::AddResidual};
    paired.indexed = true;
    paired.bank_entries = BankEntries::Absent;
    add(paired, "complete/prefill/a16/indexed-absent-pair-and-tail");
    Case validity{2048, true, true, true, false, false, ExpertSubsetKind::MaskZeros,
                  DType::BF16, MoeEpilogue::Write, true};
    add(validity, "validity/prefill/a16/hotspot-masked-write");
    validity.epilogue = MoeEpilogue::AddResidual;
    add(validity, "validity/prefill/a16/hotspot-masked-add");
    catalogue.push_back({prefix + "rejections", {{"format", "nvfp4_h2048"}}});
    suite.add(std::move(catalogue), [cases = std::move(cases)](auto selected) {
        Fixture fixture;
        int failures = 0;
        for (auto i : selected)
            failures += i < cases.size() ? run(fixture, cases[i].first, cases[i].second)
                                         : test_rejections(fixture);
        return failures;
    });
}
} // namespace ninfer::test

#if NINFER_TARGET_V100
int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    ninfer::test::add_nvfp4_h2048_cases(suite);
    return suite.main(argc, argv);
}
#endif
