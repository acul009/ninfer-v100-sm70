#pragma once

// Included inside the private SM70 MoE namespace. Each lane writes 8 adjacent
// FP16 values. Both words in a K16 group use that group's swizzled scale.
template <int Width>
__device__ __forceinline__ void prefill_nvfp4_word(const unsigned char* codes,
                                                  const unsigned char* scales,
                                                  int row, int k, __half* out) {
    static_assert(Width % 64 == 0);
    const auto word = common::load_vec<unsigned>(codes + (row * Width + k) / 2);
    const auto offset = common::nvfp4_scale_byte_offset(row, k / 16, Width);
    const auto scale = __float2half2_rn(common::decode_e4m3(scales[offset]));
    unsigned result[4];
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        const unsigned nibbles = word >> (16 * group);
        unsigned high = __byte_perm(0x3e3c3800u, 0x46444240u, nibbles & 0x7777u);
        high |= __byte_perm(nibbles << 4, nibbles, 0x5140) & 0x80808080u;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const unsigned bits = __byte_perm(0, high, pair == 0 ? 0x5040 : 0x7060);
            __half2_raw halves;
            halves.x = bits;
            halves.y = bits >> 16;
            // Each finite product is exact in binary16. Apply the bank divisor
            // only after the FP32 contraction, in prefill_rescale.
            const auto v = __hmul2(__half2(halves), scale);
            result[group * 2 + pair] = common::load_vec<unsigned>(&v);
        }
    }
    common::store_vec(out, make_uint4(result[0], result[1], result[2], result[3]));
}
