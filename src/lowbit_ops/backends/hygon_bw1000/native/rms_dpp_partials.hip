// Use the DPP dependency slots for FP16-to-FP32 work needed by the output path.
#include "rms_issue_order.hip"

namespace {

#define RMS_CONVERT(pair, lo, hi) \
    "v_cvt_f32_f16_e32 " lo ", " pair "\n\t" \
    "v_cvt_f32_f16_sdwa " hi ", " pair " dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1\n\t"
#define RMS_ADD(PERM, MASK) \
    "v_add_f32_dpp %0, %0, %0 " PERM " row_mask:" MASK " bank_mask:0xf bound_ctrl:0\n\t"

__device__ __forceinline__ float reduce_and_convert(float sum, const HalfVector<4>& value, float (&out)[8]) {
    const auto a = __builtin_bit_cast(uint32_t, value.pairs[0]);
    const auto b = __builtin_bit_cast(uint32_t, value.pairs[1]);
    const auto c = __builtin_bit_cast(uint32_t, value.pairs[2]);
    const auto d = __builtin_bit_cast(uint32_t, value.pairs[3]);
    asm(RMS_CONVERT("%9", "%1", "%2")
        RMS_ADD("quad_perm:[1,0,3,2]", "0xf")
        RMS_CONVERT("%10", "%3", "%4")
        RMS_ADD("quad_perm:[2,3,0,1]", "0xf")
        RMS_CONVERT("%11", "%5", "%6")
        RMS_ADD("row_half_mirror", "0xf")
        RMS_CONVERT("%12", "%7", "%8")
        RMS_ADD("row_mirror", "0xf")
        "s_nop 1\n\t"
        RMS_ADD("row_bcast:15", "0xa")
        "s_nop 1\n\t"
        RMS_ADD("row_bcast:31", "0xc")
        : "+&v"(sum),
          "=&v"(out[0]), "=&v"(out[1]), "=&v"(out[2]), "=&v"(out[3]),
          "=&v"(out[4]), "=&v"(out[5]), "=&v"(out[6]), "=&v"(out[7])
        : "v"(a), "v"(b), "v"(c), "v"(d));
    return sum;
}


__device__ __forceinline__ float reduce_and_convert_two(float sum, const HalfVector<4>& value, float (&out)[8]) {
    const auto a = __builtin_bit_cast(uint32_t, value.pairs[0]);
    const auto b = __builtin_bit_cast(uint32_t, value.pairs[1]);
    asm(RMS_CONVERT("%5", "%1", "%2")
        RMS_ADD("quad_perm:[1,0,3,2]", "0xf")
        RMS_CONVERT("%6", "%3", "%4")
        RMS_ADD("quad_perm:[2,3,0,1]", "0xf")
        "s_nop 1\n\t"
        RMS_ADD("row_half_mirror", "0xf")
        "s_nop 1\n\t"
        RMS_ADD("row_mirror", "0xf")
        "s_nop 1\n\t"
        RMS_ADD("row_bcast:15", "0xa")
        "s_nop 1\n\t"
        RMS_ADD("row_bcast:31", "0xc")
        : "+&v"(sum), "=&v"(out[0]), "=&v"(out[1]), "=&v"(out[2]), "=&v"(out[3])
        : "v"(a), "v"(b));
    return sum;
}

#undef RMS_CONVERT
#undef RMS_ADD

template <int EarlyPairs>
__global__ __launch_bounds__(256) void rms_dpp_partials(
    const __half* __restrict__ x, const __half* __restrict__ gamma, __half* __restrict__ y, float eps
) {
    const unsigned thread = threadIdx.x;
    const unsigned column = thread * 8;
    const unsigned index = blockIdx.x;
    const unsigned row = (index ^ ((index / 32) % 32)) * width;
    const auto packed = rms_raw_load(rms_buffer(x), column * 2, row * 2, 2);
    HalfVector<4> values;
    __builtin_memcpy(&values, &packed, sizeof(packed));
    const auto a = __builtin_bit_cast(HalfPair, values.pairs[0]);
    const auto b = __builtin_bit_cast(HalfPair, values.pairs[1]);
    const auto c = __builtin_bit_cast(HalfPair, values.pairs[2]);
    const auto d = __builtin_bit_cast(HalfPair, values.pairs[3]);
    const float left = __builtin_amdgcn_fdot2(a, a, 0.0f, false);
    const float right = __builtin_amdgcn_fdot2(b, b, 0.0f, false);
    const float squares = __builtin_amdgcn_fdot2(c, c, left, false) +
                          __builtin_amdgcn_fdot2(d, d, right, false);
    float convert[8];
    float partial;
    if constexpr (EarlyPairs == 4)
        partial = reduce_and_convert(squares, values, convert);
    else if constexpr (EarlyPairs == 2)
        partial = reduce_and_convert_two(squares, values, convert);
    else
        partial = broadcast_clean<true>(squares);
    alignas(16) __shared__ float sums[4];
    if ((thread & 63) == 63)
        sums[thread / 64] = partial;
    __syncthreads();
    using Four = float __attribute__((ext_vector_type(4)));
    Four parts;
    __builtin_memcpy(&parts, sums, sizeof(parts));
    const float total = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    const float inverse = __builtin_amdgcn_rsqf(__builtin_fmaf(total, 1.0f / width, eps));
    const auto gain = read_samples<4, false>(gamma + column);
    HalfVector<4> result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 value;
        if (i < EarlyPairs)
            value = float2{convert[i * 2], convert[i * 2 + 1]};
        else
            value = __half22float2(values.pairs[i]);
        const auto unit = __floats2half2_rn(value.x * inverse, value.y * inverse);
        result.pairs[i] = __hmul2(unit, gain.pairs[i]);
    }
    write_samples<4, true>(y + row + column, result);
}

template <int EarlyPairs>
void time_trial(const __half* x, const __half* g, __half* y, float eps, hipStream_t stream,
                size_t reservation) {
    rms_dpp_partials<EarlyPairs><<<row_count, 256, reservation, stream>>>(x, g, y, eps);
}

} // namespace



extern "C" int bw1000_rms_dpp_partials(const __half* x, const __half* g, __half* y,
                                         int n, float eps, hipStream_t stream, int mode) {
    const auto address = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y);
    if (n != row_count || (address & 15) || (address >> 48))
        return hipErrorInvalidValue;
    switch (mode) {
        case 0: time_trial<0>(x, g, y, eps, stream, 0); break;
        case 1: time_trial<0>(x, g, y, eps, stream, 8192); break;
        case 2: time_trial<2>(x, g, y, eps, stream, 0); break;
        case 3: time_trial<2>(x, g, y, eps, stream, 8192); break;
        case 4: time_trial<4>(x, g, y, eps, stream, 8192); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" int bw1000_rms_cta_limit(int mode, int* blocks) {
    switch (mode) {
        case 0: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, rms_dpp_partials<0>, 256, 0);
        case 1: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, rms_dpp_partials<0>, 256, 8192);
        case 2: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, rms_dpp_partials<2>, 256, 0);
        case 3: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, rms_dpp_partials<2>, 256, 8192);
        case 4: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, rms_dpp_partials<4>, 256, 8192);
        default: return hipErrorInvalidValue;
    }
}