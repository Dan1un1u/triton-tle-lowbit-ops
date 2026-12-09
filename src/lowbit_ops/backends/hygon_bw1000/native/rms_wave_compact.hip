// Shorten the wave portion of one-row RMSNorm while retaining both FP16 roundings.
#include "rms_one_barrier.hip"
#include <type_traits>

namespace {

constexpr int width = 2048;
constexpr int row_count = 8192;

template <bool Fused>
__device__ __forceinline__ float broadcast_clean(float value) {
    float sum = value;
    if constexpr (Fused) {
        asm("s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(sum));
    } else {
        sum = reduce_row<16, true>(sum);
    }
    // The two intervening wait states cover the cross-lane VALU dependency.
    asm("s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0"
        : "+v"(sum));
    return sum;
}

template <bool UnsignedOffsets, bool Fused, bool FixedEps>
__global__ __launch_bounds__(256) void rms_wave_compact(
    const __half* __restrict__ input, const __half* __restrict__ gain,
    __half* __restrict__ output, float epsilon
) {
    constexpr int Pairs = 4, Waves = 4;
    using Index = std::conditional_t<UnsignedOffsets, unsigned int, int>;
    const unsigned lane = threadIdx.x % 64;
    const unsigned wave = threadIdx.x / 64;
    const Index column = threadIdx.x * 8;
    const Index index = blockIdx.x;
    const Index row = index ^ ((index / 32) % 32);
    const Index offset = row * width + column;
    const auto v = read_samples<Pairs, true>(input + offset);
    const auto a = __builtin_bit_cast(HalfPair, v.pairs[0]);
    const auto b = __builtin_bit_cast(HalfPair, v.pairs[1]);
    const auto c = __builtin_bit_cast(HalfPair, v.pairs[2]);
    const auto d = __builtin_bit_cast(HalfPair, v.pairs[3]);
    const float left = __builtin_amdgcn_fdot2(a, a, 0.0f, false);
    const float right = __builtin_amdgcn_fdot2(b, b, 0.0f, false);
    const float squares = __builtin_amdgcn_fdot2(c, c, left, false) + __builtin_amdgcn_fdot2(d, d, right, false);
    const float reduced = broadcast_clean<Fused>(squares);
    alignas(16) __shared__ float partial[Waves];
    if (lane == 63)
        partial[wave] = reduced;
    __syncthreads();
    using Four = float __attribute__((ext_vector_type(4)));
    Four totals;
    __builtin_memcpy(&totals, partial, sizeof(totals));
    const float sum = (totals[0] + totals[1]) + (totals[2] + totals[3]);
    const float den = __builtin_fmaf(sum, 1.0f/width, FixedEps ? 1.0e-6f : epsilon);
    const float inv = __builtin_amdgcn_rsqf(den);
    const auto w = read_samples<Pairs, false>(gain + column);
    HalfVector<Pairs> y;
    #pragma unroll
    for (int j = 0; j < Pairs; ++j) {
        const float2 x = __half22float2(v.pairs[j]);
        const auto unit = __floats2half2_rn(x.x * inv, x.y * inv);
        y.pairs[j] = __hmul2(unit, w.pairs[j]);
    }
    write_samples<Pairs, true>(output + offset, y);
}

template <bool UnsignedOffsets, bool Fused, bool FixedEps = false>
void launch_row(const __half* x, const __half* gain, __half* y, float eps, hipStream_t stream) {
    rms_wave_compact<UnsignedOffsets, Fused, FixedEps>
        <<<row_count, 256, 0, stream>>>(x, gain, y, eps);
}

} // namespace

extern "C" int bw1000_rms_wave_compact(const __half* x, const __half* gain, __half* y,
                                       int rows, float eps, hipStream_t stream, int config) {
    if (rows != row_count)
        return hipErrorInvalidValue;
    switch (config) {
        case 0: launch_row<false,false>(x,gain,y,eps,stream); break;
        case 1: launch_row<true,false>(x,gain,y,eps,stream); break;
        case 2: launch_row<false,true>(x,gain,y,eps,stream); break;
        case 3: launch_row<true,true>(x,gain,y,eps,stream); break;
        case 4:
            if (eps != 1.0e-6f)
                return hipErrorInvalidValue;
            launch_row<true,true,true>(x,gain,y,eps,stream);
            break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
