// Use independent VALU issue slots in the DPP reduction to compute the LDS address.
#include "rms_lds_join.hip"

namespace {

#define RMS_SLOT_DPP(PERM, MASK) \
    "v_add_f32_dpp %[sum], %[sum], %[sum] " PERM " row_mask:" MASK " bank_mask:0xf bound_ctrl:0\n\t"
#define RMS_SLOT_CONVERT(pair, lo, hi) \
    "v_cvt_f32_f16_e32 " lo ", " pair "\n\t" \
    "v_cvt_f32_f16_sdwa " hi ", " pair " dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1\n\t"
#define RMS_SLOT_HEAD \
    RMS_SLOT_CONVERT("%[a]", "%[a0]", "%[a1]") \
    RMS_SLOT_DPP("quad_perm:[1,0,3,2]", "0xf") \
    RMS_SLOT_CONVERT("%[b]", "%[b0]", "%[b1]") \
    RMS_SLOT_DPP("quad_perm:[2,3,0,1]", "0xf")
#define RMS_SLOT_OUTPUTS \
    [sum] "+&v"(sum), [a0] "=&v"(converted[0]), [a1] "=&v"(converted[1]), \
    [b0] "=&v"(converted[2]), [b1] "=&v"(converted[3]), [slot] "=&v"(slot)
#define RMS_SLOT_INPUTS [a] "v"(a), [b] "v"(b), [thread] "v"(thread)

template <bool Transposed>
__device__ __forceinline__ float reduce_with_slot(
    float sum, const HalfVector<4>& value, float (&converted)[8],
    unsigned thread, uint32_t& slot
) {
    const auto a = __builtin_bit_cast(uint32_t, value.pairs[0]);
    const auto b = __builtin_bit_cast(uint32_t, value.pairs[1]);
    if constexpr (Transposed) {
        uint32_t high;
        // Swap the two wave-index bits so LDS holds [p0, p2, p1, p3].
        asm(RMS_SLOT_HEAD
            "v_lshrrev_b32_e32 %[slot], 5, %[thread]\n\t"
            "v_and_b32_e32 %[slot], 4, %[slot]\n\t"
            RMS_SLOT_DPP("row_half_mirror", "0xf")
            "v_lshrrev_b32_e32 %[high], 3, %[thread]\n\t"
            "v_and_b32_e32 %[high], 8, %[high]\n\t"
            RMS_SLOT_DPP("row_mirror", "0xf")
            "v_or_b32_e32 %[slot], %[slot], %[high]\n\t"
            "s_nop 0\n\t"
            RMS_SLOT_DPP("row_bcast:15", "0xa")
            "s_nop 1\n\t"
            RMS_SLOT_DPP("row_bcast:31", "0xc")
            : RMS_SLOT_OUTPUTS, [high] "=&v"(high) : RMS_SLOT_INPUTS);
    } else {
        asm(RMS_SLOT_HEAD
            "v_lshrrev_b32_e32 %[slot], 4, %[thread]\n\t"
            "v_and_b32_e32 %[slot], 12, %[slot]\n\t"
            RMS_SLOT_DPP("row_half_mirror", "0xf")
            "s_nop 1\n\t"
            RMS_SLOT_DPP("row_mirror", "0xf")
            "s_nop 1\n\t"
            RMS_SLOT_DPP("row_bcast:15", "0xa")
            "s_nop 1\n\t"
            RMS_SLOT_DPP("row_bcast:31", "0xc")
            : RMS_SLOT_OUTPUTS : RMS_SLOT_INPUTS);
    }
    return sum;
}

#undef RMS_SLOT_INPUTS
#undef RMS_SLOT_OUTPUTS
#undef RMS_SLOT_HEAD
#undef RMS_SLOT_CONVERT
#undef RMS_SLOT_DPP

template <bool Transposed>
__global__ __launch_bounds__(256) void rms_lds_slots(
    const __half* __restrict__ input, const __half* __restrict__ gamma,
    __half* __restrict__ output, float eps
) {
    const auto thread = threadIdx.x;
    const unsigned column = thread * 8;
    const unsigned row = row_offset(blockIdx.x);
    const auto words = rms_raw_load(rms_buffer(input), column * 2, row * 2, 2);
    HalfVector<4> values;
    __builtin_memcpy(&values, &words, sizeof(values));
    float converted[8];
    uint32_t slot;
    const float part = reduce_with_slot<Transposed>(wave_squares(values), values, converted, thread, slot);

    alignas(16) __shared__ float partials[4];
    const auto base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(partials));
    write_from_wave_leader(base + slot, part);
    float inverse;
    if constexpr (Transposed) {
        using Four = float __attribute__((ext_vector_type(4)));
        Four total;
        __builtin_memcpy(&total, partials, sizeof(total));
        const float square_sum = (total[0] + total[2]) + (total[1] + total[3]);
        inverse = __builtin_amdgcn_rsqf(__builtin_fmaf(square_sum, 1.0f / width, eps));
    } else {
        inverse = normalize(partials, eps);
    }
    const auto gain = read_samples<4, false>(gamma + column);
    const auto result = apply_gain(values, converted, gain, inverse);
    const auto packed = __builtin_bit_cast(BufferWords, result);
    rms_raw_store(packed, rms_buffer(output), column * 2, row * 2, 2);
}

} // namespace

extern "C" int bw1000_rms_lds_slots(const __half* x, const __half* g, __half* y,
                                    int rows, float eps, hipStream_t stream, int mode) {
    const auto address = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                         reinterpret_cast<uintptr_t>(g);
    if (rows != row_count || (address & 15) || (address >> 48))
        return hipErrorInvalidValue;
    switch (mode) {
        case 0: rms_lds_slots<false><<<row_count, 256, 7168, stream>>>(x, g, y, eps); break;
        case 1: rms_lds_slots<true><<<row_count, 256, 7168, stream>>>(x, g, y, eps); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
