// Pair independent four-wave rows into one workgroup while keeping the same wave budget.
#include "rms_lds_slots.hip"

namespace {

__device__ __forceinline__ void write_from_full_wave(uint32_t lds_byte, float partial) {
    // These kernels launch full waves, with every lane reaching this point.
    asm volatile(
        "s_brev_b64 exec, 1\n\t"
        "ds_write_b32 %0, %1\n\t"
        "s_mov_b64 exec, -1\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_barrier"
        :: "v"(lds_byte), "v"(partial) : "memory");
}

template <unsigned RowsPerBlock, bool FullWaveMask>
__global__ __launch_bounds__(RowsPerBlock * 256) void rms_lds_ctas(
    const __half* __restrict__ input, const __half* __restrict__ gamma,
    __half* __restrict__ output, float eps
) {
    const auto thread = threadIdx.x;
    const unsigned row_in_group = thread / 256;
    const unsigned column = (thread & 255) * 8;
    const unsigned index = blockIdx.x * RowsPerBlock + row_in_group;
    unsigned row = row_offset(index);
    if constexpr (RowsPerBlock > 1)
        row = __builtin_amdgcn_readfirstlane(row);
    const auto words = rms_raw_load(rms_buffer(input), column * 2, row * 2, 2);
    HalfVector<4> values;
    __builtin_memcpy(&values, &words, sizeof(values));
    float converted[8];
    uint32_t slot;
    const float part = reduce_with_slot<false>(wave_squares(values), values, converted, thread, slot);

    alignas(16) __shared__ float partials[RowsPerBlock][4];
    auto& sums = partials[row_in_group];
    const auto base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sums));
    if constexpr (FullWaveMask)
        write_from_full_wave(base + slot, part);
    else
        write_from_wave_leader(base + slot, part);
    const float inverse = normalize(sums, eps);
    const auto gain = read_samples<4, false>(gamma + column);
    const auto result = apply_gain(values, converted, gain, inverse);
    const auto packed = __builtin_bit_cast(BufferWords, result);
    rms_raw_store(packed, rms_buffer(output), column * 2, row * 2, 2);
}

template <unsigned RowsPerBlock, bool FullWaveMask = false>
void launch_ctas(const __half* x, const __half* g, __half* y, float eps, hipStream_t stream) {
    // Scale LDS reservation with the group size so eight four-wave rows can reside per CU.
    rms_lds_ctas<RowsPerBlock, FullWaveMask><<<row_count / RowsPerBlock, RowsPerBlock * 256,
                                             7168 * RowsPerBlock, stream>>>(x, g, y, eps);
}

} // namespace

extern "C" int bw1000_rms_lds_ctas(const __half* x, const __half* g, __half* y,
                                   int rows, float eps, hipStream_t stream, int mode) {
    const auto address = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                         reinterpret_cast<uintptr_t>(g);
    if (rows != row_count || (address & 15) || (address >> 48))
        return hipErrorInvalidValue;
    switch (mode) {
        case 0: launch_ctas<1>(x, g, y, eps, stream); break;
        case 1: launch_ctas<2>(x, g, y, eps, stream); break;
        case 2: launch_ctas<1, true>(x, g, y, eps, stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
