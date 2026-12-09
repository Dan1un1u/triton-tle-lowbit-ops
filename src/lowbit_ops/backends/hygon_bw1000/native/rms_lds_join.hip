// Keep the LDS handoff ordered and compare the compiler barrier with an explicit wait.
#include "rms_two_live_rows.hip"

namespace {

enum class Join { Compiler, ExplicitWait, FixedLeader };

__device__ __forceinline__ void write_from_wave_leader(uint32_t lds_byte, float partial) {
    uint64_t saved, leader;
    asm volatile(
        "s_brev_b64 %1, 1\n\t"
        "s_and_saveexec_b64 %0, %1\n\t"
        "ds_write_b32 %2, %3\n\t"
        "s_mov_b64 exec, %0\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_barrier"
        : "=&s"(saved), "=&s"(leader) : "v"(lds_byte), "v"(partial) : "scc", "memory");
}

template <Join Handoff, bool FixedEpsilon>
__global__ __launch_bounds__(256) void rms_lds_join(
    const __half* __restrict__ input, const __half* __restrict__ gamma,
    __half* __restrict__ output, float eps
) {
    const auto thread = threadIdx.x;
    const auto wave = thread / 64;
    const unsigned column = thread * 8;
    const unsigned row = row_offset(blockIdx.x);
    const auto words = rms_raw_load(rms_buffer(input), column * 2, row * 2, 2);
    HalfVector<4> values;
    __builtin_memcpy(&values, &words, sizeof(values));
    float converted[8];
    const float part = reduce_and_convert_two(wave_squares(values), values, converted);

    alignas(16) __shared__ float partials[4];
    if constexpr (Handoff == Join::FixedLeader) {
        const auto address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(partials + wave));
        write_from_wave_leader(address, part);
    } else {
        if ((thread & 63) == 63)
            partials[wave] = part;
        if constexpr (Handoff == Join::ExplicitWait) {
            // All LDS writers have finished before any wave reads the four partial sums.
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        } else {
            __syncthreads();
        }
    }

    const float inverse = normalize(partials, FixedEpsilon ? 1.0e-6f : eps);
    const auto gain = read_samples<4, false>(gamma + column);
    const auto result = apply_gain(values, converted, gain, inverse);
    const auto packed = __builtin_bit_cast(BufferWords, result);
    rms_raw_store(packed, rms_buffer(output), column * 2, row * 2, 2);
}

template <Join Handoff, bool FixedEpsilon = false>
void launch_join(const __half* x, const __half* g, __half* y, float eps, hipStream_t stream) {
    rms_lds_join<Handoff, FixedEpsilon><<<row_count, 256, 7168, stream>>>(x, g, y, eps);
}

} // namespace

extern "C" int bw1000_rms_lds_join(const __half* x, const __half* g, __half* y,
                                   int rows, float eps, hipStream_t stream, int mode) {
    const auto address = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                         reinterpret_cast<uintptr_t>(g);
    if (rows != row_count || (address & 15) || (address >> 48) || (mode >= 3 && eps != 1.0e-6f))
        return hipErrorInvalidValue;
    switch (mode) {
        case 0: launch_join<Join::Compiler>(x, g, y, eps, stream); break;
        case 1: launch_join<Join::ExplicitWait>(x, g, y, eps, stream); break;
        case 2: launch_join<Join::FixedLeader>(x, g, y, eps, stream); break;
        case 3: launch_join<Join::Compiler, true>(x, g, y, eps, stream); break;
        case 4: launch_join<Join::ExplicitWait, true>(x, g, y, eps, stream); break;
        case 5: launch_join<Join::FixedLeader, true>(x, g, y, eps, stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
