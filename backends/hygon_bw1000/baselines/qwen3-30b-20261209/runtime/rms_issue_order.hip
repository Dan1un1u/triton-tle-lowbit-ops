// Use the same row arithmetic with a single byte offset for both streaming transfers.
#include "rms_wave_compact.hip"

namespace {

using BufferWords = uint32_t __attribute__((ext_vector_type(4)));

extern "C" __device__ BufferWords rms_raw_load(BufferWords, int, int, int)
    __asm__("llvm.amdgcn.raw.buffer.load.v4i32");
extern "C" __device__ void rms_raw_store(BufferWords, BufferWords, int, int, int)
    __asm__("llvm.amdgcn.raw.buffer.store.v4i32");

__device__ __forceinline__ BufferWords rms_buffer(const void* ptr) {
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    constexpr auto byte_size = uint32_t(row_count) * width * sizeof(__half);
    return BufferWords{uint32_t(address), uint32_t((address >> 32) & 0xffff),
                       uint32_t(byte_size), 0x00027000U};
}

template <bool BufferRead, bool BufferWrite, bool ScalarLDSAdd, int GainPhase, int ReadPolicy>
__global__ __launch_bounds__(256) void rms_issue_order(
    const __half* __restrict__ input, const __half* __restrict__ gain,
    __half* __restrict__ output, float epsilon
) {
    const unsigned thread = threadIdx.x;
    const unsigned column = thread * 8;
    const unsigned row = blockIdx.x ^ ((blockIdx.x / 32) % 32);
    const unsigned row_offset = row * width;
    const unsigned offset = row_offset + column;
    HalfVector<4> values, weights;
    if constexpr (BufferRead) {
        const auto raw = rms_raw_load(rms_buffer(input), column * 2, row_offset * 2, ReadPolicy);
        __builtin_memcpy(&values, &raw, sizeof(raw));
    } else {
        values = read_samples<4, true>(input + offset);
    }

    if constexpr (GainPhase == 1) {
        weights = read_samples<4, false>(gain + column);
        asm volatile("" ::: "memory");
    }
    const auto a = __builtin_bit_cast(HalfPair, values.pairs[0]);
    const auto b = __builtin_bit_cast(HalfPair, values.pairs[1]);
    const auto c = __builtin_bit_cast(HalfPair, values.pairs[2]);
    const auto d = __builtin_bit_cast(HalfPair, values.pairs[3]);
    const float left = __builtin_amdgcn_fdot2(a, a, 0.0f, false);
    const float right = __builtin_amdgcn_fdot2(b, b, 0.0f, false);
    const float squares = __builtin_amdgcn_fdot2(c, c, left, false) +
                          __builtin_amdgcn_fdot2(d, d, right, false);
    const float reduced = broadcast_clean<true>(squares);
    alignas(16) __shared__ float partial[4];
    if ((thread & 63) == 63)
        partial[thread >> 6] = reduced;
    if constexpr (GainPhase == 2) {
        weights = read_samples<4, false>(gain + column);
        asm volatile("" ::: "memory");
    }
    __syncthreads();
    using FloatFour = float __attribute__((ext_vector_type(4)));
    FloatFour totals;
    __builtin_memcpy(&totals, partial, sizeof(totals));
    float sum;
    if constexpr (ScalarLDSAdd) {
        float first, second;
        asm("v_add_f32_e32 %0, %3, %4\n\t"
            "v_add_f32_e32 %1, %5, %6\n\t"
            "v_add_f32_e32 %2, %0, %1"
            : "=&v"(first), "=&v"(second), "=v"(sum)
            : "v"(totals[0]), "v"(totals[1]), "v"(totals[2]), "v"(totals[3]));
    } else {
        sum = (totals[0] + totals[1]) + (totals[2] + totals[3]);
    }
    const float inv = __builtin_amdgcn_rsqf(__builtin_fmaf(sum, 1.0f / width, epsilon));
    if constexpr (GainPhase == 0) weights = read_samples<4, false>(gain + column);
    HalfVector<4> result;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 value = __half22float2(values.pairs[j]);
        const auto unit = __floats2half2_rn(value.x * inv, value.y * inv);
        result.pairs[j] = __hmul2(unit, weights.pairs[j]);
    }
    if constexpr (BufferWrite) {
        BufferWords raw;
        __builtin_memcpy(&raw, &result, sizeof(raw));
        rms_raw_store(raw, rms_buffer(output), column * 2, row_offset * 2, 3);
    } else {
        write_samples<4, true>(output + offset, result);
    }
}

template <bool BufferRead, bool BufferWrite, bool ScalarLDSAdd, int GainPhase, int ReadPolicy = 3>
void run_rows(const __half* x, const __half* g, __half* y, float eps, hipStream_t stream, size_t reservation) {
    rms_issue_order<BufferRead, BufferWrite, ScalarLDSAdd, GainPhase, ReadPolicy>
        <<<row_count, 256, reservation, stream>>>(x, g, y, eps);
}

} // namespace

extern "C" int bw1000_rms_issue_order(const __half* x, const __half* gain, __half* y,
                                    int rows, float eps, hipStream_t stream, int config) {
    const auto x_address = reinterpret_cast<uintptr_t>(x);
    const auto y_address = reinterpret_cast<uintptr_t>(y);
    if (rows != row_count || ((x_address | y_address) & 15) || ((x_address | y_address) >> 48))
        return hipErrorInvalidValue;
    const size_t reservation = (config & 8) ? 8192 : 0;
    switch (config & 7) {
        case 0: run_rows<true, false, false, 0>(x, gain, y, eps, stream, reservation); break;
        case 1: run_rows<true, false, false, 1>(x, gain, y, eps, stream, reservation); break;
        case 2: run_rows<true, false, false, 2>(x, gain, y, eps, stream, reservation); break;
        case 3: run_rows<true, false, false, 0, 1>(x, gain, y, eps, stream, reservation); break;
        case 4: run_rows<true, false, false, 0, 2>(x, gain, y, eps, stream, reservation); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
