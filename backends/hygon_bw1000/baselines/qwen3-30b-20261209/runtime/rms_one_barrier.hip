// Measure one shared reduction barrier and FlagTree's measured HCU cache flags.
#include "rms_wave_schedule.hip"

namespace {

using VectorWords = unsigned int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ HalfVector<4> unpack_words(VectorWords words) {
    return __builtin_bit_cast(HalfVector<4>, words);
}

__device__ __forceinline__ HalfVector<4> load_cg(const __half* address) {
    VectorWords words;
    asm volatile(
        "global_load_dwordx4 %0, %1, off glc slc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(words) : "v"(reinterpret_cast<uint64_t>(address)) : "memory"
    );
    return unpack_words(words);
}

__device__ __forceinline__ void load_both(const __half* source, const __half* gain,
                                         HalfVector<4>& activation, HalfVector<4>& gamma) {
    VectorWords a, g;
    asm volatile(
        "global_load_dwordx4 %0, %2, off glc slc\n\t"
        "global_load_dwordx4 %1, %3, off\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(a), "=&v"(g)
        : "v"(reinterpret_cast<uint64_t>(source)), "v"(reinterpret_cast<uint64_t>(gain)) : "memory"
    );
    activation = unpack_words(a);
    gamma = unpack_words(g);
}

__device__ __forceinline__ void store_cs(__half* address, HalfVector<4> value) {
    const auto words = __builtin_bit_cast(VectorWords, value);
    asm volatile("global_store_dwordx4 %0, %1, off glc slc"
                 :: "v"(reinterpret_cast<uint64_t>(address)), "v"(words) : "memory");
}

template <bool EarlyGain, bool ExplicitCache, int Skew, int RowStep, bool Copy>
__global__ __launch_bounds__(256) void rms_one_barrier(
    const __half* __restrict__ x, const __half* __restrict__ gain,
    __half* __restrict__ y, float eps
) {
    constexpr int width = 2048;
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    int row = (blockIdx.x * RowStep) & 8191;
    if constexpr (Skew > 0)
        row ^= (row / Skew) % Skew;
    const __half* input = x + row * width + threadIdx.x * 8;
    const __half* gain_ptr = gain + threadIdx.x * 8;
    __half* output = y + row * width + threadIdx.x * 8;
    HalfVector<4> activation, gamma;
    if constexpr (ExplicitCache && EarlyGain && !Copy)
        load_both(input, gain_ptr, activation, gamma);
    else if constexpr (ExplicitCache)
        activation = load_cg(input);
    else
        activation = read_samples<4, true>(input);

    HalfVector<4> result;
    if constexpr (Copy) {
        result = activation;
    } else {
        if constexpr (EarlyGain && !ExplicitCache)
            gamma = load_vector<4>(gain_ptr);
        const auto a = __builtin_bit_cast(HalfPair, activation.pairs[0]);
        const auto b = __builtin_bit_cast(HalfPair, activation.pairs[1]);
        const auto c = __builtin_bit_cast(HalfPair, activation.pairs[2]);
        const auto d = __builtin_bit_cast(HalfPair, activation.pairs[3]);
        const float s0 = __builtin_amdgcn_fdot2(a, a, 0.0f, false);
        const float s1 = __builtin_amdgcn_fdot2(c, c, 0.0f, false);
        const float square = __builtin_amdgcn_fdot2(b, b, s0, false) + __builtin_amdgcn_fdot2(d, d, s1, false);
        const float partial = reduce_row<64, true>(square);
        __shared__ float waves[4];
        if (lane == 0)
            waves[wave] = partial;
        __syncthreads();
        const float sum = (waves[0] + waves[1]) + (waves[2] + waves[3]);
        const float inverse = rsqrtf(sum * (1.0f / width) + eps);
        if constexpr (!EarlyGain)
            gamma = load_vector<4>(gain_ptr);
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 v = __half22float2(activation.pairs[pair]);
            const __half2 unit = __floats2half2_rn(v.x * inverse, v.y * inverse);
            result.pairs[pair] = __hmul2(unit, gamma.pairs[pair]);
        }
    }
    if constexpr (ExplicitCache)
        store_cs(output, result);
    else
        write_samples<4, true>(output, result);
}

}  // namespace

extern "C" int bw1000_rms_one_barrier(const __half* x, const __half* gain, __half* y,
                                     int rows, float eps, hipStream_t stream, int config) {
    if (rows != 8192)
        return hipErrorInvalidValue;
    switch (config) {
        case 0: rms_one_barrier<false, true, 16, 1, false><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        case 1: rms_one_barrier<true, true, 16, 1, false><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        case 2: rms_one_barrier<true, true, 32, 1, false><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        case 3: rms_one_barrier<true, true, 16, 3, false><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        case 4: rms_one_barrier<false, false, 16, 1, false><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        case 5: rms_one_barrier<true, false, 16, 1, false><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        case 6: rms_one_barrier<false, true, 16, 1, true><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        case 7: rms_one_barrier<false, false, 16, 1, true><<<rows, 256, 0, stream>>>(x, gain, y, eps); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
