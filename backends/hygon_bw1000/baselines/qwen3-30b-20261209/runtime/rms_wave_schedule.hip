// Compare wave reduction and coalesced memory scheduling at the FP16 RMSNorm boundary.
#include "row_stream_ops.hip"

namespace {

template <int Pattern>
__device__ __forceinline__ float move_dpp(float value) {
    auto source = __builtin_bit_cast(int, value);
    auto target = __builtin_amdgcn_mov_dpp(source, Pattern, 0xf, 0xf, false);
    return __builtin_bit_cast(float, target);
}

template <int Lanes, bool Dpp>
__device__ __forceinline__ float reduce_row(float value) {
    if constexpr (Dpp) {
        value += move_dpp<0xb1>(value);  // quad_perm [1, 0, 3, 2]
        value += move_dpp<0x4e>(value);  // quad_perm [2, 3, 0, 1]
        value += move_dpp<0x141>(value); // row_half_mirror
        value += move_dpp<0x140>(value); // row_mirror
        if constexpr (Lanes >= 32)
            value += __shfl_xor(value, 16, Lanes);
        if constexpr (Lanes == 64)
            value += __shfl_xor(value, 32, Lanes);
    } else {
        #pragma unroll
        for (int offset = Lanes / 2; offset != 0; offset /= 2)
            value += __shfl_xor(value, offset, Lanes);
    }
    return value;
}

template <int Lanes, int Threads, int Vectors, bool Dpp, bool StreamOut, bool Skew, bool EarlyGain>
__global__ __launch_bounds__(Threads) void rms_scheduled(
    const __half* __restrict__ x, const __half* __restrict__ gain,
    __half* __restrict__ y, int rows, float eps
) {
    constexpr int width = 2048;
    constexpr int items = Vectors * 2;
    constexpr int segments = width / (items * Lanes);
    constexpr int rows_per_block = Threads / Lanes;
    const int lane = threadIdx.x % Lanes;
    const int group = threadIdx.x / Lanes;
    int block = blockIdx.x;
    if constexpr (Skew)
        block ^= (block / 16) % 16;
    const int row = block * rows_per_block + group;
    if (row >= rows)
        return;

    HalfVector<Vectors> samples[segments], gamma[segments];
    #pragma unroll
    for (int i = 0; i < segments; ++i)
        samples[i] = load_vector<Vectors>(x + row * width + (i * Lanes + lane) * items);
    if constexpr (EarlyGain) {
        #pragma unroll
        for (int i = 0; i < segments; ++i)
            gamma[i] = load_vector<Vectors>(gain + (i * Lanes + lane) * items);
    }
    float partial[4]{};
    #pragma unroll
    for (int i = 0; i < segments; ++i) {
        #pragma unroll
        for (int j = 0; j < Vectors; ++j) {
            HalfPair value;
            __builtin_memcpy(&value, &samples[i].pairs[j], sizeof(value));
            auto& sum = partial[(i * Vectors + j) % 4];
            sum = __builtin_amdgcn_fdot2(value, value, sum, false);
        }
    }
    const float local = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    const float inv = rsqrtf(reduce_row<Lanes, Dpp>(local) * (1.0f / width) + eps);
    const FloatPair factor{inv, inv};
    #pragma unroll
    for (int i = 0; i < segments; ++i) {
        const int base = (i * Lanes + lane) * items;
        if constexpr (!EarlyGain)
            gamma[i] = load_vector<Vectors>(gain + base);
        HalfVector<Vectors> result;
        #pragma unroll
        for (int j = 0; j < Vectors; ++j) {
            const float2 value = __half22float2(samples[i].pairs[j]);
            const FloatPair unit = FloatPair{value.x, value.y} * factor;
            result.pairs[j] = __hmul2(__floats2half2_rn(unit[0], unit[1]), gamma[i].pairs[j]);
        }
        write_samples<Vectors, StreamOut>(y + row * width + base, result);
    }
}

template <int Lanes, int Threads, int Vectors, bool Dpp, bool StreamOut = false, bool Skew = false,
          bool EarlyGain = false>
void launch_rms_schedule(const __half* x, const __half* gamma, __half* y,
                         int rows, float eps, hipStream_t stream) {
    constexpr int rows_per_block = Threads / Lanes;
    rms_scheduled<Lanes, Threads, Vectors, Dpp, StreamOut, Skew, EarlyGain>
        <<<rows / rows_per_block, Threads, 0, stream>>>(x, gamma, y, rows, eps);
}

}  // namespace

extern "C" int bw1000_rms_schedule(const __half* x, const __half* gain, __half* y,
                                  int rows, float eps, hipStream_t stream, int variant) {
    if (rows != 8192)
        return hipErrorInvalidValue;
    switch (variant) {
        case 0: launch_rms_schedule<32, 256, 4, false>(x, gain, y, rows, eps, stream); break;
        case 1: launch_rms_schedule<32, 256, 4, true>(x, gain, y, rows, eps, stream); break;
        case 2: launch_rms_schedule<32, 128, 4, true>(x, gain, y, rows, eps, stream); break;
        case 3: launch_rms_schedule<32, 128, 4, true, true>(x, gain, y, rows, eps, stream); break;
        case 4: launch_rms_schedule<32, 128, 4, true, true, true>(x, gain, y, rows, eps, stream); break;
        case 5: launch_rms_schedule<32, 128, 4, true, false, true, true>(x, gain, y, rows, eps, stream); break;
        case 6: launch_rms_schedule<16, 128, 4, true>(x, gain, y, rows, eps, stream); break;
        case 7: launch_rms_schedule<16, 64, 4, true, true>(x, gain, y, rows, eps, stream); break;
        case 8: launch_rms_schedule<64, 128, 4, true>(x, gain, y, rows, eps, stream); break;
        case 9: launch_rms_schedule<64, 256, 4, true, true, true, true>(x, gain, y, rows, eps, stream); break;
        case 10: launch_rms_schedule<32, 128, 2, true>(x, gain, y, rows, eps, stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
