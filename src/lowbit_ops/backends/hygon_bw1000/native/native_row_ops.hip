// FP16 boundary probes for BW1000 RMSNorm and SwiGLU.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

template <int Pairs>
struct alignas(Pairs * sizeof(__half2)) HalfVector {
    __half2 pairs[Pairs];
};

template <int Pairs>
__device__ __forceinline__ HalfVector<Pairs> load_vector(const __half* pointer) {
    HalfVector<Pairs> vector;
    __builtin_memcpy(&vector, __builtin_assume_aligned(pointer, sizeof(vector)), sizeof(vector));
    return vector;
}

template <int Pairs>
__device__ __forceinline__ void store_vector(__half* pointer, const HalfVector<Pairs>& vector) {
    __builtin_memcpy(__builtin_assume_aligned(pointer, sizeof(vector)), &vector, sizeof(vector));
}

__device__ __forceinline__ float sum_wave(float value) {
    #pragma unroll
    for (int stride = 32; stride != 0; stride /= 2)
        value += __shfl_xor(value, stride, 64);
    return value;
}

template <int Waves, int Pairs, bool Dot2>
__global__ void rms_wave(const __half* __restrict__ x, const __half* __restrict__ gamma,
                         __half* __restrict__ output, int rows, float eps) {
    constexpr int width = 2048;
    constexpr int items = Pairs * 2;
    constexpr int iterations = width / (64 * items);
    const int lane = threadIdx.x % 64;
    const int row = blockIdx.x * Waves + threadIdx.x / 64;
    if (row >= rows)
        return;
    const __half* input_row = x + row * width;
    __half* output_row = output + row * width;
    HalfVector<Pairs> samples[iterations];
    float a = 0.0f, b = 0.0f;
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        samples[i] = load_vector<Pairs>(input_row + (i * 64 + lane) * items);
        #pragma unroll
        for (int j = 0; j < Pairs; ++j) {
#ifdef BW1000_RMS_DOT2
            if constexpr (Dot2) {
                HalfPair value;
                __builtin_memcpy(&value, &samples[i].pairs[j], sizeof(value));
                if (j % 2 == 0)
                    a = __builtin_amdgcn_fdot2(value, value, a, false);
                else
                    b = __builtin_amdgcn_fdot2(value, value, b, false);
            } else
#endif
            {
                const float2 value = __half22float2(samples[i].pairs[j]);
                a = __builtin_fmaf(value.x, value.x, a);
                b = __builtin_fmaf(value.y, value.y, b);
            }
        }
    }
    const float inv = rsqrtf(sum_wave(a + b) * (1.0f / width) + eps);
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        const int col = (i * 64 + lane) * items;
        const auto gain = load_vector<Pairs>(gamma + col);
        HalfVector<Pairs> result;
        #pragma unroll
        for (int j = 0; j < Pairs; ++j) {
            const float2 value = __half22float2(samples[i].pairs[j]);
            const __half2 unit = __floats2half2_rn(value.x * inv, value.y * inv);
            result.pairs[j] = __hmul2(unit, gain.pairs[j]);
        }
        store_vector(output_row + col, result);
    }
}

template <bool FastReciprocal>
__device__ __forceinline__ float silu_mul(float gate, float up) {
    const float denominator = 1.0f + __builtin_amdgcn_exp2f(gate * -1.4426950408889634f);
    if constexpr (FastReciprocal)
        return (gate * up) * __builtin_amdgcn_rcpf(denominator);
    return (gate * up) / denominator;
}

template <int Threads, int Pairs, int VectorIterations, bool FastReciprocal>
__global__ void swiglu_wave(const __half* __restrict__ x, __half* __restrict__ output, int rows) {
    constexpr int width = 768;
    constexpr int items = Pairs * 2;
    constexpr int vectors = width / items;
    const int first = blockIdx.x * Threads * VectorIterations + threadIdx.x;
    #pragma unroll
    for (int iteration = 0; iteration < VectorIterations; ++iteration) {
        const int idx = first + iteration * Threads;
        if (idx >= rows * vectors)
            return;
        const int row = idx / vectors;
        const int col = idx % vectors * items;
        const __half* gate_row = x + row * (2 * width) + col;
        const auto gate_values = load_vector<Pairs>(gate_row);
        const auto up_values = load_vector<Pairs>(gate_row + width);
        HalfVector<Pairs> result;
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) {
            const float2 gate = __half22float2(gate_values.pairs[i]);
            const float2 up = __half22float2(up_values.pairs[i]);
            result.pairs[i] = __floats2half2_rn(
                silu_mul<FastReciprocal>(gate.x, up.x), silu_mul<FastReciprocal>(gate.y, up.y));
        }
        store_vector(output + idx * items, result);
    }
}

template <int Waves, int Pairs, bool Dot2 = false>
void launch_rms(const __half* x, const __half* gamma, __half* out, int rows, float eps, hipStream_t stream) {
    rms_wave<Waves, Pairs, Dot2><<<(rows + Waves - 1) / Waves, Waves * 64, 0, stream>>>(
        x, gamma, out, rows, eps);
}

template <int Threads, int Pairs, int Iterations, bool FastReciprocal = false>
void launch_swiglu(const __half* x, __half* out, int rows, hipStream_t stream) {
    constexpr int vectors_per_block = Threads * Iterations;
    const int vectors = rows * (768 / (Pairs * 2));
    swiglu_wave<Threads, Pairs, Iterations, FastReciprocal>
        <<<(vectors + vectors_per_block - 1) / vectors_per_block, Threads, 0, stream>>>(x, out, rows);
}

} // namespace

extern "C" int bw1000_rms_wave(const __half* x, const __half* gamma, __half* out, int rows,
                               float eps, hipStream_t stream, int variant) {
    switch (variant) {
        case 0: launch_rms<4, 4>(x, gamma, out, rows, eps, stream); break;
        case 1: launch_rms<8, 4>(x, gamma, out, rows, eps, stream); break;
        case 2: launch_rms<4, 2>(x, gamma, out, rows, eps, stream); break;
        case 3: launch_rms<2, 4>(x, gamma, out, rows, eps, stream); break;
        case 4: launch_rms<1, 4>(x, gamma, out, rows, eps, stream); break;
        case 5: launch_rms<1, 2>(x, gamma, out, rows, eps, stream); break;
#ifdef BW1000_RMS_DOT2
        case 6: launch_rms<2, 4, true>(x, gamma, out, rows, eps, stream); break;
        case 7: launch_rms<1, 4, true>(x, gamma, out, rows, eps, stream); break;
        case 8: launch_rms<2, 2, true>(x, gamma, out, rows, eps, stream); break;
#endif
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" int bw1000_swiglu_wave(const __half* x, __half* out, int rows, hipStream_t stream, int variant) {
    switch (variant) {
        case 0: launch_swiglu<256, 4, 1>(x, out, rows, stream); break;
        case 1: launch_swiglu<256, 4, 2>(x, out, rows, stream); break;
        case 2: launch_swiglu<256, 4, 4>(x, out, rows, stream); break;
        case 3: launch_swiglu<256, 2, 2>(x, out, rows, stream); break;
        case 4: launch_swiglu<128, 4, 2>(x, out, rows, stream); break;
        case 5: launch_swiglu<256, 4, 2, true>(x, out, rows, stream); break;
        case 6: launch_swiglu<128, 4, 2, true>(x, out, rows, stream); break;
        case 7: launch_swiglu<128, 2, 4, true>(x, out, rows, stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" int bw1000_rms_dot2_supported() {
#ifdef BW1000_RMS_DOT2
    return 1;
#else
    return 0;
#endif
}
