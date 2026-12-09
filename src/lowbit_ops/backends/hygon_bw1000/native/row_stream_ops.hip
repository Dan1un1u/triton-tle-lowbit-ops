// Test output and input cache policies without changing row-op numerics.
#include "native_row_ops.hip"

namespace {

using FloatPair = float __attribute__((ext_vector_type(2)));

template <int Pairs, bool Streaming>
__device__ __forceinline__ HalfVector<Pairs> read_samples(const __half* pointer) {
    if constexpr (!Streaming)
        return load_vector<Pairs>(pointer);
    else {
        using WordVector = unsigned int __attribute__((ext_vector_type(Pairs)));
        const auto raw = __builtin_nontemporal_load(reinterpret_cast<const WordVector*>(pointer));
        HalfVector<Pairs> result;
        __builtin_memcpy(&result, &raw, sizeof(result));
        return result;
    }
}

template <int Pairs, bool Streaming>
__device__ __forceinline__ void write_samples(__half* pointer, const HalfVector<Pairs>& value) {
    if constexpr (!Streaming)
        store_vector<Pairs>(pointer, value);
    else {
        using WordVector = unsigned int __attribute__((ext_vector_type(Pairs)));
        WordVector raw;
        __builtin_memcpy(&raw, &value, sizeof(raw));
        __builtin_nontemporal_store(raw, reinterpret_cast<WordVector*>(pointer));
    }
}

template <int Lanes, bool StreamRead, bool StreamWrite>
__global__ void rms_subwave(const __half* input, const __half* gain, __half* output, int rows, float eps) {
    constexpr int width = 2048;
    constexpr int items = 8;
    constexpr int iterations = width / (items * Lanes);
    const int lane = threadIdx.x % Lanes;
    const int row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    if (row >= rows)
        return;
    HalfVector<4> values[iterations];
    float lo = 0.0f, hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        const int base = (i * Lanes + lane) * items;
        values[i] = read_samples<4, StreamRead>(input + row * width + base);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            HalfPair pair;
            __builtin_memcpy(&pair, &values[i].pairs[j], sizeof(pair));
            if (j < 2)
                lo = __builtin_amdgcn_fdot2(pair, pair, lo, false);
            else
                hi = __builtin_amdgcn_fdot2(pair, pair, hi, false);
        }
    }
    float squares = lo + hi;
    #pragma unroll
    for (int x = Lanes / 2; x > 0; x /= 2)
        squares += __shfl_xor(squares, x, Lanes);
    const float inverse = rsqrtf(squares * (1.0f / width) + eps);
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        const int base = (i * Lanes + lane) * items;
        const auto gamma = load_vector<4>(gain + base);
        HalfVector<4> result;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 x = __half22float2(values[i].pairs[j]);
            const __half2 normalized = __floats2half2_rn(x.x * inverse, x.y * inverse);
            result.pairs[j] = __hmul2(normalized, gamma.pairs[j]);
        }
        write_samples<4, StreamWrite>(output + row * width + base, result);
    }
}

__device__ __forceinline__ __half2 swiglu_pair(__half2 gate, __half2 up) {
    const float2 g = __half22float2(gate);
    const float2 u = __half22float2(up);
    const FloatPair product = FloatPair{g.x,g.y} * FloatPair{u.x,u.y};
    const FloatPair exponent = FloatPair{g.x,g.y} * -1.4426950408889634f;
    const FloatPair exp_values{__builtin_amdgcn_exp2f(exponent[0]), __builtin_amdgcn_exp2f(exponent[1])};
    const FloatPair denominator = exp_values + 1.0f;
    const FloatPair reciprocal{__builtin_amdgcn_rcpf(denominator[0]), __builtin_amdgcn_rcpf(denominator[1])};
    const FloatPair result = product * reciprocal;
    return __floats2half2_rn(result[0], result[1]);
}

template <int Threads, int Pairs, int Iterations, bool StreamRead, bool StreamWrite>
__global__ void swiglu_stream(const __half* gate_up, __half* output, int rows) {
    constexpr int width = 768;
    constexpr int lanes = width / (Pairs * 2);
    const int offset = blockIdx.x * Threads * Iterations + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < Iterations; ++i) {
        const int vector = offset + i * Threads;
        if (vector >= rows * lanes)
            return;
        const auto* input = gate_up + (vector + vector / lanes * lanes) * (Pairs * 2);
        const auto gate = read_samples<Pairs, StreamRead>(input);
        const auto up = read_samples<Pairs, StreamRead>(input + width);
        HalfVector<Pairs> result;
        #pragma unroll
        for (int p = 0; p < Pairs; ++p)
            result.pairs[p] = swiglu_pair(gate.pairs[p], up.pairs[p]);
        write_samples<Pairs, StreamWrite>(output + vector * (Pairs * 2), result);
    }
}

template <int Lanes, bool Read, bool Write>
void launch_rms_subwave(const __half* x, const __half* g, __half* out, int rows, float eps, hipStream_t s) {
    constexpr int threads = 256;
    constexpr int cta_rows = threads / Lanes;
    rms_subwave<Lanes, Read, Write><<<(rows + cta_rows - 1) / cta_rows, threads, 0, s>>>(x, g, out, rows, eps);
}

template <int Threads, int Pairs, bool Read, bool Write>
void launch_swiglu_stream(const __half* x, __half* out, int rows, hipStream_t s) {
    constexpr int span = Threads * 4;
    const int vectors = rows * (768 / (Pairs * 2));
    swiglu_stream<Threads, Pairs, 4, Read, Write><<<(vectors + span - 1) / span, Threads, 0, s>>>(x, out, rows);
}

} // namespace

extern "C" int bw1000_rms_stream(const __half* x, const __half* gain, __half* out, int rows,
                                float eps, hipStream_t s, int variant) {
    switch (variant) {
        case 0: launch_rms_subwave<32,false,false>(x, gain, out, rows, eps, s); break;
        case 1: launch_rms_subwave<32,true,false>(x, gain, out, rows, eps, s); break;
        case 2: launch_rms_subwave<32,false,true>(x, gain, out, rows, eps, s); break;
        case 3: launch_rms_subwave<32,true,true>(x, gain, out, rows, eps, s); break;
        case 4: launch_rms_subwave<64,true,true>(x, gain, out, rows, eps, s); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" int bw1000_swiglu_stream(const __half* x, __half* out, int rows, hipStream_t s, int variant) {
    switch (variant) {
        case 0: launch_swiglu_stream<256,4,false,false>(x, out, rows, s); break;
        case 1: launch_swiglu_stream<256,4,true,false>(x, out, rows, s); break;
        case 2: launch_swiglu_stream<256,4,false,true>(x, out, rows, s); break;
        case 3: launch_swiglu_stream<256,4,true,true>(x, out, rows, s); break;
        case 4: launch_swiglu_stream<192,4,false,false>(x, out, rows, s); break;
        case 5: launch_swiglu_stream<192,4,true,true>(x, out, rows, s); break;
        case 6: launch_swiglu_stream<256,2,true,true>(x, out, rows, s); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
