// Consume existing slot-major INT8 cache pages in a matrix wave.
#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstdint>

namespace {

using namespace du::dumma;
using QTile = DUFragment<matrix_a, 16, 16, 32, signed char, row_major>;
using KTile = DUFragment<matrix_b, 16, 16, 32, signed char, col_major>;
using Score = DUFragment<accumulator, 16, 16, 32, int>;
using PTile = DUFragment<matrix_a, 16, 16, 16, __half, row_major>;
using VTile = DUFragment<matrix_b, 16, 16, 16, __half, col_major>;
using Numerator = DUFragment<accumulator, 16, 16, 16, float>;


// A positive FP16 exponent encodes four unsigned bytes as integer increments of 1024.
// Flipping each sign bit first maps a signed byte to code + 128.
using PackedHalfPair = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void expand_four(uint32_t packed, __half* expanded) {
    constexpr uint32_t exponent_bytes = 0x64646464U;
    constexpr uint32_t bias_bits = 0x64806480U;
    const uint32_t unsigned_bytes = packed ^ 0x80808080U;
    const uint32_t low_bits = __builtin_amdgcn_perm(exponent_bytes, unsigned_bytes, 0x04010400U);
    const uint32_t high_bits = __builtin_amdgcn_perm(exponent_bytes, unsigned_bytes, 0x04030402U);
    const auto bias = __builtin_bit_cast(PackedHalfPair, bias_bits);
    const auto low = __builtin_bit_cast(PackedHalfPair, low_bits) - bias;
    const auto high = __builtin_bit_cast(PackedHalfPair, high_bits) - bias;
    __builtin_memcpy(expanded, &low, sizeof(low));
    __builtin_memcpy(expanded + 2, &high, sizeof(high));
}

__global__ void check_packed_half_bytes(const uint32_t* input, __half* output, unsigned words) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < words)
        expand_four(input[index], output + 4 * index);
}

struct Operands {
    const int8_t *q, *k, *v;
    const float *qs, *ks, *vs;
    const int *table, *length;
    float *partial, *maximum, *mass;
    int pages, keys, splits, k_stride, v_stride, ks_stride, vs_stride;
    float scale;
};

template <class Fragment>
__device__ __forceinline__ Fragment read_int8(const int8_t* source, bool valid) {
    uint64_t word = 0;
    if (valid)
        __builtin_memcpy(&word, __builtin_assume_aligned(source, 8), sizeof(word));
    Fragment result;
    __builtin_memcpy(result.x, &word, sizeof(word));
    return result;
}

__device__ __forceinline__ float row_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 64));
    return fmaxf(x, __shfl_xor(x, 32, 64));
}

__device__ __forceinline__ float row_sum(float x) {
    x += __shfl_xor(x, 16, 64);
    return x + __shfl_xor(x, 32, 64);
}

template <int PagesPerPart, bool StageValue, bool PackedValue = false, bool PackedKey = false, bool PackedHalf = false, bool FullKLoad = false, bool FullQLoad = false>
__global__ void decode_page_wave(Operands inputs) {
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int row = lane % 16;
    const int group = lane / 16;
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int qrow = head * 8 + row;
    const int logical_page = split * PagesPerPart + wave;
    const int max_page = (inputs.keys + 63) / 64;
    const int physical = logical_page < max_page ? inputs.table[logical_page] : -1;
    const bool valid_page = physical >= 0 && physical < inputs.pages;
    const int valid = valid_page ? min(64, max(0, min(*inputs.length, inputs.keys) - logical_page * 64)) : 0;
    const int page = valid_page ? physical : 0;
    const int8_t* keys = inputs.k + page * inputs.k_stride + head * 128;
    const int8_t* packed_keys = inputs.k + page * inputs.k_stride + head * 8192;
    const int8_t* values = inputs.v + page * inputs.v_stride + head * 128;
    const uint32_t* value_words = reinterpret_cast<const uint32_t*>(inputs.v + page * inputs.v_stride + head * 8192);
    const float* ks = inputs.ks + page * inputs.ks_stride + head;
    const float* vs = inputs.vs + page * inputs.vs_stride + head;
    const float qs = row < 8 ? inputs.qs[qrow] * inputs.scale : 0.0f;

    // Four extra dwords per row skew the bank mapping between key groups.
    __shared__ uint4 stage[StageValue ? PagesPerPart * 64 * 9 : 1];
    if constexpr (StageValue) {
        #pragma unroll
        for (int offset = 0; offset < 512; offset += 64) {
            const int token = (offset + lane) / 8;
            const int col = lane % 8;
            uint4 word{0,0,0,0};
            if (token < valid)
                word = reinterpret_cast<const uint4*>(values + token * 512)[col];
            stage[(wave * 64 + token) * 9 + col] = word;
        }
        __syncthreads();
    }

    QTile query[4];
    const int safe_qrow = head * 8 + (row % 8);
    #pragma unroll
    for (int d = 0; d < 4; ++d)
        query[d] = read_int8<QTile>(inputs.q + safe_qrow * 128 + d * 32 + group * 8, FullQLoad || row < 8);

    float scores[4][4];
    float local_max = -INFINITY;
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        Score dot;
        du_fill_fragment(dot, 0);
        // Swap the two logical key subindices. The output registers then
        // already match the probability operand of the second matrix multiply.
        const int load_key = tile * 16 + (row % 4) * 4 + row / 4;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const auto* address = PackedKey ? packed_keys + ((tile * 4 + d) * 64 + lane) * 8
                                            : keys + load_key * 512 + d * 32 + group * 8;
            const auto key = read_int8<KTile>(address, FullKLoad || load_key < valid);
            du_mma_sync(dot, query[d], key, dot);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = tile * 16 + group * 4 + i;
            const float score = slot < valid ? static_cast<float>(dot.x[i]) * (qs * ks[slot * 4]) : -INFINITY;
            scores[tile][i] = score;
            local_max = fmaxf(local_max, score);
        }
    }
    const float largest = row_max(local_max);
    const float shift = largest == -INFINITY ? 0.0f : largest;
    float sum = 0.0f;
    PTile weights[4];
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __builtin_amdgcn_exp2f(scores[tile][i] - shift);
            const int slot = tile * 16 + group * 4 + i;
            const float scale = slot < valid ? vs[slot * 4] : 0.0f;
            weights[tile].x[i] = __float2half_rn(p * scale);
            sum += p;
        }
    }
    const float mass = row_sum(sum);

    Numerator output[8];
    #pragma unroll
    for (int col = 0; col < 8; ++col) {
        du_fill_fragment(output[col], 0.0f);
        const int channel = col * 16 + row;
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            VTile fragment;
            uint32_t packed = 0;
            if constexpr (PackedValue)
                packed = value_words[(tile * 8 + col) * 64 + lane];
            if constexpr (PackedValue && PackedHalf) {
                static_assert(sizeof(fragment.x) == 4 * sizeof(__half));
                expand_four(packed, fragment.x);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = tile * 16 + group * 4 + i;
                    int code;
                    if constexpr (PackedValue) {
                        code = static_cast<int8_t>(packed >> (i * 8));
                    } else if constexpr (StageValue) {
                        const auto* tile_values = reinterpret_cast<const int8_t*>(&stage[(wave * 64 + slot) * 9]);
                        code = tile_values[channel];
                    } else {
                        code = slot < valid ? values[slot * 512 + channel] : 0;
                    }
                    fragment.x[i] = __float2half_rn(static_cast<float>(code));
                }
            }
            du_mma_sync(output[col], weights[tile], fragment, output[col]);
        }
    }

    const int partial_row = qrow * inputs.splits + split;
    if constexpr (PagesPerPart == 2) {
        __shared__ float other[8][128];
        __shared__ float other_maxima[8], other_mass[8];
        if (wave == 1 && row < 8) {
            if (group == 0) {
                other_maxima[row] = largest;
                other_mass[row] = mass;
            }
            #pragma unroll
            for (int col = 0; col < 8; ++col)
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    other[row][col * 16 + group + i * 4] = output[col].x[i];
        }
        __syncthreads();
        if (wave == 0 && row < 8) {
            const float peak = fmaxf(largest, other_maxima[row]);
            const float safe = peak == -INFINITY ? 0.0f : peak;
            const float first = __builtin_amdgcn_exp2f(largest - safe);
            const float second = __builtin_amdgcn_exp2f(other_maxima[row] - safe);
            if (group == 0) {
                inputs.maximum[partial_row] = peak;
                inputs.mass[partial_row] = first * mass + second * other_mass[row];
            }
            #pragma unroll
            for (int col = 0; col < 8; ++col)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int channel = col * 16 + group + i * 4;
                    inputs.partial[partial_row * 128 + channel] = first * output[col].x[i] + second * other[row][channel];
                }
        }
    } else if constexpr (PagesPerPart >= 4) {
        // Each wave produces one page. After a CTA barrier, waves merge disjoint
        // output columns, so only one set of partials is written to global memory.
        __shared__ float page_num[PagesPerPart][8][128];
        __shared__ float page_peak[PagesPerPart][8], page_mass[PagesPerPart][8];
        if (row < 8) {
            if (group == 0) {
                page_peak[wave][row] = largest;
                page_mass[wave][row] = mass;
            }
            #pragma unroll
            for (int col = 0; col < 8; ++col)
                #pragma unroll
                for (int item = 0; item < 4; ++item)
                    page_num[wave][row][col * 16 + group + item * 4] = output[col].x[item];
        }
        __syncthreads();
        if (row < 8) {
            float peak = page_peak[0][row];
            #pragma unroll
            for (int part = 1; part < PagesPerPart; ++part)
                peak = fmaxf(peak, page_peak[part][row]);
            const float safe_peak = peak == -INFINITY ? 0.0f : peak;
            float scale[PagesPerPart];
            #pragma unroll
            for (int part = 0; part < PagesPerPart; ++part)
                scale[part] = __builtin_amdgcn_exp2f(page_peak[part][row] - safe_peak);
            if (wave == 0 && group == 0) {
                float total_mass = 0.0f;
                #pragma unroll
                for (int part = 0; part < PagesPerPart; ++part)
                    total_mass += scale[part] * page_mass[part][row];
                inputs.maximum[partial_row] = peak;
                inputs.mass[partial_row] = total_mass;
            }
            constexpr int width = 128 / PagesPerPart;
            #pragma unroll
            for (int col = 0; col < width / 16; ++col)
                #pragma unroll
                for (int item = 0; item < 4; ++item) {
                    const int channel = wave * width + col * 16 + group + item * 4;
                    float total = 0.0f;
                    #pragma unroll
                    for (int part = 0; part < PagesPerPart; ++part)
                        total += scale[part] * page_num[part][row][channel];
                    inputs.partial[partial_row * 128 + channel] = total;
                }
        }
    } else if (row < 8) {
        if (group == 0) {
            inputs.maximum[partial_row] = largest;
            inputs.mass[partial_row] = mass;
        }
        #pragma unroll
        for (int col = 0; col < 8; ++col)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                inputs.partial[partial_row * 128 + col * 16 + group + i * 4] = output[col].x[i];
    }
}

} // namespace

extern "C" int bw1000_decode_page_wave(
    const int8_t* q, const int8_t* k, const int8_t* v, const float* qs, const float* ks, const float* vs,
    const int* table, const int* length, float* partial, float* maximum, float* mass,
    int pages, int keys, int splits, int k_stride, int v_stride, int ks_stride, int vs_stride,
    float scale, hipStream_t stream, int page_group, int stage_value
) {
    if ((page_group != 1 && page_group != 2 && page_group != 4 && page_group != 8)
        || (page_group >= 4 && stage_value != 3)
        || splits != (keys + 64 * page_group - 1) / (64 * page_group))
        return hipErrorInvalidValue;
    const Operands args{q,k,v,qs,ks,vs,table,length,partial,maximum,mass,pages,keys,splits,
                        k_stride,v_stride,ks_stride,vs_stride,scale};
    const dim3 grid(splits, 4);
    if (stage_value == 7 && page_group == 2)
        decode_page_wave<2,false,true,true,true,true,true><<<grid,128,0,stream>>>(args);
    else if (stage_value == 6 && page_group == 2)
        decode_page_wave<2,false,true,true,true,false,true><<<grid,128,0,stream>>>(args);
    else if (stage_value == 5 && page_group == 2)
        decode_page_wave<2,false,true,true,true,true,false><<<grid,128,0,stream>>>(args);
    else if (stage_value == 4 && page_group == 2)
        decode_page_wave<2,false,true,true,true><<<grid,128,0,stream>>>(args);
    else if (page_group == 8)
        decode_page_wave<8,false,true,true><<<grid,512,0,stream>>>(args);
    else if (page_group == 4)
        decode_page_wave<4,false,true,true><<<grid,256,0,stream>>>(args);
    else if (stage_value == 3 && page_group == 1)
        decode_page_wave<1,false,true,true><<<grid,64,0,stream>>>(args);
    else if (stage_value == 3)
        decode_page_wave<2,false,true,true><<<grid,128,0,stream>>>(args);
    else if (stage_value == 2 && page_group == 1)
        decode_page_wave<1,false,true><<<grid,64,0,stream>>>(args);
    else if (stage_value == 2)
        decode_page_wave<2,false,true><<<grid,128,0,stream>>>(args);
    else if (page_group == 1 && stage_value)
        decode_page_wave<1,true><<<grid,64,0,stream>>>(args);
    else if (page_group == 1)
        decode_page_wave<1,false><<<grid,64,0,stream>>>(args);
    else if (stage_value)
        decode_page_wave<2,true><<<grid,128,0,stream>>>(args);
    else
        decode_page_wave<2,false><<<grid,128,0,stream>>>(args);
    return hipGetLastError();
}

extern "C" int bw1000_check_packed_half_bytes(const uint32_t* input, __half* output,
                                              unsigned words, hipStream_t stream) {
    if (words == 0)
        return hipSuccess;
    check_packed_half_bytes<<<(words + 255) / 256, 256, 0, stream>>>(input, output, words);
    return hipGetLastError();
}
