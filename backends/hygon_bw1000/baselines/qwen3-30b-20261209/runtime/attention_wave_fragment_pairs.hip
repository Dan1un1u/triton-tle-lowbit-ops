// Try paired K depth and V column reads from LDS without changing paged storage.
#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace {

using namespace du::dumma;
using QFragment = DUFragment<matrix_a, 16, 16, 32, signed char, row_major>;
using KFragment = DUFragment<matrix_b, 16, 16, 32, signed char, col_major>;
using QKFragment = DUFragment<accumulator, 16, 16, 32, int>;
using PFragment = DUFragment<matrix_a, 16, 16, 16, __half, row_major>;
using VFragment = DUFragment<matrix_b, 16, 16, 16, __half, col_major>;
using OutFragment = DUFragment<accumulator, 16, 16, 16, float>;
using FloatPair = float __attribute__((ext_vector_type(2)));

enum class ScoreMask { Dynamic, CompletePrefix, CausalTail };

template <ScoreMask Mode>
using MaskMode = std::integral_constant<ScoreMask, Mode>;

struct alignas(8) Packed {
    uint32_t low;
    uint32_t high;
};

struct alignas(16) PackedPair {
    Packed first;
    Packed second;
};

__device__ __forceinline__ PackedPair read_fragment_pair(const Packed* source) {
    PackedPair pair;
    __builtin_memcpy(&pair, __builtin_assume_aligned(source, 16), sizeof(pair));
    return pair;
}

struct alignas(16) KeyScales {
    float item[4];
};

template <int Count, int Threads>
__device__ __forceinline__ void stage_16_bytes(Packed* destination, const Packed* source, int thread) {
    using Vector = uint32_t __attribute__((ext_vector_type(4)));
    static_assert(Count % (Threads * 2) == 0);
    auto* dst = reinterpret_cast<Vector*>(__builtin_assume_aligned(destination, 16));
    auto* src = reinterpret_cast<const Vector*>(__builtin_assume_aligned(source, 16));
    #pragma unroll
    for (int i = 0; i < Count / 2; i += Threads)
        dst[i + thread] = src[i + thread];
}

template <class Fragment>
__device__ __forceinline__ Fragment unpack(Packed tile) {
    Fragment fragment;
    __builtin_memcpy(fragment.x, &tile, sizeof(tile));
    return fragment;
}

__device__ __forceinline__ uint32_t pack_pair(float a, float b) {
    const __half2 fp = __floats2half2_rn(a, b);
    uint32_t raw;
    __builtin_memcpy(&raw, &fp, sizeof(raw));
    return raw;
}

template <bool PermutedKeys = false>
__device__ __forceinline__ PFragment probability_fragment(const float* score, int group) {
    // QK's four results are interleaved in the key axis. PV's four input values
    // are contiguous. Transpose the lane-group and register axes in two steps.
    Packed local{pack_pair(score[0], score[1]), pack_pair(score[2], score[3])};
    if constexpr (PermutedKeys)
        return unpack<PFragment>(local);
    const uint32_t other_low = __shfl_xor(local.low, 16, 64);
    const uint32_t other_high = __shfl_xor(local.high, 16, 64);
    if (group & 1) {
        local.low = (local.low & 0xffff0000U) | (other_low >> 16);
        local.high = (local.high & 0xffff0000U) | (other_high >> 16);
    } else {
        local.low = (local.low & 0x0000ffffU) | (other_low << 16);
        local.high = (local.high & 0x0000ffffU) | (other_high << 16);
    }
    const uint32_t crossed = __shfl_xor(group & 2 ? local.low : local.high, 32, 64);
    if (group & 2)
        local.low = crossed;
    else
        local.high = crossed;
    return unpack<PFragment>(local);
}

__device__ __forceinline__ float max_row(float value) {
    value = fmaxf(value, __shfl_xor(value, 16, 64));
    return fmaxf(value, __shfl_xor(value, 32, 64));
}

__device__ __forceinline__ float sum_row(float value) {
    value += __shfl_xor(value, 16, 64);
    return value + __shfl_xor(value, 32, 64);
}

__device__ __forceinline__ float exp2_wave(float value) {
    return __builtin_amdgcn_exp2f(value);
}

template <bool FactorQScale, bool PackedFloatMath, bool CachedCenter = false>
__device__ __forceinline__ void weights_for_fragment(
    const float* logits, float* probs, float q_scale, float shift) {
    if constexpr (PackedFloatMath) {
        const float scaled_shift = FactorQScale && !CachedCenter ? shift * q_scale : shift;
        const FloatPair shift_pair{-scaled_shift, -scaled_shift};
        const FloatPair scale_pair{q_scale, q_scale};
        #pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const FloatPair score{logits[i], logits[i + 1]};
            const FloatPair argument = FactorQScale
                ? __builtin_elementwise_fma(score, scale_pair, shift_pair) : score + shift_pair;
            probs[i] = exp2_wave(argument[0]);
            probs[i + 1] = exp2_wave(argument[1]);
        }
    } else {
        const float scaled_shift = FactorQScale && !CachedCenter ? shift * q_scale : shift;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float argument = FactorQScale
                ? __builtin_fmaf(logits[i], q_scale, -scaled_shift) : logits[i] - shift;
            probs[i] = exp2_wave(argument);
        }
    }
}

template <bool PackedFloatMath>
__device__ __forceinline__ void rescale_fragment(OutFragment& accumulator, float carry) {
    if constexpr (PackedFloatMath) {
        const FloatPair carry_pair{carry, carry};
        #pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const FloatPair value{accumulator.x[i], accumulator.x[i + 1]};
            const FloatPair scaled = value * carry_pair;
            accumulator.x[i] = scaled[0];
            accumulator.x[i + 1] = scaled[1];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            accumulator.x[i] *= carry;
    }
}

__device__ __forceinline__ float max_three(float a, float b, float c) {
    float result;
    asm("v_max3_f32 %0, %1, %2, %3" : "=v"(result) : "v"(a), "v"(b), "v"(c));
    return result;
}

template <bool CheckCausal, bool PackedKScale, bool FactorQScale, bool PermutedKeys, bool CheckValidity = true,
          bool ThreeInputMax = false, int ScaleLoad = 0, int QGroups, int KeyFragments>
__device__ __forceinline__ void collect_scores(
    const QKFragment (&scores)[QGroups], const float* scales, const float* query_scales,
    float (&logits)[QGroups][KeyFragments][4], float* local_max,
    int tile, int first_key, int group, int first_row, int history, const KeyScales& preloaded) {
    KeyScales packed_scale;
    if constexpr (ScaleLoad == 2) {
        packed_scale = preloaded;
    } else if constexpr (PackedKScale) {
        const int base = ScaleLoad == 1 ? tile * 16 : first_key;
        const float* address = scales + base + group * 4;
        __builtin_memcpy(&packed_scale, __builtin_assume_aligned(address, 16), sizeof(packed_scale));
    }
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        const int key = first_key + (PermutedKeys ? group * 4 + col : group + 4 * col);
        const float scale = PackedKScale ? packed_scale.item[col] : scales[key];
        const bool valid_key = !CheckValidity || scale >= 0.0f;
        #pragma unroll
        for (int x = 0; x < QGroups; ++x) {
            const int query_token = (first_row + x * 16) / 8;
            const bool visible = valid_key && (!CheckCausal || key <= history + query_token);
            const float factor = FactorQScale ? scale : query_scales[x] * scale;
            const float score = visible ? static_cast<float>(scores[x].x[col]) * factor : -INFINITY;
            logits[x][tile][col] = score;
            if constexpr (!ThreeInputMax)
                local_max[x] = fmaxf(local_max[x], score);
        }
    }
}

template <class Element, int Waves, int QGroups, int StageMask, int KeyFragments,
          bool SkipRescale, bool VoteBeforeShuffle, bool PackedKScale, bool FactorQScale,
          bool PackedFloatMath, bool PermutedKeys, int PipelineMode, bool SplitCausal,
          bool FullGeometry, bool LaneLocalMass, bool SteadyPrefix,
          int SplitTokens, bool ReverseQueries, bool SampleCycles, bool ThreeInputMax, bool SumTree, int ScaleLoad, bool JointVote, bool VectorKey, bool VectorValue, bool CachedCenter, bool PairKey, bool PairValue, bool ReverseKeys, bool TokenMajorQuery>
__global__ __launch_bounds__(Waves * 64) void attention_wave(
    const int8_t* __restrict__ q,
    const float* __restrict__ q_scale,
    const Packed* __restrict__ k,
    const float* __restrict__ k_scale,
    const Packed* __restrict__ v,
    Element* __restrict__ output,
    float* __restrict__ trace, const int* __restrict__ geometry,
    int q_rows, int keys, float log2_scale
) {
    constexpr int tile_tokens = 16 * KeyFragments;
    constexpr int q_tile = Waves * 16 * QGroups;
    constexpr int threads = Waves * 64;
    constexpr int k_tile_size = KeyFragments * 4 * 64;
    constexpr int v_tile_size = KeyFragments * 8 * 64;
    constexpr bool stage_k = (StageMask & 1) != 0;
    constexpr bool stage_v = (StageMask & 2) != 0;
    constexpr int v_offset = stage_k ? k_tile_size : 0;
    constexpr int slot_elements = v_offset + (stage_v ? v_tile_size : 0);
    constexpr bool double_buffer = PipelineMode != 0;
    constexpr bool prefetch = PipelineMode == 2;
    static_assert(!double_buffer || StageMask != 0);
    static_assert(SplitTokens == 0 || PipelineMode == 0);
    static_assert(!stage_k || k_tile_size % threads == 0);
    static_assert(!stage_v || v_tile_size % threads == 0);
    extern __shared__ Packed kv_tile[] __attribute__((aligned(16)));

    const int thread = threadIdx.x;
    const int wave = thread / 64;
    const int lane = thread % 64;
    const int row = lane % 16;
    const int group = lane / 16;
    const int head = blockIdx.y;
    const int q_block = ReverseQueries ? gridDim.x - blockIdx.x - 1 : blockIdx.x;
    const int first_row = q_block * q_tile + wave * 16 * QGroups + row;
    const int history = keys - q_rows / 8;
    const int causal_end = history + (q_block + 1) * q_tile / 8;
    const int start_key = SplitTokens ? blockIdx.z * SplitTokens : 0;
    const int upper = SplitTokens ? min(causal_end, start_key + SplitTokens) : causal_end;
    const int complete_prefix = history + q_block * q_tile / 8 + 1;
    const bool complete = FullGeometry && geometry != nullptr && geometry[0] == 1;
    const Packed* k_head = k + head * (keys / 16) * 4 * 64;
    const Packed* v_head = v + head * (keys / 16) * 8 * 64;

    QFragment q_fragment[QGroups][4];
    OutFragment accum[QGroups][8];
    float qs[QGroups], maximum[QGroups], sum[QGroups], scaled_center[QGroups]{};
    #pragma unroll
    for (int x = 0; x < QGroups; ++x) {
        const int q_row = first_row + x * 16;
        const int input_row = TokenMajorQuery
            ? (q_row / 8) * 32 + head * 8 + q_row % 8
            : head * q_rows + q_row;
        qs[x] = q_scale[input_row] * log2_scale;
        maximum[x] = -INFINITY;
        sum[x] = 0.0f;
        #pragma unroll
        for (int depth = 0; depth < 4; ++depth) {
            const int8_t* src = q + input_row * 128 + depth * 32 + group * 8;
            Packed fragment;
            __builtin_memcpy(&fragment, __builtin_assume_aligned(src, 8), sizeof(fragment));
            q_fragment[x][depth] = unpack<QFragment>(fragment);
        }
        #pragma unroll
        for (int col = 0; col < 8; ++col)
            du_fill_fragment(accum[x][col], 0.0f);
    }

    Packed next_k[stage_k ? k_tile_size / threads : 1];
    Packed next_v[stage_v ? v_tile_size / threads : 1];
    if constexpr (prefetch && stage_k) {
        #pragma unroll
        for (int j = 0; j < k_tile_size / threads; ++j)
            next_k[j] = k_head[thread + j * threads];
    }
    if constexpr (prefetch && stage_v) {
        #pragma unroll
        for (int j = 0; j < v_tile_size / threads; ++j)
            next_v[j] = v_head[thread + j * threads];
    }
    const auto consume = [&](int start, auto mask) {
        const bool sample = SampleCycles && trace && thread == 0 && head == 0
            && q_block % 64 == 0 && start % 1024 == 0;
        const uint64_t begin = sample ? clock64() : 0;
        const Packed* k_base = k_head + (start / 16) * 4 * 64;
        const Packed* v_base = v_head + (start / 16) * 8 * 64;
        Packed* staging = kv_tile;
        if constexpr (double_buffer)
            staging += ((start / tile_tokens) & 1) * slot_elements;
        if constexpr (stage_k) {
            if constexpr (VectorKey) {
                static_assert(!prefetch);
                stage_16_bytes<k_tile_size, threads>(staging, k_base, thread);
            } else {
                #pragma unroll
                for (int j = 0; j < k_tile_size / threads; ++j)
                    staging[thread + j * threads] = prefetch ? next_k[j] : k_base[thread + j * threads];
            }
            k_base = staging;
        }
        if constexpr (stage_v) {
            if constexpr (VectorValue) {
                static_assert(!prefetch);
                stage_16_bytes<v_tile_size, threads>(staging + v_offset, v_base, thread);
            } else {
                #pragma unroll
                for (int j = 0; j < v_tile_size / threads; ++j)
                    staging[v_offset + thread + j * threads] = prefetch ? next_v[j] : v_base[thread + j * threads];
            }
            v_base = staging + v_offset;
        }
        const float* scales = k_scale + head * keys;
        if constexpr (ScaleLoad == 1) {
            static_assert(StageMask == 3 && !double_buffer && PackedKScale);
            auto* staged_scales = reinterpret_cast<float*>(kv_tile + slot_elements);
            if (thread < tile_tokens)
                staged_scales[thread] = scales[start + thread];
            scales = staged_scales;
        }
        if constexpr (StageMask != 0)
            __syncthreads();
        if constexpr (prefetch) {
            if (start + tile_tokens < upper) {
                if constexpr (stage_k) {
                    const Packed* next = k_head + (start / 16 + KeyFragments) * 4 * 64;
                    #pragma unroll
                    for (int j = 0; j < k_tile_size / threads; ++j)
                        next_k[j] = next[thread + j * threads];
                }
                if constexpr (stage_v) {
                    const Packed* next = v_head + (start / 16 + KeyFragments) * 8 * 64;
                    #pragma unroll
                    for (int j = 0; j < v_tile_size / threads; ++j)
                        next_v[j] = next[thread + j * threads];
                }
            }
        }
        const uint64_t loaded = sample ? clock64() : 0;
        KeyScales early_scales[KeyFragments]{};
        if constexpr (ScaleLoad == 2) {
            static_assert(PackedKScale);
            #pragma unroll
            for (int tile = 0; tile < KeyFragments; ++tile) {
                const float* address = scales + start + tile * 16 + group * 4;
                __builtin_memcpy(&early_scales[tile], __builtin_assume_aligned(address, 16), sizeof(KeyScales));
            }
        }
        float logits[QGroups][KeyFragments][4];
        float local_max[QGroups];
        #pragma unroll
        for (int x = 0; x < QGroups; ++x)
            local_max[x] = -INFINITY;
        #pragma unroll
        for (int tile = 0; tile < KeyFragments; ++tile) {
            QKFragment scores[QGroups];
            #pragma unroll
            for (int x = 0; x < QGroups; ++x)
                du_fill_fragment(scores[x], 0);
            if constexpr (PairKey) {
                #pragma unroll
                for (int depth = 0; depth < 4; depth += 2) {
                    const auto pair = read_fragment_pair(k_base + (tile * 4 + depth) * 64 + lane * 2);
                    const auto kb1 = unpack<KFragment>(pair.first);
                    const auto kb2 = unpack<KFragment>(pair.second);
                    #pragma unroll
                    for (int x = 0; x < QGroups; ++x) {
                        du_mma_sync(scores[x], q_fragment[x][depth], kb1, scores[x]);
                        du_mma_sync(scores[x], q_fragment[x][depth + 1], kb2, scores[x]);
                    }
                }
            } else {
                #pragma unroll
                for (int depth = 0; depth < 4; ++depth) {
                    const auto kb = unpack<KFragment>(k_base[(tile * 4 + depth) * 64 + lane]);
                    #pragma unroll
                    for (int x = 0; x < QGroups; ++x)
                        du_mma_sync(scores[x], q_fragment[x][depth], kb, scores[x]);
                }
            }
            const int first_key = start + tile * 16;
            if constexpr (decltype(mask)::value == ScoreMask::CompletePrefix) {
                collect_scores<false, PackedKScale, FactorQScale, PermutedKeys, false, ThreeInputMax, ScaleLoad>(
                    scores, scales, qs, logits, local_max, tile, first_key, group, first_row, history, early_scales[tile]);
            } else if constexpr (decltype(mask)::value == ScoreMask::CausalTail) {
                collect_scores<true, PackedKScale, FactorQScale, PermutedKeys, false, ThreeInputMax, ScaleLoad>(
                    scores, scales, qs, logits, local_max, tile, first_key, group, first_row, history, early_scales[tile]);
            } else if (SplitCausal && start + tile_tokens <= complete_prefix) {
                if (complete) {
                    collect_scores<false, PackedKScale, FactorQScale, PermutedKeys, false, ThreeInputMax, ScaleLoad>(
                        scores, scales, qs, logits, local_max, tile, first_key, group, first_row, history, early_scales[tile]);
                } else {
                    collect_scores<false, PackedKScale, FactorQScale, PermutedKeys, true, ThreeInputMax, ScaleLoad>(
                        scores, scales, qs, logits, local_max, tile, first_key, group, first_row, history, early_scales[tile]);
                }
            } else {
                collect_scores<true, PackedKScale, FactorQScale, PermutedKeys, true, ThreeInputMax, ScaleLoad>(
                    scores, scales, qs, logits, local_max, tile, first_key, group, first_row, history, early_scales[tile]);
            }
        }
        if constexpr (ThreeInputMax) {
            #pragma unroll
            for (int x = 0; x < QGroups; ++x) {
                #pragma unroll
                for (int tile = 0; tile < KeyFragments; ++tile) {
                    const auto& score = logits[x][tile];
                    const float peak = max_three(score[0], score[1], score[2]);
                    local_max[x] = max_three(peak, score[3], local_max[x]);
                }
            }
        }
        const uint64_t scored = sample ? clock64() : 0;
        PFragment weights[QGroups][KeyFragments];
        bool any_change = false;
        if constexpr (JointVote) {
            bool change = false;
            #pragma unroll
            for (int x = 0; x < QGroups; ++x)
                change |= local_max[x] > maximum[x];
            any_change = __any(change);
        }
        if constexpr (CachedCenter) {
            static_assert(JointVote && FactorQScale && LaneLocalMass);
            if (any_change) {
                #pragma unroll
                for (int x = 0; x < QGroups; ++x) {
                    const float next = fmaxf(maximum[x], max_row(local_max[x]));
                    const float shift = next == -INFINITY ? 0.0f : next;
                    const float carry = exp2_wave((maximum[x] - shift) * qs[x]);
                    scaled_center[x] = shift * qs[x];
                    maximum[x] = next;
                    sum[x] *= carry;
                    #pragma unroll
                    for (int col = 0; col < 8; ++col)
                        rescale_fragment<PackedFloatMath>(accum[x][col], carry);
                }
            }
            #pragma unroll
            for (int x = 0; x < QGroups; ++x) {
                float local_sum = 0.0f;
                #pragma unroll
                for (int tile = 0; tile < KeyFragments; ++tile) {
                    float probs[4];
                    weights_for_fragment<FactorQScale, PackedFloatMath, true>(
                        logits[x][tile], probs, qs[x], scaled_center[x]);
                    local_sum += (probs[0] + probs[1]) + (probs[2] + probs[3]);
                    weights[x][tile] = probability_fragment<PermutedKeys>(probs, group);
                }
                sum[x] += local_sum;
            }
        } else {
        #pragma unroll
        for (int x = 0; x < QGroups; ++x) {
            float next = maximum[x];
            bool rescale;
            if constexpr (JointVote) {
                rescale = any_change;
                if (rescale)
                    next = fmaxf(maximum[x], max_row(local_max[x]));
            } else if constexpr (VoteBeforeShuffle) {
                // A lane-local peak above the running peak is the only way the
                // row maximum can change. All lanes agree before any shuffle.
                rescale = __any(local_max[x] > maximum[x]);
                if (rescale)
                    next = fmaxf(maximum[x], max_row(local_max[x]));
            } else {
                next = fmaxf(maximum[x], max_row(local_max[x]));
                rescale = !SkipRescale || __any(next != maximum[x]);
            }
            const float shift = next == -INFINITY ? 0.0f : next;
            float carry = 1.0f;
            // Use one vote per wave. If every row kept its previous maximum,
            // the old denominator and numerator already have the right scale.
            if (rescale) {
                const float change = maximum[x] - shift;
                carry = exp2_wave(FactorQScale ? change * qs[x] : change);
                #pragma unroll
                for (int col = 0; col < 8; ++col)
                    rescale_fragment<PackedFloatMath>(accum[x][col], carry);
            }
            maximum[x] = next;
            float local_sum = 0.0f;
            #pragma unroll
            for (int tile = 0; tile < KeyFragments; ++tile) {
                float probs[4];
                weights_for_fragment<FactorQScale, PackedFloatMath>(logits[x][tile], probs, qs[x], shift);
                if constexpr (SumTree)
                    local_sum += (probs[0] + probs[1]) + (probs[2] + probs[3]);
                else {
                    #pragma unroll
                    for (int col = 0; col < 4; ++col)
                        local_sum += probs[col];
                }
                weights[x][tile] = probability_fragment<PermutedKeys>(probs, group);
            }
            // All four groups in a row use the same carry. A lane can keep
            // its own contribution until the single reduction at writeback.
            sum[x] = sum[x] * carry + (LaneLocalMass ? local_sum : sum_row(local_sum));
        }
        }
        const uint64_t normalized = sample ? clock64() : 0;
        #pragma unroll
        for (int tile = 0; tile < KeyFragments; ++tile) {
            if constexpr (PairValue) {
                #pragma unroll
                for (int col = 0; col < 8; col += 2) {
                    const auto pair = read_fragment_pair(v_base + (tile * 8 + col) * 64 + lane * 2);
                    const auto vb1 = unpack<VFragment>(pair.first);
                    const auto vb2 = unpack<VFragment>(pair.second);
                    #pragma unroll
                    for (int x = 0; x < QGroups; ++x) {
                        du_mma_sync(accum[x][col], weights[x][tile], vb1, accum[x][col]);
                        du_mma_sync(accum[x][col + 1], weights[x][tile], vb2, accum[x][col + 1]);
                    }
                }
            } else {
                #pragma unroll
                for (int col = 0; col < 8; ++col) {
                    const auto vb = unpack<VFragment>(v_base[(tile * 8 + col) * 64 + lane]);
                    #pragma unroll
                    for (int x = 0; x < QGroups; ++x)
                        du_mma_sync(accum[x][col], weights[x][tile], vb, accum[x][col]);
                }
            }
        }
        // With two slots, the barrier at the start of the intervening tile
        // also proves that every wave has finished reading the reused slot.
        if constexpr (StageMask != 0 && !double_buffer)
            __syncthreads();
        if constexpr (SampleCycles) {
            if (sample) {
                const uint64_t finished = clock64();
                const int record = (q_block / 64 * (keys / 1024) + start / 1024) * 4;
                auto* cycles = reinterpret_cast<uint64_t*>(trace) + record;
                cycles[0] = loaded - begin;
                cycles[1] = scored - loaded;
                cycles[2] = normalized - scored;
                cycles[3] = finished - normalized;
            }
        }
    };
    if constexpr (ReverseKeys) {
        static_assert(PipelineMode == 0 && SplitTokens == 0);
        int start = ((upper - 1) / tile_tokens) * tile_tokens;
        if (complete) {
            const int prefix_end = (min(complete_prefix, upper) / tile_tokens) * tile_tokens;
            for (; start >= prefix_end; start -= tile_tokens)
                consume(start, MaskMode<ScoreMask::CausalTail>{});
            for (; start >= start_key; start -= tile_tokens)
                consume(start, MaskMode<ScoreMask::CompletePrefix>{});
        } else {
            for (; start >= start_key; start -= tile_tokens)
                consume(start, MaskMode<ScoreMask::Dynamic>{});
        }
    } else if constexpr (SteadyPrefix) {
        if (complete) {
            // Each of these loops is uniform across the CTA. Skip mask and
            // geometry branches inside every iteration of the long prefix.
            const int prefix_end = (min(complete_prefix, upper) / tile_tokens) * tile_tokens;
            int start = start_key;
            for (; start < prefix_end; start += tile_tokens)
                consume(start, MaskMode<ScoreMask::CompletePrefix>{});
            for (; start < upper; start += tile_tokens)
                consume(start, MaskMode<ScoreMask::CausalTail>{});
        } else {
            for (int start = start_key; start < upper; start += tile_tokens)
                consume(start, MaskMode<ScoreMask::Dynamic>{});
        }
    } else {
        for (int start = start_key; start < upper; start += tile_tokens)
            consume(start, MaskMode<ScoreMask::Dynamic>{});
    }

    #pragma unroll
    for (int x = 0; x < QGroups; ++x) {
        const int q_row = first_row + x * 16;
        const int offset = ((q_row / 8) * 32 + head * 8 + q_row % 8) * 128;
        const float mass = LaneLocalMass ? sum_row(sum[x]) : sum[x];
        if constexpr (SplitTokens != 0) {
            const size_t base = size_t(blockIdx.z) * q_rows * 4 * 128 + offset;
            auto* partial = reinterpret_cast<float*>(output);
            if (group == 0) {
                const size_t record = base / 128 * 2;
                trace[record] = FactorQScale ? maximum[x] * qs[x] : maximum[x];
                trace[record + 1] = mass;
            }
            #pragma unroll
            for (int col = 0; col < 8; ++col)
                #pragma unroll
                for (int value = 0; value < 4; ++value)
                    partial[base + col * 16 + group + value * 4] = accum[x][col].x[value];
        } else {
            const float inverse = 1.0f / fmaxf(mass, 1.0f);
            #pragma unroll
            for (int col = 0; col < 8; ++col)
                #pragma unroll
                for (int value = 0; value < 4; ++value)
                    output[offset + col * 16 + group + value * 4] = Element(accum[x][col].x[value] * inverse);
        }
        if (!SampleCycles && !SplitTokens && trace && group == 0) {
            const int record = offset / 128 * 4;
            trace[record] = FactorQScale ? maximum[x] * qs[x] : maximum[x];
            trace[record + 1] = mass;
            trace[record + 2] = accum[x][0].x[0];
            trace[record + 3] = qs[x];
        }
    }
}

template <class Element, int Waves, int QGroups, int StageMask, int Fragments,
          bool SkipRescale = false, bool VoteBeforeShuffle = false,
          bool PackedKScale = false, bool FactorQScale = false,
          bool PackedFloatMath = false, bool PermutedKeys = false,
          int PipelineMode = 0, bool SplitCausal = false,
          bool FullGeometry = false, bool LaneLocalMass = false, bool SteadyPrefix = false,
          int SplitTokens = 0, bool ReverseQueries = false, bool SampleCycles = false, bool ThreeInputMax = false, bool SumTree = false,
          int ScaleLoad = 0, bool JointVote = false, bool VectorKey = false, bool VectorValue = false, bool CachedCenter = false,
          bool PairKey = false, bool PairValue = false, bool ReverseKeys = false, bool TokenMajorQuery = false>
void dispatch(
    const int8_t* q, const float* qs, const Packed* k, const float* ks, const Packed* v,
    void* out, float* trace, int rows, int keys, float scale, hipStream_t stream, const int* geometry = nullptr
) {
    constexpr unsigned vectors = ((StageMask & 1) ? 4 : 0) + ((StageMask & 2) ? 8 : 0);
    constexpr unsigned scratch = Fragments * vectors * 64 * sizeof(Packed) * (PipelineMode == 0 ? 1 : 2)
        + (ScaleLoad == 1 ? Fragments * 16 * sizeof(float) : 0);
    const int partitions = SplitTokens == 0 ? 1 : (keys + SplitTokens - 1) / (SplitTokens ? SplitTokens : 1);
    attention_wave<Element, Waves, QGroups, StageMask, Fragments,
                   SkipRescale, VoteBeforeShuffle, PackedKScale, FactorQScale,
                   PackedFloatMath, PermutedKeys, PipelineMode, SplitCausal, FullGeometry, LaneLocalMass, SteadyPrefix,
                   SplitTokens, ReverseQueries, SampleCycles, ThreeInputMax, SumTree, ScaleLoad, JointVote, VectorKey, VectorValue, CachedCenter, PairKey, PairValue, ReverseKeys, TokenMajorQuery>
        <<<dim3(rows / (Waves * QGroups * 16), 4, partitions), dim3(Waves * 64), scratch, stream>>>(
            q, qs, k, ks, v, static_cast<Element*>(out), trace, geometry, rows, keys, scale);
}

template <class Element>
void run_schedule(const int8_t* q, const float* qs, const Packed* k, const float* ks, const Packed* v,
                  void* out, float* trace, const int* geometry, int rows, int keys, float scale,
                  hipStream_t stream, int variant) {
    if (variant == 118)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, true, false, false>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
    else if (variant == 119)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, false, true, false>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
    else if (variant == 120)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, true, true, false>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
    else if (variant == 121)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, false, false, true>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
    else if (variant == 122)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, true, true, true>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
    else if (variant == 123)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, false, true, true>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
    else if (variant == 124)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, false, false, false, true>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
    else if (variant == 125)
        dispatch<Element, 4, 2, 3, 2, true, false, true, true, true, true, 0, true, true, true,
                 true, 0, true, false, true, true, 1, true, true, true, true, false, true, true, true>(
            q, qs, k, ks, v, out, trace, rows, keys, scale, stream, geometry);
}

}  // namespace

extern "C" int bw1000_attention_wave(const int8_t*, const float*, const Packed*, const float*, const Packed*,
                                      void*, float*, int, int, float, hipStream_t, int, int) {
    return hipErrorInvalidValue;
}

extern "C" int bw1000_attention_wave_geometry(
    const int* geometry, const int8_t* q, const float* qs, const Packed* k, const float* ks, const Packed* v,
    void* out, float* trace, int rows, int keys, float log2_scale, hipStream_t stream, int variant, int bf16) {
    if (rows != 8192 * 8 || keys < 8192 || keys > 32768 || keys % 1024
            || variant < 118 || variant > 125)
        return hipErrorInvalidValue;
    if (bf16)
        run_schedule<__hip_bfloat16>(q, qs, k, ks, v, out, trace, geometry, rows, keys, log2_scale, stream, variant);
    else
        run_schedule<__half>(q, qs, k, ks, v, out, trace, geometry, rows, keys, log2_scale, stream, variant);
    return hipGetLastError();
}

