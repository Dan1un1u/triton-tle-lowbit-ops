// Reduce two independent FP16 rows concurrently with the same four waves and one barrier.
#include "rms_dpp_partials.hip"

namespace {

__device__ __forceinline__ float wave_squares(const HalfVector<4>& values) {
    const auto a = __builtin_bit_cast(HalfPair, values.pairs[0]);
    const auto b = __builtin_bit_cast(HalfPair, values.pairs[1]);
    const auto c = __builtin_bit_cast(HalfPair, values.pairs[2]);
    const auto d = __builtin_bit_cast(HalfPair, values.pairs[3]);
    const float left = __builtin_amdgcn_fdot2(a, a, 0.0f, false);
    const float right = __builtin_amdgcn_fdot2(b, b, 0.0f, false);
    return __builtin_amdgcn_fdot2(c, c, left, false) + __builtin_amdgcn_fdot2(d, d, right, false);
}

__device__ __forceinline__ float normalize(const float (&parts)[4], float eps) {
    using Four = float __attribute__((ext_vector_type(4)));
    Four totals;
    __builtin_memcpy(&totals, parts, sizeof(totals));
    const float square_sum = (totals[0] + totals[1]) + (totals[2] + totals[3]);
    return __builtin_amdgcn_rsqf(__builtin_fmaf(square_sum, 1.0f / width, eps));
}

__device__ __forceinline__ HalfVector<4> apply_gain(
    const HalfVector<4>& value, const float (&converted)[8], const HalfVector<4>& gain, float inv
) {
    HalfVector<4> result;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 pair = j < 2 ? float2{converted[2 * j], converted[2 * j + 1]}
                                  : __half22float2(value.pairs[j]);
        const auto unit = __floats2half2_rn(pair.x * inv, pair.y * inv);
        result.pairs[j] = __hmul2(unit, gain.pairs[j]);
    }
    return result;
}

__device__ __forceinline__ unsigned row_offset(unsigned index) {
    return (index ^ ((index / 16) % 16)) * width;
}

template <int Distance, bool Copy, bool WideStore>
__global__ __launch_bounds__(256) void rms_two_live_rows(
    const __half* __restrict__ x, const __half* __restrict__ gamma,
    __half* __restrict__ y, float eps
) {
    const unsigned thread = threadIdx.x;
    const unsigned column = thread * 8;
    const unsigned block = blockIdx.x;
    const unsigned first_row = (block / Distance) * (2 * Distance) + block % Distance;
    const unsigned low = row_offset(first_row);
    const unsigned high = row_offset(first_row + Distance);

    const auto source = rms_buffer(x);
    const auto low_words = rms_raw_load(source, column * 2, low * 2, 2);
    const auto high_words = rms_raw_load(source, column * 2, high * 2, 2);
    HalfVector<4> a, b;
    __builtin_memcpy(&a, &low_words, sizeof(low_words));
    __builtin_memcpy(&b, &high_words, sizeof(high_words));
    if constexpr (!Copy) {
        const auto squares_a = wave_squares(a);
        const auto squares_b = wave_squares(b);
        float ca[8], cb[8];
        const auto sum_a = reduce_and_convert_two(squares_a, a, ca);
        const auto sum_b = reduce_and_convert_two(squares_b, b, cb);
        alignas(16) __shared__ float parts[2][4];
        if ((thread & 63) == 63) {
            parts[0][thread / 64] = sum_a;
            parts[1][thread / 64] = sum_b;
        }
        __syncthreads();
        const auto inverse_a = normalize(parts[0], eps);
        const auto inverse_b = normalize(parts[1], eps);
        const auto gain = read_samples<4, false>(gamma + column);
        a = apply_gain(a, ca, gain, inverse_a);
        b = apply_gain(b, cb, gain, inverse_b);
    }

    if constexpr (WideStore) {
        write_samples<4, true>(y + low + column, a);
        write_samples<4, true>(y + high + column, b);
    } else {
        const auto target = rms_buffer(y);
        rms_raw_store(__builtin_bit_cast(BufferWords, a), target, column * 2, low * 2, 2);
        rms_raw_store(__builtin_bit_cast(BufferWords, b), target, column * 2, high * 2, 2);
    }
}

template <int Distance, bool Copy = false, bool WideStore = false>
void launch(const __half* x, const __half* g, __half* y, float eps, hipStream_t stream) {
    constexpr unsigned reservation = Copy ? 7424 : 7168;
    rms_two_live_rows<Distance, Copy, WideStore><<<row_count / 2, 256, reservation, stream>>>(
        x, g, y, eps);
}

} // namespace

extern "C" int bw1000_rms_two_live_rows(const __half* x, const __half* g, __half* y,
                                        int n, float eps, hipStream_t stream, int mode) {
    const auto address = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                         reinterpret_cast<uintptr_t>(g);
    if (n != row_count || (address & 15) || (address >> 48))
        return hipErrorInvalidValue;
    switch (mode) {
        case 0: launch<1>(x, g, y, eps, stream); break;
        case 1: launch<16>(x, g, y, eps, stream); break;
        case 2: launch<4096>(x, g, y, eps, stream); break;
        case 3: launch<16, false, true>(x, g, y, eps, stream); break;
        case 4: launch<16, true>(x, g, y, eps, stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
