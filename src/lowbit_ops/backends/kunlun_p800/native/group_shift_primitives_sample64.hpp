#include "vector_scale_primitives_sample64.hpp"

namespace {
constexpr int group_count = rows / bank;
constexpr int calibration_k_scale = k_scale_base + slots*k_scale_bytes;
constexpr int group_scratch = row_state + 10*row_bytes;
static_assert(calibration_k_scale+k_scale_bytes <= k_factor_sram, "sample scales collide with K staging");

__device__ inline int bits(float value) {
    int result;
    __builtin_memcpy(&result,&value,sizeof(result));
    return result;
}

__device__ inline float from_bits(unsigned bits_value) {
    float result;
    __builtin_memcpy(&result,&bits_value,sizeof(result));
    return result;
}

template <bool shifted>
__device__ inline void scaled_score(int data, int k_coeff, const int* lo, const int* hi) {
    lock(vector_engine);
    ew_shape(bank,keys,keys);
    if (shifted) start_lut_exp();
    auto* const key_steps = reinterpret_cast<void*>(k_coeff);
    for (int col=0; col<rows; col+=bank) {
        if (shifted) __builtin_xpu_ew_cfg(lo[col/bank],7,hi[col/bank],14);
        auto* const group = reinterpret_cast<void*>(data+col*keys*sizeof(float));
        auto* const q = reinterpret_cast<void*>(q_scale_data+col*sizeof(float));
        __builtin_xpu_ewcoeff_cfg_vector(nullptr,nullptr,q,4);
        __builtin_xpu_dsmul(group,group,key_steps,0);
    }
    if (shifted) stop_lut_exp();
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

__device__ inline void sample_group_anchors(int* lo, int* hi, _global_ptr_ float* peak) {
    lock(vector_engine);
    reduce_rows(row_state,score_buffer,4);
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
    // Move one row-peak vector per wave to the scalar controller.
    // The same buffer is the final anchor output consumed by the merge.
    float samples[rows];
    dma_rect(store_engine,reinterpret_cast<uint64_t>(peak),row_state,row_bytes,1,0);
    __builtin_xpu_xfence();
    GM2LM(peak,samples,row_bytes);
    mfence_lm();
    for (int group=0; group<group_count; ++group) {
        const int first=group*bank;
        float minimum=samples[first];
        for (int lane=1; lane<bank; ++lane) {
            const float candidate=samples[first+lane];
            minimum=candidate < minimum ? candidate : minimum;
        }
        // In each row a visible sampled key has P >= 1/16.
        const float anchor=minimum+2.7725887222397812f;
        lo[group]=bits(-72.f+anchor);
        hi[group]=bits(55.875f+anchor);
        for (int lane=0; lane<bank; ++lane) samples[first+lane]=anchor;
    }
    mfence_lm();
    LM2GM(samples,peak,row_bytes);
    mfence_lm();
}
}
