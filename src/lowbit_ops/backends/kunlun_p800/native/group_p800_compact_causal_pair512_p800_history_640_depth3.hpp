#include "vector_p800_compact_causal_pair512_p800_history_640_depth3.hpp"

namespace {
constexpr int group_count = rows / bank;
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
__device__ inline void scaled_score(int data, int k_coeff, const int* lo, const int* hi, int q_part) {
    lock(vector_engine);
    ew_shape(bank,keys,keys);
    if (shifted) start_lut_exp();
    auto* const key_steps = reinterpret_cast<void*>(k_coeff);
    for (int col=0; col<rows; col+=bank) {
        if (shifted) __builtin_xpu_ew_cfg(lo[col/bank],7,hi[col/bank],14);
        auto* const group = reinterpret_cast<void*>(data+col*keys*sizeof(float));
        auto* const q = reinterpret_cast<void*>(q_scale_data+(q_part*rows+col)*sizeof(float));
        __builtin_xpu_ewcoeff_cfg_vector(nullptr,nullptr,q,4);
        __builtin_xpu_dsmul(group,group,key_steps,0);
    }
    if (shifted) stop_lut_exp();
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

}
