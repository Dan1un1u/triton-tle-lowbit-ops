#include "anchored_p800_compact_causal_key384.hpp"

namespace {
constexpr int k_scale_base = factor_acc;
constexpr int k_scale_bytes = keys * bank_bytes;
constexpr int q_scale_data = row_state + 8 * row_bytes;
constexpr int negative_anchor = q_scale_data + query_parts * row_bytes;
static_assert(k_scale_base + slots*k_scale_bytes <= k_factor_sram, "scale slots overlap V staging");
static_assert(negative_anchor+query_parts*row_bytes <= k_input, "query scale collides with K staging");

__device__ inline void apply_k_scale(int data, int k_coeff) {
    lock(vector_engine);
    ew_shape(bank,keys,keys);
    __builtin_xpu_ewcoeff_cfg_scalar(0.f,0.f,1.f,0);
    auto* const coefficients = reinterpret_cast<void*>(k_coeff);
    for (int col=0; col<rows; col+=bank) {
        auto* const group = reinterpret_cast<void*>(data+col*keys*sizeof(float));
        __builtin_xpu_dsmul(group,group,coefficients,0);
    }
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

template <bool exponentiate>
__device__ inline void apply_q_scale(int data, int q_part) {
    lock(vector_engine);
    ew_shape(bank,keys,keys);
    if (exponentiate) start_lut_exp();
    for (int col=0; col<rows; col+=bank) {
        const int offset = (q_part*rows+col)*sizeof(float);
        auto* const group = reinterpret_cast<void*>(data+col*keys*sizeof(float));
        const auto q = reinterpret_cast<void*>(q_scale_data+offset);
        const auto shift = exponentiate ? reinterpret_cast<void*>(negative_anchor+offset) : nullptr;
        __builtin_xpu_ewcoeff_cfg_vector(q,nullptr,shift,exponentiate ? 5 : 1);
        __builtin_xpu_dsmadd(group,group,group,0);
    }
    if (exponentiate) stop_lut_exp();
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}
}
