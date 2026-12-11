#include "xpu/kernel/xtdk.h"
#include <stdint.h>

namespace {
constexpr int rows = 256;
constexpr int keys = 64;
constexpr int width = 128;
constexpr int slots = 2;
constexpr int bank = 32;
constexpr int bank_bytes = bank * sizeof(float);
constexpr int row_bytes = rows * sizeof(float);
constexpr int score_slot_bytes = rows * keys * sizeof(float);
constexpr int prob_bytes = rows * keys * sizeof(uint16_t);
constexpr int value_bytes = keys * width * sizeof(uint16_t);
constexpr int numerator_bytes = rows * width * sizeof(float);

constexpr int q_input = 0;
constexpr int k_input = q_input + rows * width;
constexpr int score_buffer = k_input + slots * keys * width;
constexpr int factor_acc = score_buffer + slots * score_slot_bytes;
constexpr int exp_table_input = factor_acc + 4096;
constexpr int exp_table_pack = exp_table_input + 4096;
constexpr int k_factor_sram = factor_acc + score_slot_bytes;
constexpr int v_sram = k_factor_sram + keys * 128;
constexpr int p_reduce = v_sram + value_bytes;
constexpr int p_half = p_reduce + score_slot_bytes;
constexpr int tile_numerator = p_half + score_slot_bytes;
constexpr int state_numerator = tile_numerator + numerator_bytes;

constexpr int row_state = q_input;
constexpr int row_peak = row_state + slots * row_bytes;
constexpr int tile_mass = row_peak + slots * row_bytes;
constexpr int alpha = tile_mass + slots * row_bytes;
constexpr int beta = alpha + row_bytes;

constexpr int k_l1d = 0;
constexpr int v_l1d = k_l1d + slots * keys * width;
constexpr int factor_k_l1d = v_l1d + slots * value_bytes;
constexpr int q_l1w = 0;
constexpr int p_l1w = q_l1w + rows * width;
constexpr int factor_q_l1w = p_l1w + slots * prob_bytes;
static_assert(state_numerator + numerator_bytes <= 1605632,
              "UniSRAM scratch is too large");
static_assert(beta + row_bytes <= k_input, "Row state collides with K staging");
enum Engine { shuffle_engine = 0, matrix_engine = 1, vector_engine = 2, reduce_engine = 3,
              load_engine = 4, store_engine = 5 };
enum Event { start = 6, q_loaded = 9, q_packed, k_loaded, k_packed,
             k_space, score_space, qk_done, all_done, exp_done, p_space,
             p_ready, v_space, v_ready, mass_input, mass_space,
             query_reuse = 38, q_factor_loaded, factor_load_space, factor_acc_space };

__device__ inline void signal(Event id) { __builtin_xpu_xsignal(id, 0); }
__device__ inline void wait(Event id) { __builtin_xpu_xwait(id, 0); }
__device__ inline void lock(Engine engine) { __builtin_xpu2_lock(0, engine); }
__device__ inline void unlock(Engine engine) { __builtin_xpu_unlock(engine); }

__device__ inline void dma_rect(Engine engine, uint64_t dst, uint64_t src,
                                int row_bytes, int num_rows, int dtype) {
    lock(engine);
    __builtin_xpu_dma_cfg(dtype, dtype, dtype == 0 && engine == store_engine ? 1065353216 : 0, 0);
    __builtin_xpu_dma_cfg(engine == load_engine, engine == store_engine, 0, 1);
    __builtin_xpu_dma_cfg(dst >> 32, src >> 32, 0, 2);
    __builtin_xpu_dma_cfg(dst, src, row_bytes, 3);
    __builtin_xpu_dma_cfg(row_bytes, row_bytes, num_rows, 4);
    __builtin_xpu3_dma_run(0);
    unlock(engine);
}

__device__ inline void pack_int8(int dst, int src, int num_rows, int bank) {
    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(0, 0, 0);
    __builtin_xpu_ds_cfg(width, 0, 1);
    __builtin_xpu_ds_cfg(width, 0, 14);
    __builtin_xpu_ds_cfg(num_rows, 0, 13);
    __builtin_xpu2_shuffle_batch(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), width, bank);
    unlock(shuffle_engine);
}

__device__ inline void qk(int dst, int k_slot) {
    // Compute KQ^T to place the logits directly in the row-reduction layout.
    lock(matrix_engine);
    __builtin_xpu_mm_cfg_int(64, width, keys, 0);
    __builtin_xpu_mm_cfg_int(2, 1, keys, 2);
    __builtin_xpu_mm_cfg(0, 1.0f / 160000.0f, 0, 1);
    for (int col=0;col<rows;col+=64) {
        __builtin_xpu_mm(reinterpret_cast<void*>(dst+col*keys*sizeof(float)),
                         reinterpret_cast<void*>(k_slot),
                         reinterpret_cast<void*>(q_l1w+col*width),12);
    }
    __builtin_xpu_mm_cfg(0,0.f,0,1);
    unlock(matrix_engine);
}

__device__ inline void load_factor(int dst, _global_ptr_ const uint16_t* source, int count) {
    const auto address = reinterpret_cast<uint64_t>(source);
    lock(load_engine);
    __builtin_xpu_dma_cfg(1, 1, 0, 0);
    __builtin_xpu_dma_cfg(1, 0, 0, 1);
    __builtin_xpu_dma_cfg(0, address >> 32, 0, 2);
    __builtin_xpu_dma_cfg(dst, address, 32, 3);
    __builtin_xpu_dma_cfg(128, 32, count, 4);
    __builtin_xpu3_dma_run(0);
    unlock(load_engine);
    __builtin_xpu_xfence();
}

__device__ inline void pack_factor(int dst, int src, int count, int bank) {
    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(3, 0, 0);
    __builtin_xpu_ds_cfg(64, 0, 1);
    __builtin_xpu_ds_cfg(32, 0, 14);
    __builtin_xpu_ds_cfg(count, 0, 13);
    __builtin_xpu2_shuffle_batch(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), 16, bank);
    unlock(shuffle_engine);
    __builtin_xpu_xfence();
}

__device__ inline void factor_outer_product(int slot) {
    const int packed_k=factor_k_l1d+slot*keys*64;
    lock(matrix_engine);
    __builtin_xpu_mm_cfg_int(64,16,keys,0);
    __builtin_xpu_mm_cfg_int(1,1,keys,2);
    for (int col=0;col<rows;col+=64) {
        __builtin_xpu_mm(reinterpret_cast<void*>(factor_acc+col*keys*sizeof(float)),
                         reinterpret_cast<void*>(packed_k),
                         reinterpret_cast<void*>(factor_q_l1w+col*64),5);
    }
    unlock(matrix_engine);
    __builtin_xpu_xfence();
}

__device__ inline void load_exp_table(_global_ptr_ const float* table) {
    dma_rect(load_engine, exp_table_input, reinterpret_cast<uint64_t>(table), 4096, 1, 0);
    __builtin_xpu_xfence();
    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(2, 0, 0);
    __builtin_xpu_ds_cfg(0, 0, 1);
    __builtin_xpu_ds_cfg(0, 0, 11);
    __builtin_xpu_ds_cfg(32, 0, 13);
    __builtin_xpu_ds_cfg(1024, 0, 14);
    __builtin_xpu2_shuffle_batch(reinterpret_cast<void*>(exp_table_pack),
                                  reinterpret_cast<const void*>(exp_table_input), 1024, 4);
    unlock(shuffle_engine);
    __builtin_xpu_xfence();
    lock(vector_engine);
    __builtin_xpu_ewtable_cfg(reinterpret_cast<void*>(exp_table_pack), 0);
    __builtin_xpu_ewtable_cfg(reinterpret_cast<void*>(exp_table_pack + 65536), 1);
    unlock(vector_engine);
    __builtin_xpu_xfence();
}


__device__ inline void ew_shape(int columns, int streams, int stride) {
    __builtin_xpu_ew_cfg(0, 0, 0, 1);
    __builtin_xpu_ew_cfg(0, columns-1, 0, 2);
    __builtin_xpu_ew_cfg(streams, 0, 0, 3);
    __builtin_xpu_ew_cfg(stride, stride, stride, 19);
}

__device__ inline void reset_ew_streams() {
    __builtin_xpu_ew_cfg(0, 0, 0, 19);
}

__device__ inline void start_lut_exp() {
    __builtin_xpu_ew_cfg(8, 0, 0, 10);
    __builtin_xpu_ew_cfg(2, 1, 559992, 11);
    __builtin_xpu_ew_cfg(0, 0, 3, 13);
    __builtin_xpu_ew_cfg(-1030750208, 7, 1113554944, 14);
    __builtin_xpu_ew_cfg(0, 0, 0, 15);
}

__device__ inline void stop_lut_exp() {
    __builtin_xpu_ew_cfg(0, 0, 0, 10);
}

__device__ inline void dequantize(int scores) {
    const int streams = rows * keys / 4096;
    auto* const out = reinterpret_cast<void*>(scores);
    lock(vector_engine);
    ew_shape(4096, streams, streams);
    __builtin_xpu_ewcoeff_cfg_scalar(0.f, 0.f, 1.f, 0);
    __builtin_xpu_dsmul(out, out, reinterpret_cast<void*>(factor_acc), 0);
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

__device__ inline void transpose_banks(int dst, int src, int source_rows, int source_cols) {
    lock(reduce_engine);
    __builtin_xpu_rs_cfg(0, source_rows, source_cols, 1);
    __builtin_xpu_rs_cfg(0, source_rows, 0, 3);
    __builtin_xpu2_rs_col(reinterpret_cast<void*>(dst),
                          reinterpret_cast<const void*>(src), source_cols, 2);
    unlock(reduce_engine);
    __builtin_xpu_xfence();
}

__device__ inline void reduce_rows(int dst, int src, int op) {
    auto* const out = reinterpret_cast<void*>(dst);
    ew_shape(rows, 1, 0);
    __builtin_xpu_ewcoeff_cfg_scalar(0.f, 0.f, op == 4 ? -3.402823466e38f : 0.f, 0);
    __builtin_xpu_ssaux(out, 0);
    __builtin_xpu_ew_cfg(keys, 0, 0, 3);
    const auto* const data = reinterpret_cast<void*>(src);
    if (op == 4) {
        __builtin_xpu_ssreduce(out, data, 4);
    } else {
        __builtin_xpu_ssreduce(out, data, 0);
    }
}

__device__ inline void normalize_rows(int offset, int peak, int mass) {
    auto* const probability = reinterpret_cast<void*>(offset);
    lock(vector_engine);
    reduce_rows(peak, offset, 4);
    ew_shape(rows, keys, keys);
    // Each 32-column group reads its own row maxima as a broadcast bias.
    __builtin_xpu_ew_cfg(keys, keys, 1, 19);
    __builtin_xpu_ewcoeff_cfg_scalar(1.f, -1.f, 0.f, 0);
    start_lut_exp();
    __builtin_xpu_dsmadd(probability, probability, reinterpret_cast<void*>(peak), 8);
    stop_lut_exp();
    reduce_rows(mass, offset, 0);
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

__device__ inline void pack_probability(int dst, int source) {
    // The RS output is [query_group, key, 32]. Keep the 128-byte stride
    // during the cast and give DS the 32 live FP16 lanes in each row.
    lock(store_engine);
    __builtin_xpu_dma_cfg(1, 0, 0, 0);
    __builtin_xpu_dma_cfg(1, 1, 0, 1);
    __builtin_xpu_dma_cfg(0, 0, 0, 2);
    __builtin_xpu_dma_cfg(p_half, source, bank_bytes, 3);
    __builtin_xpu_dma_cfg(bank_bytes, bank_bytes, keys * (rows / bank), 4);
    __builtin_xpu3_dma_run(0);
    unlock(store_engine);
    __builtin_xpu_xfence();

    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(3, 0, 0);
    __builtin_xpu_ds_cfg(bank_bytes / sizeof(uint16_t), 0, 1);
    __builtin_xpu_ds_cfg(keys, 0, 14);
    __builtin_xpu_ds_cfg(bank, 0, 13);
    for (int index=0; index<rows/bank; ++index) {
        const int output = dst + index * keys * bank * sizeof(uint16_t);
        const int input = p_half + index * keys * bank_bytes;
        __builtin_xpu2_shuffle_coa(reinterpret_cast<void*>(output),
                                  reinterpret_cast<void*>(input), keys, 2);
    }
    unlock(shuffle_engine);
    __builtin_xpu_xfence();
}

__device__ inline void prepare_value(int dst, _global_ptr_ const uint16_t* v) {
    dma_rect(load_engine, v_sram, reinterpret_cast<uint64_t>(v),
             width * sizeof(uint16_t), keys, 1);
    __builtin_xpu_xfence();
    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(3, 0, 0);
    __builtin_xpu_ds_cfg(width, 0, 1);
    __builtin_xpu_ds_cfg(keys, 0, 14);
    __builtin_xpu_ds_cfg(width, 0, 13);
    __builtin_xpu2_shuffle_coa(reinterpret_cast<void*>(dst),
                              reinterpret_cast<void*>(v_sram), keys, 1);
    unlock(shuffle_engine);
    __builtin_xpu_xfence();
}

__device__ inline void multiply_pv(int dst, int p, int v, bool accumulate) {
    // Compute V^T P^T so query-specific state weights are column vectors.
    lock(matrix_engine);
    __builtin_xpu_mm_cfg_int(64, keys, width, 0);
    __builtin_xpu_mm_cfg_int(keys / 32, 1, width, 2);
    for (int col=0; col<rows; col+=64) {
        auto* out = reinterpret_cast<void*>(dst + col * width * sizeof(float));
        auto* a = reinterpret_cast<void*>(v);
        auto* b = reinterpret_cast<void*>(p + col * keys * sizeof(uint16_t));
        if (accumulate) {
            __builtin_xpu_mm_acc(out,a,b,5);
        } else {
            __builtin_xpu_mm(out,a,b,5);
        }
    }
    unlock(matrix_engine);
    __builtin_xpu_xfence();
}

__device__ inline void weighted_add(int dst, int a, int b, int old_weight, int new_weight, int streams) {
    ew_shape(bank, streams, 0);
    for (int column=0; column<rows; column+=bank) {
        const int vector = column * sizeof(float);
        const int panel = vector * streams;
        __builtin_xpu_ewcoeff_cfg_vector(reinterpret_cast<void*>(old_weight+vector),
                                       reinterpret_cast<void*>(new_weight+vector), nullptr, 3);
        __builtin_xpu_dsmadd(reinterpret_cast<void*>(dst+panel),
                             reinterpret_cast<void*>(a+panel),
                             reinterpret_cast<void*>(b+panel), 0);
    }
    __builtin_xpu_ewcoeff_cfg_scalar(1.f, 0.f, 0.f, 0);
}

__device__ inline void combine_tile(int prev_peak, int next_peak, int next_mass, int old_mass, int new_peak) {
    auto* const m0 = reinterpret_cast<void*>(prev_peak);
    auto* const m1 = reinterpret_cast<void*>(next_peak);
    auto* const m = reinterpret_cast<void*>(new_peak);
    lock(vector_engine);
    ew_shape(rows, 1, 0);
    __builtin_xpu_dscmpnsel(m, m0, m1, 2);
    __builtin_xpu_ewcoeff_cfg_scalar(1.f, -1.f, 0.f, 0);
    start_lut_exp();
    __builtin_xpu_dsmadd(reinterpret_cast<void*>(alpha), m0, m, 0);
    __builtin_xpu_dsmadd(reinterpret_cast<void*>(beta), m1, m, 0);
    stop_lut_exp();
    weighted_add(old_mass, old_mass, next_mass, alpha, beta, 1);
    weighted_add(state_numerator, state_numerator, tile_numerator, alpha, beta, width);
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

__device__ inline void zero_probability_sum() {
    const int streams=rows*keys/4096;
    lock(vector_engine);
    ew_shape(4096,streams,streams);
    __builtin_xpu_ewcoeff_cfg_scalar(0.f,0.f,0.f,0);
    __builtin_xpu_ssaux(reinterpret_cast<void*>(p_reduce),0);
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

__device__ inline void exponentiate_anchored(int offset) {
    auto* const probability=reinterpret_cast<void*>(offset);
    lock(vector_engine);
    ew_shape(rows,keys,keys);
    __builtin_xpu_ew_cfg(keys,keys,1,19);
    __builtin_xpu_ewcoeff_cfg_scalar(1.f,-1.f,0.f,0);
    start_lut_exp();
    __builtin_xpu_dsmadd(probability,probability,reinterpret_cast<void*>(row_state),8);
    stop_lut_exp();
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

__device__ inline void accumulate_probability(int offset) {
    const int streams = rows * keys / 4096;
    auto* const total = reinterpret_cast<void*>(p_reduce);
    lock(vector_engine);
    ew_shape(4096,streams,streams);
    __builtin_xpu_ewcoeff_cfg_scalar(1.f,1.f,0.f,0);
    __builtin_xpu_dsmadd(total,total,reinterpret_cast<void*>(offset),0);
    reset_ew_streams();
    unlock(vector_engine);
    __builtin_xpu_xfence();
}

__device__ inline void store_rows(_global_ptr_ float* output, int src) {
    transpose_banks(p_reduce, src, width, rows);
    auto dst = reinterpret_cast<uint64_t>(output);
    lock(store_engine);
    __builtin_xpu_dma_cfg(0,0,1065353216,0);
    __builtin_xpu_dma_cfg(0,1,0,1);
    __builtin_xpu_dma_cfg(width * sizeof(float), bank_bytes, rows, 4);
    for (int col=0;col<width;col+=bank) {
        const uint64_t out = dst + col*sizeof(float);
        __builtin_xpu_dma_cfg(out >> 32, 0, 0, 2);
        __builtin_xpu_dma_cfg(out, p_reduce + col*rows*sizeof(float), bank_bytes, 3);
        __builtin_xpu3_dma_run(0);
    }
    unlock(store_engine);
    __builtin_xpu_xfence();
}
}
