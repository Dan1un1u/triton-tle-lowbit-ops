// The FP16 EW table has 64 banks and half-precision range registers.
// Use the extra 2048 B appended by calibration_resources, preserving the
// original FP32 table in the first 4096 B for all other consumers.
__device__ inline void pv_load_exp(_global_ptr_ const float* table,
                                  int table_input=exp_table_input, int table_pack=exp_table_pack) {
#if PV_TYPE == 2
    load_exp_table(table);
#else
    dma_rect(load_engine,table_input,reinterpret_cast<uint64_t>(table+1024),2048,1,1);
    __builtin_xpu_xfence();
    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(3,0,0);
    __builtin_xpu_ds_cfg(0,0,1);
    __builtin_xpu_ds_cfg(0,0,11);
    __builtin_xpu_ds_cfg(64,0,13);
    __builtin_xpu_ds_cfg(1024,0,14);
    __builtin_xpu2_shuffle_batch(reinterpret_cast<void*>(table_pack),
                                 reinterpret_cast<const void*>(table_input),1024,4);
    unlock(shuffle_engine);
    __builtin_xpu_xfence();
    lock(vector_engine);
    __builtin_xpu_ew_cfg(1,0,0,1);
    __builtin_xpu_ewtable_cfg(reinterpret_cast<void*>(table_pack),0);
    __builtin_xpu_ewtable_cfg(reinterpret_cast<void*>(table_pack+65536),1);
    unlock(vector_engine);
    __builtin_xpu_xfence();
#endif
}

__device__ inline int range_bits(float f) {
    if (PV_TYPE == 2) return bits(f);
    // Saturating nearest-even FP32 -> FP16 for local scalar range config.
    uint32_t x=bits(f);
    uint32_t sign=(x>>16)&0x8000u;
    uint32_t abs=x&0x7fffffffu;
    if (abs>=0x477fe000u) return sign | 0x7bffu;
    if (abs<0x33000000u) return sign;
    if (abs<0x38800000u) {
        int shift=126-(abs>>23);
        uint32_t man=(abs&0x7fffffu)|0x800000u;
        return sign | ((man+((1u<<(shift-1))-1)+((man>>shift)&1u))>>shift);
    }
    return sign | ((abs-0x38000000u+0xfffu+((abs>>13)&1u))>>13);
}

__device__ inline void pv_start_exp() {
#if PV_TYPE == 2
    start_lut_exp();
#else
    __builtin_xpu_ew_cfg(8,0,0,10);
    __builtin_xpu_ew_cfg(2,1,576344,11);
    __builtin_xpu_ew_cfg(0,0,3,13);
    __builtin_xpu_ew_cfg(range_bits(-20.8125f),5,range_bits(11.15625f),14);
    __builtin_xpu_ew_cfg(0,0,0,15);
#endif
}
