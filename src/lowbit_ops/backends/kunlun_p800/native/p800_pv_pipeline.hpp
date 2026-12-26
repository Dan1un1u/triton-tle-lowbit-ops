// Included in both namespaces after prob_compact and the baseline PV helpers.
// The quantized historical payload uses half the 640x160x2 V staging area.
// Two 64x640 byte P panels can coexist in the other half. Source is a
// 64-lane FP16 bank. The producer and consumer hand off by explicit credits.
constexpr int p_bytes=packed_bank*keys;
// Dynamic admission keeps FP16 V alive alongside its INT8 twin. Steal
// exactly one expanded K coefficient slot for P; the two compact K scale
// arrays are unchanged. EW retires each expanded slot before DS refills it.
constexpr Event scale_reusable=static_cast<Event>(7);
static_assert(!PV_DUAL_COST || PV_LOCAL==2, "the omitted plane must be unused");
constexpr bool borrowed=PV_LOCAL && PV_DUAL_COST<4;
constexpr int code_base=borrowed ? k_scale_base+k_scale_bytes : v_sram+keys*pv_width;
constexpr int dual_value_base=pv_v_l1d+2*pv_bytes;
static_assert(!borrowed || code_base+2*p_bytes==v_sram,"P must stay in the retired scale slot");
static_assert(!PV_LOCAL || dual_value_base+pv_bytes<=768*1024,"dual V exceeds L1D");
static_assert(code_base+2*p_bytes<=pv_numerator, "PV overlaps numerator");
constexpr Event code_retired=static_cast<Event>(8);  // free between start and q_loaded
constexpr Event code_ready=mass_input;
constexpr Event code_space=mass_space;
constexpr Event cast_start=q_loaded;
constexpr Event ew_to_dma=query_reuse;
constexpr bool pipeline=PV_MODE==3;
constexpr bool quantized=PV_MODE>=1 && PV_MODE<=3;

__device__ inline bool interior(int tile,int history,int first) {
    return quantized && tile>=first && tile<history-PV_SUFFIX &&
           (PV_COUNT==0 || tile-first<PV_COUNT);
}

__device__ inline int code_slot(int src,int half) {
    // Diagnostic only. A DMA may not guarantee the read-before-write
    // ordering required by compression in place. Validate every code.
    return PV_INLINE_P ? src+half*keys*bank_bytes : code_base+half*p_bytes;
}

__device__ inline void pack_byte(int input,int dest,int cols,int live,int bank_id) {
    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(0,0,0);
    __builtin_xpu_ds_cfg(cols,0,1);
    __builtin_xpu_ds_cfg(live,0,14);
    __builtin_xpu_ds_cfg(cols,0,13);
    if (bank_id==1)
        __builtin_xpu2_shuffle_coa(reinterpret_cast<void*>(dest),reinterpret_cast<void*>(input),live,1);
    else
        __builtin_xpu2_shuffle_coa(reinterpret_cast<void*>(dest),reinterpret_cast<void*>(input),live,2);
    unlock(shuffle_engine);
    __builtin_xpu_xfence();
}

__device__ inline void encode_p(int src,int half,int live,float gain=PV_GAIN) {
    lock(store_engine);
    __builtin_xpu_dma_cfg(4,1,bits(gain),0);
    __builtin_xpu_dma_cfg(1,1,0,1);
    __builtin_xpu_dma_cfg(0,0,0,2);
    __builtin_xpu_dma_cfg(code_slot(src,half),src+half*keys*bank_bytes,bank_bytes,3);
    __builtin_xpu_dma_cfg(packed_bank,bank_bytes,live,4);
    __builtin_xpu3_dma_run(0);
    unlock(store_engine);
    __builtin_xpu_xfence();
}

__device__ inline void stream_codes(int tiles,int history,int first,int history_end,int tail_live,
                                    _shared_ptr_ volatile float* gains) {
    if (!pipeline) return;
    signal(code_space);
    signal(code_space);
    for (int step=0;step<query_parts*tiles;++step) {
        int tile=step/query_parts;
        if (!interior(tile,history,first)) continue;
        if (!PV_INLINE_P && step==first*query_parts) wait(cast_start);
        const int src=score_address(step);
        const int live=key_length(tile,history_end,tail_live);
        for(int half=0;half<2;++half) {
            if (!half || (PV_HALF_SIGNAL&1)) {
                wait(ew_to_dma);
                // XWAIT orders SDNN issue, not scalar shared-memory loads (see sm_link).
                if (PV_DYNAMIC) __builtin_xpu_xfence();
            }
            wait(code_space);
            float gain=PV_GAIN;
            if (PV_DYNAMIC) gain=gains[2*step+half];
            if(!PV_LOCAL || gain>0.f) encode_p(src,half,live,gain);
            signal(code_ready);
        }
        // Conversion has now fenced both half reads. From the second step
        // on, obtaining both code_space credits also proves retirement of
        // both shuffles of the preceding step, including the last FP16 P.
        // Return the first credit on role 7 to preserve FIFO order.
        if(PV_RETURN_SCORES && step>first*query_parts) signal(score_space);
    }
    wait(code_space);
    wait(code_space);
}

__device__ inline void stage_v(_global_ptr_ const uint16_t* v,int live,bool use_int,int v_slot,bool previous_int,float v_gain) {
    if(!use_int) {
        // Once DS has drained the last P code into L1W, the staging region
        // is free. V operands in L1D are protected separately by v_space.
        if (previous_int && PV_EARLY_RELEASE) {
            wait(code_retired);
        } else if (previous_int && !PV_INLINE_P) {
            wait(v_space);
            if (PV_V_SLOTS==2) { wait(v_space); signal(v_space); }
        }
        load_pv_tile(v,live);
        if (!previous_int || PV_INLINE_P || PV_EARLY_RELEASE) wait(v_space);
        pack_pv_tile(live,v_slot);
    } else {
        if (PV_LOCAL && PV_DUAL_COST<3) {
            if (PV_DUAL_COST<2) load_pv_tile(v,live);
            wait(v_space);
            if (PV_DUAL_COST==0) pack_pv_tile(live,v_slot);
            if (PV_LOCAL==3) {
                signal(v_ready);
                return;
            }
        }
        const uint64_t src=reinterpret_cast<uint64_t>(v);
        lock(load_engine);
        __builtin_xpu_dma_cfg(4,1,bits(v_gain),0);
        __builtin_xpu_dma_cfg(1,0,0,1);
        __builtin_xpu_dma_cfg(0,src>>32,0,2);
        __builtin_xpu_dma_cfg(v_sram,src,pv_width*2,3);
        __builtin_xpu_dma_cfg(pv_width,pv_width*2,live,4);
        __builtin_xpu3_dma_run(0);
        unlock(load_engine);
        __builtin_xpu_xfence();
        if (!PV_LOCAL || PV_DUAL_COST>=3) wait(v_space);
        const int target=PV_LOCAL ? dual_value_base+v_slot*(pv_bytes/2) : pv_v_l1d+v_slot*pv_bytes;
        pack_byte(v_sram,target,pv_width,live,1);
    }
    signal(v_ready);
}

__device__ inline void stage_p(int step,int live,int half,int operand,bool use_int) {
    const int src=score_address(step);
    if (use_int && pipeline) wait(code_ready);
    wait(p_space);
    if (use_int) {
        if (PV_MODE==2) encode_p(src,half,live);
        // Mode 1 is an optimistic bound: no P conversion, arbitrary bytes
        // from the live source in place of the codes. Never score its output.
        const int input=PV_MODE==1 ? src+half*keys*bank_bytes:code_slot(src,half);
        pack_byte(input,operand,packed_bank,live,2);
        if (pipeline) signal(code_space);
    } else if(PV_MODE!=12 || step<query_parts) {
        shuffle_compact(src,live,operand,half);
    }
    signal(p_ready);
}

__device__ inline void pv_step(int dst,bool accumulate,int live,int operand,bool use_int,int v_slot,
                              _shared_ptr_ volatile float* gains,int index,float v_gain) {
    if (accumulate && (PV_MODE==10 || PV_MODE==12)) return;
    if (!use_int) {
        multiply_pv_with_mass(dst,accumulate,live,operand,v_slot);
        return;
    }
#if PV_PREP == 0
    lock(matrix_engine);
    __builtin_xpu_mm_cfg_int(64,live,129,0);
    __builtin_xpu_mm_cfg_int(live/64,1,pv_width,2);
    if (PV_DYNAMIC) __builtin_xpu_xfence();
    const float scale=PV_DYNAMIC ? 1.f/(gains[index]*v_gain) : 1.f/(PV_GAIN*v_gain);
#else
    if (PV_DYNAMIC) __builtin_xpu_xfence();
    const float scale=PV_DYNAMIC ?
        (PV_PREP==2 ? gains[2*query_parts*53+(index&31)] : 1.f/(gains[index]*v_gain))
        : 1.f/(PV_GAIN*v_gain);
    lock(matrix_engine);
    __builtin_xpu_mm_cfg_int(64,live,129,0);
    __builtin_xpu_mm_cfg_int(live/64,1,pv_width,2);
#endif
    __builtin_xpu_mm_cfg(0,scale,0,1);
    auto* const c=reinterpret_cast<void*>(dst);
    auto* const v=reinterpret_cast<void*>(pv_v_l1d+v_slot*pv_bytes);
    auto* const p=reinterpret_cast<void*>(operand);
    if(accumulate) __builtin_xpu_mm_acc(c,v,p,12);
    else __builtin_xpu_mm(c,v,p,12);
    __builtin_xpu_mm_cfg(0,0.f,0,1);
    unlock(matrix_engine);
    __builtin_xpu_xfence();
}

#if PV_BURST || PV_PAIRED_SHUFFLE
// Two 64-row operations, one producer credit per half as before. Reserve
// both halves before locking the engine: the producer also needs DS, and
// the next K tile or QK might otherwise be blocked by this same consumer.
static_assert(PV_P_SLOTS >= 4 && (pipeline || PV_MODE==0) && !PV_INLINE_P, "need two P pairs");

__device__ inline void pv_burst(int dst,int step,int live,int v_slot,
        _shared_ptr_ volatile float* gains,bool integer,float v_gain) {
    constexpr int n=2*PV_BURST_PARTS;
    static_assert(n<=PV_P_SLOTS,"reserve enough P slots");
    for(int h=0;h<n;++h) wait(p_ready);
    if (step%query_parts==0) wait(v_ready);
#if PV_LOCAL
    if (integer) {
        __builtin_xpu_xfence();
        float c[n];
        for (int h=0;h<n;++h) {
            const float a=gains[2*step+h];
            c[h]=a>0.f ? 1.f/(a*v_gain) : a;
        }
        lock(matrix_engine);
        __builtin_xpu_mm_cfg_int(64,live,129,0);
        for(int h=0;h<n;++h) {
            auto* const out=reinterpret_cast<void*>(dst+h*64*pv_width*sizeof(float));
            auto* const op=reinterpret_cast<void*>(p_l1w+((2*step+h)%prob_slots)*half_prob_bytes);
            if (c[h]>0.f) {
                auto* const v=reinterpret_cast<void*>(dual_value_base+v_slot*(pv_bytes/2));
                __builtin_xpu_mm_cfg_int(live/64,1,pv_width,2);
                __builtin_xpu_mm_cfg(0,c[h],0,1);
                __builtin_xpu_mm_acc(out,v,op,12);
                __builtin_xpu_mm_cfg(0,0.f,0,1);
            } else if (c[h]<0.f) {
                auto* const v=reinterpret_cast<void*>(pv_v_l1d+v_slot*pv_bytes);
                __builtin_xpu_mm_cfg_int(live/32,1,pv_width,2);
                __builtin_xpu_mm_acc(out,v,op,5);
            }
        }
        unlock(matrix_engine);
        __builtin_xpu_xfence();
        for (int h=0;h<n;++h) signal(p_space);
        return;
    }
#endif
    float coeff[n];
    if (integer && PV_DYNAMIC) {
        __builtin_xpu_xfence();
        for(int h=0;h<n;++h) {
            const int index=2*step+h;
            coeff[h]=PV_PREP==2 ? gains[2*query_parts*53+(index&31)] : 1.f/(gains[index]*v_gain);
        }
    }
    lock(matrix_engine);
    __builtin_xpu_mm_cfg_int(64,live,129,0);
    __builtin_xpu_mm_cfg_int(integer ? live/64 : live/32,1,pv_width,2);
    auto* const v=reinterpret_cast<void*>(pv_v_l1d+v_slot*pv_bytes);
    for (int h=0;h<n;++h) {
        auto* const c=reinterpret_cast<void*>(dst+h*64*pv_width*sizeof(float));
        auto* const p=reinterpret_cast<void*>(p_l1w+((2*step+h)%prob_slots)*half_prob_bytes);
        if (integer) {
            __builtin_xpu_mm_cfg(0,PV_DYNAMIC ? coeff[h]:1.f/(PV_GAIN*v_gain),0,1);
            // A protected initial FP panel is mandatory.
            __builtin_xpu_mm_acc(c,v,p,12);
        } else {
            if (step>=query_parts) __builtin_xpu_mm_acc(c,v,p,5);
            else __builtin_xpu_mm(c,v,p,5);
        }
    }
    if (integer) __builtin_xpu_mm_cfg(0,0.f,0,1);
    unlock(matrix_engine);
    __builtin_xpu_xfence();
    for(int h=0;h<n;++h) signal(p_space);
}

__device__ inline void paired_shuffle(int step,int live,bool integer,bool two_signals) {
    if (integer) {
        wait(code_ready);
        wait(code_ready);
    } else {
        wait(exp_done);
        if (two_signals) wait(exp_done);
    }
    wait(p_space);
    wait(p_space);
    lock(shuffle_engine);
    __builtin_xpu_ds_cfg(integer ? 0 : 3,0,0);
    __builtin_xpu_ds_cfg(packed_bank,0,1);
    __builtin_xpu_ds_cfg(live,0,14);
    __builtin_xpu_ds_cfg(packed_bank,0,13);
    for (int h=0;h<2;++h) {
        const int source=score_address(step);
        int input=integer ? code_slot(source,h) : source+h*keys*bank_bytes;
        int op=p_l1w+((2*step+h)%prob_slots)*half_prob_bytes;
        __builtin_xpu2_shuffle_coa(reinterpret_cast<void*>(op),reinterpret_cast<void*>(input),live,2);
    }
    unlock(shuffle_engine);
    __builtin_xpu_xfence();
    if (integer) {
        signal(code_space);
        signal(code_space);
    }
    signal(p_ready);
    signal(p_ready);
}
#endif
