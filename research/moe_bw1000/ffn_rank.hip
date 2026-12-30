// Decode Gate. Recompile the original rank+MV as a control, then change the
// reduction arrows without changing the 16N/64K weight cache or DOT4.
#define BW_ROUTE_DIAG 1
#include "wave_mv.hip"
namespace {
__device__ __forceinline__ unsigned reduce_dpp(unsigned key) {
    key=max(key,(unsigned)__builtin_amdgcn_mov_dpp(key,0xb1,15,15,false));
    key=max(key,(unsigned)__builtin_amdgcn_mov_dpp(key,0x4e,15,15,false));
    key=max(key,(unsigned)__builtin_amdgcn_mov_dpp(key,0x124,15,15,false));
    key=max(key,(unsigned)__builtin_amdgcn_mov_dpp(key,0x128,15,15,false));
    key=max(key,(unsigned)__builtin_amdgcn_ds_swizzle(key,(16<<10)|31));
    key=max(key,__shfl_xor(key,32,64));
    return key;
}

// The rank search is repeated by 96 CTAs per selected expert. Launch a
// small amount of rank-independent activation traffic before that search.
template<int Slots,int Schedule,int Partials>
__device__ __forceinline__ void issue(Work a,int selected,U4 *ahead,int route) {
    if constexpr(Slots==0 && Schedule<0) {
        panel_columns<16,64,8>(a,selected);
    } else {
        int lane=threadIdx.x%64;
        int pos=lane/32*4+lane%4;
        int n=blockIdx.x*16+(threadIdx.x/64)*8+(lane/4)%8;
#ifdef FFN_GLU_WRITER
        // M172. Pair the two 128-column half panels in the same wave.
        if constexpr(Schedule>=4)
            n=(blockIdx.x/16)*256+(blockIdx.x%16)*8+(threadIdx.x/64)*4+
              (lane/4)%4+128*((lane/16)%2);
#endif
        int row=a.row_stride?route:0;
        const U4* x=static_cast<const U4*>(a.x)+row*128;
        int tmp[Partials]={};
        #pragma unroll
        for(int i=0;i<16;++i) {
            int k=i*8+pos;
            U4 v=i<Slots?ahead[i]:x[k];
            U4 w=a.w[(selected*1536+(n/16)*16)*128+(k/4*16+n%16)*4+k%4];
            #pragma unroll
            for(int j=0;j<4;++j) tmp[i%Partials]=dot(w[j],v[j],tmp[i%Partials]);
        }
        int acc=0;
        #pragma unroll
        for(int j=0;j<Partials;j++) acc+=tmp[j];
        acc+=__shfl_xor(acc,32,64);
        acc+=__shfl_xor(acc,2,64);
        acc+=__shfl_xor(acc,1,64);
#ifdef FFN_GLU_WRITER
        if constexpr(Schedule==5) {
            // Exchange the BF16-rounded Up, exactly as it would have been
            // read by activation<7>. Only the Gate lane publishes a result.
            unsigned halfword=cast_out(float(acc)*a.xs[row]*a.ws[selected*1536+n],0);
            unsigned up=__shfl_xor(halfword,16,64);
            if(pos==0 && !(lane&16)){
                int col=(n/256)*128+n%128;
                a.y[route*1536+col]=product_math::bf(product_math::activation<7>(halfword,up));
            }
            return;
        }
#endif
        if(pos==0) {
            int col=(n/256)*128+((n/128)%2)*768+n%128;
            float z=float(acc)*a.xs[row]*a.ws[selected*1536+n];
            a.y[route*1536+col]=cast_out(z,a.dtype);
        }
    }
}

template<int Mode,int Slots,int Schedule=-1,int Partials=1>
#ifdef FFN_RUNTIME_CHOICE
__device__ __forceinline__ void selected_body(Work a,const uint16_t *logits,int *ids,float *prob) {
#else
__global__ __launch_bounds__(128) void selected_mv(Work a,const uint16_t *logits,int *ids,float *prob) {
#endif
    const int l=threadIdx.x%64;
    // The number of serial reductions is route+1. Keep all eight physical
    // expert rows unchanged and vary only their arrival order at a CU.
    int route=blockIdx.y;
    if constexpr(Schedule==1) route=7-route;
    if constexpr(Schedule==2) route^=int(blockIdx.x)&7;
    if constexpr(Schedule==3) route^=(int(blockIdx.x)>>3)&7;
    if constexpr(Mode==0) {
        // Diagnostic only. No ranking. Never publish as a candidate.
        panel_columns<16,64,8>(a,ids[route]);
        return;
    }
    unsigned u=reinterpret_cast<const unsigned*>(logits)[l];
    unsigned x=router_key(u&65535,l*2),y=router_key(u>>16,l*2+1);
    unsigned hi=max(x,y),lo=min(x,y),out=0;
    U4 ahead[Slots?Slots:1];
    if constexpr(Slots>0) {
        const U4* ax=static_cast<const U4*>(a.x)+(a.row_stride?route*128:0);
        #pragma unroll
        for(int i=0;i<Slots;++i) ahead[i]=ax[i*8+(l/32)*4+l%4];
        __builtin_amdgcn_sched_barrier(0);
    }
    int selected=-1;
    #pragma unroll
    for(int r=0;r<8;r++) {
        unsigned best=Mode==1?best_key<64>(hi):reduce_dpp(hi);
        if(r==l) out=best;
        if(r==route) {selected=127-(best&127);break;}
        if(hi==best) {hi=lo;lo=0;}
    }
    if(!blockIdx.x && route==7 && threadIdx.x<64) {
        unsigned rank=l<8?out>>7:0x8000;
        unsigned raw=rank^((rank&0x8000)?0x8000:0xffff);
        float v=__builtin_bit_cast(float,raw<<16);
        float peak=__shfl(v,0,8);
        float val=__expf(v-peak);
        float mass=val;
        #pragma unroll
        for(int b=4;b>0;b>>=1) mass+=__shfl_xor(mass,b,8);
        if(l<8) {
            ids[l]=127-(out&127);
            prob[l]=val/mass;
        }
    }
    issue<Slots,Schedule,Partials>(a,selected,ahead,route);
    return;
}
}
#ifndef FFN_RUNTIME_CHOICE
extern "C" int ffn_rank(const void* x,const void* w,const float* xs,const float* ws,
                        const uint16_t* logits,int* ids,float* prob,uint16_t* y,
                        int rows,int fp16,int mode,hipStream_t stream) {
    if((rows!=1 && rows!=8)||!ids||!logits||!prob) return hipErrorInvalidValue;
    Work a{x,(const U4*)w,xs,ws,nullptr,y,rows==1?0:1,fp16,false};
    switch(mode){
        case 1: selected_mv<0,0><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 2: selected_mv<1,0><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 3: selected_mv<2,0><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 4: selected_mv<2,4><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 5: selected_mv<2,8><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 6: selected_mv<2,0,0><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 7: selected_mv<2,0,1><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 8: selected_mv<2,0,2><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 9: selected_mv<2,0,3><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 10: selected_mv<2,0,0,4><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 11: selected_mv<2,0,1,4><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
#ifdef FFN_GLU_WRITER
        case 12: selected_mv<2,0,4,4><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 13:
            if(fp16) return hipErrorInvalidValue;
            selected_mv<2,0,5,4><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);
            break;
#endif
        default:return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
#endif
