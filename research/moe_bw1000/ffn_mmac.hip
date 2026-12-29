// The same dot, weight panel, RNE and hand-off for both LDS transfer paths.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace preload {
using V=unsigned __attribute__((ext_vector_type(4)));
using B=unsigned __attribute__((ext_vector_type(2)));
using C=int __attribute__((ext_vector_type(4)));
using R=float __attribute__((ext_vector_type(4)));
extern "C" __device__ V read4(V,int,int,int)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

struct Params {
    const int8_t *x,*w;
    const float *sx,*sw;
    const int *packet;
    const int64_t *perm;
    uint16_t *y;
};
struct Slab { V x[2],w[2]; };
__device__ __forceinline__ V view(const void *p,unsigned bytes) {
    uintptr_t a=reinterpret_cast<uintptr_t>(p);
    // Match the descriptor flags in S296's gfx936 buffer_load_dwordx4,
    // but keep the true size of the local weight or activation view.
    return V{unsigned(a),unsigned(a>>32),bytes,0x00027000};
}
__device__ __forceinline__ int loc(int row,int col) {
    return row*4+(col^((row>>1)&3));
}
__device__ __forceinline__ unsigned rne(float x) {
    unsigned b=__float_as_uint(x);
    return (b+32767+((b>>16)&1))>>16;
}
__device__ __forceinline__ float bf(float x) {
    return __uint_as_float(rne(x)<<16);
}
__device__ __forceinline__ unsigned product(float gate,float other) {
    float d=1.f+__builtin_amdgcn_exp2f(-1.4426950408889634f*gate);
    float a=__builtin_amdgcn_rcpf(d*0x1p-64f)*0x1p-64f;
    float z=__builtin_fmaf(__builtin_fmaf(-a,d,1.f),a,a);
    return rne((gate*other)*(a==0.f?0.f:z));
}
__device__ __forceinline__ void dot(C& c,V x,V w) {
    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+&v"(c):"v"(x.xy),"v"(w.xy));
    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+&v"(c):"v"(x.zw),"v"(w.zw));
    return;
}
template<int From,int Last>
__device__ __forceinline__ void dots(C (&c)[4][4],const V (&x)[4],const V (&w)[4]) {
    #pragma unroll
    for(int i=From;i<Last;i++)
        #pragma unroll
        for(int j=0;j<4;j++) dot(c[i][j],x[i],w[j]);
    return;
}
template<bool Gate,bool Wide=false,int Rows>
__device__ __forceinline__ void finish(Params p,C (&sum)[Rows][4],int e,int n,int offset,int live) {
    constexpr int N=Gate?1536:2048,W=Gate?768:2048,D=Gate?2:4;
    const int t=threadIdx.x,wn=t/128,g=(t/16)%4;
    const int xr=((t/64)&1)*(16*Rows)+t%16;
    const int c0=Wide?n*256:(Gate?n/2*256+n%2*64:n*128);
    auto source=[&](int i){
        int id=offset+(i<live?i:0);
        if constexpr(Gate) return int(p.perm[id])>>3;
        return id;
    };
    R sw[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        int c=c0+(Gate?wn*32+j%2*16+j/2*128:wn*64+j*16);
        sw[j]=*reinterpret_cast<const R*>(p.sw+e*N+c+g*4);
    }
    #pragma unroll
    for(int i=0;i<Rows;i++){
        int row=xr+16*i;
        float s=p.sx[source(row)];
        #pragma unroll
        for(int j=0;j<D;j++){
            unsigned v[4];
            #pragma unroll
            for(int h=0;h<4;h++){
                float val=(float(sum[i][j][h])*s)*sw[j][h];
                if constexpr(Gate) {
                    float u=(float(sum[i][j+2][h])*s)*sw[j+2][h];
                    v[h]=product(bf(val),bf(u));
                } else v[h]=rne(val);
            }
            if(row<live){
                const int col=n*D*(Wide?64:32)+wn*D*16+j*16+g*4;
                *reinterpret_cast<B*>(p.y+(offset+row)*W+col)=B{v[0]|v[1]<<16,v[2]|v[3]<<16};
            }
        }
    }
    return;
}
} // namespace preload
