// M225. One rounding decision per BF16 row, using the actual FP32 step.
// Defined separately so that the original control is still compiled, loaded,
// and timed in this same process. No use outside the replay until verified.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace shared_step {
template<bool FloatTest>
__device__ __forceinline__ float factor(float peak,float scale) {
    uint32_t s=__float_as_uint(scale);
    bool low;
    if constexpr(FloatTest) low=__builtin_fmaf(scale,127.f,-peak)>scale*0x1p-18f;
    else low=int(int8_t(s*127u))>int(32+((s>>18)&31));
    int bias=(s<<9)==0 ? 0 : (low ? -16 : 16);
    return __uint_as_float(__float_as_uint(__builtin_amdgcn_rcpf(scale))+uint32_t(bias));
}

template<bool FloatTest>
__device__ __forceinline__ bool domain(float scale) {
    // All meaningful inputs are normal for the declared BF16 peak range.
    // The residual comparison has an additional lower bound.
    constexpr float floor=FloatTest?0x1p-102f:0x1p-125f;
    return scale>=floor && __float_as_uint(scale)<0x7f800000u;
}

template<bool FloatTest>
__device__ __forceinline__ void packed(float (&val)[3][4],unsigned (&out)[3],float peak,float scale) {
    float r=factor<FloatTest>(peak,scale);
    #pragma unroll
    for(int k=0;k<3;k++) {
        unsigned word=0;
        #pragma unroll
        for(int j=0;j<4;j++) {
            auto code=__float_as_uint(__builtin_fmaf(val[k][j],r,0x1.8p23f));
            word|=(code&255u)<<(8*j);
        }
        out[k]=word;
    }
}
}

#define BW_STEP_EXPERIMENT 1
#define ffn_tail ffn_step_tail
#include "ffn_tail.hip"
#undef ffn_tail
#undef BW_STEP_EXPERIMENT

namespace {
__global__ void factor_grid(int start,int count,uint32_t *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    float peak=__uint_as_float(unsigned(start+i)<<16);
    float s=peak*(1.f/127.f);
    out[3*i]=__float_as_uint(s);
    out[3*i+1]=__float_as_uint(shared_step::factor<false>(peak,s));
    out[3*i+2]=shared_step::domain<true>(s)?
                   __float_as_uint(shared_step::factor<true>(peak,s)):0;
}
}
extern "C" int ffn_factor_grid(int start,int count,uint32_t *out,hipStream_t stream) {
    if(start<9*128||count<=0||count>255*128-start||!out) return hipErrorInvalidValue;
    factor_grid<<<(count+255)/256,256,0,stream>>>(start,count,out);
    return int(hipGetLastError());
}
