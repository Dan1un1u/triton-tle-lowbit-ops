// One Qwen3 W8A8 Decode row at TP1. No conversion of the weight cache.
// The routed input references the actual 128-column Gate/Up interleave.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace {
using U4=uint32_t __attribute__((ext_vector_type(4)));
using S8=uint16_t __attribute__((ext_vector_type(8)));
struct Work {
    const void* x;
    const U4* w;
    const float *xs,*ws;
    const void* ids;
    uint16_t* y;
    int row_stride;
    int dtype;
    bool wide;
};

__device__ __forceinline__ int dot(int a, int b, int c) {
    int t;
    asm("v_dot4_i32_i8 %0, %1, %2, %3":"=v"(t):"v"(a),"v"(b),"v"(c));
    return t;
}

__device__ __forceinline__ uint16_t cast_out(float x,int type) {
    if (type == 1) return __builtin_bit_cast(uint16_t,(_Float16)x);
    uint32_t u=__builtin_bit_cast(uint32_t,x);
    return (u+0x7fff+((u>>16)&1))>>16;
}

template<int N,int K,int C,int Waves,bool Fuse=false>
__global__ __launch_bounds__(Waves*64) void wave_mv(Work a) {
    constexpr bool route=N==1536;
    constexpr int stride=K/16;
    constexpr int chunks=stride/64;
    int tid=threadIdx.x, lane=tid%64, wave=tid/64;
    const int task=blockIdx.y;
    int first=(blockIdx.x*Waves+wave)*C;
    int expert=0;
    if constexpr(route) {
        if(a.wide) expert=((const int64_t*)a.ids)[task];
        else expert=((const int*)a.ids)[task];
    }
    U4 x[chunks];
    float xs;
    if constexpr(Fuse) {
        static_assert(Waves==4 && K==4096 && N==2048);
        // Retain the exact BF16 bits until after the 1 x 4096 max.
        const S8* in=(const S8*)a.x;
        const S8 lo=in[tid*2], hi=in[tid*2+1];
        int m=0;
        #pragma unroll
        for(int i=0;i<8;++i) m=max(m,int(max(lo[i]&32767,hi[i]&32767)));
        #pragma unroll
        for(int i=32;i>0;i>>=1) m=max(m,__shfl_xor(m,i,64));
        __shared__ volatile int peaks[4];
        if(lane==0) peaks[wave]=m;
        __syncthreads();
        m=max(max(int(peaks[0]),int(peaks[1])),max(int(peaks[2]),int(peaks[3])));
        xs=m?__builtin_bit_cast(float,uint32_t(m<<16))*(1.f/127.f):1.f;
        U4 z;
        #pragma unroll
        for(int j=0;j<4;++j) {
            uint32_t word=0;
            #pragma unroll
            for(int i=0;i<4;++i) {
                const int f=(j%2)*4+i;
                float value=__builtin_bit_cast(float,uint32_t(j<2?lo[f]:hi[f])<<16);
                uint32_t code=__builtin_bit_cast(uint32_t,(value/xs)+12582912.f);
                word|=(code&255u)<<(i*8);
            }
            z[j]=word;
        }
        __shared__ U4 encoded[256];
        encoded[tid]=z;
        __syncthreads();
        #pragma unroll
        for(int i=0;i<chunks;++i) x[i]=encoded[64*i+lane];
    } else {
        int row=a.row_stride==0?0:task;
        const U4* in=(const U4*)a.x;
        xs=a.xs[row];
        #pragma unroll
        for(int i=0;i<chunks;++i) x[i]=in[row*stride+64*i+lane];
    }
    int accum[C];
    #pragma unroll
    for(int j=0;j<C;++j) {
        int z=0;
        #pragma unroll
        for(int i=0;i<chunks;++i) {
            U4 w=a.w[(expert*N+first+j)*stride+64*i+lane];
            #pragma unroll
            for(int b=0;b<4;++b) z=dot(w[b],x[i][b],z);
        }
        accum[j]=z;
    }
    #pragma unroll
    for(int i=32;i>0;i>>=1) {
        #pragma unroll
        for(int j=0;j<C;++j) accum[j]+=__shfl_xor(accum[j],i,64);
    }
    if(lane==0) {
        #pragma unroll
        for(int j=0;j<C;++j) {
            int n=first+j;
            int col=route?(n/256)*128+((n/128)%2)*768+n%128:n;
            float result=float(accum[j])*xs*a.ws[expert*N+n];
            a.y[task*N+col]=cast_out(result,a.dtype);
        }
    }
}

template<int N,int K>
hipError_t issue(Work a,int mode,hipStream_t stream) {
    constexpr int routes=N==1536?8:1;
#define LAUNCH(TAG,C,W,F) case TAG: wave_mv<N,K,C,W,F><<<dim3(N/(C*W),routes),64*W,0,stream>>>(a); break;
    if constexpr(N==2048) {
        if(mode>=10) {
            switch(mode) {
                LAUNCH(11,1,4,true)
                LAUNCH(12,2,4,true)
                LAUNCH(14,4,4,true)
                default: return hipErrorInvalidValue;
            }
            return hipGetLastError();
        }
    }
    switch(mode) {
        LAUNCH(1,1,4,false)
        LAUNCH(2,2,4,false)
        LAUNCH(4,4,4,false)
        LAUNCH(5,2,2,false)
        default: return hipErrorInvalidValue;
    }
#undef LAUNCH
    return hipGetLastError();
}
}

extern "C" int decode_mv(const void* x,const void* w,const float* xs,const float* ws,
                         const void* ids,uint16_t* y,int n,int rows,int wide,int fp16,
                         int mode,hipStream_t stream) {
    Work a{x,(const U4*)w,xs,ws,ids,y,rows==1?0:1,fp16,wide!=0};
    if(n==1536 && ids && (rows==1 || rows==8)) return issue<1536,2048>(a,mode,stream);
    if(n==5120 && rows==1) return issue<5120,2048>(a,mode,stream);
    if(n==2048 && rows==1) return issue<2048,4096>(a,mode,stream);
    return hipErrorInvalidValue;
}
