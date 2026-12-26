// Independent resident block probe. The live range and LDS allocations
// are varied separately. No model is loaded or modified.
#include <hip/hip_runtime.h>
#include <stdint.h>

template<int L>
__global__ __launch_bounds__(256) void residency(unsigned* bins) {
    unsigned pool[L];
    const unsigned t=threadIdx.x;
    // Keep these live across the two barriers. Report the actual number
    // from the compiler and function attributes, not this template argument.
    #pragma unroll
    for(int i=0; i<L; ++i) {
        pool[i]=t+101u*i;
        asm volatile("" : "+v"(pool[i]));
    }
    if(t==0) {
        auto n=atomicAdd(bins,1u)+1;
        atomicMax(bins+1,n);
        atomicAdd(bins+2,1u);
    }
    __syncthreads();
    unsigned v=t;
    #pragma unroll 1
    for(int i=0;i<2048;++i) {
        v=v*3u+5u;
        asm volatile("" : "+v"(v));
    }
    __syncthreads();
    if(t==0) atomicSub(bins,1u);
    #pragma unroll
    for(int i=0; i<L; ++i) asm volatile(""::"v"(pool[i]));
}

template<int L>
int offer(unsigned* out, int bytes, int* attrs, hipStream_t s) {
    if(attrs) {
        hipFuncAttributes info{};
        hipError_t rc=hipFuncGetAttributes(&info, reinterpret_cast<const void*>(residency<L>));
        if(rc!=hipSuccess) return int(rc);
        attrs[0]=info.numRegs;
        attrs[1]=info.localSizeBytes;
        rc=hipOccupancyMaxActiveBlocksPerMultiprocessor(&attrs[2],residency<L>,256,bytes);
        return int(rc);
    }
    residency<L><<<2048,256,bytes,s>>>(out);
    return int(hipGetLastError());
}

extern "C" int bw_probe(int n, unsigned* out, int bytes, int* attrs, hipStream_t s) {
    if(bytes<0 || bytes>32768)return int(hipErrorInvalidValue);
    switch(n) {
        #define TEST(x) case x:return offer<x>(out,bytes,attrs,s);
        TEST(8) TEST(60) TEST(78) TEST(90) TEST(100) TEST(112)
        TEST(118) TEST(124) TEST(128) TEST(136) TEST(144) TEST(150)
        TEST(158) TEST(164) TEST(174) TEST(180) TEST(184) TEST(188)
        TEST(190) TEST(192) TEST(194) TEST(198) TEST(202) TEST(206)
        TEST(214) TEST(220) TEST(230) TEST(238) TEST(246)
        #undef TEST
        default:return int(hipErrorInvalidValue);
    }
}
