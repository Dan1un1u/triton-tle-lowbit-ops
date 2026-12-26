// Instruction and layout probes. No weights or model state.
#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstdint>
#include <type_traits>
using namespace du::dumma;

template<class T, int N, bool Stream, bool Unaligned>
__global__ void mmprobe(const T* a, const T* b, float* dst, int iters) {
    constexpr int K = 8 * 4 / sizeof(T);
    using Acc = std::conditional_t<sizeof(T)==1,int,float>;
    using A = DUFragment<matrix_a, 16,16,K,T,row_major>;
    using B = DUFragment<matrix_b, 16,16,K,T,col_major>;
    using C = DUFragment<accumulator, 16,16,K,Acc>;
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = id % 64;
    C c[N];
    B right[N];
    A left;
    constexpr int S = K / 4;
    auto load = [](auto& fragment, const T* p) {
        if constexpr (Unaligned) __builtin_memcpy(fragment.x, p, 8);
        else __builtin_memcpy(fragment.x, __builtin_assume_aligned(p,8), 8);
    };
    load(left, a+lane*S);
    #pragma unroll
    for (int j=0;j<N;++j) {
        du_fill_fragment(c[j],0);
        load(right[j], b+(j*64+lane)*S);
    }
    // Same number of K elements at both precisions. Distinct live accumulator
    // chains to expose instruction bandwidth separately from dependency latency.
    #pragma unroll 8
    for(int i=0; i<iters; ++i) {
        #pragma unroll
        for (int j=0;j<N;++j) {
            if constexpr (Stream) load(right[j], b+(((i+(id/64)*17)&255)*N*64+j*64+lane)*S);
            du_mma_sync(c[j],left,right[j],c[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<N;++j)
        #pragma unroll
        for(int t=0;t<4;++t)
            dst[(id*N+j)*4+t] = static_cast<float>(c[j].x[t]);
}

template<class T, int N>
void run(const void* a0,const void* b0,float* out,int blocks,int k, int mode, hipStream_t s) {
    const T* a = static_cast<const T*>(a0);
    const T* b = static_cast<const T*>(b0);
    int iters=k/(32/sizeof(T));
    if (mode==0) mmprobe<T,N,false,false><<<blocks,256,0,s>>>(a,b,out,iters);
    if (mode==1) mmprobe<T,N,true,false><<<blocks,256,0,s>>>(a,b,out,iters);
    if (mode==2) mmprobe<T,N,true,true><<<blocks,256,0,s>>>(a,b,out,iters);
}

extern "C" int probe(const void* a,const void* b,float* out,int is8,int n,int blocks,int k,int mode,hipStream_t s) {
    if(k%32||blocks<1||mode<0||mode>2) return hipErrorInvalidValue;
    #define CASE(N) case N: if (is8) run<signed char,N>(a,b,out,blocks,k,mode,s); else run<__half,N>(a,b,out,blocks,k,mode,s); break
    switch(n){CASE(1);CASE(2);CASE(4);CASE(8);default:return hipErrorInvalidValue;}
    #undef CASE
    return hipGetLastError();
}
