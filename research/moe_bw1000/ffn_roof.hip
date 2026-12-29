// Effective roof probes for a fixed wave population. No model tensors.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace probe {
using U4=unsigned __attribute__((ext_vector_type(4)));
using U2=unsigned __attribute__((ext_vector_type(2)));
using I4=int __attribute__((ext_vector_type(4)));

template<int N>
__global__ __launch_bounds__(256) void compute(const U2* in,int* result) {
    int t=blockIdx.x*256+threadIdx.x;
    U2 a=in[t],b=in[t+blockDim.x*gridDim.x];
    I4 acc[N]={};
    #pragma unroll 1
    for(int it=0;it<128;it++) {
        #pragma unroll
        for(int j=0;j<32;j++)
            asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+v"(acc[j%N]):"v"(a),"v"(b));
    }
    int r=0;
    #pragma unroll
    for(int k=0;k<N;k++) r+=acc[k][0]+acc[k][1]+acc[k][2]+acc[k][3];
    result[t]=r;
    return;
}

template<bool Copy>
__global__ __launch_bounds__(256) void load(const U4* __restrict__ a, U4* __restrict__ b) {
    const int t=blockIdx.x*256+threadIdx.x, base=blockIdx.x*2048+threadIdx.x;
    U4 sum{};
    #pragma unroll
    for(int i=0;i<8;i++){
        U4 v=a[base+256*i];
        if constexpr(Copy) b[base+256*i]=v;
        else sum+=v;
    }
    if constexpr(!Copy) b[t]=sum;
    return;
}
}
extern "C" int ffn_roof(hipStream_t st,int mode,void *a,void *b) {
    using namespace probe;
    switch(mode) {
    case 1: compute<1><<<1280,256,0,st>>>((U2*)a,(int*)b);break;
    case 4: compute<4><<<1280,256,0,st>>>((U2*)a,(int*)b);break;
    case 8: compute<8><<<1280,256,0,st>>>((U2*)a,(int*)b);break;
    case 16: compute<16><<<1280,256,0,st>>>((U2*)a,(int*)b);break;
    case 21: load<false><<<16384,256,0,st>>>((U4*)a,(U4*)b);break;
    case 22: load<true><<<16384,256,0,st>>>((U4*)a,(U4*)b);break;
    default:return -1;
    }
    return int(hipGetLastError());
}
