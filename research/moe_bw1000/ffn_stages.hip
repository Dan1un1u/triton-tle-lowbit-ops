// M50. Gfx936 diagnostic only. All arms compute the same full collection of
// 128x128 @ K64 * steps and retain a lane sum. Change the source of the 64B
// MMAC operand slices and the fence pressure. No claim of end-to-end speed.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace layers {
using V=unsigned __attribute__((ext_vector_type(4)));
using C=int __attribute__((ext_vector_type(4)));
struct Pair { V a[2],b[2]; };
struct Wave { V a[4],b[4]; };
__device__ __forceinline__ int map(int h,int q) {
    return h*4+(q^((h>>1)&3));
}
__device__ __forceinline__ void multiply(C (&c)[4][4],Wave& w){
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
                :"+&v"(c[i][j]):"v"(w.a[i].xy),"v"(w.b[j].xy));
            asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
                :"+&v"(c[i][j]):"v"(w.a[i].zw),"v"(w.b[j].zw));
        }
    }
    return;
}
// Fixed LDS reservation for all controls, including register reuse.
template<int Path>
__global__ __launch_bounds__(256) void sweep(const V* __restrict__ A,const V* __restrict__ B,
             int* __restrict__ R,int n,int steps,int strides) {
    extern __shared__ unsigned char smem[];
    V* lds=reinterpret_cast<V*>(smem);
    int id=blockIdx.x, token=id/n, expert=token/4;
    int t=threadIdx.x;
    int a0=(strides&1?token:0)*steps*512+t;
    int b0=(strides&2?(expert*n+id%n):0)*steps*512+t;
    int r=t/4,g=t%4,l=t%16,q=t/16%4;
    int x0=(t/64%2)*64+l,w0=(t/128)*64+((l%4)*4+l/4);
    auto fetch=[&](Pair& p,int k){
        #pragma unroll
        for(int j=0;j<2;j++) {
            p.a[j]=A[a0+512*k+j*256];
            p.b[j]=B[b0+512*k+j*256];
        }
    };
    auto publish=[&](Pair& p){
        #pragma unroll
        for(int j=0;j<2;j++) {
            lds[map(r+64*j,g)]=p.a[j];
            lds[512+map(r+64*j,g)]=p.b[j];
        }
    };
    auto pull=[&](Wave& w){
        #pragma unroll
        for(int j=0;j<4;j++){
            w.a[j]=lds[map(x0+16*j,q)];
            w.b[j]=lds[512+map(w0+16*j,q)];
        }
        // All eight vector reads must precede the first opaque inline MMAC.
        // Do not drain the prefetch VM pipe here.
        asm volatile("s_waitcnt lgkmcnt(0)"::"v"(w.a[0]),"v"(w.a[1]),"v"(w.a[2]),
            "v"(w.a[3]),"v"(w.b[0]),"v"(w.b[1]),"v"(w.b[2]),"v"(w.b[3]):"memory");
    };
    C accum[4][4]={};
    Pair p;
    Wave w;
    fetch(p,0);
    publish(p);
    __syncthreads();
    if constexpr(Path==0||Path==1) pull(w);
    #pragma unroll 1
    for(int k=0;k<steps;k++) {
        if constexpr(Path==5){
            // Next K segment is already legal to issue before current MMACs.
            if(k+1<steps) fetch(p,k+1);
        }
        if constexpr(Path==1||Path>=3) __syncthreads();
        if constexpr(Path>=2) {
            asm volatile("":::"memory");
            pull(w);
        }
        // Keep accumulator initialization away from the first inline MMAC.
        // All arms pay the same loop gap, including the register control.
        asm volatile("s_nop 7":::"memory");
        multiply(accum,w);
        if constexpr(Path==1||Path>=3) __syncthreads();
        if constexpr(Path==4||Path==5){
            if(k+1<steps) publish(p);
        }
    }
    asm volatile("s_nop 7\n\ts_nop 7":::"memory");
    int sum=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++){
            C a=accum[i][j];
            sum+=a.x+a.y+a.z+a.w;
        }
    }
    R[id*256+t]=sum;
    return;
}
} // namespace layers
extern "C" int ffn_stages(hipStream_t stream,int mode,const void* a,const void* b,
                          void* out,int n,int steps,int strides) {
    using namespace layers;
    #define TEST(P) case P:sweep<P><<<512*n,256,16384,stream>>>((const V*)a,(const V*)b,(int*)out,n,steps,strides);break
    switch(mode){
        TEST(0);TEST(1);TEST(2);TEST(3);TEST(4);TEST(5);
        default:return -1;
    }
    #undef TEST
    return int(hipGetLastError());
}
