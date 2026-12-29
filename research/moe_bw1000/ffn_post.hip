// M69. Post-attention residual + RMSNorm -> row codes and BF16 Router.
// The reference accumulates the residual in FP32. Rounding that sum to BF16
// before the variance is not equivalent. Recreate its eight sequential terms,
// reduction within 16 lanes, two inter-row merges and four final wave sums.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace post {
using U4=unsigned __attribute__((ext_vector_type(4)));
using U2=unsigned __attribute__((ext_vector_type(2)));
using H=uint16_t __attribute__((ext_vector_type(8)));
using A=float __attribute__((ext_vector_type(4)));
using I=int8_t __attribute__((ext_vector_type(8)));
struct In {
    const H *x,*res,*gamma;
    const uint16_t* w;
    H *updated;
    I *codes;
    float *scale;
    U2 *logits;
    H *norm;
};
__device__ __forceinline__ float fp(unsigned short x){return __uint_as_float(unsigned(x)<<16);}
__device__ __forceinline__ unsigned short bf(float x) {
    unsigned u=__float_as_uint(x);
    return (u+32767+((u>>16)&1))>>16;
}
__device__ __forceinline__ int addr(int row,int col){
    // Unit is one eight-BF16 (16-byte) packet.
    return (col>>2)*64+row*4+((col&3)^((row>>1)&3));
}
__device__ __forceinline__ float reduce(float v){
    v+=__shfl_xor(v,8,64);
    v+=__shfl_xor(v,4,64);
    v+=__shfl_xor(v,2,64);
    v+=__shfl_xor(v,1,64);
    v+=__shfl_xor(v,16,64);
    v+=__shfl_xor(v,32,64);
    return v;
}

template<bool Stage,bool Audit,bool Builtin=true>
__device__ __forceinline__ void normalize(In p,H* tile,int row){
    const int group=row%16;
    const int lane=threadIdx.x%64;
    float total[4][8],mass[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        int idx=row*256+j*64+lane;
        H a=p.x[idx],b=p.res[idx],u;
        float ss=0.f;
        #pragma unroll
        for(int k=0;k<8;k++){
            float z=fp(a[k])+fp(b[k]);
            total[j][k]=z;
            ss=ss+(z*z);
            u[k]=bf(z);
        }
        p.updated[idx]=u;
        mass[j]=reduce(ss);
    }
    float sum=(mass[0]+mass[2])+(mass[1]+mass[3]);
    float rho;
    if constexpr(Builtin) rho=__builtin_amdgcn_rsqf(sum*0x1p-11f+1.e-6f);
    else asm("v_rsq_f32 %0, %1":"=v"(rho):"v"(sum*0x1p-11f+1.e-6f));
    H y[4];
    float peak=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
        int col=j*64+lane;
        H gamma=p.gamma[col],z;
        #pragma unroll
        for(int k=0;k<8;k++){
            z[k]=bf(fp(bf(total[j][k]*rho))*fp(gamma[k]));
            peak=fmaxf(peak,fabsf(fp(z[k])));
        }
        y[j]=z;
        if constexpr(Audit) p.norm[row*256+col]=z;
        if constexpr(Stage) tile[addr(group,col)]=z;
    }
    #pragma unroll
    for(int i=1;i<64;i<<=1)peak=fmaxf(peak,__shfl_xor(peak,i,64));
    const float a=127.f/(peak>0.f?peak:1.f);
    if(!lane) p.scale[row]=peak*(1.f/127.f);
    #pragma unroll
    for(int j=0;j<4;j++){
        I q;
        #pragma unroll
        for(int k=0;k<8;k++){
            const float t=fminf(127.f,fmaxf(-127.f,fp(y[j][k])*a));
            q[k]=int8_t(__float_as_uint(t+12582912.f)-0x4b400000);
        }
        p.codes[row*256+j*64+lane]=q;
    }
    return;
}

template<bool Builtin>
__global__ __launch_bounds__(256) void normalization(In p) {
    normalize<false,true,Builtin>(p,nullptr,blockIdx.x*4+threadIdx.x/64);
    return;
}

template<int Depth,bool Audit>
__global__ __launch_bounds__(512) void fused(In p){
    __shared__ H tile[4096];
    const int w=threadIdx.x/64,l=threadIdx.x%16,g=threadIdx.x/16%4;
    // Each wave produces two tokens in sequence to bound live state.
    #pragma unroll 1
    for(int j=0;j<2;j++) normalize<true,Audit>(p,tile,blockIdx.x*16+w+8*j);
    __syncthreads();
    const int oi=w*16+l%4*4+l/4;
    const U2* weight=reinterpret_cast<const U2*>(p.w+oi*2048);
    const U2* x=reinterpret_cast<const U2*>(tile)+addr(l,g/2)*2+g%2;
    A acc={};
    #pragma unroll 1
    for(int k=0;k<128;k+=Depth){
        U2 a[Depth],b[Depth];
        #pragma unroll
        for(int j=0;j<Depth;j++){
            int i=k+j;
            // Two K16 slices occupy one 16 x 32 LDS slab.
            int packet=(i&1)*2+g/2;
            int off=addr(l,packet)-addr(l,g/2);
            a[j]=x[(i>>1)*128+off*2];
            b[j]=weight[i*4+g];
        }
        #pragma unroll
        for(int j=0;j<Depth;j++){
            asm volatile("v_mmac_f32_16x16x16_bf16 %0, %1, %2, %0"
                         :"+&v"(acc):"v"(a[j]),"v"(b[j]));
        }
    }
    asm volatile("s_nop 7\n\ts_nop 7":::"memory");
    U2 packed{unsigned(bf(acc[0]))|(unsigned(bf(acc[1]))<<16),
              unsigned(bf(acc[2]))|(unsigned(bf(acc[3]))<<16)};
    p.logits[(blockIdx.x*16+l)*32+w*4+g]=packed;
    return;
}
} // namespace post

extern "C" int ffn_post(hipStream_t stream,int mode,void** a){
    using namespace post;
    In p{(H*)a[0],(H*)a[1],(H*)a[2],(uint16_t*)a[3],(H*)a[4],
         (I*)a[5],(float*)a[6],(U2*)a[7],(H*)a[8]};
    switch(mode){
    case 0: normalization<true><<<2048,256,0,stream>>>(p); break;
    case 5: normalization<false><<<2048,256,0,stream>>>(p); break;
    case 1: fused<8,true><<<512,512,0,stream>>>(p); break;
    case 2: fused<8,false><<<512,512,0,stream>>>(p); break;
    case 3: fused<16,false><<<512,512,0,stream>>>(p); break;
    case 4: fused<4,false><<<512,512,0,stream>>>(p); break;
    default:return -1;
    }
    return int(hipGetLastError());
}
