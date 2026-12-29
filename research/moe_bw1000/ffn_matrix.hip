// HCU 128x128x64. Integer MMAC only. Same S296 weights, no persistent copy.
// Each wave owns a 64x64 matrix. For Gate/Up, the *same* wave receives
// both halves, so no inter-wave transfer is needed for BF16 SwiGLU.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace paired128 {
using V = unsigned __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
using C = int __attribute__((ext_vector_type(4)));
struct Params {
    const int8_t *x,*w;
    const float *sx,*sw;
    const int *end,*rows,*owner;
    const int64_t *perm;
    uint16_t *y;
};

__device__ __forceinline__ void mma(C& c, V a, V b) {
    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3":"=v"(c):"v"(a.xy),"v"(b.xy),"v"(c));
    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3":"=v"(c):"v"(a.zw),"v"(b.zw),"v"(c));
    return;
}
__device__ __forceinline__ unsigned bits(float x) {
    unsigned b=__float_as_uint(x);
    return (b+0x7fff+((b>>16)&1))>>16;
}
__device__ __forceinline__ float bf(float x) {
    return __uint_as_float(bits(x)<<16);
}
__device__ __forceinline__ unsigned product(float g,float u) {
    float e=__builtin_amdgcn_exp2f(-1.4426950408889634f*g);
    return bits((g*u)*__builtin_amdgcn_rcpf(1.f+e));
}
template<bool Xor>
__device__ __forceinline__ int loc(int row,int off) {
    return 4*row+(Xor?(off^((row>>1)&3)):off);
}

template<bool Gate,bool Xor,bool Ping,bool Pack,int Waves=1,int Batch=4>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(Waves))) void square(Params p) {
    constexpr int K=Gate?2048:768, N=Gate?1536:2048, Width=Gate?768:2048, Columns=N/128;
    constexpr int Out=Gate?2:4;
    const int t=threadIdx.x, g=t%64/16, l=t%16, wm=t/64%2, wn=t/128;
    const int tile=blockIdx.x/Columns,n=blockIdx.x%Columns;
    const int e=p.owner[tile];
    if(e>=128) return;
    const int r0=(e?p.end[e-1]:0)+128*(tile-(e?p.rows[e-1]:0));
    const int stop=p.end[e];
    const int origin=Gate?n/2*256+n%2*64:n*128;
    auto index = [&](int r) {
        int row=r0+r;
        if constexpr(Gate)
            return row<stop?int(p.perm[row])>>3:0;
        return row<stop?row:r0;
    };
    V const *ax[2],*bw[2];
    #pragma unroll
    for(int i=0;i<2;i++) {
        int a=t/4+64*i;
        int c=origin+(Gate?i*32+(a%32)+((a/32)%2)*128:a);
        ax[i]=reinterpret_cast<const V*>(p.x+index(a)*K)+t%4;
        int pos=Gate?((c/16)*16*K+(c%16)*64):c*K;
        bw[i]=reinterpret_cast<const V*>(p.w+(e*N*K+pos))+t%4;
    }
    __shared__ V tilebuf[(Ping||Pack)?2048:1024];
    C sum[4][4]={};
    V x[2],w[2];
    auto read=[&](int step) {
        #pragma unroll
        for(int i=0;i<2;i++) {
            x[i]=ax[i][step*4];
            w[i]=bw[i][step*(Gate?64:4)];
        }
    };
    auto emit=[&](int bank) {
        #pragma unroll
        for(int i=0;i<2;i++){
            int j=bank*1024+loc<Xor>(t/4+64*i,t%4);
            tilebuf[j]=x[i];tilebuf[j+512]=w[i];
        }
    };
    read(0); emit(0);
    #pragma unroll 1
    for(int k=0;k<K/64;k++) {
        __syncthreads();
        if(k+1<K/64) read(k+1);
        V rhs[4];
        int off=(Ping?(k&1):0)*1024;
        #pragma unroll
        for(int i=0;i<4;i++)
            rhs[i]=tilebuf[off+512+loc<Xor>(wn*64+i*16+(l%4)*4+l/4,g)];
        #pragma unroll
        for(int base=0;base<4;base+=Batch) {
            V lhs[Batch];
            #pragma unroll
            for(int i=0;i<Batch;i++)
                lhs[i]=tilebuf[off+loc<Xor>(wm*64+(base+i)*16+l,g)];
            #pragma unroll
            for(int i=0;i<Batch;i++)
              #pragma unroll
              for(int j=0;j<4;j++) mma(sum[base+i][j],lhs[i],rhs[j]);
            if constexpr(Batch<4) {
              if(base+Batch<4) {
                // Keep the next LDS read behind the last use of two fragments.
                asm volatile(""::"v"(sum[base+Batch-1][3]):"memory");
              }
            }
        }
        if constexpr(!Ping) __syncthreads();
        if(k+1<K/64) emit(Ping?1-(k&1):0);
    }
    if constexpr(Pack) __syncthreads();
    float sw[4][4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        int c=origin+(Gate?wn*32+j%2*16+j/2*128:wn*64+j*16);
        #pragma unroll
        for(int k=0;k<4;k++) sw[j][k]=p.sw[e*N+c+4*g+k];
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        int row=wm*64+i*16+l;
        float sx=p.sx[index(row)];
        #pragma unroll
        for(int j=0;j<Out;j++) {
            unsigned q[4];
            #pragma unroll
            for(int k=0;k<4;k++){
                float z=(float(sum[i][j][k])*sx)*sw[j][k];
                if constexpr(Gate)
                    q[k]=product(bf(z),bf((float(sum[i][j+2][k])*sx)*sw[j+2][k]));
                else q[k]=bits(z);
            }
            U2 u={q[0]|(q[1]<<16),q[2]|(q[3]<<16)};
            int col=wn*Out*16+j*16+4*g;
            if constexpr(Pack) {
                // Shuffle 8-byte fragments into stripes for contiguous stores.
                int ix=col/4 ^ (row&7);
                reinterpret_cast<U2*>(tilebuf)[row*(Out*8)+ix]=u;
            } else if(r0+row<stop) {
                *reinterpret_cast<U2*>(p.y+(r0+row)*Width+n*(Out*32)+col)=u;
            }
        }
    }
    if constexpr(Pack){
        __syncthreads();
        #pragma unroll
        for(int i=0;i<Out*2;i++){
            int id=t+i*256, row=id/(Out*4),x8=id%(Out*4);
            int pos=row*Out*8+((2*x8)^(row&7));
            U2 a=reinterpret_cast<U2*>(tilebuf)[pos];
            U2 b=reinterpret_cast<U2*>(tilebuf)[pos^1];
            if(r0+row<stop)
                *reinterpret_cast<V*>(p.y+(r0+row)*Width+n*(Out*32)+8*x8)=V{a.x,a.y,b.x,b.y};
        }
    }
}

template<bool G> int launch(hipStream_t st,int mode,Params arg) {
    int blocks=639*(G?12:16);
    switch(mode) {
    case 1: square<G,false,false,false><<<blocks,256,0,st>>>(arg);break;
    case 2: square<G,true,false,false><<<blocks,256,0,st>>>(arg);break;
    case 3: square<G,true,true,false><<<blocks,256,0,st>>>(arg);break;
    case 4: square<G,true,true,true><<<blocks,256,0,st>>>(arg);break;
    case 5: square<G,true,true,false,2><<<blocks,256,0,st>>>(arg);break;
    case 6: square<G,true,true,true,2><<<blocks,256,0,st>>>(arg);break;
    case 7: square<G,true,true,false,2,2><<<blocks,256,0,st>>>(arg);break;
    case 8: square<G,true,true,false,2,1><<<blocks,256,0,st>>>(arg);break;
    default:return -2;
    }
    return int(hipGetLastError());
}
}
extern "C" int ffn_square(hipStream_t st,int gate,int mode,void** a) {
    paired128::Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
        (int*)a[4],(int*)a[5],(int*)a[6],(int64_t*)a[7],(uint16_t*)a[8]};
    return gate?paired128::launch<true>(st,mode,p):paired128::launch<false>(st,mode,p);
}
