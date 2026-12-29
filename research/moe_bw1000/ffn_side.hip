// M30. Keep all integer dot products, both BF16 roundings and row-wise scaling.
// Single-owner operand stays in VGPR. Only the opposite side goes through LDS.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace side {
using V = unsigned __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
using C = int __attribute__((ext_vector_type(4)));
struct Params {
    const int8_t *x,*w;
    const float *sx,*sw;
    const int *packet;
    const int64_t *perm;
    uint16_t *y;
};
__device__ __forceinline__ void mma(C& c, V a, V b) {
    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3":"=v"(c):"v"(a.xy),"v"(b.xy),"v"(c));
    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3":"=v"(c):"v"(a.zw),"v"(b.zw),"v"(c));
}
__device__ __forceinline__ unsigned bits(float x) {
    unsigned b=__float_as_uint(x);
    return (b+0x7fff+((b>>16)&1))>>16;
}
__device__ __forceinline__ float bf(float x) {
    return __uint_as_float(bits(x)<<16);
}
__device__ __forceinline__ float sigmoid(float g) {
    float e=__builtin_amdgcn_exp2f(-1.4426950408889634f*g);
    float d=1.f+e;
    float seed=__builtin_amdgcn_rcpf(d*0x1p-64f)*0x1p-64f;
    return __builtin_fmaxf(__builtin_fmaf(__builtin_fmaf(-seed,d,1.f),seed,seed),0.f);
}
__device__ __forceinline__ int loc(int row,int off) {
    return row*4+(off^((row>>1)&3));
}
// Store: send 8-byte output fragments directly or transpose output before writeback.
// PrivateW: 128x32 per wave vs. 32x128. Both cases write 128x128 per CTA.
template<bool Gate,bool PrivateW,bool Ping,bool Store,int Batch=8>
__global__ __launch_bounds__(256) void gemm(Params p) {
    constexpr int K=Gate?2048:768, N=Gate?1536:2048, Width=Gate?768:2048;
    constexpr int M=PrivateW?8:2, D=PrivateW?2:8, U=Gate?D/2:D;
    // A private-W wave consumes two 16-wide dot fragments. For Gate only,
    // the second one is the paired Up, not a new column of the answer.
    constexpr int Stride=PrivateW?U*16:0;
    constexpr int Span=Gate?64:128;
    const int t=threadIdx.x, w=t/64, g=t%64/16, l=t%16,lw=(l%4)*4+l/4;
    const int tile=blockIdx.x/(N/128),n=blockIdx.x%(N/128);
    const int word=p.packet[tile];
    if(!word) return;
    const int r0=word&65535,live=word>>23,e=(word>>16)&127;
    const int origin=Gate?n/2*256+n%2*64:n*128;
    auto index = [&](int r) {
        if constexpr(Gate) return r<live?(int(p.perm[r0+r])>>3):0;
        return r0+(r<live?r:0);
    };
    auto sourceW = [&](int j,int lane) {
        return origin+w*Stride+(j%U)*16+lane+(Gate?j/U*128:0);
    };
    auto wptr = [&](int col,int off) {
        int z=Gate?((col/16)*(16*K)+(col%16)*64):col*K;
        return reinterpret_cast<const V*>(p.w+(e*N*K+z))+off;
    };
    auto xptr = [&](int row,int off) {
        return reinterpret_cast<const V*>(p.x+index(row)*K)+off;
    };
    const V *share[2],*mine[2];
    #pragma unroll
    for (int i=0;i<2;i++) {
        int line=t/4+i*64;
        if constexpr(PrivateW) {
            share[i]=xptr(line,t%4);
            mine[i]=wptr(sourceW(i,lw),g);
        } else {
            share[i]=wptr(sourceW(line/16,line%16),t%4);
            mine[i]=xptr(w*32+i*16+l,g);
        }
    }
    __shared__ V buf[Store?(Gate?1024:2048):(Ping?1024:512)];
    V load[2],priv[2];
    C sum[M][D]={};
    auto fetch=[&](int k) {
        #pragma unroll
        for(int i=0;i<2;i++){
            load[i]=share[i][k*((PrivateW||!Gate)?4:64)];
            priv[i]=mine[i][k*((PrivateW&&Gate)?64:4)];
        }
    };
    auto put=[&](int bank){
        #pragma unroll
        for(int i=0;i<2;i++) buf[bank*512+loc(t/4+64*i,t%4)]=load[i];
    };
    fetch(0);
    put(0);
    #pragma unroll 1
    for(int k=0;k<K/64;k++){
        V held[2]={priv[0],priv[1]};
        bool another=k+1<K/64;
        __syncthreads();
        if(another) fetch(k+1);
        int idx=(Ping?(k&1):0)*512;
        #pragma unroll
        for(int b=0;b<8;b+=Batch) {
            V slab[Batch];
            #pragma unroll
            for(int h=0;h<Batch;h++)
                slab[h]=buf[idx+loc((b+h)*16+(PrivateW?l:lw),g)];
            #pragma unroll
            for(int h=0;h<Batch;h++){
                #pragma unroll
                for(int i=0;i<2;i++) {
                    if constexpr(PrivateW) mma(sum[b+h][i],slab[h],held[i]);
                    else mma(sum[i][b+h],held[i],slab[h]);
                }
            }
            if constexpr(Batch<8){
                if(b+Batch<8) {
                    if constexpr(PrivateW) asm volatile(""::"v"(sum[b+Batch-1][1]):"memory");
                    else asm volatile(""::"v"(sum[1][b+Batch-1]):"memory");
                }
            }
        }
        if constexpr(!Ping) __syncthreads();
        if(another) put(Ping?1-(k&1):0);
    }
    if constexpr(Store) __syncthreads();
    #pragma unroll
    for(int i=0;i<M;i++) {
        int r=(PrivateW?0:w*32)+16*i+l;
        float sx=p.sx[index(r)];
        #pragma unroll
        for(int j=0;j<U;j++) {
            unsigned q[4];
            #pragma unroll
            for(int h=0;h<4;h++){
                int a=e*N+sourceW(j,4*g+h);
                float z=float(sum[i][j][h])*sx*p.sw[a];
                if constexpr(Gate) {
                    float g0=bf(z),u=bf(float(sum[i][j+U][h])*sx*p.sw[a+128]);
                    q[h]=bits((g0*u)*sigmoid(g0));
                } else q[h]=bits(z);
            }
            U2 u={q[0]|(q[1]<<16),q[2]|(q[3]<<16)};
        int col=w*Stride+16*j+4*g;
            if constexpr(Store) {
                int ix=col/4 ^ (r&7);
                reinterpret_cast<U2*>(buf)[r*(Span/4)+ix]=u;
            } else if(r<live) {
                *reinterpret_cast<U2*>(p.y+(r0+r)*Width+n*Span+col)=u;
            }
        }
    }
    if constexpr(Store) {
        __syncthreads();
        #pragma unroll
        for(int h=0;h<Span/16;h++){
            int id=t+h*256,r=id/(Span/8),x=id%(Span/8);
            int pos=r*Span/4+((2*x)^(r&7));
            U2 a=reinterpret_cast<U2*>(buf)[pos];
            U2 b=reinterpret_cast<U2*>(buf)[pos^1];
            if(r<live)
                *reinterpret_cast<V*>(p.y+(r0+r)*Width+n*Span+8*x)=V{a.x,a.y,b.x,b.y};
        }
    }
}
template<bool G> int launch(hipStream_t st,int mode,Params p) {
    int blocks=639*(G?12:16);
    switch(mode) {
    case 1: gemm<G,true,false,false><<<blocks,256,0,st>>>(p); break;
    case 2: gemm<G,false,false,false><<<blocks,256,0,st>>>(p); break;
    case 3: gemm<G,true,true,false><<<blocks,256,0,st>>>(p); break;
    case 4: gemm<G,false,true,false><<<blocks,256,0,st>>>(p); break;
    case 5: gemm<G,true,true,true><<<blocks,256,0,st>>>(p); break;
    case 6: gemm<G,false,true,true><<<blocks,256,0,st>>>(p); break;
    case 7: gemm<G,true,true,false,4><<<blocks,256,0,st>>>(p); break;
    case 8: gemm<G,false,true,false,4><<<blocks,256,0,st>>>(p); break;
    default: return -2;
    }
    return static_cast<int>(hipGetLastError());
}
}
extern "C" int ffn_side(hipStream_t st,int gate,int mode,void** a) {
    side::Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
                   (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    return gate?side::launch<true>(st,mode,p):side::launch<false>(st,mode,p);
}
