// M46. A ring in registers ahead of a single LDS buffer. 128x128 per CTA.
// Packet, panel and output descriptors follow the live fused route.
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
template<bool Gate,bool Buffer,int Depth,int Tail,bool Fast=false>
__global__ __launch_bounds__(256) void tile(Params p) {
    constexpr int K=Gate?2048:768,N=Gate?1536:2048,W=Gate?768:2048,D=Gate?2:4;
    constexpr int steps=K/64;
    static_assert((Depth==1||Depth==2)&&(Tail==0||Tail==2));
    const int t=threadIdx.x,wm=(t/64)&1,wn=t/128,l=t%16,g=(t/16)%4;
    const int n=blockIdx.x%(N/128);
    const int desc=p.packet[blockIdx.x/(N/128)];
    if(!desc) return;
    const int offset=desc&65535, e=(desc>>16)&127, live=desc>>23;
    const int c0=Gate?n/2*256+n%2*64:n*128;
    const int8_t *wbase=p.w+e*(N*K);
    const V av=view(p.x,K*(Gate?8192u:65536u)),wv=view(wbase,N*K);
    auto source=[&](int i){
        int id=offset+(i<live?i:0);
        if constexpr(Gate) return int(p.perm[id])>>3;
        return id;
    };
    const int r=t/4,q0=t%4;
    int ix[2],iw[2];
    #pragma unroll
    for(int i=0;i<2;i++) {
        int h=r+64*i;
        int c=c0+(Gate?i*32+r%32+r/32*128:h);
        ix[i]=source(h)*K+q0*16;
        iw[i]=(Gate?c/16*(K*16)+c%16*64:c*K)+q0*16;
    }
    auto fetch=[&](int k,Slab& s){
        #pragma unroll
        for(int i=0;i<2;i++){
            int offa=k*64,offb=k*(Gate?1024:64);
            if constexpr(Buffer) {
                s.x[i]=read4(av,ix[i],offa,0);
                s.w[i]=read4(wv,iw[i],offb,0);
            } else {
                s.x[i]=*reinterpret_cast<const V*>(p.x+ix[i]+offa);
                s.w[i]=*reinterpret_cast<const V*>(wbase+iw[i]+offb);
            }
        }
    };
    __shared__ V buf[1024];
    auto put=[&](Slab& s){
        #pragma unroll
        for(int i=0;i<2;i++){
            int pos=loc(r+64*i,q0);
            buf[pos]=s.x[i];
            buf[512+pos]=s.w[i];
        }
    };
    auto fence=[&](){
        if constexpr(Fast)
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier":::"memory");
        else __syncthreads();
    };
    const int xr=wm*64+l,wr=wn*64+(l%4)*4+l/4;
    C sum[4][4]={};
    auto consume=[&](Slab& next,bool last){
        V x[4],w[4];
        fence();
        #pragma unroll
        for(int j=0;j<4;j++){
            x[j]=buf[loc(xr+16*j,g)];
            w[j]=buf[512+loc(wr+16*j,g)];
        }
        dots<0,4-Tail>(sum,x,w);
        if(!last){
            if constexpr(Tail>0) {
                // Materialize all outstanding LDS operands before overwriting
                // the current slab. Pure register MMACs can follow the publish.
                asm volatile(""::"v"(x[2]),"v"(x[3]),"v"(w[0]),"v"(w[1]),
                             "v"(w[2]),"v"(w[3]),"v"(sum[1][3]):"memory");
            }
            fence();
            put(next);
        }
        dots<4-Tail,4>(sum,x,w);
    };
    Slab now,later;
    fetch(0,now);
    put(now);
    if constexpr(Depth==2) fetch(1,now);
    #pragma unroll 1
    for(int k=0;k<steps-Depth;k++) {
        if constexpr(Depth==1) {
            fetch(k+1,now);
            consume(now,false);
        } else {
            fetch(k+2,later);
            consume(now,false);
            now=later;
        }
    }
    if constexpr(Depth==2) consume(now,false);
    consume(now,true);
    R sw[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        int c=c0+(Gate?wn*32+j%2*16+j/2*128:wn*64+j*16);
        sw[j]=*reinterpret_cast<const R*>(p.sw+e*N+c+g*4);
    }
    #pragma unroll
    for(int i=0;i<4;i++){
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
                const int col=n*D*32+wn*D*16+j*16+g*4;
                *reinterpret_cast<B*>(p.y+(offset+row)*W+col)=B{v[0]|v[1]<<16,v[2]|v[3]<<16};
            }
        }
    }
    return;
}
template<bool G>
int call(hipStream_t stream, Params p,int option) {
    const int grid=639*(G?12:16);
    switch(option){
        case 1:tile<G,false,1,0><<<grid,256,0,stream>>>(p);break;
        case 2:tile<G,true,1,0><<<grid,256,0,stream>>>(p);break;
        case 3:tile<G,true,1,2><<<grid,256,0,stream>>>(p);break;
        case 4:tile<G,true,2,2><<<grid,256,0,stream>>>(p);break;
        case 5:tile<G,true,2,2,true><<<grid,256,0,stream>>>(p);break;
        case 6:tile<G,true,1,2,true><<<grid,256,0,stream>>>(p);break;
        default:return -1;
    }
    return int(hipGetLastError());
}
}
extern "C" int ffn_ring(hipStream_t stream,int gate,int mode,void** a) {
    preload::Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
                      (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    return gate?preload::call<true>(stream,p,mode):preload::call<false>(stream,p,mode);
}
