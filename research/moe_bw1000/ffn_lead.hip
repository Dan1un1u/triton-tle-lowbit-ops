// M70. Pay 8 KiB, not 24 KiB, to let one input pane run ahead.
// The 3 pane slots hold X, W-low, W-high. One slot has an optional shadow.
// On gfx936 the 512 lanes each publish a contiguous 16-byte word.
#include "ffn_mmac.hip"
namespace partial_pipe {
using namespace preload;
using L=int __attribute__((address_space(3)));

__device__ __forceinline__ void publish(V descriptor,V* where,int v,int u) {
    unsigned addr=__builtin_amdgcn_readfirstlane(unsigned(uintptr_t((L*)where)));
    asm volatile("s_mov_b32 m0, %0\n\ts_nop 1\n\t"
                 "buffer_load_dwordx4 %1, %2, %3 offen lds\n\ts_mov_b32 m0, -1"
                 ::"s"(addr),"v"(v),"s"(descriptor),"s"(u):"memory","m0");
}

// All calls are wave-uniform. The most recent load is kept outstanding
// only when every wave has issued the advertised number of VM operations.
template<int Rows,int Lead,bool Keep,bool Peel>
__device__ __forceinline__ void loop(Params p,V* buf,int word,int n) {
    constexpr int B=Rows*32;
    int offset=word&65535, live=word>>23, e=(word>>16)&127;
    int t=threadIdx.x, r=t/4, q=(t%4)^((r>>1)&3);
    int xx=(int(p.perm[offset+(r<live?r:0)])>>3)*2048+q*16;
    int col0=n*256+r/64*32+r%32+r%64/32*128;
    int ww=(col0/16)*32768+(col0%16)*64+q*16;
    V ax=view(p.x,8192u*2048),bw=view(p.w+e*(1536*2048),1536*2048);
    int xr=(t/64%2)*(B/2)+t%16, wr=(t/128)*64+(t%4)*4+(t%16)/4;
    int part=(t/16)%4, wavebase=(t/64)*64;
    C sum[Rows][4]={};
    auto shift=[&](int slot,int k){
        return (Lead==slot && (k&1))?1536:slot*512;
    };
    auto x=[&](int k){
        if(t<B*4) publish(ax,buf+wavebase+shift(0,k),xx,k*64);
    };
    auto w0=[&](int k){
        publish(bw,buf+wavebase+shift(1,k),ww,k*1024);
    };
    auto w1=[&](int k){
        publish(bw,buf+wavebase+1024,ww+64*2048,k*1024);
    };
    auto lead=[&](int k){
        if constexpr(Lead==0) x(k);
        if constexpr(Lead==1) w0(k);
    };
    auto mainload=[&](int k){
        if constexpr(Lead!=0) x(k);
        if constexpr(Lead!=1) w0(k);
        w1(k);
    };
    auto pending=[&](int k,bool last){
        if constexpr(Keep && (Lead==1 || Rows==4)) {
            if(!last) asm volatile("s_waitcnt vmcnt(1)":::"memory");
            else asm volatile("s_waitcnt vmcnt(0)":::"memory");
        } else asm volatile("s_waitcnt vmcnt(0)":::"memory");
        __syncthreads();
        V a[Rows],b[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            if(j<Rows) a[j]=buf[shift(0,k)+loc(xr+16*j,part)];
            if constexpr(Lead==1)
                b[j]=buf[shift(wr/128+1,k)+loc(wr%128+16*j,part)];
            else b[j]=buf[512+loc(wr+16*j,part)];
        }
        if(!last){
            #pragma unroll
            for(int j=0;j<Rows;j++) asm volatile(""::"v"(a[j]):"memory");
            #pragma unroll
            for(int j=0;j<4;j++) asm volatile(""::"v"(b[j]):"memory");
            __syncthreads();
            mainload(k+1);
            if(k<30) lead(k+2);
        }
        #pragma unroll
        for(int i=0;i<Rows;i++)
            #pragma unroll
            for(int j=0;j<4;j++) dot(sum[i][j],a[i],b[j]);
    };
    // Keep other global reads out of the outstanding VM count at entry.
    asm volatile(""::"v"(xx),"v"(ww):"memory");
    asm volatile("s_waitcnt vmcnt(0)":::"memory");
    lead(0);
    mainload(0);
    lead(1);
    if constexpr(Peel){
        #pragma unroll 1
        for(int k=0;k<30;k+=2) {
            pending(k,false);
            pending(k+1,false);
        }
        pending(30,false);
    } else {
        #pragma unroll 1
        for(int k=0;k<31;k++) pending(k,false);
    }
    pending(31,true);
    finish<true,true>(p,sum,e,n,offset,live);
    return;
}

template<int Lead,bool Keep,bool Peel>
__global__ __launch_bounds__(512) void gate(Params p) {
    int word=p.packet[blockIdx.x/6], n=blockIdx.x%6;
    if(!word) return;
    __shared__ V data[Lead<0?1536:2048];
    if((word>>23)>64) loop<4,Lead,Keep,Peel>(p,data,word,n);
    else if((word>>23)>32) loop<2,Lead,Keep,Peel>(p,data,word,n);
    else loop<1,Lead,Keep,Peel>(p,data,word,n);
    return;
}
}
extern "C" int ffn_lead(hipStream_t stream,int enabled,int mode,void** a){
    using namespace partial_pipe;
    if(!enabled) return -1;
    Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
             (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    switch(mode) {
        #define TRY(ID,L,K,P) case ID:gate<L,K,P><<<639*6,512,0,stream>>>(p);break
        TRY(1,-1,false,false); TRY(2,0,false,false); TRY(3,0,true,false);
        TRY(4,1,false,false); TRY(5,1,true,false);
        TRY(6,-1,false,true); TRY(7,0,true,true); TRY(8,1,true,true);
        #undef TRY
        default:return -1;
    }
    return int(hipGetLastError());
}
