// M212. One global reader per fragment. Its wave can reuse the value while
// the other consumers fetch the unchanged copy from LDS. Both the load and
// write ownership controls use the same cyclic ordering of output tiles.
#include "ffn_mmac.hip"

namespace selfread {
using namespace preload;
struct Input { V x, lo, hi; };

__device__ __forceinline__ int lane_order(int row,int part) {
    // Transpose the subfields exactly once. For w = 4*(lane%4)+lane/4,
    // the inverse subfield transpose reconstructs the physical lane.
    return (row/16)*64+part*16+row%4*4+(row%16)/4;
}

template<int R,int Owners,int Pass,int Layout=0>
__device__ __forceinline__ void run(Params p,int word,int slot,V* slab) {
    static_assert((Pass & Owners)==Pass);
    constexpr int X=1,W=2;
    constexpr int K=2048,N=1536,Pitch=2112;
    int first=word&65535, valid=word>>23, expert=(word>>16)&127;
    int t=threadIdx.x, lane=t%16, q=t/16%4, m=t/64%2, n=t/128;
#ifdef BW_LANE_STORAGE
    // Each 512-thread CTA has eight full waves. Keep the wave coordinate
    // scalar in all M213 layout controls, including the two short paths.
    unsigned wave=__builtin_amdgcn_readfirstlane(unsigned(t)>>6);
    n=wave>>1; m=wave&1;
#endif
    int wr=t%4*4+lane/4;
    // Keep both short paths identical across schedules. The active matrix
    // still covers the whole CTA and all 512 threads reach every barrier.
    int ax=Owners&X ? m*64+n*16+lane : t/4;
    int aw=Owners&W ? wr : t/4%16;
    int tx=Owners&X ? q : t%4;
    int tw=Owners&W ? q : t%4;
    int xoff=first+(ax<valid?ax:0);
    int token=int(p.perm[xoff])>>3;
    int cx=token*Pitch+tx*16;
    int col0=slot*256+n*32+m*16+aw;
    int cw=(col0/16)*(K*16)+((Layout&2)?lane_order(aw,tw)*16:(col0%16)*64+tw*16);
    V dx=view(p.x,8192u*Pitch), dw=view(p.w+expert*(N*K),N*K);
    auto target=[&](int r,int u){return 512+((Layout&1)?lane_order(r,u):loc(r,u));};
    int wx=loc(ax,tx), ww=target(n*64+m*16+aw,tw);
    auto fetch=[&](int i){
        Input v{};
        if(R==4 || ax<32*R) v.x=read4(dx,cx+i*64,0,0);
        v.lo=read4(dw,cw+i*1024,0,0);
        v.hi=read4(dw,cw+i*1024+128*K,0,0);
        return v;
    };
    auto write=[&](const Input& v){
        if(R==4 || ax<32*R) slab[wx]=v.x;
        slab[ww]=v.lo;
        slab[ww+128]=v.hi;
    };
    auto xr=[&](int i){return m*(R*16)+(i^(n&(R-1)))*16+lane;};
    auto wc=[&](int j){return slot*256+n*32+((j%2)^m)*16+(j/2)*128;};
    C acc[R][4]={};
    Input current=fetch(0);
    write(current);
    auto phase=[&](int k,bool last){
        Input next{};
        if(!last) next=fetch(k+1);
        __syncthreads();
        V a[R],b[4];
        #pragma unroll
        for(int i=0;i<R;i++){
            if((Pass&X) && i==0) a[i]=current.x;
            else a[i]=slab[loc(xr(i),q)];
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            if((Pass&W) && !(j&1)) b[j]=j==0?current.lo:current.hi;
            else b[j]=slab[target(n*64+(j^m)*16+wr,q)];
        }
        if(!last) {
            __syncthreads();
            write(next);
            current=next;
        }
        // Two K32 steps. Each half consumes the same eight indices on X and W.
        #pragma unroll
        for(int h=0;h<2;h++){
            #pragma unroll
            for(int i=0;i<R;i++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    auto aa=h?a[i].zw:a[i].xy,bb=h?b[j].zw:b[j].xy;
                    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+&v"(acc[i][j]):"v"(aa),"v"(bb));
                }
            }
        }
    };
    #pragma unroll 1
    for(int k=0;k<31;k++) phase(k,false);
    phase(31,true);
    preload::R sf[4];
    #pragma unroll
    for(int j=0;j<4;j++)
        sf[j]=*reinterpret_cast<const preload::R*>(p.sw+expert*N+wc(j)+q*4);
    #pragma unroll
    for(int i=0;i<R;i++){
        int row=xr(i);
        int id=first+(row<valid?row:0);
        float s=p.sx[int(p.perm[id])>>3];
        #pragma unroll
        for(int j=0;j<2;j++){
            unsigned y[4];
            #pragma unroll
            for(int h=0;h<4;h++){
                float g=(float(acc[i][j][h])*s)*sf[j][h];
                float u=(float(acc[i][j+2][h])*s)*sf[j+2][h];
                y[h]=product(bf(g),bf(u));
            }
            if(row<valid) {
                int c=slot*128+n*32+(j^m)*16+q*4;
                *reinterpret_cast<B*>(p.y+(first+row)*768+c)=B{y[0]|y[1]<<16,y[2]|y[3]<<16};
            }
        }
    }
    return;
}

#ifndef BW_LANE_STORAGE
template<int Id,int Owners,int Pass>
__global__ __launch_bounds__(512) void retain(Params p) {
    int word=p.packet[blockIdx.x/6];
    int count=word>>23;
    if(!count) return;
    __shared__ V slab[1536];
    int slot=blockIdx.x%6;
    if(count>64) run<4,Owners,Pass>(p,word,slot,slab);
    else if(count>32) run<2,0,0>(p,word,slot,slab);
    else run<1,0,0>(p,word,slot,slab);
    return;
}
}
extern "C" int self_read(hipStream_t s,int mode,void** x,int* capacity) {
    using namespace selfread;
    Params p{(int8_t*)x[0],(int8_t*)x[1],(float*)x[2],(float*)x[3],
             (int*)x[4],(int64_t*)x[5],(uint16_t*)x[6]};
    switch(mode){
#define ENTRY(ID,O,B) case ID: if(capacity) return int(hipOccupancyMaxActiveBlocksPerMultiprocessor(capacity,retain<ID,O,B>,512,0)); retain<ID,O,B><<<639*6,512,0,s>>>(p);break
        ENTRY(0,0,0);
        ENTRY(1,1,0); ENTRY(2,1,1);
        ENTRY(3,2,0); ENTRY(4,2,2);
        ENTRY(5,3,0); ENTRY(6,3,1); ENTRY(7,3,2); ENTRY(8,3,3);
#undef ENTRY
        default:return -1;
    }
    return int(hipGetLastError());
}
#else
}
#endif
