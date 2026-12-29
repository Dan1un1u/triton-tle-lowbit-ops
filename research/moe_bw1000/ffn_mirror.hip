// M89. Exchange LDS traffic for redundant private panel loads in Gate.
// 128x256, eight waves as in tier61. Two waves use the same W columns.
// Shared=1 relays Gate through LDS but reads Up twice, once per consumer.
// The activation slab is common to four waves and never duplicated.
#include "ffn_mmac.hip"

namespace mirror {
using namespace preload;

template<int R,int Shared,bool Flip,bool Group>
__device__ __forceinline__ void run(Params p, V* buf, int tile, int word) {
    constexpr int Rows=R*32, Step=512+Shared*512;
    static_assert(Shared>=0 && Shared<=2);
    const int t=threadIdx.x,l=t%16,w=t/64,part=t/16%4;
    const int first=word&65535, e=(word>>16)&127, live=word>>23;
    const int r=t/4, q=(t%4)^((r>>1)&3);
    const int xr=w%2*(R*16)+l;
    const int wr=w/2*32+(l%4)*4+l/4;
    const int xrow=(int(p.perm[first+(r<live?r:0)])>>3);
    const auto px=reinterpret_cast<const V*>(p.x+xrow*2048)+q;
    const auto wp=[&](int c,int slot){
        int col=tile*256+c;
        return reinterpret_cast<const V*>(p.w+e*(1536*2048)+(col/16)*32768+(col%16)*64)+slot;
    };
    const V* weight[4-Shared];
    #pragma unroll
    for(int k=0;k<Shared;k++) weight[k]=wp(r+128*k,q);
    #pragma unroll
    for(int k=2*Shared;k<4;k++) weight[k-Shared]=wp(wr+(k%2)*16+(k/2)*128,part);

    struct Stage { V x, b[4-Shared]; };
    auto prefetch=[&](int i) {
        Stage s;
        if(t<Rows*4) s.x=px[i*4];
        #pragma unroll
        for(int k=0;k<4-Shared;k++) s.b[k]=weight[k][i*64];
        return s;
    };
    C sum[R][4]={};
    Stage s=prefetch(0);
    #pragma unroll 1
    for(int j=0;j<32;j++){
        V* slot=buf+(Flip?(j&1)*Step:0);
        V x[R],b[4];
        #pragma unroll
        for(int i=2*Shared;i<4;i++) b[i]=s.b[i-Shared];
        if constexpr(!Flip) __syncthreads();
        if(t<Rows*4) slot[t]=s.x;
        #pragma unroll
        for(int i=0;i<Shared;i++) slot[t+512*(1+i)]=s.b[i];
        __syncthreads();
        if(j+1<32) s=prefetch(j+1);
        #pragma unroll
        for(int i=0;i<R;i++) x[i]=slot[loc(xr+16*i,part)];
        #pragma unroll
        for(int i=0;i<2*Shared;i++) b[i]=slot[512+loc(wr+i%2*16+i/2*128,part)];
        if constexpr(Group) {
            #pragma unroll
            for(int h=0;h<2;h++) {
                #pragma unroll
                for(int i=0;i<R;i++){
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        B ax=h?x[i].zw:x[i].xy;
                        B bx=h?b[k].zw:b[k].xy;
                        asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
                            :"+&v"(sum[i][k]):"v"(ax),"v"(bx));
                    }
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<R;i++) {
                #pragma unroll
                for(int k=0;k<4;k++) dot(sum[i][k],x[i],b[k]);
            }
        }
    }
    finish<true,true>(p,sum,e,tile,first,live);
    return;
}


template<int S,bool F,bool G>
__global__ __launch_bounds__(512) void gate(Params p) {
    int tile=blockIdx.x%6,word=p.packet[blockIdx.x/6];
    __shared__ V buf[(F?2:1)*512*(1+S)];
    if(word>>23>64) run<4,S,F,G>(p,buf,tile,word);
    else if(word>>23>32) run<2,S,F,G>(p,buf,tile,word);
    else if(word) run<1,S,F,G>(p,buf,tile,word);
    return;
}
}

extern "C" int ffn_mirror(hipStream_t stream,int is_gate,int mode,void** a) {
    if(!is_gate) return -1;
    using namespace mirror;
    Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
             (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    switch(mode){
    #define PANEL(ID,S,F,G) case ID:gate<S,F,G><<<639*6,512,0,stream>>>(p);break
    PANEL(1,2,false,false);PANEL(2,1,false,false);PANEL(3,0,false,false);
    PANEL(4,1,true,false);PANEL(5,0,true,false);
    PANEL(6,1,true,true);PANEL(7,0,true,true);PANEL(8,2,true,true);
    #undef PANEL
    default: return -1;
    }
    return int(hipGetLastError());
}
