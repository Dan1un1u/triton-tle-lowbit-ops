// M229. Gate/Up and SwiGLU. One 128x64 wave output per column group.
// Four waves partition N. Each weight now has ONE consuming wave.
// Keep the original 16x64 weight panel and 2112-byte activation pitch.
#include "ffn_mmac.hip"

namespace column4 {
using namespace preload;

template<int M, bool Relay, bool Flip, bool Group>
__device__ __forceinline__ void produce(Params p,V* buf,int tile,int word) {
    constexpr int Rows=M*16, Step=512+(Relay?1024:0);
    static_assert(M==2 || M==4 || M==8);
    const int t=threadIdx.x, l=t%16, w=t/64, part=(t/16)%4;
    const int offset=word&65535, live=word>>23, e=(word>>16)&127;
    const int r=t/4,q=(t%4)^((r>>1)&3);
    const int wr=w*32+(l%4)*4+l/4;
    auto src=[&](int i){
        return int(p.perm[offset+(i<live?i:0)])>>3;
    };
    auto col=[&](int k){
        // Lane permutation required by the 16x16x32 integer MMAC fragment.
        return wr+(k%2)*16+(k/2)*128;
    };
    const V* xp[2];
    xp[0]=reinterpret_cast<const V*>(p.x+src(r)*2112)+q;
    if constexpr(M==8) xp[1]=reinterpret_cast<const V*>(p.x+src(r+64)*2112)+q;
    const V* wp[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        const int c=tile*256+(Relay?k*64+r:col(k));
        wp[k]=reinterpret_cast<const V*>(p.w+e*(1536*2048)+(c/16)*32768+(c%16)*64)
             +(Relay?q:part);
    }
    struct Slab4 { V x[2],b[4]; };
    auto fetch=[&](int j){
        Slab4 z;
        if(t<Rows*4) z.x[0]=xp[0][j*4];
        if constexpr(M==8) z.x[1]=xp[1][j*4];
        #pragma unroll
        for(int k=0;k<4;k++) z.b[k]=wp[k][j*64];
        return z;
    };
    C accum[M][4]={};
    Slab4 next=fetch(0);
    #pragma unroll 1
    for(int j=0;j<32;j++){
        V* slot=buf+(Flip?(j&1)*Step:0);
        V x[M], b[4];
        if constexpr(!Flip) __syncthreads();
        if(t<Rows*4) slot[t]=next.x[0];
        if constexpr(M==8) slot[t+256]=next.x[1];
        #pragma unroll
        for(int k=0;k<4;k++) {
            if constexpr(Relay) slot[t+512+k*256]=next.b[k];
            else b[k]=next.b[k];
        }
        __syncthreads();
        if(j<31) next=fetch(j+1);
        #pragma unroll
        for(int i=0;i<M;i++) x[i]=slot[loc(l+16*i,part)];
        if constexpr(Relay){
            #pragma unroll
            for(int k=0;k<4;k++) b[k]=slot[512+loc(col(k),part)];
        }
        if constexpr(Group){
            #pragma unroll
            for(int h=0;h<2;h++){
                #pragma unroll
                for(int i=0;i<M;i++){
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        B ax=h?x[i].zw:x[i].xy;
                        B bw=h?b[k].zw:b[k].xy;
                        asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
                            :"+&v"(accum[i][k]):"v"(ax),"v"(bw));
                    }
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<M;i++){
                #pragma unroll
                for(int k=0;k<4;k++) dot(accum[i][k],x[i],b[k]);
            }
        }
    }
    // The scale, rounding order, BF16 product and row order match S296.
    R sw[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        const int c=tile*256+w*32+j%2*16+j/2*128;
        sw[j]=*reinterpret_cast<const R*>(p.sw+e*1536+c+part*4);
    }
    #pragma unroll
    for(int i=0;i<M;i++){
        const int row=l+i*16;
        const float s=p.sx[src(row)];
        #pragma unroll
        for(int j=0;j<2;j++){
            unsigned y[4];
            #pragma unroll
            for(int h=0;h<4;h++){
                float v=bf((float(accum[i][j][h])*s)*sw[j][h]);
                float u=bf((float(accum[i][j+2][h])*s)*sw[j+2][h]);
                y[h]=product(v,u);
            }
            if(row<live){
                int c=tile*128+w*32+j*16+part*4;
                *reinterpret_cast<B*>(p.y+(offset+row)*768+c)=B{y[0]|y[1]<<16,y[2]|y[3]<<16};
            }
        }
    }
    return;
}

template<bool Relay,bool Flip,bool Group>
__global__ __launch_bounds__(256) void gate(Params p) {
    const int tile=blockIdx.x%6,word=p.packet[blockIdx.x/6];
    __shared__ V buf[(Flip?2:1)*(Relay?1536:512)];
    if((word>>23)>64) produce<8,Relay,Flip,Group>(p,buf,tile,word);
    else if((word>>23)>32) produce<4,Relay,Flip,Group>(p,buf,tile,word);
    else if(word) produce<2,Relay,Flip,Group>(p,buf,tile,word);
    return;
}

template<bool Relay,bool Flip,bool Group>
int run(hipStream_t stream,void** a,int reserve,int* stats){
    auto f=gate<Relay,Flip,Group>;
    if(stats){
        hipFuncAttributes info{};
        auto err=hipFuncGetAttributes(&info,reinterpret_cast<const void*>(f));
        if(err!=hipSuccess)return int(err);
        stats[0]=info.numRegs;
        stats[1]=info.sharedSizeBytes;
        stats[2]=info.localSizeBytes;
        return int(hipOccupancyMaxActiveBlocksPerMultiprocessor(stats+3,f,256,reserve));
    }
    Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
             (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    hipLaunchKernelGGL(f,dim3(639*6),dim3(256),reserve,stream,p);
    return int(hipGetLastError());
}
}

extern "C" int ffn_column4(hipStream_t stream,int mode,void** a,int reserve,int* stats){
    using namespace column4;
    switch(mode){
    case 0:return run<true,false,true>(stream,a,reserve,stats);
    case 1:return run<false,false,true>(stream,a,reserve,stats);
    case 2:return run<false,true,true>(stream,a,reserve,stats);
    case 3:return run<false,false,false>(stream,a,reserve,stats);
    case 4:return run<false,true,false>(stream,a,reserve,stats);
    default:return -1;
    }
}
