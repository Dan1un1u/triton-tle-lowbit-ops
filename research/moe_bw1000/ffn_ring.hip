// M46. A ring in registers ahead of a single LDS buffer. 128x128 per CTA.
// Packet, panel and output descriptors follow the live fused route.
#include "ffn_mmac.hip"
namespace preload {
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
    finish<Gate>(p,sum,e,n,offset,live);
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
