// M71. Keep 128 x 128 outputs, 8 waves and the original Down weight matrix.
// Each wave owns 16*Rows by 32 results and each lane owns two 4-wide fragments.
// Optional permutation at the W source instead of a cross-wave output transpose.
#include "ffn_mmac.hip"
namespace emit {
using namespace preload;
using L=int __attribute__((address_space(3)));

template<int Chunks,int R,bool Packed,bool Ping,bool Early>
__device__ __forceinline__ void project(Params p,V* buf,int word,int panel){
    constexpr int G=4*Chunks, D=64*Chunks, Width=128, B=32*R;
    constexpr int Last=768/D-1;
    static_assert(!Ping || Chunks==1);
    int offset=word&65535, live=word>>23, e=(word>>16)&127;
    int t=threadIdx.x, lane=t%64, q=lane/16;
    int first=t/64%2*(16*R)+lane%16;
    int wn=t/128, c=panel*Width+wn*32;
    // MMAC assigns output x in lane group q to RHS lane 4*x+q.
    // Fetch q*4+x, then optionally interleave the two fragments at load.
    int col_lane=(lane%4)*4+(lane%16)/4;
    int r=t/G;
    int swz=(t%G)^((r>>(2-Chunks))&(G-1));
    int j=Packed?((r/32)*32+(r%16)/4*8+r%4+r%32/16*4):r;
    int xi[Chunks],wi[Chunks];
    #pragma unroll
    for(int h=0;h<Chunks;h++){
        int add=h*64;
        xi[h]=(offset+(r+add<live?r+add:0))*768+swz*16;
        wi[h]=(panel*Width+j+add)*768+swz*16;
    }
    V ax=view(p.x,65536*768);
    V bw=view(p.w+e*2048*768,2048*768);
    C sum[R][2]={};
    float sx[R];
    preload::R sw[2];
    auto scale=[&](){
        #pragma unroll
        for(int i=0;i<R;i++)
            sx[i]=p.sx[offset+(first+16*i<live?first+16*i:0)];
        #pragma unroll
        for(int h=0;h<2;h++)
            sw[h]=*reinterpret_cast<const preload::R*>(p.sw+e*2048+c+(Packed?q*8+h*4:q*4+h*16));
    };
    auto send=[&](int k) {
        int slab=Ping?(k&1)*1024:0;
        #pragma unroll
        for(int h=0;h<Chunks;h++){
            V* region=buf+slab+(t/64)*64+512*h;
            if(r+h*64<B)
                __builtin_amdgcn_raw_buffer_load_lds(ax,(L*)region,16,xi[h],k*D,0,0);
            __builtin_amdgcn_raw_buffer_load_lds(bw,(L*)(region+Width*G),16,wi[h],k*D,0,0);
        }
    };
    auto loc2=[&](int row,int part){return row*G+(part^((row>>(2-Chunks))&(G-1)));};
    auto round=[&](int k, bool last) {
        asm volatile("s_waitcnt vmcnt(0)":::"memory");
        __syncthreads();
        if(Ping&&!last) send(k+1);
        V a[R][Chunks],b[2][Chunks];
        int slab=Ping?(k&1)*1024:0;
        #pragma unroll
        for(int z=0;z<Chunks;z++){
            #pragma unroll
            for(int i=0;i<R;i++) a[i][z]=buf[slab+loc2(first+16*i,q+z*4)];
            #pragma unroll
            for(int h=0;h<2;h++) b[h][z]=buf[slab+Width*G+loc2(wn*32+col_lane+h*16,q+z*4)];
        }
        if(!Ping && !last){
            #pragma unroll
            for(int z=0;z<Chunks;z++) {
                #pragma unroll
                for(int i=0;i<R;i++) asm volatile(""::"v"(a[i][z]):"memory");
                #pragma unroll
                for(int h=0;h<2;h++) asm volatile(""::"v"(b[h][z]):"memory");
            }
            __syncthreads();
            send(k+1);
        }
        #pragma unroll
        for(int z=0;z<Chunks;z++)
            #pragma unroll
            for(int i=0;i<R;i++)
                #pragma unroll
                for(int h=0;h<2;h++)
                    dot(sum[i][h],a[i][z],b[h][z]);
    };
    send(0);
    #pragma unroll 1
    for(int k=0;k<Last;k++) round(k,false);
    if(Early) scale();
    round(Last,true);
    if(!Early) scale();
    #pragma unroll
    for(int i=0;i<R;i++){
        int row=first+i*16;
        V encoded;
        #pragma unroll
        for(int h=0;h<2;h++){
            unsigned bits[4];
            #pragma unroll
            for(int x=0;x<4;x++)
                bits[x]=rne((float(sum[i][h][x])*sx[i])*sw[h][x]);
            encoded[h*2]=bits[0]|(bits[1]<<16);
            encoded[h*2+1]=bits[2]|(bits[3]<<16);
        }
        if(row<live){
            uint16_t* dst=p.y+(offset+row)*2048+c;
            if(Packed) *reinterpret_cast<V*>(dst+q*8)=encoded;
            else {
                *reinterpret_cast<preload::B*>(dst+q*4)=encoded.xy;
                *reinterpret_cast<preload::B*>(dst+q*4+16)=encoded.zw;
            }
        }
    }
    return;
}

template<int K,bool P,bool D,bool E>
__global__ __launch_bounds__(512) void kernel(Params p) {
    int word=p.packet[blockIdx.x/16], panel=blockIdx.x%16;
    if(!word) return;
    __shared__ V buf[(D?2:K)*1024];
    if((word>>23)>64) project<K,4,P,D,E>(p,buf,word,panel);
    else if((word>>23)>32) project<K,2,P,D,E>(p,buf,word,panel);
    else project<K,1,P,D,E>(p,buf,word,panel);
    return;
}
}
extern "C" int ffn_emit(hipStream_t stream,int gate,int mode,void** a){
    using namespace emit;
    if(gate) return -1;
    Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
             (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    switch(mode){
        #define TRY(ID,K,P,D,E) case ID:kernel<K,P,D,E><<<639*16,512,0,stream>>>(p);break
        TRY(1,2,false,false,false); TRY(2,2,true,false,false);
        TRY(3,2,true,false,true); TRY(4,2,false,false,true);
        TRY(5,1,false,false,false); TRY(6,1,true,false,false);
        TRY(7,1,false,true,false); TRY(8,1,true,true,false);
        #undef TRY
        default:return -1;
    }
    return int(hipGetLastError());
}
