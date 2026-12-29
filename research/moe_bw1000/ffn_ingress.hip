// M60. Single-slab, lane-ordered buffer loads from live p16n expert weights.
// The short paths only change the origin of the second wave along M. They
// receive the same live extent, and all 12 blocks of 64 Gate outputs remain.
#include "ffn_mmac.hip"

namespace ingress {
using namespace preload;
using L = int __attribute__((address_space(3)));

// M66. Reorder the 32 Gate channels at global weight load. Each lane then
// owns two adjacent groups of four outputs. Four lane groups fill one 64B
// line with one 16-byte store instruction per participating lane.
template<int Rows>
struct Scales {
    R w[4];
    float x[Rows];
};

template<int Rows>
__device__ __forceinline__ void gather(Params p,int e,int start,int offset,int live,Scales<Rows>& s){
    const int t=threadIdx.x, wn=t/128, g=t/16%4;
    const int first=(t/64%2)*(Rows*16)+t%16;
    #pragma unroll
    for(int i=0;i<Rows;i++){
        int row=first+16*i;
        s.x[i]=p.sx[int(p.perm[offset+(row<live?row:0)])>>3];
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        int col=start+wn*32+g*8+j%2*4+j/2*128;
        s.w[j]=*reinterpret_cast<const R*>(p.sw+e*1536+col);
    }
    return;
}

template<int Rows,bool Wide,bool PackedStore>
__device__ __forceinline__ void close_row(Params p,C (&sum)[Rows][4],int n,int offset,
                    int live,Scales<Rows>& s) {
    const int t=threadIdx.x, wn=t/128, g=t/16%4;
    const int first=(t/64%2)*(Rows*16)+t%16;
    #pragma unroll
    for(int i=0;i<Rows;i++){
        int row=first+16*i;
        V result;
        #pragma unroll
        for(int j=0;j<2;j++){
            unsigned v[4];
            #pragma unroll
            for(int h=0;h<4;h++){
                float a=(float(sum[i][j][h])*s.x[i])*s.w[j][h];
                float b=(float(sum[i][j+2][h])*s.x[i])*s.w[j+2][h];
                v[h]=product(bf(a),bf(b));
            }
            result[j*2]=v[0]|(v[1]<<16);
            result[j*2+1]=v[2]|(v[3]<<16);
        }
        if(row<live) {
            int c=n*(Wide?128:64)+wn*32+g*8;
            auto* dst=p.y+(offset+row)*768+c;
            if constexpr(PackedStore) *reinterpret_cast<V*>(dst)=result;
            else {
                *reinterpret_cast<B*>(dst)=result.xy;
                asm volatile("" ::: "memory");
                *reinterpret_cast<B*>(dst+4)=result.zw;
            }
        }
    }
    return;
}

template<int R,int Schedule,bool Wide,int Layout>
__device__ __forceinline__ void block(Params p,V* buf,int n,int word) {
    constexpr int K=2048, N=1536, B=R*32;
    static_assert(R==4||R==2||R==1);
    int offset=word&65535, live=word>>23, e=(word>>16)&127;
    constexpr int Stride=Wide?512:256;
    int c0=Wide?n*256:n/2*256+n%2*64;
    int t=threadIdx.x, r=t/4, q=(t%4)^((r>>1)&3);
    V ax=view(p.x,8192u*K),bw=view(p.w+e*(N*K),N*K);
    int x[2],w[2];
    #pragma unroll
    for(int j=0;j<2;j++) {
        if(j==0||(!Wide&&R==4)){
            int row=r+64*j;
            int id=offset+(row<live?row:0);
            x[j]=(int(p.perm[id])>>3)*K+q*16;
        }
        int group=Wide?j*2+r/64:j;
        int lane=Layout==0?r%32:(r%16)/4*8+r%4+(r%32)/16*4;
        int c=c0+group*32+lane+(r%64)/32*128;
        w[j]=c/16*(K*16)+c%16*64+q*16;
    }
    int xr=(t/64%2)*(B/2)+t%16;
    int wr=(t/128)*64+(t%4)*4+(t%16)/4;
    V* dst=buf+(t/64)*64;
    auto push=[&](int k){
        #pragma unroll
        for(int j=0;j<2;j++) {
            if constexpr(Schedule==1)
                __builtin_amdgcn_raw_buffer_load_lds(bw,(L*)(dst+512+j*Stride),16,w[j],k*1024,0,0);
            if(j==0||(!Wide&&R==4)){
                if constexpr(Stride<=B*4)
                    __builtin_amdgcn_raw_buffer_load_lds(ax,(L*)(dst+j*256),16,x[j],k*64,0,0);
                else if(t<B*4)
                    __builtin_amdgcn_raw_buffer_load_lds(ax,(L*)(dst+j*256),16,x[j],k*64,0,0);
            }
            if constexpr(Schedule!=1)
                __builtin_amdgcn_raw_buffer_load_lds(bw,(L*)(dst+512+j*Stride),16,w[j],k*1024,0,0);
        }
    };
    C sum[R][4]={};
    Scales<R> factors;
    auto step=[&](int k,bool last){
        int part=(t/16)%4;
        asm volatile("s_waitcnt vmcnt(0)":::"memory");
        __syncthreads();
        V a[R],b[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            if(j<R) a[j]=buf[loc(xr+16*j,part)];
            b[j]=buf[512+loc(wr+16*j,part)];
        }
        if(!last){
            if constexpr(R==4)
                asm volatile(""::"v"(a[0]),"v"(a[1]),"v"(a[2]),"v"(a[3]):"memory");
            if constexpr(R==2)
                asm volatile(""::"v"(a[0]),"v"(a[1]):"memory");
            if constexpr(R==1)
                asm volatile(""::"v"(a[0]):"memory");
            asm volatile(""::"v"(b[0]),"v"(b[1]),"v"(b[2]),"v"(b[3]):"memory");
            __syncthreads();
            push(k+1);
        }
        if constexpr(Schedule==2) {
            #pragma unroll
            for(int h=0;h<2;h++){
                #pragma unroll
                for(int i=0;i<R;i++){
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        auto s=h?a[i].zw:a[i].xy;
                        auto u=h?b[j].zw:b[j].xy;
                        asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+&v"(sum[i][j]):"v"(s),"v"(u));
                    }
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<R;i++){
                #pragma unroll
                for(int j=0;j<4;j++)
                    dot(sum[i][j],a[i],b[j]);
            }
        }
    };
    push(0);
    if constexpr(Layout==3) gather(p,e,c0,offset,live,factors);
    if constexpr(Schedule==3){
        #pragma unroll 1
        for(int k=0;k<31;k++) step(k,false);
        if constexpr(Layout==4) gather(p,e,c0,offset,live,factors);
        step(31,true);
    }else{
        #pragma unroll 1
        for(int k=0;k<32;k++) step(k,k==31);
    }
    if constexpr(Layout==0) finish<true,Wide>(p,sum,e,n,offset,live);
    else {
        static_assert(Layout!=4||Schedule==3);
        if constexpr(Layout<3) gather(p,e,c0,offset,live,factors);
        close_row<R,Wide,(Layout!=1)>(p,sum,n,offset,live,factors);
    }
    return;
}

template<int Narrow,int S,bool Wide=false,int Layout=0>
__global__ __launch_bounds__(Wide?512:256) void gate(Params p) {
    constexpr int Parts=Wide?6:12;
    int n=blockIdx.x%Parts;
    int word=p.packet[blockIdx.x/Parts], live=word>>23;
    if(!word) return;
    __shared__ V buf[Wide?1536:1024];
    if(Narrow==0||live>64) block<4,S,Wide,Layout>(p,buf,n,word);
    else if(Narrow==64||live>32) block<2,S,Wide,Layout>(p,buf,n,word);
    else block<1,S,Wide,Layout>(p,buf,n,word);
    return;
}
}
extern "C" int ffn_ingress(hipStream_t s,int enable,int m,void** a) {
    using namespace ingress;
    if(!enable) return -1;
    Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
             (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    switch(m) {
        #define CALL(ID,N,S) case ID:gate<N,S><<<639*12,256,0,s>>>(p);break
        CALL(1,0,0); CALL(2,64,0); CALL(3,32,0); CALL(4,64,1);
        CALL(5,64,2); CALL(6,64,3);
        #undef CALL
        #define DOUBLE_N(ID,N,S) case ID:gate<N,S,true><<<639*6,512,0,s>>>(p);break
        DOUBLE_N(7,0,0); DOUBLE_N(8,64,0); DOUBLE_N(9,32,0);
        DOUBLE_N(10,64,1); DOUBLE_N(11,64,2); DOUBLE_N(12,64,3);
        #undef DOUBLE_N
        #define OUT(ID,W,S,L) case ID:gate<64,S,W,L><<<639*(W?6:12),(W?512:256),0,s>>>(p);break
        OUT(13,false,0,1); OUT(14,false,0,2); OUT(15,false,0,3);
        OUT(16,false,3,2); OUT(17,false,3,4);
        OUT(18,true,0,1); OUT(19,true,0,2); OUT(20,true,0,3);
        OUT(21,true,3,2); OUT(22,true,3,4);
        #undef OUT
        default:return -1;
    }
    return int(hipGetLastError());
}
