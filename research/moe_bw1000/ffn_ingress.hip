// M60. Single-slab, lane-ordered buffer loads from live p16n expert weights.
// The short paths only change the origin of the second wave along M. They
// receive the same live extent, and all 12 blocks of 64 Gate outputs remain.
#include "ffn_mmac.hip"

namespace ingress {
using namespace preload;
using L = int __attribute__((address_space(3)));

template<int R,int Schedule>
__device__ __forceinline__ void block(Params p,V* buf,int n,int word) {
    constexpr int K=2048, N=1536, B=R*32;
    static_assert(R==4||R==2||R==1);
    int offset=word&65535, live=word>>23, e=(word>>16)&127;
    int c0=n/2*256+n%2*64;
    int t=threadIdx.x, r=t/4, q=(t%4)^((r>>1)&3);
    V ax=view(p.x,8192u*K),bw=view(p.w+e*(N*K),N*K);
    int x[2],w[2];
    #pragma unroll
    for(int j=0;j<2;j++) {
        if(j==0||R==4){
            int row=r+64*j;
            int id=offset+(row<live?row:0);
            x[j]=(int(p.perm[id])>>3)*K+q*16;
        }
        int c=c0+j*32+r%32+r/32*128;
        w[j]=c/16*(K*16)+c%16*64+q*16;
    }
    int xr=(t/64%2)*(B/2)+t%16;
    int wr=(t/128)*64+(t%4)*4+(t%16)/4;
    V* dst=buf+(t/64)*64;
    auto push=[&](int k){
        #pragma unroll
        for(int j=0;j<2;j++) {
            if constexpr(Schedule==1)
                __builtin_amdgcn_raw_buffer_load_lds(bw,(L*)(dst+512+j*256),16,w[j],k*1024,0,0);
            if(j==0||R==4){
                if(R>1||t<128)
                    __builtin_amdgcn_raw_buffer_load_lds(ax,(L*)(dst+j*256),16,x[j],k*64,0,0);
            }
            if constexpr(Schedule!=1)
                __builtin_amdgcn_raw_buffer_load_lds(bw,(L*)(dst+512+j*256),16,w[j],k*1024,0,0);
        }
    };
    C sum[R][4]={};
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
    if constexpr(Schedule==3){
        #pragma unroll 1
        for(int k=0;k<31;k++) step(k,false);
        step(31,true);
    }else{
        #pragma unroll 1
        for(int k=0;k<32;k++) step(k,k==31);
    }
    finish<true>(p,sum,e,n,offset,live);
    return;
}

template<int Narrow,int S>
__global__ __launch_bounds__(256) void gate(Params p) {
    int n=blockIdx.x%12;
    int word=p.packet[blockIdx.x/12], live=word>>23;
    if(!word) return;
    __shared__ V buf[1024];
    if(Narrow==0||live>64) block<4,S>(p,buf,n,word);
    else if(Narrow==64||live>32) block<2,S>(p,buf,n,word);
    else block<1,S>(p,buf,n,word);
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
        default:return -1;
    }
    return int(hipGetLastError());
}
