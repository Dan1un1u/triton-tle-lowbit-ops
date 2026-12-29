// M53. gfx936 raw buffer to LDS, no global-read result in a staging VGPR.
// Only run with the matching M52 lane-order diagnostic. The address xor
// moves from LDS writes to the source address and is undone in LDS reads.
#include "ffn_mmac.hip"

namespace influx {
using namespace preload;
using L=int __attribute__((address_space(3)));

template<bool Gate,int KStep,bool Ping,bool Split=false>
__global__ __launch_bounds__(256) void layer(Params p) {
    constexpr int K=Gate?2048:768, N=Gate?1536:2048, Atom=KStep/4, Steps=K/KStep;
    static_assert(KStep==64||KStep==32);
    using Vec=unsigned __attribute__((ext_vector_type(Atom/4)));
    int n=blockIdx.x%(N/128);
    int word=p.packet[blockIdx.x/(N/128)];
    if(!word) return;
    int offset=word&65535, live=word>>23, e=(word>>16)&127;
    int c0=Gate?(n/2*256+n%2*64):n*128;
    int t=threadIdx.x, r=t/4, q=(t%4)^((r>>1)&3);
    int x[2],w[2];
    V ax=view(p.x,(Gate?8192u:65536u)*K),bw=view(p.w+e*(N*K),N*K);
    #pragma unroll
    for(int i=0;i<2;i++) {
        int row=r+64*i;
        int id=offset+(row<live?row:0);
        if constexpr(Gate) id=int(p.perm[id])>>3;
        x[i]=id*K+q*Atom;
        int c=c0+(Gate?i*32+r%32+r/32*128:row);
        w[i]=(Gate?c/16*(K*16)+c%16*64:c*K)+q*Atom;
    }
    __shared__ Vec buf[Ping?2048:1024];
    int lane=t%16,frag=(t/16)%4;
    int xr=(t/64%2)*64+lane;
    int wr=(t/128)*64+(lane%4)*4+lane/4;
    auto push=[&](int k,int bank) {
        auto dest=buf+bank*1024+(t/64)*64;
        int u=k*KStep;
        int v=Gate?(u/64*1024+u%64):u;
        #pragma unroll
        for(int i=0;i<2;i++) {
            __builtin_amdgcn_raw_buffer_load_lds(ax,(L*)(dest+i*256),Atom,x[i],u,0,0);
            __builtin_amdgcn_raw_buffer_load_lds(bw,(L*)(dest+512+i*256),Atom,w[i],v,0,0);
        }
    };
    C sum[4][4]={};
    push(0,0);
    #pragma unroll 1
    for(int k=0;k<Steps;k++) {
        int bank=Ping?(k&1):0;
        asm volatile("s_waitcnt vmcnt(0)":::"memory");
        __syncthreads();
        if constexpr(Ping){
            if(k+1<Steps) push(k+1,1-bank);
        }
        Vec a[4],b[4];
        #pragma unroll
        for(int j=0;j<4;j++) {
            a[j]=buf[bank*1024+loc(xr+16*j,frag)];
            b[j]=buf[bank*1024+512+loc(wr+16*j,frag)];
        }
        if constexpr(!Ping) {
            // Force all eight operands into registers before the only slab
            // becomes eligible for reuse by the other waves.
            asm volatile(""::"v"(a[0]),"v"(a[1]),"v"(a[2]),"v"(a[3]),
                           "v"(b[0]),"v"(b[1]),"v"(b[2]),"v"(b[3]):"memory");
            __syncthreads();
            if(k+1<Steps) push(k+1,0);
        }
        if constexpr(KStep==64&&!Split) {
            dots<0,4>(sum,a,b);
        } else {
            #pragma unroll
            for(int h=0;h<KStep/32;h++) {
                #pragma unroll
                for(int i=0;i<4;i++) {
                    #pragma unroll
                    for(int j=0;j<4;j++) {
                        B a0{a[i][h*2],a[i][h*2+1]};
                        B b0{b[j][h*2],b[j][h*2+1]};
                        asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+&v"(sum[i][j]):"v"(a0),"v"(b0));
                    }
                }
            }
        }
    }
    finish<Gate>(p,sum,e,n,offset,live);
    return;
}

template<bool Gate>
int call(hipStream_t s,Params p,int m) {
    int grid=639*(Gate?12:16);
    switch(m) {
        case 1:layer<Gate,64,false><<<grid,256,0,s>>>(p);break;
        case 2:layer<Gate,64,true><<<grid,256,0,s>>>(p);break;
        case 3:layer<Gate,32,false><<<grid,256,0,s>>>(p);break;
        case 4:layer<Gate,32,true><<<grid,256,0,s>>>(p);break;
        case 5:layer<Gate,64,false,true><<<grid,256,0,s>>>(p);break;
        case 6:layer<Gate,64,true,true><<<grid,256,0,s>>>(p);break;
        default:return -1;
    }
    return int(hipGetLastError());
}
}
extern "C" int ffn_direct(hipStream_t s,int gate,int m,void** a) {
    preload::Params p{(int8_t*)a[0],(int8_t*)a[1],(float*)a[2],(float*)a[3],
                      (int*)a[4],(int64_t*)a[5],(uint16_t*)a[6]};
    return gate?influx::call<true>(s,p,m):influx::call<false>(s,p,m);
}
