// Cooperative full-row Gate/Up. 16 waves own 48 product channels each.
// The live 16N x 64K Decode-compatible panel is read without repacking.
// Permute K identically in both operands so each lane fetches a full 16B.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace rowcoop {
using U4=unsigned __attribute__((ext_vector_type(4)));
using U2=unsigned __attribute__((ext_vector_type(2)));
using I4=int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void add(I4& a,U4 x,U4 y) {
    asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+v"(a):"v"(x.xy),"v"(y.xy));
    asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0":"+v"(a):"v"(x.zw),"v"(y.zw));
    return;
}

__device__ __forceinline__ float bf(float x) {
    const auto u=__float_as_uint(x);
    return __uint_as_float((u+0x7fff+((u>>16)&1))&0xffff0000u);
}

__device__ __forceinline__ float product(float x,float y) {
    float ex=__builtin_amdgcn_exp2f((-1.4426950408889634f)*x);
    return bf((x*y)*__builtin_amdgcn_rcpf(1.0f+ex));
}

__device__ __forceinline__ unsigned code(float v,float scale) {
    float safe=scale>0.f?scale:1.f;
    float inv=1.0f/safe;
    float q=v*inv;
    q=__builtin_fmaf(__builtin_fmaf(-q,safe,v),inv,q);
    return __float_as_uint(fminf(127.f,fmaxf(-127.f,q))+12582912.f)&255;
}

struct Args {
    const int8_t *x,*w;
    const float *xs,*ws;
    const int *ends,*tiles,*owner;
    const int64_t *order;
    int8_t *c;
    float *s;
};

template<int Rows>
__global__ __launch_bounds__(1024) void whole(Args a) {
    constexpr int M=Rows/16;
    static_assert(Rows%16==0 && Rows<=128);
    const int tid=threadIdx.x,wave=tid/64,l=tid%16,g=tid%64/16;
    const int tile=blockIdx.x, e=a.owner[tile];
    if(e>=128) return;
    const int start=e?a.ends[e-1]:0, end=a.ends[e], first=e?a.tiles[e-1]:0;
    const int base=start+(tile-first)*Rows;
    __shared__ U4 sm[Rows*4];
    __shared__ unsigned peak[Rows];
    __shared__ float scalex[Rows];
    const bool fetch=tid<Rows*4;
    const int local=tid/4, user=tid%4;
    const int tok=fetch && base+local<end ? int(a.order[base+local])>>3 : 0;
    if(fetch && !user){ peak[local]=0;scalex[local]=a.xs[tok]; }
    const U4* x=reinterpret_cast<const U4*>(a.x+tok*2048)+user;
    // Raw MMAC column at register b is g+4*b. Read RHS rows through
    // this involution to retain the row-wise contiguous epilogue 4*g+b.
    const U4* w=reinterpret_cast<const U4*>(a.w+e*(1536*2048))+((l%4)*4+l/4)*4+g;
    int offsets[3];
    #pragma unroll
    for(int j=0;j<3;++j) {
        int c0=wave*3+j;
        offsets[j]=(c0/8*16+c0%8)*2048;
    }
    I4 accum[M][6]={};
    #pragma unroll 1
    for(int k=0;k<32;++k) {
        U4 b[6];
        #pragma unroll
        for(int j=0;j<3;++j) {
            b[2*j]=w[offsets[j]+k*64];
            b[2*j+1]=w[offsets[j]+16384+k*64];
        }
        U4 next;
        if(fetch) next=x[k*4];
        __syncthreads();
        if(fetch) sm[user*Rows+local]=next;
        __syncthreads();
        #pragma unroll
        for(int i=0;i<M;++i) {
            U4 u=sm[g*Rows+i*16+l];
            #pragma unroll
            for(int j=0;j<6;++j) add(accum[i][j],u,b[j]);
        }
    }
    // Block max covers all 3 x 4 x 4 x 16 = 768 columns. Accumulators
    // are dead before the collective and no intermediate is written to GM.
    float vals[M][3][4];
    #pragma unroll
    for(int i=0;i<M;++i) {
        float r=scalex[16*i+l];
        float m=0.f;
        #pragma unroll
        for(int j=0;j<3;++j) {
            const int firstcol=e*1536+(offsets[j]/2048)*16+4*g;
            #pragma unroll
            for(int b=0;b<4;++b) {
                float v=product(bf(float(accum[i][2*j][b])*r*a.ws[firstcol+b]),
                                bf(float(accum[i][2*j+1][b])*r*a.ws[firstcol+b+128]));
                m=fmaxf(m,fabsf(v));
                vals[i][j][b]=v;
            }
        }
        m=fmaxf(m,__shfl_xor(m,16));
        m=fmaxf(m,__shfl_xor(m,32));
        if(!g) atomicMax(peak+i*16+l,__float_as_uint(m));
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<M;++i) {
        int row=base+16*i+l;
        float s=__uint_as_float(peak[16*i+l])*(1.f/127.f);
        if(row<end) {
            if(!wave && !g) a.s[row]=s;
            #pragma unroll
            for(int j=0;j<3;++j) {
                unsigned q=0;
                #pragma unroll
                for(int b=0;b<4;++b) q|=code(vals[i][j][b],s)<<(b*8);
                reinterpret_cast<unsigned*>(a.c+row*768)[wave*12+j*4+g]=q;
            }
        }
    }
    return;
}
}

namespace rowcoop {
// Each wave covers 48 product channels per phase. Four phases preserve
// one final scale. The first two panels have a disjoint 48 KiB LDS store
// at M=64, the last two are live in packed registers.
template<int Rows, int InLds>
__global__ __launch_bounds__(256) void phased(Args a) {
    constexpr int M=Rows/16;
    constexpr int Stages=4;
    static_assert(InLds*Rows<=128 && (Rows==32 || Rows==64));
    const int tid=threadIdx.x,wave=tid/64,l=tid%16,g=tid%64/16;
    const int tile=blockIdx.x,e=a.owner[tile];
    if(e>=128) return;
    const int start=e?a.ends[e-1]:0, end=a.ends[e], first=e?a.tiles[e-1]:0;
    const int base=start+(tile-first)*Rows;
    __shared__ U4 sm[Rows*4];
    __shared__ unsigned peak[Rows];
    __shared__ float scalex[Rows];
    __shared__ U2 saved[(InLds>0?InLds:1)*M*3*256];
    U2 local_part[Stages>InLds?Stages-InLds:1][M][3];
    const bool fetch=tid<Rows*4;
    const int local=tid/4, user=tid%4;
    const int tok=fetch && base+local<end ? int(a.order[base+local])>>3 : 0;
    if(fetch && !user){peak[local]=0;scalex[local]=a.xs[tok];}
    const U4* x=reinterpret_cast<const U4*>(a.x+tok*2048)+user;
    const U4* w=reinterpret_cast<const U4*>(a.w+e*(1536*2048))+((l%4)*4+l/4)*4+g;
    float maximum[M]={};
    #pragma unroll
    for(int phase=0;phase<Stages;++phase) {
        int offsets[3];
        #pragma unroll
        for(int j=0;j<3;++j) {
            int tile_n=phase*12+wave*3+j;
            offsets[j]=(tile_n/8*16+tile_n%8)*2048;
        }
        I4 accum[M][6]={};
        #pragma unroll 1
        for(int k=0;k<32;++k) {
            U4 b[6],next;
            #pragma unroll
            for(int j=0;j<3;++j) {
                b[2*j]=w[offsets[j]+k*64];
                b[2*j+1]=w[offsets[j]+16384+k*64];
            }
            if(fetch) next=x[k*4];
            __syncthreads();
            if(fetch) sm[user*Rows+local]=next;
            __syncthreads();
            #pragma unroll
            for(int i=0;i<M;++i) {
                U4 u=sm[g*Rows+i*16+l];
                #pragma unroll
                for(int j=0;j<6;++j) add(accum[i][j],u,b[j]);
            }
        }
        #pragma unroll
        for(int i=0;i<M;++i) {
            float r=scalex[16*i+l];
            #pragma unroll
            for(int j=0;j<3;++j) {
                const int at=e*1536+(offsets[j]/2048)*16+4*g;
                U2 pack={};
                #pragma unroll
                for(int b=0;b<4;++b) {
                    float v=product(bf(float(accum[i][2*j][b])*r*a.ws[at+b]),
                                    bf(float(accum[i][2*j+1][b])*r*a.ws[at+b+128]));
                    pack[b/2]|=(__float_as_uint(v)>>16)<<(16*(b&1));
                    maximum[i]=fmaxf(maximum[i],fabsf(v));
                }
                // Bind the last use of this group of accumulators to this phase.
                // Otherwise DTK sinks their epilogue across the next K loop.
#ifndef FFN_SINK_EPILOGUE
                asm volatile("" : "+v"(pack), "+v"(maximum[i]) : : "memory");
#endif
                if(phase<InLds) saved[((phase*M+i)*3+j)*256+tid]=pack;
                else local_part[phase-InLds][i][j]=pack;
            }
        }
    }
    #pragma unroll
    for(int i=0;i<M;++i) {
        float z=maximum[i];
        z=fmaxf(z,__shfl_xor(z,16));
        z=fmaxf(z,__shfl_xor(z,32));
        if(!g) atomicMax(peak+i*16+l,__float_as_uint(z));
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<M;++i) {
        const int row=base+i*16+l;
        float s=__uint_as_float(peak[16*i+l])*(1.f/127.f);
        if(row<end) {
            if(!wave && !g) a.s[row]=s;
            #pragma unroll
            for(int phase=0;phase<Stages;++phase) {
                #pragma unroll
                for(int j=0;j<3;++j) {
                    U2 p=phase<InLds?saved[((phase*M+i)*3+j)*256+tid]:local_part[phase-InLds][i][j];
                    unsigned q=0;
                    #pragma unroll
                    for(int b=0;b<4;++b) {
                        float v=__uint_as_float(((p[b/2]>>(16*(b&1)))&65535u)<<16);
                        q|=code(v,s)<<(b*8);
                    }
                    reinterpret_cast<unsigned*>(a.c+row*768)[phase*48+wave*12+j*4+g]=q;
                }
            }
        }
    }
    return;
}
}

extern "C" int ffn_whole(hipStream_t stream,int mode,void** src) {
    rowcoop::Args a;
    static_assert(sizeof(a)==10*sizeof(void*));
    __builtin_memcpy(&a,src,sizeof(a));
    int rows=mode%1000;
    if(rows<=0) return -1;
    const int n=(65536+rows-1)/rows+127;
    switch(mode) {
#define DEF(M) case M: rowcoop::whole<M><<<n,1024,0,stream>>>(a);break
    DEF(32);
    DEF(64);
    DEF(96);
    DEF(128);
#undef DEF
    case 1032:rowcoop::phased<32,0><<<n,256,0,stream>>>(a);break;
    case 5032:rowcoop::phased<32,4><<<n,256,0,stream>>>(a);break;
    case 1064:rowcoop::phased<64,0><<<n,256,0,stream>>>(a);break;
    case 2064:rowcoop::phased<64,1><<<n,256,0,stream>>>(a);break;
    case 3064:rowcoop::phased<64,2><<<n,256,0,stream>>>(a);break;
    default: return -1;
    }
    return static_cast<int>(hipGetLastError());
}
