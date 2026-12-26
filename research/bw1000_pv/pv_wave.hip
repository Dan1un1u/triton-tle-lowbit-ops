// BW1000 Prefill research. Q and K are signed; P is positive signed INT8.
// A register fragment contains two logical 4-key strips, separated by 16.
// V is permuted once, while staging pages. No P exchange across lanes.
#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstdint>
#include <type_traits>

namespace bwpv {
using namespace du::dumma;
using QA = DUFragment<matrix_a,16,16,32,signed char,row_major>;
using KB = DUFragment<matrix_b,16,16,32,signed char,col_major>;
using CI = DUFragment<accumulator,16,16,32,int>;
using PA = DUFragment<matrix_a,16,16,16,__half,row_major>;
using VB = DUFragment<matrix_b,16,16,16,__half,col_major>;
using CF = DUFragment<accumulator,16,16,16,float>;
using Vec = uint32_t __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
struct alignas(8) Word { uint32_t lo,hi; };
struct alignas(16) Duo { Word a,b; };

struct Args {
    const int* geom;
    const int8_t* q;
    const float* qs;
    const Word* k;
    const float* ks;
    const Word* v;
    const Word* edge;
    const float* meta;
    uint16_t* out;
    uint8_t* flags;
    int n, tail, bf;
    float scale;
};

template<class T>
__device__ __forceinline__ T fragment(Word w) {
    T f;
    static_assert(sizeof(f.x)==sizeof(Word));
    __builtin_memcpy(f.x,&w,8);
    return f;
}

__device__ __forceinline__ Duo pair_at(const Word* src, int at) {
    Duo pair;
    __builtin_memcpy(&pair,__builtin_assume_aligned(src+at,16),16);
    return pair;
}

__device__ __forceinline__ uint32_t low_four(const float *x, float inv) {
    // The FP32 ulp at 1.5*2^23 equals one. One FMA does round-to-even
    // and a byte permute concatenates the low bytes without integer converts.
    uint32_t u[4];
    #pragma unroll
    for (int i=0;i<4;++i)
        u[i]=__float_as_uint(__builtin_fmaf(x[i],inv,12582912.f));
    uint32_t a=__builtin_amdgcn_perm(u[1],u[0],0x01000400);
    uint32_t b=__builtin_amdgcn_perm(u[3],u[2],0x01000400);
    return __builtin_amdgcn_perm(b,a,0x05040100);
}

__device__ __forceinline__ uint32_t half2bits(float x,float y) {
    auto t=__floats2half2_rn(x,y);
    uint32_t r;
    __builtin_memcpy(&r,&t,4);
    return r;
}

__device__ __forceinline__ float maximum(float x) {
    x=fmaxf(x,__shfl_xor(x,16,64));
    return fmaxf(x,__shfl_xor(x,32,64));
}

__device__ __forceinline__ float sum_lanes(float x) {
    x+=__shfl_xor(x,16,64);
    return x+__shfl_xor(x,32,64);
}

__device__ __forceinline__ float peak4(const float* p) {
    float a;
    asm("v_max3_f32 %0, %1, %2, %3" : "=v"(a) : "v"(p[0]),"v"(p[1]),"v"(p[2]));
    return fmaxf(a,p[3]);
}

// Modes with 0x10 and 0x20 are diagnostic bounds ONLY, never model arms.
// 0x10 removes blockwise restoration but leaves the original P127 procedure.
// 0x20 removes data-dependent scaling, only used with 0x10.
template<int X,int T,bool Edge,int Flags=0>
__device__ __forceinline__ void consume(
    const QA (&q)[X][4], const float* qs, const Word* k, const float* ks, const Word* v,
    int row, int lane, int offset, int history, float (&mass)[X], float (&acc)[X][8][4]) {
    constexpr int Tiles=T/16;
    constexpr bool raw=(Flags&16)!=0;
    constexpr bool fixed=(Flags&32)!=0;
    constexpr bool packed=(Flags&64)!=0;
    constexpr bool early=(Flags&128)!=0;
    const int group=lane/16;
    float weights[X][Tiles][4];
    F4 prefetched[Tiles];
    if constexpr(early) {
        #pragma unroll
        for(int t=0;t<Tiles;++t)
            __builtin_memcpy(&prefetched[t],__builtin_assume_aligned(ks+t*16+group*4,16),16);
    }
    float peak[X]={};
    float subtotal[X]={};
    #pragma unroll
    for(int t=0;t<Tiles;++t) {
        F4 scales;
        if constexpr(early) scales=prefetched[t];
        else __builtin_memcpy(&scales,__builtin_assume_aligned(ks+t*16+group*4,16),16);
        CI dot[X];
        #pragma unroll
        for(int x=0;x<X;++x) du_fill_fragment(dot[x],0);
        #pragma unroll
        for(int d=0;d<4;++d) {
            KB b=fragment<KB>(k[(t*4+d)*64+lane]);
            #pragma unroll
            for(int x=0;x<X;++x)
                du_mma_sync(dot[x],q[x][d],b,dot[x]);
        }
        #pragma unroll
        for(int x=0;x<X;++x) {
            float* p=weights[x][t];
            #pragma unroll
            for(int j=0;j<4;++j) {
                float z=static_cast<float>(dot[x].x[j])*scales[j];
                float e=__builtin_amdgcn_exp2f(__builtin_fmaf(z,qs[x],-16.f));
                if constexpr(Edge) {
                    if(offset+16*t+4*group+j>history+(row+16*x)/8) e=0.f;
                }
                p[j]=e;
            }
            subtotal[x]+=(p[0]+p[1])+(p[2]+p[3]);
            if constexpr(!fixed) {
                if constexpr(packed) {
                    float t;
                    asm("v_max3_f32 %0, %1, %2, %3":"=v"(t):"v"(p[0]),"v"(p[1]),"v"(p[2]));
                    asm("v_max3_f32 %0, %1, %2, %3":"=v"(peak[x]):"v"(peak[x]),"v"(t),"v"(p[3]));
                } else peak[x]=fmaxf(peak[x],peak4(p));
            }
        }
    }
    using A = typename std::conditional<Edge,PA,QA>::type;
    using B = typename std::conditional<Edge,VB,KB>::type;
    using C = typename std::conditional<Edge,CF,CI>::type;
    constexpr int Frags=Edge?Tiles:Tiles/2;
    A left[X][Frags];
    float step[X];
    #pragma unroll
    for(int x=0;x<X;++x) {
        mass[x]+=subtotal[x];
        const float a=fixed?0.015625f:fmaxf(maximum(peak[x]),1e-28f);
        const float levels=Edge?1024.f:127.f;
        step[x]=a*(1.0f/levels);
        const float inv=__builtin_amdgcn_rcpf(a)*levels;
        #pragma unroll
        for(int u=0;u<Frags;++u) {
            if constexpr(Edge) {
                const float* p=weights[x][u];
                left[x][u]=fragment<PA>({half2bits(p[0]*inv,p[1]*inv),half2bits(p[2]*inv,p[3]*inv)});
            } else {
                left[x][u]=fragment<QA>({low_four(weights[x][u*2],inv),low_four(weights[x][u*2+1],inv)});
            }
        }
    }
    // Accumulate T positions in INT32 and restore the P step only once.
    #pragma unroll
    for(int group_col=0;group_col<4;++group_col) {
        C dot[X][2];
        #pragma unroll
        for(int x=0;x<X;++x) {
            if constexpr(raw) {
                #pragma unroll
                for(int j=0;j<4;++j) {
                    dot[x][0].x[j]=__float_as_int(acc[x][group_col*2][j]);
                    dot[x][1].x[j]=__float_as_int(acc[x][group_col*2+1][j]);
                }
            } else {
                du_fill_fragment(dot[x][0],0);
                du_fill_fragment(dot[x][1],0);
            }
        }
        #pragma unroll
        for(int u=0;u<Frags;++u) {
            Duo r=pair_at(v, (u*8+group_col*2)*64+lane*2);
            B lo=fragment<B>(r.a), hi=fragment<B>(r.b);
            #pragma unroll
            for(int x=0;x<X;++x) {
                du_mma_sync(dot[x][0],left[x][u],lo,dot[x][0]);
                du_mma_sync(dot[x][1],left[x][u],hi,dot[x][1]);
            }
        }
        #pragma unroll
        for(int x=0;x<X;++x) {
            #pragma unroll
            for(int c=0;c<2;++c) {
                if constexpr(packed&&!raw) {
                    using Pair=float __attribute__((ext_vector_type(2)));
                    Pair s={step[x],step[x]};
                    #pragma unroll
                    for(int j=0;j<4;j+=2) {
                        Pair v={acc[x][group_col*2+c][j],acc[x][group_col*2+c][j+1]};
                        Pair p={float(dot[x][c].x[j]),float(dot[x][c].x[j+1])};
                        asm("v_pk_fma_f32 %0, %1, %2, %3":"=v"(v):"v"(p),"v"(s),"v"(v));
                        acc[x][group_col*2+c][j]=v.x;
                        acc[x][group_col*2+c][j+1]=v.y;
                    }
                } else {
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        float& value=acc[x][group_col*2+c][j];
                        if constexpr(raw) value=__int_as_float(dot[x][c].x[j]);
                        else value=__builtin_fmaf(static_cast<float>(dot[x][c].x[j]),step[x],value);
                    }
                }
            }
        }
    }
    return;
}

template<int W,int X,int T,int Options>
__global__ __launch_bounds__(W*64) void block127(Args a) {
    constexpr int Mode=Options&7;
    constexpr int threads=W*64, R=W*X*16, words=T*16;
    static_assert((words/2)%threads==0);
    const int tid=threadIdx.x, wave=tid/64, lane=tid%64, group=lane/16;
    const int head=blockIdx.y, first=(gridDim.x-1-blockIdx.x)*R;
    const int row=first+wave*(X*16)+lane%16;
    const int flag=head*4096+first/16+wave*X;
    if(!a.geom[0]) {
        if(lane==0) a.flags[flag]=1;
        return;
    }
    const int n=a.n, history=n-8192;
    const Word* k=a.k+head*n*16;
    const float* ks=a.ks+head*n;
    const Word* v=a.v+head*n*16;
    const int stop=history+(first/(8*128)+1)*128-a.tail;
    const int edge0=history+128-a.tail;
    const Word* edge=a.edge+head*(256+n-edge0)*32;
    QA q[X][4];
    float qs[X],mass[X]={};
    float acc[X][8][4]={};
    #pragma unroll
    for(int x=0;x<X;++x) {
        int r=row+16*x;
        const int i=r/8*32+head*8+r%8;
        qs[x]=a.qs[i]*a.scale;
        #pragma unroll
        for(int d=0;d<4;++d) {
            Word word;
            __builtin_memcpy(&word,__builtin_assume_aligned(a.q+128*i+32*d+group*8,8),8);
            q[x][d]=fragment<QA>(word);
        }
    }
    extern __shared__ Word storage[] __attribute__((aligned(16)));
    constexpr bool dual=Mode==3||Mode==5;
    constexpr bool reverse=Mode>=4;
    constexpr bool share=Mode>=2;
    constexpr int copies=words/2/threads;
    constexpr int stride=words*2+(share?T/2:0);
    Vec rk[copies],rv[copies];
    float rs;
    if constexpr(dual) {
        int t0=reverse?stop-T:256;
        #pragma unroll
        for(int j=0;j<copies;++j) {
            rk[j]=reinterpret_cast<const Vec*>(k+t0*16)[tid+j*threads];
            rv[j]=reinterpret_cast<const Vec*>(v+t0*16)[tid+j*threads];
        }
        if(tid<T) rs=ks[t0+tid];
    }
    for(int it=0;it<stop-256;it+=T) {
        int start=reverse?stop-T-it:256+it;
        Word* slot=storage+(dual?((it/T)&1)*stride:0);
        const int off=start*16;
        auto kd=reinterpret_cast<Vec*>(slot);
        auto vd=reinterpret_cast<Vec*>(slot+words);
        auto ka=reinterpret_cast<const Vec*>(k+off);
        auto va=reinterpret_cast<const Vec*>(v+off);
        if constexpr(Mode==0) {
            #pragma unroll
            for(int i=tid;i<words/2;i+=threads) {
                kd[i]=ka[i];
                vd[i]=va[i];
            }
        } else {
            #pragma unroll
            for(int j=0;j<copies;++j) {
                int i=tid+j*threads;
                kd[i]=dual?rk[j]:ka[i];
                vd[i]=dual?rv[j]:va[i];
            }
        }
        auto sk=reinterpret_cast<float*>(slot+words*2);
        if constexpr(share) {
            if(tid<T) sk[tid]=dual?rs:ks[start+tid];
        }
        __syncthreads();
        if constexpr(dual) {
            // The extra load is from a valid prefix/guard on the last step.
            const int step=reverse?-T:T;
            #pragma unroll
            for(int j=0;j<copies;++j) {
                int i=tid+j*threads+step*8;
                rk[j]=ka[i];
                rv[j]=va[i];
            }
            if(tid<T) rs=ks[start+step+tid];
        }
        consume<X,T,false,Options&~7>(q,qs,slot,share?sk:ks+start,slot+words,row,lane,start,history,mass,acc);
        if constexpr(!dual) __syncthreads();
    }
    if constexpr(Options&16) {
        #pragma unroll
        for(int x=0;x<X;++x) {
            #pragma unroll
            for(int j=0;j<32;++j)
                acc[x][j/4][j%4]=float(__float_as_int(acc[x][j/4][j%4]))*0x1p-15f;
        }
    }
    const int limit=history+(first+R)/8;
    // Compact FP16 storage covers the protected prefix and the union of all
    // moving causal suffixes, with no full-length FP16 V materialization.
    for(int t=0;t<256+limit-stop;t+=32) {
        const int start=t<256?t:stop+t-256;
        const int pos=t<256?t:256+start-edge0;
        consume<X,32,true>(q,qs,k+start*16,ks+start,edge+pos*32,row,lane,start,history,mass,acc);
    }
    bool bad=false;
    #pragma unroll
    for(int x=0;x<X;++x) {
        int r=row+16*x;
        int dst=(r/8*32+head*8+r%8)*128;
        float den=sum_lanes(mass[x]);
        bad|=!(den>0x1p-58f && den<0x1p80f);
        float inv=__builtin_amdgcn_rcpf(den);
        #pragma unroll
        for(int c=0;c<8;++c) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                int col=c*16+group+j*4;
                int ch=head*128+col;
                float y=__builtin_fmaf(acc[x][c][j],inv,a.meta[512+ch])*a.meta[ch];
                if(a.bf) reinterpret_cast<__hip_bfloat16*>(a.out)[dst+col]=__hip_bfloat16(y);
                else reinterpret_cast<__half*>(a.out)[dst+col]=__half(y);
            }
        }
    }
    bool retry=__any(bad);
    if(lane==0) a.flags[flag]=retry;
}
} // namespace

extern "C" int bw_pv(const int* geom,const int8_t* q,const float* qs,
                     const bwpv::Word* k,const float* ks,const bwpv::Word* v,
                     const bwpv::Word* edge,const float* meta,uint16_t* out,uint8_t* flags,
                     int n,int tail,int bf,float scale,hipStream_t stream,int variant) {
    if(n<16384||n>32768||n%8192||tail<128||tail>2048||tail%128) return hipErrorInvalidValue;
    bwpv::Args a{geom,q,qs,k,ks,v,edge,meta,out,flags,n,tail,bf,scale};
    #define TILE(ID,W,X,T,M) case ID: bwpv::block127<W,X,T,M><<<dim3(65536/(W*X*16),4),W*64,T*((M&7)>=2?260:256)*((M&7)==3||(M&7)==5?2:1),stream>>>(a);break
    switch(variant) {
    #ifndef PV_FAMILY
    #define PV_FAMILY 0
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 2
        TILE(130,4,2,32,0);
        TILE(131,4,2,64,0);
        TILE(132,4,1,64,0);
        TILE(133,8,1,64,0);
        TILE(134,8,1,128,0);
        TILE(135,4,1,128,0);
    #endif
        TILE(136,4,2,64,1);
    #if PV_FAMILY == 0 || PV_FAMILY == 2
        TILE(137,4,2,64,2);
        TILE(138,4,2,64,3);
        TILE(139,4,2,64,4);
        TILE(140,4,2,64,5);
        TILE(141,8,1,128,1);
        TILE(142,8,1,128,2);
        TILE(143,8,1,128,4);
        TILE(144,8,1,64,2);
        TILE(145,8,1,64,3);
        TILE(146,4,2,32,2);
        TILE(147,4,2,32,3);
        TILE(148,4,2,128,2);
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 3
        TILE(149,4,2,64,17);
        TILE(150,4,2,64,49);
        TILE(151,4,2,64,65);
        TILE(152,4,2,64,129);
        TILE(153,4,2,64,193);
        TILE(154,4,2,32,193);
        TILE(155,4,2,32,17);
        TILE(156,4,2,32,49);
        TILE(157,8,1,128,193);
        TILE(158,8,1,128,17);
        TILE(159,8,1,128,49);
    #endif
        default: return hipErrorInvalidValue;
    }
    #undef TILE
    return hipGetLastError();
}
