// One Qwen3 W8A8 Decode row at TP1. No conversion of the weight cache.
// The routed input references the actual 128-column Gate/Up interleave.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace {
using U4=uint32_t __attribute__((ext_vector_type(4)));
using S8=uint16_t __attribute__((ext_vector_type(8)));
struct Work {
    const void* x;
    const U4* w;
    const float *xs,*ws;
    const void* ids;
    uint16_t* y;
    int row_stride;
    int dtype;
    bool wide;
};

__device__ __forceinline__ int dot(int a, int b, int c) {
    int t;
    asm("v_dot4_i32_i8 %0, %1, %2, %3":"=v"(t):"v"(a),"v"(b),"v"(c));
    return t;
}

__device__ __forceinline__ uint16_t cast_out(float x,int type) {
    if (type == 1) return __builtin_bit_cast(uint16_t,(_Float16)x);
    uint32_t u=__builtin_bit_cast(uint32_t,x);
    return (u+0x7fff+((u>>16)&1))>>16;
}

// One reciprocal per row, one fused residual refinement per value.
// Very small, large or non-normal scales fall back to ordinary division.
template<int Policy>
__device__ __forceinline__ uint32_t encode8(float value,float s,float inv) {
    float q;
    if constexpr(Policy==1) q=value/s;
    else {
        const float first=value*inv;
        const float rem=__builtin_fmaf(-s,first,value);
        q=__builtin_fmaf(inv,rem,first);
        if(s<0x1p-119f || s>0x1p120f) q=value/s;
    }
    return __builtin_bit_cast(uint32_t,q+12582912.f)&255;
}

template<int N,int K,int C,int Waves,int Fuse=0>
__global__ __launch_bounds__(Waves*64) void wave_mv(Work a) {
    constexpr bool route=N==1536;
    constexpr int stride=K/16;
    constexpr int chunks=stride/64;
    int tid=threadIdx.x, lane=tid%64, wave=tid/64;
    const int task=blockIdx.y;
    int first=(blockIdx.x*Waves+wave)*C;
    int expert=0;
    if constexpr(route) {
        if(a.wide) expert=((const int64_t*)a.ids)[task];
        else expert=((const int*)a.ids)[task];
    }
    U4 x[chunks];
    float xs;
    if constexpr(Fuse) {
        static_assert(Waves==4 && K==4096 && N==2048);
        // Retain the exact BF16 bits until after the 1 x 4096 max.
        const S8* in=(const S8*)a.x;
        const S8 lo=in[tid*2], hi=in[tid*2+1];
        int m=0;
        #pragma unroll
        for(int i=0;i<8;++i) m=max(m,int(max(lo[i]&32767,hi[i]&32767)));
        #pragma unroll
        for(int i=32;i>0;i>>=1) m=max(m,__shfl_xor(m,i,64));
        __shared__ volatile int peaks[4];
        if(lane==0) peaks[wave]=m;
        __syncthreads();
        m=max(max(int(peaks[0]),int(peaks[1])),max(int(peaks[2]),int(peaks[3])));
        xs=m?__builtin_bit_cast(float,uint32_t(m<<16))*(1.f/127.f):1.f;
        const float inv=__builtin_amdgcn_rcpf(xs);
        U4 z;
        #pragma unroll
        for(int j=0;j<4;++j) {
            uint32_t word=0;
            #pragma unroll
            for(int i=0;i<4;++i) {
                const int f=(j%2)*4+i;
                float value=__builtin_bit_cast(float,uint32_t(j<2?lo[f]:hi[f])<<16);
                uint32_t code=encode8<Fuse>(value,xs,inv);
                word|=(code&255u)<<(i*8);
            }
            z[j]=word;
        }
        if constexpr(Fuse==3) {
            // Use the encoded 16-byte vector right here. Share four
            // reduced sums instead of doing a many-to-many A8 exchange.
            __shared__ int partials[4][4*C];
            int sums[4*C];
            int base=blockIdx.x*(4*C);
            #pragma unroll
            for(int j=0;j<4*C;++j) {
                U4 w=a.w[(base+j)*256+tid];
                int acc=0;
                #pragma unroll
                for(int b=0;b<4;++b) acc=dot(w[b],z[b],acc);
                sums[j]=acc;
            }
            #pragma unroll
            for(int step=32;step>0;step>>=1) {
                #pragma unroll
                for(int j=0;j<4*C;++j) sums[j]+=__shfl_xor(sums[j],step,64);
            }
            if(lane==0) {
                #pragma unroll
                for(int j=0;j<4*C;++j) partials[wave][j]=sums[j];
            }
            __syncthreads();
            if(tid<4*C) {
                int sum=partials[0][tid]+partials[1][tid]+partials[2][tid]+partials[3][tid];
                a.y[base+tid]=cast_out(float(sum)*xs*a.ws[base+tid],a.dtype);
            }
            return;
        }
        __shared__ U4 encoded[256];
        encoded[tid]=z;
        __syncthreads();
        #pragma unroll
        for(int i=0;i<chunks;++i) x[i]=encoded[64*i+lane];
    } else {
        int row=a.row_stride==0?0:task;
        const U4* in=(const U4*)a.x;
        xs=a.xs[row];
        #pragma unroll
        for(int i=0;i<chunks;++i) x[i]=in[row*stride+64*i+lane];
    }
    int accum[C];
    #pragma unroll
    for(int j=0;j<C;++j) {
        int z=0;
        #pragma unroll
        for(int i=0;i<chunks;++i) {
            U4 w=a.w[(expert*N+first+j)*stride+64*i+lane];
            #pragma unroll
            for(int b=0;b<4;++b) z=dot(w[b],x[i][b],z);
        }
        accum[j]=z;
    }
    #pragma unroll
    for(int i=32;i>0;i>>=1) {
        #pragma unroll
        for(int j=0;j<C;++j) accum[j]+=__shfl_xor(accum[j],i,64);
    }
    if(lane==0) {
        #pragma unroll
        for(int j=0;j<C;++j) {
            int n=first+j;
            int col=route?(n/256)*128+((n/128)%2)*768+n%128:n;
            float result=float(accum[j])*xs*a.ws[expert*N+n];
            a.y[task*N+col]=cast_out(result,a.dtype);
        }
    }
    return;
}

// D165. The two segments retain the original Gate/Up physical column
// numbers. Both projections now read one [expert,N/PN,K/PK,PN,PK] storage.
// Compare ordinary 64-lane columns with interleaved adjacent columns.
// In the latter, the lane bit for the column is not a reduction dimension.
template<int PN,int PK,int Columns>
__device__ __forceinline__ void panel_columns(Work a, int expert) {
    constexpr int vectors=PK/16, lanes=64/Columns, outputs=Columns==1?2:1;
    constexpr int stride=Columns*outputs;
    static_assert(Columns*vectors<=64 && PN%stride==0);
    static_assert(1536%PN==0 && 2048%PK==0 && (vectors&(vectors-1))==0);
    const int lane=threadIdx.x%64;
    const int task=blockIdx.y;
    const int sub=(lane/vectors)%Columns;
    const int l=lane/(Columns*vectors)*vectors+lane%vectors;
    const int first=(int(blockIdx.x)*2+threadIdx.x/64)*stride+sub;
    const int row=a.row_stride?task:0;
    const auto x=static_cast<const U4*>(a.x)+row*128;
    int sums[outputs]={};
    #pragma unroll
    for(int i=0;i<128/lanes;++i) {
        const int k=i*lanes+l;
        U4 v=x[k];
        #pragma unroll
        for(int j=0;j<outputs;++j) {
            int c=first+j;
            int at=(expert*1536+(c/PN)*PN)*128+(k/vectors*PN+c%PN)*vectors+k%vectors;
            U4 w=a.w[at];
            #pragma unroll
            for(int b=0;b<4;++b) sums[j]=dot(w[b],v[b],sums[j]);
        }
    }
    #pragma unroll
    for(int bit=32;bit>0;bit>>=1) {
        if(bit<vectors || bit>=vectors*Columns) {
            #pragma unroll
            for(int j=0;j<outputs;++j) sums[j]+=__shfl_xor(sums[j],bit,64);
        }
    }
    if(l==0) {
        #pragma unroll
        for(int j=0;j<outputs;++j) {
            int n=first+j;
            int col=(n/256)*128+((n/128)%2)*768+n%128;
            float z=float(sums[j])*a.xs[row]*a.ws[expert*1536+n];
            a.y[task*1536+col]=cast_out(z,a.dtype);
        }
    }
}

template<int PN,int PK,int Columns>
__global__ __launch_bounds__(128) void panel_wave_mv(Work a) {
    const int task=blockIdx.y;
    const int expert=a.wide?int(((const int64_t*)a.ids)[task]):((const int*)a.ids)[task];
    panel_columns<PN,PK,Columns>(a,expert);
}

template<int N,int K>
hipError_t issue(Work a,int mode,hipStream_t stream) {
    constexpr int routes=N==1536?8:1;
    if constexpr(N==1536) {
        if(mode>=40) {
            switch(mode) {
#define PANEL(TAG,NROWS,KBYTES) \
    case TAG: panel_wave_mv<NROWS,KBYTES,1><<<dim3(384,8),128,0,stream>>>(a); break; \
    case TAG+10: panel_wave_mv<NROWS,KBYTES,2><<<dim3(384,8),128,0,stream>>>(a); break; \
    case TAG+20: panel_wave_mv<NROWS,KBYTES,4><<<dim3(192,8),128,0,stream>>>(a); break;
                PANEL(41,1536,64)
                PANEL(42,128,64)
                PANEL(43,16,64)
                PANEL(44,128,128)
                PANEL(45,128,256)
#undef PANEL
#define OCTET(TAG,NROWS,KBYTES) \
    case TAG: panel_wave_mv<NROWS,KBYTES,8><<<dim3(96,8),128,0,stream>>>(a); break;
                OCTET(71,1536,64)
                OCTET(72,128,64)
                OCTET(73,16,64)
                OCTET(74,128,128)
#undef OCTET
                default: return hipErrorInvalidValue;
            }
            return hipGetLastError();
        }
    }
#define LAUNCH(TAG,C,W,F) case TAG: wave_mv<N,K,C,W,F><<<dim3(N/(C*W),routes),64*W,0,stream>>>(a); break;
    if constexpr(N==2048) {
        if(mode>=10) {
            switch(mode) {
                LAUNCH(11,1,4,true)
                LAUNCH(12,2,4,true)
                LAUNCH(14,4,4,true)
                LAUNCH(21,1,4,2)
                LAUNCH(22,2,4,2)
                LAUNCH(24,4,4,2)
                LAUNCH(31,1,4,3)
                LAUNCH(32,2,4,3)
                LAUNCH(34,4,4,3)
                default: return hipErrorInvalidValue;
            }
            return hipGetLastError();
        }
    }
    switch(mode) {
        LAUNCH(1,1,4,false)
        LAUNCH(2,2,4,false)
        LAUNCH(4,4,4,false)
        LAUNCH(5,2,2,false)
        LAUNCH(6,1,2,false)
        LAUNCH(7,2,1,false)
        default: return hipErrorInvalidValue;
    }
#undef LAUNCH
    return hipGetLastError();
}
}

extern "C" int decode_mv(const void* x,const void* w,const float* xs,const float* ws,
                         const void* ids,uint16_t* y,int n,int rows,int wide,int fp16,
                         int mode,hipStream_t stream) {
    Work a{x,(const U4*)w,xs,ws,ids,y,rows==1?0:1,fp16,wide!=0};
    if(n==1536 && ids && (rows==1 || rows==8)) return issue<1536,2048>(a,mode,stream);
    if(n==5120 && rows==1) return issue<5120,2048>(a,mode,stream);
    if(n==2048 && rows==1) return issue<2048,4096>(a,mode,stream);
    return hipErrorInvalidValue;
}

// Check signs and every BF16 mantissa, including the half-integer cases.
// The caller supplies the exact BF16 bits and the producer's FP32 scale.
namespace {
__global__ void round_test(const uint16_t* x,const float* scales,int8_t* bytes,int width) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float s=scales[i/width];
    float value=__builtin_bit_cast(float,uint32_t(x[i])<<16);
    bytes[i]=int8_t(encode8<2>(value,s,__builtin_amdgcn_rcpf(s)));
    return;
}
}
extern "C" int verify_round(const uint16_t* x,const float* s,int8_t* out,int n,int width,hipStream_t stream) {
    if(n<=0 || n%256 || width<=0 || n%width) return hipErrorInvalidValue;
    round_test<<<n/256,256,0,stream>>>(x,s,out,width);
    return hipGetLastError();
}

#ifdef BW_ROUTE_DIAG
namespace {
// Decode only. Values are finite BF16 logits. Collapse signed zero and
// break ties by smaller expert id, matching route_device._rank8.
__device__ __forceinline__ unsigned router_key(unsigned bits, int id) {
    if(!(bits&0x7fff)) bits=0;
    unsigned rank=bits^((bits&0x8000)?0xffff:0x8000);
    return (rank<<7)|(127-id);
}

template<int Lanes>
__device__ __forceinline__ unsigned best_key(unsigned k) {
    #pragma unroll
    for (int b=Lanes/2;b;b>>=1)
        k=max(k,__shfl_xor(k,b,Lanes));
    return k;
}

template<int Lanes,bool Fixed,bool Pair=false,int Width=2>
__global__ __launch_bounds__(128) void rank_wave_mv(Work a, const uint16_t* logits, int* ids, float* prob) {
    const int route=blockIdx.y,l=threadIdx.x%Lanes;
    constexpr int count=128/Lanes;
    unsigned k[count];
    if constexpr(Pair) {
        static_assert(Lanes==64);
        auto word=reinterpret_cast<const uint32_t*>(logits)[l];
        auto a=router_key(word&65535,l*2);
        auto b=router_key(word>>16,l*2+1);
        k[0]=max(a,b);
        k[1]=min(a,b);
    } else {
        #pragma unroll
        for (int j=0;j<count;++j) {
            int at=l+j*Lanes;
            k[j]=router_key(logits[at],at);
        }
    }
    int selected=-1;
    unsigned out=0;
    const bool emit=blockIdx.x==0 && route==7 && threadIdx.x<64;
    // Only the producer of rank 7 needs all 8 ordered keys. Other
    // waves may stop after their own rank. No grid-wide dependencies.
    #pragma unroll
    for (int n=0;n<8;++n) {
        unsigned best=k[0];
        if constexpr(!Pair) {
            #pragma unroll
            for (int j=1;j<count;++j) best=max(best,k[j]);
        }
        best=best_key<Lanes>(best);
        if (l==n) out=best;
        if (n==route) {
            selected=127-(best&127);
            if constexpr(!Fixed) break;
        }
        if constexpr(Pair) {
            if (k[0]==best) { k[0]=k[1]; k[1]=0; }
        } else {
            #pragma unroll
            for (int j=0;j<count;++j) if(k[j]==best) k[j]=0;
        }
    }
    if (emit) {
        unsigned rank=l<8 ? out>>7:0x8000;
        unsigned raw=rank^((rank&0x8000)?0x8000:0xffff);
        float v=__builtin_bit_cast(float,raw<<16);
        float peak=__shfl(v,0,8);
        float x=__expf(v-peak);
        float mass=x;
        #pragma unroll
        for (int b=4;b>0;b>>=1) mass+=__shfl_xor(mass,b,8);
        if (threadIdx.x<8) {
            ids[l]=127-(out&127);
            prob[l]=x/mass;
        }
    }
    // Neither ranks nor probabilities are read back until the next kernel.
    panel_columns<16,64,Width>(a,selected);
}
}

extern "C" int decode_rank_gate(const void* x,const void* w,const float* xs,const float* ws,
                                const uint16_t* logits,int* ids,float* prob,uint16_t* y,
                                int rows,int fp16,int mode,hipStream_t stream) {
    if ((rows!=1 && rows!=8)||!ids||!logits||!prob) return hipErrorInvalidValue;
    Work a{x,(const U4*)w,xs,ws,nullptr,y,rows==1?0:1,fp16,false};
    switch(mode) {
#define RANK_TEST(ID, W, F) case ID: rank_wave_mv<W,F><<<dim3(384,8),128,0,stream>>>(a,logits,ids,prob);break
        RANK_TEST(1,64,false);
        RANK_TEST(2,32,false);
        RANK_TEST(3,16,false);
        RANK_TEST(4,64,true);
        case 5: rank_wave_mv<64,false,true><<<dim3(384,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 6: rank_wave_mv<64,false,true,4><<<dim3(192,8),128,0,stream>>>(a,logits,ids,prob);break;
        case 7: rank_wave_mv<64,false,true,8><<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob);break;
#undef RANK_TEST
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
#endif
