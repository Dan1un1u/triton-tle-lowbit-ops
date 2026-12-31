// M244. Public FP16 -> rounded product -> INT8 code+row scale -> FP16.
// Vary only the order of external memory transactions and the peak tree.
// Each wave owns exactly one logical (token, expert) row, no LDS.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace {
using H=_Float16;
using U2=unsigned __attribute__((ext_vector_type(2)));
using U4=unsigned __attribute__((ext_vector_type(4)));

template<bool Negative,bool Direct>
__device__ __forceinline__ float activated(float g) {
    float d=1.f+__builtin_amdgcn_exp2f(-g*1.4426950408889634f);
    float a=Direct ? -__builtin_amdgcn_rcpf(d) :
                    __builtin_amdgcn_rcpf(d*0x1p-64f)*(Negative?-0x1p-64f:0x1p-64f);
    float inv;
    if constexpr(Negative)inv=__builtin_fmaxf(-__builtin_fmaf(__builtin_fmaf(a,d,1.f),a,a),0.f);
    else inv=a==0.f ? 0.f:__builtin_fmaf(__builtin_fmaf(-a,d,1.f),a,a);
    return inv*g;
}
template<bool Negative=false,bool High=false,bool Direct=false>
__device__ __forceinline__ float multiply(float g,unsigned up) {
    unsigned out;
    float val=activated<Negative,Direct>(g);
    // The public FP16 product rounds directly from the mixed multiply.
    if constexpr(High)
        asm("v_fma_mixlo_f16 %0, %1, %2, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "=v"(out) : "v"(val),"v"(up));
    else
        asm("v_fma_mixlo_f16 %0, %1, %2, 0 op_sel_hi:[0,1,0]" : "=v"(out) : "v"(val),"v"(up));
    return float(__builtin_bit_cast(H,(uint16_t)out));
}

template<bool DPP> __device__ __forceinline__ float rowmax(float x){
    if constexpr(!DPP) {
        #pragma unroll
        for(int i=32;i;i>>=1) x=__builtin_fmaxf(x,__shfl_xor(x,i,64));
        return x;
    } else {
        unsigned k=__float_as_uint(x);
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0xb1,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0x4e,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0x124,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0x128,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_ds_swizzle(k,(16<<10)|31));
        k=max(k,__shfl_xor(k,32,64));
        return __uint_as_float(k);
    }
}

template<int Pattern,bool Bypass> __device__ __forceinline__ void get(const unsigned* p,unsigned* out,int lane){
    if constexpr(Pattern==0){
        #pragma unroll
        for(int j=0;j<3;++j){
            auto q=(const U2*)(p+j*128+lane*2);
            U2 x;
            if constexpr(Bypass) x=__builtin_nontemporal_load(q);
            else x=*q;
            out[2*j]=x.x; out[2*j+1]=x.y;
        }
    }else if constexpr(Pattern==1){
        U4 x=*(const U4*)(p+lane*4);
        U2 z=*(const U2*)(p+256+lane*2);
        out[0]=x.x;out[1]=x.y;out[2]=x.z;out[3]=x.w;
        out[4]=z.x;out[5]=z.y;
    }else{
        #pragma unroll
        for(int j=0;j<6;++j)out[j]=p[64*j+lane];
    }
}

template<int Pattern,bool Stream> __device__ __forceinline__
void put(unsigned* p,const unsigned* r,int lane){
    if constexpr(Pattern==0){
        #pragma unroll
        for(int j=0;j<3;j++){
            U2 x={r[2*j],r[2*j+1]};
            U2 *o=(U2*)(p+j*128+lane*2);
            if constexpr(Stream)__builtin_nontemporal_store(x,o);
            else *o=x;
        }
    }else if constexpr(Pattern==1){
        U4 x={r[0],r[1],r[2],r[3]};
        U2 z={r[4],r[5]};
        U4* a=(U4*)(p+lane*4);
        U2* b=(U2*)(p+256+lane*2);
        if constexpr(Stream){
            __builtin_nontemporal_store(x,a);
            __builtin_nontemporal_store(z,b);
        }else{*a=x;*b=z;}
    }else{
        #pragma unroll
        for(int j=0;j<6;++j)p[j*64+lane]=r[j];
    }
}

// M261. Fold the integer offset and output conversion into one FMA.
// Dropping two low bits on this private multiplier makes 3*2^22 times
// it exact in FP32. The row scale used to choose the codes is untouched.
__device__ __forceinline__ float affine_step(float step){
    return __uint_as_float(__float_as_uint(step)&~3u);
}
template<bool Upper> __device__ __forceinline__ unsigned affine_word(
        unsigned previous,float z,float step,float shift){
    unsigned v=previous;
    if constexpr(Upper){
        asm("v_fma_mixhi_f16 %0, %1, %2, %3" : "+v"(v):"v"(z),"v"(step),"v"(shift));
    }else{
        asm("v_fma_mixlo_f16 %0, %1, %2, %3" : "=v"(v):"v"(z),"v"(step),"v"(shift));
    }
    return v;
}
__global__ void affine_domain(unsigned *result){
    unsigned peak_bits=blockIdx.x, lane=threadIdx.x;
    if(lane<2){
        float g=float(__builtin_bit_cast(H,(uint16_t)(peak_bits|(lane<<15))));
        float a=activated<false,false>(g), b=activated<true,true>(g);
        if(__float_as_uint(a)!=__float_as_uint(b)){
            // If both products vanish even for |up| = max finite,
            // every FP16 multiplier gives the same signed zero.
            bool sign=(__float_as_uint(a)>>31)==(__float_as_uint(b)>>31);
            bool tiny=__builtin_fabsf(a)<0x1p-41f && __builtin_fabsf(b)<0x1p-41f;
            atomicAdd(result+(sign && tiny?4:3),1u);
        }
        if(lane==0)atomicAdd(result+5,2u);
    }
    if(lane==255)return;
    float scale=float(__builtin_bit_cast(H,(uint16_t)peak_bits))*(1.f/127.f);
    float step=affine_step(scale), shift=-12582912.f*step;
    // A zero row permits only the zero code.
    if(peak_bits==0 && lane!=127) return;
    float q=float(int(lane)-127);
    float a=12582912.f+q, b=12582912.f-q;
    unsigned bits=affine_word<false>(0,a,step,shift);
    bits=affine_word<true>(bits,b,step,shift);
    uint16_t lo=__builtin_bit_cast(uint16_t,H(q*scale));
    uint16_t hi=__builtin_bit_cast(uint16_t,H((q==0.f?0.f:-q)*scale));
    uint16_t plain=__builtin_bit_cast(uint16_t,H(__builtin_fmaf(a,step,shift)));
    if(bits!=(unsigned(lo)|(unsigned(hi)<<16))) atomicAdd(result,1u);
    if(plain!=lo) atomicAdd(result+1,1u);
    if(lane==127) atomicAdd(result+2,peak_bits?255u:1u);
}

template<int Pattern,bool DPP,bool Stream,bool Add,int Group,bool Bypass=false,int Mode=0>
__global__ __launch_bounds__(64*Group) void public_wave(const unsigned* __restrict__ x,
                                                       unsigned* __restrict__ y){
    const int lane=threadIdx.x%64, row=blockIdx.x*Group+(threadIdx.x/64);
    unsigned a[6],b[6],r[6]={};
    get<Pattern,Bypass>(x+row*768,a,lane);
    get<Pattern,Bypass>(x+row*768+384,b,lane);
    float v[12];
    float t=0.f;
    #pragma unroll
    for(int j=0;j<12;++j){
        const int shift=(j%2)*16;
        float g=float(__builtin_bit_cast(H,(uint16_t)(a[j/2]>>shift)));
        unsigned u=b[j/2]>>shift;
        if constexpr(Add)v[j]=g+float(__builtin_bit_cast(H,(uint16_t)u));
        else if constexpr(Mode&4) {
            if(j&1)v[j]=multiply<(Mode&2)!=0,true,(Mode&32)!=0>(g,b[j/2]);
            else v[j]=multiply<(Mode&2)!=0,false,(Mode&32)!=0>(g,u);
        } else v[j]=multiply<(Mode&2)!=0>(g,u);
        t=__builtin_fmaxf(t,__builtin_fabsf(v[j]));
    }
    float peak=rowmax<DPP>(t);
    float s=peak*(1.f/127.f);
    float safe=s>0.f?s:1.f;
    bool exact=(__float_as_uint(safe)&0xfffff)==0;
    int bump=exact?0:(__builtin_fmaf(safe,127.f,-peak)>safe*0x1p-18f?-4:4);
    float inv=__uint_as_float(__float_as_uint(__builtin_amdgcn_rcpf(safe))+bump);
    float origin=exact?1536.f:12582912.f;
    #pragma unroll
    for(int j=0;j<12;++j){
        float z=__builtin_fmaf(v[j],inv,origin)+(12582912.f-origin);
        // z has low byte equal to the signed code, and equals 2^23*1.5
        // plus the same integer. Subtraction is exact. Only use this
        // alternate reconstruction in the external FP16 test.
        if constexpr(Mode&8){
            float step=affine_step(s), shift=-12582912.f*step;
            if constexpr(Mode&16){
                if(j&1)r[j/2]=affine_word<true>(r[j/2],z,step,shift);
                else r[j/2]=affine_word<false>(0,z,step,shift);
            }else{
                H out=H(__builtin_fmaf(z,step,shift));
                r[j/2]|=(unsigned)__builtin_bit_cast(uint16_t,out)<<((j%2)*16);
            }
        }else{
            float code=(Mode&1)?(z-12582912.f):float((int8_t)__float_as_uint(z));
            H out=H(Add?v[j]:code*s);
            r[j/2]|=(unsigned)__builtin_bit_cast(uint16_t,out)<<((j%2)*16);
        }
    }
    put<Pattern,Stream>(y+row*384,r,lane);
}
}
extern "C" int ffn_public_affine(hipStream_t s,unsigned* result){
    affine_domain<<<31744,256,0,s>>>(result);
    return (int)hipGetLastError();
}
// M252. Expose the resource controls without adding data access to LDS.
extern "C" int ffn_public_limit(int mode,int bytes){
    int count=0;
    switch(mode){
#define L(I,A,B) case I: if(hipOccupancyMaxActiveBlocksPerMultiprocessor( \
        &count,public_wave<0,true,true,A,4,B>,256,bytes)!=hipSuccess)return -2; break
    L(4,false,false);
    L(10,true,false);
    L(11,false,true);
    L(12,true,true);
#define TRY_LIMIT(I,M) case I: if(hipOccupancyMaxActiveBlocksPerMultiprocessor( \
        &count,public_wave<0,true,true,false,4,true,M>,256,bytes)!=hipSuccess)return -2; break
    TRY_LIMIT(13,1);
    TRY_LIMIT(14,2);
    TRY_LIMIT(15,3);
    TRY_LIMIT(16,4);
    TRY_LIMIT(17,7);
    TRY_LIMIT(18,15);
    TRY_LIMIT(19,31);
    TRY_LIMIT(20,39);
    TRY_LIMIT(21,63);
#undef TRY_LIMIT
    default: return -1;
#undef L
    }
    return count;
}
extern "C" int ffn_public_wave(hipStream_t s,const unsigned* x,unsigned* y,int mode,int bytes){
#define K(i,p,d,w,a,g) case i:public_wave<p,d,w,a,g><<<65536/g,64*g,bytes,s>>>(x,y);break
    switch(mode){
    K(0,0,false,false,false,4);
    K(1,0,true,false,false,4);
    K(2,1,true,false,false,4);
    K(3,2,true,false,false,4);
    K(4,0,true,true,false,4);
    K(5,1,true,true,false,4);
    K(6,1,true,false,false,2);
    K(7,1,true,false,false,8);
    K(8,0,true,false,true,4);
    K(9,1,true,false,true,4);
    K(10,0,true,true,true,4);
    case 11:public_wave<0,true,true,false,4,true><<<16384,256,bytes,s>>>(x,y);break;
    case 12:public_wave<0,true,true,true,4,true><<<16384,256,bytes,s>>>(x,y);break;
#define TRY_CASE(I,M) case I: public_wave<0,true,true,false,4,true,M><<<16384,256,bytes,s>>>(x,y);break
    TRY_CASE(13,1);
    TRY_CASE(14,2);
    TRY_CASE(15,3);
    TRY_CASE(16,4);
    TRY_CASE(17,7);
    TRY_CASE(18,15);
    TRY_CASE(19,31);
    TRY_CASE(20,39);
    TRY_CASE(21,63);
#undef TRY_CASE
    default:return -1;
    }
#undef K
    return (int)hipGetLastError();
}
