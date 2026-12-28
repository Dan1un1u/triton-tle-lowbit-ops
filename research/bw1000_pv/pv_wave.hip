// BW1000 Prefill research. Q and K are signed; P is positive signed INT8.
// A register fragment contains two logical 4-key strips, separated by 16.
// V is permuted once, while staging pages. No P exchange across lanes.
#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstdint>
#include <type_traits>

#define BW_MASS_LANES (PV_FAMILY==183 || PV_FAMILY==189 || PV_FAMILY==191 || PV_FAMILY==194 || PV_FAMILY==195 || PV_FAMILY==206 || PV_FAMILY==208 || PV_FAMILY==223 || PV_FAMILY==232 || PV_FAMILY==237)
#define BW_RANGE_MASK (PV_FAMILY==174 || BW_MASS_LANES)
#define BW_SUFFIX_GAIN (PV_FAMILY==162 || BW_RANGE_MASK)
#define BW_LOCAL_WIDE (PV_FAMILY==158 || BW_SUFFIX_GAIN)
#define BW_SELECTIVE_PV (PV_FAMILY==143 || BW_LOCAL_WIDE)

namespace bwpv {
using namespace du::dumma;
using QA = DUFragment<matrix_a,16,16,32,signed char,row_major>;
using KB = DUFragment<matrix_b,16,16,32,signed char,col_major>;
using CI = DUFragment<accumulator,16,16,32,int>;
using PA = DUFragment<matrix_a,16,16,16,__half,row_major>;
using VB = DUFragment<matrix_b,16,16,16,__half,col_major>;
using CF = DUFragment<accumulator,16,16,16,float>;
using Vec = uint32_t __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
struct alignas(8) Word { uint32_t lo,hi; };
struct alignas(16) Duo { Word a,b; };

using GByte = const unsigned char __attribute__((address_space(1)));
using LByte = unsigned char __attribute__((address_space(3)));
extern "C" __device__ void global_to_lds(GByte*, LByte*, int, int, int)
    __asm("llvm.amdgcn.global.load.lds");

// 16 KiB slab, 4 waves. Every wave writes its own 4 KiB stripe.
// Each instruction copies one dword per lane. The immediate advances BOTH
// addresses and the invocation supplies only the wave base of the LDS stripe.
template<bool Wait=true>
__device__ __forceinline__ void stripe(const uint32_t* input, uint32_t* lds) {
    int wave=(threadIdx.x/64)*1024;
    int lane=threadIdx.x%64;
    #ifdef TEST_DTK_INTRINSIC
    auto base=(GByte*)(input+wave+lane);
    auto dst=(LByte*)(lds+wave);
    // LLVM requires immarg constants already before loop unrolling.
    global_to_lds(base,dst,4,0,0);
    global_to_lds(base,dst,4,256,0);
    global_to_lds(base,dst,4,512,0);
    global_to_lds(base,dst,4,768,0);
    global_to_lds(base,dst,4,1024,0);
    global_to_lds(base,dst,4,1280,0);
    global_to_lds(base,dst,4,1536,0);
    global_to_lds(base,dst,4,1792,0);
    global_to_lds(base,dst,4,2048,0);
    global_to_lds(base,dst,4,2304,0);
    global_to_lds(base,dst,4,2560,0);
    global_to_lds(base,dst,4,2816,0);
    global_to_lds(base,dst,4,3072,0);
    global_to_lds(base,dst,4,3328,0);
    global_to_lds(base,dst,4,3584,0);
    global_to_lds(base,dst,4,3840,0);
    #else
    auto addr=uint64_t(input+wave+lane);
    auto offset=__builtin_amdgcn_readfirstlane(uint32_t(uintptr_t((LByte*)(lds+wave))));
    asm volatile(
        "s_mov_b32 m0, %0\n\t"
        "s_nop 1\n\t"
        "global_load_dword %1, off offset:0 lds\n\t"
        "global_load_dword %1, off offset:256 lds\n\t"
        "global_load_dword %1, off offset:512 lds\n\t"
        "global_load_dword %1, off offset:768 lds\n\t"
        "global_load_dword %1, off offset:1024 lds\n\t"
        "global_load_dword %1, off offset:1280 lds\n\t"
        "global_load_dword %1, off offset:1536 lds\n\t"
        "global_load_dword %1, off offset:1792 lds\n\t"
        "global_load_dword %1, off offset:2048 lds\n\t"
        "global_load_dword %1, off offset:2304 lds\n\t"
        "global_load_dword %1, off offset:2560 lds\n\t"
        "global_load_dword %1, off offset:2816 lds\n\t"
        "global_load_dword %1, off offset:3072 lds\n\t"
        "global_load_dword %1, off offset:3328 lds\n\t"
        "global_load_dword %1, off offset:3584 lds\n\t"
        "global_load_dword %1, off offset:3840 lds\n\t"
        : : "s"(offset),"v"(addr) : "memory","m0");
    if constexpr(Wait)
        asm volatile("s_waitcnt vmcnt(0)\n\ts_mov_b32 m0, -1":::"memory","m0");
    #endif
    return;
}

#if PV_FAMILY == 25
template<int Which>
__global__ void move_check(const Vec* src, Vec* dst) {
    __shared__ Vec slab[1024];
    int i=blockIdx.x*1024, t=threadIdx.x;
    if constexpr(Which==0) {
        #pragma unroll
        for(int j=0;j<1024;j+=256) slab[t+j]=src[i+t+j];
    } else stripe(reinterpret_cast<const uint32_t*>(src+i),reinterpret_cast<uint32_t*>(slab));
    __syncthreads();
    #pragma unroll
    for(int j=0;j<1024;j+=256) dst[i+t+j]=slab[t+j];
    return;
}
extern "C" int bw_copy(const Vec* src,Vec* dst,int count,int which,hipStream_t stream) {
    if(which) move_check<1><<<count,256,0,stream>>>(src,dst);
    else move_check<0><<<count,256,0,stream>>>(src,dst);
    return hipGetLastError();
}
#endif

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
    uint32_t* cycles;
    #if PV_FAMILY==134 || BW_SELECTIVE_PV
    // Two bits per launched KV head. Never changes the physical page table.
    unsigned head_map=0xe4;
    #endif
};
template<int Mode>
__device__ __forceinline__ uint32_t ticks() {
    if constexpr(Mode==0) return 0;
    __builtin_amdgcn_sched_barrier(0);
    if constexpr(Mode==2) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)"::: "memory");
    uint32_t t=uint32_t(clock64());
    __builtin_amdgcn_sched_barrier(0);
    return t;
}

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

// Control the width of one LDS transaction in experiments where K and V
// always come from the same shared array. Do not use these on the edge path.
template<int Path>
__device__ __forceinline__ Duo read_pair_volatile(const Word* src, int at) {
    using LocalVector=Vec __attribute__((address_space(3)));
    Vec val;
    if constexpr(Path&1024) val=*(const volatile LocalVector*)(src+at);
    else val=*reinterpret_cast<const volatile Vec*>(src+at);
    return Duo{{val.x,val.y},{val.z,val.w}};
}
template<int Path>
__device__ __forceinline__ Word read_word_volatile(const Word* src, int at) {
    using LocalWord=uint64_t __attribute__((address_space(3)));
    uint64_t val;
    if constexpr(Path&1024) val=*(const volatile LocalWord*)(src+at);
    else val=*reinterpret_cast<const volatile uint64_t*>(src+at);
    return Word{uint32_t(val),uint32_t(val>>32)};
}

// Research probe. Non-saturating variants are for the calibration screen only.
// Range reduction at the nearest integer. Polynomials minimize relative error
// for 2^x on [-0.5,0.5]. Exponent injection avoids a float-to-int conversion.
template<int Degree,int Guard>
__device__ __forceinline__ F2 exp_pair(F2 z,F2 scale) {
    constexpr float shift=12582912.f-16.f;
    F2 basis{shift,shift};
    if constexpr(Guard==4) scale=scale*0.5f;
    if constexpr(Guard==5) scale=scale*0.25f;
    if constexpr(Guard==6 || Guard==7) {
        // Normalize to [0,1] with a single packed saturating FMA. Limit the
        // rounded exponent to [-120,120]. A high mass forces the online rescue.
        constexpr float width=Guard==6 ? 240.f : 224.f;
        F2 subscale=scale*(1.0f/width);
        constexpr float center=0.5f-16.f/width;
        F2 c={center,center},mapped;
        asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(mapped):"v"(z),"v"(subscale),"v"(c));
        z=mapped;
        scale=F2{width,width};
        basis=F2{12582912.f-width/2,12582912.f-width/2};
    }
    F2 r=__builtin_elementwise_fma(z,scale,basis);
    F2 x=__builtin_elementwise_fma(z,scale,basis-r);
    F2 v;
    if constexpr(Degree==1) v=__builtin_elementwise_fma(F2{0.68602000f,0.68602000f},x,F2{1.029030f,1.029030f});
    if constexpr(Degree==2) {
        v=__builtin_elementwise_fma(F2{0.238428936f,0.238428936f},x,F2{0.703448006f,0.703448006f});
        v=__builtin_elementwise_fma(v,x,F2{1.00044314f,1.00044314f});
    }
    if constexpr(Degree==3) {
        v=__builtin_elementwise_fma(F2{0.0551716691f,0.0551716691f},x,F2{0.242611122f,0.242611122f});
        v=__builtin_elementwise_fma(v,x,F2{0.693260985f,0.693260985f});
        v=__builtin_elementwise_fma(v,x,F2{0.999928074f,0.999928074f});
    }
    if constexpr(Degree==4) {
        v=__builtin_elementwise_fma(F2{0.0095701019f,0.0095701019f},x,F2{0.05591786f,0.05591786f});
        v=__builtin_elementwise_fma(v,x,F2{0.240247448f,0.240247448f});
        v=__builtin_elementwise_fma(v,x,F2{0.693121815f,0.693121815f});
        v=__builtin_elementwise_fma(v,x,F2{0.999999261f,0.999999261f});
    }
    #pragma unroll
    for(int i=0;i<2;++i) {
        float t=r[i];
        if constexpr(Guard==1)
            asm("v_med3_f32 %0, %1, %2, %3":"=v"(t):"v"(r[i]),"v"(12582912.f-120.f),"v"(12582912.f+110.f));
        if constexpr(Guard==2 || Guard==3) {
            int n=__float_as_int(t)-0x4b400000;
            float e;
            if constexpr(Guard==2)
                asm("v_ldexp_f32 %0, %1, %2":"=v"(e):"v"(v[i]),"v"(n));
            else
                asm("v_ldexp_f32 %0, %1, %2":"=v"(e):"v"(v[i]),"v"(__float_as_int(t)));
            v[i]=e;
        } else v[i]=__uint_as_float(__float_as_uint(v[i])+(__float_as_uint(t)<<23));
    }
    if constexpr(Guard==4) v=(v*v)*65536.f;
    if constexpr(Guard==5) v=((v*v)*(v*v))*0x1p48f;
    return v;
}

// Positive FP32 bit patterns encode a continuous piecewise linear
// approximation. Saturate the exponent before conversion. The endpoint at
// 2^31 maps to NaN and must take the existing guard.
template<int Degree>
__device__ __forceinline__ F2 bit_exp(F2 z,F2 scale) {
    constexpr float b=Degree==1 ? (126.9424673f-16.f)/256.f : 111.f/256.f;
    F2 s=scale*0x1p-8f, c={b,b}, u;
    asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(u):"v"(z),"v"(s),"v"(c));
    F2 bits=u*2147483520.f;
    if constexpr(Degree>1) {
        F2 t=u*256.f;
        F2 f={__builtin_amdgcn_fractf(t.x),__builtin_amdgcn_fractf(t.y)};
        F2 shape=__builtin_elementwise_fma(f,f,-f);
        F2 curvature;
        if constexpr(Degree==2) curvature=F2{0.33976813f,0.33976813f}*8388608.f;
        if constexpr(Degree==3) curvature=__builtin_elementwise_fma(f,F2{0.07822817f,0.07822817f}*8388608.f,F2{0.30449799f,0.30449799f}*8388608.f);
        bits=__builtin_elementwise_fma(shape,curvature,bits);
    }
    return F2{__int_as_float(int(bits.x)),__int_as_float(int(bits.y))};
}

// Map a scaled, centered logit straight to a float bit pattern. In mode 1
// v_cvt_u32_f32 clamps negatives to zero. Track the largest unsigned word
// across all lanes before a large positive input can masquerade as a negative
// number. Mode 2 clips at zero then uses the saturating signed conversion.
// Mode 3 diagnoses signed underflow by using the unsigned maximum as well.
template<int Mode>
__device__ __forceinline__ F2 direct_exp(F2 z,F2 scale) {
    constexpr float b=(126.9424673f-16.f)*8388608.f;
    F2 y=__builtin_elementwise_fma(z,scale*8388608.f,F2{b,b});
    if constexpr(Mode==2) {
        // The tested gfx936 assembler does not expose v_pk_max_f32.
        y.x=fmaxf(0.f,y.x);
        y.y=fmaxf(0.f,y.y);
    }
    uint32_t u[2];
    #pragma unroll
    for(int i=0;i<2;++i) {
        if constexpr(Mode==1) asm("v_cvt_u32_f32 %0, %1":"=v"(u[i]):"v"(y[i]));
        else asm("v_cvt_i32_f32 %0, %1":"=v"(u[i]):"v"(y[i]));
    }
    return F2{__uint_as_float(u[0]),__uint_as_float(u[1])};
}

// Interior only. Encode two approximate exponent fields using the shared
// rounding grid in [2,3]. One packed shift leaves the high lane with the
// low lane's constant upper bits (0x80), also retained in the reference.
// Mode 3 removes one rounding and is a bounded-input timing probe only.
template<int Test>
__device__ __forceinline__ F2 pair_exponent(F2 z,F2 mul) {
    constexpr bool direct=Test==3 || Test==4;
    constexpr float slope=direct ? 0x1p-9f : 0x1p-8f;
    constexpr float b=(126.9424673f-16.f)*slope+(direct ? .5f:0.f);
    F2 x=mul*slope,c={b,b},v;
    asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(v):"v"(z),"v"(x),"v"(c));
    if constexpr(!direct) v=v+F2{2.f,2.f};
    if constexpr(Test==2)
        return F2{__uint_as_float(__float_as_uint(v.x)<<9),__uint_as_float(__float_as_uint(v.y)<<9)};
    uint64_t p;
    __builtin_memcpy(&p,&v,sizeof(p));
#if PV_FAMILY == 138 || PV_FAMILY == 142 || BW_SELECTIVE_PV || PV_FAMILY == 153
    // The generic expression is emitted as alignbit + a 32-bit shift.
    // Retain the low lane's constant cross-word bits for an exact A/B.
    if constexpr(direct) asm("v_lshlrev_b64 %0, 8, %1":"=v"(p):"v"(p));
    else asm("v_lshlrev_b64 %0, 9, %1":"=v"(p):"v"(p));
#else
    p <<= direct ? 8:9;
#endif
    __builtin_memcpy(&v,&p,sizeof(v));
    return v;
}

// Research alternative: cancel the first Fourier harmonic of the linear
// mantissa approximation, or recover a centered quadratic with packed FMAs.
// Only used inside the guarded region. Edges keep real FP32 exp2.
template<int Approach>
__device__ __forceinline__ F2 improved_exp(F2 z,F2 scale) {
    F2 s=scale*0x1p-8f;
    constexpr float magic=2147483520.f;
    if constexpr(Approach<=2) {
        constexpr float b=(126.9424673f-16.f)/256.f;
        constexpr float a=Approach==1?0.5f:-0.5f;
        constexpr float factor=Approach==1?0.35355339059f:0.70710678119f;
        F2 c={b,b}, d={b+a/256.f,b+a/256.f},u,w;
        asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(u):"v"(z),"v"(s),"v"(c));
        asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(w):"v"(z),"v"(s),"v"(d));
        F2 x=u*magic,y=w*magic;
        F2 e={__int_as_float(int(x.x)),__int_as_float(int(x.y))};
        F2 f={__int_as_float(int(y.x)),__int_as_float(int(y.y))};
        return __builtin_elementwise_fma(f,F2{factor,factor},e*0.5f);
    } else {
        constexpr float b=(126.5f-16.f)/256.f;
        F2 c={b,b},u;
        asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(u):"v"(z),"v"(s),"v"(c));
        F2 d=(u+49152.f)-49152.f;
        F2 r=u-d;
        F2 y;
        constexpr float curve=Approach==3?0.33976813f:0.34314575f;
        constexpr float off=(0.5f-curve*0.25f)/256.f;
        F2 bias={off,off};
        F2 intercept=__builtin_elementwise_fma(r,r*(curve*256.f),bias+c);
        asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(y):"v"(z),"v"(s),"v"(intercept));
        F2 bits=y*magic;
        return F2{__int_as_float(int(bits.x)),__int_as_float(int(bits.y))};
    }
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

// For dyadic s the ulp at B*s equals s. p+B*s rounds once and the
// low byte is the code, so the pack has no reciprocal or scale multiply.
__device__ __forceinline__ uint32_t pack_power2(const float *p,float base) {
    const F2 bias={base,base};
    F2 a=F2{p[0],p[1]}+bias;
    F2 b=F2{p[2],p[3]}+bias;
    uint32_t u=__builtin_amdgcn_perm(__float_as_uint(a.y),__float_as_uint(a.x),0x01000400);
    uint32_t v=__builtin_amdgcn_perm(__float_as_uint(b.y),__float_as_uint(b.x),0x01000400);
    return __builtin_amdgcn_perm(v,u,0x05040100);
}

template<int Shift=0,int Load=0>
__device__ __forceinline__ uint32_t pack_fused(const float *p,float scale) {
    constexpr float zero=12582912.f-Shift;
    F2 s={scale,scale}, bias={zero,zero};
    F2 v0 = {p[0],p[1]},v1 = {p[2],p[3]};
    // A206. Independent instructions on real operands. Deliberately keep
    // their destinations out of the live contract and of global memory.
    if constexpr(Load&1) {
        F2 r;
        asm volatile("v_pk_fma_f32 %0, %1, %2, %3":"=v"(r):"v"(v0),"v"(s),"v"(bias));
        asm volatile("v_pk_fma_f32 %0, %1, %2, %3":"=v"(r):"v"(v1),"v"(s),"v"(bias));
    }
    F2 a=__builtin_elementwise_fma(v0,s,bias);
    F2 b=__builtin_elementwise_fma(v1,s,bias);
    if constexpr(Load&2) {
        unsigned left,right,out;
        asm volatile("v_perm_b32 %0, %1, %2, %3":"=v"(left):"v"(a.y),"v"(a.x),"s"(0x01000400u));
        asm volatile("v_perm_b32 %0, %1, %2, %3":"=v"(right):"v"(b.y),"v"(b.x),"s"(0x01000400u));
        asm volatile("v_perm_b32 %0, %1, %2, %3":"=v"(out):"v"(right),"v"(left),"s"(0x05040100u));
    }
    uint32_t u=__builtin_amdgcn_perm(__float_as_uint(a.y),__float_as_uint(a.x),0x01000400);
    uint32_t v=__builtin_amdgcn_perm(__float_as_uint(b.y),__float_as_uint(b.x),0x01000400);
    return __builtin_amdgcn_perm(v,u,0x05040100);
}

#if PV_FAMILY == 223
// B223. All encoders consume the same four scalar P operands in register
// order. Only the byte-exact permutation trees enter the main kernel here.
// The other paths are instruction probes on synthetic values, never model arms.
template<int How>
__device__ __forceinline__ uint32_t p_bytes(const float *p,float scale) {
    if constexpr(How==0) return pack_fused(p,scale);
    F2 s={scale,scale};
    F2 v0={p[0],p[1]},v1={p[2],p[3]};
    if constexpr(How==1 || How==2) {
        F2 bias={12582912.f,12582912.f};
        F2 a=__builtin_elementwise_fma(v0,s,bias);
        F2 b=__builtin_elementwise_fma(v1,s,bias);
        if constexpr(How==1) {
            uint32_t u=__builtin_amdgcn_perm(__float_as_uint(b.x),__float_as_uint(a.x),0x01000400);
            uint32_t v=__builtin_amdgcn_perm(__float_as_uint(b.y),__float_as_uint(a.y),0x01000400);
            return __builtin_amdgcn_perm(v,u,0x05010400);
        } else {
            uint32_t u=__builtin_amdgcn_perm(__float_as_uint(a.y),__float_as_uint(a.x),0x01000400);
            uint32_t v=__builtin_amdgcn_perm(__float_as_uint(b.x),u,0x00040100);
            return __builtin_amdgcn_perm(__float_as_uint(b.y),v,0x04020100);
        }
    } else if constexpr(How==3 || How==4) {
        constexpr float offset=How==4 ? 0.5f : 0.f;
        F2 bias={offset,offset};
        F2 a=__builtin_elementwise_fma(v0,s,bias);
        F2 b=__builtin_elementwise_fma(v1,s,bias);
        uint32_t out;
        asm("v_cvt_pk_u8_f32 %0, %1, 0, 0":"=v"(out):"v"(a.x));
        asm("v_cvt_pk_u8_f32 %0, %1, 1, %2":"=v"(out):"v"(a.y),"v"(out));
        asm("v_cvt_pk_u8_f32 %0, %1, 2, %2":"=v"(out):"v"(b.x),"v"(out));
        asm("v_cvt_pk_u8_f32 %0, %1, 3, %2":"=v"(out):"v"(b.y),"v"(out));
        return out;
    } else {
        // On [1,2) a binary16 step is 2^-10. The hardware truncating
        // converter puts the code at byte zero of each half. Ties need
        // separate scrutiny before this alternative could be considered.
        constexpr float z=1.f+0x1p-11f;
        F2 bias={z,z};
        F2 a=__builtin_elementwise_fma(v0,s*0x1p-10f,bias);
        F2 b=__builtin_elementwise_fma(v1,s*0x1p-10f,bias);
        uint32_t u,v;
        asm("v_cvt_pkrtz_f16_f32 %0, %1, %2":"=v"(u):"v"(a.x),"v"(a.y));
        asm("v_cvt_pkrtz_f16_f32 %0, %1, %2":"=v"(v):"v"(b.x),"v"(b.y));
        return __builtin_amdgcn_perm(v,u,0x06040200);
    }
}

__global__ void inspect_p_code(const float *x,const float *s,uint32_t *out,int size) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=size) return;
    float p[4];
    __builtin_memcpy(p,x+4*i,16);
    float k=s[i];
    out[i+0*size]=p_bytes<0>(p,k);
    out[i+1*size]=p_bytes<1>(p,k);
    out[i+2*size]=p_bytes<2>(p,k);
    out[i+3*size]=p_bytes<3>(p,k);
    out[i+4*size]=p_bytes<4>(p,k);
    out[i+5*size]=p_bytes<5>(p,k);
}

extern "C" int bw_code(unsigned long long x,unsigned long long s,unsigned long long out,int n,hipStream_t stream) {
    if(n<=0) return hipErrorInvalidValue;
    inspect_p_code<<<(n+255)/256,256,0,stream>>>(reinterpret_cast<const float*>(x),
        reinterpret_cast<const float*>(s),reinterpret_cast<uint32_t*>(out),n);
    return hipGetLastError();
}
#endif

// B232, diagnostic only. Use a single P grid across every interior group.
// Two phases, the same codes. In the INT32 version sign the P operands to
// cancel the alternating V staging orientation before accumulating.
// A common grid can saturate. Keep explicit clamping and compare to a
// separate PyTorch contract. None of these variants enters a model.
template<int Number>
struct SharedGrid {
    static_assert(Number>=0 && Number<=8);
    static constexpr bool integer = Number && !(Number&1);
    static constexpr unsigned power = 5 + 3*((Number-1)/2);
    static constexpr float inverse = float(1u<<power);
    static constexpr float step = 1.f/(inverse*127.f);
};

__device__ __forceinline__ uint32_t shared_code(const float *p,float gain,float signed_levels) {
    F2 g={gain,gain},zero={0.f,0.f};
    F2 a={p[0],p[1]},b={p[2],p[3]};
    asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(a):"v"(a),"v"(g),"v"(zero));
    asm("v_pk_fma_f32 %0, %1, %2, %3 clamp":"=v"(b):"v"(b),"v"(g),"v"(zero));
    F2 m={signed_levels,signed_levels},bias={12582912.f,12582912.f};
    a=__builtin_elementwise_fma(a,m,bias);
    b=__builtin_elementwise_fma(b,m,bias);
    uint32_t lo=__builtin_amdgcn_perm(__float_as_uint(a.y),__float_as_uint(a.x),0x01000400);
    uint32_t hi=__builtin_amdgcn_perm(__float_as_uint(b.y),__float_as_uint(b.x),0x01000400);
    return __builtin_amdgcn_perm(hi,lo,0x05040100);
}

template<int Load,int Method>
__device__ __forceinline__ uint32_t stream_code(const float *p,float scale) {
#if PV_FAMILY == 223
    if constexpr(Method) return p_bytes<Method>(p,scale);
#endif
    return pack_fused<0,Load>(p,scale);
}

__device__ __forceinline__ uint32_t pack_scalar(const float *p, float inv) {
    uint32_t u[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        float code;
        asm("v_fma_f32 %0, %1, %2, %3":"=v"(code):"v"(p[i]),"v"(inv),"v"(12582912.f));
        u[i]=__float_as_uint(code);
    }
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

// Explicit separate C operand on the first MAC. The compiler otherwise
// copies a 128-bit seed into each new accumulator before the instruction.
template<int Delay=0>
__device__ __forceinline__ void start_mma(CI& d,const QA& a,const KB& b,const CI& init) {
    using I2=uint32_t __attribute__((ext_vector_type(2)));
    I2 x,y;
    Vec z,out;
    __builtin_memcpy(&x,a.x,8);
    __builtin_memcpy(&y,b.x,8);
    __builtin_memcpy(&z,init.x,16);
    if constexpr(Delay==1)
        asm("s_nop 0\n\tv_mmac_i32_16x16x32_i8 %0, %1, %2, %3" : "=&v"(out):"v"(x),"v"(y),"v"(z));
    else if constexpr(Delay==2)
        asm("s_nop 2\n\tv_mmac_i32_16x16x32_i8 %0, %1, %2, %3\n\ts_nop 2" : "=&v"(out):"v"(x),"v"(y),"v"(z));
    else asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3" : "=&v"(out):"v"(x),"v"(y),"v"(z));
    __builtin_memcpy(d.x,&out,16);
    return;
}

template<int Delay>
__device__ __forceinline__ void start_two(CI* dst,const QA& a,const QA& b,const KB& k) {
    using I2=uint32_t __attribute__((ext_vector_type(2)));
    I2 x,y,z;
    Vec zero,d0,d1;
    __builtin_memcpy(&x,a.x,8);
    __builtin_memcpy(&y,b.x,8);
    __builtin_memcpy(&z,k.x,8);
    __builtin_memcpy(&zero,dst[0].x,16);
    #define TWO "v_mmac_i32_16x16x32_i8 %0, %2, %4, %5\n\tv_mmac_i32_16x16x32_i8 %1, %3, %4, %5"
    #define TWO_REGS : "=&v"(d0),"=&v"(d1):"v"(x),"v"(y),"v"(z),"v"(zero)
    if constexpr(Delay==1) asm("s_nop 0\n\t" TWO "\n\ts_nop 0" TWO_REGS);
    else if constexpr(Delay==2) asm("s_nop 2\n\t" TWO "\n\ts_nop 2" TWO_REGS);
    else asm("s_nop 1\n\t" TWO TWO_REGS);
    #undef TWO_REGS
    #undef TWO
    __builtin_memcpy(dst[0].x,&d0,16);
    __builtin_memcpy(dst[1].x,&d1,16);
    return;
}


// One lane-local vector per four or eight consecutive tiles. Multiple query
// heads share a K row scale, exactly. Replicate within each lane group by DPP
// quad broadcast (4) or a wave gather (8) only at the point of use.
template<int Method,int Tiles>
__device__ __forceinline__ void stage_scales(F4* dst,const float* src,int lane) {
    constexpr int ratio=Method==1?4:(Method==2?8:1);
    static_assert(Tiles%ratio==0);
    #pragma unroll
    for(int j=0;j<Tiles/ratio;++j) {
        int slot=j*ratio+(lane%ratio);
        __builtin_memcpy(dst+j,__builtin_assume_aligned(src+slot*16+(lane/16)*4,16),16);
    }
}
template<int Method>
__device__ __forceinline__ F4 restore_scales(const F4* src,int t,int lane) {
    if constexpr(Method==0) return src[t];
    constexpr int group=Method==1?4:8;
    F4 x=src[t/group], y;
    #pragma unroll
    for(int i=0;i<4;++i) {
        int z=__float_as_int(x[i]);
        if constexpr(Method==1) {
            // Each intrinsic has a compile-time DPP selector.
            switch(t&3) {
                case 0: z=__builtin_amdgcn_mov_dpp(z,0x00,15,15,false); break;
                case 1: z=__builtin_amdgcn_mov_dpp(z,0x55,15,15,false); break;
                case 2: z=__builtin_amdgcn_mov_dpp(z,0xaa,15,15,false); break;
                default:z=__builtin_amdgcn_mov_dpp(z,0xff,15,15,false);
            }
        } else {
            z=__builtin_amdgcn_ds_bpermute(((lane&~7)+(t&7))*4,z);
        }
        y[i]=__int_as_float(z);
    }
    return y;
}

using PairP = unsigned __attribute__((ext_vector_type(2)));
__device__ __forceinline__ PairP p_high(const float* x) {
    return PairP{__builtin_amdgcn_perm(__float_as_uint(x[1]),__float_as_uint(x[0]),0x07060302),
                 __builtin_amdgcn_perm(__float_as_uint(x[3]),__float_as_uint(x[2]),0x07060302)};
}
__device__ __forceinline__ unsigned from_high(PairP z,float scale) {
    float mid[4];
    #pragma unroll
    for(int i=0;i<2;++i) {
        const unsigned a=z[i];
        mid[2*i]=__uint_as_float((a<<16)|0x8000u);
        mid[2*i+1]=__uint_as_float((a&0xffff0000u)|0x8000u);
    }
    return pack_fused<0>(mid,scale);
}

// B237. Two causal 128-key groups, one P scale and one biased INT32
// accumulator. This entire experiment is restricted to the last chunk.
#if PV_FAMILY == 237
template<int Format> struct HeldPanel {
    static_assert(Format>=0 && Format<=3);
    // Format 1 keeps all bits. Formats 2 and 3 retain just the high
    // BF16 bits of the first panel, in registers and LDS respectively.
    float weights[Format==1?64:1];
    unsigned upper[Format==2?32:1];
    float peak[2], factor;
    __device__ __forceinline__ void save(const float* p, int at, Word* slab) {
        if constexpr(Format==1) {
            #pragma unroll
            for(int j=0;j<4;++j) weights[at*4+j]=p[j];
        } else {
            auto store=[&](int k, unsigned x) {
                if constexpr(Format==2) upper[k]=x;
                if constexpr(Format==3)
                    reinterpret_cast<unsigned*>(slab+4096)[k*256+threadIdx.x]=x;
            };
            #pragma unroll
            for(int j=0;j<2;++j)
                store(at*2+j,__builtin_amdgcn_perm(__float_as_uint(p[j*2+1]),
                      __float_as_uint(p[j*2]),0x07060302));
        }
    }
    __device__ __forceinline__ unsigned code(int at, float inv, Word* slab) const {
        if constexpr(Format==1) return pack_fused<0>(weights+4*at,inv);
        else {
            float w[4];
            #pragma unroll
            for(int j=0;j<2;++j) {
                int k=at*2+j;
                unsigned x=0;
                if constexpr(Format==2) x=upper[k];
                if constexpr(Format==3)
                    x=reinterpret_cast<unsigned*>(slab+4096)[k*256+threadIdx.x];
                w[j*2]=__uint_as_float(x<<16);
                w[j*2+1]=__uint_as_float(x&0xffff0000u);
            }
            return pack_fused<0>(w,inv);
        }
    }
};
#endif

#if PV_FAMILY==206 && defined(BW_SAME_BYTES)
// A294. Both matrices come from the exact same P127 and signed V codes.
// Re-encode four integer bytes as half precision without truncation.
// Half word 0x6400 is 1024 with ULP 1. Sign-flip INT8 to [0,255]
// before inserting the bytes, then subtract the extra 128 in FP16.
template<bool Signed>
__device__ __forceinline__ Word widen_word(uint32_t packed) {
    if constexpr(Signed) packed ^= 0x80808080u;
    unsigned i=__builtin_amdgcn_perm(0x64646464u,packed,0x04010400u);
    unsigned j=__builtin_amdgcn_perm(0x64646464u,packed,0x04030402u);
    constexpr unsigned bias=Signed ? 0xe480e480u : 0xe400e400u;
    Word out;
#ifdef BW_TYPED_WIDEN
    // A299. Let the compiler see packed FP16 arithmetic before the matrix
    // consumes the new registers. No change to either integer code plane.
    using HP = _Float16 __attribute__((ext_vector_type(2)));
    auto b=__builtin_bit_cast(HP,bias);
    out.lo=__builtin_bit_cast(unsigned,__builtin_bit_cast(HP,i)+b);
    out.hi=__builtin_bit_cast(unsigned,__builtin_bit_cast(HP,j)+b);
#else
    asm("v_pk_add_f16 %0, %1, %2":"=v"(out.lo):"v"(i),"v"(bias));
    asm("v_pk_add_f16 %0, %1, %2":"=v"(out.hi):"v"(j),"v"(bias));
#endif
    return out;
}

// Deliberately keep the signed INT32 biased encoding in all controls.
// 12582912 +/- 128*127^2 remains in [2^23,2^24). FP32 represents
// every integer and partial sum exactly. Check the final bytes anyway.
template<int Form>
__device__ __forceinline__ void equal_code_pv(CI& d0,CI& d1,const QA& a,const KB& b0,const KB& b1) {
    Word x,y,z;
    __builtin_memcpy(&x,a.x,8);
    __builtin_memcpy(&y,b0.x,8);
    __builtin_memcpy(&z,b1.x,8);
    if constexpr(Form==1) {
        // Two dependent INT8 instructions instead of one. Padding
        // eliminates half of each product without discarding any terms.
        auto left=fragment<QA>({x.lo,0});
        auto right=fragment<QA>({0,x.hi});
        du_mma_sync(d0,left,b0,d0);
        du_mma_sync(d1,left,b1,d1);
        du_mma_sync(d0,right,b0,d0);
        du_mma_sync(d1,right,b1,d1);
    } else {
        CF t0,t1;
        __builtin_memcpy(t0.x,d0.x,16);
        __builtin_memcpy(t1.x,d1.x,16);
        #pragma unroll
        for(int j=0;j<2;++j) {
            Word l=widen_word<false>(j?x.hi:x.lo);
            Word w0=widen_word<true>(j?y.hi:y.lo);
            Word w1=widen_word<true>(j?z.hi:z.lo);
            if constexpr(Form==2) {
                auto half_a=fragment<PA>(l);
                du_mma_sync(t0,half_a,fragment<VB>(w0),t0);
                du_mma_sync(t1,half_a,fragment<VB>(w1),t1);
            } else {
                // Require expanded fragments to be live. The actual
                // matrix consumers still see only their original bytes.
                asm volatile(""::"v"(l.lo),"v"(l.hi),"v"(w0.lo),"v"(w0.hi),"v"(w1.lo),"v"(w1.hi));
            }
        }
        if constexpr(Form==2) {
            __builtin_memcpy(d0.x,t0.x,16);
            __builtin_memcpy(d1.x,t1.x,16);
        } else {
            du_mma_sync(d0,a,b0,d0);
            du_mma_sync(d1,a,b1,d1);
        }
    }
}
#if defined(BW_SHARE_WIDEN)
template<int Form, int Frags>
__device__ __forceinline__ void equal_code_rows(CI (&d)[2][2],const QA (&a)[2][Frags],
                                                int u,const KB& b0,const KB& b1) {
    // A301. Use each expanded V register pair for both queries before
    // advancing to the next 16 keys. No change in the order within a dot.
    Word src[2],v[2];
    __builtin_memcpy(&src[0],a[0][u].x,8);
    __builtin_memcpy(&src[1],a[1][u].x,8);
    __builtin_memcpy(&v[0],b0.x,8);
    __builtin_memcpy(&v[1],b1.x,8);
    #pragma unroll
    for(int j=0;j<2;++j) {
        Word lhs[2];
        #pragma unroll
        for(int x=0;x<2;++x)
            lhs[x]=widen_word<false>(j?src[x].hi:src[x].lo);
        #pragma unroll
        for(int c=0;c<2;++c) {
            Word w=widen_word<true>(j?v[c].hi:v[c].lo);
            if constexpr(Form==2) {
                auto r=fragment<VB>(w);
                #pragma unroll
                for(int x=0;x<2;++x) {
                    CF t;
                    __builtin_memcpy(t.x,d[x][c].x,16);
                    du_mma_sync(t,fragment<PA>(lhs[x]),r,t);
                    __builtin_memcpy(d[x][c].x,t.x,16);
                }
            } else {
                asm volatile(""::"v"(lhs[0].lo),"v"(lhs[0].hi),"v"(lhs[1].lo),"v"(lhs[1].hi),"v"(w.lo),"v"(w.hi));
            }
        }
    }
    if constexpr(Form==3) {
        #pragma unroll
        for(int x=0;x<2;++x) {
            du_mma_sync(d[x][0],a[x][u],b0,d[x][0]);
            du_mma_sync(d[x][1],a[x][u],b1,d[x][1]);
        }
    }
}
#endif
#endif

// Modes with 0x10 and 0x20 are diagnostic bounds ONLY, never model arms.
// 0x10 removes blockwise restoration but leaves the original P127 procedure.
// 0x20 removes data-dependent scaling, only used with 0x10.
template<int X,int T,bool Edge,int Flags=0,int Threads=0,int Measure=0,int Tune=0,int Path=0,int Pickup=0,bool Visible=false,int Intervention=0
#if PV_FAMILY == 237
         ,int Half=0,int Format=0
#endif
         >
__device__ __forceinline__ void consume(
    const QA (&q)[X][4], const float* qs, const Word* k, const float* ks, const Word* v,
    int row, int lane, int offset, int history, float (&mass)[X], float (&acc)[X][8][4],
    F4* cached=nullptr,Word* scratch=nullptr,uint32_t* stamp=nullptr,
    Vec* next_k=nullptr,const Vec* src_k=nullptr,int n=0, float* correction=nullptr,const int* seed=nullptr, uint32_t* topbits=nullptr, uint64_t range_mask=0, F4* carried=nullptr
#if PV_FAMILY == 237
    ,HeldPanel<Format>* saved=nullptr
#endif
    ) {
#if PV_FAMILY != 237
    constexpr int Half=0;
#endif
    constexpr int directed=(Flags>>29)&3;
    constexpr bool wide=(Path & (1<<22))!=0;
    constexpr bool fp_inner=(Path & (1<<28))!=0;
    constexpr bool fp=Edge||fp_inner;
    static_assert(!fp_inner || ((Flags&4194304)&&!(Flags&1048576)));
    static_assert(!wide || (!Edge && T==128 && (Flags&512) && (Flags&256) && !(Tune&4096)));
    constexpr int Tiles=T/16;
    constexpr int grid_test=Intervention>>12;
    using Shared=SharedGrid<grid_test>;
    constexpr bool raw=(Flags&16)!=0 || Shared::integer;
    constexpr bool fixed=(Flags&32)!=0 || (Path&16)!=0;
    constexpr bool packed=(Flags&64)!=0;
    constexpr bool early=(Flags&128)!=0;
    constexpr bool fast=(Flags&256)!=0;
    // Reinterpreting 0x4b400000+dot avoids scalar conversion instructions.
    // With |dot|<=128*127*127 this exactly recovers signed integer sums.
    // Bit 29 belongs exclusively to the legacy compact-P experiment.
    constexpr int local_v=(Pickup&(1<<30)) ? ((Pickup>>17)&7) : 0;
    // Family 129 issues counterfactual work without changing the answer.
    // Use bits 17..19 only here, never for the old bypass diagnostics.
    constexpr bool perturb=(PV_FAMILY==194 && !fp && (Pickup&(1<<16)) && ((Pickup>>17)&7)==4);
    // A194 retains the short exp and quartet mass lanes for every arm.
    // Carry field 4 is the unperturbed 1233. 5 reserves one extra MMAC
    // per existing PV instruction. All extra work has dead outputs.
    constexpr int code=(Pickup>>20)&7;
    constexpr int work=perturb ? (code==4?0:code==5?4:code) :
        ((PV_FAMILY==129 || PV_FAMILY==130) && !local_v)?((Pickup>>17)&7):0;
    constexpr int mass_probe=(PV_FAMILY==153 && !local_v && ((Pickup>>17)&7)>=5) ? ((Pickup>>17)&7)-4 : 0;
    constexpr int masked_gain=(BW_RANGE_MASK && !local_v && (((Pickup>>17)&7)==2 || ((Pickup>>17)&7)==3))
        ? ((Pickup>>17)&7)-1:0;
    constexpr int suffix_probe=masked_gain ? masked_gain : (BW_SUFFIX_GAIN && !local_v && ((Pickup>>17)&7)>=5) ? ((Pickup>>17)&7)-4 : 0;
    constexpr int exponent_probe=suffix_probe?(suffix_probe==1?0:4):mass_probe?(mass_probe==1?0:4):
        (!local_v && (PV_FAMILY==135 || PV_FAMILY==138 || PV_FAMILY==142 || BW_SELECTIVE_PV || PV_FAMILY==153))?((Pickup>>17)&7):0;
    static_assert(!mass_probe || (!Edge && T==128 && !fp_inner && X==2));
    constexpr int cost_probe=(local_v||work||exponent_probe||mass_probe||suffix_probe) ? 0 : ((Pickup>>17)&7);
    constexpr int echo=work&3;
    static_assert(!work || (!Edge && !fp_inner && T==128 && (Pickup&128)));
    static_assert(!cost_probe || (PV_FAMILY==87 && !Edge && !fp_inner));
    constexpr bool shift=!Shared::integer&&!fp_inner&&(Flags&512)!=0;
    static_assert(!local_v || (!Edge && !fp_inner && (!wide || BW_LOCAL_WIDE) && !(Tune&(3<<21)) && T==128));
    constexpr int defer=(fp_inner||Shared::integer)?0:((Tune>>21)&3);
    static_assert(!defer||(shift&&!Edge));
    constexpr bool shifted_q=(Flags&1024)!=0;
    constexpr bool init_q=(Flags&2048)!=0;
    constexpr bool init_p=(Flags&4096)!=0;
    constexpr bool lane_sw=(Flags&8192)!=0;
    constexpr bool cache_scale=(Flags&262144)!=0;
    constexpr bool split=(Flags&4194304)!=0;
    constexpr bool prefetch_v=(Flags&8388608)!=0;
    constexpr bool early_v=(Flags&16777216)!=0;
    constexpr int copies=split?T*(fp_inner?16:8)/Threads:1;
    // Load the next group's K only after K for this group has been consumed.
    constexpr int k_phase=(Tune>>7)&7;
    auto issue_k=[&]() {
        if constexpr(k_phase) {
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int j=0;j<T*8/Threads;++j) next_k[j]=src_k[threadIdx.x+Threads*j];
            if constexpr(Tune&1024) __builtin_amdgcn_sched_barrier(0);
        }
    };
    constexpr int ks_phase=(Tune>>27)&7;
    // Shift the next KS vector loads into this tile's independent work.
    // At the last iteration -128 is a valid protected prefix, and +128 a tail.
    auto issue_s=[&]() {
        if constexpr(ks_phase) {
            __builtin_amdgcn_sched_barrier(0);
            const float* nextks=ks+((Tune&1073741824)?-T:T);
            stage_scales<(Pickup>>27)&3,Tiles>(cached,nextks,lane);
        }
    };
    // Extra 4 KiB: K columns 96..127 keep their own final quarter,
    // and V output channels 96..127 occupy a fifth quarter. Three shared
    // quarters still need both barriers. The fourth quarter can be read
    // safely on either side of the turnover.
    constexpr bool reorder_v=Pickup&128;
    constexpr bool private_last=Pickup&256;
    constexpr bool v_turn=Pickup&512;
    constexpr bool k_turn=Pickup&1024;
    constexpr bool v_before=Pickup&2048;
    constexpr bool transpose_store=Pickup&4096;
    static_assert(!reorder_v || (Threads==256 && T==128 && copies==(fp_inner?8:4) && !Edge));
    static_assert(!private_last || reorder_v);
    static_assert(!(v_turn||k_turn) || private_last);
    static_assert(!v_before || v_turn);
    static_assert(!transpose_store || reorder_v);
    // A 128x128 FP16 V tile is 32 KiB. Reuse the same 16 KiB slab
    // for its two panels of 64 channels without changing the P grouping.
    constexpr bool half_slab=(Pickup&(1<<16))!=0;
    static_assert(!half_slab || (reorder_v && !private_last && !transpose_store));
    constexpr int published=half_slab?copies/2:copies;
    auto v_index=[&](int u,int col) {
        if constexpr(half_slab) col=col&1;
        if constexpr(reorder_v) return (((private_last && col==3)?4:col)*(fp_inner?8:4)+u)*128 + lane*2;
        else return (u*4+col)*128+lane*2;
    };
    Vec staged[copies], shadow[echo?published:1];
    auto issue_echo=[&](const Vec* src, int i, int index) {
        if constexpr(echo) {
            // A separate address calculation keeps the compiler from
            // eliminating the repeated address in the cache-hit control.
            // Hardware still sees the normal non-volatile load policy.
            asm volatile("" : "+v"(index));
            shadow[i]=src[index+(echo>=2?32*n:0)];
        }
    };
    auto retire_echo=[&](int i, Vec* dst) {
        if constexpr(echo==3) {
            // A one-byte panel occupies only half the 16 KiB slab. The
            // second 8 KiB holds the extra traffic, never Q/K or weights.
            static_assert(half_slab && Threads==256 && published==2);
            dst[512+threadIdx.x+Threads*i]=shadow[i];
        } else if constexpr(echo) asm volatile(""::"v"(shadow[i]));
    };
    if constexpr(split&&prefetch_v&&!(Path&6)) {
        auto src=reinterpret_cast<const Vec*>(v);
        #pragma unroll
        for(int i=0;i<published;++i) {
            // Linear destinations d = 4*i+wave encode [column, fragment].
            // Reverse the permutation at load time. FP16 has twice as many
            // fragments as waves, so the high fragment bit belongs to i.
            if constexpr(reorder_v&&!transpose_store) {
                const int d=4*i+threadIdx.x/64;
                staged[i]=src[((d%copies)*4+d/copies)*64+lane];
                issue_echo(src,i,((d%copies)*4+d/copies)*64+lane);
            }
            else staged[i]=src[threadIdx.x+Threads*i];
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    // With independent 16 KiB buffers two barriers suffice. At the K
    // barrier every wave is past V[t-1]; at the V barrier every wave is
    // past K[t]. No wave can overwrite a buffer that is still being read.
    constexpr bool separate=directed && bool(Path&16384);
    constexpr bool overlap=separate && bool(Path&32768);
    constexpr bool early_release=directed && !separate && (Path&32768);
    constexpr int pass_v=early_release?(((Path>>17)-1)&3):0;
    constexpr int pass_k=early_release?(((Path-131072)>>19)&3):0;
    static_assert(pass_k<=2);
    static_assert(!early_release || (prefetch_v && early_v && split && T==128 && X==2 && !Edge && ((Path>>23)&3)==1 && ((Path>>26)&3)==1 && k_phase<7));
    constexpr int store_phase=overlap?(((Path>>17)-1)&3):0;
    static_assert(!separate || (X==2 && T==128 && (Threads==256 || Threads==512) && split && !Edge && !fp_inner && prefetch_v && early_v));
    Word* v_slab=Half==1?scratch+2048:scratch;
    if constexpr(separate) v_slab+=T*16;
    auto to_v=[&]() {
        // All waves have consumed K. The same LDS bytes now hold V.
        if constexpr(split) {
            if constexpr(!overlap) __syncthreads();
            auto dst=reinterpret_cast<Vec*>(v_slab);
            auto src=reinterpret_cast<const Vec*>(v);
            if constexpr(Path&6) {
                static_assert(Threads==256&&T==128&&!Edge);
                stripe<!(Path&4)>(reinterpret_cast<const uint32_t*>(src),reinterpret_cast<uint32_t*>(dst));
            } else {
                #pragma unroll
                for(int i=0;i<published;++i) {
                    retire_echo(i,dst);
                    if constexpr(transpose_store) {
                        int col=threadIdx.x/64;
                        int slab=(private_last&&col==3)?4:col;
                        dst[slab*256+i*64+lane]=staged[i];
                    } else {
                        int slab=(private_last&&i==3)?4:i;
                        dst[threadIdx.x+Threads*slab]=prefetch_v?staged[i]:src[threadIdx.x+Threads*i];
                    }
                }
            }
        }
    };
    constexpr bool readk=(Flags&524288)!=0;
    constexpr bool readv=(Flags&1048576)!=0;
    constexpr int bias=0x4b400000;
    static_assert(!raw||!shift);
    const int group=lane/16;
    constexpr bool compress=(Pickup&(1<<29))!=0;
    static_assert(!compress || (!Edge && !wide && directed==1 && fast && !fp));
    PairP condensed[X][Tiles];
    float weights[X][Tiles][4];
    F4 prefetched[Tiles];
    if constexpr(early&&!cache_scale) {
        #pragma unroll
        for(int t=0;t<Tiles;++t)
            __builtin_memcpy(&prefetched[t],__builtin_assume_aligned(ks+t*16+group*4,16),16);
    }
    Word kreg[Tiles*4];
    Duo vreg[Tiles*2];
    if constexpr(readk) {
        #pragma unroll
        for(int j=0;j<Tiles*4;++j) kreg[j]=k[j*64+lane];
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr(readv) {
        #pragma unroll
        for(int j=0;j<Tiles*2;++j) vreg[j]=pair_at(v,j*128+lane*2);
        __builtin_amdgcn_sched_barrier(0);
    }
    float peak[X]={};
    constexpr int streams=1<<((Tune>>23)&3);
    float maxima[X][streams]={};
    float subtotal[X]={};
    F4 vertical[X]={};
    // A183. For a group-invariant exponent origin, FP32 mass lanes
    // may survive across complete groups. Keep arithmetic on the raw
    // FP32 weights, never their rounded P127 codes. Collapse before
    // entering the FP16 edge; no mass crosses a ray or lane boundary.
    constexpr int lanes_mode=perturb?4:BW_MASS_LANES?((Pickup>>20)&7):0;
    // A191: 5,6,7 retain the same four accumulator lanes as 4. The
    // distinction is the number of P fragments live before the first
    // PV. Do not change row peaks, column ownership or arithmetic.
    constexpr int stream_p=(PV_FAMILY==191 || PV_FAMILY==195 || PV_FAMILY==206 || PV_FAMILY==208 || PV_FAMILY==223 || PV_FAMILY==232 || PV_FAMILY==237) && lanes_mode>4 ? lanes_mode-4 : 0;
    // P255 keeps the original two-lane denominator. Streaming changes
    // the lifetime of bytes, never the grouping of the FP32 additions.
    constexpr int carry=local_v ? 0 : stream_p?4:lanes_mode;
    constexpr int Load=Intervention&31;
    constexpr int Retire=(Intervention>>5)&15;
#if PV_FAMILY==206 && defined(BW_SAME_BYTES)
    constexpr int SameCodes=(Intervention>>9)&7;
    static_assert(!SameCodes || (!Edge && !fp && shift && stream_p==3 && !wide && defer==2));
    constexpr int PCode=0;
#else
    constexpr int PCode=(Intervention>>9)&7;
#endif
    static_assert(!grid_test || (PV_FAMILY==232 && stream_p==3 && !Edge && !fp && masked_gain==2));
    static_assert(!PCode || (PV_FAMILY==223 && PCode<=2 && stream_p==3 && !Edge && !fp && masked_gain==2));
    static_assert(!Retire || (PV_FAMILY==208 && stream_p==3 && !Edge && !fp && masked_gain==2 && !Load));
    static_assert(!Load || (PV_FAMILY==206 && stream_p==3 && !Edge && !fp && masked_gain==2));
    // A288. Ordinary direct exponent is valid even where the faster
    // paired shift cannot establish a safe bound. Preserve its unmasked V.
#if PV_FAMILY == 195 && defined(BW_FULL_RANGE_TUNE)
    constexpr bool standard_flow=Pickup==(161|(3<<13)|(1<<24)|(4<<20)) ||
                                 Pickup==(161|(3<<13)|(1<<24)|(7<<20));
    static_assert(!standard_flow || (!fp && !wide && !suffix_probe && !exponent_probe));
#else
    constexpr bool standard_flow=false;
#endif
    static_assert(!carry || (!Edge && X==2 && T==128 &&
                   (standard_flow || (masked_gain==2 && !fp) || ((PV_FAMILY==189 || PV_FAMILY==194 || (PV_FAMILY==195 && !stream_p)) && exponent_probe==4))));
    constexpr int reduce=carry ? ((carry&1)?2:1) : ((Tune>>16)&3);
    if constexpr(carry>=3) {
        #pragma unroll
        for(int x=0;x<X;++x) vertical[x]=carried[x];
    }
    constexpr int parallel=1<<((Tune>>1)&3);
    static_assert(Tiles%parallel==0);
    static_assert(!private_last || (parallel==2 && Tiles==8 && ((Path>>23)&3)==1));
    constexpr int handoff_tiles=v_turn?6:Tiles;
    static_assert(!store_phase || ((store_phase*2)%parallel==0 && store_phase*2<Tiles));
    // Pull selected K fragments for group g+1 into the VALU work of g.
    // The final group must not speculatively read into the next LDS slab.
    constexpr int look=directed?((Path>>11)&7):0;
    constexpr int depth=look==2?2:(look==3?1:4);
    Word ahead[parallel][4];
    static_assert(!look || (X==2 && ((Path>>23)&3)==1 && !(Tune&1) && !Edge));
    #pragma unroll
    for(int base=0;base<Tiles;base+=parallel) {
        CI pending[parallel][X];
        constexpr int issue=(Path>>23)&3;
        Word window[parallel][4];
        if constexpr(issue) {
            // Keep just this live group. Moving all 8 K fragments forward
            // increases the live register set across the entire exponential.
            #pragma unroll
            for(int j=0;j<parallel;++j) {
                #pragma unroll
                for(int d=0;d<(issue==2?2:4);++d) {
                    if(look && base>0 && d<depth) {
                        window[j][d]=ahead[j][d];
                    } else if constexpr((Tune&1)&&(Path&(1<<29))) {
                        if((d&1)==0) {
                            auto p=read_pair_volatile<Path>(k,((base+j)*4+d)*64+2*lane);
                            window[j][d]=p.a;
                            window[j][d+1]=p.b;
                        }
                    } else if constexpr(Tune&1) {
                        auto p=pair_at(k,((base+j)*4+(d&~1))*64+2*lane);
                        window[j][d]=d&1?p.b:p.a;
                    } else if constexpr(Path&(1<<29)) {
                        window[j][d]=read_word_volatile<Path>(k,((base+j)*4+d)*64+lane);
                    } else window[j][d]=k[((base+j)*4+d)*64+lane];
                }
            }
            if constexpr(issue==3) asm volatile("s_waitcnt lgkmcnt(0)":::"memory");
            else __builtin_amdgcn_sched_barrier(0);
        }
        // Every wave has loaded the final K fragment. Its registers can
        // feed the QK instructions while the slab receives the new V.
        if constexpr(pass_v==1||v_before) if(base+parallel==handoff_tiles) to_v();
        #pragma unroll
        for(int j=0;j<parallel;++j) {
            #pragma unroll
            for(int x=0;x<X;++x) du_fill_fragment(pending[j][x],shifted_q?bias:0);
        }
        constexpr int hop=4>>((Tune>>18)&3);
        static_assert(hop>0);
        #pragma unroll
        for(int pair=0;pair<parallel*4;++pair) {
                int j=(pair/hop)%parallel;
                int d=pair/(parallel*hop)*hop + pair%hop;
                auto& dot=pending[j];
                int t=base+j;
                if constexpr(Path&256) if(d>0) continue;
                if constexpr(Tune&1048576)
                    if(pair==parallel*2) __builtin_amdgcn_sched_barrier(0);
                Word live;
                if(issue && (issue!=2||d<2)) live=window[j][d];
                else if constexpr(Tune&1) {
                    auto pair=pair_at(k,(t*4+(d&~1))*64+2*lane);
                    live=d&1?pair.b:pair.a;
                }
                else live=readk?kreg[t*4+d]:k[(t*4+d)*64+lane];
                KB b=fragment<KB>(live);
                if constexpr(X==2&&(Tune&16)) {
                    if(d==0) {
                        start_two<(Tune>>5)&3>(dot,q[0][d],q[1][d],b);
                        continue;
                    }
                }
                #pragma unroll
                for(int x=0;x<X;++x) {
                    if(init_q&&d==0) start_mma<(Flags>>14)&3>(dot[x],q[x][d],b,dot[x]);
                    else du_mma_sync(dot[x],q[x][d],b,dot[x]);
                }
        }
        if constexpr(store_phase) if(base+parallel==store_phase*2) to_v();
        if constexpr(pass_v==2&&!v_before) if(base+parallel==handoff_tiles) to_v();
        auto lookahead=[&]() {
            if(look && base+parallel<Tiles) {
                if constexpr(look==4||look==6) __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int jj=0;jj<parallel;++jj) {
                    #pragma unroll
                    for(int d=0;d<depth;++d) {
                        int at=((base+parallel+jj)*4+d)*64+lane;
                        ahead[jj][d]=k[at];
                    }
                }
                if constexpr(look!=7) __builtin_amdgcn_sched_barrier(0);
            }
        };
        if constexpr(look && (look<5 || look==7)) lookahead();
        if constexpr(Tune&8) __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for(int j=0;j<parallel;++j) {
        if constexpr(look==5||look==6) if(j==parallel/2) lookahead();
        if constexpr(pass_v==3) if(j==parallel/2&&base+parallel==Tiles) to_v();
        auto& dot=pending[j];
        int t=base+j;
        F4 scales;
        if constexpr(cache_scale) scales=restore_scales<(Pickup>>27)&3>(cached,t,lane);
        else if constexpr(early) scales=prefetched[t];
        else __builtin_memcpy(&scales,__builtin_assume_aligned(ks+t*16+group*4,16),16);
        #pragma unroll
        for(int x=0;x<X;++x) {
            float* p=weights[x][t];
            if constexpr(fast) {
                F2 neg={-16.f,-16.f}, mul={qs[x],qs[x]};
                #pragma unroll
                for(int j=0;j<4;j+=2) {
                    F2 ints;
                    if constexpr(shifted_q)
                        ints=F2{__int_as_float(dot[x].x[j]),__int_as_float(dot[x].x[j+1])}-12582912.f;
                    else ints=F2{float(dot[x].x[j]),float(dot[x].x[j+1])};
                    F2 z;
                    if constexpr(Path&8) z=ints*0.03125f;
                    else if constexpr(Tune&49152) {
                        F2 gain{scales[j],scales[j+1]};
                        F2 correction;
                        if constexpr(Tune&32768) {
                            // The bounded path keeps its per-group norms and query
                            // guard just after the head-major scale array.
                            constexpr bool behind_guard = PV_FAMILY==223 && bool(Tune&16384);
                            const float* bias_base=ks+4*n+(behind_guard?n/8+256:0);
                            __builtin_memcpy(&correction,bias_base+t*16+group*4+j,8);
                        } else correction = gain*(-12582912.f);
                        F2 biasdot{__int_as_float(dot[x].x[j]),__int_as_float(dot[x].x[j+1])};
                        z=__builtin_elementwise_fma(biasdot,gain,correction);
                    } else z=ints*F2{scales[j],scales[j+1]};
                    F2 arg=__builtin_elementwise_fma(z,mul,neg);
                    if constexpr(cost_probe==3) {
                        p[j]=fabsf(arg.x);
                        p[j+1]=fabsf(arg.y);
                    } else if constexpr(directed && (Path&(1<<16))) {
                        // Control with the same P127 codes, storage,
                        // affine scales and scheduling, but hardware exp2.
                        p[j]=__builtin_amdgcn_exp2f(arg.x);
                        p[j+1]=__builtin_amdgcn_exp2f(arg.y);
                    } else if constexpr(directed) {
                        F2 ex;
                        if constexpr(exponent_probe) ex=pair_exponent<exponent_probe>(z,mul);
                        else ex=direct_exp<directed>(z,mul);
                        p[j]=ex.x;
                        p[j+1]=ex.y;
                    } else if constexpr((Path>>19)&7) {
                        F2 ex=improved_exp<(Path>>19)&7>(z,mul);
                        p[j]=ex.x;
                        p[j+1]=ex.y;
                    } else if constexpr((Path>>17)&3) {
                        F2 ex=bit_exp<(Path>>17)&3>(z,mul);
                        p[j]=ex.x;
                        p[j+1]=ex.y;
                    } else if constexpr((Path>>11)&7) {
                        F2 ex=exp_pair<(Path>>11)&7,(Path>>14)&7>(z,mul);
                        p[j]=ex.x;
                        p[j+1]=ex.y;
                    } else if constexpr(Path&128) {
                        p[j]=fabsf(arg.x);
                        p[j+1]=fabsf(arg.y);
                    } else {
                        p[j]=__builtin_amdgcn_exp2f(arg.x);
                        p[j+1]=__builtin_amdgcn_exp2f(arg.y);
                    }
                    if constexpr(Edge && !Visible) {
                        int pos=offset+16*t+4*group+j;
                        int end=history+(row+16*x)/8;
                        if(pos>end) p[j]=0.f;
                        if(pos+1>end) p[j+1]=0.f;
                    }
                }
            } else {
            #pragma unroll
            for(int j=0;j<4;++j) {
                float z=static_cast<float>(dot[x].x[j])*scales[j];
                float e=__builtin_amdgcn_exp2f(__builtin_fmaf(z,qs[x],-16.f));
                if constexpr(Edge && !Visible) {
                    if(offset+16*t+4*group+j>history+(row+16*x)/8) e=0.f;
                }
                p[j]=e;
            }
            }
            if constexpr(compress) condensed[x][t]=p_high(p);
            if constexpr(mass_probe) {
                // The FP32 denominator now uses restored P codes. Do not
                // drop the original lane peak or the unsigned replay guard.
            } else if constexpr(reduce==1) {
                vertical[x]+=F4{p[0],p[1],p[2],p[3]};
            } else if constexpr(reduce==2) {
                vertical[x].xy+=F2{p[0],p[1]}+F2{p[2],p[3]};
            } else if constexpr(reduce==3) {
                float a,b;
                asm("v_add_f32 %0,%1,%2":"=v"(a):"v"(p[0]),"v"(p[1]));
                asm("v_add_f32 %0,%1,%2":"=v"(b):"v"(p[2]),"v"(p[3]));
                vertical[x].xy+=F2{a,b};
            } else if constexpr(Tune&8192) {
                float a,b;
                asm("v_add_f32 %0,%1,%2":"=v"(a):"v"(p[0]),"v"(p[1]));
                asm("v_add_f32 %0,%1,%2":"=v"(b):"v"(p[2]),"v"(p[3]));
                subtotal[x]+=a+b;
            } else subtotal[x]+=(p[0]+p[1])+(p[2]+p[3]);
            if constexpr(!fixed) {
                if constexpr(directed==1||directed==3) {
                    static_assert(streams==1 && !Edge);
                    if constexpr(Load&16) {
                        float temp;
                        asm volatile("v_max3_u32 %0, %1, %2, %3":"=v"(temp):"v"(p[0]),"v"(p[1]),"v"(p[2]));
                        asm volatile("v_max3_u32 %0, %1, %2, %3":"=v"(temp):"v"(peak[x]),"v"(temp),"v"(p[3]));
                    }
                    float m;
                    asm("v_max3_u32 %0, %1, %2, %3":"=v"(m):"v"(p[0]),"v"(p[1]),"v"(p[2]));
                    asm("v_max3_u32 %0, %1, %2, %3":"=v"(peak[x]):"v"(peak[x]),"v"(m),"v"(p[3]));
                } else if constexpr(packed) {
                    float t;
                    asm("v_max3_f32 %0, %1, %2, %3":"=v"(t):"v"(p[0]),"v"(p[1]),"v"(p[2]));
                    if constexpr(streams>1) {
                        float& a=maxima[x][(base+j)%streams];
                        asm("v_max3_f32 %0, %1, %2, %3":"=v"(a):"v"(a),"v"(t),"v"(p[3]));
                    } else asm("v_max3_f32 %0, %1, %2, %3":"=v"(peak[x]):"v"(peak[x]),"v"(t),"v"(p[3]));
                } else peak[x]=fmaxf(peak[x],peak4(p));
            }
        }
    }
    }
    if constexpr(streams>1) {
        #pragma unroll
        for(int x=0;x<X;++x) {
            #pragma unroll
            for(int d=1;d<streams;d*=2) {
                #pragma unroll
                for(int i=0;i<streams;i+=2*d)
                    maxima[x][i]=fmaxf(maxima[x][i],maxima[x][i+d]);
            }
            peak[x]=maxima[x][0];
        }
    }
    if constexpr(Measure) stamp[2]=ticks<Measure>();
    if constexpr(k_phase==1) issue_k();
    if constexpr(ks_phase==1) issue_s();
    if constexpr(split && early_v && !store_phase && !pass_v) to_v();
    if constexpr(half_slab) {
        // The first panel has been published. Prefetch the next panel into
        // the same registers; this part overlaps P scaling and packing.
        __builtin_amdgcn_sched_barrier(0);
        auto src=reinterpret_cast<const Vec*>(v);
        #pragma unroll
        for(int i=0;i<published;++i) {
            int d=4*i+threadIdx.x/64;
            staged[i]=src[((d%copies)*4+d/copies+2)*64+lane];
            issue_echo(src,i,((d%copies)*4+d/copies+2)*64+lane);
        }
    }
    if constexpr(k_phase==2) issue_k();
    if constexpr(ks_phase==2) issue_s();
    if constexpr(Measure) stamp[3]=ticks<Measure>();
    using A = typename std::conditional<fp,PA,QA>::type;
    using B = typename std::conditional<fp,VB,KB>::type;
    using C = typename std::conditional<fp,CF,CI>::type;
    constexpr int Frags=fp?Tiles:Tiles/2;
    // A single slab remains live.  After V is visible, try issuing
    // part of the first 16-byte column operands before packing P.
    // Later pairs can be requested while consuming the previous pair.
    // Do not read past the last group: the slab will be reused for K.
    constexpr int take0=Pickup&7, take1=(Pickup>>3)&7;
    static_assert(!Pickup||(early_release && pass_k==1 && pass_v==2 && Frags==(fp_inner?8:4) &&
                  (Threads==256 || Threads==512) && (Path&(1<<30)) && !Edge));
    static_assert(take0<=Frags && take1<=Frags);
    Duo prefetched_v[Pickup?Frags:1];
    // Each output row spans lanes {i,i+16,i+32,i+48}.  All 64 lanes are
    // active on the interior. Compare pairwise vs three independent reads,
    // and issuing them before vs after the V visibility barrier. Never fold
    // the unsigned local peak used by the overflow replay check into this.
    constexpr int peak_plan=(Pickup>>13)&7;
    static_assert(!peak_plan || (directed==1 && !Edge && !fp_inner));
    auto gather_peak=[&](float local) {
        unsigned value=__float_as_uint(local);
        auto from=[&](int mask,unsigned u) {
            if constexpr(Load&8) {
                // The empty operand barrier makes this distinct from the
                // useful shuffle. Use an intrinsic to respect LGKM waits.
                unsigned tmp=u;
                asm volatile("":"+v"(tmp));
                int v=__builtin_amdgcn_ds_bpermute((lane^mask)*4,int(tmp));
                asm volatile(""::"v"(v));
            }
            return unsigned(__builtin_amdgcn_ds_bpermute((lane^mask)*4,int(u)));
        };
        const unsigned floor=__float_as_uint(1e-28f);
        unsigned pair, result;
        if constexpr(peak_plan&1) {
            auto a=from(16,value), b=from(32,value), c=from(48,value);
            asm("v_max3_u32 %0,%1,%2,%3":"=v"(pair):"v"(value),"v"(a),"v"(b));
            asm("v_max3_u32 %0,%1,%2,%3":"=v"(result):"v"(pair),"v"(c),"v"(floor));
        } else {
            auto a=from(16,value);
            asm("v_max_u32 %0,%1,%2":"=v"(pair):"v"(value),"v"(a));
            auto b=from(32,pair);
            asm("v_max3_u32 %0,%1,%2,%3":"=v"(result):"v"(pair),"v"(b),"v"(floor));
        }
        return __uint_as_float(result);
    };
#if PV_FAMILY == 237
    // Keep the overflow check and FP denominator on the original weights.
    // The shifted V range applies to the PV numerator only.
    float own_growth=1.f;
    float prev_inv[X];
    QA prev_p[X][4];
    if constexpr(Half) {
        static_assert(Intervention==0 && Format && k_phase==4 && (ks_phase==5 || !ks_phase) &&
                      X==2 && T==128 && masked_gain==2 && !fp && !wide &&
                      defer==2 && take0==1 && pass_k==1 && pass_v==2 && peak_plan==3);
        const unsigned slot=(unsigned(offset-history)>>7)&63u;
        own_growth=(offset>=history && ((range_mask>>slot)&1u))?1.5f:1.f;
        #pragma unroll
        for(int x=0;x<X;++x) {
            auto guard=__float_as_uint(peak[x]);
            asm("v_max_u32 %0, %1, %2":"=v"(topbits[x]):"v"(topbits[x]),"v"(guard));
            if constexpr(Half==1) {
                saved->peak[x]=peak[x]*own_growth;
                carried[x]=vertical[x];
                #pragma unroll
                for(int i=0;i<8;++i)
                    saved->save(weights[x][i],8*x+i,scratch);
            } else peak[x]=fmaxf(saved->peak[x],peak[x]*own_growth);
        }
        if constexpr(Half==1) {
            saved->factor=own_growth;
            issue_k();
            issue_s();
            // V0 is in slab 1. K1 will be consumed from slab 0.
            __syncthreads();
            #pragma unroll
            for(int i=0;i<4;++i)
                reinterpret_cast<Vec*>(scratch)[threadIdx.x+Threads*i]=next_k[i];
            return;
        }
    }
#endif
    float reduced[X];
    if constexpr(peak_plan>=5) {
        // Exchange only the high 16 bits of two positive peaks. Recreate
        // each as the midpoint of its own bin, including the floor. For
        // m>=1 the largest ratio is (m+2^-7)/(m+2^-8) <= 258/257.
        // Thus 127*x/peak_mid < 127.495, still strictly in the signed code
        // range after nearest-even rounding. Keep the unrounded overflow
        // guard local; non-finite inputs still go through rescue.
        static_assert(X==2 && !Edge && !fp && !wide);
        const unsigned floor=__float_as_uint(1e-28f);
        constexpr unsigned mid=0x8000u;
        if constexpr(peak_plan==5) {
            #pragma unroll
            for(int x=0;x<2;++x) {
                unsigned w=__float_as_uint(gather_peak(peak[x]));
                reduced[x]=__uint_as_float((w&0xffff0000u)|mid);
            }
        } else {
            const unsigned pair=__builtin_amdgcn_perm(__float_as_uint(peak[1]),__float_as_uint(peak[0]),0x07060302);
            auto get=[&](unsigned u,int mask) {
                return unsigned(__builtin_amdgcn_ds_bpermute((lane^mask)*4,int(u)));
            };
            auto both=[](unsigned u,unsigned v) {
                unsigned w;
                asm("v_pk_max_u16 %0, %1, %2":"=v"(w):"v"(u),"v"(v));
                return w;
            };
            unsigned m;
            if constexpr(peak_plan==6) {
                m=both(both(pair,get(pair,16)),both(get(pair,32),get(pair,48)));
            } else {
                auto left=both(pair,get(pair,16));
                m=both(left,get(left,32));
            }
            const unsigned floor2=both(m,(floor&0xffff0000u)|(floor>>16));
            reduced[0]=__uint_as_float((floor2<<16)|mid);
            reduced[1]=__uint_as_float((floor2&0xffff0000u)|mid);
        }
        __builtin_amdgcn_sched_barrier(0);
    } else if constexpr(peak_plan>=3) {
        #pragma unroll
        for(int x=0;x<X;++x) reduced[x]=gather_peak(peak[x]);
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr(take0) {
        __syncthreads();
        #pragma unroll
        for(int u=0;u<take0;++u)
            prefetched_v[u]=read_pair_volatile<Path>(v_slab,v_index(u,0));
        __builtin_amdgcn_sched_barrier(0);
    }
    A left[X][Frags];
    float step[X];
#if PV_FAMILY == 237 && defined(BW_PAIR_PACK_NOW)
    // Retire the second 64-element panel before unpacking the first. In
    // the single-panel kernel lazy packing is preferable, so keep it.
    constexpr int prepared=Half==2 ? Frags : (stream_p ? stream_p%3 : Frags);
#else
    constexpr int prepared=stream_p ? stream_p%3 : Frags;
#endif
    static_assert(!stream_p || (Frags==4 && !fp && fast && X==2 &&
                  !compress && !cost_probe && !mass_probe && !half_slab &&
                  (standard_flow || (masked_gain==2 && (!wide || stream_p==3)) || (local_v==2 && wide && stream_p==3))));
    float p_multiplier[X];

    #pragma unroll
    for(int x=0;x<X;++x) {
        if constexpr(!Half&&(directed==1||directed==3)) {
            // Keep independent overflow bounds for each pair of adjacent
            // tokens when a wave can be selectively repaired.
            uint32_t& top=topbits[(Path&(1<<21))?x:0];
            asm("v_max_u32 %0, %1, %2":"=v"(top):"v"(top),"v"(peak[x]));
        }
        if constexpr(mass_probe) {}
        else if constexpr(carry) {
            if constexpr(carry<=2) carried[x]+=vertical[x];
            else carried[x]=vertical[x];
        } else if constexpr(Path&32) mass[x]+=weights[x][0][0];
        else if constexpr(reduce) {
            F4 v=vertical[x];
            mass[x]+=(v.x+v.y)+(v.z+v.w);
        } else mass[x]+=subtotal[x];
        float a;
        if constexpr(fixed) a=0.015625f;
        else if constexpr(peak_plan>=3) a=reduced[x];
        else if constexpr(peak_plan) a=gather_peak(peak[x]);
        else if constexpr(Tune&2048) {
            float l=peak[x];
            float v=__int_as_float(__builtin_amdgcn_ds_bpermute((lane^16)*4,__float_as_int(l)));
            asm("v_max_f32 %0, %1, %2":"=v"(l):"v"(l),"v"(v));
            float f=__int_as_float(__builtin_amdgcn_ds_bpermute((lane^32)*4,__float_as_int(l)));
            asm("v_max3_f32 %0, %1, %2, %3":"=v"(a):"v"(l),"v"(f),"v"(1.e-28f));
        } else if constexpr(lane_sw) {
            float local=peak[x];
            float remote=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(local),0x401f));
            asm("v_max_f32 %0, %1, %2":"=v"(local):"v"(local),"v"(remote));
            float far=__shfl_xor(local,32,64);
            asm("v_max3_f32 %0, %1, %2, %3":"=v"(a):"v"(local),"v"(far),"v"(1.e-28f));
        } else a=fmaxf(maximum(peak[x]),1e-28f);
        const float levels=fp?1024.f:(wide?255.f:127.f);
        constexpr int grid=BW_MASS_LANES?0:((Pickup>>20)&7);
        static_assert(!grid || (!fp && !wide && !fixed && defer==2));
        float spacing=a*(1.0f/levels);
        if constexpr(suffix_probe && !Half) {
            static_assert(!fp && (!wide || (masked_gain==2 && stream_p==3)) && (defer==2 || Shared::integer) && T==128);
            // Grow the step of *unseen-at-fit-time* V only. One uniform
            // multiplier per key group. It belongs in the scale of the
            // restored dot and the alternating bias, never in P or mass.
            constexpr float growth=suffix_probe==3 ? 1.25f : 1.5f;
            bool recent=offset >= (history ? history : 2048);
            if constexpr(masked_gain) {
                // Mask is query independent, but read only the bit of
                // this complete causal group. Do not wrap into history.
                const unsigned slot=(unsigned(offset-history)>>7)&63u;
                recent = recent && ((range_mask>>slot)&1u);
            }
            if constexpr(grid_test) {
                // Shift the range expansion to P so every partial has
                // a common unit, including flagged suffix groups.
                spacing=Shared::step;
                p_multiplier[x]=Shared::inverse*(recent?growth:1.f);
            } else spacing=a*(recent ? growth/levels : 1.f/levels);
        }
        if constexpr(grid) {
            // Positive normal FP32. Round UP so the local peak still
            // fits signed INT8. Grid 1/2 share the same power-of-two step.
            constexpr int mantissa=grid<3?0:grid-2;
            constexpr unsigned low=(1u<<(23-mantissa))-1;
            spacing=__uint_as_float((__float_as_uint(spacing)+low)&~low);
        }
        step[x]=spacing;
        if constexpr(defer) {
            // A signed, per-128-position orientation is applied to staged V.
            // Undo it on the P step. The corresponding accumulator offset is
            // shared by all 128 output channels in the query.
            if constexpr(defer==2) step[x]=Half==2 ? ((offset&256)?step[x]:-step[x])
                                               : ((offset&128)?-step[x]:step[x]);
            correction[x]=__builtin_fmaf(step[x],12582912.f,correction[x]);
        }
        const float inv=grid?__builtin_amdgcn_rcpf(spacing):(Path&64)?8192.f:__builtin_amdgcn_rcpf(a)*levels;
        if constexpr(stream_p && !grid_test) p_multiplier[x]=inv;
#if PV_FAMILY == 237
        if constexpr(Half==2) {
            // V0 and V1 have opposite signs. Alternate the orientation of
            // successive pairs to keep the bias correction small.
            const float oriented=(offset&256)?inv:-inv;
            prev_inv[x]=oriented*saved->factor;
            p_multiplier[x]=-oriented*own_growth;
        }
#endif
        #pragma unroll
        for(int u=0;u<prepared;++u) {
            if constexpr(Half==2) {
                left[x][u]=fragment<QA>({pack_fused<0>(weights[x][u*2],p_multiplier[x]),
                                         pack_fused<0>(weights[x][u*2+1],p_multiplier[x])});
            } else if constexpr(fp) {
                const float* p=weights[x][u];
                left[x][u]=fragment<PA>({half2bits(p[0]*inv,p[1]*inv),half2bits(p[2]*inv,p[3]*inv)});
            } else {
                if constexpr(compress) {
                    left[x][u]=fragment<QA>({from_high(condensed[x][u*2],inv),from_high(condensed[x][u*2+1],inv)});
                } else if constexpr(grid==2) {
                    float unit=spacing*12582912.f;
                    left[x][u]=fragment<QA>({pack_power2(weights[x][2*u],unit),pack_power2(weights[x][2*u+1],unit)});
                } else if constexpr(cost_probe==1 || cost_probe==2) {
                    auto surrogate=[](const float* m) {
                        unsigned a=__float_as_uint(m[0]), b=__float_as_uint(m[1]);
                        unsigned c=__float_as_uint(m[2]), d=__float_as_uint(m[3]);
                        if constexpr(cost_probe==2) return a;
                        auto x=__builtin_amdgcn_perm(b,a,0x01000400);
                        auto y=__builtin_amdgcn_perm(d,c,0x01000400);
                        return __builtin_amdgcn_perm(y,x,0x05040100);
                    };
                    left[x][u]=fragment<QA>({surrogate(weights[x][u*2]),surrogate(weights[x][u*2+1])});
                } else if constexpr(Tune&4096)
                    left[x][u]=fragment<QA>({pack_scalar(weights[x][u*2],inv),pack_scalar(weights[x][u*2+1],inv)});
                else if constexpr(fast)
                    left[x][u]=fragment<QA>({pack_fused<wide?128:0>(weights[x][u*2],inv),pack_fused<wide?128:0>(weights[x][u*2+1],inv)});
                else left[x][u]=fragment<QA>({low_four(weights[x][u*2],inv),low_four(weights[x][u*2+1],inv)});
            }
        }
        if constexpr(mass_probe) {
            // Accumulate packed bytes in INT32. Max 32*127 per lane.
            // V is alternately negated, the denominator is always positive.
            static_assert(!wide && Frags==4 && defer==2);
            int m0=0, m1=0;
            #pragma unroll
            for (int u=0;u<Frags;++u) {
                Word z;
                __builtin_memcpy(&z,left[x][u].x,8);
                constexpr int ones=0x01010101;
                asm("v_dot4_i32_i8 %0, %1, %2, %0":"+v"(m0):"v"(z.lo),"v"(ones));
                if constexpr(mass_probe==3)
                    asm("v_dot4_i32_i8 %0, %1, %2, %0":"+v"(m1):"v"(z.hi),"v"(ones));
                else
                    asm("v_dot4_i32_i8 %0, %1, %2, %0":"+v"(m0):"v"(z.hi),"v"(ones));
            }
            mass[x]=__builtin_fmaf(float(m0+m1),spacing,mass[x]);
        }
    }
#if PV_FAMILY == 237 && defined(BW_PAIR_PACK_NOW)
    if constexpr(Half==2) __builtin_amdgcn_sched_barrier(0);
#endif
    if constexpr(k_phase==3) issue_k();
    if constexpr(ks_phase==3) issue_s();
    if constexpr(Measure) stamp[4]=ticks<Measure>();
    if constexpr(split) {
        if constexpr(!early_v) to_v();
        if constexpr(Path&4)
            asm volatile("s_waitcnt vmcnt(0)\n\ts_mov_b32 m0, -1":::"memory","m0");
        if constexpr(!take0) __syncthreads();
        v=v_slab;
    }
    if constexpr(k_phase==4) issue_k();
    if constexpr(ks_phase==4) issue_s();
    if constexpr(Measure) stamp[5]=ticks<Measure>();
    // Accumulate T positions in INT32 and restore the P step only once.
    // QK batches the reads of 2 or 4 fragments. PV has a different order:
    // two output columns at a time, all K slices for a column are reused.
    constexpr int vb=(Path>>26)&3;
    constexpr int ncol=(1<<vb)>>1;
    Duo column[ncol?ncol:1][Frags];
    auto publish_k=[&]() {
        // Last V operands are now in registers. Both CTA barriers are
        // required, even with only a single resident CTA.
        if constexpr(pass_k) {
            __syncthreads();
            auto dst=reinterpret_cast<Vec*>(scratch);
            #pragma unroll
            for(int i=0;i<T*8/Threads;++i) // K stays INT8 even for FP16 PV.
                dst[threadIdx.x+Threads*i]=next_k[i];
        }
    };
    // A208. The first three groups used to retire all their packed
    // accumulators between the last MMAC and the next LDS wait. Keep
    // them local and retire into disjoint output columns of the same
    // query, while dispatching a later group. No new key-group summation.
    CI older[X][2];
    // A211. Limit the overlap to a single 16-query or 16-output
    // half. A full delayed group can add sixteen live registers.
    auto delayed_half=[](int x,int c) {
        return Retire==6?x==0 : Retire==7?x==1 :
               Retire==8?c==0 : Retire==9?c==1 : true;
    };
    auto finish_older=[&](int prev,int x) {
        #pragma unroll
        for(int c=0;c<2;++c) {
            if(!delayed_half(x,c)) continue;
            #pragma unroll
            for(int j=0;j<4;j+=2) {
                auto& dst=acc[x][2*prev+c];
                F2 v{dst[j],dst[j+1]}, gain{step[x],step[x]};
                F2 partial{__int_as_float(older[x][c].x[j]),__int_as_float(older[x][c].x[j+1])};
                asm("v_pk_fma_f32 %0, %1, %2, %3":"=v"(v):"v"(partial),"v"(gain),"v"(v));
                dst[j]=v.x;
                dst[j+1]=v.y;
            }
        }
    };
    #pragma unroll
    for(int group_col=0;group_col<4;++group_col) {
        if constexpr(k_phase==5) if(group_col==1) issue_k();
        if constexpr(k_phase==6) if(group_col==2) issue_k();
        if constexpr(ks_phase>=5) if(group_col==ks_phase-4) issue_s();
        if constexpr(ncol!=0) {
            if(group_col%ncol==0) {
                #pragma unroll
                for(int c=0;c<ncol;++c) {
                    #pragma unroll
                    for(int u=0;u<Frags;++u) {
                        int at=v_index(u,group_col+c);
                        if constexpr(Pickup) {
                            if(u<(group_col?take1:take0)) column[c][u]=prefetched_v[u];
                            else column[c][u]=read_pair_volatile<Path>(v,at);
                        }
                        else if constexpr(Path&(1<<30)) column[c][u]=read_pair_volatile<Path>(v,at);
                        else column[c][u]=pair_at(v,at);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        Vec spectator[echo==3?Frags:1];
        if constexpr(echo==3) {
            #pragma unroll
            for(int u=0;u<Frags;++u) {
                // Issue every extra read before either panel or K can
                // overwrite this region. Both panels use the same fence.
                Duo piece=read_pair_volatile<Path>(v,1024+v_index(u,group_col));
                __builtin_memcpy(&spectator[u],&piece,16);
            }
        }
        if constexpr(half_slab) {
            static_assert(pass_k==1 && ncol==1 && take0==1);
            if (group_col==1) {
                // Last read of the first V panel is issued above.  Do
                // not publish the next K until both panels are consumed.
                __syncthreads();
                auto dst=reinterpret_cast<Vec*>(v_slab);
                #pragma unroll
                for(int i=0;i<published;++i) {
                    retire_echo(i,dst);
                    dst[threadIdx.x+Threads*i]=staged[i];
                }
                __syncthreads();
            }
        }
        if constexpr(pass_k==1) if(group_col==(k_turn?2:3)) publish_k();
        C dot[X][2];
        CI init[2];
        if constexpr(wide) {
            // S_8 = round(255 * P / max(P)) - 128.  Seed the first signed
            // MMAC with 128 * sum(V). No extra multiply in the query loop.
            // After ANY partial K the coefficients of V are either unsigned
            // probabilities or 128.  128*255*127=4145280 < 2^22.
            #pragma unroll
            for(int j=0;j<2;++j) {
                const int* ptr=seed+(local_v?n:0)+offset+group_col*32+j*16+group*4;
                __builtin_memcpy(init[j].x,__builtin_assume_aligned(ptr,16),16);
            }
        }
        #pragma unroll
        for(int x=0;x<X;++x) {
            if constexpr(raw) {
                #pragma unroll
                for(int j=0;j<4;++j) {
                    dot[x][0].x[j]=__float_as_int(acc[x][group_col*2][j]);
                    dot[x][1].x[j]=__float_as_int(acc[x][group_col*2+1][j]);
                }
            } else if constexpr(wide) {
                dot[x][0]=init[0];
                dot[x][1]=init[1];
            } else {
#if PV_FAMILY==206 && defined(BW_SAME_BYTES) && defined(BW_FLOAT_ZERO)
                // A297. Avoid moving a large bitcast seed to the half MMAC.
                // Adjacent fp32 additions below restore the exact bias once.
                constexpr bool zero_half=SameCodes==2;
#else
                constexpr bool zero_half=false;
#endif
                du_fill_fragment(dot[x][0],shift&&!zero_half?bias:0);
                du_fill_fragment(dot[x][1],shift&&!zero_half?bias:0);
            }
        }
#if PV_FAMILY == 237
        if constexpr(Half==2) {
            // 256 * 127^2 = 4,129,024 < 2^22. The biased dot remains
            // exactly representable through all eight INT8 MMACs.
            #pragma unroll
            for(int u=0;u<4;++u) {
                Duo old=read_pair_volatile<Path>(scratch+2048,v_index(u,group_col));
                B lo0=fragment<B>(old.a), hi0=fragment<B>(old.b);
                #pragma unroll
                for(int x=0;x<2;++x) {
                    if(group_col==0) {
                        prev_p[x][u]=fragment<QA>({
                            saved->code(8*x+2*u, prev_inv[x],scratch),
                            saved->code(8*x+2*u+1, prev_inv[x],scratch)});
                    }
#if defined(BW_PAIR_INLINE_DIAGNOSTIC)
                    // Reproduction ONLY. Under high pressure the older asm
                    // seed gave non-repeatable columns 0..15 in B238.
                    if(u==0) {
                        start_mma(dot[x][0],prev_p[x][u],lo0,dot[x][0]);
                        start_mma(dot[x][1],prev_p[x][u],hi0,dot[x][1]);
                    } else
#endif
                    {
                        du_mma_sync(dot[x][0],prev_p[x][u],lo0,dot[x][0]);
                        du_mma_sync(dot[x][1],prev_p[x][u],hi0,dot[x][1]);
                    }
                }
            }
        }
#endif
        #pragma unroll
        for(int u=0;u<Frags;++u) {
            if constexpr(Path&512) if(u>0) continue;
            Duo r;
            if constexpr(ncol) r=column[group_col%ncol][u];
            else if constexpr(Path&(1<<30)) r=read_pair_volatile<Path>(v,(u*8+group_col*2)*64+lane*2);
            else r=readv?vreg[u*4+group_col]:pair_at(v, (u*8+group_col*2)*64+lane*2);
            B lo=fragment<B>(r.a), hi=fragment<B>(r.b);
            if constexpr(echo==3) asm volatile(""::"v"(spectator[u]));
            if constexpr(take1) if(group_col<3 && u<take1) {
                prefetched_v[u]=read_pair_volatile<Path>(v,v_index(u,group_col+1));
                if constexpr(Pickup&64) __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr(pass_k==2) if(group_col==3 && u==Frags/2) publish_k();
            if constexpr(stream_p) {
                if(group_col==0 && u>=prepared) {
                    // Keep the first matrix use ahead of later packs.
                    // This is a scheduling cut, not a wave barrier.
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int x=0;x<X;++x) {
                        if constexpr(grid_test) {
                            float levels=(Shared::integer && (offset&128)) ? -127.f:127.f;
                            left[x][u]=fragment<QA>({
                                shared_code(weights[x][2*u],p_multiplier[x],levels),
                                shared_code(weights[x][2*u+1],p_multiplier[x],levels)});
                        } else if constexpr(wide) {
                            left[x][u]=fragment<QA>({pack_fused<128>(weights[x][2*u],p_multiplier[x]),
                                                    pack_fused<128>(weights[x][2*u+1],p_multiplier[x])});
                        } else left[x][u]=fragment<QA>({
                            stream_code<Load,PCode>(weights[x][2*u],p_multiplier[x]),
                            stream_code<Load,PCode>(weights[x][2*u+1],p_multiplier[x])});
                    }
                }
            }
            if constexpr(Retire) {
                if(group_col>0) {
                    #pragma unroll
                    for(int x=0;x<X;++x) {
                        int phase=Retire==3 ? 1+x : Retire==4 ? 0 : Retire>=5 ? 1 : Retire;
                        if(u==phase) {
                            if constexpr(Retire!=5) __builtin_amdgcn_sched_barrier(0);
                            finish_older(group_col-1,x);
                        }
                    }
                }
            }
#if PV_FAMILY==206 && defined(BW_SAME_BYTES) && defined(BW_SHARE_WIDEN)
            if constexpr(SameCodes>=2) {
                static_assert(X==2 && Frags==4);
                equal_code_rows<SameCodes>(dot,left,u,lo,hi);
                continue;
            }
#endif
            #pragma unroll
            for(int x=0;x<X;++x) {
                if constexpr(work&4) {
                    // One extra integer MMAC per real PV MMAC. No extra
                    // memory operand or contribution to the useful sum.
                    // This is an issue-pressure intervention, not FP16.
                    using I2=uint32_t __attribute__((ext_vector_type(2)));
                    I2 a0,b0,b1;
                    Vec prod,zero={0,0,0,0};
                    __builtin_memcpy(&a0,left[x][u].x,8);
                    __builtin_memcpy(&b0,lo.x,8);
                    __builtin_memcpy(&b1,hi.x,8);
                    asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3" : "=&v"(prod):"v"(a0),"v"(b0),"v"(zero));
                    asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3" : "=&v"(prod):"v"(a0),"v"(b1),"v"(zero));
                }
#if PV_FAMILY==206 && defined(BW_SAME_BYTES)
                if constexpr(SameCodes) {
                    equal_code_pv<SameCodes>(dot[x][0],dot[x][1],left[x][u],lo,hi);
                } else
#endif
                if constexpr(init_p&&!fp&&!raw&&!Half) {
                    if(u==0) {
                        start_mma(dot[x][0],left[x][u],lo,dot[x][0]);
                        start_mma(dot[x][1],left[x][u],hi,dot[x][1]);
                    } else {
                        du_mma_sync(dot[x][0],left[x][u],lo,dot[x][0]);
                        du_mma_sync(dot[x][1],left[x][u],hi,dot[x][1]);
                    }
                } else {
                    du_mma_sync(dot[x][0],left[x][u],lo,dot[x][0]);
                    du_mma_sync(dot[x][1],left[x][u],hi,dot[x][1]);
                }
            }
        }
        #pragma unroll
        for(int x=0;x<X;++x) {
            #pragma unroll
            for(int c=0;c<2;++c) {
                if constexpr(Retire) {
                    static_assert(X==2 && packed && !raw && defer==2 && !local_v && Frags==4 && ncol==1);
                    if(group_col<3 && delayed_half(x,c)) {
                        older[x][c]=dot[x][c];
                        continue;
                    }
                }
                if constexpr(packed&&!raw) {
                    using Pair=float __attribute__((ext_vector_type(2)));
                    Pair s={step[x],step[x]};
                    #pragma unroll
                    for(int j=0;j<4;j+=2) {
                        Pair v={acc[x][group_col*2+c][j],acc[x][group_col*2+c][j+1]};
                        Pair p;
                        if constexpr(defer) {
                            p=Pair{__int_as_float(dot[x][c].x[j]),__int_as_float(dot[x][c].x[j+1])};
#if PV_FAMILY==206 && defined(BW_SAME_BYTES) && defined(BW_FLOAT_ZERO)
                            if constexpr(SameCodes==2) p+=12582912.f;
#endif
                        }
                        else if constexpr(shift)
                            p=Pair{__int_as_float(dot[x][c].x[j]),__int_as_float(dot[x][c].x[j+1])}-12582912.f;
                        else p=Pair{float(dot[x][c].x[j]),float(dot[x][c].x[j+1])};
                        if constexpr(local_v) {
                            // Local steps use MMAC output lane order. Both
                            // query fragments consume the same channel pair.
                            int at=offset+(group_col*2+c)*16+group*4+j;
                            Pair ratio;
                            __builtin_memcpy(&ratio,__builtin_assume_aligned(seed+at,8),8);
                            if constexpr(local_v==2) s=Pair{step[x],step[x]}*ratio;
                            else p=p*ratio;
                        }
                        if constexpr(Load&4) {
                            Pair unused;
                            asm volatile("v_pk_fma_f32 %0, %1, %2, %3":"=v"(unused):"v"(p),"v"(s),"v"(v));
                        }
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

template<int W,int X,int T,int Options,int Measure=0,int Tune=0,int Path=0,int Lead=0,int Pickup=0,bool Stripe=false,bool Sparse=false
#if PV_FAMILY == 206 || PV_FAMILY == 208 || PV_FAMILY == 223 || PV_FAMILY == 232 || PV_FAMILY == 237
         ,int Intervention=0
#endif
         >
// A115 is an isolated allocation probe for PV_FAMILY=114. Keep the 1119
// and 1153 controls in the same binary unconstrained. Never infer resident
// workgroups from this request; inspect the linked code object and spills.
#if defined(BW_VGPR_CAP)
__device__ __forceinline__ void body127(Args a) {
#else
__global__ __launch_bounds__(W*64) void block127(Args a) {
#endif
    constexpr int Mode=Options&7;
    constexpr int threads=W*64, R=W*X*16, words=T*16;
#if PV_FAMILY != 206 && PV_FAMILY != 208 && PV_FAMILY != 223 && PV_FAMILY != 232 && PV_FAMILY != 237
    constexpr int Intervention=0;
#endif
    static_assert((words/2)%threads==0);
    const int tid=threadIdx.x, wave=tid/64, lane=tid%64, group=lane/16;
    // Optional head stripes change only launch geometry.  gridDim.y=8
    // mirrors a second stripe from the shorter half, four KV heads at a time.
    // All 19 layouts for the same Lead use one code object and one symbol.
    constexpr int groups=65536/R;
    static_assert(!Stripe || (W==4 && X==2 && !Measure));
    #if PV_FAMILY==134 || BW_SELECTIVE_PV
    #if PV_FAMILY==195 && defined(BW_REVISIT_STRIPES)
    const int head=Stripe ? int(blockIdx.y&3) : int((a.head_map>>(2*blockIdx.y))&3);
    #else
    static_assert(!Stripe);
    const int head=(a.head_map>>(2*blockIdx.y))&3;
    #endif
    #else
    const int head=Stripe?(blockIdx.y&3):blockIdx.y;
    #endif
    const int index=Stripe?blockIdx.z*gridDim.x+blockIdx.x:blockIdx.x;
    const int first=Stripe?((blockIdx.y&4)?index:groups-1-index)*R:(gridDim.x-1-blockIdx.x)*R;
    const int row=first+wave*(X*16)+lane%16;
    const int flag=head*4096+first/16+wave*X;
    // A pathological transition in V can overflow the protected FP16
    // operand even with a finite Softmax denominator. Use the physical
    // cache in this case. Only one head and its affected CTAs are replayed.
    constexpr bool masked=bool(Options&(1<<29))&&bool(Path&(1<<21));
    static_assert(!masked || (X==2 && T==128 && (Path&(1<<25))));
    constexpr unsigned all_tokens=masked?15u:1u;
    static_assert(!Lead || (Lead>=512 && Lead%128==0 && Lead<8192 && masked && !Measure));
    // The first Lead queries use raw FP16 V (no metadata from a future
    // position). Later queries can safely consume [256, Lead) statistics.
    const bool warm=Lead && first<Lead*8;
    bool unsafe=false;
    int first_unsafe=65536;
    if constexpr(Path&(1<<25)) {
        first_unsafe=warm?65536:int(a.meta[1024+head]);
        // Do not change an earlier query's summation order when a bad
        // element belongs to a future token within this very same CTA.
        if constexpr(masked) unsafe=first_unsafe<=a.n-8192+first/8;
        else unsafe=first_unsafe<a.n-8192+(first+R)/8;
    }
    if(!a.geom[0]||unsafe) {
        if(lane==0) a.flags[flag]=all_tokens;
        return;
    }
    #if PV_FAMILY==67
    if(a.cycles && tid==0) {
        // No spinning or rendezvous. The peak counts CTAs whose leader
        // entered but has not finished. Treat as an empirical lower bound.
        auto count=atomicAdd(a.cycles,1u)+1;
        atomicMax(a.cycles+1,count);
        atomicAdd(a.cycles+2,1u);
    }
    #endif
    const int n=a.n, history=n-8192;
    const Word* k=a.k+head*n*16;
    const float* ks=a.ks+head*n;
    constexpr bool fp_inner=(Path&(1<<28))!=0;
    const Word* v=fp_inner?a.edge+head*(n+Lead)*32:a.v+head*n*16;
    const int* seed=nullptr;
    if constexpr(Pickup&(1<<30))
        seed=reinterpret_cast<const int*>(a.v+4*n*16)+blockIdx.y*n*((Path&(1<<22))?2:1);
    else if constexpr(Path&(1<<22)) seed=reinterpret_cast<const int*>(a.v+4*n*16)+head*n;
    int stop=history+(first/(8*128)+1)*128-a.tail;
    // On a shift of the V distribution, reuse the FP16 V view which is
    // already present for the causal edge. Only include *complete*, visible
    // 128-token groups. No query can select its path based on a future token.
    // On the first chunk the raw prefix and the full centered edge view
    // are already staged. For a visible outlier tile, elide just one INT8
    // contribution and consume that same group in the FP16 epilogue.
    uint64_t range_mask=0;
    if constexpr(BW_RANGE_MASK && !(Pickup&(1<<30)) &&
                 (((Pickup>>17)&7)==2 || ((Pickup>>17)&7)==3)) {
        const float* gain=a.meta+1032+head*2;
        range_mask=__float_as_uint(gain[0]) | (uint64_t(__float_as_uint(gain[1]))<<32);
    }
    uint64_t repaired=0;
    if constexpr(Sparse) {
        static_assert(Lead>0 && T==128 && Mode==7 && !Measure && !Stripe && W==4 && X==2);
        if(!warm) {
            const float* bits=a.meta+1032+head*2;
            uint64_t mask=__float_as_uint(bits[0]) | (uint64_t(__float_as_uint(bits[1]))<<32);
            // stop is exclusive, group-aligned and strictly below 8192.
            repaired=mask&((uint64_t(1)<<(stop/128))-1);
        }
    } else if constexpr((Options&8)&&(Path&(1<<25))&&(Options&(1<<29))) {
        static_assert(T==128 || T==64);
        int cut=int(a.meta[1028+head])&~127;
        stop=stop<cut?stop:cut;
    }
    const int edge0=Lead?256:history+128-a.tail;
    if(warm) stop=0;
    const Word* edge=a.edge+head*(fp_inner?n+Lead:(256+n-edge0+Lead))*32+(warm?n*32:0);
    QA q[X][4];
    // The short shift8 map is unambiguous in the exponent interval
    // [0.5,1). The adjacent bin [0.25,0.5) and x==1 have bit 31 set
    // after the shift and are caught by the existing unsigned maximum.
    // Below 0.25, a wrapped result could masquerade as a valid weight.
    // Cauchy bounds |log2(score weight)| before subtracting the offset.
    // 236 keeps x above 0.2557, leaving >2 whole log2 units of slack.
    constexpr bool bound_guard=!(Pickup&(1<<30)) &&
        (((PV_FAMILY==142 || BW_SELECTIVE_PV || PV_FAMILY==153) && ((Pickup>>17)&7)==4) ||
         ((PV_FAMILY==153 || BW_SUFFIX_GAIN) && ((Pickup>>17)&7)>=6) ||
         (BW_RANGE_MASK && ((Pickup>>17)&7)==3));
    static_assert(!bound_guard || (T==128 && masked && X==2 && W==4));
    unsigned bound_bits[X]={};
    const float k2=bound_guard?a.ks[4*n+n/8+head*64+first/1024]:0.f;
    float qs[X],mass[X]={},correction[X]={};
    F4 carried[X]={};
    float acc[X][8][4]={};
    #pragma unroll
    for(int x=0;x<X;++x) {
        int r=row+16*x;
        const int i=r/8*32+head*8+r%8;
        qs[x]=a.qs[i]*a.scale;
        unsigned q2=0;
        #pragma unroll
        for(int d=0;d<4;++d) {
            Word word;
            __builtin_memcpy(&word,__builtin_assume_aligned(a.q+128*i+32*d+group*8,8),8);
            q[x][d]=fragment<QA>(word);
            if constexpr(bound_guard) {
                asm("v_dot4_i32_i8 %0, %1, %1, %0":"+v"(q2):"v"(word.lo));
                asm("v_dot4_i32_i8 %0, %1, %1, %0":"+v"(q2):"v"(word.hi));
            }
        }
        if constexpr(bound_guard) {
            // K2 includes only fully visible groups before the right edge.
            float scale=qs[x];
            float b2=sum_lanes(float(q2))*scale*scale*k2;
            bound_bits[x]=(stop>256 && !(b2<=236.f*236.f)) ? 0x80000000u:0u;
        }
    }
    extern __shared__ Word storage[] __attribute__((aligned(16)));
    constexpr bool dual=Mode==3||Mode==5;
    // Mode seven primes K in increasing page order. K(t+1) is prefetched
    // into registers while the single LDS slab still holds V(t).
    constexpr bool reverse=Mode>=4&&Mode<7;
    constexpr bool alias_scale=(Tune&33554432)!=0;
    constexpr bool share=(Mode>=2&&Mode<6)||alias_scale;
    static_assert(!alias_scale||(Options&4194304));
    constexpr bool next=Mode==6||Mode==7;
    constexpr bool cache_scale=(Options&262144)!=0;
    constexpr bool schedule=(Options&2097152)!=0;
    constexpr int copies=words/2/threads;
    constexpr int stride=words*2+(share?T/2:0);
    Vec rk[copies],rv[copies];
    float rs;
    F4 cached[T/16];
    constexpr int ks_phase=(Tune>>27)&7;
    if constexpr(ks_phase) {
        static_assert(cache_scale && !share && reverse==bool(Tune&1073741824));
        int t0=reverse?stop-T:256;
        stage_scales<(Pickup>>27)&3,T/16>(cached,ks+t0,lane);
    }
    if constexpr(dual||next) {
        int t0=reverse?stop-T:256;
        #pragma unroll
        for(int j=0;j<copies;++j) {
            rk[j]=reinterpret_cast<const Vec*>(k+t0*16)[tid+j*threads];
            rv[j]=reinterpret_cast<const Vec*>(v+t0*16)[tid+j*threads];
        }
        if constexpr(share) if(tid<T) rs=ks[t0+tid];
    }
    constexpr bool directk=(Options&65536)!=0, directv=(Options&131072)!=0;
    constexpr bool split=(Options&4194304)!=0;
    constexpr bool prime_k=(Options&(1<<29)) && (Path&49152)==32768 && (((Path-131072)>>19)&3);
    static_assert(!prime_k || (Mode==7 && !(Options&268435456) && !share && !directk));
    if constexpr(prime_k) {
        auto init=reinterpret_cast<Vec*>(storage);
        #pragma unroll
        for(int j=0;j<copies;++j) init[tid+j*threads]=rk[j];
    }
    constexpr bool two_barriers=(Options&(1<<29))&&((Path&49152)==49152);
    static_assert(!two_barriers || !(Options&268435456));
    uint32_t durations[9]={};
    uint32_t topbits[masked?X:1]={};
    if constexpr(bound_guard) {
        #pragma unroll
        for(int x=0;x<X;++x) topbits[x]=bound_bits[x];
    }
    uint32_t start_loop=ticks<Measure>();
#if PV_FAMILY == 237
    // Keep the unpaired last group out of the carried region. Its K and
    // KS are primed by the second half of the final pair, just like the
    // last orphan on a head-specific protection boundary.
    if constexpr(Intervention) {
        static_assert(Intervention<=3 && T==128 && W==4 && X==2 && Mode==7 &&
                      prime_k && !dual && !share && !reverse && !Measure);
        int start=256;
        for(;start+T<stop;start+=2*T) {
            HeldPanel<Intervention> pair;
            int off=start*16;
            const Vec* ka=reinterpret_cast<const Vec*>(k+off);
            __syncthreads();
            consume<X,T,false,Options&~7,threads,0,Tune,Path,Pickup,false,0,1,Intervention>(
                q,qs,storage,ks+start,v+off,row,lane,start,history,mass,acc,cached,storage,nullptr,
                rk,ka+T*8,n,correction,seed,topbits,range_mask,carried,&pair);
            __syncthreads();
            consume<X,T,false,Options&~7,threads,0,Tune,Path,Pickup,false,0,2,Intervention>(
                q,qs,storage,ks+start+T,v+off+T*16,row,lane,start+T,history,mass,acc,cached,storage,
                nullptr,rk,ka+T*16,n,correction,seed,topbits,range_mask,carried,&pair);
        }
        if(start<stop) {
            __syncthreads();
            const Vec* ka=reinterpret_cast<const Vec*>(k+start*16);
            consume<X,T,false,Options&~7,threads,0,Tune,Path,Pickup>(
                q,qs,storage,ks+start,v+start*16,row,lane,start,history,mass,acc,cached,storage,nullptr,
                rk,ka+T*8,n,correction,seed,topbits,range_mask,carried);
        }
    } else
#endif
    for(int it=0;it<stop-256;it+=T) {
        uint32_t stamp[8];
        if constexpr(Measure) stamp[0]=ticks<Measure>();
        int start=reverse?stop-T-it:256+it;
        Word* slot=storage+(dual?((it/T)&1)*stride:0);
        const int off=start*16;
        auto kd=reinterpret_cast<Vec*>(slot);
        auto vd=reinterpret_cast<Vec*>(slot+(directk?0:words));
        auto ka=reinterpret_cast<const Vec*>(k+off);
        auto va=reinterpret_cast<const Vec*>(v+off*(fp_inner?2:1));
        if constexpr(Sparse) {
            static_assert(!prime_k && !dual && !share && ks_phase==5 && !(Tune&896));
            if ((repaired>>(start/128))&1u) {
                // Uniform at CTA scope. Refresh *all* lookahead operands,
                // including KS, even for two consecutive skipped tiles.
                #pragma unroll
                for(int j=0;j<copies;++j) {
                    int src=tid+j*threads+T*8;
                    rk[j]=ka[src];
                    rv[j]=va[src];
                }
                #pragma unroll
                for(int j=0;j<T/16;++j)
                    __builtin_memcpy(&cached[j],__builtin_assume_aligned(ks+start+T+j*16+group*4,16),16);
                continue;
            }
        }
        if constexpr(cache_scale&&!ks_phase) {
            #pragma unroll
            for(int j=0;j<T/16;++j) __builtin_memcpy(&cached[j],__builtin_assume_aligned(ks+start+j*16+group*4,16),16);
            if constexpr(schedule) __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr(Path&1) {
            static_assert(split&&threads==256&&T==128&&!dual&&!next);
            stripe(reinterpret_cast<const uint32_t*>(ka),reinterpret_cast<uint32_t*>(kd));
        } else if constexpr(Mode==0) {
            #pragma unroll
            for(int i=tid;i<words/2;i+=threads) {
                kd[i]=ka[i];
                vd[i]=va[i];
            }
        } else {
            #pragma unroll
            for(int j=0;j<copies;++j) {
                int i=tid+j*threads;
                if constexpr(!directk&&!prime_k) kd[i]=(dual||next)?rk[j]:ka[i];
                if constexpr(!directv&&!split) vd[i]=(dual||next)?rv[j]:va[i];
            }
        }
        float* sk=nullptr;
        if constexpr(share) {
            sk=reinterpret_cast<float*>(slot+words*(alias_scale?1:2));
            if constexpr(Tune&67108864) {
                if(tid<T/4) reinterpret_cast<F4*>(sk)[tid]=reinterpret_cast<const F4*>(ks+start)[tid];
            } else if(tid<T) sk[tid]=dual?rs:ks[start+tid];
        }
        // With direct K and staged V the only shared bytes belong to V.
        // to_v() already brackets its store with the two required barriers.
        if constexpr(!(directk&&split)&&(!directk||!directv)) __syncthreads();
        if constexpr((dual||next)&&!(Tune&896)) {
            // The extra load is from a valid prefix/guard on the last step.
            const int step=reverse?-T:T;
            #pragma unroll
            for(int j=0;j<copies;++j) {
                int i=tid+j*threads+step*8;
                rk[j]=ka[i];
                rv[j]=va[i];
            }
            if constexpr(share) if(tid<T) rs=ks[start+step+tid];
            if constexpr(schedule) __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr(Measure) stamp[1]=ticks<Measure>();
        consume<X,T,false,Options&~7,threads,Measure,Tune,Path,Pickup,false,Intervention>(q,qs,directk?k+off:slot,share?sk:ks+start,(directv||split)?v+off*(fp_inner?2:1):slot+(directk?0:words),row,lane,start,history,mass,acc,cached,slot,stamp,rk,ka+(next?(reverse?-T*8:T*8):0),n,correction,seed,topbits,range_mask,carried);
        if constexpr(Measure) stamp[6]=ticks<Measure>();
        if constexpr(!dual&&!two_barriers&&!prime_k&&!(directk&&split)&&(!directk||!directv)) __syncthreads();
        if constexpr(Measure) {
            stamp[7]=ticks<Measure>();
            #pragma unroll
            for(int t=0;t<7;++t) durations[t]+=stamp[t+1]-stamp[t];
        }
    }
    if constexpr(SharedGrid<(Intervention>>12)>::integer) {
        // 32768 * 127 * 127 is below 2^30. The only integer-to-float
        // conversion is here, before adding protected floating bands.
        #pragma unroll
        for(int x=0;x<X;++x) {
            #pragma unroll
            for(int j=0;j<32;++j)
                acc[x][j/4][j%4]=float(__float_as_int(acc[x][j/4][j%4]))*SharedGrid<(Intervention>>12)>::step;
        }
    } else if constexpr(!fp_inner&&((Tune>>21)&3)) {
        #pragma unroll
        for(int x=0;x<X;++x) {
            #pragma unroll
            for(int j=0;j<32;++j) acc[x][j/4][j%4]-=correction[x];
        }
    }
    if constexpr(Options&16) {
        #pragma unroll
        for(int x=0;x<X;++x) {
            #pragma unroll
            for(int j=0;j<32;++j)
                acc[x][j/4][j%4]=float(__float_as_int(acc[x][j/4][j%4]))*0x1p-15f;
        }
    }
    if constexpr(BW_MASS_LANES && !(Pickup&(1<<30)) && ((Pickup>>20)&7)) {
        #pragma unroll
        for(int x=0;x<X;++x) {
            const F4 v=carried[x];
            mass[x]=(v.x+v.y)+(v.z+v.w);
        }
    }
    uint32_t start_edge=ticks<Measure>();
    const int limit=history+(first+R)/8;
    // Compact FP16 storage covers the protected prefix and the union of all
    // moving causal suffixes, with no full-length FP16 V materialization.
    constexpr bool agile=(Options&33554432)!=0;
    constexpr int EdgeSize=(Options&134217728)?128:((Options&67108864)?64:32);
    constexpr int EdgeMath=agile?40896-512-4096:0;
    constexpr bool edge_lds=(Options&268435456)!=0;
    // Keep edge FP16 arithmetic intact. Only change how many query
    // fragments must be live together, or share K across the four waves.
    constexpr bool skip_mask=(Pickup&(1<<25))!=0;
    constexpr bool issue_pairs=(Pickup&(1<<26))!=0;
    constexpr int edge_tune=(Tune&1)|(issue_pairs?(2|16|64):0);
    constexpr bool edge_split=(Pickup&(1<<23))!=0;
    constexpr bool edge_share=(Pickup&(1<<24))!=0;
    static_assert(!edge_share || (!edge_lds && EdgeSize==128 && T==128 && threads==256));
    static_assert(!edge_split || X==2);
    const int protected_prefix=warm?0:256;
    const int ordinary=protected_prefix+limit-stop;
    const int extra=Sparse?128*__builtin_popcountll(repaired):0;
    for(int t=0;t<ordinary+extra;t+=EdgeSize) {
        int start=t<protected_prefix?t:stop+t-protected_prefix;
        if constexpr(Sparse) {
            static_assert(EdgeSize==128);
            if(t>=ordinary) {
                start=__builtin_ctzll(repaired)*128;
                repaired&=repaired-1;
            }
        }
        const int pos=fp_inner?start:(t<256?t:256+start-edge0);
        auto ek=k+start*16;
        auto ev=edge+pos*32;
        if constexpr(edge_lds) {
            constexpr int rows=EdgeSize*8;
            auto tmp=reinterpret_cast<Vec*>(storage);
            auto ks0=reinterpret_cast<const Vec*>(ek);
            auto vs0=reinterpret_cast<const Vec*>(ev);
            #pragma unroll
            for(int i=0;i<rows;i+=threads) tmp[i+tid]=ks0[i+tid];
            #pragma unroll
            for(int i=0;i<2*rows;i+=threads) tmp[rows+i+tid]=vs0[i+tid];
            __syncthreads();
            ek=storage;
            ev=storage+EdgeSize*16;
        }
        if constexpr(edge_share) {
            __syncthreads(); // main V or previous K may still be in flight
            auto tmp=reinterpret_cast<Vec*>(storage);
            auto src=reinterpret_cast<const Vec*>(ek);
            #pragma unroll
            for(int i=0;i<EdgeSize*8;i+=threads) tmp[i+tid]=src[i+tid];
            __syncthreads();
            ek=storage;
        }
        if constexpr(edge_split) {
            #pragma unroll
            for(int x=0;x<X;++x) {
                QA part[1][4];
                float den[1]={mass[x]}, out[1][8][4];
                __builtin_memcpy(part,q[x],sizeof(part));
                __builtin_memcpy(out,acc[x],sizeof(out));
                consume<1,EdgeSize,true,EdgeMath,0,0,Tune&1>(
                    part,qs+x,ek,ks+start,ev,row+16*x,lane,start,history,den,out);
                mass[x]=den[0];
                __builtin_memcpy(acc[x],out,sizeof(out));
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            // The earliest query bounds visibility of every row. All
            // waves take the same path. Never speculate on future keys.
            if(skip_mask && start+EdgeSize<=history+first/8+1)
                consume<X,EdgeSize,true,EdgeMath,0,0,edge_tune,0,0,true>(
                    q,qs,ek,ks+start,ev,row,lane,start,history,mass,acc);
            else
                consume<X,EdgeSize,true,EdgeMath,0,0,edge_tune>(
                    q,qs,ek,ks+start,ev,row,lane,start,history,mass,acc);
        }
        if constexpr(edge_lds) __syncthreads();
    }
    if constexpr(Measure) {
        uint32_t end_edge=ticks<Measure>();
        durations[7]=start_edge-start_loop;
        durations[8]=end_edge-start_edge;
        if(lane==0) {
            int idx=((head*gridDim.x+blockIdx.x)*W+wave)*10;
            #pragma unroll
            for(int j=0;j<9;++j) a.cycles[idx+j]=durations[j];
            a.cycles[idx+9]=(stop-256)/T;
        }
    }
    bool bad=topbits[0]>=0x7f800000u;
    uint32_t mask=0;
    #pragma unroll
    for(int x=0;x<X;++x) {
        int r=row+16*x;
        int dst=(r/8*32+head*8+r%8)*128;
        float den=sum_lanes(mass[x]);
        bool invalid=!(den>0x1p-58f && den<0x1p80f);
        if constexpr(masked) {
            // Each 16-row fragment contains two tokens of eight Q heads.
            // The remaining two lane bits select the four column groups.
            bool fail=invalid || topbits[x]>=0x7f800000u || first_unsafe<=history+r/8;
            unsigned long long bits=__ballot(fail);
            mask|=uint32_t(bool(bits&0x00ff00ff00ff00ffULL))<<(2*x);
            mask|=uint32_t(bool(bits&0xff00ff00ff00ff00ULL))<<(2*x+1);
        } else bad|=invalid;
        float inv=__builtin_amdgcn_rcpf(den);
        #pragma unroll
        for(int c=0;c<8;++c) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                int col=c*16+group+j*4;
                int ch=head*128+col;
                float y=warm?acc[x][c][j]*inv:__builtin_fmaf(acc[x][c][j],inv,a.meta[512+ch])*a.meta[ch];
                if(a.bf) {
                    uint32_t bits=__float_as_uint(y);
                    a.out[dst+col]=(bits+0x7fffu+((bits>>16)&1u))>>16;
                }
                else reinterpret_cast<__half*>(a.out)[dst+col]=__half(y);
            }
        }
    }
    #if PV_FAMILY==67
    if(a.cycles && tid==0) atomicSub(a.cycles,1u);
    #endif
    if constexpr(masked) {
        if(lane==0) a.flags[flag]=mask;
    } else {
        bool retry=__any(bad);
        if(lane==0) a.flags[flag]=retry;
    }
}

#if defined(BW_VGPR_CAP)
static_assert(PV_FAMILY == 114, "VGPR probe needs short_live");
template<int W,int X,int T,int Options,int Measure=0,int Tune=0,int Path=0,int Lead=0,int Pickup=0,bool Stripe=false,bool Sparse=false>
__global__ __launch_bounds__(W*64) void block127(Args a) {
    body127<W,X,T,Options,Measure,Tune,Path,Lead,Pickup,Stripe,Sparse>(a);
}
template<int W,int X,int T,int Options,int Measure=0,int Tune=0,int Path=0,int Lead=0,int Pickup=0,bool Stripe=false,bool Sparse=false>
__attribute__((amdgpu_num_vgpr(BW_VGPR_CAP)))
__global__ __launch_bounds__(W*64) void block127c(Args a) {
    body127<W,X,T,Options,Measure,Tune,Path,Lead,Pickup,Stripe,Sparse>(a);
}
#endif
} // namespace


// Named recipe for the independent BW1000 release. Keep the sweep table
// below for reproducing old experiments. A release build emits only these
// specializations.  Those with a different exponent are separate contracts.
namespace bwpv {
namespace transfer {
constexpr int Options =
        7 | 8                         // prefetch increasing K, allow extended FP16 tail
        | (1<<6) | (1<<7) | (1<<8)    // packed fields, early scales, vectorized FMAs
        | (1<<9) | (1<<10)            // biased QK and PV sums
        | (1<<11) | (1<<12) | (2<<14) // explicit C for first MMAC, dependency spacing
        | (1<<18)                     // cache KS
        | (1<<22) | (1<<23) | (1<<24) // prefetch V into registers, reuse the K slab
        | (1<<25) | (1<<27)           // 128-token FP16 edge
        | (1<<29);                    // guarded direct conversion, inner P only
constexpr int Tune =
        (1<<1) | (1<<4) | (2<<5)       // two K fragments, paired MMAC with gap
        | (1<<14) | (2<<16)            // exact KS correction, FP32 pair reduction
        | (2<<21)                      // deferred alternating PV compensation
        | (5<<27);                     // prefetch next scale during PV
constexpr int Path =
        (1<<10) | (6<<11)              // explicit LDS reads, K lookahead
        | (1<<17) | (1<<21)            // conversion selector, token recovery mask
        | (1<<23) | (1<<25)            // hold two K operands, V safety limit
        | (1<<26) | (1<<30);           // read one pair of V columns as 128 bits
static_assert(Options==734306255 && Tune==675430482 && Path==1185035264);
// Early handoff publishes V when the last QK MMAC has consumed K,
// and publishes the next K when the last V LDS reader has retired.
// Both transitions still use a barrier before and after overwriting.
constexpr int Handoff=Path+(1<<15)+(2<<17)+(1<<19);
static_assert(Handoff==1185854464);
template<bool NativeMma=false,bool HardwareExp=false,int Lead=0,
         bool Publish=false, int ScalePhase=5, int Pickup=0, int Measure=0, bool Sparse=false, int ExtraBytes=0, bool FloatPV=false>
inline void launch(Args a,hipStream_t stream) {
    constexpr int opt=NativeMma?Options&~((1<<11)|(1<<12)):Options;
    static_assert(ScalePhase>0 && ScalePhase<=7);
    constexpr int tuned=(Tune&~(7<<27))|(ScalePhase<<27);
    constexpr int tune=NativeMma?tuned&~(1<<4):tuned;
    constexpr int memory=Publish?Handoff:Path;
    constexpr int path=memory|(HardwareExp?(1<<16):0)|(FloatPV?(1<<28):0);
    constexpr int waves=4, fragments=2, positions=128;
    constexpr int rows=waves*fragments*16;
    constexpr int bytes=positions*128+((Pickup&256)?4096:0)+ExtraBytes;
    block127<waves,fragments,positions,opt,Measure,tune,path,Lead,Pickup,false,Sparse>
        <<<dim3(65536/rows,4),64*waves,bytes,stream>>>(a);
    return;
}
#if PV_FAMILY == 0 || PV_FAMILY == 80 || PV_FAMILY == 81 || PV_FAMILY == 82 || PV_FAMILY == 90 || PV_FAMILY == 93 || PV_FAMILY == 108 || PV_FAMILY == 113 || PV_FAMILY == 114 || PV_FAMILY == 125 || PV_FAMILY == 127 || PV_FAMILY == 129 || PV_FAMILY == 130 || PV_FAMILY == 131 || PV_FAMILY == 134 || BW_SELECTIVE_PV || PV_FAMILY == 135 || PV_FAMILY == 138 || PV_FAMILY == 142 || PV_FAMILY == 153
// Keep the prefix cut and softmax arithmetic identical across all schedules.
// V columns and fragments change order only while staged in LDS.
template<int Pickup>
inline void route(Args a,hipStream_t stream) {
    if(a.n==8192) launch<false,false,2048,true,5,Pickup>(a,stream);
    else launch<false,false,0,true,5,Pickup>(a,stream);
    return;
}
#endif
#if PV_FAMILY == 127 || PV_FAMILY == 131 || PV_FAMILY == 134 || BW_SELECTIVE_PV
template<int Variant>
inline void group_scale(Args a,hipStream_t stream) {
    constexpr int pickup=161|(3<<13)|(1<<24)|(1<<30)|(Variant<<17);
    // Step depends on the output channel and the key group. The scalar
    // alternating-bias sum is no longer valid. Subtract it before the FMA.
    constexpr int tune=Tune&~(3<<21);
    constexpr int options=Variant==3?(Options&~512):Options;
    if (a.n==8192) block127<4,2,128,options,0,tune,Handoff,2048,pickup>
        <<<dim3(512,4),256,16384,stream>>>(a);
    else block127<4,2,128,options,0,tune,Handoff,0,pickup>
        <<<dim3(512,4),256,16384,stream>>>(a);
}
#endif
#if PV_FAMILY == 134 || BW_SELECTIVE_PV
// Keep the four physical heads. Partition the launch by KV head, so the
// 1153 loop does not acquire the extra steps or registers of local PV.
template<int Lead,bool Refine,bool Wide=false,int Stream=0>
inline void head_slice(Args a, unsigned mask, hipStream_t stream) {
    unsigned count=0;
    a.head_map=0;
    for(unsigned h=0;h<4;++h) if(mask & (1u<<h)) {
        a.head_map|=h<<(2*count);
        ++count;
    }
    if(!count) return;
    constexpr int base=161|(3<<13)|(1<<24);
    static_assert(!Stream || (Refine && Wide && Stream<=2));
    constexpr int pickup=Refine?(base|(1<<30)|(2<<17)|(Stream==2 ? 7<<20 : 0)):base;
    constexpr int tune=Refine?((Tune&~(3<<21))|(Stream?4<<7:0)):Tune;
    static_assert(!Wide || Refine);
    constexpr int path=Handoff|(Wide?(1<<22):0);
    block127<4,2,128,Options,0,tune,path,Lead,pickup>
        <<<dim3(512,count),256,16384,stream>>>(a);
}
template<int Lead,bool Wide=false>
inline void dispatch_heads(Args a, unsigned mask, hipStream_t stream) {
    head_slice<Lead,false>(a,15^mask,stream);
    head_slice<Lead,true,Wide>(a,mask,stream);
}
#endif
#if PV_FAMILY == 89
template<int Grid,int Peak>
inline void rounded(Args a,hipStream_t stream) {
    constexpr int pickup=161|(Peak<<13)|(Grid<<20);
    if(a.n==8192) launch<false,false,2048,true,5,pickup>(a,stream);
    else launch<false,false,0,true,5,pickup>(a,stream);
    return;
}
#endif
#if PV_FAMILY == 88
template<bool Float, bool TwoPanels, bool Hardware>
inline void aligned(Args a,hipStream_t stream) {
    static_assert(!Float || TwoPanels);
    constexpr int pickup=161|(TwoPanels ? (1<<16):0);
    if (a.n==8192) launch<false,Hardware,2048,true,5,pickup,0,false,0,Float>(a,stream);
    else           launch<false,Hardware,   0,true,5,pickup,0,false,0,Float>(a,stream);
    return;
}
#endif
#if PV_FAMILY == 86 || PV_FAMILY == 125 || PV_FAMILY == 129 || PV_FAMILY == 130 || PV_FAMILY == 131 || PV_FAMILY == 134 || BW_SELECTIVE_PV
// A spill-aware control. Defer prefetch of the next K until the first
// V column has been consumed. The second half of V is never read as K.
template<bool FP, bool Halves, int Phase, bool Hardware=false, bool ShareEdge=false, int ExtraWork=0, int Carry=0>
inline void panel(Args a,hipStream_t stream) {
    constexpr int pickup=161|(Halves?(1<<16):0)|(ShareEdge?(1<<24):0)|(ShareEdge&&!FP?(3<<13):0)|(ExtraWork<<17)|(Carry<<20);
    constexpr int path=Handoff|(FP?(1<<28):0)|(Hardware?(1<<16):0);
    constexpr int tune=(Tune & ~(7<<27))|(7<<27)|(Phase<<7);
    constexpr int bytes=(FP && !Halves)?32768:16384;
    if (a.n==8192) block127<4,2,128,Options,0,tune,path,2048,pickup>
        <<<dim3(512,4),256,bytes,stream>>>(a);
    else block127<4,2,128,Options,0,tune,path,0,pickup>
        <<<dim3(512,4),256,bytes,stream>>>(a);
    return;
}
#endif
#if PV_FAMILY == 85
template<int Plan>
inline void reduction(Args a,hipStream_t stream) {
    constexpr int pickup=161|(Plan<<13);
    if(a.n==8192) launch<false,false,2048,true,5,pickup>(a,stream);
    else launch<false,false,0,true,5,pickup>(a,stream);
    return;
}
#endif
#if PV_FAMILY == 84
// T=128 fixed. The FP16 arm consumes eight fragments per column vs four
// for INT8. Double the V slab (not K), load up to half a column at a time,
// and allocate equal LDS for the capacity controls. 161 = 1 then 4 reads.
template<bool Hw, bool FP, int Extra, int Pickup=161>
inline void matched(Args a, hipStream_t stream) {
    static_assert(!FP || Extra>=16384);
    if (a.n==8192) launch<false,Hw,2048,true,5,Pickup,0,false,Extra,FP>(a,stream);
    else           launch<false,Hw,   0,true,5,Pickup,0,false,Extra,FP>(a,stream);
    return;
}
#endif
// Same 32-row wave. An 8-wave CTA covers 32 tokens (vs 16) and
// moves half as many K and V vectors per thread. If residency is already
// one CTA, using two disjoint LDS slabs may have no occupancy cost.
template<int Waves,int Traversal,int Pickup=0,int KPhase=5>
inline void reuse(Args a,hipStream_t stream) {
    static_assert(Waves==4 || Waves==8);
    constexpr int n=64*Waves;
    constexpr int allocate=Traversal&(1<<14)?32768:16384;
    constexpr int schedule=(Tune&~(7<<27))|(KPhase<<27);
    block127<Waves,2,128,Options,0,schedule,Traversal,0,Pickup>
        <<<dim3(65536/(Waves*32),4),n,allocate,stream>>>(a);
    return;
}
// One symbol per regime. Width controls how many CTAs process the same KV head consecutively.
template<int Lead>
inline void stripe(Args a,hipStream_t stream,int id) {
    const unsigned halves=id>=10?2:1;
    const unsigned width=id>=10?(1u<<(id-10)):(1u<<id);
    constexpr int memory=Lead?Path:Handoff;
    constexpr int slots=Lead?0:100;
    block127<4,2,128,Options,0,Tune,memory,Lead,slots,true>
        <<<dim3(width,4*halves,512/(width*halves)),256,16384,stream>>>(a);
    return;
}
// After A113, the phase boundary, not the loop-carried KS bank,
// dominates VGPR liveness. Separate late next-K fetch, current K
// window, and one vs two simultaneously resident edge fragments.
template<int Mask>
inline void short_live(Args a,hipStream_t stream) {
    constexpr int pick=161|(3<<13)|(1<<27)|((Mask&1)?1<<29:0)|
                       ((Mask&8)?1<<23:1<<24);
    constexpr int schedule=(Tune&~((7<<27)|((Mask&2)?6:0)))|
                       ((Mask&16?3:5)<<27)|(4<<7);
    constexpr int path=(Mask&4)?(Handoff&~(7<<11)):Handoff;
#ifdef BW_VGPR_CAP
#define block127 block127c
#endif
    if(a.n==8192)
        block127<4,2,128,Options,0,schedule,path,2048,pick><<<dim3(512,4),256,16384,stream>>>(a);
    else
        block127<4,2,128,Options,0,schedule,path,0,pick><<<dim3(512,4),256,16384,stream>>>(a);
#ifdef BW_VGPR_CAP
#undef block127
#endif
    return;
}
// Delay next K until current QK accumulators have been consumed. In the
// deferred P path two live FP32 rows compete with sixteen K registers.
// Same leading window, operands, address mapping and dynamic LDS as route.
template<int Pack,int Phase,bool LoadBias=false>
inline void stream_lookahead(Args a,hipStream_t stream) {
    static_assert(Pack>=4 && Pack<=7 && Phase>=3 && Phase<=5);
    constexpr int pick=161|(3<<13)|(1<<24)|(3<<17)|(Pack<<20);
    static_assert(!LoadBias || (PV_FAMILY==223 && (Tune&49152)==16384));
    constexpr int schedule=Tune|(Phase<<7)|(LoadBias?32768:0);
    if(a.n==8192)
        block127<4,2,128,Options,0,schedule,Handoff,2048,pick><<<dim3(512,4),256,16384,stream>>>(a);
    else
        block127<4,2,128,Options,0,schedule,Handoff,0,pick><<<dim3(512,4),256,16384,stream>>>(a);
}
#if PV_FAMILY==195 && defined(BW_FULL_RANGE_TUNE)
// A288. Carry four FP32 denominator lanes and retire P on first use.
// Phase 0 follows the 1153 prefetch. Phase 4 is the 1246 K schedule.
template<int Pack,int Phase>
inline void unbounded_schedule(Args a,hipStream_t stream) {
    static_assert((Pack==0 || Pack==4 || Pack==7) && (Phase==0 || Phase==4));
    constexpr int pick=161|(3<<13)|(1<<24)|(Pack<<20);
    constexpr int schedule=Tune|(Phase<<7);
    if(a.n==8192)
        block127<4,2,128,Options,0,schedule,Handoff,2048,pick><<<dim3(512,4),256,16384,stream>>>(a);
    else
        block127<4,2,128,Options,0,schedule,Handoff,0,pick><<<dim3(512,4),256,16384,stream>>>(a);
}
#endif
#if PV_FAMILY==195 && defined(BW_REVISIT_STRIPES)
// A283. One compiled kernel, same arithmetic and barriers as 1246. The
// grid controls how many long-running query CTAs precede another KV head.
// With two strips per head, visit the short half in the opposite order.
inline void ordered_rows(Args a, int width, bool mirror, hipStream_t stream) {
    const dim3 grid(width,mirror?8:4,(mirror?256:512)/width);
    constexpr int pick=161|(3<<13)|(1<<24)|(3<<17)|(7<<20);
    constexpr int schedule=Tune|(4<<7);
    if(a.n==8192)
        block127<4,2,128,Options,0,schedule,Handoff,2048,pick,true><<<grid,256,16384,stream>>>(a);
    else
        block127<4,2,128,Options,0,schedule,Handoff,0,pick,true><<<grid,256,16384,stream>>>(a);
}
#endif
#if PV_FAMILY==195 && defined(BW_CENTERED_WIDE)
template<bool Wide>
inline void centered_heads(Args a, unsigned mask, hipStream_t stream) {
    unsigned count=0;
    a.head_map=0;
    for(unsigned h=0;h<4;++h) if(mask & (1u<<h)) {
        a.head_map|=h<<(2*count);
        ++count;
    }
    if(!count) return;
    // Same staged V range and orientation, same delayed floating bias.
    // For P255, the integer seed is in a separate plane in the staged V.
    constexpr int pick=161|(3<<13)|(1<<24)|(3<<17)|(7<<20);
    constexpr int path=Handoff|(Wide?(1<<22):0);
    constexpr int schedule=Tune|(4<<7);
    if(a.n==8192)
        block127<4,2,128,Options,0,schedule,path,2048,pick><<<dim3(512,count),256,16384,stream>>>(a);
    else
        block127<4,2,128,Options,0,schedule,path,0,pick><<<dim3(512,count),256,16384,stream>>>(a);
}
#endif
#if PV_FAMILY == 208 || PV_FAMILY == 223
template<int Stage>
inline void retire_later(Args a,hipStream_t stream) {
    constexpr int pick=161|(3<<13)|(1<<24)|(3<<17)|(7<<20);
    constexpr int schedule=Tune|(4<<7);
    if(a.n==8192)
        block127<4,2,128,Options,0,schedule,Handoff,2048,pick,false,false,(Stage<<5)>
            <<<dim3(512,4),256,16384,stream>>>(a);
    else
        block127<4,2,128,Options,0,schedule,Handoff,0,pick,false,false,(Stage<<5)>
            <<<dim3(512,4),256,16384,stream>>>(a);
}
#endif
#if PV_FAMILY == 237
template<int Format>
inline void paired_peak(Args a,hipStream_t stream) {
    constexpr int pick=161|(3<<13)|(1<<24)|(3<<17)|(7<<20);
#if defined(BW_PAIR_STREAM_KS)
    // 32 fewer loop-carried KS registers. The issued KS loads are
    // unchanged in count. Only their lead distance changes.
    constexpr int settings=Options&~((1<<18)|(1<<7));
    constexpr int schedule=(Tune&~(7<<27))|(4<<7);
#else
    constexpr int settings=Options;
    constexpr int schedule=Tune|(4<<7);
#endif
    constexpr int bytes=Format==3?65536:32768;
    block127<4,2,128,settings,0,schedule,Handoff,0,pick,false,false,Format>
        <<<dim3(512,4),256,bytes,stream>>>(a);
}
#endif
#if PV_FAMILY == 206 || PV_FAMILY == 232
template<int Stress>
inline void intervention(Args a,hipStream_t stream) {
    // Only the 32K tail. Keep the exact 1246 main path and all fallbacks.
    constexpr int pick=161|(3<<13)|(1<<24)|(3<<17)|(7<<20);
    constexpr int schedule=Tune|(4<<7);
    block127<4,2,128,Options,0,schedule,Handoff,0,pick,false,false,Stress>
        <<<dim3(512,4),256,16384,stream>>>(a);
}
#endif
// Isolate live K and K-scale ranges from the math and dynamic LDS
// budget. Always pair the K producer with the last V consumer barrier.
template<int Source,int KPhase,int KLook>
inline void pressure(Args a,hipStream_t stream) {
    static_assert(Source>=0 && Source<=2 && KPhase<7 && KLook<=4);
    constexpr int opt=Source==0?Options:Source==1?Options&~(1<<18):Options&~((1<<18)|(1<<7));
    constexpr int tune=(Source==0?Tune:Tune&~(7<<27))|(KPhase<<7);
    constexpr int look=(KLook==0?6:KLook==1?1:KLook==2?0:KLook==3?2:3);
    constexpr int path=(Handoff&~(7<<11))|(look<<11);
    block127<4,2,128,opt,0,tune,path><<<dim3(512,4),256,16384,stream>>>(a);
}
} // namespace transfer
} // namespace bwpv

#if PV_FAMILY==67
// Sweep the hardware allocation alone. This specialization does not read
// or write the padding. The dynamic shared allocation passed at launch is
// the only independent variable. All launches execute the same symbol.
namespace bwpv {
using namespace transfer;
constexpr int allocations[]={16384,16640,18432,20480,21504,21760,22528,24576,28672,32768,33024,36864,40960,49152};
}
extern "C" int bw_capacity(int index,int* info) {
    using namespace bwpv::transfer;
    if(index<0||index>=int(sizeof(bwpv::allocations)/sizeof(int))) return hipErrorInvalidValue;
    int bytes=bwpv::allocations[index];
    int active=0;
    int rc=hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,bwpv::block127<4,2,128,Options,0,Tune,Path>,256,bytes);
    info[0]=bytes;info[1]=active;
    return rc;
}
#endif

extern "C" int bw_pv(const int* geom,const int8_t* q,const float* qs,
                     const bwpv::Word* k,const float* ks,const bwpv::Word* v,
                     const bwpv::Word* edge,const float* meta,uint16_t* out,uint8_t* flags,
                     int n,int tail,int bf,float scale,hipStream_t stream,int variant,uint32_t* cycles) {
    if(n<8192||n>32768||n%8192||tail<128||tail>2048||tail%128) return hipErrorInvalidValue;
    if(n==8192 && (((variant<932 || variant>935) && (variant<1002 || variant>1017) && (variant<1044 || variant>1072) && (variant<1091 || variant>1249) && (variant<1300 || variant>1307) && (variant<1310 || variant>1318)) || tail!=256)) return hipErrorInvalidValue;
    if(variant>=996 && variant<=1001 && !cycles)return hipErrorInvalidValue;
    if((variant==559||variant==560||variant==685||variant==686||variant==786||variant==787)&&!cycles)
        return hipErrorInvalidValue;
    bwpv::Args a{geom,q,qs,k,ks,v,edge,meta,out,flags,n,tail,bf,scale,cycles};
    #if PV_FAMILY == 85
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: reduction<0>(a,stream); break;
        case 1130: reduction<1>(a,stream); break;
        case 1131: reduction<2>(a,stream); break;
        case 1132: reduction<3>(a,stream); break;
        case 1133: reduction<4>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 87
    // Diagnostic perturbations require the 1119 fixture. No production
    // selector accepts the 91xx entry points. Reuse all 1119 operands.
    using namespace bwpv::transfer;
    if (n!=32768 || tail!=256) return hipErrorInvalidValue;
    #define DIAG(ID,OPTS,TUN,PATHBITS,TAP,MODE) case ID: \
        bwpv::block127<4,2,128,OPTS,TAP,TUN,Handoff|(PATHBITS),0,161|((MODE)<<17)> \
        <<<dim3(512,4),256,16384,stream>>>(a);break
    if ((variant==9111 || variant==9112) && !cycles) return hipErrorInvalidValue;
    switch(variant) {
        DIAG(1119,Options,Tune,0,0,0);
        DIAG(9101,Options,Tune,16,0,0);
        DIAG(9102,Options,Tune,32,0,0);
        DIAG(9103,Options,Tune,64,0,0);
        DIAG(9104,Options,Tune,0,0,1);
        DIAG(9105,Options,Tune,0,0,2);
        DIAG(9106,(Options|16)&~512,Tune&~(3<<21),0,0,0);
        DIAG(9107,Options,Tune,512,0,0);
        DIAG(9108,Options,Tune,0,0,3);
        DIAG(9109,Options,Tune,16,0,2);
        DIAG(9110,Options,Tune,256,0,0);
        DIAG(9111,Options,Tune,0,1,0);
        DIAG(9112,Options,Tune,0,2,0);
        default:return hipErrorInvalidValue;
    }
    #undef DIAG
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 86
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119:
            if(n==8192) launch<false,false,2048,true,5,161>(a,stream);
            else launch<false,false,0,true,5,161>(a,stream);
            break;
        case 1134: panel<false,false,5>(a,stream); break;
        case 1135: panel<true, false,5>(a,stream); break;
        case 1136: panel<true, true, 5>(a,stream); break;
        case 1137: panel<true, true, 5,true>(a,stream); break;
        case 1138: panel<false,false,5,true>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 88
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: aligned<false,false,false>(a,stream); break;
        case 1125: aligned<false,false,true>(a,stream); break;
        case 1139: aligned<true,true,false>(a,stream); break;
        case 1140: aligned<true,true,true>(a,stream); break;
        case 1141: aligned<false,true,false>(a,stream); break;
        case 1142: aligned<false,true,true>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 89
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: rounded<0,0>(a,stream); break;
        case 1132: rounded<0,3>(a,stream); break;
        case 1143: rounded<1,0>(a,stream); break;
        case 1144: rounded<2,0>(a,stream); break;
        case 1145: rounded<3,0>(a,stream); break;
        case 1146: rounded<4,0>(a,stream); break;
        case 1147: rounded<2,3>(a,stream); break;
        case 1148: rounded<5,0>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 90
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1132: route<161|(3<<13)>(a,stream); break;
        case 1149: route<161|(1<<23)>(a,stream); break;
        case 1150: route<161|(2<<23)>(a,stream); break;
        case 1151: route<161|(3<<23)>(a,stream); break;
        case 1152: route<161|(3<<13)|(1<<23)>(a,stream); break;
        case 1153: route<161|(3<<13)|(2<<23)>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 93
    using namespace bwpv::transfer;
    constexpr int base=161|(3<<13)|(1<<24);
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<base>(a,stream); break;
        case 1154: route<base|(1<<25)>(a,stream); break;
        case 1155: route<base|(1<<26)>(a,stream); break;
        case 1156: route<base|(3<<25)>(a,stream); break;
        case 1157: route<base|(2<<20)>(a,stream); break;
        case 1158: route<base|(2<<20)|(1<<25)>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 108
    using namespace bwpv::transfer;
    constexpr int base=161|(1<<24);
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<base|(3<<13)>(a,stream); break;
        case 1157: route<base|(3<<13)|(2<<20)>(a,stream); break;
        case 1159: route<base|(5<<13)>(a,stream); break;
        case 1160: route<base|(6<<13)>(a,stream); break;
        case 1161: route<base|(7<<13)>(a,stream); break;
        case 1162: route<base|(6<<13)|(2<<20)>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 113
    using namespace bwpv::transfer;
    constexpr int common=161|(1<<24)|(3<<13);
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<common>(a,stream); break;
        case 1163: route<common|(1<<27)>(a,stream); break;
        case 1164: route<common|(2<<27)>(a,stream); break;
        case 1165: route<common|(1<<29)>(a,stream); break;
        case 1166: route<common|(1<<29)|(1<<27)>(a,stream); break;
        case 1167: route<common|(1<<29)|(2<<27)>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 114
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<161|(3<<13)|(1<<24)>(a,stream); break;
        case 1168: short_live<0>(a,stream); break;
        case 1169: short_live<1>(a,stream); break;
        case 1170: short_live<3>(a,stream); break;
        case 1171: short_live<7>(a,stream); break;
        case 1172: short_live<15>(a,stream); break;
        case 1173: short_live<23>(a,stream); break;
        case 1174: short_live<6>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 125
    using namespace bwpv::transfer;
    // Controls share the final K handoff and all causal intervals. Match
    // the two-panel visibility protocol before removing the second barrier
    // pair and advancing the K load. FP16 skips P packing and its peak.
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<161|(3<<13)|(1<<24)>(a,stream); break;
        case 1175: panel<true, true, 5,false,true>(a,stream); break;
        case 1176: panel<false,true, 5,false,true>(a,stream); break;
        case 1177: panel<false,false,5,false,true>(a,stream); break;
        case 1178: panel<true, true, 5,true,true>(a,stream); break;
        case 1179: panel<false,true, 5,true,true>(a,stream); break;
        case 1180:
            if(n==8192) launch<false,true,2048,true,5,161|(3<<13)|(1<<24)>(a,stream);
            else launch<false,true,0,true,5,161|(3<<13)|(1<<24)>(a,stream);
            break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 127
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<161|(3<<13)|(1<<24)>(a,stream); break;
        case 1181: case 1182: case 1183: group_scale<1>(a,stream); break;
        case 1184: group_scale<2>(a,stream); break;
        case 1185: group_scale<3>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 153
    using namespace bwpv::transfer;
    constexpr int a153=161|(3<<13)|(1<<24);
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<a153>(a,stream); break;
        case 1209: route<a153|(4<<17)>(a,stream); break;
        case 1210: route<a153|(5<<17)>(a,stream); break;
        case 1211: route<a153|(6<<17)>(a,stream); break;
        case 1212: route<a153|(7<<17)>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 135 || PV_FAMILY == 138 || PV_FAMILY == 142
    using namespace bwpv::transfer;
    constexpr int base=161|(3<<13)|(1<<24);
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<base>(a,stream); break;
        case 1206: route<base|(1<<17)>(a,stream); break;
        case 1207: route<base|(2<<17)>(a,stream); break;
        case 1208: route<base|(3<<17)>(a,stream); break;
        #if PV_FAMILY == 142
        case 1209: route<base|(4<<17)>(a,stream); break;
        #endif
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 134 || BW_SELECTIVE_PV
    #if BW_LOCAL_WIDE
    #if PV_FAMILY==195 && defined(BW_CENTERED_WIDE)
    if(variant>=1305 && variant<=1307) {
        using namespace bwpv::transfer;
        const unsigned mask=variant==1305 ? 15u : variant==1306 ? 2u : 4u;
        centered_heads<false>(a,15^mask,stream);
        centered_heads<true>(a,mask,stream);
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY==195 && defined(BW_WIDE_STREAM)
    if(variant>=1300 && variant<=1304) {
        // All four head groups stay present. On partial tests one group
        // uses the P255 seed and the other three reproduce P127/1153.
        using namespace bwpv::transfer;
        const unsigned mask=variant==1300 || variant==1303 ? 2u : variant==1304 ? 4u : 15u;
        if(n==8192) {
            head_slice<2048,false>(a,15^mask,stream);
            if(variant==1300) head_slice<2048,true,true>(a,mask,stream);
            else if(variant==1301) head_slice<2048,true,true,1>(a,mask,stream);
            else head_slice<2048,true,true,2>(a,mask,stream);
        } else {
            head_slice<0,false>(a,15^mask,stream);
            if(variant==1300) head_slice<0,true,true>(a,mask,stream);
            else if(variant==1301) head_slice<0,true,true,1>(a,mask,stream);
            else head_slice<0,true,true,2>(a,mask,stream);
        }
        return hipGetLastError();
    }
    #endif
    if(variant>=1213 && variant<=1215) {
        using namespace bwpv::transfer;
        const unsigned mask=variant==1213?4u:variant==1214?6u:15u;
        if(n==8192) dispatch_heads<2048,true>(a,mask,stream);
        else dispatch_heads<0,true>(a,mask,stream);
        return hipGetLastError();
    }
    #endif
    if(variant>=1201 && variant<=1205) {
        using namespace bwpv::transfer;
        const unsigned mask=variant==1205?6u:1u<<(variant-1201);
        if(n==8192) dispatch_heads<2048>(a,mask,stream);
        else dispatch_heads<0>(a,mask,stream);
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 131 || PV_FAMILY == 134 || BW_SELECTIVE_PV
    // Same artifact for the frozen schedule, its integer successor, the
    // two-panel float comparison and the local value correction.
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: route<161|(3<<13)|(1<<24)>(a,stream); break;
        case 1175: panel<true, true, 5,false,true>(a,stream); break;
        case 1181: case 1182: group_scale<1>(a,stream); break;
        case 1184: group_scale<2>(a,stream); break;
        #if BW_SELECTIVE_PV
        case 1176: panel<false,true,5,false,true>(a,stream); break;
        #if BW_LOCAL_WIDE
        // These two policies change the producer's clip-energy threshold only.
        #if BW_RANGE_MASK
        #if PV_FAMILY == 194
        case 1232: panel<true, true,5,false,true,4,4>(a,stream); break;
        case 1233: panel<false,true,5,false,true,4,4>(a,stream); break;
        case 1239: panel<false,true,5,false,true,4,1>(a,stream); break; // same address
        case 1240: panel<false,true,5,false,true,4,2>(a,stream); break; // separate mirror
        case 1241: panel<false,true,5,false,true,4,3>(a,stream); break; // + LDS
        case 1242: panel<false,true,5,false,true,4,5>(a,stream); break; // extra MMAC
        case 1243: panel<false,true,5,false,true,4,6>(a,stream); break; // mirror + MMAC
        case 1244: panel<false,true,5,false,true,4,7>(a,stream); break; // + LDS
        #endif
        #if PV_FAMILY == 189 || PV_FAMILY == 195
        // D189. Cross the exact same bounded interior exp and FP32
        // accumulation order with FP16 and integer PV. Each version
        // uses a shared 16 KiB slab in two halves. FP16 V needs twice
        // as many fragment loads, even though the LDS budget matches.
        case 1230: panel<true, true,5,false,true,4>(a,stream); break;
        case 1231: panel<false,true,5,false,true,4>(a,stream); break;
        case 1232: panel<true, true,5,false,true,4,4>(a,stream); break;
        case 1233: panel<false,true,5,false,true,4,4>(a,stream); break;
        // Factor out selective V range and the late K/panel schedule.
        case 1234: panel<false,true,5,false,true,3,4>(a,stream); break;
        case 1235: route<161|(3<<13)|(1<<24)|(4<<17)|(4<<20)>(a,stream); break;
        #endif
        #if PV_FAMILY == 223
        case 1246: stream_lookahead<7,4>(a,stream); break;
        case 1270: retire_later<16>(a,stream); break;
        case 1271: retire_later<32>(a,stream); break;
        case 1272: stream_lookahead<7,4>(a,stream); break; // producer only
        case 1273: stream_lookahead<7,4,true>(a,stream); break;
        #endif
        #if PV_FAMILY == 208
        case 1246: stream_lookahead<7,4>(a,stream); break;
        case 1260: retire_later<1>(a,stream); break;
        case 1261: retire_later<2>(a,stream); break;
        case 1262: retire_later<3>(a,stream); break;
        case 1263: retire_later<4>(a,stream); break;
        case 1264: retire_later<5>(a,stream); break;
        case 1266: retire_later<6>(a,stream); break;
        case 1267: retire_later<7>(a,stream); break;
        case 1268: retire_later<8>(a,stream); break;
        case 1269: retire_later<9>(a,stream); break;
        #endif
        #if PV_FAMILY == 237
        case 1246: stream_lookahead<7,4>(a,stream); break;
        case 1290: if(n!=32768) return hipErrorInvalidValue; paired_peak<1>(a,stream); break;
        case 1291: if(n!=32768) return hipErrorInvalidValue; paired_peak<2>(a,stream); break;
        case 1292: if(n!=32768) return hipErrorInvalidValue; paired_peak<3>(a,stream); break;
        #endif
        #if PV_FAMILY == 232
        case 1246: stream_lookahead<7,4>(a,stream); break;
        case 1280: if(n!=32768) return hipErrorInvalidValue; intervention<(1<<12)>(a,stream); break;
        case 1281: if(n!=32768) return hipErrorInvalidValue; intervention<(2<<12)>(a,stream); break;
        case 1282: if(n!=32768) return hipErrorInvalidValue; intervention<(3<<12)>(a,stream); break;
        case 1283: if(n!=32768) return hipErrorInvalidValue; intervention<(4<<12)>(a,stream); break;
        case 1284: if(n!=32768) return hipErrorInvalidValue; intervention<(5<<12)>(a,stream); break;
        case 1285: if(n!=32768) return hipErrorInvalidValue; intervention<(6<<12)>(a,stream); break;
        case 1286: if(n!=32768) return hipErrorInvalidValue; intervention<(7<<12)>(a,stream); break;
        case 1287: if(n!=32768) return hipErrorInvalidValue; intervention<(8<<12)>(a,stream); break;
        #endif
        #if PV_FAMILY == 206
        case 1246: stream_lookahead<7,4>(a,stream); break;
        #if defined(BW_SAME_BYTES)
        case 1320: if(n!=32768) return hipErrorInvalidValue; intervention<(1<<9)>(a,stream); break;
        case 1321: if(n!=32768) return hipErrorInvalidValue; intervention<(2<<9)>(a,stream); break;
        case 1322: if(n!=32768) return hipErrorInvalidValue; intervention<(3<<9)>(a,stream); break;
        #endif
        case 1250: if(n!=32768) return hipErrorInvalidValue; intervention<1>(a,stream); break;
        case 1251: if(n!=32768) return hipErrorInvalidValue; intervention<2>(a,stream); break;
        case 1252: if(n!=32768) return hipErrorInvalidValue; intervention<3>(a,stream); break;
        case 1253: if(n!=32768) return hipErrorInvalidValue; intervention<4>(a,stream); break;
        case 1254: if(n!=32768) return hipErrorInvalidValue; intervention<7>(a,stream); break;
        case 1255: if(n!=32768) return hipErrorInvalidValue; intervention<8>(a,stream); break;
        case 1256: if(n!=32768) return hipErrorInvalidValue; intervention<16>(a,stream); break;
        case 1257: if(n!=32768) return hipErrorInvalidValue; intervention<24>(a,stream); break;
        case 1258: if(n!=32768) return hipErrorInvalidValue; intervention<31>(a,stream); break;
        #endif
        #if PV_FAMILY == 195
        #if defined(BW_REVISIT_STRIPES)
        case 1310: ordered_rows(a,512,false,stream); break;
        case 1311: ordered_rows(a,128,false,stream); break;
        case 1312: ordered_rows(a,32,false,stream); break;
        case 1313: ordered_rows(a,128,true,stream); break;
        case 1314: ordered_rows(a,32,true,stream); break;
        #endif
        #if defined(BW_FULL_RANGE_TUNE)
        case 1315: unbounded_schedule<0,4>(a,stream); break;
        case 1316: unbounded_schedule<4,4>(a,stream); break;
        case 1317: unbounded_schedule<7,4>(a,stream); break;
        case 1318: unbounded_schedule<7,0>(a,stream); break;
        #endif
        case 1245: stream_lookahead<4,4>(a,stream); break;
        case 1246: stream_lookahead<7,4>(a,stream); break;
        case 1247: stream_lookahead<7,3>(a,stream); break;
        case 1248: stream_lookahead<7,5>(a,stream); break;
        case 1249: stream_lookahead<6,4>(a,stream); break;
        #endif
        #if PV_FAMILY == 191 || PV_FAMILY == 195
        case 1236: route<161|(3<<13)|(1<<24)|(3<<17)|(5<<20)>(a,stream); break;
        case 1237: route<161|(3<<13)|(1<<24)|(3<<17)|(6<<20)>(a,stream); break;
        case 1238: route<161|(3<<13)|(1<<24)|(3<<17)|(7<<20)>(a,stream); break;
        #endif
        #if BW_MASS_LANES
        case 1226: route<161|(3<<13)|(1<<24)|(3<<17)|(1<<20)>(a,stream); break;
        case 1227: route<161|(3<<13)|(1<<24)|(3<<17)|(2<<20)>(a,stream); break;
        case 1228: route<161|(3<<13)|(1<<24)|(3<<17)|(3<<20)>(a,stream); break;
        case 1229: route<161|(3<<13)|(1<<24)|(3<<17)|(4<<20)>(a,stream); break;
        #endif
        case 1221: route<161|(3<<13)|(1<<24)|(2<<17)>(a,stream); break;
        case 1222: case 1223: case 1224: case 1225:
            route<161|(3<<13)|(1<<24)|(3<<17)>(a,stream); break;
        #endif
        #if BW_SUFFIX_GAIN
        case 1218: route<161|(3<<13)|(1<<24)|(5<<17)>(a,stream); break;
        case 1219: route<161|(3<<13)|(1<<24)|(6<<17)>(a,stream); break;
        case 1220: route<161|(3<<13)|(1<<24)|(7<<17)>(a,stream); break;
        #endif
        case 1216: case 1217:
        #endif
        case 1209: route<161|(3<<13)|(1<<24)|(4<<17)>(a,stream); break;
        #endif
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 129
    using namespace bwpv::transfer;
    constexpr int fast=161|(3<<13)|(1<<24);
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: case 1194: route<fast>(a,stream); break;
        case 1175: panel<true, true, 5,false,true>(a,stream); break;
        case 1176: panel<false,true, 5,false,true>(a,stream); break;
        case 1186: panel<false,true, 5,false,true,1>(a,stream); break;
        case 1187: panel<false,true, 5,false,true,2>(a,stream); break;
        case 1188: panel<false,true, 5,false,true,4>(a,stream); break;
        case 1189: panel<false,true, 5,false,true,6>(a,stream); break;
        case 1190: route<fast|(1<<17)>(a,stream); break;
        case 1191: route<fast|(2<<17)>(a,stream); break;
        case 1192: route<fast|(4<<17)>(a,stream); break;
        case 1193: route<fast|(6<<17)>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 130
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: route<161>(a,stream); break;
        case 1153: case 1194: route<161|(3<<13)|(1<<24)>(a,stream); break;
        case 1175: panel<true, true, 5,false,true>(a,stream); break;
        case 1176: panel<false,true, 5,false,true>(a,stream); break;
        case 1177: panel<false,false,5,false,true>(a,stream); break;
        case 1186: panel<false,true, 5,false,true,1>(a,stream); break;
        case 1187: panel<false,true, 5,false,true,2>(a,stream); break;
        case 1188: panel<false,true, 5,false,true,4>(a,stream); break;
        case 1189: panel<false,true, 5,false,true,6>(a,stream); break;
        case 1195: panel<false,true, 5,false,true,3>(a,stream); break;
        case 1196: panel<false,true, 5,false,true,7>(a,stream); break;
        case 1197: panel<false,false,5,false,true,1>(a,stream); break;
        case 1198: panel<false,false,5,false,true,2>(a,stream); break;
        case 1199: panel<false,false,5,false,true,4>(a,stream); break;
        case 1200: panel<false,false,5,false,true,6>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    #if PV_FAMILY == 84
    using namespace bwpv::transfer;
    switch(variant) {
        case 1119: matched<false,false,0>(a,stream); break;
        case 1125: matched<true, false,0>(a,stream); break;
        case 1126: matched<false,true,16384>(a,stream); break;
        case 1127: matched<false,false,16384>(a,stream); break;
        case 1128: matched<true, true,16384>(a,stream); break;
        case 1129: matched<true, false,16384>(a,stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
    #endif
    // Controlled ablation. Same register pickup, LDS allocation, early
    // handoff and FP16 guard as family 82. Only change exp on inner keys.
    #if PV_FAMILY == 0 || PV_FAMILY == 83
    if (variant==1125 || (PV_FAMILY==83 && variant==1119)) {
        using namespace bwpv::transfer;
        if (n==8192) {
            if (variant==1125) launch<false,true,2048,true,5,161>(a,stream);
            else              launch<false,false,2048,true,5,161>(a,stream);
        } else {
            if (variant==1125) launch<false,true,0,true,5,161>(a,stream);
            else              launch<false,false,0,true,5,161>(a,stream);
        }
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 82
    if ((PV_FAMILY==82 && (variant==1099 || variant==1111)) || (variant>=1117 && variant<=1124)) {
        bwpv::transfer::route<161>(a,stream);
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 81
    // Same command stream as 1099. Only the late-chunk threshold in
    // pv_stage.py changes which suffix of a KV head uses the FP16 path.
    if ((PV_FAMILY==81 && variant==1099) || (variant>=1111 && variant<=1116)) {
        bwpv::transfer::route<161>(a,stream);
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 80
    if(variant>=1094 && variant<=1110) {
        using namespace bwpv::transfer;
        switch(variant) {
            case 1094: route<228>(a,stream); break;
            case 1095: route<100>(a,stream); break;
            case 1096: route<225>(a,stream); break;
            case 1097: route<226>(a,stream); break;
            case 1098: route<227>(a,stream); break;
            case 1099: route<161>(a,stream); break;
            case 1100: route<162>(a,stream); break;
            case 1101: route<163>(a,stream); break;
            case 1102: route<164>(a,stream); break;
            case 1103: route<193>(a,stream); break;
            case 1104: route<194>(a,stream); break;
            case 1105: route<195>(a,stream); break;
            case 1106: route<196>(a,stream); break;
            case 1107: route<417>(a,stream); break;
            case 1108: route<929>(a,stream); break;
            case 1109: route<129>(a,stream); break;
            case 1110: route<132>(a,stream); break;
        }
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 79
    // Orthogonal diagnostics. Keep 1017's protections, staging, operand order
    // and grid. +16 KiB is reserved but never touched, using the same kernel
    // symbol as the corresponding 16 KiB launch. Hardware exp2 is evaluated
    // with the same QK scaling as the FP32 linear approximation.
    if(variant>=1091 && variant<=1093) {
        using namespace bwpv::transfer;
        if(n==8192) {
            if(variant==1091) launch<false,true,2048>(a,stream);
            if(variant==1092) launch<false,false,2048,false,5,0,0,false,16384>(a,stream);
            if(variant==1093) launch<false,true,2048,false,5,0,0,false,16384>(a,stream);
        } else {
            if(variant==1091) launch<false,true,0,true,5,100>(a,stream);
            if(variant==1092) launch<false,false,0,true,5,100,0,false,16384>(a,stream);
            if(variant==1093) launch<false,true,0,true,5,100,0,false,16384>(a,stream);
        }
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 78
    if(variant>=1073 && variant<=1090) {
        using namespace bwpv::transfer;
        switch(variant) {
            case 1073: reuse<4,Handoff,100,5>(a,stream);break;
            case 1074: reuse<8,Path,0,5>(a,stream);break;
            case 1075: reuse<8,Handoff,0,5>(a,stream);break;
            case 1076: reuse<8,Handoff,100,5>(a,stream);break;
            case 1077: reuse<8,Path|(1<<14),0,5>(a,stream);break;
            case 1078: reuse<8,Path|(3<<14)|(0<<17),0,5>(a,stream);break;
            case 1079: reuse<8,Path|(3<<14)|(1<<17),0,5>(a,stream);break;
            case 1080: reuse<8,Path|(3<<14)|(2<<17),0,5>(a,stream);break;
            case 1081: reuse<8,Path|(3<<14)|(3<<17),0,5>(a,stream);break;
            case 1082: reuse<4,Path,0,5>(a,stream);break;
            case 1083: reuse<4,Handoff,0,5>(a,stream);break;
            case 1084: reuse<4,Path|(3<<14)|(2<<17),0,5>(a,stream);break;
            case 1085: reuse<8,Handoff,100,1>(a,stream);break;
            case 1086: reuse<8,Handoff,100,2>(a,stream);break;
            case 1087: reuse<8,Handoff,100,3>(a,stream);break;
            case 1088: reuse<8,Handoff,100,4>(a,stream);break;
            case 1089: reuse<8,Handoff,100,6>(a,stream);break;
            case 1090: reuse<8,Handoff,100,7>(a,stream);break;
        }
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 77
    if(variant>=1063 && variant<=1072) {
        if(n!=8192) bwpv::transfer::launch<false,false,0,true,5,100>(a,stream);
        else if(variant==1069||variant==1070) bwpv::transfer::launch<false,false,2048>(a,stream);
        else if(variant>=1071) bwpv::transfer::launch<false,false,1024,false,5,0,0,true>(a,stream);
        else bwpv::transfer::launch<false,false,2048,false,5,0,0,true>(a,stream);
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 76
    if(variant>=1044 && variant<=1062) {
        if(n==8192) bwpv::transfer::stripe<2048>(a,stream,variant-1044);
        else bwpv::transfer::stripe<0>(a,stream,variant-1044);
        return hipGetLastError();
    }
    #endif
    #if PV_FAMILY==67
    if(variant>=936 && variant<950 && n==32768) {
        bwpv::block127<4,2,128,bwpv::transfer::Options,0,bwpv::transfer::Tune,bwpv::transfer::Path>
            <<<dim3(512,4),256,bwpv::allocations[variant-936],stream>>>(a);
        return hipGetLastError();
    }
    #endif
    #define TILE(ID,W,X,T,M) case ID: bwpv::block127<W,X,T,M><<<dim3(65536/(W*X*16),4),W*64,T*((M&7)>=2&&(M&7)<6?260:256-((M&65536)?128:0)-((M&131072)?128:0)-((M&4194304)?128:0))*((M&7)==3||(M&7)==5?2:1),stream>>>(a);break
    #if PV_FAMILY == 0 || PV_FAMILY == 9
    constexpr int p=40902+262144,e=33554432;
    #endif
    switch(variant) {
    #ifndef PV_FAMILY
    #define PV_FAMILY 0
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 66
        case 932:
        case 933:
        case 934:
        case 935:
            if(n!=8192) bwpv::transfer::launch<>(a,stream);
            else if(variant==932) bwpv::transfer::launch<false,false,512>(a,stream);
            else if(variant==933) bwpv::transfer::launch<false,false,1024>(a,stream);
            else if(variant==934) bwpv::transfer::launch<false,false,2048>(a,stream);
            else bwpv::transfer::launch<false,false,4096>(a,stream);
            break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 75
        case 1018: bwpv::transfer::launch<false,false,0,true,5,100>(a,stream); break;
        case 1019: bwpv::transfer::launch<false,false,0,true,5,228>(a,stream); break;
        case 1020: bwpv::transfer::launch<false,false,0,true,5,484>(a,stream); break;
        case 1021: bwpv::transfer::launch<false,false,0,true,5,996>(a,stream); break;
        case 1022: bwpv::transfer::launch<false,false,0,true,5,1508>(a,stream); break;
        case 1023: bwpv::transfer::launch<false,false,0,true,5,2020>(a,stream); break;
        case 1024: bwpv::transfer::launch<false,false,0,true,5,3044>(a,stream); break;
        case 1025: bwpv::transfer::launch<false,false,0,true,5,4068>(a,stream); break;
        case 1026: bwpv::transfer::launch<false,false,0,true,5,420>(a,stream); break;
        case 1027: bwpv::transfer::launch<false,false,0,true,5,932>(a,stream); break;
        case 1028: bwpv::transfer::launch<false,false,0,true,5,1444>(a,stream); break;
        case 1029: bwpv::transfer::launch<false,false,0,true,5,1956>(a,stream); break;
        case 1030: bwpv::transfer::launch<false,false,0,true,5,2980>(a,stream); break;
        case 1031: bwpv::transfer::launch<false,false,0,true,5,4004>(a,stream); break;
        case 1032: bwpv::transfer::launch<false,false,0,true,5,417>(a,stream); break;
        case 1033: bwpv::transfer::launch<false,false,0,true,5,929>(a,stream); break;
        case 1034: bwpv::transfer::launch<false,false,0,true,5,1441>(a,stream); break;
        case 1035: bwpv::transfer::launch<false,false,0,true,5,1953>(a,stream); break;
        case 1036: bwpv::transfer::launch<false,false,0,true,5,2977>(a,stream); break;
        case 1037: bwpv::transfer::launch<false,false,0,true,5,4001>(a,stream); break;
        case 1038: bwpv::transfer::launch<false,false,0,true,5,4580>(a,stream); break;
        case 1039: bwpv::transfer::launch<false,false,0,true,5,5092>(a,stream); break;
        case 1040: bwpv::transfer::launch<false,false,0,true,5,5604>(a,stream); break;
        case 1041: bwpv::transfer::launch<false,false,0,true,5,6116>(a,stream); break;
        case 1042: bwpv::transfer::launch<false,false,0,true,5,7140>(a,stream); break;
        case 1043: bwpv::transfer::launch<false,false,0,true,5,8164>(a,stream); break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 74 || PV_FAMILY == 76 || PV_FAMILY == 77 || PV_FAMILY == 79 || PV_FAMILY == 80
        case 1010: case 1011: case 1012: case 1013:
        case 1014: case 1015: case 1016: case 1017:
            if(n!=8192) bwpv::transfer::launch<false,false,0,true,5,100>(a,stream);
            else if(variant<1014) bwpv::transfer::launch<false,false,1024>(a,stream);
            else bwpv::transfer::launch<false,false,2048>(a,stream);
            break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 73
        case 1002: case 1003: case 1004: case 1005:
        case 1006: case 1007: case 1008: case 1009:
            if(n!=8192) bwpv::transfer::launch<false,false,0,true,5,100>(a,stream);
            else if(variant<1006) bwpv::transfer::launch<false,false,1024>(a,stream);
            else bwpv::transfer::launch<false,false,2048>(a,stream);
            break;
    #endif
    #if PV_FAMILY == 72
        case 928: bwpv::transfer::launch<>(a,stream); break;
        case 950: bwpv::transfer::launch<false,false,0,true>(a,stream); break;
        case 965: bwpv::transfer::launch<false,false,0,true,5,36>(a,stream); break;
        case 968: bwpv::transfer::launch<false,false,0,true,5,33>(a,stream); break;
        case 969: bwpv::transfer::launch<false,false,0,true,5,100>(a,stream); break;
        case 996: bwpv::transfer::launch<false,false,0,false,5,0,1>(a,stream); break;
        case 997: bwpv::transfer::launch<false,false,0,false,5,0,2>(a,stream); break;
        case 998: bwpv::transfer::launch<false,false,0,true,5,0,1>(a,stream); break;
        case 999: bwpv::transfer::launch<false,false,0,true,5,0,2>(a,stream); break;
        case 1000: bwpv::transfer::launch<false,false,0,true,5,100,1>(a,stream); break;
        case 1001: bwpv::transfer::launch<false,false,0,true,5,100,2>(a,stream); break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 71
        case 972: bwpv::transfer::pressure<0,0,0>(a,stream); break;
        case 973: bwpv::transfer::pressure<0,1,0>(a,stream); break;
        case 974: bwpv::transfer::pressure<0,3,0>(a,stream); break;
        case 975: bwpv::transfer::pressure<0,4,0>(a,stream); break;
        case 976: bwpv::transfer::pressure<0,5,0>(a,stream); break;
        case 977: bwpv::transfer::pressure<0,6,0>(a,stream); break;
        case 978: bwpv::transfer::pressure<1,0,0>(a,stream); break;
        case 979: bwpv::transfer::pressure<1,3,0>(a,stream); break;
        case 980: bwpv::transfer::pressure<1,4,0>(a,stream); break;
        case 981: bwpv::transfer::pressure<1,5,0>(a,stream); break;
        case 982: bwpv::transfer::pressure<2,0,0>(a,stream); break;
        case 983: bwpv::transfer::pressure<2,3,0>(a,stream); break;
        case 984: bwpv::transfer::pressure<2,4,0>(a,stream); break;
        case 985: bwpv::transfer::pressure<2,5,0>(a,stream); break;
        case 986: bwpv::transfer::pressure<2,6,0>(a,stream); break;
        case 987: bwpv::transfer::pressure<2,5,1>(a,stream); break;
        case 988: bwpv::transfer::pressure<2,5,2>(a,stream); break;
        case 989: bwpv::transfer::pressure<2,5,3>(a,stream); break;
        case 990: bwpv::transfer::pressure<2,5,4>(a,stream); break;
        case 991: bwpv::transfer::pressure<0,5,4>(a,stream); break;
        case 992: bwpv::transfer::pressure<0,5,2>(a,stream); break;
        case 993: bwpv::transfer::pressure<2,4,2>(a,stream); break;
        case 994: bwpv::transfer::pressure<2,6,2>(a,stream); break;
        case 995: bwpv::transfer::pressure<2,0,2>(a,stream); break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 69
        case 957: bwpv::transfer::launch<false,false,0,true,5,1>(a,stream); break;
        case 958: bwpv::transfer::launch<false,false,0,true,5,2>(a,stream); break;
        case 959: bwpv::transfer::launch<false,false,0,true,5,4>(a,stream); break;
        case 960: bwpv::transfer::launch<false,false,0,true,5,8>(a,stream); break;
        case 961: bwpv::transfer::launch<false,false,0,true,5,16>(a,stream); break;
        case 962: bwpv::transfer::launch<false,false,0,true,5,32>(a,stream); break;
        case 963: bwpv::transfer::launch<false,false,0,true,5,9>(a,stream); break;
        case 964: bwpv::transfer::launch<false,false,0,true,5,18>(a,stream); break;
        case 965: bwpv::transfer::launch<false,false,0,true,5,36>(a,stream); break;
        case 966: bwpv::transfer::launch<false,false,0,true,5,12>(a,stream); break;
        case 967: bwpv::transfer::launch<false,false,0,true,5,20>(a,stream); break;
        case 968: bwpv::transfer::launch<false,false,0,true,5,33>(a,stream); break;
        case 969: bwpv::transfer::launch<false,false,0,true,5,100>(a,stream); break;
        case 970: bwpv::transfer::launch<false,false,0,true,5,96>(a,stream); break;
        case 971: bwpv::transfer::launch<false,false,0,true,5,73>(a,stream); break;
    #endif
    #if PV_FAMILY == 69
        case 950: bwpv::transfer::launch<false,false,0,true>(a,stream); break;
    #elif PV_FAMILY == 0 || PV_FAMILY == 68
        case 950: bwpv::transfer::launch<false,false,0,true>(a,stream); break;
        case 951: bwpv::transfer::launch<false,false,0,true,1>(a,stream); break;
        case 952: bwpv::transfer::launch<false,false,0,true,2>(a,stream); break;
        case 953: bwpv::transfer::launch<false,false,0,true,3>(a,stream); break;
        case 954: bwpv::transfer::launch<false,false,0,true,4>(a,stream); break;
        case 955: bwpv::transfer::launch<false,false,0,true,6>(a,stream); break;
        case 956: bwpv::transfer::launch<false,false,0,true,7>(a,stream); break;
    #endif
    #if PV_FAMILY == 68
        case 928: bwpv::transfer::launch<>(a,stream); break;
    #elif PV_FAMILY == 0 || PV_FAMILY == 65
        case 928: // Integral center
        case 929: // Same HIP path, nonintegral center selected during pack
            bwpv::transfer::launch<>(a,stream); break;
        case 930: bwpv::transfer::launch<true>(a,stream); break;
        case 931: bwpv::transfer::launch<false,true>(a,stream); break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 2
        TILE(130,4,2,32,0);
        TILE(131,4,2,64,0);
        TILE(132,4,1,64,0);
        TILE(133,8,1,64,0);
        TILE(134,8,1,128,0);
        TILE(135,4,1,128,0);
    #endif
    #if PV_FAMILY < 63
        TILE(136,4,2,64,1);
    #endif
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
    #if PV_FAMILY == 0 || PV_FAMILY == 4
        TILE(160,4,2,64,193);
        TILE(161,4,2,64,193+256);
        TILE(162,4,2,64,193+512);
        TILE(163,4,2,64,193+256+512);
        TILE(164,4,2,64,193+256+1024);
        TILE(165,4,2,64,193+256+512+1024);
        TILE(166,4,2,32,193+256+512+1024);
        TILE(167,8,1,128,193+256+512+1024);
        TILE(168,4,1,64,193+256+512+1024);
        TILE(169,8,1,64,193+256+512+1024);
        TILE(170,4,2,64,194+256+512+1024);
        TILE(171,4,2,64,195+256+512+1024);
        TILE(172,4,2,64,1+16+64+256+1024);
        TILE(173,4,2,32,1+16+64+256+1024);
        TILE(174,4,2,32,1+16+32+64+256+1024);
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 5
        TILE(175,4,2,64,1985);
        TILE(176,4,2,64,1985+2048);
        TILE(177,4,2,64,1985+4096);
        TILE(178,4,2,64,1985+6144);
        TILE(179,4,2,64,1985+6144+8192);
        TILE(180,4,2,32,1985+6144+8192);
        TILE(181,8,1,128,1985+6144+8192);
        TILE(182,4,2,64,1986+6144+8192);
        TILE(183,4,2,64,1988+6144+8192);
        TILE(184,4,2,64,1985+2048+8192-512+16);
        TILE(185,4,2,32,1985+2048+8192-512+16);
        TILE(186,4,2,32,1985+2048+8192-512+48);
        TILE(187,4,2,128,1985+6144+8192);
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 6
        TILE(188,4,2,64,6081);
        TILE(189,4,2,64,6081+8192);
        TILE(190,4,2,64,6081+65536);
        TILE(191,4,2,64,6081+131072);
        TILE(192,4,2,64,6081+196608);
        TILE(193,4,2,128,6081);
        TILE(194,4,2,128,6081+65536);
        TILE(195,4,2,128,6081+131072);
        TILE(196,8,1,128,6081);
        TILE(197,4,2,32,6081+8192);
        TILE(198,4,2,64,6081+2048+16384);
        TILE(199,4,2,64,6081+2048+32768);
        TILE(200,4,2,64,6081+2048+16384+8192);
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 7
        TILE(201,4,2,64,40897);
        TILE(202,4,2,64,40897+262144);
        TILE(203,4,2,64,40897+262144+2097152);
        TILE(204,4,2,64,40897+524288);
        TILE(205,4,2,64,40897+1048576);
        TILE(206,4,2,64,40897+262144+524288);
        TILE(207,4,2,64,40897+262144+1048576);
        TILE(208,4,2,64,40897+262144+524288+1048576);
        TILE(209,4,2,64,40902);
        TILE(210,4,2,64,40902+262144);
        TILE(211,4,2,64,40902+262144+2097152);
        TILE(212,4,2,32,40902+262144+2097152);
        TILE(213,4,2,32,40897+262144+524288+1048576);
        TILE(214,4,2,64,24513+262144+524288+1048576);
        TILE(215,4,2,64,6081+262144+524288+1048576);
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 8
        TILE(216,4,2,64,40897);
        TILE(217,4,2,128,40897);
        TILE(218,4,2,128,40897+4194304);
        TILE(219,4,2,128,40897+4194304+8388608);
        TILE(220,4,2,128,40897+4194304+16777216);
        TILE(221,4,2,128,40897+4194304+8388608+16777216);
        TILE(222,4,2,128,40897+4194304+8388608+16777216+262144);
        TILE(223,4,2,64,40897+4194304+8388608+16777216+262144);
        TILE(224,4,2,64,40897+4194304+8388608+16777216);
        TILE(225,8,1,128,40897+4194304+8388608+16777216);
        TILE(226,4,1,128,40897+4194304+8388608+16777216);
        TILE(227,4,2,128,6081+4194304+8388608+16777216);
        TILE(228,4,2,128,24513+4194304+8388608+16777216);
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 9
        TILE(229,4,2,64,p);
        TILE(230,4,2,64,p+e);
        TILE(231,4,2,64,p+e*2);
        TILE(232,4,2,64,p+e*3);
        TILE(233,4,2,64,p+e*4);
        TILE(234,4,2,64,p+e*5);
        TILE(235,4,2,64,p+e*8);
        TILE(236,4,2,64,p+e*9);
        TILE(237,4,2,64,40897+e);
        TILE(238,4,2,64,40897+e*3);
        TILE(239,4,2,64,40897+e*5);
        TILE(240,4,2,64,40897+e*9);
        TILE(241,4,2,64,40897+262144+524288+e*3);
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 10
        TILE(242,4,2,128,40897+4194304+8388608+16777216+262144);
        case 243:
            if(!cycles) return hipErrorInvalidValue;
            bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,1><<<dim3(512,4),256,16384,stream>>>(a);
            break;
        case 244:
            if(!cycles) return hipErrorInvalidValue;
            bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,2><<<dim3(512,4),256,16384,stream>>>(a);
            break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 11
    #define BANK(ID,TUNE) case ID: bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        BANK(245,0);
        BANK(246,1);
        BANK(247,2);
        BANK(248,3);
        BANK(249,4);
        BANK(250,5);
        BANK(251,6);
        BANK(252,7);
        BANK(253,10);
        BANK(254,11);
        BANK(255,12);
        BANK(256,13);
        BANK(257,14);
        BANK(258,15);
    #undef BANK
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 12
    #define DUALQ(ID,TUNE) case ID: bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        DUALQ(259,0);
        DUALQ(260,16);
        DUALQ(261,17);
        DUALQ(262,48);
        DUALQ(263,49);
        DUALQ(264,80);
        DUALQ(265,81);
        DUALQ(266,82);
        DUALQ(267,83);
        DUALQ(268,84);
        DUALQ(269,85);
        DUALQ(270,86);
        DUALQ(271,87);
    #undef DUALQ
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 13
    #define AHEAD(ID,M,TUNE) case ID: bwpv::block127<4,2,128,40896+M+4194304+8388608+16777216+262144,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        AHEAD(272,1,2);
        AHEAD(273,1,0);
        AHEAD(274,6,2);
        AHEAD(275,6,2+1*128);
        AHEAD(276,6,2+2*128);
        AHEAD(277,6,2+3*128);
        AHEAD(278,6,2+4*128);
        AHEAD(279,6,2+5*128);
        AHEAD(280,6,2+6*128);
        AHEAD(281,6,2+1*128+1024);
        AHEAD(282,6,2+2*128+1024);
        AHEAD(283,6,2+3*128+1024);
        AHEAD(284,6,2+4*128+1024);
        AHEAD(285,6,2+5*128+1024);
        AHEAD(286,6,2+6*128+1024);
    #undef AHEAD
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 14
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(287,40897+4194304+8388608+16777216+262144,82);
        TRY_PV(288,40897+4194304+8388608+16777216+262144,2130);
        TRY_PV(289,40897+4194304+8388608+16777216+262144,4178);
        TRY_PV(290,40897+4194304+8388608+16777216+262144,6226);
        TRY_PV(291,40897+4194304+8388608+16777216+262144,8274);
        TRY_PV(292,40897+4194304+8388608+16777216+262144,10322);
        TRY_PV(293,40897+4194304+8388608+16777216+262144,12370);
        TRY_PV(294,40897+4194304+8388608+16777216+262144,14418);
        TRY_PV(295,40897+4194304+8388608+16777216+262144,84);
        TRY_PV(296,40897+4194304+8388608+16777216+262144,2132);
        TRY_PV(297,40897+4194304+8388608+16777216+262144,4180);
        TRY_PV(298,40897+4194304+8388608+16777216+262144,6228);
        TRY_PV(299,40897+4194304+8388608+16777216+262144,8276);
        TRY_PV(300,40897+4194304+8388608+16777216+262144,10324);
        TRY_PV(301,40897+4194304+8388608+16777216+262144,12372);
        TRY_PV(302,40897+4194304+8388608+16777216+262144,14420);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 15
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(303,40897+4194304+8388608+16777216+262144,8276);
        TRY_PV(304,40897+4194304+8388608+16777216+262144,16466);
        TRY_PV(305,40897+4194304+8388608+16777216+262144,16468);
        TRY_PV(306,40897+4194304+8388608+16777216+262144,24658);
        TRY_PV(307,40897+4194304+8388608+16777216+262144,24660);
        TRY_PV(308,40897+4194304+8388608+16777216+262144,24662);
        TRY_PV(309,40897+4194304+8388608+16777216+262144,24586);
        TRY_PV(310,40897+4194304+8388608+16777216+262144,32850);
        TRY_PV(311,40897+4194304+8388608+16777216+262144,32852);
        TRY_PV(312,40897+4194304+8388608+16777216+262144,41042);
        TRY_PV(313,40897+4194304+8388608+16777216+262144,41044);
        TRY_PV(314,40897+4194304+8388608+16777216+262144,41046);
        TRY_PV(315,40897+4194304+8388608+16777216+262144,40970);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 16
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(316,40897+4194304+8388608+16777216+262144,8274);
        TRY_PV(317,40897+4194304+8388608+16777216+262144,65618);
        TRY_PV(318,40897+4194304+8388608+16777216+262144,131154);
        TRY_PV(319,40897+4194304+8388608+16777216+262144,196690);
        TRY_PV(320,40897+4194304+8388608+16777216+262144,8276);
        TRY_PV(321,40897+4194304+8388608+16777216+262144,65620);
        TRY_PV(322,40897+4194304+8388608+16777216+262144,131156);
        TRY_PV(323,40897+4194304+8388608+16777216+262144,196692);
        TRY_PV(324,40897+4194304+8388608+16777216+262144,24658);
        TRY_PV(325,40897+4194304+8388608+16777216+262144,82002);
        TRY_PV(326,40897+4194304+8388608+16777216+262144,147538);
        TRY_PV(327,40897+4194304+8388608+16777216+262144,213074);
        TRY_PV(328,40897+4194304+8388608+16777216+262144,24660);
        TRY_PV(329,40897+4194304+8388608+16777216+262144,82004);
        TRY_PV(330,40897+4194304+8388608+16777216+262144,147540);
        TRY_PV(331,40897+4194304+8388608+16777216+262144,213076);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 17
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(332,40897+4194304+8388608+16777216+262144,24660);
        TRY_PV(333,40897+4194304+8388608+16777216+262144,286802);
        TRY_PV(334,40897+4194304+8388608+16777216+262144,286804);
        TRY_PV(335,40897+4194304+8388608+16777216+262144,286806);
        TRY_PV(336,40897+4194304+8388608+16777216+262144,548946);
        TRY_PV(337,40897+4194304+8388608+16777216+262144,548948);
        TRY_PV(338,40897+4194304+8388608+16777216+262144,548950);
        TRY_PV(339,40897+4194304+8388608+16777216+262144,1335378);
        TRY_PV(340,40897+4194304+8388608+16777216+262144,1335380);
        TRY_PV(341,40897+4194304+8388608+16777216+262144,1335382);
        TRY_PV(342,40897+4194304+8388608+16777216+262144,1597522);
        TRY_PV(343,40897+4194304+8388608+16777216+262144,1597524);
        TRY_PV(344,40897+4194304+8388608+16777216+262144,1597526);
        TRY_PV(345,40897+4194304+8388608+16777216+262144,24658);
        TRY_PV(346,40897+4194304+8388608+16777216+262144,24660);
        TRY_PV(347,40897+4194304+8388608+16777216+262144,24662);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 18
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(348,40897+4194304+8388608+16777216+262144,147538);
        TRY_PV(349,40897+4194304+8388608+16777216+262144,147540);
        TRY_PV(350,40897+4194304+8388608+16777216+262144,147542);
        TRY_PV(351,40897+4194304+8388608+16777216+262144,147536);
        TRY_PV(352,40897+4194304+8388608+16777216+262144,147506);
        TRY_PV(353,40897+4194304+8388608+16777216+262144,147474);
        TRY_PV(354,40897+4194304+8388608+16777216+262144,147458);
        TRY_PV(355,40897+4194304+8388608+16777216+262144,147546);
        TRY_PV(356,40897+4194304+8388608+16777216+262144+5,147666);
        TRY_PV(357,40897+4194304+8388608+16777216+262144+5,147794);
        TRY_PV(358,40897+4194304+8388608+16777216+262144+5,147922);
        TRY_PV(359,40897+4194304+8388608+16777216+262144+5,148050);
        TRY_PV(360,40897+4194304+8388608+16777216+262144+5,148178);
        TRY_PV(361,40897+4194304+8388608+16777216+262144+5,148306);
        TRY_PV(362,40897+4194304+8388608+16777216+262144+5,147538);
        TRY_PV(363,40897+4194304+8388608+16777216+262144+5,149330);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 19
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(364,40897+4194304+8388608+16777216+262144,147538);
        TRY_PV(365,40897+4194304+8388608+16777216+262144,147540);
        TRY_PV(366,40897+4194304+8388608+16777216+262144,2244690);
        TRY_PV(367,40897+4194304+8388608+16777216+262144,2244692);
        TRY_PV(368,40897+4194304+8388608+16777216+262144,2244694);
        TRY_PV(369,40897+4194304+8388608+16777216+262144,2244688);
        TRY_PV(370,40897+4194304+8388608+16777216+262144,2244698);
        TRY_PV(371,40897+4194304+8388608+16777216+262144,2179154);
        TRY_PV(372,40897+4194304+8388608+16777216+262144,4341842);
        TRY_PV(373,40897+4194304+8388608+16777216+262144,4341844);
        TRY_PV(374,40897+4194304+8388608+16777216+262144,4341842);
        TRY_PV(375,40897+4194304+8388608+16777216+262144,4341844);
        TRY_PV(376,40897+4194304+8388608+16777216+262144,4341846);
        TRY_PV(377,40897+4194304+8388608+16777216+262144,4341840);
        TRY_PV(378,40897+4194304+8388608+16777216+262144,4341850);
        TRY_PV(379,40897+4194304+8388608+16777216+262144,4276306);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 20
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(380,40897+4194304+8388608+16777216+262144,2244692);
        TRY_PV(381,40897+4194304+8388608+16777216+262144,2244690);
        TRY_PV(382,40897+4194304+8388608+16777216+262144,2244628);
        TRY_PV(383,40897+4194304+8388608+16777216+262144+5,2244690);
        TRY_PV(384,40897+4194304+8388608+16777216+262144,10633300);
        TRY_PV(385,40897+4194304+8388608+16777216+262144,10633298);
        TRY_PV(386,40897+4194304+8388608+16777216+262144,10633236);
        TRY_PV(387,40897+4194304+8388608+16777216+262144+5,10633298);
        TRY_PV(388,40897+4194304+8388608+16777216+262144,19021908);
        TRY_PV(389,40897+4194304+8388608+16777216+262144,19021906);
        TRY_PV(390,40897+4194304+8388608+16777216+262144,19021844);
        TRY_PV(391,40897+4194304+8388608+16777216+262144+5,19021906);
        TRY_PV(392,40897+4194304+8388608+16777216+262144,27410516);
        TRY_PV(393,40897+4194304+8388608+16777216+262144,27410514);
        TRY_PV(394,40897+4194304+8388608+16777216+262144,27410452);
        TRY_PV(395,40897+4194304+8388608+16777216+262144+5,27410514);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 21
        case 396:
            bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,0,4341844><<<dim3(512,4),256,16384,stream>>>(a);
            break;
        case 397:
            if(!cycles) return hipErrorInvalidValue;
            bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,1,4341844><<<dim3(512,4),256,16384,stream>>>(a);
            break;
        case 398:
            if(!cycles) return hipErrorInvalidValue;
            bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,2,4341844><<<dim3(512,4),256,16384,stream>>>(a);
            break;
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 22
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(399,40897+4194304+8388608+16777216+262144+0,4341844);
        TRY_PV(400,40897+4194304+8388608+16777216+262144+0,4341842);
        TRY_PV(401,40897+4194304+8388608+16777216+262144+0,4341812);
        TRY_PV(402,40897+4194304+8388608+16777216+262144+0,4341780);
        TRY_PV(403,40897+4194304+8388608+16777216+262144+0,4341778);
        TRY_PV(404,40897+4194304+8388608+16777216+262144+0,4341846);
        TRY_PV(405,40897+4194304+8388608+16777216+262144+0,4341764);
        TRY_PV(406,40897+4194304+8388608+16777216+262144+0,4341762);
        TRY_PV(407,40897+4194304+8388608+16777216+262144+5,4341844);
        TRY_PV(408,40897+4194304+8388608+16777216+262144+5,4341842);
        TRY_PV(409,40897+4194304+8388608+16777216+262144+5,4341812);
        TRY_PV(410,40897+4194304+8388608+16777216+262144+5,4341780);
        TRY_PV(411,40897+4194304+8388608+16777216+262144+5,4341778);
        TRY_PV(412,40897+4194304+8388608+16777216+262144+5,4341846);
        TRY_PV(413,40897+4194304+8388608+16777216+262144+5,4341764);
        TRY_PV(414,40897+4194304+8388608+16777216+262144+5,4341762);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 23
    #define STAGE_S(ID,M,TUNE) case ID: bwpv::block127<4,2,128,M,0,TUNE><<<dim3(512,4),256,16384+((TUNE)&33554432?512:0),stream>>>(a);break
        STAGE_S(415,40897+4194304+8388608+16777216+262144,4341844);
        STAGE_S(416,40897+4194304+8388608+16777216+262144,4341842);
        STAGE_S(417,40897+4194304+8388608+16777216+262144+5,4341844);
        STAGE_S(418,40897+4194304+8388608+16777216+262144+5,4341842);
        STAGE_S(419,40897+4194304+8388608+16777216+262144-262144,37896276);
        STAGE_S(420,40897+4194304+8388608+16777216+262144-262144,37896274);
        STAGE_S(421,40897+4194304+8388608+16777216+262144+5-262144,37896276);
        STAGE_S(422,40897+4194304+8388608+16777216+262144+5-262144,37896274);
        STAGE_S(423,40897+4194304+8388608+16777216+262144-262144,105005140);
        STAGE_S(424,40897+4194304+8388608+16777216+262144-262144,105005138);
        STAGE_S(425,40897+4194304+8388608+16777216+262144+5-262144,105005140);
        STAGE_S(426,40897+4194304+8388608+16777216+262144+5-262144,105005138);
        STAGE_S(427,40897+4194304+8388608+16777216+262144-262144,105005142);
        STAGE_S(428,40897+4194304+8388608+16777216+262144-262144,105005140);
        STAGE_S(429,40897+4194304+8388608+16777216+262144+5-262144,105005142);
        STAGE_S(430,40897+4194304+8388608+16777216+262144+5-262144,105005140);
    #undef STAGE_S
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 24
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(431,40897+4194304+8388608+16777216+262144+0,4341844);
        TRY_PV(432,40897+4194304+8388608+16777216+262144+0,138559572);
        TRY_PV(433,40897+4194304+8388608+16777216+262144+0,272777300);
        TRY_PV(434,40897+4194304+8388608+16777216+262144+0,406995028);
        TRY_PV(435,40897+4194304+8388608+16777216+262144+0,541212756);
        TRY_PV(436,40897+4194304+8388608+16777216+262144+0,675430484);
        TRY_PV(437,40897+4194304+8388608+16777216+262144+0,809648212);
        TRY_PV(438,40897+4194304+8388608+16777216+262144+0,943865940);
        TRY_PV(439,40897+4194304+8388608+16777216+262144+5,1078083668);
        TRY_PV(440,40897+4194304+8388608+16777216+262144+5,1212301396);
        TRY_PV(441,40897+4194304+8388608+16777216+262144+5,1346519124);
        TRY_PV(442,40897+4194304+8388608+16777216+262144+5,1480736852);
        TRY_PV(443,40897+4194304+8388608+16777216+262144+5,1614954580);
        TRY_PV(444,40897+4194304+8388608+16777216+262144+5,1749172308);
        TRY_PV(445,40897+4194304+8388608+16777216+262144+5,1883390036);
        TRY_PV(446,40897+4194304+8388608+16777216+262144+5,2017607764);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 26
    #define TEST_PATH(ID,M,TUNE,PATH,LDS) case ID: bwpv::block127<4,2,128,M,0,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(447,40897+4194304+8388608+16777216+262144,4341844,0,16384);
        TEST_PATH(448,40897+4194304+8388608+16777216+262144,4341844,1,16384);
        TEST_PATH(449,40897+4194304+8388608+16777216+262144,4341844,2,16384);
        TEST_PATH(450,40897+4194304+8388608+16777216+262144,4341844,3,16384);
        TEST_PATH(451,40897+4194304+8388608+16777216+262144,4341844,4,16384);
        TEST_PATH(452,40897+4194304+8388608+16777216+262144,4341844,5,16384);
        TEST_PATH(453,40897+4194304+8388608+16777216+262144,4341842,0,16384);
        TEST_PATH(454,40897+4194304+8388608+16777216+262144,4341842,1,16384);
        TEST_PATH(455,40897+4194304+8388608+16777216+262144,4341842,2,16384);
        TEST_PATH(456,40897+4194304+8388608+16777216+262144,4341842,3,16384);
        TEST_PATH(457,40897+4194304+8388608+16777216+262144,4341842,4,16384);
        TEST_PATH(458,40897+4194304+8388608+16777216+262144,4341842,5,16384);
        TEST_PATH(459,40897+4194304+8388608+16777216+262144,675430484,0,16384);
        TEST_PATH(460,40897+4194304+8388608+16777216+262144,675430484,1,16384);
        TEST_PATH(461,40897+4194304+8388608+16777216+262144,675430484,2,16384);
        TEST_PATH(462,40897+4194304+8388608+16777216+262144,675430484,3,16384);
        TEST_PATH(463,40897+4194304+8388608+16777216+262144,675430484,4,16384);
        TEST_PATH(464,40897+4194304+8388608+16777216+262144,675430484,5,16384);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 27
    #define TRY_PV(ID,OPT,TUNE) case ID: bwpv::block127<4,2,128,OPT,0,TUNE><<<dim3(512,4),256,16384,stream>>>(a);break
        TRY_PV(465,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(466,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(467,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(468,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(469,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(470,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(471,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(472,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(473,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(474,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(475,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(476,40897+4194304+8388608+16777216+262144,675430484);
        TRY_PV(477,40897+4194304+8388608+16777216+262144,675430484);
    #undef TRY_PV
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 28
    #define ONEROW(ID,W,X,M,TUNE) case ID: bwpv::block127<W,X,128,M,0,TUNE><<<dim3(512,4),64*W,16384,stream>>>(a);break
        ONEROW(478,4,2,40897+4194304+8388608+16777216+262144,675430484);
        ONEROW(479,8,1,40897+4194304+8388608+16777216+262144-0,4341840);
        ONEROW(480,8,1,40897+4194304+8388608+16777216+262144-262144,4341840);
        ONEROW(481,8,1,40897+4194304+8388608+16777216+262144-8650752,4341840);
        ONEROW(482,8,1,40897+4194304+8388608+16777216+262144-0,4341842);
        ONEROW(483,8,1,40897+4194304+8388608+16777216+262144-262144,4341842);
        ONEROW(484,8,1,40897+4194304+8388608+16777216+262144-8650752,4341842);
        ONEROW(485,8,1,40897+4194304+8388608+16777216+262144-0,4341844);
        ONEROW(486,8,1,40897+4194304+8388608+16777216+262144-262144,4341844);
        ONEROW(487,8,1,40897+4194304+8388608+16777216+262144-8650752,4341844);
        ONEROW(488,8,1,40897+4194304+8388608+16777216+262144-0,4341846);
        ONEROW(489,8,1,40897+4194304+8388608+16777216+262144-262144,4341846);
        ONEROW(490,8,1,40897+4194304+8388608+16777216+262144-8650752,4341846);
        ONEROW(491,8,1,40897+4194304+8388608+16777216+262144-0,4341850);
        ONEROW(492,8,1,40897+4194304+8388608+16777216+262144-262144,4341850);
        ONEROW(493,8,1,40897+4194304+8388608+16777216+262144-8650752,4341850);
    #undef ONEROW
    #endif
    #if PV_FAMILY == 29
    // NON-NUMERICAL bounds for scheduling. Not present in the production image.
    #define SCOPE(ID,MASK) case ID: bwpv::block127<4,2,128,40897+4194304+8388608+16777216+262144,0,675430484,MASK><<<dim3(512,4),256,16384,stream>>>(a);break
        SCOPE(9000,0);
        SCOPE(9001,8);
        SCOPE(9002,16);
        SCOPE(9003,32);
        SCOPE(9004,64);
        SCOPE(9005,128);
        SCOPE(9006,256);
        SCOPE(9007,512);
        SCOPE(9008,48);
        SCOPE(9009,184);
        SCOPE(9010,264);
        SCOPE(9011,768);
    #undef SCOPE
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 30
    #define TEST_PATH(ID,M,TUNE,PATH,LDS) case ID: bwpv::block127<4,2,128,M,0,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(494,40897+4194304+8388608+16777216+262144,675430484,0,16384);
        TEST_PATH(495,40897+4194304+8388608+16777216+262144,675430484,2048,16384);
        TEST_PATH(496,40897+4194304+8388608+16777216+262144,675430484,4096,16384);
        TEST_PATH(497,40897+4194304+8388608+16777216+262144,675430484,6144,16384);
        TEST_PATH(498,40897+4194304+8388608+16777216+262144,675430484,8192,16384);
        TEST_PATH(499,40897+4194304+8388608+16777216+262144,675430484,20480,16384);
        TEST_PATH(500,40897+4194304+8388608+16777216+262144,675430484,22528,16384);
        TEST_PATH(501,40897+4194304+8388608+16777216+262144,675430484,24576,16384);
        TEST_PATH(502,40897+4194304+8388608+16777216+262144,4341844,0,16384);
        TEST_PATH(503,40897+4194304+8388608+16777216+262144,4341844,2048,16384);
        TEST_PATH(504,40897+4194304+8388608+16777216+262144,4341844,4096,16384);
        TEST_PATH(505,40897+4194304+8388608+16777216+262144,4341844,6144,16384);
        TEST_PATH(506,40897+4194304+8388608+16777216+262144,4341844,8192,16384);
        TEST_PATH(507,40897+4194304+8388608+16777216+262144,4341844,20480,16384);
        TEST_PATH(508,40897+4194304+8388608+16777216+262144,4341844,22528,16384);
        TEST_PATH(509,40897+4194304+8388608+16777216+262144,4341844,24576,16384);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 31
    #define TEST_PATH(ID,M,TUNE,PATH,LDS) case ID: bwpv::block127<4,2,128,M,0,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(510,40897+4194304+8388608+16777216+262144,675430484,0,16384);
        TEST_PATH(511,40897+4194304+8388608+16777216+262144,675430484,2048,16384);
        TEST_PATH(512,40897+4194304+8388608+16777216+262144,675430484,4096,16384);
        TEST_PATH(513,40897+4194304+8388608+16777216+262144,675430484,20480,16384);
        TEST_PATH(514,40897+4194304+8388608+16777216+262144,675430484,34816,16384);
        TEST_PATH(515,40897+4194304+8388608+16777216+262144,675430484,36864,16384);
        TEST_PATH(516,40897+4194304+8388608+16777216+262144,675430484,53248,16384);
        TEST_PATH(517,40897+4194304+8388608+16777216+262144,675430484,55296,16384);
        TEST_PATH(518,40897+4194304+8388608+16777216+262144,4341844,0,16384);
        TEST_PATH(519,40897+4194304+8388608+16777216+262144,4341844,2048,16384);
        TEST_PATH(520,40897+4194304+8388608+16777216+262144,4341844,4096,16384);
        TEST_PATH(521,40897+4194304+8388608+16777216+262144,4341844,20480,16384);
        TEST_PATH(522,40897+4194304+8388608+16777216+262144,4341844,34816,16384);
        TEST_PATH(523,40897+4194304+8388608+16777216+262144,4341844,36864,16384);
        TEST_PATH(524,40897+4194304+8388608+16777216+262144,4341844,53248,16384);
        TEST_PATH(525,40897+4194304+8388608+16777216+262144,4341844,55296,16384);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 32
    #define TEST_PATH(ID,M,TUNE,PATH,LDS) case ID: bwpv::block127<4,2,128,M,0,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(526,40897+4194304+8388608+16777216+262144,675430484,0,16384);
        TEST_PATH(527,40897+4194304+8388608+16777216+262144,675430484,100352,16384);
        TEST_PATH(528,40897+4194304+8388608+16777216+262144,675430484,102400,16384);
        TEST_PATH(529,40897+4194304+8388608+16777216+262144,675430484,118784,16384);
        TEST_PATH(530,40897+4194304+8388608+16777216+262144,4341844,0,16384);
        TEST_PATH(531,40897+4194304+8388608+16777216+262144,4341844,100352,16384);
        TEST_PATH(532,40897+4194304+8388608+16777216+262144,4341844,102400,16384);
        TEST_PATH(533,40897+4194304+8388608+16777216+262144,4341844,118784,16384);
        TEST_PATH(534,40897+4194304+8388608+16777216+262144,809648212,0,16384);
        TEST_PATH(535,40897+4194304+8388608+16777216+262144,809648212,100352,16384);
        TEST_PATH(536,40897+4194304+8388608+16777216+262144,809648212,102400,16384);
        TEST_PATH(537,40897+4194304+8388608+16777216+262144,809648212,118784,16384);
        TEST_PATH(538,40897+4194304+8388608+16777216+262144,675430482,0,16384);
        TEST_PATH(539,40897+4194304+8388608+16777216+262144,675430482,100352,16384);
        TEST_PATH(540,40897+4194304+8388608+16777216+262144,675430482,102400,16384);
        TEST_PATH(541,40897+4194304+8388608+16777216+262144,675430482,118784,16384);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 33
    #define TEST_PATH(ID,M,TUNE,PATH,LDS) case ID: bwpv::block127<4,2,128,M,0,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(542,40897+4194304+8388608+16777216+262144,675430484,0,16384);
        TEST_PATH(543,40897+4194304+8388608+16777216+262144,675430484,131072,16384);
        TEST_PATH(544,40897+4194304+8388608+16777216+262144,675430484,262144,16384);
        TEST_PATH(545,40897+4194304+8388608+16777216+262144,675430484,393216,16384);
        TEST_PATH(546,40897+4194304+8388608+16777216+262144,4341844,0,16384);
        TEST_PATH(547,40897+4194304+8388608+16777216+262144,4341844,131072,16384);
        TEST_PATH(548,40897+4194304+8388608+16777216+262144,4341844,262144,16384);
        TEST_PATH(549,40897+4194304+8388608+16777216+262144,4341844,393216,16384);
        TEST_PATH(550,40897+4194304+8388608+16777216+262144,809648212,0,16384);
        TEST_PATH(551,40897+4194304+8388608+16777216+262144,809648212,131072,16384);
        TEST_PATH(552,40897+4194304+8388608+16777216+262144,809648212,262144,16384);
        TEST_PATH(553,40897+4194304+8388608+16777216+262144,809648212,393216,16384);
        TEST_PATH(554,40897+4194304+8388608+16777216+262144,675430482,0,16384);
        TEST_PATH(555,40897+4194304+8388608+16777216+262144,675430482,131072,16384);
        TEST_PATH(556,40897+4194304+8388608+16777216+262144,675430482,262144,16384);
        TEST_PATH(557,40897+4194304+8388608+16777216+262144,675430482,393216,16384);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 34
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(558,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(559,40897+4194304+8388608+16777216+262144,675430484,131072,16384,1);
        TEST_PATH(560,40897+4194304+8388608+16777216+262144,675430484,131072,16384,2);
        TEST_PATH(561,40897+4194304+8388608+16777216+262144,675430484,524288,16384,0);
        TEST_PATH(562,40897+4194304+8388608+16777216+262144,675430484,1048576,16384,0);
        TEST_PATH(563,40897+4194304+8388608+16777216+262144,675430484,1572864,16384,0);
        TEST_PATH(564,40897+4194304+8388608+16777216+262144,675430484,2097152,16384,0);
        TEST_PATH(565,40897+4194304+8388608+16777216+262144,4341844,524288,16384,0);
        TEST_PATH(566,40897+4194304+8388608+16777216+262144,4341844,1048576,16384,0);
        TEST_PATH(567,40897+4194304+8388608+16777216+262144,4341844,1572864,16384,0);
        TEST_PATH(568,40897+4194304+8388608+16777216+262144,4341844,2097152,16384,0);
        TEST_PATH(569,40897+4194304+8388608+16777216+262144,675430484,0,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 35
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(570,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(571,40897+4194304+8388608+16777216+262144,675430484,4325376,16384,0);
        TEST_PATH(572,40897+4194304+8388608+16777216+262144,4341844,4325376,16384,0);
        TEST_PATH(573,40897+4194304+8388608+16777216+262144,809648212,4325376,16384,0);
        TEST_PATH(574,40897+4194304+8388608+16777216+262144,675430482,4325376,16384,0);
        TEST_PATH(575,40897+4194304+8388608+16777216+262144,675430484,4194304,16384,0);
        TEST_PATH(576,40897+4194304+8388608+16777216+262144,675430484,0,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 36
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(577,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(578,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(579,40897+4194304+8388608+16777216+262144,675430484,0,16384,0);
        TEST_PATH(580,40897+4194304+8388608+16777216+262144,675430484,4325376,16384,0);
        TEST_PATH(581,40897+4194304+8388608+16777216+262144,675430484,4194304,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 37
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(582,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(583,40897+4194304+8388608+16777216+262144,675430484,8519680,16384,0);
        TEST_PATH(584,40897+4194304+8388608+16777216+262144,675430482,8519680,16384,0);
        TEST_PATH(585,40897+4194304+8388608+16777216+262144,675430480,8519680,16384,0);
        TEST_PATH(586,40897+4194304+8388608+16777216+262144,675430484,16908288,16384,0);
        TEST_PATH(587,40897+4194304+8388608+16777216+262144,675430482,16908288,16384,0);
        TEST_PATH(588,40897+4194304+8388608+16777216+262144,675430480,16908288,16384,0);
        TEST_PATH(589,40897+4194304+8388608+16777216+262144,675430484,25296896,16384,0);
        TEST_PATH(590,40897+4194304+8388608+16777216+262144,675430482,25296896,16384,0);
        TEST_PATH(591,40897+4194304+8388608+16777216+262144,675430480,25296896,16384,0);
        TEST_PATH(592,40897+4194304+8388608+16777216+262144,675954772,131072,16384,0);
        TEST_PATH(593,40897+4194304+8388608+16777216+262144,675954772,8519680,16384,0);
        TEST_PATH(594,40897+4194304+8388608+16777216+262144,675954772,16908288,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 38
    #define TEST_GROUP(ID,W,X,K,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,K,M,0,TUNE,PATH><<<dim3(4096/(W*X),4),W*64,LDS,stream>>>(a);break
        TEST_GROUP(595,4,2,128,29663169,675430484,131072,16384);
        TEST_GROUP(596,4,2,64,303041,675430484,131072,16384);
        TEST_GROUP(597,4,2,64,29663169,675430484,131072,8192);
        TEST_GROUP(598,4,2,64,303041,675430482,131072,16384);
        TEST_GROUP(599,4,2,64,29663169,675430482,131072,8192);
        TEST_GROUP(600,4,1,64,303041,675430484,131072,16384);
        TEST_GROUP(601,4,1,64,29663169,675430484,131072,8192);
        TEST_GROUP(602,4,1,64,303041,675430482,131072,16384);
        TEST_GROUP(603,4,1,64,29663169,675430482,131072,8192);
        TEST_GROUP(604,8,1,64,303041,675430484,131072,16384);
        TEST_GROUP(605,8,1,64,29663169,675430484,131072,8192);
        TEST_GROUP(606,8,1,64,303041,675430482,131072,16384);
        TEST_GROUP(607,8,1,64,29663169,675430482,131072,8192);
    #undef TEST_GROUP
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 39
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(608,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(609,40897+4194304+8388608+16777216+262144,675430484,33685504,16384,0);
        TEST_PATH(610,40897+4194304+8388608+16777216+262144,675430484,33554432,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 40
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(611,40897+4194304+8388608+16777216+262144,675430482,8519680,16384,0);
        TEST_PATH(612,40897+4194304+8388608+16777216+262144,675430482,75628544,16384,0);
        TEST_PATH(613,40897+4194304+8388608+16777216+262144,675430482,142737408,16384,0);
        TEST_PATH(614,40897+4194304+8388608+16777216+262144,675430482,209846272,16384,0);
        TEST_PATH(615,40897+4194304+8388608+16777216+262144,675430484,8519680,16384,0);
        TEST_PATH(616,40897+4194304+8388608+16777216+262144,675430484,75628544,16384,0);
        TEST_PATH(617,40897+4194304+8388608+16777216+262144,675430484,142737408,16384,0);
        TEST_PATH(618,40897+4194304+8388608+16777216+262144,675430484,209846272,16384,0);
        TEST_PATH(619,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(620,40897+4194304+8388608+16777216+262144,675430484,67239936,16384,0);
        TEST_PATH(621,40897+4194304+8388608+16777216+262144,675430484,134348800,16384,0);
        TEST_PATH(622,40897+4194304+8388608+16777216+262144,675430484,201457664,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 41
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(623,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(624,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(625,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(626,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(627,40897+4194304+8388608+16777216+262144,675430484,131072,16384,0);
        TEST_PATH(628,40897+4194304+8388608+16777216+262144,675430482,42074112,16384,0);
        TEST_PATH(629,40897+4194304+8388608+16777216+262144,675430482,42074112,16384,0);
        TEST_PATH(630,40897+4194304+8388608+16777216+262144,675430482,41943040,16384,0);
        TEST_PATH(631,40897+4194304+8388608+16777216+262144,675430482,41943040,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 42
    #define TEST_GROUP(ID,W,X,K,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,K,M,0,TUNE,PATH><<<dim3(4096/(W*X),4),W*64,LDS,stream>>>(a);break
        TEST_GROUP(632,4,2,128,29663169,675430484,0,16384);
        TEST_GROUP(633,4,2,128,29663169,675430484,0,32768);
        TEST_GROUP(634,4,2,128,29663169,675430484,268435456,32768);
        TEST_GROUP(635,4,2,128,29663169,675430484,131072,16384);
        TEST_GROUP(636,4,2,128,29663169,675430484,131072,32768);
        TEST_GROUP(637,4,2,128,29663169,675430484,268566528,32768);
        TEST_GROUP(638,4,2,64,29663169,675430484,0,8192);
        TEST_GROUP(639,4,2,64,29663169,675430484,0,16384);
        TEST_GROUP(640,4,2,64,29663169,675430484,268435456,16384);
        TEST_GROUP(641,4,2,64,29663169,675430484,131072,8192);
        TEST_GROUP(642,4,2,64,29663169,675430484,131072,16384);
        TEST_GROUP(643,4,2,64,29663169,675430484,268566528,16384);
    #undef TEST_GROUP
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 43
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(644,40897+4194304+8388608+16777216+262144,675430482,42074112,16384,0);
        TEST_PATH(645,40897+4194304+8388608+16777216+262144,675430482,109182976,16384,0);
        TEST_PATH(646,40897+4194304+8388608+16777216+262144,675430483,42074112,16384,0);
        TEST_PATH(647,40897+4194304+8388608+16777216+262144,675430483,109182976,16384,0);
        TEST_PATH(648,40897+4194304+8388608+16777216+262144,675430485,42074112,16384,0);
        TEST_PATH(649,40897+4194304+8388608+16777216+262144,675430485,109182976,16384,0);
        TEST_PATH(650,40897+4194304+8388608+16777216+262144,675430481,109182976,16384,0);
        TEST_PATH(651,40897+4194304+8388608+16777216+262144,675430485,100794368,16384,0);
        TEST_PATH(652,40897+4194304+8388608+16777216+262144,675430483,100794368,16384,0);
        TEST_PATH(653,40897+4194304+8388608+16777216+262144,675430483,176291840,16384,0);
        TEST_PATH(654,40897+4194304+8388608+16777216+262144,675430483,109051904,16384,0);
        TEST_PATH(655,40897+4194304+8388608+16777216+262144,675430485,109051904,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 44
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(656,40897+4194304+8388608+16777216+262144,675430482,109182976,16384,0);
        TEST_PATH(657,40897+4194304+8388608+16777216+262144,675430482,646053888,16384,0);
        TEST_PATH(658,40897+4194304+8388608+16777216+262144,675430482,1182924800,16384,0);
        TEST_PATH(659,40897+4194304+8388608+16777216+262144,675430482,1719795712,16384,0);
        TEST_PATH(660,40897+4194304+8388608+16777216+262144,675430480,646053888,16384,0);
        TEST_PATH(661,40897+4194304+8388608+16777216+262144,675430480,1719795712,16384,0);
        TEST_PATH(662,40897+4194304+8388608+16777216+262144,675430483,109182976,16384,0);
        TEST_PATH(663,40897+4194304+8388608+16777216+262144,675430483,646053888,16384,0);
        TEST_PATH(664,40897+4194304+8388608+16777216+262144,675430483,1182924800,16384,0);
        TEST_PATH(665,40897+4194304+8388608+16777216+262144,675430483,1719795712,16384,0);
        TEST_PATH(666,40897+4194304+8388608+16777216+262144,675430481,646053888,16384,0);
        TEST_PATH(667,40897+4194304+8388608+16777216+262144,675430481,1719795712,16384,0);
        TEST_PATH(668,40897+4194304+8388608+16777216+262144,675430485,646053888,16384,0);
        TEST_PATH(669,40897+4194304+8388608+16777216+262144,675430485,1719795712,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 45
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(670,40897+4194304+8388608+16777216+262144,675430482,109184000,16384,0);
        TEST_PATH(671,40897+4194304+8388608+16777216+262144,675430482,646054912,16384,0);
        TEST_PATH(672,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(673,40897+4194304+8388608+16777216+262144,675430482,1719796736,16384,0);
        TEST_PATH(674,40897+4194304+8388608+16777216+262144,675430480,646054912,16384,0);
        TEST_PATH(675,40897+4194304+8388608+16777216+262144,675430480,1719796736,16384,0);
        TEST_PATH(676,40897+4194304+8388608+16777216+262144,675430483,109184000,16384,0);
        TEST_PATH(677,40897+4194304+8388608+16777216+262144,675430483,646054912,16384,0);
        TEST_PATH(678,40897+4194304+8388608+16777216+262144,675430483,1182925824,16384,0);
        TEST_PATH(679,40897+4194304+8388608+16777216+262144,675430483,1719796736,16384,0);
        TEST_PATH(680,40897+4194304+8388608+16777216+262144,675430481,646054912,16384,0);
        TEST_PATH(681,40897+4194304+8388608+16777216+262144,675430481,1719796736,16384,0);
        TEST_PATH(682,40897+4194304+8388608+16777216+262144,675430485,646054912,16384,0);
        TEST_PATH(683,40897+4194304+8388608+16777216+262144,675430485,1719796736,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 46
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(684,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(685,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,1);
        TEST_PATH(686,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,2);
        TEST_PATH(687,40897+4194304+8388608+16777216+262144,675430480,1115816960,16384,0);
        TEST_PATH(688,40897+4194304+8388608+16777216+262144,675430480,1182925824,16384,0);
        TEST_PATH(689,40897+4194304+8388608+16777216+262144,675430480,1250034688,16384,0);
        TEST_PATH(690,40897+4194304+8388608+16777216+262144,675430480,1317143552,16384,0);
        TEST_PATH(691,40897+4194304+8388608+16777216+262144,675430482,1115816960,16384,0);
        TEST_PATH(692,40897+4194304+8388608+16777216+262144,675430482,1250034688,16384,0);
        TEST_PATH(693,40897+4194304+8388608+16777216+262144,675430482,1317143552,16384,0);
        TEST_PATH(694,40897+4194304+8388608+16777216+262144,675430484,1115816960,16384,0);
        TEST_PATH(695,40897+4194304+8388608+16777216+262144,675430484,1182925824,16384,0);
        TEST_PATH(696,40897+4194304+8388608+16777216+262144,675430484,1250034688,16384,0);
        TEST_PATH(697,40897+4194304+8388608+16777216+262144,675430484,1317143552,16384,0);
        TEST_PATH(698,40897+4194304+8388608+16777216+262144,675692626,1182925824,16384,0);
        TEST_PATH(699,40897+4194304+8388608+16777216+262144,675954770,1182925824,16384,0);
        TEST_PATH(700,40897+4194304+8388608+16777216+262144,675692628,1182925824,16384,0);
        TEST_PATH(701,40897+4194304+8388608+16777216+262144,675954772,1182925824,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 47
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(702,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(703,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(704,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(705,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(706,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(707,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(708,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(709,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(710,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(711,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(712,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(713,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(714,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 48
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(715,40897+4194304+8388608+16777216+262144,675430482,1182925824,16384,0);
        TEST_PATH(716,40897+4194304+8388608+16777216+262144+6,675430482,1182925824,16384,0);
        TEST_PATH(717,40897+4194304+8388608+16777216+262144+6,675430610,1182925824,16384,0);
        TEST_PATH(718,40897+4194304+8388608+16777216+262144+6,675430738,1182925824,16384,0);
        TEST_PATH(719,40897+4194304+8388608+16777216+262144+6,675430866,1182925824,16384,0);
        TEST_PATH(720,40897+4194304+8388608+16777216+262144+6,675430994,1182925824,16384,0);
        TEST_PATH(721,40897+4194304+8388608+16777216+262144+6,675431122,1182925824,16384,0);
        TEST_PATH(722,40897+4194304+8388608+16777216+262144+6,675431250,1182925824,16384,0);
        TEST_PATH(723,40897+4194304+8388608+16777216+262144+5,1749172306,1182925824,16384,0);
        TEST_PATH(724,40897+4194304+8388608+16777216+262144+5,1749172434,1182925824,16384,0);
        TEST_PATH(725,40897+4194304+8388608+16777216+262144+5,1749172562,1182925824,16384,0);
        TEST_PATH(726,40897+4194304+8388608+16777216+262144+5,1749172690,1182925824,16384,0);
        TEST_PATH(727,40897+4194304+8388608+16777216+262144+5,1749172818,1182925824,16384,0);
        TEST_PATH(728,40897+4194304+8388608+16777216+262144+5,1749172946,1182925824,16384,0);
        TEST_PATH(729,40897+4194304+8388608+16777216+262144+5,1749173074,1182925824,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 49
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(730,40897+4194304+8388608+16777216+262144+0,675430482,1182925824,16384,0);
        TEST_PATH(731,40897+4194304+8388608+16777216+262144+0,675430484,1182925824,16384,0);
        TEST_PATH(732,40897+4194304+8388608+16777216+262144+0,675430480,1182925824,16384,0);
        TEST_PATH(733,40897+4194304+8388608+16777216+262144+536870912,675430482,1182925824,16384,0);
        TEST_PATH(734,40897+4194304+8388608+16777216+262144+536870912,675430484,1182925824,16384,0);
        TEST_PATH(735,40897+4194304+8388608+16777216+262144+536870912,675430480,1182925824,16384,0);
        TEST_PATH(736,40897+4194304+8388608+16777216+262144+1073741824,675430482,1182925824,16384,0);
        TEST_PATH(737,40897+4194304+8388608+16777216+262144+1073741824,675430484,1182925824,16384,0);
        TEST_PATH(738,40897+4194304+8388608+16777216+262144+1073741824,675430480,1182925824,16384,0);
        TEST_PATH(739,40897+4194304+8388608+16777216+262144+1610612736,675430482,1182925824,16384,0);
        TEST_PATH(740,40897+4194304+8388608+16777216+262144+1610612736,675430484,1182925824,16384,0);
        TEST_PATH(741,40897+4194304+8388608+16777216+262144+1610612736,675430480,1182925824,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 50
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(742,40897+4194304+8388608+16777216+262144+536870912,675430482,1182925824,16384,0);
        TEST_PATH(743,40897+4194304+8388608+16777216+262144+536870912+6,675430482,1182925824,16384,0);
        TEST_PATH(744,40897+4194304+8388608+16777216+262144+536870912+6,675430610,1182925824,16384,0);
        TEST_PATH(745,40897+4194304+8388608+16777216+262144+536870912+6,675430738,1182925824,16384,0);
        TEST_PATH(746,40897+4194304+8388608+16777216+262144+536870912+6,675430866,1182925824,16384,0);
        TEST_PATH(747,40897+4194304+8388608+16777216+262144+536870912+6,675430994,1182925824,16384,0);
        TEST_PATH(748,40897+4194304+8388608+16777216+262144+536870912+6,675431122,1182925824,16384,0);
        TEST_PATH(749,40897+4194304+8388608+16777216+262144+536870912+6,675431250,1182925824,16384,0);
        TEST_PATH(750,40897+4194304+8388608+16777216+262144+536870912+5,1749172306,1182925824,16384,0);
        TEST_PATH(751,40897+4194304+8388608+16777216+262144+536870912+5,1749172434,1182925824,16384,0);
        TEST_PATH(752,40897+4194304+8388608+16777216+262144+536870912+5,1749172562,1182925824,16384,0);
        TEST_PATH(753,40897+4194304+8388608+16777216+262144+536870912+5,1749172690,1182925824,16384,0);
        TEST_PATH(754,40897+4194304+8388608+16777216+262144+536870912+5,1749172818,1182925824,16384,0);
        TEST_PATH(755,40897+4194304+8388608+16777216+262144+536870912+5,1749172946,1182925824,16384,0);
        TEST_PATH(756,40897+4194304+8388608+16777216+262144+536870912+5,1749173074,1182925824,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 51
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(757,40897+4194304+8388608+16777216+262144+536870912+6,675430482,1182925824,16384,0);
        TEST_PATH(758,40897+4194304+8388608+16777216+262144+536870912+6,4341842,1182925824,16384,0);
        TEST_PATH(759,40897+4194304+8388608+16777216+262144+536870912+6,138559570,1182925824,16384,0);
        TEST_PATH(760,40897+4194304+8388608+16777216+262144+536870912+6,272777298,1182925824,16384,0);
        TEST_PATH(761,40897+4194304+8388608+16777216+262144+536870912+6,406995026,1182925824,16384,0);
        TEST_PATH(762,40897+4194304+8388608+16777216+262144+536870912+6,541212754,1182925824,16384,0);
        TEST_PATH(763,40897+4194304+8388608+16777216+262144+536870912+6,809648210,1182925824,16384,0);
        TEST_PATH(764,40897+4194304+8388608+16777216+262144+536870912+6,943865938,1182925824,16384,0);
        TEST_PATH(765,40897+4194304+8388608+16777216+262144+536870912+6,675430994,1182925824,16384,0);
        TEST_PATH(766,40897+4194304+8388608+16777216+262144+536870912+6,4342354,1182925824,16384,0);
        TEST_PATH(767,40897+4194304+8388608+16777216+262144+536870912+6,138560082,1182925824,16384,0);
        TEST_PATH(768,40897+4194304+8388608+16777216+262144+536870912+6,272777810,1182925824,16384,0);
        TEST_PATH(769,40897+4194304+8388608+16777216+262144+536870912+6,406995538,1182925824,16384,0);
        TEST_PATH(770,40897+4194304+8388608+16777216+262144+536870912+6,541213266,1182925824,16384,0);
        TEST_PATH(771,40897+4194304+8388608+16777216+262144+536870912+6,809648722,1182925824,16384,0);
        TEST_PATH(772,40897+4194304+8388608+16777216+262144+536870912+6,943866450,1182925824,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 52
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(773,40897+4194304+8388608+16777216+262144+536870912+6,675430482,1182925824,16384,0);
        TEST_PATH(774,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384,0);
        TEST_PATH(775,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384,0);
        TEST_PATH(776,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384,0);
        TEST_PATH(777,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384,0);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 53
    #define TEST_PATH(ID,M,TUNE,PATH,LDS,OBS) case ID: bwpv::block127<4,2,128,M,OBS,TUNE,PATH><<<dim3(512,4),256,LDS,stream>>>(a);break
        TEST_PATH(778,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384,0);
        TEST_PATH(779,40897+4194304+8388608+16777216+262144+536870912+6+8+33554432,675430482,1182925824,16384,0);
        TEST_PATH(780,40897+4194304+8388608+16777216+262144+536870912+6+8+67108864,675430482,1182925824,16384,0);
        TEST_PATH(781,40897+4194304+8388608+16777216+262144+536870912+6+8+100663296,675430482,1182925824,16384,0);
        TEST_PATH(782,40897+4194304+8388608+16777216+262144+536870912+6+8+134217728,675430482,1182925824,16384,0);
        TEST_PATH(783,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,16384,0);
        TEST_PATH(784,40897+4194304+8388608+16777216+262144+536870912+6+8+268435456,675430482,1182925824,16384,0);
        TEST_PATH(785,40897+4194304+8388608+16777216+262144+536870912+6+8+301989888,675430482,1182925824,16384,0);
        TEST_PATH(786,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384,1);
        TEST_PATH(787,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384,2);
    #undef TEST_PATH
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 54
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(788,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,16384);
        BW_GEOM(789,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1182925824,16384);
        BW_GEOM(790,8,1,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,16384);
        BW_GEOM(791,8,1,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1182925824,16384);
        BW_GEOM(792,4,1,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,16384);
        BW_GEOM(793,4,1,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1182925824,16384);
        BW_GEOM(794,4,2,64,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,8192);
        BW_GEOM(795,4,2,64,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1182925824,8192);
        BW_GEOM(796,8,1,64,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,8192);
        BW_GEOM(797,8,1,64,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1182925824,8192);
        BW_GEOM(798,4,1,64,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,8192);
        BW_GEOM(799,4,1,64,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1182925824,8192);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 55
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(800,8,1,64,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,8192);
        BW_GEOM(801,8,1,64,40897+4194304+8388608+16777216+262144+536870912+6+8,4341842,1182925824,8192);
        BW_GEOM(802,8,1,64,40897+4194304+8388608+16777216+262144+536870912+8,4341842,1182925824,8192);
        BW_GEOM(803,8,1,64,40897+4194304+8388608+16777216+262144+536870912+6+8,4341842,1115816960,8192);
        BW_GEOM(804,8,1,64,40897+4194304+8388608+16777216+262144+536870912+8,4341840,1115816960,8192);
        BW_GEOM(805,8,1,64,40897+4194304+8388608+16777216+262144+536870912+8,4341840,1107428352,8192);
        BW_GEOM(806,8,1,128,40897+4194304+8388608+16777216+262144+536870912+6+8,675430482,1182925824,16384);
        BW_GEOM(807,8,1,128,40897+4194304+8388608+16777216+262144+536870912+6+8,4341842,1182925824,16384);
        BW_GEOM(808,8,1,128,40897+4194304+8388608+16777216+262144+536870912+8,4341842,1182925824,16384);
        BW_GEOM(809,8,1,128,40897+4194304+8388608+16777216+262144+536870912+6+8,4341842,1115816960,16384);
        BW_GEOM(810,8,1,128,40897+4194304+8388608+16777216+262144+536870912+8,4341840,1115816960,16384);
        BW_GEOM(811,8,1,128,40897+4194304+8388608+16777216+262144+536870912+8,4341840,1107428352,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 56
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(812,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,16384);
        BW_GEOM(813,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160,675430482,1182925824,16384);
        BW_GEOM(814,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160+65536,675430482,1182925824,16384);
        BW_GEOM(815,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160+65536,675430482,1174537216,16384);
        BW_GEOM(816,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-4194304+131072,675430482,109184000,16384);
        BW_GEOM(817,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160-4194304+131072,675430482,109184000,16384);
        BW_GEOM(818,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160-4194304+196608,675430482,109184000,0);
        BW_GEOM(819,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160-4194304+196608,675430482,100795392,0);
        BW_GEOM(820,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,109184000,16384);
        BW_GEOM(821,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1719796736,16384);
        BW_GEOM(822,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-4194304+131072,675430482,100795392,16384);
        BW_GEOM(823,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160+65536-16777216,675430482,1182925824,16384);
        BW_GEOM(824,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160-4194304+196608+524288,675430482,109184000,0);
        BW_GEOM(825,4,2,128,40897+4194304+8388608+16777216+262144+536870912+8+167772160+65536+524288,675430482,1182925824,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 57
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(826,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1182925824,16384);
        BW_GEOM(827,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(828,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
        BW_GEOM(829,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1185022976,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 58
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(830,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(831,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185088512,16384);
        BW_GEOM(832,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
        BW_GEOM(833,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185088512,16384);
        BW_GEOM(834,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1185022976,16384);
        BW_GEOM(835,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341842,1185088512,16384);
        BW_GEOM(836,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341844,1185022976,16384);
        BW_GEOM(837,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,4341844,1185088512,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 59
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(838,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(839,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185025024,16384);
        BW_GEOM(840,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185027072,16384);
        BW_GEOM(841,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185029120,16384);
        BW_GEOM(842,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185031168,16384);
        BW_GEOM(843,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185033216,16384);
        BW_GEOM(844,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185035264,16384);
        BW_GEOM(845,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185037312,16384);
        BW_GEOM(846,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
        BW_GEOM(847,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185025024,16384);
        BW_GEOM(848,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185027072,16384);
        BW_GEOM(849,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185029120,16384);
        BW_GEOM(850,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185031168,16384);
        BW_GEOM(851,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185033216,16384);
        BW_GEOM(852,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185035264,16384);
        BW_GEOM(853,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185037312,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 60
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(854,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(855,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430450,1185022976,16384);
        BW_GEOM(856,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430514,1185022976,16384);
        BW_GEOM(857,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430418,1185022976,16384);
        BW_GEOM(858,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430466,1185022976,16384);
        BW_GEOM(859,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-32768,675430466,1185022976,16384);
        BW_GEOM(860,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-16384,675430466,1185022976,16384);
        BW_GEOM(861,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-2048,675430466,1185022976,16384);
        BW_GEOM(862,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
        BW_GEOM(863,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430452,1185022976,16384);
        BW_GEOM(864,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430516,1185022976,16384);
        BW_GEOM(865,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430420,1185022976,16384);
        BW_GEOM(866,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430468,1185022976,16384);
        BW_GEOM(867,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-32768,675430468,1185022976,16384);
        BW_GEOM(868,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-16384,675430468,1185022976,16384);
        BW_GEOM(869,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-2048,675430468,1185022976,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 61
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(870,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(871,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(872,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
        BW_GEOM(873,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 62
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(874,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(875,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185035264,16384);
        BW_GEOM(876,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430450,1185035264,16384);
        BW_GEOM(877,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430514,1185035264,16384);
        BW_GEOM(878,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185033216,16384);
        BW_GEOM(879,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430452,1185022976,16384);
        BW_GEOM(880,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430516,1185022976,16384);
        BW_GEOM(881,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
        BW_GEOM(882,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-16384,675430468,1185022976,16384);
        BW_GEOM(883,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-2048-4096,675430468,1185022976,16384);
        BW_GEOM(884,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-2048-4096,675430466,1185035264,16384);
        BW_GEOM(885,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-2048-4096,675430466,1185022976,16384);
        BW_GEOM(886,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-4096,675430482,1185035264,16384);
        BW_GEOM(887,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160-4096,675430484,1185022976,16384);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 63
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(888,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(889,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185039360,32768);
        BW_GEOM(890,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185072128,32768);
        BW_GEOM(891,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185203200,32768);
        BW_GEOM(892,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185334272,32768);
        BW_GEOM(893,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185465344,32768);
        BW_GEOM(894,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185022976,16384);
        BW_GEOM(895,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185039360,32768);
        BW_GEOM(896,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185072128,32768);
        BW_GEOM(897,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430484,1185334272,32768);
        BW_GEOM(898,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185035264,16384);
        BW_GEOM(899,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185084416,32768);
        BW_GEOM(900,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185215488,32768);
        BW_GEOM(901,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185346560,32768);
        BW_GEOM(902,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185477632,32768);
        BW_GEOM(903,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185344512,32768);
    #undef BW_GEOM
    #endif
    #if PV_FAMILY == 0 || PV_FAMILY == 64
    #define BW_GEOM(ID,W,X,T,M,TUNE,PATH,LDS) case ID: bwpv::block127<W,X,T,M,0,TUNE,PATH><<<dim3(65536/(W*X*16),4),64*W,LDS,stream>>>(a);break
        BW_GEOM(904,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185022976,16384);
        BW_GEOM(905,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185186816,16384);
        BW_GEOM(906,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185317888,16384);
        BW_GEOM(907,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185448960,16384);
        BW_GEOM(908,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185580032,16384);
        BW_GEOM(909,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185711104,16384);
        BW_GEOM(910,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185842176,16384);
        BW_GEOM(911,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185973248,16384);
        BW_GEOM(912,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186104320,16384);
        BW_GEOM(913,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186235392,16384);
        BW_GEOM(914,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186366464,16384);
        BW_GEOM(915,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186497536,16384);
        BW_GEOM(916,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185035264,16384);
        BW_GEOM(917,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185199104,16384);
        BW_GEOM(918,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185330176,16384);
        BW_GEOM(919,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185461248,16384);
        BW_GEOM(920,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185592320,16384);
        BW_GEOM(921,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185723392,16384);
        BW_GEOM(922,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185854464,16384);
        BW_GEOM(923,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1185985536,16384);
        BW_GEOM(924,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186116608,16384);
        BW_GEOM(925,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186247680,16384);
        BW_GEOM(926,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186378752,16384);
        BW_GEOM(927,4,2,128,40897+4194304+8388608+16777216+262144+536870912+6+8+167772160,675430482,1186509824,16384);
    #undef BW_GEOM
    #endif
        default: return hipErrorInvalidValue;
    }
    #undef TILE
    return hipGetLastError();
}
