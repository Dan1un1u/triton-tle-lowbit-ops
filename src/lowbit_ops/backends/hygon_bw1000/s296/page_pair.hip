// D111. Two packed INT8 pages, exact Decode geometry. Derived from the frozen
// attention_decode_fragment_mask.hip mode 5. The cache format never changes.
#include <hip/hip_runtime.h>
#include <du_mma.h>
#include <cstdint>

namespace {
using namespace du::dumma;
using QA = DUFragment<matrix_a, 16, 16, 32, signed char, row_major>;
using KB = DUFragment<matrix_b, 16, 16, 32, signed char, col_major>;
using CI = DUFragment<accumulator, 16, 16, 32, int>;
using PA = DUFragment<matrix_a, 16, 16, 16, __half, row_major>;
using VB = DUFragment<matrix_b, 16, 16, 16, __half, col_major>;
using CF = DUFragment<accumulator, 16, 16, 16, float>;
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));

struct Args {
    const int8_t *q, *k, *v;
    const float *qs, *ks, *vs;
    const int *table, *length;
    float *partial, *maximum, *mass;
    int pages, keys, splits, k_stride, v_stride, ks_stride, vs_stride;
    float scale;
};

template<typename T>
__device__ __forceinline__ T load_fragment(const int8_t* p) {
    T y;
    __builtin_memcpy(y.x, __builtin_assume_aligned(p, 8), 8);
    return y;
}

__device__ __forceinline__ VB expand(uint32_t x) {
    x ^= 0x80808080u;
    const auto b = __builtin_bit_cast(Half2, 0x64806480u);
    const auto a = __builtin_bit_cast(Half2, __builtin_amdgcn_perm(0x64646464u, x, 0x04010400u)) - b;
    const auto c = __builtin_bit_cast(Half2, __builtin_amdgcn_perm(0x64646464u, x, 0x04030402u)) - b;
    VB v;
    __builtin_memcpy(v.x, &a, 4);
    __builtin_memcpy(v.x+2, &c, 4);
    return v;
}

// Mode 0 keeps the old LDS and partial layout. 1 changes only the LDS bank
// mapping. 2 stores contiguous [column block,group,h,i] vectors for the merge.
// 3 shares the final work: wave 0 sends columns 4..7 and wave 1 sends 0..3.
// D116: each of the 16 lanes in a row uses the same 16 scales. Load
// every scale once per wave and broadcast with constant DS swizzles.
template<bool Compact> struct Scales {
    float one;
    const float *p;
    __device__ __forceinline__ Scales(const float* ptr, int h, int g): p(ptr) {
        if constexpr(Compact) one=p[(h/4*16+4*g+h%4)*4];
    }
    template<int J>
    __device__ __forceinline__ float at(int g) const {
        if constexpr(Compact)
            return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(
                        __builtin_bit_cast(int,one), 16 | (J<<5)));
        else return p[((J/4)*16+4*g+J%4)*4];
    }
    __device__ __forceinline__ float pick(int j,int g) const {
#define SLOT(N) case N: return at<N>(g);
        switch(j) {
            SLOT(0) SLOT(1) SLOT(2) SLOT(3) SLOT(4) SLOT(5) SLOT(6) SLOT(7)
            SLOT(8) SLOT(9) SLOT(10) SLOT(11) SLOT(12) SLOT(13) SLOT(14) SLOT(15)
        }
#undef SLOT
        __builtin_unreachable();
    }
};

// D147. A second specialization keeps both 64-key results in the
// same wave. Use identical masks, scale order and 128-key partials.
struct PageResult {
    float high, mass;
    float step=1.f;
    F4 result[8];
};

template<int Mode, int Unmask=0>
__device__ __forceinline__ PageResult visit(Args a, int kv, int split, int w) {
    const int lane=threadIdx.x%64, h=lane%16, g=lane/16;
    constexpr bool replicate = Mode==10 || Mode==13 || Mode>=14;
    const int qi=kv*8+(replicate?h%8:h), logical=2*split+w;
    const int id=logical<(a.keys+63)/64 ? a.table[logical] : -1;
    const bool mapped=unsigned(id)<unsigned(a.pages);
    const int p=mapped?id:0;
    const int valid=mapped?min(64,max(0, min(a.keys,*a.length)-logical*64)):0;
    const auto k=a.k+p*a.k_stride+kv*8192;
    const auto v=reinterpret_cast<const uint32_t*>(a.v+p*a.v_stride+kv*8192);
    const auto ks=a.ks+p*a.ks_stride+kv, vs=a.vs+p*a.vs_stride+kv;
    constexpr bool compact = Mode==5 || Mode>=7;
    constexpr int fetch = Mode==6||Mode==7 ? 8 :
                          (Mode==11||Mode==14||Mode==15||Mode==16||Mode==17||Mode==18) ? 1 : (Mode==12||Mode==19) ? 2 : 0;
    Scales<compact> kstep(ks,h,g), vstep(vs,h,g);
    // Each lane owns exactly one scale. Apply validity at that source,
    // before a 16-way broadcast. Page 0 is a mapped address, but no
    // byte from it may contribute for a missing page.
    constexpr bool intpv = Mode>=31;
    constexpr bool mask_v = Mode>=15 && !intpv;
    constexpr bool source_k = Mode==16;
    constexpr bool tail_branch = Mode>=17 && !intpv;
    constexpr bool triple = Mode>=18 && !intpv;
    if constexpr(mask_v) {
        const bool live=h/4*16+4*g+h%4 < valid;
        if(!live) vstep.one=0.f;
        if constexpr(source_k) if(!live) kstep.one=-1.f;
    }
    uint32_t vb[fetch ? 4*fetch:1];
    if constexpr(fetch) {
        #pragma unroll
        for(int j=0;j<4*fetch;++j) vb[j]=v[(fetch==8?j:(j%4)*8+j/4)*64+lane];
        __builtin_amdgcn_sched_barrier(0);
    }
    const float qs=replicate||h<8?a.qs[qi]*a.scale:0.f;
    QA q[4];
    #pragma unroll
    for(int j=0; j<4; ++j) {
        if(replicate||h<8) q[j]=load_fragment<QA>(a.q+qi*128+j*32+g*8);
        else __builtin_memset(q[j].x,0,8);
    }
    float score[4][4], high=-INFINITY;
    #pragma unroll
    for(int t=0;t<4;++t) {
        CI dot;
        du_fill_fragment(dot,0);
        #pragma unroll
        for(int j=0;j<4;++j) {
            KB b=load_fragment<KB>(k+((t*4+j)*64+lane)*8);
            du_mma_sync(dot,q[j],b,dot);
        }
        #pragma unroll
        for(int i=0;i<4;++i) {
            int u=t*16+4*g+i;
            if constexpr(source_k) {
                float step=kstep.pick(t*4+i,g);
                float unmasked=float(dot.x[i])*(qs*step);
                score[t][i]=(step<0.f)?-INFINITY:unmasked;
                high=fmaxf(high,score[t][i]);
            } else if constexpr(Unmask & 1) {
                // D250. Every participating lane supplies a broadcast before
                // the validity predicate. Do not move this into the ternary.
                float step=kstep.pick(t*4+i,g);
                asm volatile("" : "+v"(step));
                float s=float(dot.x[i])*(qs*step);
                if constexpr(Unmask&4) asm volatile("" : "+v"(s));
                float x=(u<valid)?s:-INFINITY;
                score[t][i]=x;
                high=fmaxf(high,x);
            } else if constexpr(tail_branch) {
                score[t][i]=float(dot.x[i])*(qs*kstep.pick(t*4+i,g));
            } else {
                float x=u<valid?float(dot.x[i])*(qs*kstep.pick(t*4+i,g)):-INFINITY;
                score[t][i]=x;
                high=fmaxf(high,x);
            }
        }
    }
    if constexpr(tail_branch) {
        // One wave owns a page. Only a partial or unmapped page needs
        // per-column mask tests, the query count stays dynamic in graph.
        if(valid!=64) {
            #pragma unroll
            for (int i=0;i<16;++i)
                if((i/4)*16+4*g+i%4>=valid) score[i/4][i%4]=-INFINITY;
        }
        #pragma unroll
        for (int t=0;t<4;++t) {
            if constexpr(triple) {
                float tmp;
                asm("v_max3_f32 %0, %1, %2, %3":"=v"(tmp):"v"(score[t][0]),"v"(score[t][1]),"v"(score[t][2]));
                asm("v_max3_f32 %0, %1, %2, %3":"=v"(high):"v"(high),"v"(tmp),"v"(score[t][3]));
            } else {
                #pragma unroll
                for(int i=0;i<4;++i) high=fmaxf(high,score[t][i]);
            }
        }
    }
    high=fmaxf(high,__shfl_xor(high,16,64));
    high=fmaxf(high,__shfl_xor(high,32,64));
    float safe=high==-INFINITY?0.f:high;
    if constexpr(intpv) {
        // One physical page serves eight query heads. A 16-row MMAC has
        // eight otherwise unused output rows. Replicate Q and compute
        // the high digit in rows [0,8), the rounding residual in [8,16).
        // The two 16-key panels share the same within-lane permutation
        // on both operands so V is read in its original packed layout.
        constexpr bool two=Mode!=31;
        constexpr int radix=Mode>=35?256:Mode==33?128:254;
        constexpr bool late=Mode==34 || Mode==36 || Mode==37;
        constexpr bool bias=Mode==37;
        // Even the worst signed product sum fits in the unit-ULP binade.
        static_assert(64*128*128<(1<<22));
        float mass=0.f, peak=1.e-28f;
        #pragma unroll
        for(int t=0;t<4;++t) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                int u=t*16+4*g+i;
                float x=__builtin_amdgcn_exp2f(score[t][i]-safe);
                mass+=x;
                float value=x*((u<valid)?vstep.pick(t*4+i,g):0.f);
                peak=fmaxf(peak,value);
                score[t][i]=value;
            }
        }
        peak=fmaxf(peak,__shfl_xor(peak,16,64));
        peak=fmaxf(peak,__shfl_xor(peak,32,64));
        mass+=__shfl_xor(mass,16,64);
        mass+=__shfl_xor(mass,32,64);
        const float inverse=127.f/peak;
        const float restore=peak*(1.f/(127*(two?radix:1)));
        QA digits[2];
        if constexpr(Mode>=35) {
            // One RNE for BOTH signed digits. Let n=round(256*z).
            // Bytes of n+128 give floor((n+128)/256) and a low byte
            // with its sign bit inverted. 127*256+128 < 0x8000.
            const uint32_t select=h<8?0x0501u:0x0400u;
            const uint32_t sign=h<8?0u:0x80808080u;
            uint32_t packs[4];
            #pragma unroll
            for(int t=0;t<4;++t) {
                uint32_t codes[4];
                #pragma unroll
                for(int i=0;i<4;++i) {
                    float q=__builtin_fmaf(score[t][i],inverse*256.f,12582912.f+128.f);
                    codes[i]=__float_as_uint(q);
                }
                uint32_t u=__builtin_amdgcn_perm(codes[1],codes[0],select);
                uint32_t w=__builtin_amdgcn_perm(codes[3],codes[2],select);
                packs[t]=__builtin_amdgcn_perm(w,u,0x05040100u)^sign;
            }
            __builtin_memcpy(digits[0].x,packs,8);
            __builtin_memcpy(digits[1].x,packs+2,8);
        } else {
            unsigned char packed_bytes[2][8];
            #pragma unroll
            for(int t=0;t<4;++t) {
                #pragma unroll
                for(int i=0;i<4;++i) {
                    float z=score[t][i]*inverse;
                    float rounded=z+12582912.f;
                    float encoded=rounded;
                    if constexpr(two) {
                        float low=(z-(rounded-12582912.f))*float(radix);
                        encoded=h<8?rounded:low+12582912.f;
                    }
                    packed_bytes[t/2][(t%2)*4+i]=__float_as_uint(encoded)&255u;
                }
            }
            __builtin_memcpy(digits[0].x,packed_bytes[0],8);
            __builtin_memcpy(digits[1].x,packed_bytes[1],8);
        }
        PageResult out;
        if constexpr(late) out.step=restore*(h<8?float(radix):1.f);
        out.high=high;
        out.mass=mass;
        #pragma unroll
        for(int c=0;c<8;++c) {
            CI dot;
            du_fill_fragment(dot,bias?0x4b400000:0);
            #pragma unroll
            for(int t=0;t<2;++t) {
                KB b;
                uint32_t vv[2]={v[(16*t+c)*64+lane],v[(16*t+8+c)*64+lane]};
                __builtin_memcpy(b.x,vv,8);
                du_mma_sync(dot,digits[t],b,dot);
            }
            #pragma unroll
            for(int i=0;i<4;++i) {
                int d=dot.x[i];
                if constexpr(late) {
                    out.result[c][i]=bias?__int_as_float(d)-12582912.f:float(d);
                } else {
                    if constexpr(two) d=d*radix+__shfl_xor(d,8,64);
                    out.result[c][i]=float(d)*restore;
                }
            }
        }
        return out;
    }
    PA y[4];
    float mass=0.f;
    #pragma unroll
    for(int t=0;t<4;++t) {
        #pragma unroll
        for(int i=0;i<4;++i) {
            int u=t*16+4*g+i;
            float x=__builtin_amdgcn_exp2f(score[t][i]-safe);
            mass+=x;
            if constexpr(Unmask & 2) {
                float step=vstep.pick(t*4+i,g);
                asm volatile("" : "+v"(step));
                y[t].x[i]=__float2half_rn(x*(u<valid?step:0.f));
            } else {
                y[t].x[i]=__float2half_rn(x*((mask_v||u<valid)?vstep.pick(t*4+i,g):0.f));
            }
        }
    }
    mass+=__shfl_xor(mass,16,64);
    mass+=__shfl_xor(mass,32,64);
    PageResult out;
    out.high=high;
    out.mass=mass;
    #pragma unroll
    for(int c=0;c<8;++c) {
        CF dot;
        du_fill_fragment(dot,0.f);
        #pragma unroll
        for(int t=0;t<4;++t) {
            VB b=expand(c<fetch?vb[fetch==8?t*8+c:c*4+t]:v[(t*8+c)*64+lane]);
            du_mma_sync(dot,y[t],b,dot);
        }
        __builtin_memcpy(out.result+c,dot.x,16);
    }
    return out;
}

template<int Mode>
__device__ __forceinline__ void do_pair(Args a) {
    constexpr bool packed = Mode>=2;
    constexpr bool dual = Mode==3;
    const int w=threadIdx.x/64, lane=threadIdx.x%64, h=lane%16, g=lane/16;
    // Adjacent workgroups can visit the same physical page pair across
    // heads instead of different pages at a fixed 32 KiB plane stride.
    // The output index is always the original logical split and KV head.
    const int linear=blockIdx.y*a.splits+blockIdx.x;
    constexpr bool contiguous = Mode==9 || Mode==13;
    const int split=contiguous?linear/4:int(blockIdx.x);
    const int kv=contiguous?linear%4:Mode==8?(int(blockIdx.y)^(split&3)):int(blockIdx.y);
    const int qi=kv*8+h;
    const PageResult out=visit<Mode>(a,kv,split,w);
    const float high=out.high, mass=out.mass;
    const F4* result=out.result;
    __shared__ F4 other[256];
    __shared__ float peaks[dual?2:1][8], norms[8];
    const int column=g*8+h;
    const int packet=kv*a.splits+split;
    const int dest=packed?packet*8+h:qi*a.splits+split;
    auto word=[&](int c,int i) {
        return (Mode==0)?h*128+c*16+i*4+g:(c*4+i)*32+column;
    };
    if(h<8 && (dual || w==1)) {
        if(g==0) {
            peaks[dual?w:0][h]=high;
            if(w==1) norms[h]=mass;
        }
        #pragma unroll
        for(int j=0;j<(dual?4:8);++j) {
            int c=j+(dual?4*(1-w):0);
            if constexpr(packed) other[c*32+column]=result[c];
            else {
                #pragma unroll
                for(int i=0;i<4;++i) reinterpret_cast<float*>(other)[word(c,i)]=result[c][i];
            }
        }
    }
    __syncthreads();
    if(h<8 && (dual || w==0)) {
        const float first=dual?peaks[0][h]:high, second=peaks[dual?1:0][h];
        const float top=fmaxf(first,second), anchor=top==-INFINITY?0.f:top;
        const float l=__builtin_amdgcn_exp2f(first-anchor), r=__builtin_amdgcn_exp2f(second-anchor);
        if(w==0 && g==0) {
            a.maximum[dest]=top;
            a.mass[dest]=l*mass+r*norms[h];
        }
        #pragma unroll
        for(int j=0;j<(dual?4:8);++j) {
            int c=j+(dual?4*w:0);
            if constexpr(packed) {
                const F4 remote=other[c*32+column], local=result[c];
                const F4 z=(dual && w==1)?l*remote+r*local:l*local+r*remote;
                reinterpret_cast<F4*>(a.partial)[packet*256+c*32+column]=z;
            } else {
                #pragma unroll
                for(int i=0;i<4;++i)
                    a.partial[dest*128+c*16+4*i+g]=l*result[c][i]+r*reinterpret_cast<float*>(other)[word(c,i)];
            }
        }
    }
}

// Eliminate LDS transfer and the cross-wave barrier without changing
// multiplication precision or changing the rounding order of any partial.
// 23 and 24 differ only by an instruction scheduling fence between pages.
template<int Mode>
__global__ __launch_bounds__(Mode==29 ? 256 : (Mode==28 ? 128 : 64)) void page_pair_serial(Args a) {
    // D157. Linearize the four KV heads of one physical pair adjacent to
    // each other. Every wave is still independent, with the identical
    // 128-key partial. 27 changes only visit order, 28/29 also group the
    // waves for dispatch. 30 rotates the head at the original page stride.
    constexpr int slots=Mode==29 ? 4 : (Mode==28 ? 2 : 1);
    constexpr bool adjacent=Mode>=27 && Mode<=29;
    const int linear=int(blockIdx.x)*slots+threadIdx.x/64;
    int split=adjacent ? linear/4 : int(blockIdx.x);
    // D227. Reorder issuance only. Preserve the physical pages, the
    // logical reduction slots, and the partial or missing final pair.
    // For 256 full pairs both multiplication by an odd integer and the
    // quadratic b+2*b*b are permutations (their differences divide by
    // an odd factor modulo 256). No assumption about the page table.
    if constexpr(Mode>=38 && Mode<=40) {
        if(a.splits==257 && split<256) {
            if constexpr(Mode==38) split=(split*73)&255;
            if constexpr(Mode==39) split=(split+2*split*split)&255;
            if constexpr(Mode==40) split=((split&15)<<4)|(split>>4);
        }
    }
    const int kv=adjacent ? linear%4 : Mode==30 ? int(blockIdx.y)^(split&3) : int(blockIdx.y);
    const int h=threadIdx.x%16, g=threadIdx.x%64/16;
    // D249. Same physical pair selection as 43. First compare masking
    // vs duplicating Q in the eight unused MMAC rows. Then move reads
    // of 1, 2 or 8 V column fragments per K strip ahead of the QK work.
    constexpr int unmask=Mode==53?7:Mode>=50&&Mode<=52?Mode-49:0;
    constexpr int plan=Mode>=50&&Mode<=53 ? 10 : Mode==45 ? 10 : Mode==46 ? 14 : Mode==47 ? 11 :
                       Mode==48 ? 12 : Mode==49 ? 7 :
                       Mode>=31 && Mode<=37 ? Mode : Mode==21 ? 14 : Mode==22 ? 20 : 5;
    // D229. Stagger the first page inside each independent pair, leaving
    // the pair, cache, table and reduction slot untouched. At a 64 KiB
    // physical stride lockstep first-page reads otherwise share bit 16.
    // Both terms of a pair are rounded before addition (-ffp-contract=off).
    constexpr int flip_bit=Mode==41 ? 0 : Mode==42 ? 1 : Mode==43 ? 3 : 0;
    const int first=Mode>=45 && Mode<=53 ? ((split>>3)&1) :
                    Mode==44 ? ((split^(split>>3))&1) :
                    Mode>=41 && Mode<=43 ? ((split>>flip_bit)&1) : 0;
    auto left=visit<plan,unmask>(a,kv,split,first);
    if constexpr(Mode==24) __builtin_amdgcn_sched_barrier(0);
    auto right=visit<plan,unmask>(a,kv,split,first^1);
    constexpr bool late=Mode==34 || Mode==36 || Mode==37;
    if constexpr(!late) if(h>=8) return;
    const int packet=kv*a.splits+split;
    const float top=fmaxf(left.high,right.high), anchor=top==-INFINITY?0.f:top;
    const float l=__builtin_amdgcn_exp2f(left.high-anchor), r=__builtin_amdgcn_exp2f(right.high-anchor);
    if(g==0 && h<8) {
        a.maximum[packet*8+h]=top;
        a.mass[packet*8+h]=l*left.mass+r*right.mass;
    }
    #pragma unroll
    for(int c=0;c<8;++c) {
        F4 z=(l*left.step)*left.result[c]+(r*right.step)*right.result[c];
        if constexpr(late) {
            // Exchange the residual once per pair instead of once per page.
            #pragma unroll
            for(int i=0;i<4;++i) z[i]+=__shfl_xor(z[i],8,64);
        }
        // D152. The wave still writes one contiguous F4 per query head
        // per group. Contiguous 128/256-byte packets avoid having the
        // second kernel read a 4 KiB stride for every pair.
        constexpr int packets = Mode==25 ? 1 : Mode==26 ? 2 : 32;
        const int group=c*4+g;
        const int offset=((kv*(32/packets)+group/packets)*a.splits+split)*packets+group%packets;
        if(h<8) reinterpret_cast<F4*>(a.partial)[offset*8+h]=z;
    }
}

template<int Mode>
__global__ void page_pair(Args a) { do_pair<Mode>(a); }

template<int Mode>
__global__ __launch_bounds__(128) void page_pair128(Args a) { do_pair<Mode>(a); }
}

extern "C" int run_pair(
    const int8_t* q, const int8_t* k, const int8_t* v, const float* qs, const float* ks, const float* vs,
    const int* table, const int* length, float* partial, float* maximum, float* mass,
    int pages, int keys, int splits, int k_stride, int v_stride, int ks_stride, int vs_stride,
    float scale, hipStream_t stream, int page_group, int mode
) {
    if(page_group!=2 || splits!=(keys+127)/128) return hipErrorInvalidValue;
    const Args a{q,k,v,qs,ks,vs,table,length,partial,maximum,mass,pages,keys,splits,
                 k_stride,v_stride,ks_stride,vs_stride,scale};
    const dim3 grid(splits,4);
    switch(mode) {
#define MODE(N) case N: page_pair<N><<<grid,128,0,stream>>>(a); break;
        MODE(0) MODE(1) MODE(2) MODE(3)
#undef MODE
#define BOUNDED(N) case N: page_pair128<N><<<grid,128,0,stream>>>(a); break;
        BOUNDED(4) BOUNDED(5) BOUNDED(6) BOUNDED(7)
        BOUNDED(8) BOUNDED(9) BOUNDED(10) BOUNDED(11) BOUNDED(12) BOUNDED(13) BOUNDED(14)
        BOUNDED(15) BOUNDED(16) BOUNDED(17) BOUNDED(18) BOUNDED(19) BOUNDED(20)
#undef BOUNDED
#define SERIAL(N) case N: page_pair_serial<N><<<grid,64,0,stream>>>(a); break;
        SERIAL(21) SERIAL(22) SERIAL(23) SERIAL(24) SERIAL(25) SERIAL(26) SERIAL(30)
        SERIAL(31) SERIAL(32) SERIAL(33) SERIAL(34) SERIAL(35) SERIAL(36) SERIAL(37)
        SERIAL(38) SERIAL(39) SERIAL(40)
        SERIAL(41) SERIAL(42) SERIAL(43) SERIAL(44)
        SERIAL(45) SERIAL(46) SERIAL(47) SERIAL(48) SERIAL(49)
        SERIAL(50) SERIAL(51) SERIAL(52) SERIAL(53)
#undef SERIAL
        case 27: page_pair_serial<27><<<splits*4,64,0,stream>>>(a); break;
        case 28: page_pair_serial<28><<<splits*2,128,0,stream>>>(a); break;
        case 29: page_pair_serial<29><<<splits,256,0,stream>>>(a); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
