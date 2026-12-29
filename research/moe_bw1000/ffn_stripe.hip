// M52. gfx936 single-instruction LDS destination and red zones.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace stripe {
using V=unsigned __attribute__((ext_vector_type(4)));
using L=int __attribute__((address_space(3)));
template<int Width,bool Shuffle,bool Intrinsic>
__global__ __launch_bounds__(256) void probe(const unsigned *in,unsigned *out) {
    __shared__ unsigned scratch[2048];
    unsigned t=threadIdx.x, lane=t%64,wave=t/64;
    unsigned base=blockIdx.x*2048;
    for(unsigned i=t;i<2048;i+=256) scratch[i]=0xffffffffu;
    __syncthreads();
    uintptr_t a=reinterpret_cast<uintptr_t>(in+base);
    V resource={unsigned(a),unsigned(a>>32),2048*4,0x00027000};
    unsigned dst=__builtin_amdgcn_readfirstlane(
            unsigned(uintptr_t((L*)(scratch+wave*512+128))));
    unsigned select=Shuffle?(lane^((lane>>3)&3)):lane;
    unsigned address=4*((3-wave)*512+64+select*Width);
    #define MOVE(OP) asm volatile("s_mov_b32 m0, %0\n\ts_nop 1\n\t" OP " %1, %2, 0 offen lds\n\ts_waitcnt vmcnt(0)\n\ts_mov_b32 m0, -1"::"s"(dst),"v"(address),"s"(resource):"memory","m0")
    if constexpr(Intrinsic) {
        __builtin_amdgcn_raw_buffer_load_lds(resource,(L*)(scratch+wave*512+128),Width*4,address,0,0,0);
        asm volatile("s_waitcnt vmcnt(0)":::"memory");
    } else {
        if constexpr(Width==1) {MOVE("buffer_load_dword");}
        if constexpr(Width==2) {MOVE("buffer_load_dwordx2");}
        if constexpr(Width==4) {MOVE("buffer_load_dwordx4");}
    }
    #undef MOVE
    __syncthreads();
    for(unsigned i=t;i<2048;i+=256) out[base+i]=scratch[i];
    return;
}
}
extern "C" int ffn_stripe(hipStream_t s, int mode,const unsigned* a,unsigned* b) {
    using namespace stripe;
    #define RUN(K,S) case K+10*S:probe<K,(S&1),(S>>1)><<<128,256,0,s>>>(a,b);break
    switch(mode) {
        RUN(1,0);RUN(2,0);RUN(4,0);
        RUN(1,1);RUN(2,1);RUN(4,1);
        RUN(1,2);RUN(2,2);RUN(4,2);
        RUN(1,3);RUN(2,3);RUN(4,3);
        default:return -1;
    }
    #undef RUN
    return int(hipGetLastError());
}
