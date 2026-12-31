// M141. One score per expert in BF16. Resolve ties by the smaller ID.
// Order of the eight FP32 additions is fixed, including in the fused case.
#include "ffn_route.hip"
namespace top8 {
__device__ __forceinline__ unsigned key(unsigned u, int pos) {
    if ((u&32767u)==0) u=0;  // don't prefer +0 to -0
    return ((u ^ ((u&32768u)?65535u:32768u))<<7) | (127u-pos);
}
__device__ __forceinline__ float recover(unsigned winner) {
    unsigned b=winner>>7;
    return __uint_as_float((b ^ ((b&32768u)?32768u:65535u))<<16);
}

template<int D> __device__ __forceinline__ unsigned partner(unsigned x) {
    if constexpr(D==1) return __builtin_amdgcn_mov_dpp(x,0xb1,15,15,false);
    else if constexpr(D==2) return __builtin_amdgcn_mov_dpp(x,0x4e,15,15,false);
    else return __builtin_amdgcn_ds_swizzle(x,(D<<10)|31);
}

template<int Width,bool Fuse,int Style>
__global__ __launch_bounds__(512) void select8(const uint16_t* __restrict__ in,
        float* __restrict__ probability,int* __restrict__ ids,int* __restrict__ arena) {
    constexpr int N=128/Width;
    static_assert(Width==8 || (Width==16 && !Fuse));
    using Slice=unsigned __attribute__((ext_vector_type(N/2)));
    int i=threadIdx.x;
    int line=blockIdx.x*512+i;
    int row=line/Width, lane=i%Width;
    auto t=reinterpret_cast<const Slice*>(in)[line];
    unsigned values[N];
    #pragma unroll
    for(int j=0;j<N;++j) values[j]=key((t[j/2]>>((j&1)*16))&65535u,lane*N+j);
    float top=0.f,mine=0.f,den=0.f;
    int id=0;
    #pragma unroll
    for(int k=0;k<8;++k) {
        unsigned v=0;
        #pragma unroll
        for(int j=0;j<N;++j) v=max(v,values[j]);
        v=max(v,partner<1>(v));
        v=max(v,partner<2>(v));
        v=max(v,partner<4>(v));
        if constexpr(Width==16) v=max(v,partner<8>(v));
        float x=recover(v);
        if (!k) top=x;
        float p=Style&1 ? __expf(x-top):expf(x-top);
        den+=p;
        if (lane==k) {
            id=127-(v&127);
            mine=p;
        }
        if (k<7) {
            #pragma unroll
            for(int j=0;j<N;++j) values[j]=(values[j]==v)?0:values[j];
        }
    }
    if(lane<8) {
        float inv=Style&2 ? __builtin_amdgcn_rcpf(den):1.f/den;
        probability[row*8+lane]=mine*inv;
        ids[row*8+lane]=id;
    }
    if constexpr(Fuse) {
        // A wave now holds exactly 8 tokens x 8 routes, already in
        // route order. Keep only the eight per-wave count rows in LDS.
        __shared__ int count[8][129];
        int wave=i>>6,q=i&63;
        count[wave][q]=count[wave][q+64]=0;
        unsigned long long m=~0ull;
        #pragma unroll
        for(int b=0;b<7;++b) {
            int bit=(id>>b)&1;
            auto bits=__ballot(bit);
            m &= bit ? bits : ~bits;
        }
        int before=__popcll(m&((1ull<<q)-1ull));
        __syncthreads();
        if(!before) count[wave][id]=__popcll(m);
        __syncthreads();
        int total=0;
        #pragma unroll
        for(int w=0;w<8;++w) {
            if(w<wave) before+=count[w][id];
            if(i<128) total+=count[w][i];
        }
        arena[16384+line]=before;
        if(i<128) arena[i*128+blockIdx.x]=total;
    }
}
}

extern "C" int ffn_select8(hipStream_t stream,const uint16_t* x,float* prob,int* ids,
            int* arena,int* counts,int* ends,int* tiles,int* owners,int64_t* order,
            int* inverse,int tuning) {
    auto grid=tuning/4;
    if(tuning<0 || tuning>=12) return int(hipErrorInvalidValue);
#define RUN(T) case T: top8::select8<((T)/4==1?16:8),((T)/4==2),((T)&3)><<<((T)/4==1?256:128),512,0,stream>>>(x,prob,ids,arena);break
    switch(tuning) {
        RUN(0);RUN(1);RUN(2);RUN(3);
        RUN(4);RUN(5);RUN(6);RUN(7);
        RUN(8);RUN(9);RUN(10);RUN(11);
    }
#undef RUN
    if(grid==2) {
        ffn::scan<<<128,128,0,stream>>>(arena,counts);
        ffn::starts<true,true><<<1,128,0,stream>>>(counts,ends,tiles,owners);
        ffn::scatter<<<256,256,0,stream>>>(ids,arena,arena+16384,ends,order,inverse);
    }
    return int(hipGetLastError());
}
