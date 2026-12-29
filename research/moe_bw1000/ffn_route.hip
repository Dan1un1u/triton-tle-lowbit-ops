// One stable radix pass specialized for the 128 routed experts.
// Each 512-route CTA owns eight wave64 histograms. No global atomic
// reservation or within-expert reordering. Decode never calls this API.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace ffn {
__device__ __forceinline__ int prefix64(int x) {
    #pragma unroll
    for (int d=1;d<64;d<<=1) {
        int v=__shfl_up(x,d,64);
        if ((threadIdx.x&63)>=d) x+=v;
    }
    return x;
}

__global__ __launch_bounds__(512) void histogram(
        const int* __restrict__ ids,int* __restrict__ hist,int* __restrict__ local) {
    const int i=threadIdx.x, wave=i>>6, lane=i&63, row=blockIdx.x*512+i;
    // Avoid a bank-aligned distance between successive waves.
    __shared__ int pop[8][129];
    pop[wave][lane]=0;
    pop[wave][64+lane]=0;
    const int e=ids[row];
    unsigned long long bits=~0ull;
    #pragma unroll
    for (int j=0;j<7;++j) {
        bool b=(e>>j)&1;
        const unsigned long long mask=__ballot(b);
        bits &= b ? mask : ~mask;
    }
    int pos=__popcll(bits&((1ull<<lane)-1ull));
    __syncthreads();
    if (!pos) pop[wave][e]=__popcll(bits);
    __syncthreads();
    int before=0, n=0;
    #pragma unroll
    for (int j=0;j<8;++j) {
        if (j<wave) before+=pop[j][e];
        if (i<128) n+=pop[j][i];
    }
    local[row]=before+pos;
    if (i<128) hist[i*128+blockIdx.x]=n;
}

__global__ __launch_bounds__(128) void scan(int* __restrict__ hist,int* __restrict__ counts) {
    __shared__ int first;
    const int i=threadIdx.x, at=blockIdx.x*128+i;
    const int v=hist[at];
    int sum=prefix64(v);
    if (i==63) first=sum;
    __syncthreads();
    if (i>=64) sum+=first;
    hist[at]=sum-v;
    if (i==127) counts[blockIdx.x]=sum;
}

template<bool Maps,bool Packet=false,bool Dual=false>
__global__ __launch_bounds__(128) void starts(
        const int* __restrict__ counts,int* __restrict__ ends,
        int* __restrict__ tile_ends,int* __restrict__ owners) {
    __shared__ int first,ft;
    const int i=threadIdx.x, v=counts[i], n=(v+127)>>7;
    int sum=prefix64(v);
    int nt=Maps?prefix64(n):0;
    if (i==63) {first=sum; ft=nt;}
    if (Maps) {
        for (int t=i;t<639;t+=128) {
            owners[t]=Packet?0:128;
            if constexpr(Dual) owners[t+640]=0;
        }
        if constexpr(Dual) { if (!i) owners[639]=0; }
        __threadfence_block();
    }
    __syncthreads();
    if (i>=64) {sum+=first; nt+=ft;}
    ends[i]=sum;
    if (Maps) {
        tile_ends[i]=nt;
        for (int t=nt-n;t<nt;++t) {
            int first_row=sum-v+128*(t-nt+n);
            int live=min(sum-first_row,128);
            owners[t]=Packet ? first_row+(i<<16)+(live<<23) : i;
            if constexpr(Dual) owners[640+t]=first_row+(i<<16)+(live<<23);
        }
    }
}

__global__ __launch_bounds__(256) void scatter(
        const int* __restrict__ ids,const int* __restrict__ hist,const int* __restrict__ local,
        const int* __restrict__ ends,int64_t* __restrict__ order,int* __restrict__ inverse) {
    const int row=blockIdx.x*256+threadIdx.x;
    const int e=ids[row];
    const int base=e?ends[e-1]:0;
    const int idx=base+hist[e*128+(row>>9)]+local[row];
    order[idx]=row;
    inverse[row]=idx;
}
}

extern "C" int ffn_bucket(hipStream_t stream,const int* ids,int* arena,int* counts,int* ends,
                           int* tiles,int* owners,int64_t* order,int* inverse,int maps) {
    using namespace ffn;
    int* hist=arena;
    int* local=arena+16384;
    histogram<<<128,512,0,stream>>>(ids,hist,local);
    scan<<<128,128,0,stream>>>(hist,counts);
    if (maps==3) starts<true,false,true><<<1,128,0,stream>>>(counts,ends,tiles,owners);
    else if (maps==2) starts<true,true><<<1,128,0,stream>>>(counts,ends,tiles,owners);
    else if (maps) starts<true><<<1,128,0,stream>>>(counts,ends,tiles,owners);
    else starts<false><<<1,128,0,stream>>>(counts,ends,tiles,owners);
    scatter<<<256,256,0,stream>>>(ids,hist,local,ends,order,inverse);
    return static_cast<int>(hipGetLastError());
}
