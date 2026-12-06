#include <musa_runtime.h>
#include <cstdint>

namespace {
constexpr int kWidth = 2048;
constexpr int kDepth = 768;
constexpr int kExperts = 128;
constexpr int kRoutes = 8;
constexpr int kWarp = 32;
constexpr int kPackets = kDepth / 16;
constexpr unsigned kSignBit = 0x80808080u;
constexpr unsigned kOnes = 0x01010101u;

__device__ __forceinline__ uint16_t round_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x40u);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float widen_bf16(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

struct Arguments {
    const int4* activation;
    const int4* weight;
    const float* activation_scale;
    const void* weight_scale;
    const int* weight_sums;
    const void* ids;
    const float* router_weight;
    uint16_t* out;
    int id_bytes;
    bool bf16_scale;
};

template<int Columns, int Lanes>
__global__ void down_and_route(Arguments args) {
    static_assert(Columns % (kWarp/Lanes) == 0);
    constexpr int GroupsPerWarp = kWarp / Lanes;
    constexpr int Outputs = Columns / GroupsPerWarp;
    __shared__ float routed[kRoutes][Columns];

    const int thread = threadIdx.x;
    const int route = thread / kWarp;
    const int group = (thread % kWarp) / Lanes;
    const int lane = thread % Lanes;
    const int first = blockIdx.x * Columns;
    const int64_t expert_id = args.id_bytes == 4
        ? int64_t(static_cast<const int32_t*>(args.ids)[route])
        : static_cast<const int64_t*>(args.ids)[route];

    if (expert_id >= 0 && expert_id < kExperts) {
        unsigned bias_parts[4] = {};
        unsigned sums[Outputs][4] = {};
        const auto* token = args.activation + route*kPackets;
        const auto* expert = args.weight + expert_id*kWidth*kPackets;
        #pragma unroll
        for (int packet=lane; packet<kPackets; packet+=Lanes) {
            const int4 input = token[packet];
            const unsigned encoded[4] = {unsigned(input.x)^kSignBit, unsigned(input.y)^kSignBit,
                                         unsigned(input.z)^kSignBit, unsigned(input.w)^kSignBit};
            #pragma unroll
            for (int i=0;i<4;++i) bias_parts[i]=__dp4a(encoded[i],kOnes,bias_parts[i]);
            #pragma unroll
            for (int i=0;i<Outputs;++i) {
                const int col = first+group+i*GroupsPerWarp;
                const int4 w = expert[col*kPackets+packet];
                sums[i][0]=__dp4a(encoded[0],unsigned(w.x)^kSignBit,sums[i][0]);
                sums[i][1]=__dp4a(encoded[1],unsigned(w.y)^kSignBit,sums[i][1]);
                sums[i][2]=__dp4a(encoded[2],unsigned(w.z)^kSignBit,sums[i][2]);
                sums[i][3]=__dp4a(encoded[3],unsigned(w.w)^kSignBit,sums[i][3]);
            }
        }
        const int activation_bias = 128*int((bias_parts[0]+bias_parts[1])+(bias_parts[2]+bias_parts[3]));
        const float act_scale = args.activation_scale[route];
        const float route_scale = args.router_weight[route];
        #pragma unroll
        for (int i=0;i<Outputs;++i) {
            int dot = int((sums[i][0]+sums[i][1])+(sums[i][2]+sums[i][3]))-activation_bias;
            #pragma unroll
            for (int step=Lanes/2;step>0;step/=2)
                dot+=__shfl_down_sync(0xffffffffu,dot,step,Lanes);
            if (lane == 0) {
                const int column = group+i*GroupsPerWarp;
                const int row = int(expert_id)*kWidth+first+column;
                dot-=128*args.weight_sums[row];
                const float w_scale = args.bf16_scale
                    ? widen_bf16(static_cast<const uint16_t*>(args.weight_scale)[row])
                    : static_cast<const float*>(args.weight_scale)[row];
                const float scaled = float(dot)*act_scale*w_scale;
                routed[route][column]=widen_bf16(round_bf16(scaled))*route_scale;
            }
        }
    } else if (lane == 0) {
        #pragma unroll
        for (int i=0;i<Outputs;++i) routed[route][group+i*GroupsPerWarp]=0.f;
    }
    __syncthreads();
    if (thread<Columns) {
        const float lo = (routed[0][thread]+routed[1][thread])+(routed[2][thread]+routed[3][thread]);
        const float hi = (routed[4][thread]+routed[5][thread])+(routed[6][thread]+routed[7][thread]);
        args.out[first+thread]=round_bf16(lo+hi);
    }
}

template<int Columns, int Lanes>
void dispatch(const Arguments& args,musaStream_t stream) {
    down_and_route<Columns,Lanes><<<kWidth/Columns,kWarp*kRoutes,0,stream>>>(args);
}
}

extern "C" int flagos_fused_decode_down(
    const void* activation,const void* weight,const float* activation_scale,const void* weight_scale,
    const int* weight_sums,const void* ids,const float* router_weight,uint16_t* out,
    int id_bytes,int bf16_scale,int variant,musaStream_t stream
) {
    if (id_bytes!=4 && id_bytes!=8) return int(musaErrorInvalidValue);
    Arguments args{static_cast<const int4*>(activation),static_cast<const int4*>(weight),
        activation_scale,weight_scale,weight_sums,ids,router_weight,out,id_bytes,bf16_scale!=0};
    switch (variant) {
        case 0: dispatch<4,32>(args,stream); break;
        case 1: dispatch<8,32>(args,stream); break;
        case 2: dispatch<4,16>(args,stream); break;
        case 3: dispatch<8,16>(args,stream); break;
        case 4: dispatch<16,16>(args,stream); break;
        case 5: dispatch<8,8>(args,stream); break;
        default: return int(musaErrorInvalidValue);
    }
    return int(musaGetLastError());
}

