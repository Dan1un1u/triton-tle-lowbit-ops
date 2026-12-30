// M213. At fixed producer ownership, factor W memory order, LDS address
// order and wave-local register reuse. Each n16 x k64 tile stays contiguous.
#define BW_LANE_STORAGE
#include "ffn_self_read.hip"
namespace selfread {
template<int Id,int Layout,int Pass>
__global__ __launch_bounds__(512) void lane_w(Params p){
    int word=p.packet[blockIdx.x/6];
    int count=word>>23;
    if(!count) return;
    __shared__ V slab[1536];
    int slot=blockIdx.x%6;
    if(count>64) run<4,2,Pass,Layout>(p,word,slot,slab);
    else if(count>32) run<2,2,0,Layout>(p,word,slot,slab);
    else run<1,2,0,Layout>(p,word,slot,slab);
    return;
}
}

extern "C" int self_read(hipStream_t s,int mode,void** x,int* capacity) {
    using namespace selfread;
    Params p{(int8_t*)x[0],(int8_t*)x[1],(float*)x[2],(float*)x[3],
             (int*)x[4],(int64_t*)x[5],(uint16_t*)x[6]};
    switch(mode){
#define ENTRY(ID,L,B) case ID: if(capacity) return int(hipOccupancyMaxActiveBlocksPerMultiprocessor(capacity,lane_w<ID,L,B>,512,0)); lane_w<ID,L,B><<<639*6,512,0,s>>>(p);break
        ENTRY(0,0,0);ENTRY(1,0,2);
        ENTRY(2,1,0);ENTRY(3,1,2);
        ENTRY(4,2,0);ENTRY(5,2,2);
        ENTRY(6,3,0);ENTRY(7,3,2);
#undef ENTRY
        default:return -1;
    }
    return int(hipGetLastError());
}
