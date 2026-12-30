// Same flag buffer as the producer. No change to graph nodes or pointers.
#include "ffn_tail.hip"

__global__ __launch_bounds__(512) void controlled_tail(Task t,unsigned* state) {
    const unsigned mode=__builtin_amdgcn_readfirstlane(state[0]);
    if(mode&1) tail_body<60,4,5,272>(t,blockIdx.x);
    else tail_body<60,4,5,0>(t,blockIdx.x);
    if((mode&2)&&!blockIdx.x&&!threadIdx.x)
        atomicAdd(state+3+(mode&1),1u);
}

extern "C" int ffn_modetail(const uint16_t* gate,const unsigned* code,const float* scale,
    const unsigned* weight,const float* step,const int* ids,const float* prob,
    uint16_t* y,unsigned* log_code,float* log_scale,float factor,int mode,int tree,
    hipStream_t stream,unsigned* state) {
    if(tree!=2||mode!=164||!state||code||scale)return hipErrorInvalidValue;
    Task t{gate,code,scale,weight,step,ids,prob,y,log_code,log_scale,factor,tree};
    controlled_tail<<<128,512,0,stream>>>(t,state);
    return hipGetLastError();
}
