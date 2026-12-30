// M195. Explicitly instrumented diagnostic. An immutable GPU graph can
// execute both mathematical implementations with one set of allocations.
#define FFN_RUNTIME_CHOICE 1
#include "ffn_product.hip"

__global__ __launch_bounds__(128) void controlled_gate(Work a,const uint16_t* logits,
        int* ids,float* prob,unsigned* state) {
    const unsigned mode=__builtin_amdgcn_readfirstlane(state[0]);
    if(mode&1) selected_body<2,0,5,4>(a,logits,ids,prob);
    else selected_body<2,0,0,4>(a,logits,ids,prob);
    if((mode&2)&&!blockIdx.x&&!blockIdx.y&&!threadIdx.x)
        atomicAdd(state+1+(mode&1),1u);
}

extern "C" int ffn_modegate(const void* x,const void* w,const float* xs,const float* ws,
              const uint16_t* logits,int* ids,float* prob,uint16_t* y,
              int rows,int fp16,int mode,hipStream_t stream,unsigned* state) {
    if((rows!=1 && rows!=8)||fp16||mode!=13||!state||!ids||!logits||!prob)
        return hipErrorInvalidValue;
    Work a{x,(const U4*)w,xs,ws,nullptr,y,rows==1?0:1,fp16,false};
    controlled_gate<<<dim3(96,8),128,0,stream>>>(a,logits,ids,prob,state);
    return hipGetLastError();
}
