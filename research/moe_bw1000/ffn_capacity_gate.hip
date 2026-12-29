// M162. Compile the production device body unchanged. Reserve dynamic LDS
// through the host launch only. Neither kernel reads the reservation.
#include "ffn_rank.hip"

extern "C" int gate_blocks(int bytes,int* out) {
    if(!out || bytes<0 || bytes>36864) return hipErrorInvalidValue;
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(
        out,selected_mv<2,0,0,4>,128,bytes);
}

extern "C" int gate_capacity(const void* x,const void* w,const float* xs,const float* ws,
                            const uint16_t* logits,int* ids,float* prob,uint16_t* y,
                            int rows,int fp16,int mode,hipStream_t stream) {
    if((rows!=1 && rows!=8) || fp16 || !ids || !logits || !prob || mode<1000 || mode>37864)
        return hipErrorInvalidValue;
    Work a{x,(const U4*)w,xs,ws,nullptr,y,rows==1?0:1,fp16,false};
    selected_mv<2,0,0,4><<<dim3(96,8),128,mode-1000,stream>>>(a,logits,ids,prob);
    return hipGetLastError();
}
