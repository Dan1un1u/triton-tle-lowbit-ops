// M162. Same packed P16xK64 weight and same 128 CTAs as Decode mode 64.
#include "ffn_tail.hip"

extern "C" int tail_blocks(int bytes,int* out) {
    if(!out || bytes<0 || bytes>36864) return hipErrorInvalidValue;
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(
        out,tail16<60,4,5,0>,512,bytes);
}

extern "C" int tail_capacity(const uint16_t* gate,const unsigned* code,const float* scale,
    const unsigned* weight,const float* step,const int* ids,const float* prob,
    uint16_t* y,unsigned* log_code,float* log_scale,float factor,int mode,int tree,hipStream_t stream) {
    if(tree!=2 || mode<1000 || mode>37864) return hipErrorInvalidValue;
    Task t{gate,code,scale,weight,step,ids,prob,y,log_code,log_scale,factor,tree};
    tail16<60,4,5,0><<<128,512,mode-1000,stream>>>(t);
    return hipGetLastError();
}
