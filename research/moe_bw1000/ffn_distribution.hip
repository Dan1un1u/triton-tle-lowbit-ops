// M250. Factor the number of CTAs and waves, with 13/164 product inputs.
// One output panel uses 8 or 16 waves. All rows of one expert receive
// the full-width activation scale. No global partial sums or atomics.
#define ffn_tail sibling_tail
#include "ffn_tail.hip"
#undef ffn_tail
namespace {
template<int Kind>
__global__ __launch_bounds__((Kind==0||Kind==3)?512:1024)
void distributed16(Task t) {
    using V=unsigned __attribute__((ext_vector_type(4)));
    using Four=uint16_t __attribute__((ext_vector_type(4)));
    constexpr bool Two=(Kind!=0&&Kind!=3);
    constexpr bool Ksplit=Kind==2||Kind==5;
    constexpr bool Interleave=Kind==3||Kind==4;
    constexpr int width=Two?16:8;
    constexpr int groups=Ksplit?8:4;
    int tid=threadIdx.x,wave=tid/64,lane=tid%64;
    int route=Two?(Kind==5?wave%8:wave/2):wave;
    int side=Two?(Kind==5?wave/8:wave%2):int(blockIdx.x%2);
    int tile=Two?blockIdx.x:blockIdx.x/2;
    int expert=t.ids[route];
    float prob=t.prob[route];
    const V* weight=reinterpret_cast<const V*>(t.weight)+expert*2048*48+tile*(16*48);
    int group=(lane/4)%groups;
    int sub=(lane&3)+4*(lane/(4*groups));
    int first=(Ksplit?0:Interleave?4*side:8*side)+group;
    int col=first+(Interleave?8:groups)*(sub&1);
    float step=t.step[expert*2048+tile*16+col];
    V q[2][3];
    #pragma unroll
    for(int i=0;i<2;i++) {
        int c=first+(Interleave?8:groups)*i;
        #pragma unroll
        for(int k=0;k<3;k++){
            int word=sub+k*16+(Ksplit?8*side:0);
            q[i][k]=weight[(word>>2)*64+4*c+(word&3)];
        }
    }
    const Four* src=reinterpret_cast<const Four*>(t.gate)+route*384+lane;
    float peak=0.f,value[3][4];
    #pragma unroll
    for(int k=0;k<3;k++) {
        Four u=src[k*64];
        #pragma unroll
        for(int i=0;i<4;i++) {
            value[k][i]=f32(u[i]);
            peak=fmaxf(peak,fabsf(value[k][i]));
        }
    }
    float scale=rowmax<60>(peak)*(1.f/127.f);
    float safe=scale>0?scale:1.f;
    if(safe<0x1p-119f) {
        safe*=0x1p24f;
        #pragma unroll
        for(int k=0;k<3;k++)
            #pragma unroll
            for(int i=0;i<4;i++)value[k][i]*=0x1p24f;
    }
    float inv=__builtin_amdgcn_rcpf(safe);
    unsigned z[3];
    #pragma unroll
    for(int k=0;k<3;k++) {
        unsigned word=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            float x=value[k][j],p=x*inv;
            p=__builtin_fmaf(__builtin_fmaf(-safe,p,x),inv,p);
            word|=(__float_as_uint(p+12582912.f)&255u)<<(8*j);
        }
        z[k]=word;
    }
    if(!blockIdx.x && (!Two || side==0) && t.log_code) {
        #pragma unroll
        for(int k=0;k<3;k++) t.log_code[route*192+lane+k*64]=z[k];
        if(!lane)t.log_scale[route]=scale;
    }
    int acc[2]={};
    #pragma unroll
    for(int k=0;k<3;k++){
        #pragma unroll
        for(int p=0;p<4;p++){
            unsigned a=__shfl(z[k],4*sub+p+(Ksplit?32*side:0),64);
            #pragma unroll
            for(int i=0;i<2;i++)acc[i]=dot(a,q[i][k][p],acc[i]);
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++){
        int a=acc[i];
        a+=__shfl_xor(a,32,64);
        if constexpr(!Ksplit)a+=__builtin_amdgcn_ds_swizzle(a,(16<<10)|31);
        a+=__builtin_amdgcn_mov_dpp(a,0x4e,15,15,false);
        a+=__builtin_amdgcn_mov_dpp(a,0xb1,15,15,false);
        acc[i]=a;
    }
    int value32=(sub&1)?acc[1]:acc[0];
    if constexpr(Ksplit) {
        __shared__ int other[8][16];
        if(sub<2&&side)other[route][col]=value32;
        __syncthreads();
        if(sub<2&&!side)value32+=other[route][col];
    }
    __shared__ float result[8][width];
    if(sub<2&&(!Ksplit||!side)){
        int local=Two?col:((col&3)+4*sub);
        result[route][local]=f32(bf((float(value32)*scale)*step))*prob;
    }
    __syncthreads();
    if(tid<width){
        float a=result[0][tid]+result[2][tid];
        float b=result[1][tid]+result[3][tid];
        float c=result[4][tid]+result[6][tid];
        float d=result[5][tid]+result[7][tid];
        int index=Two?tid:Interleave?4*side+(tid&3)+(tid/4)*8:8*side+tid;
        t.y[tile*16+index]=bf(((a+b)+(c+d))*t.factor);
    }
}
}
extern "C" int ffn_distribution(const uint16_t* gate,const unsigned* code,const float* scale,
    const unsigned* weight,const float* step,const int* ids,const float* prob,
    uint16_t* y,unsigned* log_code,float* log_scale,float factor,int mode,int tree,hipStream_t stream) {
    if(tree!=2)return hipErrorInvalidValue;
    Task t{gate,code,scale,weight,step,ids,prob,y,log_code,log_scale,factor,tree};
    switch(mode){
      case 200: distributed16<0><<<256,512,0,stream>>>(t);break;
      case 204: distributed16<1><<<128,1024,0,stream>>>(t);break;
      case 208: distributed16<2><<<128,1024,0,stream>>>(t);break;
      case 212: distributed16<3><<<256,512,0,stream>>>(t);break;
      case 216: distributed16<4><<<128,1024,0,stream>>>(t);break;
      case 220: distributed16<5><<<128,1024,0,stream>>>(t);break;
      default:return hipErrorInvalidValue;
    }
    return int(hipGetLastError());
}
