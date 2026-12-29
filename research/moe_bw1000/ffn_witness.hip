// M191. Untimed observation of user kernels in two real decode graphs.
// Private scratch only. No pointers or activations leave the running model.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace witness_math {
#define tail ffn_witness_unused_tail
#define tail_grid ffn_witness_unused_grid
#include "down_tail.hip"
#undef tail_grid
#undef tail
}

namespace witness {
constexpr int steps=127*48;
constexpr int row_words=7776;

struct State {
    const unsigned* x;
    const unsigned* residual;
    const unsigned* updated;
    const unsigned* code;
    const unsigned* scale;
    const unsigned* logits;
    const unsigned* expert;
    const unsigned* weight;
    const uint16_t* gate;
    const unsigned* out;
};

__global__ void snapshot(State a,int layer,int role,unsigned* count,unsigned* pairs) {
    if (!count[2]) return;
    __shared__ int k;
    if (threadIdx.x==0) k=atomicAdd(count+role,1u);
    __syncthreads();
    if (k<0 || k>=steps) return;
    unsigned* r=pairs+(role*steps+k)*row_words;
    int j=threadIdx.x;
    for (int i=j;i<1024;i+=blockDim.x) {
        r[i]=a.x[i];
        r[1024+i]=a.residual[i];
        r[2048+i]=a.updated[i];
        r[6737+i]=a.out[i];
    }
    for (int i=j;i<512;i+=blockDim.x) r[3072+i]=a.code[i];
    if (j==0) {r[3584]=*a.scale; r[7761]=layer+1;}
    if (j<64) r[3585+j]=a.logits[j];
    if (j<8) {r[3649+j]=a.expert[j]; r[3657+j]=a.weight[j];}
    for (int i=j;i<3072;i+=blockDim.x) {
        int base=(i/384)*1536, col=(i%384)*2;
        unsigned val=0;
        #pragma unroll
        for (int h=0;h<2;++h) {
            int index=base+col+h;
            // The baseline consumer reads two BF16 values and rounds its
            // product, whereas 13/164 passes a BF16 product directly.
            unsigned bits=a.gate[index];
            if (!role) bits=witness_math::bf(witness_math::activation<7>(bits,a.gate[index+768]));
            val|=bits<<(h*16);
        }
        r[3665+i]=val;
    }
}
} // namespace witness

extern "C" int ffn_witness(hipStream_t s, int layer, int role, int width,
        unsigned* count, unsigned* pairs, const unsigned* x, const unsigned* res,
        const unsigned* updated,const unsigned* code,const unsigned* scale,
        const unsigned* logits,const unsigned* expert,const unsigned* weight,
        const uint16_t* gate,const unsigned* out) {
    if (layer<0 || layer>=48 || role<0 || role>=2 || width!=witness::row_words)
        return int(hipErrorInvalidValue);
    witness::State a{x,res,updated,code,scale,logits,expert,weight,gate,out};
    witness::snapshot<<<1,256,0,s>>>(a,layer,role,count,pairs);
    return int(hipGetLastError());
}
