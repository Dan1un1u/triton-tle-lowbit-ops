// M142. Is there space for a grid barrier at the entrance to Decode MoE?
// This only models the bytes and the producer/consumer dependency. It
// intentionally does not compute RMSNorm, TopK or an expert result.
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <cstdint>

namespace {
struct Job {
    const uint4 *src;        // 2048 x 4096 INT8-equivalent bytes
    const uint32_t *route;   // 128 x 2048 BF16-equivalent bytes
    uint32_t *mid, *out;
    const uint32_t *mock;
    uint32_t *valid;
};
constexpr int CTAS=128, THREADS=256;

// 16 lanes per output. The entire group writes 16 words.
__device__ __forceinline__ void produce(Job t) {
    int tid=threadIdx.x, k=blockIdx.x*THREADS+tid;
    uint32_t v=0;
    #pragma unroll
    for(int i=0;i<16;i++) {
        uint4 a=t.src[k+i*THREADS*CTAS];
        v^=a.x^a.y^a.z^a.w;
    }
    #pragma unroll
    for(int d=8;d;d>>=1) v^=__shfl_xor(v,d,16);
    if(!(tid&15)) t.mid[k/16]=v;
    return;
}
// Each router score reads the whole result plus one row of router weights.
__device__ __forceinline__ void consume(Job t, const uint32_t *x) {
    int tid=threadIdx.x;
    uint32_t v=0;
    #pragma unroll
    for(int i=0;i<4;i++) {
        int k=i*THREADS+tid;
        v+=t.route[blockIdx.x*1024+k]^x[k]^x[k+1024];
    }
    #pragma unroll
    for(int d=32;d;d>>=1) v+=__shfl_xor(v,d);
    if(!(tid&63)) t.out[blockIdx.x*4+(tid>>6)]=v;
    return;
}
__global__ void prod(Job t){produce(t);return;}
__global__ void cons(Job t){consume(t,t.mid);return;}
__global__ void independent(Job t){produce(t);consume(t,t.mock);return;}
template<bool Sync>
__global__ void collective(Job t){
    auto g=cooperative_groups::this_grid();
    if(!g.is_valid()) return;
    if constexpr(Sync) {
        produce(t);
        g.sync();
        consume(t,t.mid);
    } else if(!threadIdx.x) t.valid[blockIdx.x]=1;
    return;
}
hipError_t enqueue(hipStream_t stream,Job t,int mode) {
    if(mode==0) {
        prod<<<CTAS,THREADS,0,stream>>>(t);
        cons<<<CTAS,THREADS,0,stream>>>(t);
    } else if(mode==1){
        independent<<<CTAS,THREADS,0,stream>>>(t);
    } else {
        void *arg[]={&t};
        return hipLaunchCooperativeKernel(
              mode==2?(const void*)collective<false>:(const void*)collective<true>,
              dim3(CTAS),dim3(THREADS),arg,0,stream);
    }
    return hipGetLastError();
}
}

// Preliminary test captures only the sentinel. In particular we never
// attempt a hand-rolled spinning grid barrier on a shared server.
extern "C" int grid_probe(int *o,uint32_t *valid) {
    int device=-1;
    #define CHECK(call) do{hipError_t e=(call);if(e!=hipSuccess) return int(e);}while(0)
    CHECK(hipGetDevice(&device));
    CHECK(hipDeviceGetAttribute(o,hipDeviceAttributeCooperativeLaunch,device));
    CHECK(hipDeviceGetAttribute(o+1,hipDeviceAttributeMultiprocessorCount,device));
    hipFuncAttributes a{};
    CHECK(hipFuncGetAttributes(&a,(const void*)collective<true>));
    o[2]=a.numRegs; o[3]=a.localSizeBytes;
    CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(o+4,collective<true>,THREADS,0));
    if(!o[0] || o[4]*o[1]<CTAS) return 0;
    hipStream_t stream=nullptr;
    CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    Job j{nullptr,nullptr,nullptr,nullptr,nullptr,valid};
    hipGraph_t g=nullptr;
    hipGraphExec_t exe=nullptr;
    hipGraphNode_t node=nullptr;
    hipKernelNodeAttrValue attr{};
    size_t n=0;
    auto err=hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal);
    o[5]=int(err);
    if(err==hipSuccess) {
        o[6]=int(enqueue(stream,j,2));
        o[7]=int(hipStreamEndCapture(stream,&g));
    }
    if(o[5]==0 && o[6]==0 && o[7]==0 && g && hipGraphGetNodes(g,nullptr,&n)==hipSuccess && n==1){
        o[8]=int(hipGraphGetNodes(g,&node,&n));
        if(o[8]==0) o[9]=int(hipGraphKernelNodeGetAttribute(node,hipKernelNodeAttributeCooperative,&attr));
        if(o[9]==0) o[10]=attr.cooperative;
        // Only the no-barrier sentinel is allowed until a cooperative
        // kernel node has been positively identified on this runtime.
        if(o[10]==1) {
            o[11]=int(hipGraphInstantiate(&exe,g,nullptr,nullptr,0));
            if(o[11]==0) o[12]=int(hipGraphLaunch(exe,stream));
            if(o[12]==0) o[13]=int(hipStreamSynchronize(stream));
        }
    }
    if(exe) CHECK(hipGraphExecDestroy(exe));
    if(g) CHECK(hipGraphDestroy(g));
    CHECK(hipStreamDestroy(stream));
    (void)hipGetLastError();
    #undef CHECK
    return 0;
}
extern "C" int grid_run(hipStream_t stream,int mode,const uint4 *src,const uint32_t *route,
                        uint32_t *mid,uint32_t *out,const uint32_t *mock) {
    if(mode!=0 && mode!=1 && mode!=3) return -1;
    return int(enqueue(stream,Job{src,route,mid,out,mock,nullptr},mode));
}
