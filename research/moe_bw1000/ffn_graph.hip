// Isolated HIP graph update test. Match only original application entry points
// from one-node captures of the two validated, argument-identical programs.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace graph_probe {
template<int V>
__global__ void marker(int* out) {
    if(threadIdx.x==0) atomicExch(out,V);
    return;
}

static bool same(dim3 a,dim3 b) {
    return a.x==b.x && a.y==b.y && a.z==b.z;
}
static bool geometry(const hipKernelNodeParams &a,const hipKernelNodeParams &b) {
    return same(a.gridDim,b.gridDim) && same(a.blockDim,b.blockDim)
           && a.sharedMemBytes==b.sharedMemBytes;
}
#define CHECK(call) do {hipError_t rc=(call); if(rc!=hipSuccess)return int(rc);} while(false)

static int unit(hipGraph_t graph,hipKernelNodeParams& args) {
    size_t n=0;
    CHECK(hipGraphGetNodes(graph,nullptr,&n));
    if(!n||n>8) return -3;
    std::vector<hipGraphNode_t> nodes(n);
    CHECK(hipGraphGetNodes(graph,nodes.data(),&n));
    int found=0;
    for (auto x:nodes) {
        hipGraphNodeType type=hipGraphNodeTypeCount;
        CHECK(hipGraphNodeGetType(x,&type));
        if(type==hipGraphNodeTypeKernel) {
            CHECK(hipGraphKernelNodeGetParams(x,&args));
            ++found;
        } else {
            fprintf(stderr,"probe node type %d of %zu, expected kernel type %d\n",
                    int(type),n,int(hipGraphNodeTypeKernel));
        }
    }
    if(found!=1) return -4;
    if(!args.func) return -5;
    return 0;
}
}

extern "C" int ffn_graph_mark(hipStream_t stream,int* y,int alt) {
    if(alt) graph_probe::marker<2><<<1,64,0,stream>>>(y);
    else graph_probe::marker<1><<<1,64,0,stream>>>(y);
    return int(hipGetLastError());
}

// Audit the entire set before touching an instantiation. The template graph
// itself remains exactly as captured. No argument is replaced or retained.
extern "C" int ffn_graph_update(hipGraph_t graph,hipGraphExec_t exec,
                          hipGraph_t baseline,hipGraph_t variant,
                          int n,int select,int* stats) {
    using namespace graph_probe;
    if(!graph||!exec||!baseline||!variant||n<=0) return -1;
    hipKernelNodeParams a{},b{};
    int rc=unit(baseline,a);
    if(rc) return rc;
    rc=unit(variant,b);
    if(rc) return rc;
    if(!geometry(a,b)||a.func==b.func) return -6;
    size_t count=0;
    CHECK(hipGraphGetNodes(graph,nullptr,&count));
    if(!count||count>100000) return -7;
    std::vector<hipGraphNode_t> all(count),targets;
    CHECK(hipGraphGetNodes(graph,all.data(),&count));
    stats[0]=int(count);
    for(auto x:all) {
        hipGraphNodeType type=hipGraphNodeTypeCount;
        CHECK(hipGraphNodeGetType(x,&type));
        if(type!=hipGraphNodeTypeKernel) continue;
        ++stats[1];
        hipKernelNodeParams p{};
        CHECK(hipGraphKernelNodeGetParams(x,&p));
        if(p.func==b.func) return -8;
        if(p.func!=a.func) continue;
        if(!geometry(a,p)) return -9;
        if(!p.kernelParams || p.extra) return -10;
        targets.push_back(x);
        ++stats[2];
    }
    if(int(targets.size())!=n) return -11;
    if(select<0) return 0;
    for(auto x:targets) {
        hipKernelNodeParams p{};
        CHECK(hipGraphKernelNodeGetParams(x,&p));
        p.func=select?b.func:a.func;
        CHECK(hipGraphExecKernelNodeSetParams(exec,x,&p));
        ++stats[3];
    }
    return 0;
}
