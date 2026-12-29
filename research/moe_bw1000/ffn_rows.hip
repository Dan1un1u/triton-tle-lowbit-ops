// M185. One 1024-thread CTA owns 64 complete 768-channel routed rows.
// K is not split across waves. Each wave consumes six strips, three pairs
// of Gate + Up. W stays in VGPRs. Share only X or load X independently.
#include "ffn_mmac.hip"
namespace whole64 {
using namespace preload;
struct Data{
    const int8_t *x,*w;
    const float *xs,*ws;
    const int *span;
    const int64_t *ix;
    int8_t *code;
    float *scale;
    uint16_t *probe;
};

__device__ __forceinline__ unsigned cross(unsigned v) {
    v=max(v,__shfl_xor(v,16,64));
    return max(v,__shfl_xor(v,32,64));
}
__device__ __forceinline__ int col(int f) {
    return (f>>3)*256+(f&7)*16;
}

// Same 32 K64 blocks, with optional lane-order panels. The alternate
// packing is deterministic ahead of time and is diagnostic only.
template<bool Lane>
__device__ __forceinline__ void load_w(V (&b)[6],const V *p,int chunk) {
    int i=threadIdx.x%64, wave=threadIdx.x>>6;
    #pragma unroll
    for(int j=0;j<6;++j){
        int n=col(wave*3+j%3)+(j/3)*128;
        int lane=Lane?i:((i%4)*4+(i%16)/4)*4+i/16;
        b[j]=p[n*128+chunk*64+lane];
    }
    return;
}
__device__ __forceinline__ void mm(C (&s)[4][6],const V (&x)[4],const V (&b)[6]) {
    #pragma unroll
    for(int i=0;i<4;i++)
      #pragma unroll
      for(int j=0;j<6;j++) dot(s[i][j],x[i],b[j]);
    return;
}
template<bool Shared,bool Lane>
__device__ __forceinline__ void mainloop(Data d,V *tile,const V *w,int base,int live,
                                         const int (&token)[4],C (&acc)[4][6]){
    int t=threadIdx.x,g=(t/16)&3,l=t&15;
    if constexpr(!Shared) {
        // No barrier in K. Activation rows are requested by 16 waves.
        #pragma unroll 1
        for(int k=0;k<32;k++){
            V b[6],x[4];
            load_w<Lane>(b,w,k);
            #pragma unroll
            for(int j=0;j<4;++j)
                x[j]=reinterpret_cast<const V*>(d.x+token[j]*2112)[k*4+g];
            mm(acc,x,b);
        }
    } else {
        // A single 16 KiB panel: 64 rows by 256 bytes. Two panels
        // allow the next panel to be written while the last is read.
        int r=t>>4,q=t&15;
        int tok=int(d.ix[base+(r<live?r:0)])>>3;
        auto *xp=reinterpret_cast<const V*>(d.x+tok*2112)+q;
        int where=(q/4)*256+loc(r,q&3);
        tile[where]=xp[0];
        #pragma unroll 1
        for(int slab=0;slab<8;slab++){
            __syncthreads();
            V next={};
            if(slab<7) next=xp[(slab+1)*16];
            #pragma unroll
            for(int r=0;r<4;r++){
                V b[6],x[4];
                load_w<Lane>(b,w,slab*4+r);
                #pragma unroll
                for(int j=0;j<4;++j) x[j]=tile[(slab&1)*1024+r*256+loc(l+j*16,g)];
                mm(acc,x,b);
            }
            if(slab<7) tile[((slab+1)&1)*1024+where]=next;
        }
        __syncthreads();
    }
    return;
}

template<bool Shared,bool Lane,bool Fused>
__global__ __launch_bounds__(1024) void rows64(Data d) {
    int id=blockIdx.x,word=d.span[id/2];
    int live=(word>>23)-64*(id&1);
    if(live<=0) return;
    int e=(word>>16)&127,base=(word&65535)+64*(id&1);
    int t=threadIdx.x,w=t/64,l=t%16,g=(t/16)&3;
    __shared__ V tile[Shared?2048:256];
    int token[4];
    #pragma unroll
    for(int i=0;i<4;i++) token[i]=int(d.ix[base+(16*i+l<live?16*i+l:0)])>>3;
    C s[4][6]={};
    mainloop<Shared,Lane>(d,tile,reinterpret_cast<const V*>(d.w+e*(1536*2048)),base,live,token,s);
    unsigned *partial=reinterpret_cast<unsigned*>(tile);
    float v[4][3][4];
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned peak=0;
        float sx=d.xs[token[i]];
        #pragma unroll
        for(int j=0;j<3;j++){
            int n=col(3*w+j)+g*4;
            unsigned bits[4];
            #pragma unroll
            for(int k=0;k<4;k++){
                float a=bf((float(s[i][j][k])*sx)*d.ws[e*1536+n+k]);
                float b=bf((float(s[i][3+j][k])*sx)*d.ws[e*1536+n+128+k]);
                bits[k]=product(a,b);
                v[i][j][k]=__uint_as_float(bits[k]<<16);
                peak=max(peak,bits[k]&32767u);
            }
            if(d.probe && i*16+l<live) {
                B pair={bits[0]|(bits[1]<<16),bits[2]|(bits[3]<<16)};
                *reinterpret_cast<B*>(d.probe+(base+i*16+l)*768+48*w+16*j+4*g)=pair;
            }
        }
        if constexpr(Fused) {
            peak=cross(peak);
            if(g==0) partial[64*w+16*i+l]=peak;
        }
    }
    if constexpr(Fused) {
        __syncthreads();
        #pragma unroll
        for(int i=0;i<4;i++) {
            int row=i*16+l;
            unsigned peak=0;
            #pragma unroll
            for(int j=0;j<4;j++) peak=max(peak,partial[(g*4+j)*64+row]);
            peak=cross(peak);
            float scale=__uint_as_float(peak<<16)*(1.f/127.f);
            if(w==0 && g==0 && row<live) d.scale[base+row]=scale;
            float safe=scale>0.f?scale:1.f;
            float inv=1.f/safe;
            #pragma unroll
            for(int j=0;j<3;j++) {
                unsigned code=0;
                #pragma unroll
                for(int k=0;k<4;k++) {
                    float y=v[i][j][k],q=y*inv;
                    q=__builtin_fmaf(__builtin_fmaf(-safe,q,y),inv,q);
                    q=fmaxf(-127.f,fminf(q,127.f));
                    code|=(__float_as_uint(q+12582912.f)&255u)<<(k*8);
                }
                if(row<live)
                    *reinterpret_cast<unsigned*>(d.code+(base+row)*768+48*w+16*j+4*g)=code;
            }
        }
    }
}

template<bool A,bool B,bool F>
int submit(Data d,hipStream_t stream,int *res){
    if(!d.probe && !F) return int(hipErrorInvalidValue);
    if(res) {
        hipFuncAttributes attr;
        int rc=hipFuncGetAttributes(&attr,reinterpret_cast<const void*>(rows64<A,B,F>));
        if(rc) return rc;
        res[0]=attr.numRegs; res[1]=int(attr.sharedSizeBytes);
        res[2]=int(attr.localSizeBytes); res[3]=int(attr.maxThreadsPerBlock);
        return int(hipOccupancyMaxActiveBlocksPerMultiprocessor(res+4,rows64<A,B,F>,1024,0));
    }
    rows64<A,B,F><<<1278,1024,0,stream>>>(d);
    return int(hipGetLastError());
}
}

extern "C" int ffn_rows(hipStream_t stream,const int8_t *x,const int8_t *w,
    const float *sx,const float *sw,const int *span,const int64_t *order,
    int8_t *code,float *scale,uint16_t *log,int mode,int *res) {
    whole64::Data d{x,w,sx,sw,span,order,code,scale,log};
    switch(mode) {
    #define VAR(i) case i: return whole64::submit<((i)&1)!=0,((i)&2)!=0,((i)&4)==0>(d,stream,res)
    VAR(0);VAR(1);VAR(2);VAR(3);VAR(4);VAR(5);VAR(6);VAR(7);
    #undef VAR
    default: return int(hipErrorInvalidValue);
    }
}
