// M187. Six 128-channel sections. One CTA keeps all 64 rows until
// the full BF16 maximum is known. At most one operand is in LDS.
// A compact launch uses exactly the S296 weights. The lane-transposed
// alternative is a microbenchmark: the original Decode cannot use it.
#include "ffn_mmac.hip"
namespace sixparts {
using namespace preload;
struct Data {
    const int8_t *x,*w;
    const float *xs,*ws;
    const int *span;
    const int64_t *ix;
    int8_t *code;
    float *scale;
    uint16_t *probe;
};

__device__ __forceinline__ unsigned cross(unsigned x){
    x=max(x,__shfl_xor(x,16,64));
    return max(x,__shfl_xor(x,32,64));
}

template<int S,bool Lane>
__device__ __forceinline__ void first(Data d,V *buf,int e,int base,int live,int part,
                                      B (&prod)[4],unsigned (&high)[4]) {
    const int t=threadIdx.x,l=t%16,g=t/16%4,wave=t/64;
    const int start=part*256+wave*16;
    const int lane=Lane?t%64:((l%4)*4+l/4)*4+g;
    const auto *weights=reinterpret_cast<const V*>(d.w+(e*1536+start)*2048);
    int token[4];
    #pragma unroll
    for(int i=0;i<4;i++) token[i]=int(d.ix[base+(i*16+l<live?i*16+l:0)])>>3;
    C s[4][2]={};
    auto read_w=[&](V (&b)[2],int k){
        #pragma unroll
        for(int j=0;j<2;j++) b[j]=weights[128*128*j+64*k+lane];
    };
    auto compute=[&](const V (&x)[4],const V (&b)[2]) {
        #pragma unroll
        for(int i=0;i<4;i++)
          #pragma unroll
          for(int j=0;j<2;j++) dot(s[i][j],x[i],b[j]);
    };
    if constexpr(S<2){
        #pragma unroll 1
        for(int k=0;k<32;k++) {
            V x[4],b[2]; read_w(b,k);
            #pragma unroll
            for(int i=0;i<4;i++) x[i]=reinterpret_cast<const V*>(d.x+token[i]*2112)[k*4+g];
            compute(x,b);
        }
    }else{
        auto *st=buf+3072;
        int r=t/8,q=t%8;
        int input=int(d.ix[base+(r<live?r:0)])>>3;
        auto *xp=reinterpret_cast<const V*>(d.x+input*2112)+q;
        int dst=q/4*256+loc(r,q%4);
        st[dst]=xp[0];
        #pragma unroll 1
        for(int a=0;a<16;a++) {
            __syncthreads();
            V next={};
            if(a<15) next=xp[(a+1)*8];
            #pragma unroll
            for(int k=0;k<2;k++) {
                V x[4],b[2];
                read_w(b,a*2+k);
                #pragma unroll
                for(int i=0;i<4;i++) x[i]=st[512*(a&1)+k*256+loc(16*i+l,g)];
                compute(x,b);
            }
            if(a<15) st[512*((a+1)&1)+dst]=next;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        float sx=d.xs[token[i]];
        {
            int c=e*1536+start+g*4;
            unsigned vals[4];
            #pragma unroll
            for(int h=0;h<4;h++){
                float a=bf((float(s[i][0][h])*sx)*d.ws[c+h]);
                float b=bf((float(s[i][1][h])*sx)*d.ws[c+h+128]);
                vals[h]=product(a,b);
                high[i]=max(high[i],vals[h]&32767u);
            }
            prod[i]=B{vals[0]|(vals[1]<<16),vals[2]|(vals[3]<<16)};
            if(d.probe && i*16+l<live) {
                int col=128*part+16*wave+4*g;
                *reinterpret_cast<B*>(d.probe+(base+i*16+l)*768+col)=prod[i];
            }
            // Complete the BF16 conversion inside this section, freeing s.
            asm volatile("" : "+v"(prod[i]),"+v"(high[i]) :: "memory");
        }
    }
    return;
}

template<int S,bool Lane>
__global__ __launch_bounds__(512) void resident(Data d) {
    unsigned id=blockIdx.x,bits=d.span[id/2];
    int live=int(bits>>23)-64*int(id&1);
    if(live<=0) return;
    int e=(bits>>16)&127,base=(bits&65535)+64*(id&1);
    const int t=threadIdx.x,w=t/64,l=t%16,g=(t/16)&3;
    // 0: four sections in LDS, two in VGPR. 1: two in LDS, four in VGPR.
    // 2: three in LDS, three in VGPR, upper 16 KiB reserved for X.
    __shared__ V buf[S==0?4096:(S==1?2048:4096)];
    B prod[6][4];
    unsigned high[4]={};
    constexpr int Stored=S==0?4:(S==1?2:3);
    #pragma unroll 1
    for(int j=0;j<Stored;j++){
        B a[4];
        first<S,Lane>(d,buf,e,base,live,j,a,high);
        #pragma unroll
        for(int i=0;i<4;i++){
            reinterpret_cast<B*>(buf)[(j*4+i)*512+t]=a[i];
        }
    }
    #pragma unroll
    for(int j=Stored;j<6;j++) first<S,Lane>(d,buf,e,base,live,j,prod[j],high);
    asm volatile("" ::: "memory");
    // A lane owns everything reloaded from its scratch slots. Synchronize
    // once before allowing other waves to publish their partial maxima.
    #pragma unroll
    for(int j=0;j<Stored;j++){
        #pragma unroll
        for(int i=0;i<4;i++){
            prod[j][i]=reinterpret_cast<B*>(buf)[(j*4+i)*512+t];
        }
    }
    __syncthreads();
    auto *partial=reinterpret_cast<unsigned*>(buf);
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned v=cross(high[i]);
        if(!g) partial[w*64+i*16+l]=v;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++){
        int r=i*16+l;
        unsigned peak=cross(max(partial[64*g+r],partial[64*(g+4)+r]));
        float scale=__uint_as_float(peak<<16)*(1.f/127.f);
        if(!w && !g && r<live) d.scale[base+r]=scale;
        float den=scale>0.f?scale:1.f,inv=1.f/den;
        #pragma unroll
        for(int p=0;p<6;p++){
            {
                unsigned out=0;
                #pragma unroll
                for(int k=0;k<4;k++){
                    unsigned h=(prod[p][i][k/2]>>((k%2)*16))&65535u;
                    float x=__uint_as_float(h<<16),q=x*inv;
                    q=__builtin_fmaf(__builtin_fmaf(-den,q,x),inv,q);
                    q=fmaxf(-127.f,fminf(q,127.f));
                    out|=(__float_as_uint(q+12582912.f)&255u)<<(k*8);
                }
                if(r<live){
                    int col=p*128+w*16+4*g;
                    *reinterpret_cast<unsigned*>(d.code+(base+r)*768+col)=out;
                }
            }
        }
    }
}
template<int S,bool Lane>
int run(Data d,hipStream_t stream,int *res){
    if(res) {
        hipFuncAttributes a;
        int e=hipFuncGetAttributes(&a,reinterpret_cast<const void*>(resident<S,Lane>));
        if(e) return e;
        res[0]=a.numRegs;res[1]=int(a.sharedSizeBytes);
        res[2]=int(a.localSizeBytes);res[3]=int(a.maxThreadsPerBlock);
        return int(hipOccupancyMaxActiveBlocksPerMultiprocessor(res+4,resident<S,Lane>,512,0));
    }
    resident<S,Lane><<<1278,512,0,stream>>>(d);
    return int(hipGetLastError());
}
}
extern "C" int ffn_sixparts(hipStream_t stream,const int8_t *x,const int8_t *w,
    const float *sx,const float *sw,const int *span,const int64_t *order,
    int8_t *code,float *scale,uint16_t *log,int mode,int *res) {
    sixparts::Data d{x,w,sx,sw,span,order,code,scale,log};
    switch(mode) {
    #define ISSUE(i) case i:return sixparts::run<((i)%3),((i)>=3)>(d,stream,res)
    ISSUE(0);ISSUE(1);ISSUE(2);ISSUE(3);ISSUE(4);ISSUE(5);
    #undef ISSUE
    default:return int(hipErrorInvalidValue);
    }
}
