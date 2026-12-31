// D263. One disjoint subset of a wave per active expert. Reuse
// the original [128,2048,768] W8A8 Down without a prepared copy.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
struct Task {
  const uint16_t* gate;
  const unsigned* codes;
  const float* scales;
  const unsigned* weight;
  const float* step;
  const int* ids;
  const float* prob;
  uint16_t* y;
  unsigned* log_code;
  float* log_scale;
  float factor;
  int tree;
};

__device__ __forceinline__ uint16_t bf(float x) {
  unsigned b=__float_as_uint(x);
  return (b+0x7fffu+((b>>16)&1u))>>16;
}
__device__ __forceinline__ float f32(uint16_t h) {return __uint_as_float(unsigned(h)<<16);}
__device__ __forceinline__ int dot(unsigned a,unsigned b,int sum) {
  int out;
  asm("v_dot4_i32_i8 %0, %1, %2, %3":"=v"(out):"v"(a),"v"(b),"v"(sum));
  return out;
}
template<int Math>
__device__ __forceinline__ float activation(uint16_t a,uint16_t b) {
  float x=f32(a);
  float s=__builtin_amdgcn_exp2f(-x*1.4426950408889634f);
  float den=1.f+s;
  // Shifting the denominator down keeps the reciprocal above the
  // subnormal boundary. Restore its exponent *before* multiplying gate.
  if constexpr(Math==6 || Math==7) den*=0x1p-8f;
  float r=__builtin_amdgcn_rcpf(den);
  if constexpr(Math==2 || Math>=5) {
    float next=__builtin_fmaf(__builtin_fmaf(-den,r,1.f),r,r);
    r=r>0.f?next:0.f;
  }
  // A subnormal reciprocal can be flushed to zero by v_rcp_f32.
  // Preserve the IEEE division when this exponent is approached.
  if constexpr(Math==5) if(den>0x1p120f) r=1.f/den;
  if constexpr(Math==3) r=1.f/den;
  if constexpr(Math==6 || Math==7) r*=0x1p-8f;
  return f32(bf(x*r*f32(b)));
}

// Math=0 original reciprocal, 1 corrected code, 2 corrected code and sigmoid,
// 3 full divisions, 4 full division for the code alone, 5 guarded 2. The shared factor
// is a quantization scale of a *BF16* activation, as in portable/swiglu.py.
template<int Cols,int Lanes,bool Fused,int Groups=1,int Math=0>
__global__ __launch_bounds__(8*Lanes) void tail_wave_mv(Task t) {
  static_assert(192%Lanes==0 && Lanes>=8 && Lanes<=64);
  constexpr int K=192/Lanes;
  static_assert(Groups==1 || (Fused && Lanes==64 && (Groups==2 || Groups==4)));
  constexpr int Span=Lanes/Groups, Tile=Cols/Groups;
  static_assert(Cols%Groups==0 && Tile<=Span);
  const int tid=int(threadIdx.x), lane=tid%Lanes, route=tid/Lanes;
  const int start=int(blockIdx.x)*Cols, expert=t.ids[route];
  const float prob=t.prob[route];
  unsigned a[K];
  float scale;
  const int sub=lane%Span;
  const int offset=(lane/Span)*Tile;
  // Rows are divided across groups within the wave. A group fetches
  // aligned 8 or 16 byte fragments without changing the physical weight.
  const auto w=t.weight+(expert*2048+start+offset)*192+sub*Groups;
  unsigned row[Tile][K][Groups];
  #pragma unroll
  for(int n=0;n<Tile;++n) {
    #pragma unroll
    for(int j=0;j<K;++j) {
      auto src=w+n*192+j*Lanes;
      __builtin_memcpy(row[n][j],__builtin_assume_aligned(src,Groups*4),Groups*4);
    }
  }
  if constexpr(Fused) {
    using Four=uint16_t __attribute__((ext_vector_type(4)));
    const auto ptr=reinterpret_cast<const Four*>(t.gate)+route*384+lane;
    float val[K][4];
    float peak=0.f;
    #pragma unroll
    for(int j=0;j<K;++j) {
      auto x=ptr[j*Lanes], y=ptr[j*Lanes+192];
      #pragma unroll
      for(int h=0;h<4;++h) {
        val[j][h]=activation<Math>(x[h],y[h]);
        peak=fmaxf(peak,fabsf(val[j][h]));
      }
    }
    #pragma unroll
    for(int i=Lanes/2;i;i>>=1) peak=fmaxf(peak,__shfl_xor(peak,i,Lanes));
    scale=peak*(1.f/127.f);
    float divisor=scale>0.f?scale:1.f;
    bool extreme=divisor<0x1p-119f||divisor>0x1p120f;
    // A finite BF16 row peak divided by 127 cannot produce a scale
    // above 2^122. Only a tiny divisor can overflow its reciprocal.
    if constexpr(Math==7) {
      if(divisor<0x1p-119f) {
        divisor*=0x1p24f;
        #pragma unroll
        for(int j=0;j<K;++j)
          #pragma unroll
          for(int h=0;h<4;++h) val[j][h]*=0x1p24f;
      }
    }
    float inv=__builtin_amdgcn_rcpf(divisor);
    #pragma unroll
    for(int j=0;j<K;++j) {
      unsigned s=0;
      #pragma unroll
      for(int h=0;h<4;++h) {
        float z=val[j][h];
        float q=z*inv;
        if constexpr(Math==1 || Math==2 || Math>=5)
          q=__builtin_fmaf(__builtin_fmaf(-divisor,q,z),inv,q);
        if constexpr(Math==5) if(extreme) q=z/divisor;
        if constexpr(Math==3 || Math==4)
          q=z/divisor;
        s|=(__float_as_uint(q+12582912.f)&255u)<<(8*h);
      }
      a[j]=s;
    }
    if(!blockIdx.x && t.log_code) {
      #pragma unroll
      for(int j=0;j<K;++j) t.log_code[route*192+lane+j*Lanes]=a[j];
      if(!lane) t.log_scale[route]=scale;
    }
  } else {
    scale=t.scales[route];
    #pragma unroll
    for(int j=0;j<K;++j) a[j]=t.codes[route*192+lane+j*Lanes];
  }
  int acc[Tile]={};
  #pragma unroll
  for(int j=0;j<K;++j) {
    #pragma unroll
    for(int i=0;i<Groups;++i) {
      unsigned word=a[j];
      if constexpr(Groups!=1) word=__shfl(word,Groups*sub+i,64);
      #pragma unroll
      for(int n=0;n<Tile;++n) acc[n]=dot(word,row[n][j][i],acc[n]);
    }
  }
  #pragma unroll
  for(int s=Span/2;s>0;s>>=1) {
    #pragma unroll
    for(int n=0;n<Tile;++n) acc[n]+=__shfl_xor(acc[n],s,Span);
  }
  __shared__ float values[8][Cols];
  if(sub<Tile) {
    int sum=0;
    #pragma unroll
    for(int n=0;n<Tile;++n) if(sub==n) sum=acc[n];
    const int col=offset+sub;
    float down=(float(sum)*scale)*t.step[expert*2048+start+col];
    values[route][col]=f32(bf(down))*prob;
  }
  __syncthreads();
  if(tid<Cols) {
    // All six balanced trees are used in the one-off reduction audit.
    int bit0=t.tree<2 ? 1 : (t.tree<4 ? 2 : 4);
    int bit1=(t.tree&1) ? (bit0==4?2:4) : (bit0==1?2:1);
    int bit2=7^bit0^bit1;
    float p0=values[0][tid]+values[bit0][tid];
    float p1=values[bit1][tid]+values[bit1^bit0][tid];
    float p2=values[bit2][tid]+values[bit2^bit0][tid];
    float p3=values[bit2^bit1][tid]+values[7][tid];
    t.y[start+tid]=bf(((p0+p1)+(p2+p3))*t.factor);
  }
}
}

extern "C" int tail(const uint16_t* gate,const unsigned* code,const float* scale,
    const unsigned* weight,const float* step,const int* ids,const float* prob,
    uint16_t* y,unsigned* log_code,float* log_scale,float factor,
    int mode,int tree,hipStream_t stream) {
  if(!gate||!weight||!step||!ids||!prob||!y||tree<0||tree>5 ||
     (mode<10&&(!code||!scale))||bool(log_code)!=bool(log_scale))return hipErrorInvalidValue;
  Task t{gate,code,scale,weight,step,ids,prob,y,log_code,log_scale,factor,tree};
  #define TEST(ID,N,L,F) case ID: tail_wave_mv<N,L,F><<<2048/N,8*L,0,stream>>>(t);break
  switch(mode) {
    TEST(1,2,8,false);
    TEST(2,4,16,false);
    TEST(3,4,32,false);
    TEST(4,8,32,false);
    TEST(5,8,64,false);
    TEST(6,16,64,false);
    TEST(13,4,32,true);
    TEST(14,8,32,true);
    TEST(15,8,64,true);
    TEST(16,16,64,true);
    case 21: tail_wave_mv<8,64,true,2><<<256,512,0,stream>>>(t);break;
    case 22: tail_wave_mv<8,64,true,4><<<256,512,0,stream>>>(t);break;
    case 23: tail_wave_mv<16,64,true,2><<<128,512,0,stream>>>(t);break;
    case 24: tail_wave_mv<16,64,true,4><<<128,512,0,stream>>>(t);break;
    case 25: tail_wave_mv<16,64,true,4,1><<<128,512,0,stream>>>(t);break;
    case 26: tail_wave_mv<16,64,true,4,2><<<128,512,0,stream>>>(t);break;
    case 27: tail_wave_mv<16,64,true,4,3><<<128,512,0,stream>>>(t);break;
    case 28: tail_wave_mv<16,64,true,4,4><<<128,512,0,stream>>>(t);break;
    case 29: tail_wave_mv<16,64,true,4,5><<<128,512,0,stream>>>(t);break;
    case 30: tail_wave_mv<16,64,true,4,6><<<128,512,0,stream>>>(t);break;
    case 31: tail_wave_mv<16,64,true,4,7><<<128,512,0,stream>>>(t);break;
    default:return hipErrorInvalidValue;
  }
  #undef TEST
  return hipGetLastError();
}

namespace {
template<int Math>
__global__ void sigmoid_check(const uint16_t* gate,const uint16_t* up,uint16_t* out,int size) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i<size) out[i]=bf(activation<Math>(gate[i],up[i]));
}
}
extern "C" int tail_grid(const uint16_t* gate,const uint16_t* up,uint16_t* out,
                         int n,int mode,hipStream_t stream) {
  if(!gate||!up||!out||n<=0)return hipErrorInvalidValue;
  #define GRID(M) case M:sigmoid_check<M><<<(n+255)/256,256,0,stream>>>(gate,up,out,n);break
  switch(mode) {
    GRID(0);
    GRID(2);
    GRID(3);
    GRID(5);
    GRID(6);
    GRID(7);
    default:return hipErrorInvalidValue;
  }
  #undef GRID
  return hipGetLastError();
}
