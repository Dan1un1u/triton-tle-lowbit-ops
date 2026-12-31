"""Map the unchanged 128-channel quantization to a lane subgroup.

Keep all RMS and rotary operations in their original order, including the
BF16 cast immediately preceding quantization. K and V stay in their original
physical pages. The lean variant replaces only the warp maximum.
"""
from generate import replace


def apply(s, parts):
    masks=[int(p[3:]) for p in parts if p.startswith("sub")]
    if masks:
        n,=masks
        assert n in (4,8,16,32) and {"lane","split4","noedge","const"} <= set(parts)
        tile=128 if "long" not in parts else 256
        assert n*32%tile==0
        i=s.index('  const int token = is_q ?')
        j=s.index('  const __mt_bfloat16 *__restrict__ data =',i)
        body="""
  if constexpr (Kind==0) {
    constexpr int span=LANES, repeat=32/span;
    const int t=(int(blockIdx.x)*TILE+tid)/(32*span);
    const int h=((int(blockIdx.x)*TILE+tid)/span)%32;
    const int l=lane%span;
    const int64_t pos=positions[t];
    const auto *trig=cos_sin_cache + pos * 128;
    const auto *a=q+t*5120+h*128;
    float x[repeat][4], sums[repeat];
    #pragma unroll
    for(int r=0;r<repeat;r++) {
      #pragma unroll
      for(int i=0;i<4;i++) x[r][i]=__bfloat162float(a[l+r*span+i*32]);
      sums[r]=x[r][0]*x[r][0]+x[r][1]*x[r][1]+x[r][2]*x[r][2]+x[r][3]*x[r][3];
    }
    #pragma unroll
    for(int stride=repeat/2;stride>0;stride>>=1) {
      #pragma unroll
      for(int r=0;r<stride;r++) sums[r]+=sums[r+stride];
    }
    float norm=sums[0];
    #pragma unroll
    for(int m=span/2;m>0;m>>=1) norm+=__shfl_xor_sync(0xffffffffu,norm,m);
    float inv=fast_rsqrt(norm*(1.0f/128.0f)+eps);
    float peak=0.f;
    #pragma unroll
    for(int r=0;r<repeat;r++){
      #pragma unroll
      for(int u=0;u<2;++u) {
        int c=l+r*span+u*32;
        float C=__bfloat162float(trig[c]), S=__bfloat162float(trig[c+64]);
        float A=x[r][u]*inv*__bfloat162float(q_weight[c]);
        float B=x[r][u+2]*inv*__bfloat162float(q_weight[c+64]);
        float X=__bfloat162float(__float2bfloat16_rn(A*C-B*S));
        float Y=__bfloat162float(__float2bfloat16_rn(B*C+A*S));
        x[r][u]=X;x[r][u+2]=Y;
        peak=fmaxf(peak,fmaxf(fabsf(X),fabsf(Y)));
      }
    }
    #pragma unroll
    for(int m=span/2;m>0;m>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,m));
    const float step=peak>0 ? peak*(1.0f/127.0f) : 1.f;
    const float reciprocal=__fdividef(1.0f,step);
    #pragma unroll
    for(int u=0;u<4;++u) {
      #pragma unroll
      for(int r=0;r<repeat;r++)
         q_codes[(t*32+h)*128+l+r*span+32*u]=quantized_code(x[r][u],step,reciprocal);
    }
    if(l==0)q_scales[t*32+h]=step;
    return;
  }
"""
        if "long" in parts:
            assert n>=8
        s=s[:i]+body.replace("LANES",str(n)).replace("TILE",str(tile))+s[i:]
        s=replace(s,"fused_writeback<0><<<batch*8,128,0,stream>>>",
                  f"fused_writeback<0><<<batch*{32*n//tile},{tile},0,stream>>>")
    if 'maximum' in parts:
        i=s.index('#pragma unroll',s.index('  float max_value ='))
        j=s.index('  const float scale = max_value',i)
        s=s[:i]+"""  max_value=__uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(max_value)));
"""+s[j:]
    return s
