"""Variant generators for the unused LSE and lane-mapped BF16 vector store."""
from pathlib import Path
import os
import hashlib
from generate import replace


def tail(mu,n):
    root=Path(os.environ.get("FLAGOS_S5000_ROOT","/data/flagos-qwen3-s5000"))
    repo=Path(os.environ.get("S5000_MUTLASS",root/"baselines/qwen3-30b-s5000-20261206/history-mutlass"))
    rel="collective/fmha_collective_epilogue.hpp"
    f=(repo/"experimental/fmha"/rel).read_bytes()
    assert hashlib.sha256(f).hexdigest()=="254944f2fdbed116a456a08a0ae70a9953830b5dc67ade8757de450e4b7f10a4"
    h=f.decode().replace('#pragma once','')
    h=replace(h,"        tOgLSE_mn(i, _0{}) = lse(i);","")
    if n==81:
        h=replace(h,"if (consumer_qo_coord * get<0>(EpilogueTileShape{}) + get<0>(tOcO_mn(i, 0)) < get<0>(problem_size))", "if (consumer_qo_coord < 256)")
    if 82<=n<=89:
        i=h.index('    MUTLASS_PRAGMA_UNROLL',h.index('tCvt_frg(i) = mutlass::NumericArrayConverter'))
        j=h.index('\n  }\n};',i)
        group={82:1,83:2,84:4,85:8,86:2,87:4,88:8,89:2}[n]
        # Measured MP31 m32n128k64 ownership. Eight neighbouring lanes own a
        # row in chunks of 8, offsets 0,8,16,... per lane. A second such row
        # starts 16 positions later. This specialization is for Q=8192 only.
        base="""
    if (consumer_qo_coord<256) {
      constexpr int N=WIDTH;
      using U=uint16_t;
      using V=U __attribute__((ext_vector_type(N)));
      int row=consumer_qo_coord*32 + (thread_idx>>3);
      int head=get<1>(blk_coord);
      int c=thread_idx&7;
      U* dst=reinterpret_cast<U*>(params.ptr_O)+(row*32+head)*128;
      static_assert(size(acc_cvt)==32);
      MUTE_UNROLL
      for(int r=0;r<2;++r){
        MUTE_UNROLL
        for(int j=0;j<16;j+=N){
          U* out=dst+r*16*32*128+j*8;
          BODY
        }
      }
    }
"""
        if n==82:
            body="out[c]=reinterpret_cast<U&>(acc_cvt(r*16+j));"
        elif n==89:
            body="""
          unsigned a=reinterpret_cast<U&>(acc_cvt(r*16+j));
          unsigned b=reinterpret_cast<U&>(acc_cvt(r*16+j+1));
          unsigned swap=__shfl_xor_sync(uint32_t(-1),c&1?a:b,1);
          unsigned pair=(c&1?swap:a) | ((c&1?b:swap)<<16);
          reinterpret_cast<unsigned*>(out)[(c>>1)+(c&1)*4]=pair;
"""
        else:
            body="""
          __shared__ U work[16*32*N] __attribute__((aligned(16)));
          U* slab=work+(int(threadIdx.x)>>5)*32*N;
          MUTE_UNROLL
          for(int p=0;p<N;p++) slab[WHERE]=reinterpret_cast<U&>(acc_cvt(r*16+j+p));
          __syncwarp();
          auto v=*reinterpret_cast<V*>(slab+READ_OFFSET);
          __syncwarp();
          *reinterpret_cast<V*>(out+N*c)=v;
"""
            if n<86:
                body=body.replace('WHERE','(thread_idx&31)+32*p').replace('READ_OFFSET',
                            '(thread_idx&24)+(c/(8/N))*32+c*N%8')
            else:
                body=body.replace('WHERE','(thread_idx&24)*N+c+8*p').replace('READ_OFFSET','(thread_idx&31)*N')
        h=h[:i]+base.replace('WIDTH',str(group)).replace('BODY',body)+h[j:]
    assert 80<=n<=89
    mu=replace(mu,'#include "'+rel+'"',h)
    mu+="""
extern "C" void flagos_coord(int lane,int* ptr) {
  typename Mainloop::TiledMmaPV mma;
  auto coord=mma.get_thread_slice(lane).partition_C(make_identity_tensor(make_shape(_32{},_128{})));
  for (int j=0;j<32;++j) ptr[j]=128*int(get<0>(coord(j)))+int(get<1>(coord(j)));
}
"""
    return mu
