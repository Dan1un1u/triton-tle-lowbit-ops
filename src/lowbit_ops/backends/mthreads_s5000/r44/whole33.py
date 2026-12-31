"""A device-side ceiling probe without the FP32 inter-kernel handoff.

Consumes every page, including the prefix, with the same E4M3 SQMMA.
No uncalibrated route here is eligible for vLLM. Only Q>=8K with pre-existing
history is supported; Q rows in the final partial CTA still use causal bounds.
"""
import hashlib
import os
from pathlib import Path
from generate import replace


def entry():
    root=Path(os.environ.get("FLAGOS_S5000_ROOT","/data/flagos-qwen3-s5000"))
    inc=Path(os.environ.get("S5000_MUTLASS",root/"baselines/qwen3-30b-s5000-20261206/history-mutlass"))
    rel="kernel/fmha_paged_kernel_tme_warpspecialzed.hpp"
    body=(inc/"experimental/fmha"/rel).read_bytes()
    assert hashlib.sha256(body).hexdigest()=="d15049c9ea9aaa26845febaf81f10e308474401bd4b29e9ca80ab1c157404a6a"
    return rel,body.decode().replace('#pragma once','')


def whole(s,mu,flag):
    assert flag in ("whole","wholeplain","wholeraw","wholelean","wholestride","wholeloop","wholelight","wholebar")
    rel,h=entry()
    if flag in ("whole","wholeplain"):
        h=replace(h,'if constexpr (!CollectiveMainloop::WritesHistory) {','if constexpr (true) {')
    mu=replace(mu,'#include "'+rel+'"',h)
    i=s.index('    // Match the boundaries')
    j=s.index('\n  }',i)
    s=s[:i]+'''    constexpr int M=size<0>(TileShape{});
    int stop=(query_tile+1)*M;
    if (stop>query_count) stop=query_count;
    return (context-query_count+stop+63)/64;'''+s[j:]
    s=replace(s,'    const int unmasked = WritesHistory ? tiles : min(tiles, covered / size<1>(TileShape{}));',
              '    const int unmasked = min(tiles, covered / size<1>(TileShape{}));')
    s=replace(s,'    if constexpr (!WritesHistory) {\n      for (; tile < tiles;', '    {\n      for (; tile < tiles;')
    s=replace(s,'auto causal_mask, int, const float* pre)', 'auto causal_mask, int key_start, const float* pre)')
    s=replace(s,'static_assert(WritesHistory && !decltype(causal_mask)::value);','static_assert(WritesHistory);')
    s=replace(s,'      return score;', '''      if constexpr (decltype(causal_mask)::value) {
        MUTE_UNROLL
        for(int i=0;i<size<0>(coords_mn);++i){
          int q = get<0>(coords_mn(i,0));
          int last = get<1>(problem_size)-q_count+q-key_start;
          MUTE_UNROLL
          for(int j=0;j<size<1>(coords_mn);++j){
            if(get<1>(coords_mn(0,j))>last)score_mn(i,j)=-std::numeric_limits<float>::infinity();
          }
        }
      }
      return score;''')
    if flag=='wholeraw':
        # A pure history timing screen. It has no final output.
        return s,mu
    s=replace(s,'''    if constexpr (WritesHistory) {
      transfer_state(mute::true_type{});''','''    if constexpr (false) {
      transfer_state(mute::true_type{});''')
    if flag not in ('whole','wholeplain'):
        # Relay the output base through the unused history argument. The
        # complete ABI has not changed. There is no consumer of the LSE.
        mu=replace(mu,'q_scale,k_scale,k_scale_stride,boundary_state}', 'q_scale,k_scale,k_scale_stride,reinterpret_cast<float*>(out)}')
        lo=s.index('      return make_tuple(acc_pv, lse);')
        code="""
      auto coord = thr_mma_pv.partition_C(make_identity_tensor(take<0,2>(TileShapePDV{})));
      const float* bias = params.k_scale+params.page_count*params.scale_page_stride+kv_head*128;
      const float* step = bias+512;
      auto* acc_dst = reinterpret_cast<mutlass::bfloat16_t*>(params.boundary_state);
      int query_base=(m_coord*NumMmaWarpSquads+consumer_idx)*32;
      if(query_base<q_count) {
        MUTE_UNROLL
        for (int i=0; i<NumeratorValues; ++i) {
          int d = get<1>(coord(i));
          int x = query_base+get<0>(coord(i));
          acc_dst[(x*32+head)*128+d]=mutlass::bfloat16_t(fmaf(acc_pv(i),step[d],bias[d]));
        }
      }
"""
        if flag=='wholelight':
            code=code.replace('fmaf(acc_pv(i),step[d],bias[d])','acc_pv(i)')
        if flag=='wholeloop':
            code=code.replace('MUTE_UNROLL','#pragma unroll 4')
        if flag in ('wholestride','wholebar'):
            code=code.replace('          int d =','          asm volatile("" ::: "memory");\n          int d =')
        s=s[:lo]+code+s[lo:]
    elif flag!='wholeplain':
        s=replace(s,'      return make_tuple(acc_pv, lse);','''      auto coord = thr_mma_pv.partition_C(make_identity_tensor(take<0,2>(TileShapePDV{})));
      const float* bias = params.k_scale+params.page_count*params.scale_page_stride+kv_head*128;
      const float* step = bias+512;
      MUTE_UNROLL
      for (int i=0; i<NumeratorValues; ++i) {
        int d = get<1>(coord(i));
        acc_pv(i) = fmaf(acc_pv(i),step[d],bias[d]);
      }
      return make_tuple(acc_pv, lse);''')
    return s,mu
