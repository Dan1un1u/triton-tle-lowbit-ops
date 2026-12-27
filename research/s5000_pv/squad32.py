"""Test a smaller load group while keeping each SQMMA squad 128-aligned."""
import hashlib
import os
from pathlib import Path
from generate import replace


def compact(s,mu,n):
    root=Path(os.environ.get("FLAGOS_S5000_ROOT","/data/flagos-qwen3-s5000"))
    inc=Path(os.environ.get("S5000_MUTLASS",root/"baselines/qwen3-30b-s5000-20261206/history-mutlass"))
    rel="kernel/fmha_paged_kernel_tme_warpspecialzed.hpp"
    body=(inc/"experimental/fmha"/rel).read_bytes()
    assert hashlib.sha256(body).hexdigest()=="d15049c9ea9aaa26845febaf81f10e308474401bd4b29e9ca80ab1c157404a6a"
    assert n in (1,2,3,4)
    # Place intact consumer squads at the start, then launch only the
    # live producer warps at the end. No change to barrier counts.
    h=body.decode().replace('#pragma once','')
    h=replace(h, '(NumLoadWarpSquads + NumMmaWarpSquads) * NumThreadsPerWarpSquad;',
              f'NumMmaWarpSquads * NumThreadsPerWarpSquad + {n} * NumThreadsPerWarp;')
    h=replace(h,'warp_squad_idx - static_cast<int>(WarpSquadRole::Consumer0);','warp_squad_idx;')
    h=replace(h,'if (warp_squad_role == WarpSquadRole::Producer) {','if (warp_squad_idx == NumMmaWarpSquads) {')
    h=replace(h,'const int producer_warp = warp_idx;', 'const int producer_warp = warp_idx_in_warp_squad;')
    if n==1:
        s=replace(s,'static_assert(LoadQK != LoadV);','static_assert(LoadQK || LoadV);')
        s=replace(s,'load_paged_tiles<true,false>', 'load_paged_tiles<true,true>')
        s=replace(s,'} else if (warp_idx == 1) {','} else if (false) {')
    mu=replace(mu,'#include "'+rel+'"',h)
    return s,mu
