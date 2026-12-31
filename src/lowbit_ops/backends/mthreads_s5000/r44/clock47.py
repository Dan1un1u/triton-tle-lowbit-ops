"""TME-pair local interval probes. Compiling diagnostics requires extra state.

Use ONLY the matching clock_pairs47.py launcher. Record one accumulator per
warp, not one per CTA. Clocking the two live MMA groups separately is invalid
for the mcc TCE tracking pass. Keep asynchronous math together. The second
control drains each group, measuring a different program.
"""

from generate import replace

JOINT = ["wait_pair_prefetch", "paired_math_and_rebase", "publish", "release"]
DRAIN = ["wait_pair_prefetch", "qk_drain", "pv_drain", "scale", "softmax_rebase", "publish", "release"]


def observe(s, flag):
    assert flag in ("diagwatch","diagdrain")
    joint=flag=="diagwatch"
    begin=s.index("    auto advance =")
    end=s.index("    int tile = first_tile + 1;",begin)
    loop=s[begin:end]
    assert "pipeline_v" not in loop
    wait="      mate::warpsquad_wait<1>();"
    assert loop.count(wait)==1
    markers=["      pipeline_k.consumer_wait(smem_pipe_k_read);", "      mute::gemm(tiled_mma_qk,"]
    if not joint:
        pv="      mute::gemm(tiled_mma_pv,"
        loop=replace(loop,pv,"      mate::warpsquad_wait<0>();\n"+pv)
        loop=replace(loop,wait,"      mate::warpsquad_wait<0>();")
        loop=replace(loop,"step_uniform<false, true>(","step_uniform<false>(")
        markers += [pv,"      auto scores = scale_scores(","      auto correction = softmax.template step_uniform<false>("]
    markers += ["      convert_and_sts(scores);","#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)", "    };"]
    names=JOINT if joint else DRAIN
    assert len(markers)==len(names)+1
    assert sorted(loop.index(m) for m in markers)==[loop.index(m) for m in markers]
    for i,m in enumerate(markers):
        code=f"      unsigned wc{i}=clock64();\n"
        if i:
            code+=f"      intervals[{i-1}] += wc{i}-wc{i-1};\n"
        loop=replace(loop,m,code+m)
    s=s[:begin]+"    unsigned intervals[7]={};\n"+loop+s[end:]
    marker="    // Finish the last probability"
    return replace(s,marker,"""
    if ((thread_idx & 31)==0 && thread_idx<128 && head<32) {
      int group = m_coord * NumMmaWarpSquads + consumer_idx;
      if (group>=0 && group<256 && thread_idx>=0 && head>=0) {
        float* rec=params.boundary_state+32*256*StateGroupElements;
        rec+=((head*256+group)*4+thread_idx/32)*8;
        MUTE_UNROLL
        for (int j=0;j<7;j++) rec[j]=intervals[j];
        rec[7]=tiles-first_tile-1;
      }
    }
"""+marker)
