"""Local timestamps in the steady-state loop, for diagnostics only.

The caller appends 32*272*4*16 float slots to the usual history buffer.
Record each warp's summed elapsed clock ticks per repeated transition.
This changes scheduling: pair with uninstrumented ablations.
"""
LABELS = ("wait_key", "qk_issue", "wait_value", "pv_issue", "join_qk", "scale",
          "softmax", "join_pv_release", "rebase", "pack_publish", "release_key")


def inject(s, joint=False):
    a = s.index("    auto advance =")
    b = s.index("    int tile = first_tile + 1;", a)
    advance = s[a:b]
    markers = (
        "      pipeline_k.consumer_wait(smem_pipe_k_read);",
        "      mute::gemm(tiled_mma_qk,",
        "      pipeline_v.consumer_wait(smem_pipe_v_read);",
        "      mute::gemm(tiled_mma_pv,",
        "#if !defined(FLAGOS_DRAIN_QK_BEFORE_PV)",
        "      auto scores = scale_scores(",
        "      auto correction = softmax.template step_uniform<false>(",
        "#if defined(FLAGOS_EXPLICIT_PV_WAIT)",
        "      rebase_numerator(correction);",
        "      convert_and_sts(scores);",
        "#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)",
        "    };",
    )
    late="step_uniform<false, true>(" in advance
    if late:
        # The second (PV) group is drained inside step_uniform, after exp.
        # Do not insert any clock or bookkeeping between the two GEMMs
        # and this wait. The serialized control drains both groups early.
        assert advance.count("mate::warpsquad_wait<1>();")==1
        if joint:
            markers=list(markers)
            markers[4]="      mate::warpsquad_wait<1>();"
            markers[6]="      auto correction = softmax.template step_uniform<false, true>("
            markers[7]="      pipeline_v.consumer_release(smem_pipe_v_read);"
        else:
            advance=advance.replace("mate::warpsquad_wait<1>();","mate::warpsquad_wait<0>();")
            advance=advance.replace("step_uniform<false, true>(","step_uniform<false>(")
    if "#if defined(FLAGOS_EXPLICIT_PV_WAIT)" not in advance and not (late and joint):
        # The joined schedule retires both MMA submissions before Softmax.
        wait="      mate::warpsquad_wait<0>();"
        assert advance.count(wait)==1 and advance.count("mate::warpsquad_commit_batch();")==2
        markers=list(markers)
        markers[4]=wait
        markers[7]="      pipeline_v.consumer_release(smem_pipe_v_read);"
        if not joint:
            # Diagnostic: serialize QK; enclose the PV issue and its wait in
            # one region. Never insert a clock between commit and wait.
            advance=advance.replace(markers[2],wait+"\n"+markers[2])
            markers[4]="      // diagnostic pv retired"
            pos=advance.index(wait,advance.index(markers[3]))+len(wait)
            advance=advance[:pos]+"\n"+markers[4]+advance[pos:]
        else:
            advance=advance.replace(wait,"      // paired drain\n"+wait)
            markers[4]="      // paired drain"
    for i, marker in enumerate(markers):
        if advance.count(marker) != 1:
            raise RuntimeError(marker)
        if joint and late and 2<=i<=6:
            continue
        if joint and late and i==7:
            advance=advance.replace(marker,
                "      unsigned int t7 = clock64();\n      times[6] += t7 - t1;\n"+marker)
            continue
        # An inline asm between commit and wait resets mcc's TCE tracking.
        stamp = "      unsigned int t%d = clock64();\n" % i
        # Measuring between the two MMA launches is only valid in the
        # serialized build. Keep each asynchronous pair in a single region.
        if joint and 2 <= i <= 4:
            stamp = "      unsigned int t%d = t1;\n" % i
        if i:
            stamp += "      times[%d] += t%d - t%d;\n" % (i-1, i, i-1)
        advance = advance.replace(marker, stamp + marker)
    s = s[:a] + "    unsigned int times[11] = {};\n" + advance + s[b:]
    return s.replace("    // Finish the last probability", """
    if ((thread_idx & 31) == 0) {
        int gi = m_coord * NumMmaWarpSquads + consumer_idx;
        float* stats = params.boundary_state + 32 * 256 * StateGroupElements;
        stats += ((head * 272 + gi) * 4 + thread_idx / 32) * 16;
        for (int k=0;k<11;++k) stats[k] = times[k];
        stats[11] = tiles - first_tile - 1;
    }

    // Finish the last probability""")
