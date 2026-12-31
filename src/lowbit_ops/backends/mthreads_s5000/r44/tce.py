"""Match TCE commits/waits in one basic block, before branching on Softmax."""


def schedule(s,flag):
    if "FLAGOS_KEEP_K_UNTIL_SCORES_READY 1" in s or "auto advance =" not in s:
        raise ValueError("Keep the frozen K release point")
    a=s.index("      mute::gemm(tiled_mma_qk,",s.index("    auto advance ="))
    b=s.index("      auto scores = scale_scores(",a)
    c=s.index("#if defined(FLAGOS_EXPLICIT_PV_WAIT)",b)
    d=s.index("      pipeline_v.consumer_release(smem_pipe_v_read);",c)
    e=s.index("      rebase_numerator(correction);",d)
    def find(substr):
        row,=[line for line in s[a:b].splitlines() if substr in line]
        return row+"\n"
    q=find("mute::gemm(tiled_mma_qk,")
    pv=find("mute::gemm(tiled_mma_pv,")
    v=find("pipeline_v.consumer_wait(")
    commit="      mate::warpsquad_commit_batch();\n"
    drain="      mate::warpsquad_wait<0>();\n"
    if flag=="joint":
        body=v+q+pv+commit+drain
    elif flag=="join":
        body=q+commit+v+pv+commit+drain
    elif flag=="separate":
        body=q+commit+drain+v+pv+commit+drain
    elif flag=="joinv":
        body=v+q+commit+pv+commit+drain
    elif flag=="waitq":
        body=q+commit+v+pv+commit+"      mate::warpsquad_wait<1>();\n"+drain
    else:
        raise ValueError(flag)
    return s[:a]+body+s[b:c]+s[d:]
