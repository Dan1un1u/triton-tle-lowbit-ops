"""Delay the P8 mass reduction until the next mate group, diagnostic only.

The prior page's probability has already been published. If its unpack
hides behind the next matrix pair, its cost should appear in the same
wait window as the matrix operations. Never move a wait, barrier or
publication. Flush the final four words before transferring the state.
"""
from generate import replace


def carry(s, sm, flag):
    assert "peak_any" in sm and "row_sum(i) *= factor;" in sm
    sm=replace(sm,"        row_sum(i) += add;", "        // Sum the E4M3 payload in the main loop.")
    defs="""
    using R4 = float __attribute__((ext_vector_type(4)));
    using P4 = decltype(__musa_f2e4m3_rn_bst4(R4{}));
    P4 pending[4];
    auto retain_mass = [&](auto& scores) {
      auto row = make_tensor(scores.data(), layout_acc_mn(tiled_mma_qk, scores.layout()));
      static_assert(decltype(size<0>(row))::value==2 && decltype(size<1>(row))::value==8);
      MUTE_UNROLL
      for (int i=0; i<2; ++i) {
        R4 f={row(i,0),row(i,1),row(i,2),row(i,3)};
        R4 t={row(i,4),row(i,5),row(i,6),row(i,7)};
        pending[2*i] = __musa_f2e4m3_rn_bst4(f);
        pending[2*i+1] = __musa_f2e4m3_rn_bst4(t);
      }
    };
    auto add_mass = [&]() {
      MUTE_UNROLL
      for (int i=0; i<2; ++i) {
        auto p0=__musa_e4m32f16_rn_bst4(pending[2*i]);
        auto p1=__musa_e4m32f16_rn_bst4(pending[2*i+1]);
        auto v0=float(p0[0])+float(p1[0]);
        auto v1=float(p0[1])+float(p1[1]);
        auto v2=float(p0[2])+float(p1[2]);
        auto v3=float(p0[3])+float(p1[3]);
        get<0>(softmax_state)(i) += (v0+v2)+(v1+v3);
      }
    };
"""
    s=replace(s,"    clear(scaled_anchor);","    clear(scaled_anchor);"+defs)
    publish="      convert_and_sts(scores);"
    assert s.count(publish)==2
    s=s.replace(publish, "      retain_mass(scores);\n"+publish)
    if flag=="diagrenstore":
        return s.replace(publish,publish+"\n      add_mass();"),sm
    a=s.index("    auto advance =")
    b=s.index("    // Finish the last probability",a)
    loop=s[a:b]
    if flag=="diagrenearly":
        pat="      pipeline_k.consumer_wait(smem_pipe_k_read);"
        loop=replace(loop,pat,"      add_mass();\n"+pat)
    else:
        pat="      mate::warpsquad_wait<1>();"
        assert flag in ("diagrenwait","diagrenready")
        loop=replace(loop,pat,("      add_mass();\n"+pat if flag=="diagrenwait" else pat+"\n      add_mass();"))
    tail=s[b:]
    pat="    mate::warpsquad_wait<0>();"
    tail=replace(tail,pat,"    add_mass();\n"+pat)
    return s[:a]+loop+tail,sm
