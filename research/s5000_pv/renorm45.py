"""Measure replacing the historical denominator by the actual E4M3 payload.

Only diagnostic candidates are generated. Each pair of rows keeps the FP32
guard sum (it bounds all elements). Normalize from the codes *after* any
rebase, leaving the protected prefix, causal tail and decode untouched.
"""
from generate import replace


def denominator(sm, flag):
    assert flag in {"diagren", "diagrenhalf", "diagrenscalar"}
    # retile_S changes the order for publication. Replicate the same pack in
    # the original score coordinates so row indices stay correct. Inspect IR
    # for common subexpression elimination rather than assuming it.
    assert "peak_any" in sm and "row_sum(i) *= factor;" in sm
    sm = replace(sm,"        row_sum(i) += add;", "        // Add rounded P after rebase.")
    if flag=="diagren":
        reduce="""
      auto s0 = float(p0[0])+float(p1[0]);
      auto s1 = float(p0[1])+float(p1[1]);
      auto s2 = float(p0[2])+float(p1[2]);
      auto s3 = float(p0[3])+float(p1[3]);
      row_sum(i) += (s0+s2)+(s1+s3);
"""
    elif flag=="diagrenhalf":
        reduce="""
      auto s = p0+p1;
      auto lo = s[0]+s[2];
      auto hi = s[1]+s[3];
      row_sum(i) += float(lo)+float(hi);
"""
    else:
        reduce="""
      float sum0 = (float(p0[0])+float(p0[1]))+(float(p0[2])+float(p0[3]));
      float sum1 = (float(p1[0])+float(p1[1]))+(float(p1[2])+float(p1[3]));
      row_sum(i) += sum0+sum1;
"""
    check = """
    MUTLASS_PRAGMA_UNROLL
    for (int i=0; i<size<0>(acc_qk_mn); ++i) {
      using F4 = float __attribute__((ext_vector_type(4)));
      static_assert(decltype(size<1>(acc_qk_mn))::value == 8);
      F4 f0={acc_qk_mn(i,0),acc_qk_mn(i,1),acc_qk_mn(i,2),acc_qk_mn(i,3)};
      F4 f1={acc_qk_mn(i,4),acc_qk_mn(i,5),acc_qk_mn(i,6),acc_qk_mn(i,7)};
      auto p0=__musa_e4m32f16_rn_bst4(__musa_f2e4m3_rn_bst4(f0));
      auto p1=__musa_e4m32f16_rn_bst4(__musa_f2e4m3_rn_bst4(f1));
""" + reduce + """
    }
"""
    return replace(sm,"    return correction;\n  }",check+"    return correction;\n  }")
