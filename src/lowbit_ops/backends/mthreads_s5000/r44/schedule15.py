"""Shorter Vector/SQMMA dependency chains without early K reuse."""
from generate import replace


def schedule(s,sm,flag):
    if flag=="fold":
        # We already wait for both QK and PV. Apply numerator scaling only
        # to rows that actually changed exponent base in the online guard.
        a=sm.index("    constexpr float limit = 448.f;")
        b=sm.index("    return correction;",a)
        block=sm[a:b]
        block=replace(block,"          correction(i) = factor;", """
          auto pv_rows = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
          MUTLASS_PRAGMA_UNROLL
          for (int n = 0; n < size<1>(pv_rows); ++n) pv_rows(i,n) *= factor;""")
        sm=sm[:a]+block+sm[b:]
    elif flag=="movev":
        # After the explicit drain, V's previous page can be returned even
        # while next-P Softmax is being computed. Leave all K barriers alone.
        i=s.index("    auto advance =")
        a=s.index("      auto scores = scale_scores(",i)
        b=s.index("      pipeline_v.consumer_release(smem_pipe_v_read);",a)
        c=s.index("      rebase_numerator(correction);",b)
        assert "mate::warpsquad_wait<0>();" in s[i:a]
        s=s[:a]+s[b:c]+s[a:b]+s[c:]
    elif flag=="reuse":
        # A prepacked dense page contains only real token scales. No change
        # to the physical KV page table or to the history/causal split.
        s=replace(s,"      if (page_valid) {", "      if (true) {")
        s=replace(s,"const volatile float* scales, bool page_valid", "const float* scales, bool page_valid")
        s=replace(s,"-> const volatile float*", "-> const float*")
    elif flag in ("burstks","pairks"):
        a=s.index("      auto rescale = [&](auto masked)")
        b=s.index("      return score;",a)
        size=4 if flag=="burstks" else 2
        s=s[:a]+"""
      using F = float __attribute__((ext_vector_type(WIDTH)));
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(coords_mn); j+=WIDTH) {
        F sc;
        MUTLASS_PRAGMA_UNROLL
        for (int n=0;n<WIDTH;n++) sc[n]=scales[get<1>(coords_mn(0,j+n))];
        MUTLASS_PRAGMA_UNROLL
        for (int i=0;i<size<0>(coords_mn);i++) {
          F raw;
          MUTLASS_PRAGMA_UNROLL
          for (int n=0;n<WIDTH;n++) raw[n]=float(raw_mn(i,j+n));
          F y = OPMUL;
          MUTLASS_PRAGMA_UNROLL
          for (int n=0;n<WIDTH;n++) score_mn(i,j+n)=y[n];
        }
      }
""".replace("WIDTH",str(size)).replace("OPMUL","__musa_mul_f_bst4_vv(raw,sc)" if size==4 else "raw*sc")+s[b:]
    elif flag=="steady":
        # Keep the same float pre-sum and the same >448 growth rule.
        sm=replace(sm,"    if (__any_sync(uint32_t(-1), grow)) {",
                      "    if (__builtin_expect(bool(__any_sync(uint32_t(-1), grow)), false)) {")
    elif flag=="binary":
        # Compute max shift from the exponent bits. FP32 sums are nonnegative.
        a=sm.index("    constexpr float limit = 448.f;")
        b=sm.index("    return correction;",a)
        body=sm[a:b].replace("float peak = page_sum(i);","unsigned peak = __float_as_uint(page_sum(i));")
        body=replace(body,"if (peak > limit)", "if (peak > __float_as_uint(limit))")
        body=replace(body,"int(__float_as_uint(peak)>>23)", "int(peak>>23)")
        sm=sm[:a]+body+sm[b:]
    elif flag=="guard":
        # Separate the stable fast path from invalid K pages. In this caller
        # physical pages are always gathered into a dense, all-valid buffer.
        s=replace(s,"      if (page_valid) {", "      if (__builtin_expect(page_valid,1)) {")
    else:
        raise ValueError(flag)
    return s,sm
