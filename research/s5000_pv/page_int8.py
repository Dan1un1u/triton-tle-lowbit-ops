"""Per-page P127 and real INT32 SQMMA. Only an FP32 numerator crosses pages."""


def page_int8(s,sm):
    # For every page j compress P against m_j, keep row_max=M_j the
    # running peak. The left-in-flight product from j-1 must first be
    # multiplied by 2**(m_(j-1)-M_(j-1)), then rebased to M_j.
    a=sm.index("    // A row whose local maxima",sm.index("  step_uniform("))
    b=sm.index("      MUTLASS_PRAGMA_UNROLL",a)
    sm=sm[:a]+"    {\n"+sm[b:]
    sm=sm.replace("scaled_anchor(i) = fmaf(local_max, query_scales(i), -6.988684686772166f);",
                  "scaled_anchor(i) = fmaf(tile_max(i), query_scales(i), -6.988684686772166f);")
    a=sm.index("        row_sum(i) += v2f32_sum_0.x;",sm.index("  step_uniform("))
    b=sm.index("\n      }",a)
    sm=sm[:a]+"""        float weight = exp2f((tile_max(i) - row_max(i)) * query_scales(i));
        scaled_anchor(i) = weight;
        row_sum(i) += (v2f32_sum_0.x+v2f32_sum_0.y)*weight;"""+sm[b:]
    s=s.replace("    auto transfer_state =",
                "    auto combined = make_fragment_like<float>(acc_pv);\n    clear(combined);\n    auto transfer_state =")
    s=s.replace("float(acc_pv(i)) * (1.f / 127.f)","combined(i) * (1.f / 127.f)")
    a=s.index("    auto rebase_numerator =")
    b=s.index("    if constexpr (ReadsHistory) {",a)
    s=s[:a]+"""
    auto left = make_fragment_like(scaled_anchor);
    clear(left);
    auto rebase_numerator = [&](auto const& correction) {
      auto rows = make_tensor(acc_pv.data(),layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
      auto all = make_tensor(combined.data(), layout_acc_mn(tiled_mma_pv, combined.layout()));
      MUTE_UNROLL
      for (int r=0;r<size<0>(rows);r++) {
        MUTE_UNROLL
        for (int j=0;j<size<1>(rows);j++)
          all(r,j) = fmaf(float(rows(r,j)),left(r),all(r,j))*correction(r);
      }
      clear(acc_pv);
      left=scaled_anchor;
    };

""" + s[b:]
    s=s.replace("    auto advance =", "    left=scaled_anchor;\n    auto advance =")
    return s.replace("      transfer_state(mute::true_type{});", """
      auto one = make_fragment_like(scaled_anchor);
      fill(one,1.f);
      rebase_numerator(one);
      transfer_state(mute::true_type{});"""),sm
