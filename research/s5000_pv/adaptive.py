"""Exponent-sum guard for the E4M3 history. See reference.py for numerics."""


def guarded(s, sm, flag):
    # Start from an explicit first-page peak. On following pages each lane
    # already needs the sum of its eight nonnegative exponents. Its largest
    # exponent cannot exceed that sum. Rebase only when the sum exceeds the
    # finite code threshold, else avoid a second (max) reduction per lane.
    start = sm.index("    // A row whose local maxima",sm.index("  step_uniform("))
    limit = sm.index("    return correction;",start)
    loop = sm.index("      MUTLASS_PRAGMA_UNROLL\n      for (int j = 0; j < size<1>(acc_qk_mn); j += 4)",start)
    helper = sm[loop:limit]
    helper = helper.replace("        row_sum(i) += v2f32_sum_0.x;\n        row_sum(i) += v2f32_sum_0.y;",
                            """        float add = v2f32_sum_0.x + v2f32_sum_0.y;
        page_sum(i) = add;
        grow |= add > limit;
        row_sum(i) += add;""")
    first = sm.index("#if defined(FLAGOS_HISTORY_SHIFTED_ANCHOR)",sm.index("  step_uniform("))
    power = 6 if flag=="sum" else 5 if flag=="wide" else 4
    sm = sm[:first]+"""
    constexpr float limit = 448.f;
    auto page_sum = make_fragment_like(row_max);
    bool grow = false;
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_qk_mn); ++i) {
      const Element query_scale = query_scales(i);
      const Element scale_max = row_max(i);
"""+helper+"""
    if (__any_sync(uint32_t(-1), grow)) {
      MUTE_UNROLL
      for (int i = 0; i < size(page_sum); ++i) {
        float peak = page_sum(i);
        for_each(make_seq<red_rank>{}, [&](auto r) {
          MUTE_UNROLL
          for (int j=1; j<shape<r>(reduction_target_qk); j*=2)
            peak = max(peak,__shfl_xor_sync(uint32_t(-1),peak,stride<r>(reduction_target_qk)*j));
        });
        if (peak > limit) {
          int shift = int(__float_as_uint(peak)>>23) - 127 - """+str(power)+""";
          const float factor = __uint_as_float((127-shift)<<23);
          row_max(i) += float(shift);
          row_sum(i) *= factor;
          correction(i) = factor;
          MUTE_UNROLL
          for (int j=0; j<size<1>(acc_qk_mn); ++j) acc_qk_mn(i,j) *= factor;
        }
      }
    }
""" + sm[limit:]
    # Initialize from page 0's actual dot products, before exponentiation.
    b = s.index("      } else {\n        softmax.template step_uniform<false>(")
    src = s.index("        softmax.template step_uniform<false>(",b)
    s=s[:src]+"""
        auto score_rows = make_tensor(scores.data(), layout_acc_mn(tiled_mma_qk, scores.layout()));
        auto reduce = reduction_target_n(tiled_mma_qk);
        constexpr int rank_n = decltype(rank(reduce))::value;
        MUTE_UNROLL
        for (int r=0;r<RowValues;r++) {
          float peak=score_rows(r,0);
          MUTE_UNROLL
          for (int j=1;j<size<1>(score_rows);++j) peak=max(peak,score_rows(r,j));
          for_each(make_seq<rank_n>{}, [&](auto t) {
            MUTE_UNROLL
            for (int j=1;j<shape<t>(reduce);j*=2)
              peak=max(peak,__shfl_xor_sync(uint32_t(-1),peak,stride<t>(reduce)*j));
          });
          get<1>(softmax_state)(r) = fmaf(peak,row_scales(r),-5.f);
        }
""" + s[src:]
    s=s.replace("maximum(i) * row_scales(i);","maximum(i) + 8.f;")
    return s,sm
