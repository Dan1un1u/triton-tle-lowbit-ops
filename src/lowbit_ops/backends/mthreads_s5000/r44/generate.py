"""Generate experiments from an untouched S5000 cached-anchor source pack.

The user supplies the pack through the handoff prepare/build entrypoints.
The "probe" kernels intentionally do not implement a deployable V format.
"""
import argparse
import hashlib
import json
from pathlib import Path


def replace(s, old, new, count=1):
    if s.count(old) != count:
        raise ValueError(f"Unexpected cached-anchor source: {old!r} occurs {s.count(old)} times")
    return s.replace(old, new)


def substitute(s, start, stop, body):
    a = s.index(start)
    b = s.index(stop, a)
    return s[:a] + body + s[b:]


def int8(s, mu, mode):
    s = replace(s, "using Element = Element_;", "using Element = int8_t;")
    s = replace(s, "    ElementAccumulator,\n    TileShapePDV,", "    int32_t,\n    TileShapePDV,")
    s = replace(s, "FragmentSize = 128 /", "FragmentSize = 64 /")
    s = replace(s, "using FragmentType = mute::uint_bit_t<128>", "using FragmentType = mute::uint_bit_t<64>")
    mu = replace(mu, "const F16* v,", "const int8_t* v,")
    s = replace(s, "pv_rows(r,j) *= correction(r);",
                "pv_rows(r,j) = __float2int_rn(float(pv_rows(r,j)) * correction(r));")
    s = replace(s, "ptr[i * Lanes] = acc_pv(i);", "ptr[i * Lanes] = float(acc_pv(i)) * (1.f / 127.f);")
    if mode == "cast":
        s = replace(s, "      auto source = thr_copy_r2s.retile_S(accum_qk);", """
      MUTE_UNROLL
      for (int i = 0; i < size(accum_qk); i++) accum_qk(i) *= 127.f;
      auto source = thr_copy_r2s.retile_S(accum_qk);""")
    else:
        pack = {
            "u8": "int8_t(__musa_f2uc_rn_sat(src[j] * 127.f))",
            "magic": "uint8_t(__float_as_uint(fmaf(src[j],127.f,12582912.f)))",
            "rne": "int8_t(__float2int_rn(src[j] * 127.f))",
            "nopack": "uint8_t(__float_as_uint(src[j]))",
        }[mode]
        s = substitute(s, "      mutlass::NumericArrayConverter<", "      __syncwarp();", """
      MUTE_UNROLL
      for (int i = 0; i < size(source_fragments); ++i) {
        auto src = source_fragments(i);
        mutlass::Array<int8_t, FragmentSize> frag;
        MUTE_UNROLL
        for (int j = 0; j < FragmentSize; ++j) frag[j] = """ + pack + """;
        UniversalCopy<FragmentType>::copy(
            reinterpret_cast<FragmentType const&>(frag),
            reinterpret_cast<FragmentType&>(target_fragments(i)));
      }
""")
    return s, mu


def generate(work, name):
    H = work / "mixed_mainloop.hpp"
    U = work / "w8a8.mu"
    S = work / "fmha_collective_softmax.hpp"
    if hashlib.sha256(H.read_bytes()).hexdigest() != "2205ec98b2999acc8a1485bf35bffde3a836e87b526e3d647489a6b92bd2ee40":
        raise ValueError("Expected newly extracted header")
    s, mu, sm = (x.read_text() for x in (H, U, S))
    sm = replace(sm, '#include "fmha_common.hpp"', '#include "collective/fmha_common.hpp"')
    # Use an explicit copy of the header matching the frozen vendor manifest.
    s = replace(s, '#include "collective/fmha_collective_softmax.hpp"', '#include "fmha_collective_softmax.hpp"')
    from pv_accuracy import policy, crest_softmax
    precision = policy(name)
    kind, *flags = name.split("-")
    if precision:
        flags.remove(precision)
    if kind in ("u8", "magic", "cast", "rne", "nopack"):
        s, mu = int8(s, mu, kind)
    elif kind in ("e4", "e5"):
        dtype = "mutlass::float_e4m3_t" if kind == "e4" else "mutlass::float_e5m2_t"
        s = '#include <mutlass/float8.h>\n' + s
        s = replace(s, "using Element = Element_;", f"using Element = {dtype};")
        mu = replace(mu, "const F16* v,", f"const {dtype}* v,")
        s = replace(s, "FragmentSize = 128 /", "FragmentSize = 64 /")
        s = replace(s, "using FragmentType = mute::uint_bit_t<128>", "using FragmentType = mute::uint_bit_t<64>")
        s = replace(s, "      auto source = thr_copy_r2s.retile_S(accum_qk);", """
      MUTE_UNROLL
      for (int i = 0; i < size(accum_qk); i++) accum_qk(i) *= 256.f;
      auto source = thr_copy_r2s.retile_S(accum_qk);""")
        s = replace(s, "ptr[i * Lanes] = acc_pv(i);", "ptr[i * Lanes] = acc_pv(i) * (1.f/256.f);")
    elif kind != "fp":
        raise ValueError(kind)
    for flag in flags:
        if flag in ("h160","h320"):
            s = replace(s, "constexpr int shared_query_block = 480;",
                        "constexpr int shared_query_block = "+flag[1:]+";")
        elif flag in ("sum","wide","relaxed"):
            from adaptive import guarded
            s, sm = guarded(s,sm, flag)
        elif flag in ("direct","compact"):
            from boundary import direct
            s = direct(s, flag=="compact")
        elif flag in ("joint","join","separate","joinv","waitq"):
            from tce import schedule
            s=schedule(s,flag)
        elif flag in ("d0","d2","d3","d4","d5"):
            assert kind=="u8" and "anchor" in flags and "pack4" in flags and "join" in flags
            from integer import bidirectional
            s,sm=bidirectional(s,sm,flag)
        elif flag in ("fold","movev","reuse","pairks","burstks","steady","binary","guard"):
            assert ("wide" in flags or flag=="burstks" and kind=="u8") and set(flags)&{"join","joint","joinv","waitq","separate"}
            from schedule15 import schedule
            s,sm=schedule(s,sm,flag)
        elif flag in ("denseflags","pre4","pre8","wide4","loader4","eager4"):
            from stage19 import tweak
            s=tweak(s,flag)
        elif flag in ("intvote","maxvote","warpcheck","bypass","sum4"):
            from stage22 import vote
            sm=vote(sm,flag)
        elif flag.startswith("split"):
            assert "pad10w2" in flags and "twin" in flags
            from stripe48 import panels
            s=panels(s,flag)
        elif flag in ("diagwatch","diagdrain"):
            assert "twin" in flags and "postexp" in flags
            from clock47 import observe
            s=observe(s,flag)
            # Expanded state must never be launched via the normal library ABI.
            mu=replace(mu, "int flagos_paged_w8a8_part(", "int flagos_clock_history_extended(")
        elif flag in ("diagrenstore","diagrenearly","diagrenwait","diagrenready"):
            assert kind=="e4" and {"twin","bypass"} <= set(flags)
            from carry46 import carry
            s,sm=carry(s,sm,flag)
        elif flag.startswith("diagren"):
            assert kind=="e4" and "bypass" in flags
            from renorm45 import denominator
            sm=denominator(sm,flag)
        elif flag.startswith("whole"):
            assert "g0x0" in flags
            # Boundary setup has to run before this wrapper.
            pass
        elif flag.startswith("duo"):
            from groups43 import group
            s,mu=group(s,mu,flag)
        elif flag.startswith("spec"):
            from spec41 import speculate
            s,sm=speculate(s,sm,flag)
        elif flag.startswith(("issue","diagtwo","diagthree","diagpack")):
            from order40 import order
            s=order(s,flag)
        elif flag.startswith("twin"):
            from skew37 import coissue
            s,mu=coissue(s,mu,flag)
        elif flag.startswith("alu"):
            from issue36 import apply as math_group
            s,sm=math_group(s,sm,flag)
        elif flag.startswith("lead"):
            from load35 import move
            s=move(s,flag)
        elif flag.startswith("carry"):
            from retime33 import carry
            s=carry(s,flag)
        elif flag.startswith("q"):
            from issue33 import change as issue
            s,sm=issue(s,sm,flag)
        elif flag.startswith("cta"):
            from squad32 import compact as shrink
            s,mu=shrink(s,mu,int(flag[3:]))
        elif flag.startswith(("pad","slim")):
            from coef32 import change as stripes
            s=stripes(s,flag.replace("slim","pad"),compact=flag.startswith("slim"))
        elif flag.startswith("pl") or flag in ("p4","pwords","pvec","interleave","fullks","diagfloat"):
            from pack32 import change
            s,sm=change(s,sm,flag)
        elif flag in ("short2","short4","short8","wide2","wide8"):
            from bridge import bridge
            s=bridge(s,flag,False)
        elif flag in ("h384","h576","h192","h768","h256"):
            s=replace(s,"constexpr int shared_query_block = 480;",f"constexpr int shared_query_block = {int(flag[1:])};")
        elif flag.startswith(("ahead","diag","skew")) or flag in ("prefence","voteafter","drainp","addr32"):
            from flow31 import tweak as flow
            s,sm,mu=flow(s,sm,mu,flag)
        elif flag in ("postscale","postexp"):
            from overlap import delay_wait
            s,sm=delay_wait(s,sm,flag)
        elif flag in ("readcache","readmem"):
            assert "g1x0" in flags
            from direct_ks import direct
            s=direct(s,flag)
        elif flag == "floatpv":
            assert kind=="fp" and "wide" in flags
            s = replace(s,"ptr[i * Lanes] = acc_pv(i);","ptr[i * Lanes] = acc_pv(i) * (1.f/256.f);")
            s = replace(s," = sum(i);"," = sum(i) * (1.f/256.f);")
        elif flag == "fence":
            s = replace(s,"      __syncwarp();\n      if constexpr (PublishesProbability)",
                        "      __threadfence_block();\n      __syncwarp();\n      if constexpr (PublishesProbability)")
        elif flag == "kfence":
            s = "#define FLAGOS_K_SCALE_BLOCK_FENCE 1\n" + s
        elif flag == "kfence2":
            s = "#define FLAGOS_K_CONSUMER_BLOCK_FENCE 1\n" + s
        elif flag == "defer":
            # Keep K until after P is published. Move rebase between arrive and
            # wait so the producers can begin a new page in the meantime.
            assert "publish" in flags and "vendor" not in flags
            s = replace(s, """      rebase_numerator(correction);
      convert_and_sts(scores);
#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)
      pipeline_k.consumer_release(smem_pipe_k_read);
      ++smem_pipe_k_read;
#endif""", """      convert_and_sts(scores);
#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)
      pipeline_k.consumer_release(smem_pipe_k_read);
      ++smem_pipe_k_read;
#endif
      rebase_numerator(correction);""")
        elif flag == "publish":
            s = replace(s, "    auto convert_and_sts", "    uint32_t phase = 0;\n    auto convert_and_sts")
            s = replace(s, "mutlass::arch::AsyncBarrier(probability_barrier).sync();",
                        "phase = mutlass::arch::AsyncBarrier(probability_barrier).arrive<true>();")
            s = replace(s, "    mute::gemm(tiled_mma_pv,", """    mutlass::arch::AsyncBarrier(probability_barrier).wait(phase);
    asm volatile("" ::: "memory");
    mute::gemm(tiled_mma_pv,""", 2)
        elif flag == "page":
            assert kind=="u8" and "anchor" in flags
            from page_int8 import page_int8
            s,sm = page_int8(s,sm)
        elif flag == "pack4":
            assert kind=="u8" and "anchor" in flags
            s = substitute(s, "        mutlass::Array<int8_t, FragmentSize> frag;", "        UniversalCopy<FragmentType>::copy(", """
        using F4 = float __attribute__((ext_vector_type(4)));
        using I4 = int __attribute__((ext_vector_type(4)));
        uint64_t frag;
        MUTE_UNROLL
        for (int j=0; j<2; ++j) {
          F4 v = {src[4*j],src[4*j+1],src[4*j+2],src[4*j+3]};
          F4 x = v + 12582912.f;
          auto bits = __musa_i2c_v4(reinterpret_cast<I4&>(x));
          reinterpret_cast<uint32_t*>(&frag)[j] = reinterpret_cast<uint32_t&>(bits);
        }
""")
        elif flag == "spaced":
            # Skip logit-refinement on a warp unless an old anchor is exceeded.
            sm = replace(sm, "      changed |= !(tile_max(i) <= row_max(i)) || row_max(i) == infinity;",
                         "      changed |= (tile_max(i) > row_max(i));")
        elif flag == "flat":
            a = sm.index("    // A row whose local maxima",sm.index("  step_uniform("))
            b = sm.index("      MUTLASS_PRAGMA_UNROLL",a)
            sm = sm[:a]+"    {\n"+sm[b:]
        elif flag == "unroll":
            s = replace(s,"    for (; tile < unmasked; ++tile) {","#pragma unroll 2\n    for (; tile < unmasked; ++tile) {")
        elif flag == "vendor":
            # Same P publication as the image's MP31 paged warp-specialized FMHA.
            # Stress-test against the explicit 4-warp barrier before any promotion.
            s = "#undef FLAGOS_PROBABILITY_BARRIER\n" + s
        elif flag == "epi":
            # The paired tail restores the centered, normalized accumulators.
            pass
        elif flag == "implicit":
            # Diagnostic only; never use implicit publication in real launches.
            s = "#undef FLAGOS_PROBABILITY_BARRIER\n" + s
        elif flag.startswith("g") and "x" in flag:
            from boundary import ranges
            s = ranges(s, flag, False)
        elif flag in ("hm", "stream"):
            for param in ("k","v"):
                new = ("make_stride(D,_1{},make_stride(PS*D,"+param+"_page_stride))" if flag=="hm" else
                       "make_stride(D,_1{},make_stride(context*D,PS*D))")
                mu = replace(mu, "make_stride(KVH*D,_1{},make_stride(D,"+param+"_page_stride))", new)
        elif flag == "identity":
            s = replace(s, "int cur_page = gPT(page_index);\n        bool present = cur_page >= 0 && cur_page < PageCount;\n        cur_page = present ? cur_page : 0;",
                        "int cur_page = page_index;\n        constexpr bool present = true;", 2)
        elif flag in ("margin","m4","m1"):
            # Keep two (four / one) bits of headroom. Only the rare update changes
            # the base of the accumulated numerator and denominator.
            assert "eanchor" in flags
            margin = {"margin":2, "m4":4, "m1":1}[flag]
            sm = replace(sm,"row_max(i) = max(previous, tile_max(i));",f"""
        if (previous < tile_max(i)) {{
          row_max(i) = tile_max(i) + {margin}.f / query_scales(i);
        }}""")
        elif flag == "kfast":
            s = substitute(s,"          bool full_page = false;",'          asm volatile("" ::: "memory");',
                           "          bool full_page = true;\n")
        elif flag == "fixed":
            # Diagnostic bound only. This anchor deliberately ignores overflows.
            a = sm.index("#if defined(FLAGOS_HISTORY_SHIFTED_ANCHOR)", sm.index("  step_uniform("))
            b = sm.index("    MUTLASS_PRAGMA_UNROLL\n    for (int i = 0; i < size<0>(acc_qk_mn); ++i) {\n#if !defined(FLAGOS_HISTORY_SHIFTED_ANCHOR)", a)
            sm = sm[:a] + "    fill(scaled_anchor, 8.f);\n" + sm[b:]
            s = replace(s, "ptr[(NumeratorValues + RowValues + i) * Lanes] = maximum(i) * row_scales(i);",
                        "ptr[(NumeratorValues + RowValues + i) * Lanes] = 8.f;")
        elif flag == "bare":
            # Dense valid inputs only. Every section uses this same scale=1.
            s = substitute(s, "      auto raw_mn = make_tensor(raw_qk.data()", "      return score;", """
      MUTE_UNROLL
      for (int i = 0; i < size(raw_qk); i++) score(i) = float(raw_qk(i)) * 0.005f;
""")
        elif flag == "dataks":
            # Valid dense table precondition; use a single path on the consumers.
            s = replace(s, "      if (page_valid) {", "      if (true) {")
            s = "#define FLAGOS_ENFORCE_TWO_CTA 1\n" + s
        elif flag == "p128":
            mu = "#undef FLAGOS_KV_TILE\n#define FLAGOS_KV_TILE 128\n" + mu
            s = s.replace("static_assert(size<1>(TileShape{}) == 64);",
                          "static_assert(size<1>(TileShape{}) == 128);")
            a = s.index("      while (fusion_tile_count")
            b = s.index("        --fusion_tile_count", a)
            load128 = s[a:b].replace("float2", "float4").replace("make_float4(-1.0f, -1.0f)",
                                              "make_float4(-1.0f,-1.0f,-1.0f,-1.0f)")
            s = s[:a] + load128 + s[b:]
        elif flag == "vec128":
            s = replace(s, "SmemLayoutK, StrideK, 64>", "SmemLayoutK, StrideK, 128>")
            s = replace(s, "FragmentSize = 64 /", "FragmentSize = 128 /")
            s = replace(s, "using FragmentType = mute::uint_bit_t<64>", "using FragmentType = mute::uint_bit_t<128>")
            if "burst" in flags:
                s = replace(s, "uint64_t frag;", "FragmentType frag;")
                s = replace(s, "for (int j = 0; j < 2; ++j) {", "for (int j = 0; j < 4; ++j) {")
        elif flag in ("ks4", "kv4", "eagerks"):
            s = replace(s, "      auto rescale = [&](auto masked) {", """
      using Scale4 = float __attribute__((ext_vector_type(4)));
      static_assert(size<1>(coords_mn) == 8);
      int start_column = get<1>(coords_mn(0,0));
      auto const* pv_scales = reinterpret_cast<const volatile Scale4*>(scales + start_column);
      Scale4 ks4[2] = {pv_scales[0], pv_scales[1]};
      auto rescale = [&](auto masked) {""")
            s = replace(s, "const float ks = scales[get<1>(coords_mn(0,j))];",
                        "const float ks = ks4[j/4][j%4];")
            if flag == "kv4":
                s = replace(s, "      if (page_valid) {\n        rescale(mute::false_type{});", """
      if (page_valid) {
        MUTE_UNROLL
        for (int i = 0; i < size<0>(coords_mn); ++i) {
          MUTE_UNROLL
          for (int j = 0; j < 8; j += 4) {
            Scale4 values = {float(raw_mn(i,j)), float(raw_mn(i,j+1)),
                             float(raw_mn(i,j+2)), float(raw_mn(i,j+3))};
            auto y = __musa_mul_f_bst4_vv(values, ks4[j/4]);
            MUTE_UNROLL
            for (int c=0;c<4;c++) score_mn(i,j+c) = y[c];
          }
        }""")
            if flag == "eagerks":
                a = s.index("      using Scale4 =")
                b = s.index("      auto rescale =",a)
                load = s[a:b].replace("      Scale4 ks4[2] = {pv_scales[0], pv_scales[1]};",
                    "      ks4[0] = pv_scales[0]; ks4[1] = pv_scales[1];")
                s = s[:a] + s[b:]
                s = replace(s, "    auto scale_scores =", """
    using Scale4 = float __attribute__((ext_vector_type(4)));
    Scale4 ks4[2];
    auto load_scales = [&](const volatile float* scales) {
""" + load + """
    };
    auto scale_scores =""")
                needle = "      auto column_scales = read_k_scale(smem_pipe_k_read.index());"
                s = replace(s, needle, needle + "\n      load_scales(column_scales);", 2)
        elif flag == "vec":
            # mcc exposes a four-wide fused broadcast for (q_scale * score - max).
            a = sm.index("        float4 v4f32_src = make_float4(\n            fmaf(",
                         sm.index("  step_uniform("))
            b = sm.index("#endif", a)
            sm = sm[:a] + """
        using F4 = float __attribute__((ext_vector_type(4)));
        F4 x = {acc_qk_mn(i,j), acc_qk_mn(i,j+1), acc_qk_mn(i,j+2), acc_qk_mn(i,j+3)};
        auto a4 = __musa_fma_f_bst4_svs(query_scale, x, -scale_max);
        float4 v4f32_src = make_float4(a4[0], a4[1], a4[2], a4[3]);
""" + sm[b:]
        elif flag == "burst":
            assert kind in ("e4", "e5")
            s = substitute(s, "      mutlass::NumericArrayConverter<", "      __syncwarp();", """
      MUTE_UNROLL
      for (int i = 0; i < size(source_fragments); ++i) {
        using F4 = float __attribute__((ext_vector_type(4)));
        auto src = source_fragments(i);
        uint64_t frag;
        MUTE_UNROLL
        for (int j = 0; j < 2; ++j) {
          F4 x = {src[4*j], src[4*j+1], src[4*j+2], src[4*j+3]};
          auto bits = __musa_f2""" + ("e4m3" if kind == "e4" else "e5m2") + """_rn_bst4(x);
          reinterpret_cast<uint32_t*>(&frag)[j] = reinterpret_cast<uint32_t&>(bits);
        }
        UniversalCopy<FragmentType>::copy(frag,
            reinterpret_cast<FragmentType&>(target_fragments(i)));
      }
""")
        elif flag == "eanchor":
            assert kind in ("e4", "e5")
            s = replace(s, "accum_qk(i) *= 256.f;", "accum_qk(i) *= 1.f;")
            s = replace(s, " = sum(i);", " = sum(i) * (1.f / 256.f);")
            sm = replace(sm, "scaled_anchor(i) = local_max * query_scales(i);",
                         "scaled_anchor(i) = fmaf(local_max, query_scales(i), -8.f);")
        elif flag == "early":
            s = "#undef FLAGOS_KEEP_K_UNTIL_P_WRITTEN\n#define FLAGOS_KEEP_K_UNTIL_SCORES_READY 1\n" + s
        elif flag == "nosync":
            s = replace(s, "      __syncwarp();\n      if constexpr (PublishesProbability)", "      if constexpr (PublishesProbability)")
        elif flag in ("mirrorq","stripe4","stripe13"):
            from order import schedule
            mu=schedule(mu,flag)
        elif flag == "headsfirst":
            # The installed causal scheduler splits by query position first,
            # with all heads adjacent and longer rows launched first.
            mu = "#undef FLAGOS_TILE_ORDER\n#define FLAGOS_TILE_ORDER 1\n" + mu
        elif flag == "longfirst":
            s = "#undef FLAGOS_TILE_ORDER\n#define FLAGOS_TILE_ORDER 3\n" + s
        elif flag == "two":
            s = "#define FLAGOS_ENFORCE_TWO_CTA 1\n" + s
        elif flag == "valid":
            s = "#define FLAGOS_SCALE_BROADCAST 1\n" + s
        elif flag in ("k3","k4","k5"):
            mu = "#undef FLAGOS_KEY_STAGES\n#define FLAGOS_KEY_STAGES "+flag[1:]+"\n" + mu
        elif flag in ("clock", "jointclock"):
            from instrument import inject
            s = inject(s, joint=flag == "jointclock")
        elif flag == "anchor":
            assert kind in ("u8", "cast", "rne", "magic")
            s = s.replace("src[j] * 127.f", "src[j]").replace("src[j],127.f,", "src[j],1.f,")
            s = s.replace("accum_qk(i) *= 127.f;", "accum_qk(i) *= 1.f;")
            s = replace(s, " = sum(i);", " = sum(i) * (1.f / 127.f);")
            sm = replace(sm, "scaled_anchor(i) = local_max * query_scales(i);",
                         "scaled_anchor(i) = fmaf(local_max, query_scales(i), -6.988684686772166f);")
        elif flag in ("narrow","tight","peak8"):
            assert kind=="u8"
            from pv28 import narrow
            s,sm=narrow(s,sm,flags)
        elif flag == "nocorr":
            s = replace(s, "      rebase_numerator(correction);\n      convert_and_sts(scores);", "      convert_and_sts(scores);")
        elif flag == "serial":
            s = "#define FLAGOS_DRAIN_QK_BEFORE_PV 1\n" + s
        elif flag == "dense":
            s = replace(s, "      if (page_valid) {", "      if (true) {")
        elif flag.startswith("s") and flag[1:].isdigit():
            squads = int(flag[1:])
            assert squads in (1, 2, 3, 4, 5, 6)
            mu = "#undef FLAGOS_SQUADS\n#define FLAGOS_SQUADS %s\n" % squads + mu
        elif flag.startswith("v") and flag[1:].isdigit():
            mu = "#undef FLAGOS_VALUE_STAGES\n#define FLAGOS_VALUE_STAGES %d\n" % int(flag[1:]) + mu
        else:
            raise ValueError(flag)
    if set(flags) & {"readcache","readmem"}:
        assert "fusion_tile_count = history_pages(Q, K, get<0>(blk_coord));\n        page_index = 1;" in s
    for flag in flags:
        if flag.startswith("whole"):
            from whole33 import whole
            s,mu=whole(s,mu,flag)
    if precision in ("crest", "crestfront"):
        sm = crest_softmax(sm)
    for f, body in ((H, s), (U, mu), (S, sm)):
        f.write_text(body)
    (work / "recipe.json").write_text(json.dumps(dict(variant=name, diagnostic=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("variant")
    args = p.parse_args()
    generate(args.work, args.variant)
