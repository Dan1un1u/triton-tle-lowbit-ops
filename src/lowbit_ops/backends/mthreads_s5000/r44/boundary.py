"""Make the history and guarded tail agree on FP16 prefix and suffix pages."""
import hashlib
import sys
from pathlib import Path

from generate import replace


def parse(guard):
    first, last = map(int, guard[1:].split("x"))
    assert guard.startswith("g") and min(first, last) >= 0 and first+last < 128
    return first, last


def ranges(s, guard, tail):
    prefix, suffix = parse(guard)
    # Only the 16, 24 and 32K launches use this variant. There is always
    # a nonempty history. Both kernels still join on a 480-query boundary.
    s = replace(s, "return (context - query_count + group_start) / size<1>(TileShape{});",
                f"return (context - query_count + group_start) / size<1>(TileShape{{}}) - {prefix+suffix};")
    if not tail:
        return replace(s, "fusion_tile_count = history_pages(Q, K, get<0>(blk_coord));",
                       f"fusion_tile_count = history_pages(Q, K, get<0>(blk_coord));\n        page_index = {prefix};")
    # A virtual tile i in [H-X-Y,H-Y) maps to protected prefix page i-(H-X-Y).
    # The first non-prefix page is H-Y. All virtual prefix positions precede
    # every causal query and hence have the correct unmasked visibility.
    s = replace(s, "      if constexpr (LoadQK) {\n        // Load Q",
                "      const int first_virtual = page_index;\n      if constexpr (LoadQK) {\n        // Load Q")
    return s.replace("int cur_page = gPT(page_index);",
                     f"int cur_page = gPT(page_index < first_virtual+{prefix} ? page_index-first_virtual : page_index);", 1)


RESTORE = """
          // The partial denominator is distributed like the numerator.
          // Restore V's affine coordinates once, before the first FP16 page.
          auto coord = thr_mma_pv.partition_C(make_identity_tensor(take<0,2>(TileShapePDV{})));
          auto index = make_tensor(coord.data(), layout_acc_mn(tiled_mma_pv, coord.layout()));
          auto rows = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
          auto lanes = reduction_target_n(tiled_mma_pv);
          constexpr int n = decltype(rank(lanes))::value;
          const float* meta = params.k_scale + params.page_count * params.scale_page_stride;
          const float* bias = meta + kv_head * 128;
          const float* step = bias + 512;
          MUTE_UNROLL
          for (int r=0; r<RowValues; ++r) {
            float mass = ptr[(NumeratorValues + r) * Lanes];
            for_each(make_seq<n>{}, [&](auto t) {
              MUTE_UNROLL
              for (int j=1; j<shape<t>(lanes); j*=2)
                mass += __shfl_xor_sync(uint32_t(-1), mass, stride<t>(lanes) * j);
            });
            MUTE_UNROLL
            for (int j=0; j<size<1>(rows); ++j) {
              int d = get<1>(index(r,j));
              rows(r,j) = fmaf(rows(r,j), step[d], mass * bias[d]);
            }
          }
"""


def direct(s, compact):
    # Restore the affine coordinates during the final history spill. Nothing
    # changes in the unprotected causal kernel when no guard is requested.
    a = s.index("      MUTLASS_PRAGMA_UNROLL",s.index("      auto& maximum = get<1>(softmax_state);"))
    b = s.index("      MUTLASS_PRAGMA_UNROLL",a+10)
    end = s.index("      for (int i = 0; i < RowValues;",b)
    import re
    num, = re.findall(r"ptr\[i \* Lanes\] = (.*?);",s[a:b])
    den, = re.findall(r"ptr\[\(NumeratorValues \+ i\) \* Lanes\] = (.*?);",s[end:])
    body = RESTORE.replace("ptr[(NumeratorValues + r) * Lanes]",den.replace("sum(i)","sum(r)"))
    body = body.replace("          auto rows =", """          auto slots = make_counting_tensor(layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
          auto rows =""").replace("rows(r,j) = fmaf(rows(r,j), step[d], mass * bias[d]);",
                                 "int i = slots(r,j); ptr[i*Lanes] = fmaf("+num+", step[d], mass*bias[d]);")
    if compact:
        body = body.replace("const float*","const volatile float*")
    return s[:a]+body+s[b:]


def patch_tail(folder, guard, restore):
    h, u = folder/"mixed_mainloop.hpp", folder/"w8a8.mu"
    if hashlib.sha256(h.read_bytes()).hexdigest() != "2f356afb5e6207f5a214337dc4fec2a11e26d9c5df63976af52375ee872a883d":
        raise ValueError("wrong causal tail source")
    u.write_text("""#undef FLAGOS_SQUADS
#define FLAGOS_SQUADS 3
#undef FLAGOS_KEY_STAGES
#define FLAGOS_KEY_STAGES 3
#undef FLAGOS_HISTORY_Q_FACTOR
#define FLAGOS_HISTORY_Q_FACTOR 1
#undef FLAGOS_HISTORY_CACHE_ANCHOR
#undef FLAGOS_ATTENTION_PART
#define FLAGOS_ATTENTION_PART 2
#undef device_kernel
#define device_kernel causal_q96_pv_guard
""" + u.read_text())
    if restore in ("epi28","epi70"):
        # History packs both INT8 K and E4M3 V head-major within each page.
        # Causal K must use the same descriptor. Its FP16 V stays NHD.
        code = replace(u.read_text(),"make_stride(KVH*D,_1{},make_stride(D,k_page_stride))",
                       "make_stride(D,_1{},make_stride(PS*D,k_page_stride))")
        u.write_text(code)
        restore="epi14" if restore=="epi28" else "epi67"
    raw_fp = restore.startswith("fp")
    if raw_fp:
        assert guard=="g0x0"
        restore="epi"+restore[2:]
    s = ranges(h.read_text(), guard, True)
    if restore in ("epi31","epi32","epi33","epi34","epi35"):
        span,shape={"epi31":(384,3),"epi32":(576,3),"epi33":(192,3),
                    "epi34":(768,3),"epi35":(256,2)}[restore]
        s=replace(s,"constexpr int shared_query_block = 480;",f"constexpr int shared_query_block = {span};")
        u.write_text(u.read_text().replace("#define FLAGOS_SQUADS 3",f"#define FLAGOS_SQUADS {shape}"))
        restore="epi14"
    if restore in ("epi40","epi41","epi42","epi43","epi44"):
        from bridge import bridge
        s=bridge(s,restore,True)
        restore="epi14"
    option = int(restore[3:]) if restore[3:].isdigit() else -1
    twin = option if option in (90,91) else 0
    if twin:
        assert guard==("g0x0" if raw_fp else "g1x0")
        option=67
        restore="epi14"
    elif 80<=option<=89:
        from terminal34 import tail
        u.write_text(tail(u.read_text(),option))
        option=67
        restore="epi14"
    elif option in (71,72,73,74):
        span = 160 if option in (71,72) else 320
        s=replace(s,"constexpr int shared_query_block = 480;",f"constexpr int shared_query_block = {span};")
        restore="epi16" if option in (71,73) else "epi15"
        option=67
    elif option in range(60,70):
        assert guard==("g0x0" if raw_fp else "g1x0")
        restore="epi14"
    combined_producer = restore in ("epi24","epi25")
    triple = restore in ("epi26","epi27")
    if combined_producer:
        restore="epi14" if restore=="epi24" else "epi21"
        s=replace(s,"static_assert(LoadQK != LoadV);","static_assert(LoadQK || LoadV);")
        s=replace(s,"load_paged_tiles<true,false>", "load_paged_tiles<true,true>")
        s=replace(s,"} else if (warp_idx == 1) {","} else if (false) {")
    if triple:
        restore="epi11" if restore=="epi26" else "epi20"
        u.write_text("#undef FLAGOS_VALUE_STAGES\n#define FLAGOS_VALUE_STAGES 3\n"+u.read_text())
    double = restore in ("epi20","epi21","epi22","epi23")
    if double:
        restore={"epi20":"epi11","epi21":"epi14","epi22":"epi15","epi23":"epi18"}[restore]
    if restore in ("epi14","epi15","epi16","epi17","epi18","epi19"):
        squads, keys, values = {
            "epi14":(3,2,2),"epi15":(1,2,2),"epi16":(5,2,2),
            "epi17":(3,2,1),"epi18":(3,1,1),"epi19":(1,3,2)}[restore]
        code=u.read_text().replace("#define FLAGOS_SQUADS 3",f"#define FLAGOS_SQUADS {squads}")
        code=code.replace("#define FLAGOS_KEY_STAGES 3",f"#define FLAGOS_KEY_STAGES {keys}")
        u.write_text(f"#undef FLAGOS_VALUE_STAGES\n#define FLAGOS_VALUE_STAGES {values}\n"+code)
        restore="epi11"
    full_sync=restore in ("epi10","epi11","epi12","epi13")
    if full_sync:
        # In the vendor-derived causal source the command-line macro alone
        # only enables publication for WritesHistory. The tail reads history.
        s = replace(s, "static constexpr bool PublishesProbability = WritesHistory;",
                    "static constexpr bool PublishesProbability = true;")
        restore={"epi10":"epi0","epi11":"epi6","epi12":"epi9","epi13":"epi7"}[restore]
    if restore in ("epi0","epi6","epi7","epi8","epi9"):
        from tce import schedule
        s = schedule(s,"join")
        if restore=="epi6":
            s="#define FLAGOS_K_SCALE_BLOCK_FENCE 1\n#define FLAGOS_K_CONSUMER_BLOCK_FENCE 1\n"+s
        elif restore=="epi9":
            s=replace(s,"      const float* source = storage.smem_k_scale.data()",
                      "      const volatile float* source = storage.smem_k_scale.data()")
        elif restore in ("epi7","epi8"):
            # Read the scale directly from the contiguous pack. The consumer
            # must map the virtual prefix to the same page as the producer.
            assert guard=="g1x0"
            i=s.index("    auto read_k_scale =")
            j=s.index("      Tensor col_scales =",i)
            s=s[:i]+"""    auto read_k_scale = [&](int logical) {
      const float* source = params.k_scale + logical*params.scale_page_stride + kv_head*64;
"""+s[j:]
            s=s.replace("read_k_scale(smem_pipe_k_read.index())","read_k_scale(0)",1)
            s=replace(s,"read_k_scale(smem_pipe_k_read.index())","read_k_scale(tile)")
            s=replace(s,"      bool all_valid = page_valid;", "      bool all_valid = true;")
            if restore=="epi8":
                s=replace(s,"      __syncwarp();\n      if constexpr (PublishesProbability)",
                          "      __threadfence_block();\n      __syncwarp();\n      if constexpr (PublishesProbability)")
    elif restore.startswith("epi") and restore!="epi":
        shape, stages = {"epi1":(1,2), "epi5":(5,2), "epi51":(5,1), "epi2":(2,2)}[restore]
        span = 160 if shape!=2 else 320
        s = replace(s, "constexpr int shared_query_block = 480;",f"constexpr int shared_query_block = {span};")
        source = u.read_text().replace("#define FLAGOS_SQUADS 3",f"#define FLAGOS_SQUADS {shape}")
        u.write_text(source.replace("#define FLAGOS_KEY_STAGES 3",f"#define FLAGOS_KEY_STAGES {stages}"))
    if double:
        # Ensure all four warps retire the previous use before reusing P.
        # This barrier is distinct from the post-store publication barrier.
        s = replace(s,"      pipeline_v.consumer_release(smem_pipe_v_read);", """
      asm volatile("" ::: "memory");
      mutlass::arch::AsyncBarrier(probability_barrier).sync();
      asm volatile("" ::: "memory");
      pipeline_v.consumer_release(smem_pipe_v_read);""")
    if restore.startswith("epi") and not raw_fp:
        s = replace(s, "      return make_tuple(acc_pv, lse);", """
      auto coord = thr_mma_pv.partition_C(make_identity_tensor(take<0,2>(TileShapePDV{})));
      const float* bias = params.k_scale+params.page_count*params.scale_page_stride+kv_head*128;
      const float* step = bias+512;
      MUTE_UNROLL
      for (int i=0; i<NumeratorValues; ++i) {
        int d = get<1>(coord(i));
        acc_pv(i) = fmaf(acc_pv(i),step[d],bias[d]);
      }
      return make_tuple(acc_pv, lse);""")
    if restore=="tail":
        s = replace(s, "      if constexpr (decltype(statistics)::value) {", """
      if constexpr (decltype(numerator)::value && !decltype(write)::value) {
""" + RESTORE + """
      }
      if constexpr (decltype(statistics)::value) {""")
    # The tail has already multiplied Q and K scales in scale_scores. Its
    # interface predates the vendor softmax's cached query-scale parameter.
    s = replace(s, "    auto softmax_state = softmax.init(acc_pv, tiled_mma_pv);", """
    auto softmax_state = softmax.init(acc_pv, tiled_mma_pv);
    auto identity_scale = make_fragment_like(get<1>(softmax_state));
    fill(identity_scale, 1.f);
    auto ignored = make_fragment_like(identity_scale);
    clear(ignored);""")
    s = replace(s, "tiled_mma_pv, tPcP, problem_size);",
                "tiled_mma_pv, tPcP, problem_size, identity_scale, ignored);", 2)
    if option in range(60,70):
        from causal32 import apply
        s=apply(s,option,not raw_fp)
    if twin:
        from skew37 import coissue
        s,mu=coissue(s,u.read_text(),"twin" if twin==90 else "twinv",int(not raw_fp))
        u.write_text(mu)
    h.write_text(s)


if __name__=="__main__":
    patch_tail(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
