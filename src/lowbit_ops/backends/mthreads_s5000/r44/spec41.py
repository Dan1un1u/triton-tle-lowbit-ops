"""Hide P compression latency with the denominator and range check.

Only register ALU work is moved. No P bytes are published until the previous
PV has drained and the optional exact power-of-two range correction is done.
"""
from generate import replace


def speculate(s,sm,flag):
    assert flag in ("spec1","spec2","spec3","spec4","spec5","spec6")
    half=flag in ("spec3","spec4")
    late=flag in ("spec2","spec4","spec6")
    i=s.index("    auto convert_and_sts =")
    j=s.index("      __syncwarp();",i)
    z=s.index("\n    };",j)+len("\n    };")
    k=s.index("        *reinterpret_cast<Words*>(dst)=",i)
    helper=s[i:k].replace("convert_and_sts", "prepack")
    helper=replace(helper,"        auto *dst=reinterpret_cast<uint32_t*>(&target_fragments(i));\n","")
    helper=replace(helper,"        using Words = unsigned __attribute__((ext_vector_type(2)));",
                   "        static_assert(size(source_fragments)==2);")
    helper+="""        packets[i]=Words{reinterpret_cast<uint32_t&>(b0),reinterpret_cast<uint32_t&>(b1)};
      }
    };
    auto publish_p = [&](auto& accum_qk) {
      auto target_fragments = recast<mutlass::Array<Element, FragmentSize>>(tPsP);
"""
    if half:
        helper=replace(helper,'i < size(source_fragments);','i < 1;')
        helper+="""      auto source = thr_copy_r2s.retile_S(accum_qk);
      auto source_fragments = recast<mutlass::Array<ElementAccumulator, FragmentSize>>(source);
      auto src=source_fragments(1);
      using F4 = float __attribute__((ext_vector_type(4)));
      auto a=__musa_f2e4m3_rn_bst4(F4{src[0],src[1],src[2],src[3]});
      auto b=__musa_f2e4m3_rn_bst4(F4{src[4],src[5],src[6],src[7]});
      packets[1]=Words{reinterpret_cast<uint32_t&>(a),reinterpret_cast<uint32_t&>(b)};
"""
    helper+="""      MUTE_UNROLL
      for (int i=0;i<2;i++) {
        auto *dst=reinterpret_cast<Words*>(&target_fragments(i));
        *dst=packets[i];
      }
"""+s[j:z]
    helper="""    using Words = unsigned __attribute__((ext_vector_type(2)));
    Words packets[2];
"""+helper
    f=s.index("    auto advance =")
    hot=s[f:]
    hot=replace(hot,"row_scales, scaled_anchor);","row_scales, scaled_anchor, prepack);")
    hot=replace(hot,"      convert_and_sts(scores);","      publish_p(scores);")
    s=s[:f]+helper+"\n"+hot
    sm=replace(sm,"class QueryScales, class ScaledAnchor>","class QueryScales, class ScaledAnchor, class Pack=int>")
    sm=replace(sm,"ScaledAnchor& scaled_anchor) {","ScaledAnchor& scaled_anchor, Pack prepack=0) {")
    wait="    if constexpr (DrainPV) __musa_tce_wait_group(0);"
    call="    if constexpr (DrainPV) prepack(acc_qk);"
    sm=replace(sm,wait,wait+"\n"+call if late else call+"\n"+wait)
    # The slow branch is warp uniform. Repack only when one lane requested it.
    sm=replace(sm,"    }\n    return correction;",call+"\n    }\n    return correction;")
    if flag in ("spec5","spec6"):
        # Separate vote result from branch control by the packing work.
        vote='    if (__any_sync(uint32_t(-1), grow)) {'
        pos=sm.index(call)
        sm=sm[:pos]+"    bool moved=__any_sync(uint32_t(-1), grow);\n"+sm[pos:]
        sm=replace(sm,vote,"    if (moved) {")
    return s,sm
