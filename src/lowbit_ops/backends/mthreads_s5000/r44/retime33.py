"""Carry only packed P across the loop back edge, never a pending SQMMA.

Two K slots are required. With one outstanding P, K[j] stays live while
K[j+1] becomes ready. K[j] is released only after P[j] has been published.
V[j] is released only after the consumer drains its contribution.
"""
from generate import replace


def carry(s,flag):
    assert flag in ('carryq','carryk','carryv','carryin','carrypre')
    # P is 16 bytes per lane per page. Retile while packing so that the
    # deferred store does not need to recompute the source indices.
    i=s.index("    auto convert_and_sts =")
    j=s.index("    Fusion fusion",i)
    code=s[i:j]
    assert "Words{reinterpret_cast" in code
    code=replace(code,"    auto convert_and_sts =", """    static_assert(KStage==2 && WritesHistory);
    using Packed = unsigned __attribute__((ext_vector_type(2)));
    Packed pending[2];
    auto encode_pending =""")
    code=replace(code,"        auto *dst=reinterpret_cast<uint32_t*>(&target_fragments(i));",
                 "        static_assert(size(source_fragments)==2);")
    code=replace(code,"        *reinterpret_cast<Words*>(dst)=", "        pending[i]=")
    code=replace(code,"      __syncwarp();", """    };
    auto publish_pending = [&](){
      auto dest = recast<mutlass::Array<Element, FragmentSize>>(tPsP);
      MUTE_UNROLL
      for(int j=0; j<2; ++j)
        *reinterpret_cast<Packed*>(&dest(j))=pending[j];
      __syncwarp();""")
    s=s[:i]+code+s[j:]
    old="""      convert_and_sts(scores);
#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)
      pipeline_k.consumer_release(smem_pipe_k_read);
      ++smem_pipe_k_read;
#endif"""
    s=replace(s,old,"      encode_pending(scores);",2)
    a=s.index('    auto advance =')
    b=s.index('    int tile = first_tile',a)
    mid=s[a:b]
    opening=mid.index("      pipeline_k.consumer_wait(")
    mid=mid[:opening]+"""      const auto prior_k = smem_pipe_k_read;
      ++smem_pipe_k_read;
"""+mid[opening:]
    spot={
        "carryq":"      pipeline_v.consumer_wait(",
        "carryk":"      auto column_scales =",
        "carryv":"      mute::gemm(tiled_mma_pv",
        "carryin":"      pipeline_k.consumer_wait(",
        "carrypre":"      mute::gemm(tiled_mma_qk",
    }[flag]
    loc=mid.index(spot)
    mid=mid[:loc]+"""      publish_pending();
      asm volatile("" ::: "memory");
      pipeline_k.consumer_release(prior_k);
"""+mid[loc:]
    s=s[:a]+mid+s[b:]
    i=s.index('    // Finish the last probability')
    return s[:i]+"""    publish_pending();
    asm volatile("" ::: "memory");
    pipeline_k.consumer_release(smem_pipe_k_read);
"""+s[i:]
