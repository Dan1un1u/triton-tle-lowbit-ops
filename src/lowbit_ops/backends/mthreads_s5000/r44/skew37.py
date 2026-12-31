"""Put K(i) and V(i-1) behind one TME phase with the same page contract."""
from generate import replace
from whole33 import entry


def coissue(s,mu,mode,prefix=None):
    prefetch=mode.removeprefix("twinpref") if mode.startswith("twinpref") else ""
    if prefetch:
        assert prefetch in ("1","2","4","8") and prefix is None
        mode="twin"
    assert mode in ("twin","twinv")
    assert "    if constexpr (DrainPV)" not in s
    assert '#undef FLAGOS_KEEP_K_UNTIL_P_WRITTEN' not in s
    # K(i) and V(i-1) really are consumed together. Alias the transaction
    # barrier, not the data buffers. All consumers release after P publication.
    rel,src=entry()
    src=replace(src,"pipeline_params_k.transaction_bytes = CollectiveMainloop::TmeTransactionBytesK;",
                "pipeline_params_k.transaction_bytes = CollectiveMainloop::TmeTransactionBytesK + CollectiveMainloop::TmeTransactionBytesV;")
    mu=replace(mu,'#include "'+rel+'"',src)
    start=s.index("      while (fusion_tile_count > 0)")
    stop=s.index("        --fusion_tile_count;",start)
    section=s[start:stop]
    raw=section.index("          copy(params.tme_K.with(bar_id)")
    end=section.index("          ++pipe_state_k;",raw)
    K=section[raw:end]
    V="          copy(params.tme_V.with(bar_id), tVgV(_,_,_,vi), tVsV(_,_,_,pipe_state_k.index()));\n"
    section=section[:raw]+(V+K if mode=="twinv" else K+V)+"          ++pipe_state_k;\n        }\n"
    # First and last rounds carry a single dummy transaction at an already
    # valid address. Never reference an extra physical or uninitialized page.
    if prefix is None:
        section=replace(section,"        int cur_page = page_index;","""        int cur_page = min(last,page_index);
        int vi = max(first,page_index-1);""")
    else:
        assert prefix in (0,1)
        section=replace(section,
                        f"int cur_page = gPT(page_index < first_virtual+{prefix} ? page_index-first_virtual : page_index);",
                        f"""int kp = min(last,page_index);
        int vp = max(first,page_index-1);
        int cur_page = gPT(kp < first_virtual+{prefix} ? kp-first_virtual : kp);
        int v_page = gPT(vp < first_virtual+{prefix} ? vp-first_virtual : vp);
        int vi = v_page >= 0 && v_page < PageCount ? v_page : 0;""")
    section="""      static_assert(KStage==VStage);
      int first=page_index;
      int last=first+fusion_tile_count-1;
      if (fusion_tile_count<=0) return;
      ++fusion_tile_count;
"""+section
    s=s[:start]+section+s[stop:]
    s=replace(s,"    } else if (warp_idx == 1) {","    } else if (false) {")
    a=s.index("    auto advance =")
    b=s.index("    // Finish the last probability",a)
    body=replace(s[a:b],"      pipeline_v.consumer_wait(smem_pipe_v_read);\n","")
    body=replace(body,"smem_pipe_v_read.index()","smem_pipe_k_read.index()")
    body=replace(body,"      pipeline_v.consumer_release(smem_pipe_v_read);\n      ++smem_pipe_v_read;\n","")
    drain=s[b:].replace('pipeline_v.consumer_','pipeline_k.consumer_').replace('smem_pipe_v_read','smem_pipe_k_read')
    s=s[:a]+body+drain
    if prefetch:
        from flow31 import tweak
        s,_,_=tweak(s,"",mu,"ahead"+prefetch)
        s=replace(s,"int cur_page=page_index;", """int cur_page=min(last,page_index);
        int vi=max(first,page_index-1);""")
        # The last TME pair has a dummy key, clamp the *lookahead* too.
        s=replace(s,"slot*params.scale_page_stride","min(last,slot)*params.scale_page_stride")
    return s,mu
