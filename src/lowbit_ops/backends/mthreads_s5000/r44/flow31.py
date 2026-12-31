"""MP31 flow experiments. diag* controls deliberately break the math."""
from generate import replace


def tweak(s,sm,mu,flag):
    if flag.startswith("ahead"):
        n=int(flag[5:])
        assert n in (1,2,4,8)
        # Overlap scale loads with the K-ready barrier. No consumer change.
        start=s.index("      while (fusion_tile_count > 0)")
        end=s.index("          asm volatile",start)
        s=s[:start]+"""
      const int kvh = get<2>(blk_coord);
      const int lane = threadIdx.x & (NumThreadsPerWarp - 1);
      constexpr int columns = size<1>(TileShape{});
      auto read_pair = [&](int slot) {
        auto src=params.k_scale+slot*params.scale_page_stride+kvh*columns;
        return reinterpret_cast<float2 const*>(src)[lane];
      };
      constexpr int horizon = """+str(n)+""";
      float2 queue[horizon];
      if constexpr (LoadQK) {
        MUTE_UNROLL
        for(int i=0;i<horizon;++i) queue[i]=read_pair(page_index+min(i,max(fusion_tile_count-1,0)));
      }
      while(fusion_tile_count>0) {
        int cur_page=page_index;
        if constexpr (LoadQK) {
          float2 scales=queue[0];
          MUTE_UNROLL
          for(int i=1;i<horizon;++i) queue[i-1]=queue[i];
          queue[horizon-1]=read_pair(page_index+min(horizon,fusion_tile_count-1));
"""+s[end:]
    elif flag.startswith("skew"):
        # Only permute 64 scalar scale entries per stage. The GEMMs, K/V
        # payload and FP32 softmax see precisely the original elements.
        x=int(flag[4:])
        assert x in (1,2,4,6,8,16,32)
        if x==16:
            perm="((c>>3)|((c&7)<<3))"
        elif x==8:
            perm="((c>>2)|((c&3)<<4))"
        elif x==32:
            perm="((c>>1)|((c&1)<<5))"
        else:
            perm=f"(c^((c>>5)*{x}))"
        s=replace(s,"  static int history_pages(",f"""  static int scale_col(int c) {{ return {perm}; }}
  MUTLASS_HOST_DEVICE
  static int history_pages(""")
        old="          reinterpret_cast<float2*>(target)[lane] = scales;"
        if x in (2,4,6):
            new="          reinterpret_cast<float2*>(target)[scale_col(2*lane)>>1] = scales;"
        else:
            new="""          target[scale_col(2*lane)]=scales.x;
          target[scale_col(2*lane+1)]=scales.y;"""
        s=replace(s,old,new,3)
        s=replace(s,"scales[get<1>(coords_mn(0,j+n))]","scales[scale_col(get<1>(coords_mn(0,j+n)))]")
        s=replace(s,"column_scales[get<1>(coords_mn(0,jj))]","column_scales[scale_col(get<1>(coords_mn(0,jj)))]",2)
    elif flag=="voteafter":
        sm=replace(sm,"""    if constexpr (DrainPV) __musa_tce_wait_group(0);
    if (__any_sync(uint32_t(-1), grow)) {""","""    bool rebase = __any_sync(uint32_t(-1), grow);
    if constexpr (DrainPV) __musa_tce_wait_group(0);
    if (rebase) {""")
    elif flag=="addr32":
        # All pointers address a single packed <=32K chunk. Avoid 64-bit
        # induction on the scale stream while retaining the same elements.
        s=replace(s,"params.k_scale + cur_page * params.scale_page_stride + kv_head * columns",
                   "params.k_scale + (cur_page * 256 + kv_head * 64)",3)
    elif flag=="prefence":
        # Issue QK before the scale read. No change to wait/release order.
        pos=s.index("    auto advance =")
        pre=s.index("      auto column_scales =",pos)
        launch=s.index("      mute::gemm(tiled_mma_qk",pre)
        stop=s.index("      pipeline_v.consumer_wait",launch)
        s=s[:pre]+s[launch:stop]+s[pre:launch]+s[stop:]
    elif flag=="drainp":
        # Both V and P stay live until immediately before PV state mutation.
        sm=replace(sm,"""    if constexpr (DrainPV) __musa_tce_wait_group(0);
    if (__any_sync(uint32_t(-1), grow)) {""","""    if (__any_sync(uint32_t(-1), grow)) {
      if constexpr (DrainPV) __musa_tce_wait_group(0);""")
        a=sm.index("    return correction;",sm.index("    constexpr float limit = 448.f;"))
        sm=sm[:a]+"    else if constexpr (DrainPV) __musa_tce_wait_group(0);\n"+sm[a:]
    elif flag.startswith("diag"):
        if flag in ("diagnovote","diaglinear","diagunit"):
            sm=replace(sm,"    if (__any_sync(uint32_t(-1), grow)) {","    if (false) {")
        if flag=="diaglinear":
            a=sm.index("        mute::fast_exp2(",sm.index("    constexpr float limit = 448.f;"))
            b=sm.index("\n",a)
            sm=sm[:a]+"""
        v4f32_src.x+=64.f;
        v4f32_src.y+=64.f;
        v4f32_src.z+=64.f;
        v4f32_src.w+=64.f;"""+sm[b:]
        elif flag=="diagunit":
            a=s.index("          F y = __musa_mul_f_bst4_vv(raw,sc);")
            b=s.index("\n",a)
            s=s[:a]+"          F y=raw*0.001f;"+s[b:]
        elif flag=="diagnopv":
            i=s.index("    auto advance =")
            j=s.index("      mute::gemm(tiled_mma_pv",i)
            k=s.index("      auto scores =",j)
            # Still drain QK. Keep final PV to make the output depend on V.
            s=s[:j]+"      mate::warpsquad_wait<0>();\n"+s[k:]
        elif flag!="diagnovote":
            raise ValueError(flag)
    else:
        raise ValueError(flag)
    return s,sm,mu
