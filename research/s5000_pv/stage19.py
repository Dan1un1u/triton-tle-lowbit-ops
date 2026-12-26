"""Experiments confined to the dense 64-token history, after page gathering."""
from generate import replace


def tweak(s,flag):
    if flag=="denseflags":
        # Page ids are already linear. The gather has no pad rows on this shape.
        assert "int cur_page = page_index;" in s
        assert "F y = __musa_mul_f_bst4_vv" in s
        j=s.index("          bool full_page = false;")
        k=s.index("          asm volatile(",j)
        s=s[:j]+s[k:]
        s=replace(s,"""          if (lane == 0) {
            shared_storage.full_key_tile[stage] = full_page;
          }
""","")
        s=replace(s,"""      const volatile int* valid = storage.full_key_tile;
      page_valid = valid[smem_pipe_k_read.index()];""","",2)
    elif flag in ("pre4","pre8"):
        # Stage selected K multipliers after the K wait, before draining SQMMA.
        # The register budget is intentionally capped at two resident CTAs.
        n=int(flag[-1])
        s=replace(s,"auto causal_mask, int) {","auto causal_mask, int, const float* pre) {")
        s=replace(s,"sc[n]=scales[get<1>(coords_mn(0,j+n))];",
                 "sc[n]=(j+n < "+str(n)+") ? pre[j+n] : scales[get<1>(coords_mn(0,j+n))];")
        s=replace(s,"      auto column_scales = read_k_scale(smem_pipe_k_read.index());","""
      auto column_scales = read_k_scale(smem_pipe_k_read.index());
      float pre[N];
      static_assert(size<1>(coords_mn)==8);
      MUTLASS_PRAGMA_UNROLL
      for (int jj=0;jj<N;jj++) pre[jj]=column_scales[get<1>(coords_mn(0,jj))];
      asm volatile("" ::: "memory");""".replace("[N]","["+str(n)+"]").replace("jj<N","jj<"+str(n)),2)
        s=replace(s,"first_tile * size<1>(TileShape{}));","first_tile * size<1>(TileShape{}),pre);")
        s=replace(s,"masked, tile * size<1>(TileShape{}));","masked, tile * size<1>(TileShape{}),pre);")
    elif flag in ("wide4","loader4","eager4"):
        # Dense S5000 MP31 layout gives each lane 8 consecutive columns.
        if flag in ("wide4","loader4"):
            s=replace(s,"""        F sc;
        MUTLASS_PRAGMA_UNROLL
        for (int n=0;n<4;n++) sc[n]=scales[get<1>(coords_mn(0,j+n))];""","""
        static_assert(size<1>(coords_mn)==8);
        F sc=*reinterpret_cast<const volatile F*>(scales+get<1>(coords_mn(0,j)));""")
        if flag in ("eager4","loader4"):
            first="*reinterpret_cast<const volatile F*>(scales+get<1>(coords_mn(0,j)))"
            s=replace(s,"auto causal_mask, int) {","auto causal_mask, int, float4 cached) {")
            s=replace(s,"      auto column_scales = read_k_scale(smem_pipe_k_read.index());","""
      auto column_scales = read_k_scale(smem_pipe_k_read.index());
      using Coef = float __attribute__((ext_vector_type(4)));
      Coef early=*reinterpret_cast<const volatile Coef*>(column_scales+get<1>(coords_mn(0,0)));
      float4 cached=make_float4(early[0],early[1],early[2],early[3]);
      asm volatile("" ::: "memory");""",2)
            if flag=="eager4":
                s=replace(s,"sc[n]=scales[get<1>(coords_mn(0,j+n))];",
                          "sc[n]=j==0?reinterpret_cast<float*>(&cached)[n]:scales[get<1>(coords_mn(0,j+n))];")
            else:
                s=replace(s,first,"j==0?F{cached.x,cached.y,cached.z,cached.w}:"+first)
            s=replace(s,"first_tile * size<1>(TileShape{}));","first_tile * size<1>(TileShape{}),cached);")
            s=replace(s,"masked, tile * size<1>(TileShape{}));","masked, tile * size<1>(TileShape{}),cached);")
    else:
        raise ValueError(flag)
    return s
