"""Contiguous per-lane coefficient stripes after the page gather."""
from generate import replace


def change(s, flag, *, compact=False):
    # MP31 M32N64 SQMMA: eight aligned columns per lane on this variant.
    # Padding here leaves the paged tensors and the TME descriptors untouched.
    import re
    n, width = map(int,re.fullmatch("pad([0-9]+)w([124])",flag).groups())
    assert 8<=n<=16 and n%width==0
    stride = 8*n if compact else (128 if n!=8 else 64)
    assert stride%2==0
    if n!=8:
        s=replace(s, "KStage * size<1>(TileShape{}), 256> smem_k_scale;",
                  f"KStage * {stride}, 256> smem_k_scale;")
        s=replace(s,"float* target = shared_storage.smem_k_scale.data() + stage * columns;",
                  f"float* target = shared_storage.smem_k_scale.data() + stage * {stride};")
        s=replace(s,"shared_storage.smem_k_scale.data() + pipe_state_k.index() * columns;",
                  f"shared_storage.smem_k_scale.data() + pipe_state_k.index() * {stride};",2)
        if n%2:
            store=f"""int col=(lane>>2)*{n}+(lane&3)*2;
          target[col]=scales.x; target[col+1]=scales.y;"""
        else:
            store=f"reinterpret_cast<float2*>(target)[(lane>>2)*{n//2}+(lane&3)] = scales;"
        s=replace(s,"reinterpret_cast<float2*>(target)[lane] = scales;",store,3)
    s=replace(s,"return storage.smem_k_scale.data() + stage * size<1>(TileShape{});",
              f"return storage.smem_k_scale.data() + stage * {stride} + (get<1>(coords_mn(0,0))>>3)*{n};")
    s=replace(s,"scales[get<1>(coords_mn(0,j+n))]","scales[j+n]")
    s=replace(s,"column_scales[get<1>(coords_mn(0,jj))]","column_scales[jj]",2)
    if width>1:
        s=replace(s,'''      MUTLASS_PRAGMA_UNROLL
      for (int jj=0;jj<4;jj++) pre[jj]=column_scales[jj];''',f'''      using KPiece=float __attribute__((ext_vector_type({width})));
      MUTLASS_PRAGMA_UNROLL
      for(int jj=0; jj<4; jj+={width}){{
        KPiece t=*reinterpret_cast<const volatile KPiece*>(column_scales+jj);
        MUTLASS_PRAGMA_UNROLL
        for(int z=0;z<{width};++z)pre[jj+z]=t[z];
      }}''',2)
        s=replace(s,'''        MUTLASS_PRAGMA_UNROLL
        for (int n=0;n<4;n++) sc[n]=(j+n < 4) ? pre[j+n] : scales[j+n];''',f'''        if(j==0){{
          MUTLASS_PRAGMA_UNROLL
          for(int z=0;z<4;++z)sc[z]=pre[z];
        }}else{{
          using Piece=float __attribute__((ext_vector_type({width})));
          MUTLASS_PRAGMA_UNROLL
          for(int k=0;k<4;k+={width}){{
            Piece t=*reinterpret_cast<const volatile Piece*>(scales+j+k);
            MUTLASS_PRAGMA_UNROLL
            for(int z=0;z<{width};++z)sc[k+z]=t[z];
          }}
        }}''')
    return s
