"""Read scale vectors directly from the contiguous staging array on MP31."""
from generate import replace


def direct(s,mode):
    assert "int cur_page = page_index;" in s and "bool full_page = false;" not in s
    # This experiment is restricted to one protected first page.
    assert "fusion_tile_count = history_pages(Q, K, get<0>(blk_coord));" in s
    a=s.index("          const int kv_head = get<2>(blk_coord);",s.index("      while (fusion_tile_count > 0)"))
    b=s.index("          uint32_t bar_id = pipeline_k.producer_get_barrier_id(pipe_state_k);",a)
    assert "reinterpret_cast<float2*>(target)[lane] = scales;" in s[a:b]
    s=s[:a]+"""          pipeline_k.producer_acquire(pipe_state_k);
"""+s[b:]
    s=replace(s,"      return storage.smem_k_scale.data() + stage * size<1>(TileShape{});",
                 "      return params.k_scale + (stage+1)*params.scale_page_stride + kv_head*64;")
    s=s.replace("read_k_scale(smem_pipe_k_read.index())","read_k_scale(first_tile)",1)
    s=replace(s,"read_k_scale(smem_pipe_k_read.index())","read_k_scale(tile)")
    if mode=="readcache":
        s=replace(s,"const volatile float* scales, bool page_valid","const float* scales, bool page_valid")
        s=replace(s,"auto read_k_scale = [&](int stage) -> const volatile float*",
                     "auto read_k_scale = [&](int stage) -> const float*")
        s=s.replace("reinterpret_cast<const volatile F*>","reinterpret_cast<const F*>")
        s=s.replace("reinterpret_cast<const volatile Coef*>","reinterpret_cast<const Coef*>")
    return s
