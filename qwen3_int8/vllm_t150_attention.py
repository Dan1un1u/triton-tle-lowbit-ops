"""Use ixFormer paged Attention in the BI-V150 vLLM comparison."""

from functools import cache


@cache
def install(mode):
    import torch
    from ixformer.contrib.vllm_flash_attn.flash_attn_interface import (
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend, TritonAttentionImpl

    if mode not in {"prefill", "prefill-decode"}:
        raise ValueError(f"unknown ixFormer attention mode: {mode}")
    triton_forward = TritonAttentionImpl.forward
    reported = set()

    def cache_order(include_num_layers_dimension=False):
        # Keep K and V in separate contiguous [page, head, token, dim] planes.
        if include_num_layers_dimension:
            return (0, 2, 1, 4, 3, 5)
        return (1, 0, 3, 2, 4)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:
            return triton_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                                  output_scale, output_block_scale)
        decodes = attn_metadata.max_query_len == 1
        if decodes and mode == "prefill":
            return triton_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                                  output_scale, output_block_scale)
        if (attn_metadata.use_cascade or attn_metadata.causal is not True
                or self.sliding_window != (-1, -1) or self.alibi_slopes is not None or self.sinks is not None
                or output_scale is not None or output_block_scale is not None):
            raise ValueError("ixFormer comparison requires plain causal attention with floating-point output")
        keys, values = (plane.transpose(1, 2) for plane in kv_cache.unbind(1))
        if (keys.dtype != query.dtype or query.dtype not in (torch.float16, torch.bfloat16)
                or not keys.is_contiguous() or not values.is_contiguous()):
            raise ValueError(f"unexpected ixFormer cache layout or dtype: {keys.shape}, {keys.stride()}, {keys.dtype}")

        n = attn_metadata.num_actual_tokens
        table = attn_metadata.block_table
        lengths = attn_metadata.seq_lens
        if decodes:
            flash_attn_with_kvcache(
                query[:n].unsqueeze(1), keys, values, cache_seqlens=lengths, block_table=table,
                softmax_scale=self.scale, causal=True, softcap=self.logits_soft_cap,
                max_context_len=table.size(1) * keys.size(2), use_cuda_graph=True,
                out=output[:n].unsqueeze(1),
            )
        else:
            kv_offsets = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
            flash_attn_varlen_func(
                query[:n], keys, values, attn_metadata.query_start_loc, kv_offsets,
                attn_metadata.max_query_len, attn_metadata.max_seq_len,
                block_table=table, softmax_scale=self.scale, causal=True, softcap=self.logits_soft_cap,
                out=output[:n],
            )
        if decodes not in reported:
            reported.add(decodes)
            print(f"FLAGOS_T150_PAGED {'decode' if decodes else 'prefill'} ixFormer {query.dtype}", flush=True)
        return output

    TritonAttentionBackend.get_kv_cache_stride_order = staticmethod(cache_order)
    TritonAttentionImpl.forward = forward
