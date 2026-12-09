"""Run the fixed 8K Attention tiles inside a 16K or 32K layer forward."""
from dataclasses import replace


class SplitPrefillAttention:
    def __init__(self, tile, total_tokens):
        self.tile = tile
        self.total_tokens = total_tokens
        self.lengths = {}

    def run(self, forward, impl, layer, query, key, value, cache, meta, output):
        tile = self.tile
        assert meta.num_prefills == 1 and meta.num_decodes == meta.num_decode_tokens == 0
        tokens = meta.num_actual_tokens
        assert tokens == meta.max_query_len and tokens in (2 * tile, 4 * tile)
        assert meta.causal and meta.kvcomp_metadata is None and meta.prefill is None
        assert len(meta.seq_lens_list) == 1 and meta.actual_seq_lengths_q == [tokens]
        context, = meta.seq_lens_list
        assert tokens <= context <= self.total_tokens and context % tile == 0
        assert query.shape[0] == key.shape[0] == value.shape[0] == output.shape[0] == tokens
        assert meta.slot_mapping.shape[0] >= tokens
        state = type(meta.attn_state)
        for begin in range(0, tokens, tile):
            end = begin + tile
            length = context - tokens + end
            if length not in self.lengths:
                self.lengths[length] = (
                    meta.seq_lens.new_tensor([length]),
                    meta.seq_lens_cpu.new_tensor([length]),
                    meta.query_start_loc.new_tensor([0, tile]),
                )
            lengths, lengths_cpu, offsets = self.lengths[length]
            part = replace(
                meta, seq_lens=lengths, seq_lens_cpu=lengths_cpu, seq_lens_list=[length],
                query_start_loc=offsets, actual_seq_lengths_q=[tile], max_query_len=tile,
                num_actual_tokens=tile, num_actual_tokens_pcp_padded=tile if meta.num_actual_tokens_pcp_padded else 0,
                attn_state=state.PrefillNoCache if length == tile else state.ChunkedPrefill,
                slot_mapping=meta.slot_mapping[begin:end],
            )
            dest = output[begin:end]
            assert forward(impl, layer, query[begin:end], key[begin:end], value[begin:end],
                           cache, part, output=dest) is dest
        return output
