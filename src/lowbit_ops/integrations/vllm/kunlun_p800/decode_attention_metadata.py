"""Build Kunlun attention metadata from the existing singleton Decode packet."""

from collections import Counter
from dataclasses import fields
from time import perf_counter_ns

import torch

from vllm_xpu.v1.attention.backends.kunlun_attention import (
    KunlunAttentionMetadataBuilder,
    KunlunMetadata,
)


class DecodeAttentionMetadata:
    def __init__(self, runner, packet):
        [[group]] = runner.attn_groups
        builder = group.get_metadata_builder(0)
        if type(builder) is not KunlunAttentionMetadataBuilder or builder.is_spec_decode:
            raise ValueError("The singleton metadata path requires the Kunlun Decode builder")
        self.packet = packet
        self.stock_build = builder.build
        self.host_prefix = torch.zeros(2, dtype=torch.int32)
        self.host_prefix_array = self.host_prefix.numpy()
        self.counters = Counter()
        self.mode = "stock"
        builder.build = self.build

    def set_mode(self, mode):
        if mode not in {"stock", "validate", "fast"}:
            raise ValueError(mode)
        self.mode = mode
        self.packet.publish_attention_prefix = mode != "stock"
        self.counters.clear()

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        if not (self.packet.used_packet and common_prefix_len == 0 and
                common.num_reqs == common.num_actual_tokens == common.max_query_len == 1 and
                common._seq_lens_cpu is not None and common.query_start_loc_cpu.shape == (2,)):
            return self.stock_build(common_prefix_len, common, fast_build)

        start = perf_counter_ns()
        self.counters["eligible_calls"] += 1
        if self.mode == "stock":
            result = self.stock_build(common_prefix_len, common, fast_build)
        else:
            seq_length = int(self.packet.optimistic_cpu[0])
            self.host_prefix_array[1] = seq_length
            result = KunlunMetadata(
                num_actual_tokens=1,
                num_prefills=0,
                slot_mapping=common.slot_mapping,
                enable_kv_scales_calculation=True,
                num_prefill_tokens=0,
                num_decode_tokens=1,
                seq_lens_tensor=common.seq_lens,
                seq_lens_tensor_host=common._seq_lens_cpu,
                max_query_len=0,
                max_decode_query_len=None,
                max_kv_len=seq_length,
                max_prefill_seq_len=0,
                max_decode_seq_len=1,
                query_start_loc=common.query_start_loc,
                query_start_loc_host=common.query_start_loc_cpu,
                kv_prefix_start_loc_host=self.host_prefix,
                kv_prefix_start_loc=self.packet.attention_prefix,
                seq_start_loc=None,
                context_lens_tensor=None,
                block_tables=common.block_table_tensor,
                use_cuda_graph=False,
                is_spec_decode=False,
                causal=common.causal,
            )
            self.counters["fast_calls"] += 1
            if self.mode == "validate":
                reference = self.stock_build(common_prefix_len, common, fast_build)
                for field in fields(reference):
                    actual, expected = getattr(result, field.name), getattr(reference, field.name)
                    if isinstance(expected, torch.Tensor):
                        assert actual.dtype == expected.dtype and torch.equal(actual, expected), field.name
                    else:
                        assert actual == expected, field.name
                self.counters["verified_calls"] += 1
        self.counters["builder_ns"] += perf_counter_ns() - start
        return result
