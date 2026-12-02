"""Route the last prefill chunk through the verified large-pool kernel."""
from functools import partial
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from promote_recent import promote_recent_keys
import resident_key
from quant_attention import attention_ascend_carried as carried, cache, vllm_ascend
from verify_resident import (
    CanonicalSource, LinkedPrefix, NativeQueryQuantizer, ResidentPoolSource,
    append_joint, digest, entry_with_width, load_entry, selected,
)
import prepare_dense_logical_pages


COUNT = 8192
POOL = 768
SEQUENCE = 4 * COUNT
WIDTH = 128
ROOT = Path("/result")
ARMS = ("logical", "resident")
BINARIES = {
    "logical": (Path("/ordered/kv_head_reverse-bf16.o"),
                "b7e05389e233b5c6bc4ab8b131e42278c0d3be2c518db8a69dcfdf110a360fae"),
    "resident": (Path("/wide-descriptors/wide-bf16.o"),
                 "561a272eeec009a25cb4e7c198f662a52db1768b99396ddff9f9c0b20c7980c3"),
}


class ResidentRuntime:
    def __init__(self, rank):
        self.rank = rank
        self.original = vllm_ascend.forward_reserved_paged
        self.view = cache.view_reserved_kv_page
        self.arm = "logical"
        self.counts = {a: {"final": 0, "promoted": 0, "early": 0} for a in ARMS}
        self.payloads = {}
        sys.modules.setdefault('prepare_logical_pages', prepare_dense_logical_pages)
        self.modules = {
            "logical": load_entry(Path("/logical/attention_logical_entry.py"), "runtime_logical"),
            "resident": load_entry(Path("/wide-run/attention_sparse_fallback.py"), "runtime_resident"),
        }
        self.modules["logical"].prepare_logical_pages = prepare_dense_logical_pages.run
        self.modules["resident"].kv_buffers = resident_key.buffers
        self.modules["resident"].prepare_kv_with_plan = partial(resident_key.prepare, emit_all_valid=True)
        rank_dir = ROOT / f"rank-{rank}"
        rank_dir.mkdir()
        self.quantizer = NativeQueryQuantizer(torch.bfloat16, rank_dir)
        self.linked = {}
        for arm, (path, sha) in BINARIES.items():
            assert digest(path) == sha, (arm, path, digest(path))
            directory = rank_dir / arm
            directory.mkdir()
            source = ResidentPoolSource() if arm == "resident" else CanonicalSource()
            self.linked[arm] = LinkedPrefix(source, path, directory)

    def state(self):
        part = self.counts[self.arm]
        return {"rank": self.rank, "arm": self.arm, **part,
                "launched": self.linked[self.arm].launches,
                "q_native": self.quantizer.launches,
                "pool_layers": len(self.payloads),
                "binary_sha256": self.linked[self.arm].binary_id}

    def _key_shadow(self, raw_key_storage):
        identity = raw_key_storage.data_ptr()
        if identity not in self.payloads:
            self.payloads[identity] = resident_key.ResidentKey.from_reserved(torch.empty_like(raw_key_storage))
        return self.payloads[identity]

    def _quantize(self, query):
        quantized = cache._empty_token_rows(query, 8)
        rows = COUNT * 16
        self.quantizer[(rows // 32, 1, 1)](
            query, quantized.codes, quantized.scales, rows, *query.stride()[:2], 16, WIDTH, 32, 0,
            num_warps=4, multibuffer=False,
        )
        return quantized

    def forward(self, query, key, value, allocation, table, lengths, offsets, slots, output, **kwargs):
        original = self.original
        if (kwargs["max_query_len"] != COUNT or kwargs["num_actual_tokens"] != COUNT
                or key is None or not kwargs["carry_pv"] or kwargs["bits"] != 8):
            return original(query, key, value, allocation, table, lengths, offsets, slots, output, **kwargs)
        context = kwargs["max_seq_len"]
        assert context in (COUNT, 2 * COUNT, 3 * COUNT, SEQUENCE), context
        assert query.dtype == torch.bfloat16 and table.shape[0] == 1
        assert allocation[0].shape == (POOL, 128, 2, WIDTH), allocation[0].shape
        style = self.arm
        counts = self.counts[style]
        raw_storage = allocation[0]
        source = self.view(raw_storage, 8)
        shadow = self._key_shadow(raw_storage) if style == "resident" else None

        def promote(active_slots):
            if shadow is not None:
                promote_recent_keys(source, shadow, active_slots)
                counts["promoted"] += 1

        if context < SEQUENCE:
            result = original(query, key, value, allocation, table, lengths, offsets, slots, output, **kwargs)
            promote(slots[:COUNT])
            counts["early"] += 1
            return result

        active_table = table[0, :256].contiguous().unsqueeze(0)
        assert active_table.shape == (1, 256) and active_table.stride() == (256, 1)
        # The final prefill writes canonical K for the existing decode graph, then updates the resident K view.
        def append(q, k, v, active_slots, k_cache, v_cache, *, value_head_scales):
            if shadow is not None:
                assert k_cache is shadow
            else:
                assert k_cache.codes.data_ptr() == source.codes.data_ptr()
            result = append_joint(self._quantize, q, k, v, active_slots, source, v_cache,
                                  value_head_scales=value_head_scales)
            promote(active_slots)
            return result

        def cache_view(storage, bits):
            if shadow is not None and storage.data_ptr() == raw_storage.data_ptr():
                assert bits == 8
                return shadow
            return self.view(storage, bits)

        def keep_pool(q, k, v, page_table, seq_lengths, max_context):
            assert k.codes.shape[0] == POOL and page_table.shape == (1, 256) and max_context == SEQUENCE
            return q, k, v, page_table

        entry = partial(entry_with_width, self.modules[style].npu_paired_paged_prefill, 128, True)
        before = self.linked[style].launches
        with (selected(entry),
              patch.object(carried, "token_prefill_carried", self.linked[style]),
              patch.object(cache, "view_reserved_kv_page", cache_view),
              patch.object(cache, "quantize_qkv_to_paged", append),
              patch.object(cache, "materialize_active_kv", keep_pool)):
            result = original(query, key, value, allocation, active_table, lengths, offsets, slots, output, **kwargs)
        assert self.linked[style].launches == before + 1
        counts["final"] += 1
        return result


class ResidentBenchmarkWorker:
    def flagos_resident_select(self, arm):
        from vllm.distributed import get_tensor_model_parallel_rank

        assert arm in ARMS
        if not hasattr(self, "_flagos_resident"):
            self._flagos_resident = ResidentRuntime(get_tensor_model_parallel_rank())
            vllm_ascend.forward_reserved_paged = self._flagos_resident.forward
        self._flagos_resident.arm = arm
        return self._flagos_resident.state()

    def flagos_resident_state(self):
        return self._flagos_resident.state()
