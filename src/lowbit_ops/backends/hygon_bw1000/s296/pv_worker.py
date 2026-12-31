"""Attach only to prefill after the frozen model's decode capture was verified."""

import json
import math
from collections import Counter
from pathlib import Path

import torch
from bw1000_attention_wave_worker import pipeline
from bw1000_decode_load_worker import Audit as BaseAudit
from pv_common import NaturalAudit
from risk import RANGE_ALARM
from pv_stage import FRONT, Native, fit, pack, policy, refit
from risk import first_layers, width

from backends.hygon_bw1000.prefill_qkv import MatrixKeyPages, MatrixValuePages
from quant_attention.prefill_layout import complete_geometry

SIZES = (8192, 16384, 24576, 32768)
EXPECTED = [(n, l) for n in SIZES for l in range(48)]
OLD = (
    "wave_prefill",
    "wave_scale_fold",
    "wave_resident",
    "wave_steady",
    "wave_softmax",
    "wave_cached_center",
)


def plan(sizes, tail, variant):
    front = first_layers(variant) if 8192 in sizes else set()
    return {
        (n, l): w
        for n, l in EXPECTED
        if n in sizes and (n != 8192 or l in front) and (w := width(tail, l, n))
    }


class Observer:
    def __init__(self, variant, sizes, tail):
        import bw1000_attention_wave_worker as wave
        from vllm_hcu.v1.attention.backends.flash_attn import FlashAttentionImpl

        self.api = Native()
        proof = json.loads(Path("/work/proof.json").read_text())
        assert (
            proof["binary"] == self.api.digest and self.api.source == proof["stage"] and proof["verified"]
        )
        assert variant in proof["args"]["variants"]
        from risk import CODE_MASS, SHARED_PROBE, PAIR_PROBE, SAME_CODES
        assert variant not in SAME_CODES, "Matched matrix interventions cannot enter any model"
        assert variant not in SHARED_PROBE and variant not in PAIR_PROBE, "Shared-grid diagnostics cannot enter any model"
        assert variant not in CODE_MASS, "Code-normalization pilot is operator-only"
        assert variant != 1208 and not 1186 <= variant <= 1200 and not 1239 <= variant <= 1244 and not 1250 <= variant <= 1258, "Artificial work may not enter model comparisons"
        valid = {
            (case["dtype"], case["keys"])
            for case in proof["tests"]
            if case["accuracy"][str(variant)]["same_l2"] < 0.01
        }
        assert ("fp16", 32768) in valid and ("bf16", 32768) in valid
        assert len(set(sizes)) == len(sizes) and all(s in SIZES for s in sizes)
        assert 8192 not in sizes or (variant in FRONT and tail == 256)
        assert proof["args"]["tail"] == tail
        if variant >= 928:
            assert all(("bf16", s) in valid for s in sizes), (
                "Model requires op replay for each requested chunk"
            )
            assert all(t["tail"] == width(tail, t["layer"], t["keys"]) for t in proof["tests"])
        assert 128 <= tail <= 2048 and tail % 128 == 0 or tail in (-2, -1, 0)
        self.variant = variant
        self.sizes = sizes
        self.tail = tail
        self.mixed = plan(sizes, tail, variant)
        self.counts = Counter(n for n, l in self.mixed)
        self.rows = policy(variant)[1] * 16
        self.init_counts = pipeline._FEATURE_COUNTS.copy()
        assert self.init_counts["wave_token_query"] == 144
        assert self.init_counts["wave_fragment_schedule"] == 48
        self.frozen = pipeline._low_bit_paged_attention
        assert self.frozen is wave._native_prefill
        self.forward = FlashAttentionImpl.forward
        self.forward_type = FlashAttentionImpl
        self.active = False
        self.current = None
        self.index = 0
        self.live = None
        self.refinement = None
        self.layer_variant = [variant]*48
        self.by_site = {}
        self.select(False)
        assert wave._fragment_cases[32768] == 123
        assert all(wave._query_cases[x] == 124 for x in SIZES[:3])
        self.buffer = torch.empty((len(self.mixed), 4, 4096), device="cuda", dtype=torch.uint8)

    def select(self, enable):
        if self.active == enable:
            return
        counts = pipeline._FEATURE_COUNTS
        counts.clear()
        counts.update(self.init_counts)
        self.active = enable
        if not enable:
            pipeline._low_bit_paged_attention = self.frozen
            self.forward_type.forward = self.forward
            return
        # Subtract bypassed frozen launches, including in layers where
        # token-query would normally shadow the fragment recipe.
        for name in OLD + ("wave_fragment_schedule", "wave_token_query"):
            if name == "wave_token_query":
                replaced = self.counts[8192] + self.counts[16384] + self.counts[24576]
            elif name == "wave_fragment_schedule":
                replaced = self.counts[32768]
            else:
                replaced = len(self.mixed)
            counts[name] -= replaced
            assert counts[name] >= 0
            if counts[name] == 0:
                del counts[name]

        def mark(impl, layer, query, key, value, kv_cache, attn_metadata, *args, **kw):
            q, k, v, cache, meta = query, key, value, kv_cache, attn_metadata
            if meta is not None and meta.max_query_len == 8192:
                names = layer.layer_name.split(".")
                lid = int(names[names.index("layers") + 1])
                self.current = (meta.max_seq_len, lid)
                assert self.current == EXPECTED[self.index]
                try:
                    return self.forward(impl, layer, q, k, v, cache, meta, *args, **kw)
                finally:
                    assert self.current is None
            return self.forward(impl, layer, q, k, v, cache, meta, *args, **kw)

        self.forward_type.forward = mark
        pipeline._low_bit_paged_attention = self.attend

    def reset(self):
        self.current = None
        self.index = 0
        self.hits = []
        self.executed = []
        self.shift_marks = []
        self.meta = {}
        self.fit_calls = 0
        if self.active:
            self.buffer.zero_()

    def attend(self, q, k, v, table, lengths, offsets, **kw):
        pos = self.current
        self.current = None
        n, layer = pos
        assert pos == EXPECTED[self.index] and n == kw["max_seq_len"]
        self.index += 1
        if pos not in self.mixed:
            return self.frozen(q, k, v, table, lengths, offsets, **kw)
        assert isinstance(k, MatrixKeyPages) and isinstance(v, MatrixValuePages)
        assert (
            kw["max_query_len"] == 8192
            and kw.get("causal", True)
            and math.isclose(kw["softmax_scale"], 128**-0.5)
        )
        assert table.shape[0] == 1 and lengths.numel() == 1 and offsets.numel() == 2
        out = kw["out"]
        assert out.dtype == torch.bfloat16
        tail = self.mixed[pos]
        active = self.by_site.get((n,layer), self.layer_variant[layer])
        if layer not in self.meta or refit(active):
            self.meta[layer] = fit(v, table, active, n)
            self.fit_calls += 1
        ops = pack(q, k, v, table, lengths, n, tail, self.meta[layer], active)
        # Retain the four head cutoffs from each fit. Avoid synchronizing
        # or adding copies to the timed forward pass.
        if self.meta[layer].numel() in (1032, 1040):
            self.shift_marks.append(self.meta[layer])
        geometry = complete_geometry(table, lengths, offsets, n, 8192, 64, k.codes.shape[0])
        pipeline._record_feature("matrix_value_pages")
        pipeline._record_feature("matrix_key_pages")
        flags = self.buffer[len(self.hits)]
        result = self.api.complete(
            geometry, ops, out, flags, tail, active, k, v, table, lengths, offsets
        )
        if self.live is not None:
            self.live.save(n,layer,active,q,k,v,table,lengths,result,self.meta[layer],flags)
        self.executed.append(active)
        self.hits.append(pos)
        return result

    def finish(self):
        if not self.active:
            assert self.index == 0
            return None
        assert self.index == 192 and self.hits == list(self.mixed)
        assert self.executed == [self.by_site.get((n,l), self.layer_variant[l]) for n,l in self.hits]
        shifts = {}
        if self.shift_marks:
            assert len(self.shift_marks) == len(self.hits)
            # This RPC runs after the request timer has stopped. Record
            # effective FP16 suffix extensions in units of 128-token tiles.
            cutoffs = torch.stack([m[1028:1032] for m in self.shift_marks]).cpu().tolist()
            tiles, counts = 0, Counter()
            used = [m[1032:1040].view(torch.int64) for m,active in
                    zip(self.shift_marks,self.executed,strict=True) if active in RANGE_ALARM]
            for pos, row, meta, active in zip(self.hits, cutoffs, self.shift_marks, self.executed, strict=True):
                n, layer = pos
                masks = None
                if active in RANGE_ALARM:
                    assert meta.numel()==1040
                elif meta.numel() == 1040:
                    masks = [m & ((1 << 64) - 1) for m in meta[1032:1040].view(torch.int64).tolist()]
                for head, mark in enumerate(row):
                    if masks is not None:
                        mask = masks[head]
                        assert (mask != 0) == (mark < n)
                        if mask:
                            assert (mask & -mask).bit_length() - 1 == int(mark) // 128
                    if mark < n:
                        assert n - 8192 <= mark < n - self.mixed[pos] and mark % 32 == 0
                        counts[n] += 1
                        tiles += (
                            masks[head].bit_count()
                            if masks is not None
                            else (n - self.mixed[pos] - (int(mark) & ~127)) // 128
                        )
            shifts = dict(shifted_heads=dict(counts), checked_heads=4 * len(self.hits), shifted_tiles=tiles)
            if used:
                gains=torch.stack(used).cpu().tolist()
                assert all(0<=m<1<<62 for ms in gains for m in ms)
                shifts["range_groups"]=sum(m.bit_count() for ms in gains for m in ms)
                shifts["range_calls"]=len(used)
        return dict(
            **shifts,
            **(dict(refinement=self.refinement,effective=dict(Counter(self.executed))) if self.refinement else {}),
            calls=len(self.hits),
            by_keys=dict(self.counts),
            fit_layers=len(self.meta),
            fit_calls=self.fit_calls,
            variant=self.variant,
            rescue_waves=int(torch.count_nonzero(self.buffer)),
            waves_per_launch=4 * 65536 // self.rows,
        )

    def info(self):
        coverage = {str(n): {str(l): t for (k, l), t in self.mixed.items() if k == n} for n in SIZES}
        return dict(
            variant=self.variant,
            binary=self.api.digest,
            stage=self.api.source,
            coverage=coverage,
            policy=f"P127-{self.variant}-" + ("-".join(map(str, self.sizes))) + f"-tail{self.tail}",
        )


class Audit(NaturalAudit, BaseAudit):
    def select_experts(self, names):
        from moe_live import ExpertHooks

        if not hasattr(self, "_next_experts"):
            self._next_experts = ExpertHooks()
        return self._next_experts.select(names)

    def select_mixer(self, cols):
        from moe_next import Mix

        if not hasattr(self, "_pv_mixer"):
            self._pv_mixer = Mix()
        return self._pv_mixer.select(cols)

    def select_mix_norm(self, mode):
        from mix_live import AcrossLayers

        if not hasattr(self, "_pv_across"):
            self._pv_across = AcrossLayers(self.model_runner.model, self._pv_mixer)
        return self._pv_across.switch(mode)

    def capture_experts(self, begin):
        from moe_live import Capture

        if begin:
            self._expert_capture = Capture()
            self._expert_capture.install()
            return True
        return self._expert_capture.finish()

    def arm_pv(self, variant, sizes, tail):
        self._pv = Observer(variant, sizes, tail)
        return self._pv.info()

    def configure_sites(self, record):
        from prefill_rules import validated, DEFAULT

        op = self._pv
        assert op.variant == DEFAULT and tuple(op.sizes)==SIZES and len(op.mixed)==192
        assert not op.active and not op.refinement and not op.by_site and op.tail==256
        proof = json.loads(Path("/work/proof.json").read_bytes())
        assert proof["binary"] == op.api.digest and proof["stage"] == op.api.source
        op.by_site = validated(record, proof)
        assert list(op.by_site)==EXPECTED and all(refit(v) for v in set(op.by_site.values()))
        op.refinement = record
        return [op.by_site[site] for site in EXPECTED]

    def refine_values(self, plan):
        op = self._pv
        assert op.variant==1153 and tuple(op.sizes)==SIZES and len(op.mixed)==192
        assert not op.active and not op.refinement and op.tail==256
        v,layers = plan["variant"],plan["layers"]
        assert v in (1175,1181,1182,1184,1201,1202,1203,1204,1205)
        assert layers and sorted(set(layers))==layers and 0<=min(layers)<=max(layers)<48
        proof = json.loads(Path("/work/proof.json").read_bytes())
        assert proof["verified"] and proof["binary"] == op.api.digest
        assert v in proof["args"]["variants"] and plan["layer_count"]==len(layers)
        for n in SIZES:
            for dtype in ("fp16","bf16"):
                assert any(t["dtype"]==dtype and t["keys"]==n and t["tail"]==256
                           and t["accuracy"][str(v)]["same_l2"]<.01 for t in proof["tests"])
        for layer in layers:
            op.layer_variant[layer] = v
        op.refinement = plan
        return op.layer_variant

    def set_live_capture(self, layers, case=None):
        from live_reference import Capture
        if layers:
            assert self._pv.live is None and self._pv.active
            self._pv.live = Capture(layers,case)
            return True
        saved, self._pv.live = self._pv.live, None
        return saved.result()

    def test_protected_layers(self, layers):
        """Controlled fixed trajectories only. Keep all cache and Decode hooks intact."""
        op = self._pv
        assert op.variant == 1017 and op.tail == 256 and tuple(op.sizes) == SIZES
        assert tuple(layers) in ((), (0,), (0, 45))
        op.select(False)
        expected = plan(SIZES, op.tail, op.variant)
        assert len(expected) == 192 and len(op.buffer) == 192
        op.mixed = {scope: w for scope, w in expected.items() if scope[1] not in layers}
        op.counts = Counter(n for n, l in op.mixed)
        op.select(True)
        return op.info()

    def select_first(self, first):
        op = self._pv
        assert (
            op.variant in FRONT and op.tail == 256 and len(op.buffer) == 144 + len(first_layers(op.variant))
        )
        op.select(False)
        op.sizes = SIZES if first else SIZES[1:]
        op.mixed = plan(op.sizes, op.tail, op.variant)
        op.counts = Counter(n for n, l in op.mixed)
        op.select(True)
        return op.info()

    def select_pv(self, enabled):
        self._pv.select(enabled)
        return self._pv.active

    def restore_trace_annotations(self):
        # The original wrapper would shadow the class-level dispatcher by
        # installing a cached bound FlashAttentionImpl.forward on each layer.
        # Keep its outer Attention module scope and the phase annotations.
        assert not self._pv.active and not self._scopes_enabled
        scopes = self._scope_entries
        self._scope_entries = [
            entry
            for entry in scopes
            if not (isinstance(entry[0], self._pv.forward_type) and entry[1] == "forward")
        ]
        return self.set_profiling_wrappers(True)

    def capture_projection_inputs(self):
        # Save just the 8 final-step logit rows with the existing local
        # GEMV fixture. No values or expert ids go into the JSON receipt.
        assert self._wave_route.trace
        return self._mv_capture.export(self._wave_route.buffers[0])

    def verify_route(self):
        return self._wave_route.verify()

    def select_qkv_layout(self, layout):
        return self._joint_producer.set_prefill_layout(layout)

    def verify_producer(self, start):
        item = self._joint_producer
        if start:
            assert not item.check and not item.values
            item.check = True
            return True
        return item.check_result()

    def begin_native_request(self):
        if hasattr(self, "_wave_route"):
            self._wave_route.begin()
        if hasattr(self, "_joint_producer"):
            self._joint_producer.hits = 0
            if self._joint_producer.o_rows is not None:
                self._joint_producer.o_rows.begin()
        self._pv.reset()
        if hasattr(self, "_next_experts"):
            self._next_experts.begin()
        if hasattr(self, "_pv_mixer"):
            self._pv_mixer.calls = 0
        if hasattr(self, "_pv_across"):
            self._pv_across.begin()
        return super().begin_native_request()

    def finish_native_request(self):
        result = super().finish_native_request()
        result["pv"] = self._pv.finish()
        if hasattr(self, "_wave_route"):
            result["decode_route"] = self._wave_route.finish()
        if hasattr(self, "_joint_producer"):
            result["producer"] = self._joint_producer.finish()
        if hasattr(self, "_next_experts"):
            result["expert_next"] = self._next_experts.finish()
        if hasattr(self, "_pv_mixer"):
            m = self._pv_mixer
            if hasattr(self, "_pv_across"):
                result["mix_norm"] = self._pv_across.finish()
            across = result.get("mix_norm", {}).get("mode") == "rowparity"
            assert m.calls == (4 if across else 192 if m.cols else 0)
            result["mixer"] = dict(cols=m.cols, calls=m.calls, code=m.binary if m.cols else None)
        return result
