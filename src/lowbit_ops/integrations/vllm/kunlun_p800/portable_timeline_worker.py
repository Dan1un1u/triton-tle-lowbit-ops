from p800_chunk_profile_worker import ProfileAuditWorker
from timeline_worker import TimelineMixin
from vocab_gap_worker import VocabGapMixin


class PortableTimelineWorker(VocabGapMixin, TimelineMixin, ProfileAuditWorker):
    def set_p800_prefill_rmsnorm(self, predicated, predicated_head, residual_pipeline=False,
                               mixed_smem=False, guarded=False):
        import os

        from backends.kunlun_p800 import raw_prefill

        os.environ["FLAGOS_P800_PREFILL_RMSNORM_GATHER"] = "1"
        os.environ["FLAGOS_P800_PREFILL_RMSNORM_PREDICATED"] = str(int(predicated))
        os.environ["FLAGOS_P800_PREFILL_HEAD_NORM_PREDICATED"] = str(int(predicated_head))
        os.environ["FLAGOS_P800_PREFILL_RESIDUAL_PIPELINE"] = str(int(residual_pipeline))
        os.environ["FLAGOS_P800_PREFILL_MIXED_SMEM_NORM"] = str(int(mixed_smem))
        os.environ["FLAGOS_P800_PREFILL_MIXED_GUARDED"] = str(int(guarded))
        raw_prefill.PREFILL_GUARDED_NORM_CALLS = 0
        raw_prefill.PREFILL_MIXED_SMEM_NORM_CALLS = 0
        raw_prefill.PREFILL_RESIDUAL_PIPELINE_CALLS = 0
        raw_prefill.PREFILL_GATHER_NORM_CALLS = 0
        raw_prefill.PREFILL_PREDICATED_NORM_CALLS = 0
        raw_prefill.PREFILL_PREDICATED_HEAD_NORM_CALLS = 0
        return 0

    def get_p800_prefill_rmsnorm_dispatch(self):
        from backends.kunlun_p800 import raw_prefill

        return (raw_prefill.PREFILL_GATHER_NORM_CALLS, raw_prefill.PREFILL_PREDICATED_NORM_CALLS,
                raw_prefill.PREFILL_PREDICATED_HEAD_NORM_CALLS)

    def get_p800_prefill_residual_pipeline_calls(self):
        from backends.kunlun_p800.raw_prefill import PREFILL_RESIDUAL_PIPELINE_CALLS

        return PREFILL_RESIDUAL_PIPELINE_CALLS

    def get_p800_prefill_mixed_smem_norm_calls(self):
        from backends.kunlun_p800.raw_prefill import PREFILL_MIXED_SMEM_NORM_CALLS

        return PREFILL_MIXED_SMEM_NORM_CALLS

    def get_p800_prefill_guarded_norm_calls(self):
        from backends.kunlun_p800.raw_prefill import PREFILL_GUARDED_NORM_CALLS

        return PREFILL_GUARDED_NORM_CALLS

    def install_p800_attention_metadata(self):
        from decode_attention_metadata import DecodeAttentionMetadata

        self._decode_attention_metadata = DecodeAttentionMetadata(
            self.model_runner, self._decode_metadata_reuse
        )
        return self.rank

    def set_p800_attention_metadata(self, mode):
        self._decode_attention_metadata.set_mode(mode)
        return self.rank

    def read_p800_attention_metadata(self):
        return dict(self._decode_attention_metadata.counters)

    def begin_route_layout_audit(self, mode, slot):
        """Only for untimed checks. Observe the actual page order, never change it."""
        assert mode in ("record", "compare_fast") and 0 <= slot < 4
        if mode == "record" and slot == 0:
            self._p800_layout_refs = {}
        if mode == "compare_fast":
            self._p800_logit_reference = self._p800_layout_refs[slot][1]
        self._p800_audit_slot = slot
        [[group]] = self.model_runner.attn_groups
        builder = group.get_metadata_builder(0)
        old = builder.build
        pages = []
        self._p800_page_trace = builder, old, pages

        def watch(*args, **kwargs):
            meta = old(*args, **kwargs)
            if meta.num_prefill_tokens == 8192 or len(pages) == 4:
                # The single active sequence needs one more page for its 127
                # decode steps. All of those steps fit in the same page.
                count = (int(meta.max_kv_len) + 127) // 128
                pages.append(meta.block_tables[0, :count].cpu().tolist())
            return meta

        builder.build = watch
        return self.set_p800_logit_audit(mode)

    def finish_route_layout_audit(self):
        import hashlib
        import json

        builder, old, pages = self._p800_page_trace
        builder.build = old
        self._p800_page_trace = None
        slot = self._p800_audit_slot
        assert [len(p) for p in pages] == [64, 128, 192, 256, 257]
        order = pages[-1]
        assert len(set(order)) == 257 and all(p == order[:len(p)] for p in pages)
        key = hashlib.sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest()
        record = self._p800_logit_mode == "record"
        report = self.finish_p800_logit_audit()
        if record:
            self._p800_layout_refs[slot] = (key, self._p800_logit_reference)
        else:
            assert self._p800_layout_refs[slot][0] == key, (slot, key, "allocator period changed")
            if slot == 3:
                self._p800_layout_refs.clear()
                self._p800_logit_reference = None
        return dict(slot=slot, pages=len(order), page_order_sha256=key, logits=report)

    def set_p800_logit_audit(self, mode):
        assert mode in ("record", "compare_stock", "compare_fast", "disabled")
        self._p800_logit_mode = mode
        self._p800_logit_rows = None if mode == "disabled" else []
        return self.rank

    def set_p800_prefill_projection(self, mode, trace=False):
        from backends.kunlun_p800 import prefill_projection_runtime

        prefill_projection_runtime.configure(mode, trace)
        return self.rank

    def set_p800_paired_gate(self, mode):
        from backends.kunlun_p800 import paired_gate_runtime

        paired_gate_runtime.configure(mode)
        return self.rank

    def read_p800_paired_gate(self):
        from backends.kunlun_p800 import paired_gate_runtime

        return paired_gate_runtime.stats()

    def read_p800_prefill_projection(self):
        from backends.kunlun_p800 import prefill_projection_runtime

        return prefill_projection_runtime.stats()

    def read_p800_live_decode_capture(self):
        from quant_attention import kunlun_decode,decode_active,decode_qk_reuse
        from backends.kunlun_p800 import raw_decode
        from pv_features import DECODE_LIVE

        return dict(mode=DECODE_LIVE,plan=list(decode_active.plan(DECODE_LIVE)),
                    plans=kunlun_decode._ACTIVE_PLANS_CAPTURED,
                    counts=kunlun_decode._NATIVE_PAGE_COUNT_CAPTURE_CALLS,
                    bridge=raw_decode._LIVE_BRIDGE_CAPTURE_CALLS,
                    calls=kunlun_decode._ACTIVE_CAPTURE_CALLS,
                    pairs=decode_qk_reuse._PAIR_PAGE_QK_CAPTURE_CALLS)

    def read_p800_qk_pipeline_capture(self):
        from quant_attention import decode_qk_reuse

        return {"fp16": decode_qk_reuse._FP16_QK_CAPTURE_CALLS,
                "staged": decode_qk_reuse._FP16_QK_STAGED_CAPTURE_CALLS}

    def finish_p800_logit_audit(self):
        import torch

        rows = self._p800_logit_rows
        assert len(rows) == 128
        current = torch.cat(rows).cpu().float()
        self._p800_logit_rows = []
        mode = self._p800_logit_mode
        if mode == "record":
            import hashlib

            self._p800_logit_reference = current
            digest = hashlib.sha256(current.contiguous().numpy().tobytes()).hexdigest()
            return {"rows": len(rows), "full_logits_sha256": digest}
        reference = self._p800_logit_reference
        assert reference.shape == current.shape
        rel_l2 = (current - reference).norm(dim=1) / reference.norm(dim=1)
        argmax_equal = (current.argmax(dim=1) == reference.argmax(dim=1))
        bit_equal = (current == reference).all(dim=1)
        return {
            "rows": len(rows),
            "max_relative_l2": rel_l2.max().item(),
            "different_argmax_rows": [int(i) for i in (~argmax_equal).nonzero().flatten()],
            "different_logit_rows": int((~bit_equal).sum()),
        }

    def set_p800_natural_sampling(self, enabled):
        self._p800_natural_sampling = bool(enabled)
        return self.rank

    def configure_p800_long_stripes(self, mode):
        from late_mixed_stripes import configure_long_stripes

        return configure_long_stripes(self,mode)

    def set_p800_sorted_route_mode(self, mode):
        from backends.kunlun_p800 import packed_moe

        assert mode in ("stock", "sorted", "verify")
        packed_moe.PREFILL_SORTED_ROUTE_MODE = mode
        packed_moe.PREFILL_SORTED_ROUTE_CALLS = 0
        return self.rank

    def set_p800_prefill_route_sort(self, mode):
        from backends.kunlun_p800.portable_runtime import set_prefill_route_sort_mode

        set_prefill_route_sort_mode(mode)
        return self.rank

    def set_p800_resident_k_mode(self, mode):
        from backends.kunlun_p800.portable_runtime import set_prefill_resident_k_mode

        set_prefill_resident_k_mode(mode)
        return self.rank

    def read_p800_prefill_route_sort(self):
        from backends.kunlun_p800.portable_runtime import read_prefill_route_sort_calls

        return read_prefill_route_sort_calls()

    def read_p800_sorted_route_calls(self):
        from backends.kunlun_p800 import packed_moe

        return packed_moe.PREFILL_SORTED_ROUTE_CALLS

    def set_p800_prefill_moe_schedule(self, route, combine):
        import os

        from backends.kunlun_p800 import packed_moe, raw_prefill

        os.environ["FLAGOS_P800_PREFILL_NATIVE_ROUTE_PLAN"] = str(int(route))
        os.environ["FLAGOS_P800_PREFILL_OPTIMIZED_COMBINE"] = str(int(combine))
        packed_moe.PREFILL_NATIVE_ROUTE_CALLS = 0
        raw_prefill.PREFILL_OPTIMIZED_COMBINE_CALLS = 0
        return 0

    def get_p800_prefill_moe_schedule(self):
        from backends.kunlun_p800 import packed_moe, raw_prefill

        return packed_moe.PREFILL_NATIVE_ROUTE_CALLS, raw_prefill.PREFILL_OPTIMIZED_COMBINE_CALLS

    def set_p800_prefill_tuned_expert_gemm(self, enabled):
        import os

        from backends.kunlun_p800 import packed_moe

        os.environ["FLAGOS_P800_PREFILL_TUNED_EXPERT_GEMM"] = str(int(enabled))
        packed_moe.PREFILL_TUNED_EXPERT_GEMM_CALLS[:] = [0, 0]
        return 0

    def read_p800_prefill_tuned_expert_gemm(self):
        from backends.kunlun_p800 import packed_moe

        return tuple(packed_moe.PREFILL_TUNED_EXPERT_GEMM_CALLS)

    def set_p800_scale_range_guard(self, mode):
        from backends.kunlun_p800 import portable_runtime

        assert mode in (0, 1, 2)
        portable_runtime._PREFILL_SCALE_GUARD_MODE = mode
        return 0

    def set_p800_prefill_mixed_expert_m(self, enabled):
        import os

        from backends.kunlun_p800 import packed_moe

        os.environ["FLAGOS_P800_PREFILL_MIXED_EXPERT_M"] = str(int(enabled))
        packed_moe.PREFILL_MIXED_EXPERT_M_CALLS = 0
        packed_moe.PREFILL_MIXED_EXPERT_M_TAILS = 0
        return 0

    def read_p800_prefill_mixed_expert_m(self):
        from backends.kunlun_p800 import packed_moe

        return packed_moe.PREFILL_MIXED_EXPERT_M_CALLS, packed_moe.PREFILL_MIXED_EXPERT_M_TAILS

    def set_p800_prefill_repair_meta(self, enabled):
        import os

        import compact_live

        os.environ["FLAGOS_P800_PREFILL_REPAIR_PACK_META"] = str(int(enabled))
        compact_live.REPAIR_PACK_META_CALLS = 0
        return 0

    def read_p800_prefill_repair_meta(self):
        import compact_live

        return compact_live.REPAIR_PACK_META_CALLS

    def set_p800_prefill_repair_copy_block(self, block):
        import compact_live

        assert block in (4096, 8192)
        compact_live.REPAIR_COPY_BLOCK = block
        compact_live.REPAIR_COPY_CALLS.clear()
        compact_live.REPAIR_COPY_WINDOWS.clear()
        return 0

    def read_p800_prefill_repair_copy_block(self):
        import compact_live

        return (compact_live.REPAIR_COPY_BLOCK, dict(compact_live.REPAIR_COPY_CALLS),
                dict(compact_live.REPAIR_COPY_WINDOWS))

    def set_p800_prefill_fast_repair_plan(self, enabled):
        import os

        import compact_live

        os.environ["FLAGOS_P800_PREFILL_REPAIR_FAST_PLAN"] = str(int(enabled))
        compact_live.REPAIR_FAST_PLAN_CALLS = 0
        return 0

    def read_p800_prefill_fast_repair_plan(self):
        import compact_live

        return compact_live.REPAIR_FAST_PLAN_CALLS

    def set_p800_prefill_long_exp_preset(self, enabled):
        import compact_full

        compact_full.LONG_EXP_PRESET = bool(enabled)
        compact_full.LONG_EXP_PRESET_LAUNCHES.clear()
        return 0

    def read_p800_prefill_long_exp_preset(self):
        from compact_full import LONG_EXP_PRESET_LAUNCHES

        return dict(LONG_EXP_PRESET_LAUNCHES)

    def set_p800_prefill_long_tail_cost_order(self, enabled):
        import compact_full

        compact_full.LONG_TAIL_COST_ORDER = bool(enabled)
        compact_full.LONG_TAIL_COST_LAUNCHES = 0
        return 0

    def read_p800_prefill_long_tail_cost_order(self):
        from compact_full import LONG_TAIL_COST_LAUNCHES

        return LONG_TAIL_COST_LAUNCHES

    def read_p800_native_decode_qkv_capture(self):
        from backends.kunlun_p800.quantize_decode_qkv_native import CAPTURE_CALLS

        return dict(self._captured_qkv_writes, native=CAPTURE_CALLS)

    def set_p800_prefill_swiglu(self, enabled):
        import os
        import p800_sdnn_swiglu

        os.environ["FLAGOS_P800_PREFILL_SWIGLU_SDNN"]=str(int(enabled))
        p800_sdnn_swiglu.count=0
        return 0

    def get_p800_prefill_swiglu_dispatch(self):
        import p800_sdnn_swiglu

        return p800_sdnn_swiglu.count

    def reset_p800_prefill_boundary_norm(self):
        from backends.kunlun_p800.prefill_rmsnorm_stages import PREFILL_NORM_STAGE_CALLS

        PREFILL_NORM_STAGE_CALLS.clear()
        return 0

    def read_p800_prefill_boundary_norm(self):
        from backends.kunlun_p800.prefill_rmsnorm_stages import PREFILL_NORM_STAGE_CALLS

        return dict(PREFILL_NORM_STAGE_CALLS)

    def read_p800_direct_decode_tile_capture(self):
        return self._direct_decode_tile_capture

    def read_p800_decode_rmsnorm_capture(self):
        return self._decode_rmsnorm_capture

    def read_p800_decode_rmsnorm_split_capture(self):
        return self._decode_rmsnorm_split_capture

    def reset_p800_decode_rmsnorm_fixture_marks(self):
        import torch

        self._decode_rmsnorm_fixture_marks.zero_()
        torch.cuda.synchronize()
        return 0

    def validate_p800_decode_rmsnorm_fixtures(self):
        import torch
        from check_decode_rmsnorm import l2, reference

        torch.cuda.synchronize()
        marks = self._decode_rmsnorm_fixture_marks.cpu()
        inputs, results = [], []
        for slot, eps, tensors in self._decode_rmsnorm_fixtures:
            if not marks[slot - 1]:
                continue
            x, r, gamma, y, residual, codes, scale = tuple(
                t.cpu() if t is not None else None for t in tensors
            )
            if not torch.isfinite(x).all() or not x.count_nonzero():
                continue
            want_y, want_residual, want_codes, want_scale = reference(x, r, gamma, eps)
            errors = {
                "normalized": l2(y, want_y),
                "restored": l2(codes.float() * scale[:, None], want_codes.float() * want_scale[:, None]),
            }
            if r is not None:
                errors["residual"] = l2(residual, want_residual)
                assert errors["residual"] == 0.0, (slot, errors)
            assert all(e < .01 for e in errors.values()), (slot, errors)
            inputs.append((slot, eps, x, r, gamma, y, residual, codes, scale))
            results.append(dict(slot=slot, l2=errors, residual=r is not None, shape=list(x.shape)))
        assert len(results) >= 4 and any(e["residual"] for e in results), results
        torch.save(inputs, "/probe/results/decode-rmsnorm-live-fixtures.pt")
        return results

    def read_decode_optimization_audit(self):
        from backends.kunlun_p800 import raw_decode
        from quant_attention import kunlun_decode, decode_qk_reuse

        return {
            "native_page_counts": kunlun_decode._NATIVE_PAGE_COUNT_CALLS,
            "pair_vector": raw_decode._PAIR_VECTOR_CALLS,
            "capture_pair_vector": raw_decode._PAIR_VECTOR_CAPTURE_CALLS,
            "capture_native_page_counts": kunlun_decode._NATIVE_PAGE_COUNT_CAPTURE_CALLS,
            "capture_fp16_qk": decode_qk_reuse._FP16_QK_CAPTURE_CALLS,
            "capture_pv_single":kunlun_decode._PV_SINGLE_CAPTURE_CALLS,
            "capture_pv_merge":kunlun_decode._PV_MERGE_CAPTURE_CALLS,
            "capture_fp16_consumer": raw_decode._FP16_BRIDGE_CAPTURE_CALLS,
            "capture_shared_page_stats": raw_decode._SHARED_PAGE_STATS_CAPTURE_CALLS,
            "capture_fp16_bridge_variants": dict(raw_decode._FP16_BRIDGE_VARIANT_CAPTURE_CALLS),
        }

    def set_p800_peak_calibration(self, shape_counts, mass=1.):
        import cohort_plan_position64 as calibration
        calibration.PEAK_ONLY_SAMPLE_BY_CONTEXT=dict(shape_counts)
        calibration.PEAK_MASS_MULTIPLIER=mass
        return 0

    def set_p800_packed_guard(self, contexts, vector=False):
        import compact_full
        compact_full.PACKED_GUARD_CONTEXTS = tuple(contexts)
        compact_full.USE_VECTOR_GUARD = bool(vector)
        return 0

    def set_p800_strided_repair(self, contexts):
        import compact_live
        compact_live.STRIDED_REPAIR_CONTEXTS = tuple(contexts)
        return 0

    def set_p800_prefill_event_q(self, persistent, vector_q, early_kv=()):
        import compact_full
        from backends.kunlun_p800 import portable_runtime

        compact_full.PERSISTENT_EVENT_CONTEXTS = tuple(persistent)
        compact_full.EARLY_KV_CONTEXTS = tuple(early_kv)
        portable_runtime._PREFILL_VECTOR_QPACK_CONTEXTS = tuple(vector_q)
        return 0

    def read_p800_prefill_calibration_pipeline(self):
        from cohort_plan_position64 import PIPELINED_CALIBRATION_CALLS

        return dict(PIPELINED_CALIBRATION_CALLS)

    def reset_p800_prefill_event_audit(self):
        from cohort_plan_position64 import PIPELINED_CALIBRATION_CALLS

        PIPELINED_CALIBRATION_CALLS.clear()
        from compact_full import EARLY_KV_LAUNCHES, PERSISTENT_EVENT_LAUNCHES
        PERSISTENT_EVENT_LAUNCHES.clear()
        EARLY_KV_LAUNCHES.clear()
        return 0

    def read_p800_prefill_event_audit(self):
        from compact_full import PERSISTENT_EVENT_LAUNCHES
        return dict(PERSISTENT_EVENT_LAUNCHES)

    def read_p800_early_kv_audit(self):
        from compact_full import EARLY_KV_LAUNCHES
        return dict(EARLY_KV_LAUNCHES)

    def check_p800_prefill_page_reuse(self):
        from backends.kunlun_p800 import portable_runtime
        from check_prefill_page_ids import run

        enabled = portable_runtime._PREFILL_REUSE_PAGE_IDS
        try:
            return run()
        finally:
            portable_runtime._PREFILL_REUSE_PAGE_IDS = enabled

    def set_p800_prefill_page_reuse(self, enabled):
        from backends.kunlun_p800 import portable_runtime

        portable_runtime._PREFILL_REUSE_PAGE_IDS = enabled
        return 0

    def set_p800_pv_io(self, paged_contexts, normalize_contexts):
        import compact_full
        from backends.kunlun_p800 import portable_runtime

        compact_full.PV_NORMALIZE_CONTEXTS = tuple(normalize_contexts)
        portable_runtime._PREFILL_DIRECT_PAGED_V_CONTEXTS = tuple(paged_contexts)
        return 0

    def reset_p800_pv_io_audit(self):
        from compact_full import PV_NORMALIZE_LAUNCHES
        PV_NORMALIZE_LAUNCHES.clear()
        return 0

    def read_p800_pv_io_audit(self):
        from compact_full import PV_NORMALIZE_LAUNCHES
        return dict(PV_NORMALIZE_LAUNCHES)

    def set_p800_paired_v_staging(self, contexts):
        import compact_full
        compact_full.PAIRED_V_CONTEXTS = tuple(contexts)
        return 0

    def reset_p800_paired_v_audit(self):
        from compact_full import PAIRED_V_LAUNCHES
        PAIRED_V_LAUNCHES.clear()
        return 0

    def read_p800_paired_v_audit(self):
        from compact_full import PAIRED_V_LAUNCHES
        return dict(PAIRED_V_LAUNCHES)

    def set_p800_direct_query(self, contexts):
        import cohort_plan_position64 as calibration
        calibration.DIRECT_QUERY_CONTEXTS = tuple(contexts)
        return 0

    def reset_p800_direct_query_audit(self):
        from cohort_plan_position64 import DIRECT_QUERY_LAUNCHES
        DIRECT_QUERY_LAUNCHES.clear()
        return 0

    def read_p800_direct_query_audit(self):
        from cohort_plan_position64 import DIRECT_QUERY_LAUNCHES
        return dict(DIRECT_QUERY_LAUNCHES)

    def set_p800_query_layout(self, contexts):
        import compact_live
        from backends.kunlun_p800 import portable_runtime
        portable_runtime._PREFILL_TOKEN_Q_CONTEXTS = tuple(contexts)
        # The long kernel reads token-major queries directly. The bank-anchor
        # writeback is the 8K and 16K variant only.
        compact_live.BANK_ANCHOR_CONTEXTS = tuple(x for x in contexts if x in (8192, 16384))
        return 0

    def set_p800_v_gain_contexts(self, contexts):
        from backends.kunlun_p800 import portable_runtime
        portable_runtime._PREFILL_V_GAIN_CONTEXTS = tuple(contexts)
        return 0

    def set_p800_resident_workspace(self, contexts):
        import compact_full
        compact_full.RESIDENT_WORKSPACE_CONTEXTS = tuple(contexts)
        return 0

    def read_p800_resident_workspace(self):
        from compact_full import _cached_resident_workspace, WORKSPACE_ALLOCATIONS
        return dict(_cached_resident_workspace.cache_info()._asdict(),
                    allocations=WORKSPACE_ALLOCATIONS.copy())

    def set_p800_relative_mask(self, contexts):
        import compact_live
        compact_live.RELATIVE_MASK_CONTEXTS = tuple(contexts)
        return 0

    def set_p800_overlap_writeback(self, contexts):
        import compact_live
        compact_live.OVERLAP_WRITEBACK_CONTEXTS = tuple(contexts)
        return 0

    def set_p800_grouped_guard(self, contiguous_guard, grouped_range):
        import compact_full
        from backends.kunlun_p800 import portable_runtime
        compact_full.USE_CONTIGUOUS_GUARD = bool(contiguous_guard)
        portable_runtime._PREFILL_GROUPED_RANGE = bool(grouped_range)
        return 0

    def set_p800_vector_buckets(self, enabled):
        import cohort_plan_position64
        cohort_plan_position64.USE_VECTOR_BUCKETS = bool(enabled)
        return 0

    def set_p800_sample_policy(self, short_keys, history_keys, compensate, history_extra):
        import compact_full
        import cohort_plan_position64 as calibration
        if history_extra not in (0,2):
            raise ValueError("Invalid history shift")
        compact_full.SAMPLE_MASS_COMPENSATION = bool(compensate)
        compact_full.HISTORY_P_EXTRA = history_extra
        if short_keys not in (64, 128, 192) or history_keys not in (64, 128, 192):
            raise ValueError("Invalid calibration shape")
        calibration.PREFIX_SAMPLE_KEYS = short_keys
        calibration.HISTORY_SAMPLE_KEYS = history_keys
        return self.set_p800_short_policy(8,True)

    def set_p800_short_policy(self, exponent_shift, long_first):
        import compact_full
        if exponent_shift not in (4, 6, 8):
            raise ValueError("Expected an explicit 8K probability shift")
        compact_full.SHORT_P_SHIFT = exponent_shift
        compact_full.SHORT_LONG_FIRST = long_first
        return 0
