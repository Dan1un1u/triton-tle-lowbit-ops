"""Capture a single audited Qwen request in the xvLLM worker process."""

from p800_official_benchmark import AuditWorker
from backends.kunlun_p800.portable_runtime import PortableWorker


class PackedDecodeWorker(PortableWorker):
    def load_model(self, *args, **kwargs):
        import torch
        from quant_attention import cache, kunlun_decode
        from backends.kunlun_p800 import raw_decode

        from qwen3_int8 import kunlun_gemm

        self._shared_gate_capture = 0
        self._direct_decode_tile_capture = 0
        gemm = kunlun_gemm._rectangular_gemm

        class GateObserver:
            def __getitem__(observer, grid):
                original = gemm[grid]

                def launch(*args, **options):
                    if torch.cuda.is_current_stream_capturing():
                        self._shared_gate_capture += int(bool(options.get("SHARED_INPUT_TILE")))
                        self._direct_decode_tile_capture += int(bool(options.get("SHORT_TILE")))
                    return original(*args, **options)

                return launch

        kunlun_gemm._rectangular_gemm = GateObserver()

        layout_counts = self._decode_layout_counts = {
            "native_qk": 0, "expanded_qk": 0, "resident_scales": 0, "transpose_scales": 0, "batch4": 0,
        }
        qk_launch = kunlun_decode._physical_qk
        qk_batch = kunlun_decode.reuse_query_qk
        prepare = raw_decode.try_prepare_decode_pv

        class QKObserver:
            def __getitem__(self, grid):
                op = qk_launch[grid]

                def launch(*args, **kwargs):
                    if torch.cuda.is_current_stream_capturing():
                        arm = "native_qk" if args[-1] else "expanded_qk"
                        layout_counts[arm] += 1
                    return op(*args, **kwargs)
                return launch

        def watch_prepare(*args, **kwargs):
            result = prepare(*args, **kwargs)
            if result is not None and torch.cuda.is_current_stream_capturing():
                arm = "resident_scales" if kwargs.get("resident_scales") else "transpose_scales"
                layout_counts[arm] += 1
            return result

        def watch_batch4(*args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                layout_counts["native_qk"]+=1
                layout_counts["batch4"]+=1
            return qk_batch(*args, **kwargs)

        kunlun_decode._physical_qk = QKObserver()
        kunlun_decode.reuse_query_qk = watch_batch4
        raw_decode.try_prepare_decode_pv = watch_prepare

        original = cache._quantize_kunlun_decode
        launches = self._captured_qkv_writes = {"packed": 0, "stock": 0}

        class Observer:
            def __getitem__(self, grid):
                op = original[grid]

                def launch(*args, **options):
                    if torch.cuda.is_current_stream_capturing():
                        name = "packed" if options.get("PACK_BF16") else "stock"
                        launches[name] += 1
                    return op(*args, **options)

                return launch

        cache._quantize_kunlun_decode = Observer()
        self._decode_rmsnorm_capture = 0
        self._decode_rmsnorm_split_capture = 0
        self._decode_rmsnorm_fixtures = []
        self._observe_decode_rmsnorm(torch)

        from vllm_xpu.model_executor.layers.quantization.compressed_tensors_moe import (
            KunlunCompressedTensorsW8A8Int8MoEMethod,
        )

        self._p800_vendor_moe = (
            KunlunCompressedTensorsW8A8Int8MoEMethod,
            KunlunCompressedTensorsW8A8Int8MoEMethod.apply,
        )
        from startup_device_fences import fence, install

        result = super().load_model(*args, **kwargs)
        fence("after_model_weights")
        from decode_router_projection import install_router_projection

        install_router_projection(self)
        fence("after_router_projection")
        install(self.model_runner)
        return result

    def read_p800_router_projection(self):
        from decode_router_projection import validate_router

        return validate_router(self)

    def _observe_decode_rmsnorm(self, torch):
        import os
        from backends.kunlun_p800 import decode_rmsnorm

        save_fixtures = os.environ.get("P800_DECODE_NORM_FIXTURES") == "1"
        if save_fixtures:
            self._decode_rmsnorm_fixture_marks = torch.zeros(512, device="cuda", dtype=torch.int32)

        class Observer:
            def __init__(observer, kernel, split):
                observer.kernel = kernel
                observer.split = split

            def __getitem__(observer, grid):
                op = observer.kernel[grid]

                def launch(*args, **options):
                    captured = torch.cuda.is_current_stream_capturing()
                    result = op(*args, **options)
                    if captured:
                        self._decode_rmsnorm_capture += 1
                        self._decode_rmsnorm_split_capture += int(observer.split)
                        slot = self._decode_rmsnorm_capture
                        if save_fixtures and (slot - 1) % 96 in (0, 1, 94, 95):
                            copies = tuple(t.detach().clone() if t is not None else None for t in args[:7])
                            self._decode_rmsnorm_fixtures.append((slot, args[7], copies))
                            self._decode_rmsnorm_fixture_marks[slot - 1:slot].fill_(1)
                    return result

                return launch

        decode_rmsnorm._rmsnorm_decode_packed = Observer(decode_rmsnorm._rmsnorm_decode_packed, False)
        decode_rmsnorm._rmsnorm_decode_split = Observer(decode_rmsnorm._rmsnorm_decode_split, True)


class ProfileAuditWorker(AuditWorker):
    def set_p800_resident_gate(self,mode):
        from backends.kunlun_p800 import resident_gate_runtime

        resident_gate_runtime.configure(mode)
        return 0

    def read_p800_resident_gate(self):
        from backends.kunlun_p800 import resident_gate_runtime

        return resident_gate_runtime.stats()

    def set_p800_prefill_direct_output(self, mode):
        import compact_full

        assert mode in ("stock", "direct", "verify")
        compact_full.DIRECT_NORMALIZE_MODE = mode
        compact_full.DIRECT_NORMALIZE_CALLS.clear()
        compact_full.DIRECT_NORMALIZE_CHECKS.clear()
        return 0

    def read_p800_prefill_direct_output(self):
        import compact_full

        return dict(calls=compact_full.DIRECT_NORMALIZE_CALLS.copy(),
                    checked=compact_full.DIRECT_NORMALIZE_CHECKS.copy())

    def set_p800_prefill_norm_schedule(self, enabled):
        from backends.kunlun_p800 import raw_prefill

        raw_prefill.PREFILL_SCHEDULED_NORM = bool(enabled)
        raw_prefill.PREFILL_SCHEDULED_NORM_CALLS = 0
        return 0

    def set_p800_sram_norm_codes(self, enabled):
        from backends.kunlun_p800 import raw_prefill

        raw_prefill.PREFILL_SRAM_NORM_CODES = bool(enabled)
        raw_prefill.PREFILL_SRAM_NORM_CODE_CALLS = 0
        return 0

    def read_p800_sram_norm_codes(self):
        from backends.kunlun_p800 import raw_prefill

        return raw_prefill.PREFILL_SRAM_NORM_CODE_CALLS

    def set_p800_write_slot_reuse(self, enabled):
        from quant_attention import cache

        cache._KUNLUN_REUSE_COMPLETE_SLOT_CHECK = bool(enabled)
        cache._KUNLUN_COMPLETE_SLOT_CHECKS = 0
        cache._KUNLUN_COMPLETE_SLOT_HITS = 0
        return 0

    def set_p800_bounded_routes(self, mode):
        from backends.kunlun_p800 import packed_moe

        assert mode in ("stock", "candidate", "verify")
        packed_moe.PREFILL_BOUNDED_ROUTE_MODE = mode
        packed_moe.PREFILL_BOUNDED_ROUTE_CALLS = 0
        packed_moe.PREFILL_BOUNDED_ROUTE_CHECKS = 0
        return 0

    def read_p800_bounded_routes(self):
        from backends.kunlun_p800 import packed_moe

        return dict(calls=packed_moe.PREFILL_BOUNDED_ROUTE_CALLS,
                    checks=packed_moe.PREFILL_BOUNDED_ROUTE_CHECKS)

    def check_p800_bounded_routes(self):
        from check_prefill_bounded_routes import check_cases

        return check_cases()

    def read_p800_write_slot_reuse(self):
        from quant_attention import cache

        return dict(checks=cache._KUNLUN_COMPLETE_SLOT_CHECKS, hits=cache._KUNLUN_COMPLETE_SLOT_HITS)

    def check_p800_write_slot_reuse(self):
        from check_prefill_write_slots import run

        return run()

    def read_p800_prefill_norm_schedule(self):
        from backends.kunlun_p800 import raw_prefill

        return raw_prefill.PREFILL_SCHEDULED_NORM_CALLS

    def configure_p800_swiglu_row_pairs(self, enabled):
        import p800_sdnn_swiglu

        p800_sdnn_swiglu.pair_rows = bool(enabled)
        p800_sdnn_swiglu.pair_calls = 0
        return 0

    def read_p800_swiglu_row_pairs(self):
        import p800_sdnn_swiglu

        return p800_sdnn_swiglu.pair_calls

    def set_p800_visible_prefix(self, enabled):
        import cohort_plan_position64

        cohort_plan_position64.USE_VISIBLE_PREFIX = bool(enabled)
        return 0

    def set_p800_split_writeback(self, enabled):
        import compact_live

        compact_live.USE_SPLIT_WRITEBACK = bool(enabled)
        return 0

    def set_p800_dense_denominator(self, enabled):
        import compact_full

        compact_full.USE_DENSE_DENOMINATOR = bool(enabled)
        return 0

    def set_p800_attention_timing(self, enabled):
        from backends.kunlun_p800 import portable_runtime

        portable_runtime._PREFILL_ATTENTION_TIMING = [] if enabled else None
        return 0

    def read_p800_attention_timing(self):
        import torch
        from backends.kunlun_p800 import portable_runtime

        torch.cuda.synchronize()
        events = portable_runtime._PREFILL_ATTENTION_TIMING
        portable_runtime._PREFILL_ATTENTION_TIMING = None
        return [(context,start.elapsed_time(end),start.elapsed_time(written))
                for context,start,written,end in events]

    def set_p800_compact_contexts(self, contexts, capture=()):
        from backends.kunlun_p800 import portable_runtime

        contexts = frozenset(contexts)
        assert contexts <= {8192, 16384, 24576, 32768}, contexts
        portable_runtime._PREFILL_COMPACT_CONTEXTS = contexts
        portable_runtime._PREFILL_COMPACT_CAPTURE = frozenset(capture)
        portable_runtime._PREFILL_COMPACT_CAPTURE_INDEX = 0
        return 0

    def set_p800_prefill_p_shift(self, shift):
        import os

        assert 0 <= shift <= 4
        os.environ["FLAGOS_P800_PREFILL_P_SHIFT"] = str(shift)
        return 0

    def set_p800_dma_guard(self, enabled):
        import os

        os.environ["FLAGOS_P800_DMA_GUARD"] = "1" if enabled else "0"
        return 0

    def set_p800_short_cost_order(self, enabled):
        import os

        os.environ["FLAGOS_P800_SHORT_COST_ORDER"] = "1" if enabled else "0"
        return 0

    def set_p800_fused_causal(self, enabled):
        import os
        os.environ["FLAGOS_P800_HISTORY_PAIR_REUSE"] = "1"
        os.environ["FLAGOS_P800_HISTORY_SUBGROUP32"] = "1"
        import json
        from pathlib import Path
        config=json.loads(Path(__file__).with_name("causal-contexts.json").read_text())
        contexts=config["contexts"]
        os.environ["FLAGOS_P800_FUSED_CAUSAL"] = "1"
        os.environ["FLAGOS_P800_CAUSAL_CONTEXTS"] = ",".join(map(str,contexts))
        os.environ["FLAGOS_P800_PV_COST_ORDER"] = "1"
        os.environ["FLAGOS_P800_CAUSAL_TILE"] = "1" if enabled else "0"
        os.environ["FLAGOS_P800_PV_WAVE_WIDTH"] = str(config["wave_width"])
        return 0

    def set_merge_compare_arm(self, arm):
        from backends.kunlun_p800 import portable_runtime

        assert arm in ("control", "candidate"), arm
        portable_runtime._PREFILL_SKIP_WINDOW_GUARD = True
        portable_runtime._PREFILL_MERGE_ROWS = 0
        portable_runtime._PREFILL_FRINGE_CONTEXTS = frozenset((8192, 16384, 24576, 32768))
        portable_runtime._PREFILL_HISTORY_EARLY_VALUE = True
        portable_runtime._PREFILL_BATCHED_WINDOWS = True
        portable_runtime._PREFILL_NATIVE_HISTORY = True
        portable_runtime._PREFILL_CALIBRATED_ANCHOR = True
        portable_runtime._PREFILL_ANCHOR_BOUNDS = True
        portable_runtime._PREFILL_SPLIT_P_PACK = True
        portable_runtime._PREFILL_VECTOR_SCALE = True
        portable_runtime._PREFILL_COHORT = True
        portable_runtime._PREFILL_GROUPED_LAUNCH = True
        portable_runtime._PREFILL_KEY384 = "tile-bound"
        import os
        short=frozenset(int(x) for x in os.environ["P800_SHORT_CONTEXTS"].split(","))
        assert short and short <= {8192, 16384},short
        portable_runtime._PREFILL_SHORT_COHORT = short if arm == "candidate" else frozenset()
        return 0

    def p800_decode_layout_counts(self):
        return self._decode_layout_counts

    def p800_captured_qkv_writes(self):
        return self._captured_qkv_writes

    def set_p800_row_repair(self, enabled):
        import os
        from quant_attention import kunlun_repair

        if not hasattr(self, "_row_repair_original"):
            self._row_repair_original = kunlun_repair.repair_prefill_rows

            def track(*args):
                output = self._row_repair_original(*args)
                self._row_repair_counts.append(args[-1].size(0))
                return output

            kunlun_repair.repair_prefill_rows = track
        self._row_repair_counts = []
        os.environ["FLAGOS_P800_PREFILL_ROW_REPAIR"] = "1" if enabled else "0"
        return self.rank

    def p800_row_repair_counts(self):
        return self._row_repair_counts

    def set_p800_moe_combine(self, enabled):
        import os
        from backends.kunlun_p800 import raw_prefill

        if not hasattr(self, "_combine_routes_original"):
            self._combine_routes_original = raw_prefill.try_combine_expert_routes

            def track(*args):
                output = self._combine_routes_original(*args)
                self._combine_routes_hits += int(output is not None)
                return output

            raw_prefill.try_combine_expert_routes = track
        self._combine_routes_hits = 0
        os.environ["FLAGOS_P800_PREFILL_FUSED_MOE_COMBINE"] = "1" if enabled else "0"
        return 0

    def p800_moe_combine_launches(self):
        return self._combine_routes_hits

    def set_p800_head_norm(self, enabled):
        import os
        from backends.kunlun_p800 import portable_runtime

        if not hasattr(self, "_head_norm_original"):
            self._head_norm_original = portable_runtime.try_prefill_head_rmsnorm

            def track_head_norm(*args, **kwargs):
                output = self._head_norm_original(*args, **kwargs)
                self._head_norm_hits += int(output is not None)
                return output

            portable_runtime.try_prefill_head_rmsnorm = track_head_norm
        os.environ["FLAGOS_P800_PREFILL_VECTOR_HEAD_NORM"] = "1" if enabled else "0"
        self._head_norm_hits = 0
        return self.rank

    def p800_head_norm_launches(self):
        return self._head_norm_hits

    def set_p800_query_fold(self, enabled):
        import os
        from quant_attention import kunlun_inplace

        if not hasattr(self, "_p800_original_prefill"):
            self._p800_original_prefill = kunlun_inplace.inplace_paged_prefill

            def observe(q, k, v, ids, out, scale, *, query_fp16=None):
                result = self._p800_original_prefill(q, k, v, ids, out, scale, query_fp16=query_fp16)
                stats = self._p800_query_fold
                stats["calls"] += 1
                stats["prepared"] += int(query_fp16 is not None)
                if not result:
                    stats["fallback"].append((stats["calls"], ids.numel() * 128))
                return result

            kunlun_inplace.inplace_paged_prefill = observe
        os.environ["FLAGOS_P800_FUSED_PREFILL_QUERY"] = "1" if enabled else "0"
        self._p800_query_fold = {"calls": 0, "prepared": 0, "fallback": []}
        return self.rank

    def p800_query_fold_launches(self):
        return self._p800_query_fold

    def set_raw_prefill_mode(self, mode):
        from backends.kunlun_p800 import packed_moe, portable_runtime, raw_prefill

        assert mode in ("shared", "swiglu", "both")
        assert raw_prefill.raw_prefill_available()
        if not hasattr(self, "_raw_prefill_switched"):
            base_swiglu = packed_moe.try_swiglu_int8
            base_rmsnorm = portable_runtime.try_rmsnorm_int8

            def try_swiglu(value, *, allow_sdnn_half_tile=False):
                self._raw_prefill_counts["swiglu_calls"] += 1
                if self._raw_prefill_mode in ("swiglu", "both"):
                    result = base_swiglu(value, allow_sdnn_half_tile=allow_sdnn_half_tile)
                    self._raw_prefill_counts["swiglu_raw"] += int(result is not None)
                    return result
                return None

            def try_rmsnorm(value,residual,weight,eps):
                self._raw_prefill_counts["rmsnorm_calls"] += 1
                if self._raw_prefill_mode == "both":
                    result = base_rmsnorm(value,residual,weight,eps)
                    self._raw_prefill_counts["rmsnorm_raw"] += int(result is not None)
                    return result
                return None

            packed_moe.try_swiglu_int8 = try_swiglu
            portable_runtime.try_rmsnorm_int8 = try_rmsnorm
            self._raw_prefill_switched = True
        self._raw_prefill_mode = mode
        self._raw_prefill_counts = dict(swiglu_calls=0,swiglu_raw=0,rmsnorm_calls=0,rmsnorm_raw=0)
        return self.rank

    def raw_prefill_launches(self):
        return self._raw_prefill_counts

    def set_p800_joined_prefill(self, enabled):
        from quant_attention import kunlun_inplace
        from p800_joined_prefill_probe import candidate
        if not hasattr(self, "_p800_attention_original"):
            self._p800_attention_original = kunlun_inplace.inplace_paged_prefill

            def route(query,key,value,ids,out,scale):
                mode = "joined" if self._p800_prefill_joined and ids.numel() > 64 else "previous"
                if mode=="joined":
                    result = candidate(query,key,value,ids,out,scale,"packed")
                else:
                    result = self._p800_attention_original(query,key,value,ids,out,scale)
                self._p800_joined_calls[mode] += 1
                if not result:
                    ordinal = self._p800_joined_calls["joined"] + self._p800_joined_calls["previous"]
                    self._p800_joined_calls["fallback"].append((ordinal, ids.numel() * 128))
                return result

            kunlun_inplace.inplace_paged_prefill = route
        self._p800_prefill_joined=enabled
        self._p800_joined_calls={"joined":0,"previous":0,"fallback":[]}
        return self.rank

    def p800_joined_launches(self):
        return self._p800_joined_calls

    def set_p800_page_pack(self, enabled):
        import quant_attention.cache as mod
        if not hasattr(self, "_p800_saved_page_guard"):
            self._p800_saved_page_guard = mod._complete_kunlun_page_slots
            kernel = mod._quantize_kunlun_complete_pages
            worker = self

            class CountPageWrite:
                def __getitem__(self, grid):
                    launch = kernel[grid]
                    def record(*args, **kwargs):
                        result = launch(*args, **kwargs)
                        worker._p800_fast_page_launches += 1
                        return result
                    return record

            mod._quantize_kunlun_complete_pages = CountPageWrite()
        self._p800_fast_page_launches = 0
        mod._complete_kunlun_page_slots = self._p800_saved_page_guard if enabled else lambda *args: False
        return self.rank

    def p800_page_write_launches(self):
        return self._p800_fast_page_launches

    def install_native_audit(self, tokens):
        import torch

        audit = super().install_native_audit(tokens)
        runner = self.model_runner
        original_execute = runner.execute_model
        self._flagos_profile = None
        self._flagos_phase = None
        self._flagos_trace_filename = None
        self._flagos_steps = 0

        def begin_capture(segment, phase):
            self._stop_phase_profile()
            torch.cuda.synchronize()
            self._flagos_phase = segment
            self._flagos_profile = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            )
            self._flagos_profile.start()
            with torch.profiler.record_function(f"FLAGOS_P800_{phase}_BEGIN"):
                pass

        windows = {(chunk, 20): f"PREFILL-{chunk}-MIDDLE" for chunk in range(1, 5)}
        endings = {(chunk, 24) for chunk in range(1, 5)}
        self._profile_chunk = None

        def end_capture():
            self._stop_phase_profile()
            self._flagos_phase = None

        def execute(scheduler_output, *args, **kwargs):
            count = scheduler_output.total_num_scheduled_tokens
            if self._flagos_trace_filename is not None and count:
                if count > 1:
                    end_capture()
                    self._profile_chunk = self._flagos_steps + 1
                    segment = windows.get((self._profile_chunk, 0))
                    if segment:
                        begin_capture(segment, "PREFILL")
                elif self._flagos_steps == 4:
                    self._profile_chunk = None
                    begin_capture("DECODE-MINI1", "DECODE")
                elif self._flagos_steps == 8:
                    end_capture()
            self._flagos_steps += int(bool(count))
            return original_execute(scheduler_output, *args, **kwargs)

        from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer

        layers = [module for module in runner.model.modules() if isinstance(module, Qwen3MoeDecoderLayer)]
        if len(layers) != 48:
            raise RuntimeError(f"Expected 48 Transformer layers, found {len(layers)}")

        def layer_boundary(index):
            def hook(module, args):
                if self._flagos_trace_filename is None:
                    return
                location = (self._profile_chunk, index)
                segment = windows.get(location)
                if segment is not None:
                    begin_capture(segment, "PREFILL")
                elif location in endings:
                    end_capture()
            return hook

        for index in sorted({index for _, index in (*windows, *endings) if 0 < index < len(layers)}):
            layers[index].register_forward_pre_hook(layer_boundary(index))

        runner.execute_model = execute
        if getattr(self, "_flagos_portable_worker", False):
            from backends.kunlun_p800 import portable_runtime

            audit["portable_decode_capture"] = portable_runtime.capture_dispatch()
            audit["shared_gate_capture"] = self._shared_gate_capture
            assert self._shared_gate_capture == audit["portable_decode_capture"]["gate_up"] >= 48
            self._portable_runtime = portable_runtime

            from quant_attention import kunlun_inplace

            original_visible = kunlun_inplace._visible

            class BalancedVisibleObserver:
                def __getitem__(observer, grid):
                    launch = original_visible[grid]

                    def invoke(*args, **options):
                        if self._p800_active and options.get("causal_prefix", -1) >= 0:
                            total = args[5]
                            count = self._balanced_visible.get(total, 0)
                            self._balanced_visible[total] = count + 1
                        return launch(*args, **options)

                    return invoke

            kunlun_inplace._visible = BalancedVisibleObserver()

            prefiller = kunlun_inplace.inplace_paged_prefill

            def audit_prefiller(query, key, value, page_ids, out, scale, **kwargs):
                result = prefiller(query, key, value, page_ids, out, scale, **kwargs)
                if not result:
                    self._p800_attention_fallbacks.append(page_ids.numel() * 128)
                if portable_runtime._audit_prefill:
                    context = page_ids.numel() * key.codes.size(1)
                    outcome = "accepted" if result else "fallback"
                    portable_runtime._prefill[f"shared_attention_{context}_{outcome}"] += 1
                return result

            kunlun_inplace.inplace_paged_prefill = audit_prefiller

            from backends.kunlun_p800 import raw_prefill
            from quant_attention import cache
            from quant_attention.tensors import quantize_rows
            import torch

            write_pages = raw_prefill.try_prefill_complete_kv_pack

            def track_packed_pages(*args):
                packed = write_pages(*args)
                if packed and portable_runtime._audit_prefill:
                    portable_runtime._prefill["prefill_kv_word_pack"] += 1
                return packed

            raw_prefill.try_prefill_complete_kv_pack = track_packed_pages

            original_quant_stage = cache._quantize_kunlun_prefill_query
            original_qkv = portable_runtime.quantize_qkv_to_paged
            self._flagos_query_refs = []

            class AuditedQueryLaunch:
                def __getitem__(self, grid):
                    launch = original_quant_stage[grid]

                    def invoke(*args, **kwargs):
                        if portable_runtime._audit_prefill:
                            portable_runtime._prefill["query_reciprocal"] += 1
                        return launch(*args, **kwargs)

                    return invoke

            def with_query_reference(query, *args, **kwargs):
                result = original_qkv(query, *args, **kwargs)
                occurrence = (portable_runtime._prefill.get("prefill_query_word_pack", 0)
                              or portable_runtime._prefill.get("query_reciprocal", 0))
                if portable_runtime._audit_prefill and query.size(0) == 8192 and occurrence:
                    layer = (occurrence - 1) % 48
                    if layer in (0, 47):
                        ix = torch.tensor([0, 127, 4095, 8191], device=query.device)
                        x = query.index_select(0, ix).cpu()
                        ref = quantize_rows(x)
                        codes = result.codes.index_select(0, ix).cpu()
                        scales = result.scales.index_select(0, ix).cpu()
                        expected = ref.codes.float() * ref.scales[..., None]
                        actual = codes.float() * scales[..., None]
                        rel = float((actual - expected).norm() / expected.norm().clamp_min(1e-20))
                        if not 0 <= rel < .01:
                            raise RuntimeError(f"Live Prefill Q quantization relative L2 = {rel}")
                        record = {"chunk": (occurrence - 1) // 48 + 1,
                                  "layer": layer, "relative_l2": rel}
                        if portable_runtime._prefill.get("prefill_kv_word_pack", 0):
                            key, value, slots, k_cache, v_cache = args[:5]
                            positions = slots.index_select(0, ix).long()
                            for name, source, pages in (("k", key, k_cache), ("v", value, v_cache)):
                                baseline = quantize_rows(source.index_select(0, ix).cpu())
                                indices = (positions // 128, positions % 128)
                                recovered = pages.codes[indices].cpu().float() * pages.scales[indices].cpu()[..., None]
                                expected = baseline.codes.float() * baseline.scales[..., None]
                                error = float((recovered - expected).norm() / expected.norm().clamp_min(1e-20))
                                if not 0 <= error < .01:
                                    raise RuntimeError(f"Live Prefill {name} page relative L2 = {error}")
                                record[f"{name}_page_l2"] = error
                        self._flagos_query_refs.append(record)
                return result

            cache._quantize_kunlun_prefill_query = AuditedQueryLaunch()
            portable_runtime.quantize_qkv_to_paged = with_query_reference
            self._flagos_restore_query = lambda: (
                setattr(cache, "_quantize_kunlun_prefill_query", original_quant_stage),
                setattr(portable_runtime, "quantize_qkv_to_paged", original_qkv),
            )
        return audit

    def begin_native_request(self):
        from quant_attention import kunlun_inplace
        self._balanced_visible = {}
        self._flagos_steps = 0
        self._p800_packed_attention = 0
        self._p800_attention_fallbacks = []
        if not hasattr(self, "_p800_packed_attention_probe"):
            original=kunlun_inplace._fold_pages
            def observe(rows, page_ids, dtype, packed=None):
                self._p800_packed_attention += int(packed is not None)
                return original(rows,page_ids,dtype,packed)
            self._p800_packed_attention_probe = observe
            kunlun_inplace._fold_pages=observe
        portable = getattr(self, "_portable_runtime", None)
        if portable is not None:
            portable.begin_request()
        return super().begin_native_request()

    def finish_native_request(self):
        audit = super().finish_native_request()
        audit["packed_attention_page_folds"] = self._p800_packed_attention
        audit["packed_attention_fallbacks"] = self._p800_attention_fallbacks
        audit["balanced_visible"] = self._balanced_visible
        portable = getattr(self, "_portable_runtime", None)
        if portable is not None:
            counts = portable.finish_request()
            if counts is not None:
                audit["portable_prefill_dispatch"] = counts

                if hasattr(self, "_flagos_query_refs"):
                    fused = counts.get("prefill_query_raw", 0)
                    if fused:
                        assert fused == 192 and not self._flagos_query_refs, counts
                    else:
                        direct = counts.get("prefill_query_word_pack", 0)
                        generic = counts.get("query_reciprocal", 0)
                        if (direct, generic) not in ((192, 0), (0, 192)) or len(self._flagos_query_refs) != 8:
                            raise RuntimeError(f"Q quantization coverage mismatch: {counts}, {self._flagos_query_refs}")
                        audit["query_quantization_references"] = self._flagos_query_refs
                    self._flagos_restore_query()
                    del self._flagos_query_refs
        return audit

    def start_native_profile(self, filename):
        self._flagos_phase = None
        self._flagos_trace_filename = filename
        return self.rank

    def _stop_phase_profile(self):
        if self._flagos_profile is None:
            return
        import torch

        torch.cuda.synchronize()
        with torch.profiler.record_function("FLAGOS_P800_REQUEST_END"):
            pass
        profiler = self._flagos_profile
        profiler.stop()
        base = self._flagos_trace_filename.removesuffix(".trace.json")
        profiler.export_chrome_trace(f"{base}.{self._flagos_phase.lower()}.trace.json")
        self._flagos_profile = None

    def stop_native_profile(self):
        self._stop_phase_profile()
        self._flagos_trace_filename = None
        self._flagos_phase = None
        return self.rank
