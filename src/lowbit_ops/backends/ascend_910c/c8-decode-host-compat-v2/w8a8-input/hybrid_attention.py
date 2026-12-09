"""Route verified 8K prefill chunks through the shared 32K-capacity mixed kernel."""
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import inspect
import json
import math
from os import environ
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from quant_attention import attention_ascend_carried as carried, cache, vllm_ascend
import resident_key
from c8_live_joint import dispatch_shared
from split_prefill_attention import SplitPrefillAttention
from native_first_prefill import NATIVE_FIRST, NATIVE_LAYER_CHECKS, check_native_prefix
import split_write
from linked_writer import LinkedWriter
from fallback_inputs import pack_fallback_inputs
from resident_value_kernels import pack_and_describe, pack_physical_value
from split_write import write as write_resident_kv
from resident_runtime import COUNT, POOL, SEQUENCE, ResidentRuntime
from runtime_overlay import MoeBenchmarkWorker
from verify_resident import (LinkedPrefix, NativeQueryQuantizer, ResidentPoolSource,
                             entry_with_width, selected)


Q_CAST_BINARY = "0d4ace2d16dd5f8ad91c91aba98465802940b89d81840d823131fba4a35f39f1"
PAGE = 128
KV_HEADS = 2
HEADS = 16
SCALE = 128 ** -0.5
TILE_STARTS = (0, 4096, 8128)
MODES = {"native", "guard52", "physical_v", "verify_physical_v",
         "profile_native", "profile_guard52", "profile_physical_v"}
PHYSICAL_BINARY = "64e007f7f6eee51cc9726e2909c75cde75ba500634dd7e6f99b2ca528587bbd4"
PADDED_ATTN = environ.get("FLAGOS_PADDED_ATTN") == "1"
PHYSICAL_KERNEL = Path("/physical/wide-bf16.o")
if PADDED_ATTN:
    PHYSICAL_BINARY = environ["FLAGOS_PADDED_ATTN_SHA256"]
    PHYSICAL_KERNEL = Path("/padded-attention/probability_nz.o")

ORIGINAL_BINARY = "561a272eeec009a25cb4e7c198f662a52db1768b99396ddff9f9c0b20c7980c3"
GUARD52_BINARY = "25d380088c62d4d945e6f92464f6dd772c60b54bfb198f3931c9b0753b69dca6"


@triton.jit
def pack_narrow_score_words(wide, narrow, slots):
    ordinal = tl.program_id(0)
    head = tl.program_id(1)
    page = tl.load(slots + ordinal * 128) // 128
    elem = tl.arange(0, 256)
    base = (page * 2 + head) * 256
    old = tl.load(wide + base + elem)
    shifted = (old.to(tl.float32, bitcast=True) * 0.5).to(tl.int32, bitcast=True) & -8192
    tl.store(narrow + base + elem, tl.where(elem % 2 == 1, 16384, shifted))


@triton.jit
def pack_with_score(codes, physical, slots, table, desc, v_scales, wide, narrow,
                    VP: tl.constexpr, VR: tl.constexpr, VH: tl.constexpr, POOL: tl.constexpr):
    pack_and_describe(codes, physical, slots, table, desc, v_scales, VP, VR, VH, POOL)
    pack_narrow_score_words(wide, narrow, slots)


@triton.jit
def pack_with_score_early(codes, physical, slots, wide, narrow,
                          VP: tl.constexpr, VR: tl.constexpr, VH: tl.constexpr):
    pack_physical_value(codes, physical, slots, VP, VR, VH, True)
    pack_narrow_score_words(wide, narrow, slots)


def independent_codes(source, fixed_scale=None):
    source = source.float()
    if fixed_scale is None:
        maximum = source.abs().amax(dim=-1)
        scale = torch.where(maximum > 0, maximum / torch.full_like(maximum, 127.0), 1.0)
    else:
        scale = fixed_scale.expand(source.shape[:-1])
    data = (source / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
    return data, scale


def torch_expected_tile(query, key_codes, key_scale, value_codes, value_scales, first, *, upper_log_mass=40.0, packed_pv=False, context=SEQUENCE, score_int8=False):
    # The rows of each head pair use the same full-tile fast-path predicate.
    max_key = ((context - COUNT + first + 64 + 255) // 256) * 256
    q_codes, q_scale = independent_codes(query)
    heads = torch.arange(HEADS) // (HEADS // KV_HEADS)
    keys = key_codes[:max_key, heads].permute(1, 0, 2).contiguous().float()
    values = value_codes[:max_key, heads].permute(1, 0, 2).contiguous().float()
    values = values.view(HEADS, -1, 256, PAGE)
    ks = key_scale[:max_key, heads].transpose(0, 1).contiguous()
    q = q_codes.transpose(0, 1).float().contiguous()
    qs = q_scale.transpose(0, 1)[:, :, None] * SCALE
    raw = q @ keys.transpose(1, 2)
    divisor = 128 if score_int8 else 64
    cut_scale = (ks / divisor).view(torch.int32).bitwise_and(-8192).view(torch.float32)
    score_codes = raw * cut_scale[:, None, :]
    if score_int8:
        score_codes = score_codes.round().clamp(-128, 127)
    scores = score_codes.half() * (qs * divisor).half()
    rows = torch.arange(first, first + 64) + context - COUNT
    visible = torch.arange(max_key) <= rows[:, None]
    weights = scores.float().masked_fill(~visible, -torch.inf).exp().reshape(HEADS, 64, -1, 256)
    left, right = weights.split(PAGE, dim=-1)
    mass = (left + right).sum(dim=-1).sum(dim=-1)
    usable = ((mass >= math.exp(-40.0)) & (mass <= math.exp(upper_log_mass)))
    flags = usable.reshape(HEADS // 2, 2, 2, 32).all(dim=-1).all(dim=1)
    scales = value_scales[heads]
    flags = flags & ((scales[::2] > 0.0) & (scales[::2] <= 2.0 ** 64))[:, None]
    fast = flags.all(dim=-1).repeat_interleave(2)
    pv = weights.bfloat16().float().transpose(1, 2).contiguous() @ values
    denominator = torch.where(mass > 0.0, mass, 1.0)
    numerator = pv.sum(1)
    if packed_pv:
        numerator = numerator.bfloat16().float()
    result = numerator * (scales[:, None] / denominator)[..., None]
    if not bool(fast.all()):
        logits = raw * (qs * ks[:, None, :])
        logits = logits.masked_fill(~visible, -torch.inf).reshape(HEADS, 64, -1, 256)
        anchors = logits.amax(dim=-1).cummax(dim=-1).values
        safe = torch.where(anchors.isfinite(), anchors, 0.0)
        weights = (logits - safe[..., None]).exp()
        rebased = (anchors - safe[..., -1:]).exp()
        denominator = (weights.sum(dim=-1) * rebased).sum(dim=-1)
        denominator = torch.where(denominator > 0, denominator, 1.0)
        pv = weights.half().float().transpose(1, 2).contiguous() @ values
        fallback = (pv * rebased.transpose(1, 2)[..., None]).sum(1)
        fallback = fallback * (scales[:, None] / denominator)[..., None]
        result = torch.where(fast[:, None, None], result, fallback)
    return result.transpose(0, 1).bfloat16(), int(fast.count_nonzero())


class KernelObservation:
    def __init__(self, original, name, observation):
        self.original = original
        self.name = name
        self.observation = observation

    def __getitem__(self, grid):
        launch = self.original[grid]

        def run(*args, **kwargs):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            compiled = launch(*args, **kwargs)
            end.record()
            self.observation["timing"][self.name] = (start, end)
            if self.name == "flags":
                self.observation["flags"] = args[1]
                self.observation["workers"] = args[2]
            return compiled

        return run


def resident_value_entry(module):
    original = module.npu_paired_paged_prefill
    source = inspect.getsource(original)
    anchor = "pack_rejected_bits[(workers, 2, 1)]("
    assert source.count(anchor) == 1
    source = source.replace(anchor, "pack_joined_fallback(v, table, value,")
    namespace = {}
    exec(compile(source, inspect.getfile(original), "exec"), module.__dict__, namespace)
    return namespace[original.__name__]


def summarize_observation(observation):
    flags = observation["flags"].cpu().view(-1, 2).bool()
    rejected = (~flags.all(dim=1)).nonzero().flatten()
    counts = rejected.div(128, rounding_mode="floor").bincount(minlength=8)
    return {
        "layer": observation["layer"], "rejected_tasks": rejected.numel(),
        "rejected_by_head_pair": counts.tolist(),
        "enabled_workers": int(observation["workers"].cpu().count_nonzero()),
        "kernel_event_us": {name: pair[0].elapsed_time(pair[1]) * 1000
                            for name, pair in observation["timing"].items()},
    }


class HybridRuntime(ResidentRuntime):
    def __init__(self, rank):
        super().__init__(rank)
        self.arm = "resident"
        self.score_int8 = False
        self.scale_config = json.loads(Path("/value-head-scales.json").read_bytes())[str(rank)]
        self.scales_by_layer = {}
        self.sidecars = {}
        self.physical_values = {}
        self.device_lengths = {}
        self.selected_contexts = (SEQUENCE,)
        self.q_cast_contexts = ()
        cast_workspace = Path("/result") / f"cast-query-rank{rank}"
        cast_workspace.mkdir()
        self.q_cast = NativeQueryQuantizer(torch.bfloat16, cast_workspace)
        self.q_cast.binary = Path("/cast-q/exact-cast.o")
        assert sha256(self.q_cast.binary.read_bytes()).hexdigest() == Q_CAST_BINARY
        self.kv_cast = LinkedWriter(Path("/result") / f"cast-writer-rank{rank}")
        self.physical_entry = resident_value_entry(self.modules["resident"])
        self.fallback_value = None
        guard_workspace = Path("/result") / f"guard52-rank{rank}"
        guard_workspace.mkdir()
        self.linked["guard52"] = LinkedPrefix(ResidentPoolSource(), Path("/candidate/wide-bf16.o"), guard_workspace)
        physical_workspace = Path("/result") / f"physical-v-rank{rank}"
        physical_workspace.mkdir()
        self.linked["physical_v"] = LinkedPrefix(ResidentPoolSource(), PHYSICAL_KERNEL, physical_workspace)
        assert self.linked["guard52"].binary_id == GUARD52_BINARY
        assert self.linked["physical_v"].binary_id == PHYSICAL_BINARY
        assert self.linked["resident"].binary_id == ORIGINAL_BINARY
        self.install_count = 0
        self.shared_kernel = None
        self.reset("native")

    def reset(self, mode):
        assert mode in MODES
        self.mode = mode
        active = mode.removeprefix("profile_").removeprefix("verify_")
        self.active_link = self.linked[active if active != "native" else "resident"]
        self.launch_start = self.active_link.launches
        self.score_word_updates = 0
        self.shared_counts = dict(q_fold=0, q_native=0, q_from_rope=0, v_expand=0, native_8k=0)
        self.shared_checks = []
        self.q_start = self.quantizer.launches
        self.q_cast_start = self.q_cast.launches
        self.q_events = {}
        self.kv_events = {}
        self.q_bitwise_checks = {}
        self.kv_cast_start = self.kv_cast.launches
        self.routes = {}
        self.stats = {"native_early": 0, "native_final": 0, "shadow_early": 0, "hybrid_final": 0}
        self.events = {}
        self.host_times = {}
        self.observations = []
        self.checks = []
        self.context_calls = {}
        self.context_binaries = {}
        self.native_full_checks = []
        return self.state()

    def state(self, timings=False):
        report = {
            "rank": self.rank, "attn_mode": self.mode, **self.stats,
            "launches": sum(self.context_calls.values()),
            "query_quant_launches": self.quantizer.launches - self.q_start + self.q_cast.launches - self.q_cast_start
                                        - sum(self.q_bitwise_checks.values()) + self.shared_counts["q_fold"],
            "shared_counts": self.shared_counts,
            "shared_checks": self.shared_checks,
            "shared_ids": {} if self.shared_kernel is None else self.shared_kernel.binary_ids,
            "q_bitwise_checks": self.q_bitwise_checks,
            "kv_cast_launches": self.kv_cast.launches - self.kv_cast_start,
            "query_cast_launches": self.q_cast.launches - self.q_cast_start,
            "query_cast_contexts": list(self.q_cast_contexts),
            "binary_sha256": self.active_link.binary_id,
            "score_int8": self.score_int8, "score_word_updates": self.score_word_updates,
            "layers": len(self.routes), "sidecar_layers": len(self.sidecars),
            "sidecar_bytes": sum(raw.numel() * raw.element_size()
                                 for raw_k, raw_v, _, _ in self.sidecars.values() for raw in (raw_k, raw_v)),
            "physical_value_layers": len(self.physical_values),
            "physical_value_bytes": sum(raw.numel() * raw.element_size() for raw in self.physical_values.values()),
            "checks": self.checks, "selected_contexts": list(self.selected_contexts),
            "context_calls": self.context_calls, "context_binaries": self.context_binaries,
            "native_full_checks": self.native_full_checks,
        }
        if timings:
            torch.npu.synchronize()
            report["q_event_us"] = {str(context): [s.elapsed_time(t)*1000 for s,t in pair]
                                    for context, pair in self.q_events.items()}
            report["kv_event_us"] = {str(context): [s.elapsed_time(t)*1000 for s,t in pair]
                                     for context,pair in self.kv_events.items()}
            report["event_us"] = {name: [a.elapsed_time(b) * 1000 for a, b in events]
                                  for name,events in self.events.items()}
            report["median_event_us"] = {name: median(values) for name, values in report["event_us"].items()}
            report["fallback"] = [summarize_observation(obs) for obs in self.observations]
            report["host_us"] = self.host_times
            report["median_host_us"] = {name: median(values) for name, values in self.host_times.items()}
        return report

    def allocations(self, layer_name, allocation, query):
        if layer_name not in self.sidecars:
            raw_k = torch.empty_like(allocation[0])
            raw_v = torch.empty_like(allocation[1])
            self.sidecars[layer_name] = (raw_k, raw_v, resident_key.ResidentKey.from_reserved(raw_k),
                                         cache.view_reserved_kv_page(raw_v, 8))
            scales = self.scale_config[layer_name]
            assert len(scales) == KV_HEADS and min(scales) > 0
            self.scales_by_layer[layer_name] = torch.tensor(scales, dtype=torch.float32, device=query.device)
        return self.sidecars[layer_name], self.scales_by_layer[layer_name]

    def physical_allocation(self, layer_name, query):
        if layer_name not in self.physical_values:
            shape = (POOL, KV_HEADS, 8, PAGE, 16)
            self.physical_values[layer_name] = torch.empty(shape, dtype=torch.bfloat16, device=query.device)
        if self.fallback_value is None:
            self.fallback_value = torch.empty((1, KV_HEADS, 128, 256, PAGE), dtype=torch.float16, device=query.device)
        return self.physical_values[layer_name]

    def verify_pages(self, layer_name, native, table, slots, kc, vc, query, k, v, scales, output, *, context=SEQUENCE):
        pages = table[0, :context // PAGE].cpu().long()
        assert pages.shape == (context // PAGE,) and pages.unique().numel() == context // PAGE
        assert 0 <= int(pages.min()) <= int(pages.max()) < POOL
        logical = pages[:, None] * PAGE + torch.arange(PAGE)
        assert torch.equal(slots.cpu().long(), logical.flatten()[-COUNT:])
        pages_npu = pages.to(query.device)
        native_k = native[0].index_select(0, pages_npu).cpu().reshape(context, KV_HEADS, PAGE)
        native_v = native[1].index_select(0, pages_npu).cpu().reshape(context, KV_HEADS, PAGE)
        assert torch.equal(native_k[-COUNT:], k.cpu()) and torch.equal(native_v[-COUNT:], v.cpu())
        scale_cpu = scales.cpu()
        codes_k, k_scale = independent_codes(native_k)
        codes_v, v_scale = independent_codes(native_v, scale_cpu)
        stored_k = kc.packed_codes.index_select(0, pages_npu).cpu().transpose(1, 2).reshape_as(codes_k)
        stored_s = kc.packed_scales.index_select(0, pages_npu).cpu().transpose(1, 2).reshape_as(k_scale)
        stored_v = vc.codes.index_select(0, pages_npu).cpu().reshape_as(codes_v)
        stored_vs = vc.scales.index_select(0, pages_npu).cpu().reshape_as(v_scale)
        witness = stored_v.reshape(context // PAGE, PAGE, KV_HEADS, 8, 16).permute(0, 2, 3, 1, 4).bfloat16()
        physical = self.physical_values[layer_name].index_select(0, pages_npu).cpu()
        assert torch.equal(physical, witness), (self.rank, layer_name, "physical V")
        score_int8 = self.score_int8 and context >= 3 * COUNT
        words = self.narrow_score_words(layer_name, kc) if score_int8 else kc.words
        encoded = words.view(POOL, KV_HEADS, PAGE, 2).index_select(0, pages_npu)
        encoded = encoded.cpu().transpose(1, 2).reshape(context, KV_HEADS, 2)
        divisor = 128 if score_int8 else 64
        expected_lo = (stored_s / divisor).contiguous().view(torch.int32).bitwise_and(-8192)
        assert torch.equal(encoded[..., 0], expected_lo), (self.rank, layer_name, "score low word")
        assert (encoded[..., 1] == ((1 << 14) if score_int8 else 0)).all(), (layer_name, "score high word")

        def max_ulp(a, b):
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            aa = a.contiguous().view(torch.int32).long()
            bb = b.contiguous().view(torch.int32).long()
            return int((aa - bb).abs().max())
        ulp_k, ulp_v = max_ulp(stored_s, k_scale), max_ulp(stored_vs, v_scale)
        print("FLAGOS_HYBRID_SCALING", self.rank, layer_name, ulp_k, ulp_v, flush=True)
        assert ulp_k <= 1 and ulp_v == 0, (layer_name, "KV scales", ulp_k, ulp_v)
        diff_k = (stored_k.short() - codes_k.short()).abs()
        diff_v = (stored_v.short() - codes_v.short()).abs()
        assert diff_k.max() <= 1 and diff_v.max() <= 1, (layer_name, "KV codes", int(diff_k.max()), int(diff_v.max()))
        checks = []
        for start in TILE_STARTS:
            end = start + 64
            tile = query[start:end].cpu()
            expected, fast = torch_expected_tile(tile, codes_k, k_scale, codes_v, scale_cpu, start, upper_log_mass=52.0, packed_pv=True, context=context, score_int8=score_int8)
            original, old_fast = torch_expected_tile(tile, codes_k, k_scale, codes_v, scale_cpu, start, context=context)
            actual = output.view_as(query)[start:end].cpu().float()
            error = ((actual - expected.float()).norm() / expected.float().norm()).item()
            original_error = ((actual - original.float()).norm() / original.float().norm()).item()
            assert error < 0.01 and (score_int8 or original_error < 0.01), (layer_name, start, error, original_error)
            checks.append({"tile_start": start, "same_precision_l2": error, "fast_reference_heads": fast,
                           "l2_vs_original_guard": original_error, "original_fast_reference_heads": old_fast})
        self.checks.append({"layer": layer_name, "context": context, "tokens": 64 * len(TILE_STARTS), "checks": checks,
                            "native_final_cache_exact": True, "physical_value_cache_exact": True,
                             "score_words_bitwise_exact": True, "score_int8": score_int8,
                            "k_scale_max_ulp": ulp_k, "v_scale_max_ulp": ulp_v,
                            "k_code_differences": int(diff_k.count_nonzero()), "v_code_differences": int(diff_v.count_nonzero())})

    def quantize_context(self, query, context, profile):
        if profile:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
        if context not in self.q_cast_contexts:
            result = self._quantize(query)
        else:
            result = cache._empty_token_rows(query, 8)
            rows = COUNT * HEADS
            self.q_cast[(rows // 32, 1, 1)](
                query, result.codes, result.scales, rows, *query.stride()[:2],
                HEADS, PAGE, 32, 0, num_warps=4, multibuffer=False)
            if self.mode == "verify_physical_v":
                current = self._quantize(query)
                assert torch.equal(result.codes, current.codes)
                assert torch.equal(result.scales, current.scales)
                key = str(context)
                self.q_bitwise_checks[key] = self.q_bitwise_checks.get(key, 0) + 1
        if profile:
            end.record()
            self.q_events.setdefault(context, []).append((start,end))
        return result

    def narrow_score_words(self, layer_name, key):
        raw = self.sidecars[layer_name][0]
        raw_bytes = raw.view(torch.uint8).flatten()
        wide = key.words
        end = wide.data_ptr() - raw.data_ptr() + wide.nbytes
        assert 0 < end and end + wide.nbytes <= raw_bytes.numel()
        return raw_bytes[end:end + wide.nbytes].view(torch.int32).view_as(wide)

    def write_kv_context(self, key, value, slots, rk, rv, scales, context, profile):
        if profile:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
        if context in self.q_cast_contexts:
            with patch.object(split_write, "write_split_resident_kv", self.kv_cast):
                write_resident_kv(key, value, slots, rk, rv, scales, key_tokens=64)
        else:
            write_resident_kv(key, value, slots, rk, rv, scales, key_tokens=64)
        if profile:
            end.record()
            self.kv_events.setdefault(context, []).append((start,end))

    def install(self):
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
        stock = AscendAttentionBackendImpl.forward
        split = SplitPrefillAttention(COUNT, SEQUENCE)
        self.install_count += 1
        assert self.install_count == 1

        def forward(impl, layer, query, key, value, kv_cache, attn_metadata, output=None,
                    output_scale=None, output_block_scale=None):
            meta = attn_metadata
            if meta is not None and meta.num_prefills and meta.max_query_len in (2 * COUNT, 4 * COUNT):
                assert output_scale is output_block_scale is None
                if NATIVE_FIRST and self.mode.endswith("physical_v") and meta.seq_lens_list == [2 * COUNT]:
                    assert meta.max_query_len == meta.num_actual_tokens == 2 * COUNT and meta.num_decodes == 0
                    assert meta.causal and meta.kvcomp_metadata is None
                    assert self.selected_contexts == (3 * COUNT, SEQUENCE) and impl.scale == SCALE
                    layer_name = layer.layer_name
                    layer_id = int(layer_name.split(".")[2])
                    self.routes.setdefault(layer_name, []).append(2 * COUNT)
                    result = stock(impl, layer, query, key, value, kv_cache, meta, output=output)
                    assert result is output
                    (_, _, shadow_k, shadow_v), scales = self.allocations(layer_name, kv_cache, query)
                    physical = self.physical_allocation(layer_name, query)
                    for begin in (0, COUNT):
                        end = begin + COUNT
                        slots = meta.slot_mapping[begin:end]
                        write_resident_kv(key[begin:end], value[begin:end], slots, shadow_k, shadow_v, scales, key_tokens=64)
                        pack_physical_value[(COUNT // PAGE, KV_HEADS)](
                            shadow_v.codes, physical, slots, *shadow_v.codes.stride()[:3], True,
                            num_warps=4, multibuffer=False,
                        )
                    self.stats["native_early"] += 1
                    self.stats["shadow_early"] += 1
                    if self.mode == "verify_physical_v" and layer_id in NATIVE_LAYER_CHECKS:
                        proof = check_native_prefix(query, key, value, result, SCALE)
                        self.native_full_checks.append(dict(layer=layer_id, **proof))
                    return result
                return split.run(forward, impl, layer, query, key, value, kv_cache, meta, output)
            def native():
                return stock(impl, layer, query, key, value, kv_cache, meta,
                             output=output, output_scale=output_scale, output_block_scale=output_block_scale)
            if meta is None or not meta.num_prefills or meta.max_query_len != COUNT:
                return native()
            assert meta.num_actual_tokens == COUNT and meta.num_decodes == 0
            assert meta.causal and meta.kvcomp_metadata is None and len(meta.seq_lens_list) == 1
            assert key is not None and value is not None and output is not None
            context, = meta.seq_lens_list
            assert context in (COUNT, 2 * COUNT, 3 * COUNT, SEQUENCE)
            layer_name = layer.layer_name
            self.routes.setdefault(layer_name, []).append(context)
            mode = self.mode.removeprefix("profile_")
            layer_id = int(layer_name.split(".")[2])
            hybrid = mode != "native"
            resident_v = mode.removeprefix("verify_") == "physical_v"
            profiling = self.mode.startswith("profile_")
            shared = getattr(impl, "_flagos_c8_overlay", None)
            if hybrid and resident_v and shared is not None and getattr(shared, "prefill_ready", False):
                assert context == COUNT or context in self.selected_contexts
                return dispatch_shared(self, shared, query, key, value, output, native, context, layer_name)
            if profiling:
                host_start = perf_counter_ns()
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
            if not hybrid:
                result = native()
                self.stats["native_final" if context == SEQUENCE else "native_early"] += 1
            else:
                assert query.dtype == torch.bfloat16 and query.shape == (COUNT, HEADS, PAGE)
                assert key.shape == value.shape == (COUNT, KV_HEADS, PAGE)
                assert len(kv_cache) == 2 and kv_cache[0].shape == kv_cache[1].shape == (POOL, PAGE, KV_HEADS, PAGE)
                assert kv_cache[0].is_contiguous() and kv_cache[1].is_contiguous() and impl.scale == SCALE
                assert output_scale is None and output_block_scale is None
                assert layer._k_scale_float == layer._v_scale_float == 1.0
                (raw_k, raw_v, shadow_k, shadow_v), scales = self.allocations(layer_name, kv_cache, query)
                slots = meta.slot_mapping[:COUNT]
                physical = self.physical_allocation(layer_name, query) if resident_v else None
                selected_lengths = self.selected_contexts if resident_v else (SEQUENCE,)
                if context not in selected_lengths:
                    result = native()
                    self.stats["native_early"] += 1
                    if context < max(selected_lengths):
                        if resident_v:
                            write_resident_kv(key, value, slots, shadow_k, shadow_v, scales, key_tokens=64)
                            grid = COUNT // PAGE, KV_HEADS
                            if self.score_int8:
                                narrow = self.narrow_score_words(layer_name, shadow_k)
                                pack_with_score_early[grid](
                                    shadow_v.codes, physical, slots, shadow_k.words, narrow,
                                    *shadow_v.codes.stride()[:3], num_warps=4, multibuffer=False)
                                self.score_word_updates += 1
                            else:
                                pack_physical_value[grid](
                                    shadow_v.codes, physical, slots, *shadow_v.codes.stride()[:3], True,
                                    num_warps=4, multibuffer=False)
                        else:
                            resident_key.append(lambda _: None, query, key, value, slots, shadow_k, shadow_v,
                                                value_head_scales=scales, tokens=16)
                        self.stats["shadow_early"] += 1
                else:
                    # The same native KV write feeds the existing decode graph.
                    impl.reshape_and_cache(query, key, value, kv_cache, meta, output)
                    active = meta.block_tables[0, :context // PAGE].contiguous().unsqueeze(0)
                    assert active.shape == (1, context // PAGE)
                    if context < SEQUENCE:
                        padding = active[:, :1].expand(1, (SEQUENCE - context) // PAGE)
                        active = torch.cat((active, padding), dim=1)
                    assert active.stride() == (256, 1), active.stride()
                    active_table = active
                    if profiling:
                        metadata_start = perf_counter_ns()
                    if context not in self.device_lengths:
                        self.device_lengths[context] = torch.tensor([context], dtype=meta.seq_lens.dtype, device=query.device)
                    lengths = self.device_lengths[context]
                    if profiling:
                        self.host_times.setdefault("lengths_to_device", []).append((perf_counter_ns() - metadata_start) / 1000)
                    offsets = meta.query_start_loc[:2]
                    def view(storage, bits):
                        if storage.data_ptr() == raw_k.data_ptr():
                            assert bits == 8
                            return shadow_k
                        return self.view(storage, bits)
                    def keep_pool(q, k, v, table, seq_lengths, max_context):
                        assert k is shadow_k and max_context == SEQUENCE
                        return q, k, v, table
                    module = self.modules["resident"]
                    chosen = self.physical_entry if resident_v else module.npu_paired_paged_prefill
                    entry = partial(entry_with_width, chosen, 128, True)
                    linked = self.active_link
                    if self.score_int8 and context < 3 * COUNT:
                        linked = self.qscale_versions["shared"]
                    self.context_binaries[str(context)] = linked.binary_id
                    before = linked.launches
                    append = partial(resident_key.append, self._quantize, tokens=16)
                    if resident_v:
                        def append(q, k, v, write_slots, rk, rv, *, value_head_scales):
                            assert rk is shadow_k and rv.codes.data_ptr() == shadow_v.codes.data_ptr()
                            assert value_head_scales is scales
                            result = self.quantize_context(q, context, profiling)
                            self.write_kv_context(k, v, write_slots, rk, rv, value_head_scales, context, profiling)
                            return result

                        narrow = self.narrow_score_words(layer_name, shadow_k) if self.score_int8 else None

                        def buffers(k, table):
                            assert k is shadow_k and table.shape == (1, 256)
                            words = narrow if self.score_int8 and context >= 3 * COUNT else k.words
                            return (k.packed_codes, k.packed_scales, words, self.fallback_value, physical)

                        def prepare(k, v, table, prepared, tile, descriptors, head_scales):
                            assert k is shadow_k and prepared[4] is physical and tile == PAGE
                            args = v.codes, physical, slots, table, descriptors, head_scales
                            grid = COUNT // PAGE, KV_HEADS
                            if self.score_int8:
                                pack_with_score[grid](
                                    *args, k.words, narrow, *v.codes.stride()[:3], POOL,
                                    num_warps=4, multibuffer=False)
                                self.score_word_updates += 1
                            else:
                                pack_and_describe[grid](
                                    *args, *v.codes.stride()[:3], POOL, num_warps=4, multibuffer=False)

                        def fallback(v, table, temporary, enabled, q_codes, q_scales, q_offsets,
                                     query, scales, span, tiles, max_query, tokens, heads, **kwargs):
                            pack_fallback_inputs[(32, 2, 1)](
                                enabled, q_codes, q_scales, q_offsets, query, scales, v.codes, table, temporary,
                                span, tiles, max_query, tokens, heads, *v.codes.stride()[:3], POOL, **kwargs,
                            )

                    with ExitStack() as stack:
                        if resident_v:
                            stack.enter_context(patch.object(module, "kv_buffers", buffers))
                            stack.enter_context(patch.object(module, "prepare_kv_with_plan", prepare))
                            stack.enter_context(patch.object(module, "pack_joined_fallback", fallback, create=True))
                        stack.enter_context(selected(entry))
                        stack.enter_context(patch.object(carried, "token_prefill_carried", linked))
                        stack.enter_context(patch.object(cache, "view_reserved_kv_page", view))
                        stack.enter_context(patch.object(cache, "quantize_qkv_to_paged", append))
                        stack.enter_context(patch.object(cache, "materialize_active_kv", keep_pool))
                        if profiling and layer_id in (0, 2):
                            observation = {"layer": layer_id, "timing": {}}
                            for name, attr in (("flags", "prepare_epilogue_fallback_tiles"),
                                               ("pack", "pack_rejected_bits"),
                                               ("fallback", "token_prefill_grouped_output")):
                                original = getattr(module, attr)
                                stack.enter_context(patch.object(module, attr, KernelObservation(original, name, observation)))
                            self.observations.append(observation)
                        result = self.original(
                            query, key, value, (raw_k, raw_v), active_table, lengths, offsets, slots, output,
                            num_actual_tokens=COUNT, max_query_len=COUNT, max_seq_len=SEQUENCE, scale=impl.scale,
                            bits=8, log2=False, value_head_scales=scales, pv_int8=False, running_max=True,
                            paired_pv=True, carry_pv=True,
                        )
                    assert linked.launches == before + 1 and result is output
                    if self.mode == "verify_physical_v" and layer_id in (0, 2, 47):
                        self.verify_pages(layer_name, kv_cache, active_table, slots, shadow_k, shadow_v,
                                          query, key, value, scales, result, context=context)
                    self.stats["hybrid_final"] += 1
                    self.context_calls[str(context)] = self.context_calls.get(str(context), 0) + 1
            if profiling:
                end.record()
                self.events.setdefault(str(context), []).append((start, end))
                self.host_times.setdefault(str(context), []).append((perf_counter_ns() - host_start) / 1000)
            return result

        AscendAttentionBackendImpl.forward = forward


class HybridBenchmarkWorker(MoeBenchmarkWorker):
    def flagos_hybrid_select(self, mode):
        from vllm.distributed import get_tensor_model_parallel_rank

        if not hasattr(self, "_flagos_hybrid"):
            self._flagos_hybrid = HybridRuntime(get_tensor_model_parallel_rank())
            self._flagos_hybrid.install()
        return self._flagos_hybrid.reset(mode)

    def flagos_prefill_nd_shared_scale(self, active):
        runtime = self._flagos_hybrid
        if not hasattr(runtime, "qscale_versions"):
            work = Path("/result") / f"qscale-pair-rank{runtime.rank}"
            work.mkdir()
            shared = LinkedPrefix(ResidentPoolSource(), Path("/nd-score-shared/probability_nz.o"), work)
            assert shared.binary_id == environ["FLAGOS_ND_SHARED_Q_SHA256"]
            narrow_path = Path("/score-int8/probability_nz.o")
            narrow_work = work / "s8"
            narrow_work.mkdir()
            narrow = LinkedPrefix(ResidentPoolSource(), narrow_path, narrow_work)
            assert narrow.binary_id == environ["FLAGOS_VREQ8_SCORE_SHA256"]
            runtime.qscale_versions = dict(control=runtime.linked["physical_v"], shared=shared, narrow=narrow)
        runtime.score_int8 = active == "narrow"
        runtime.linked["physical_v"] = runtime.qscale_versions[active]
        return runtime.linked["physical_v"].binary_id

    def flagos_hybrid_state(self, timings=False):
        return self._flagos_hybrid.state(timings)
