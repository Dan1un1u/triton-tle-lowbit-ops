"""Run the validated native Attention tile on selected 8K BW1000 Prefill chunks."""

import json
import math
from pathlib import Path

from backends.hygon_bw1000.prefill_qkv import (
    MatrixKeyPages, MatrixValuePages, slot_major_keys, slot_major_values,
)
from attention_wave_steady_probe import (
    CONFIGS, GEOMETRY_VARIANTS, PACKED_K_SCALES, PERMUTED_K_KEYS, launch_wave, load_library, pack_operands,
)
from attention_wave_schedule_probe import FRAGMENT_PAIRS, TOKEN_MAJOR_QUERY, issue as launch_softmax_schedule
from attention_wave_softmax_probe import FRAGMENT_PAIR_CONFIGS, TOKEN_QUERY_CONFIGS
from bw1000_prefill_qkv_worker import Audit as QkvAudit, Worker as QkvWorker, pipeline
from bw1000_profile_worker import ProfilingMixin
from bw1000_wave_packing import pack_wave_pages
from quant_attention.prefill_layout import complete_geometry, stage_prefill_pages


_cases = {}
_factor_cases = {}
_resident_cases = {}
_steady_cases = {}
_softmax_cases = {}
_center_cases = {}
_fragment_cases = {}
_query_cases = {}
_entry = None
_factor_entry = None
_resident_entry = None
_steady_entry = None
_softmax_entry = None
_center_entry = None
_fragment_entry = None
_query_entry = None
_library = None
_factor_library = None
_resident_library = None
_steady_library = None
_softmax_library = None
_center_library = None
_fragment_library = None
_fragment_reported = False
_query_library = None
_resident_fused_pack = False
_original = None
_p_layout_count = 0
_superseded_p_layout_count = 0
_supported = frozenset((8192, 16384, 24576, 32768))


def _native_prefill(q, k, v, table, lengths, offsets, **options):
    keys = options["max_seq_len"]
    scale = options.get("softmax_scale")
    out = options.get("out")
    if (not pipeline._prefill_feature("wave_prefill") or keys not in _cases
            or options["max_query_len"] != 8192 or q.codes.shape != (8192, 32, 128)
            or table.shape[0] != 1 or lengths.numel() != 1 or offsets.numel() != 2
            or k.codes.shape[1:] != (64, 4, 128) or v.codes.shape[1:] != (64, 4, 128)
            or q.bits != 8 or k.bits != 8 or v.bits != 8 or k.page_head_major or k.page_transposed
            or options.get("pv_int8") is not False or options.get("log2", False)
            or not options.get("causal", True) or scale is None or not math.isclose(scale, 128 ** -0.5)
            or out is None or not out.is_contiguous()):
        return _original(q, k, v, table, lengths, offsets, **options)
    factor_active = keys in _factor_cases and pipeline._prefill_feature("wave_scale_fold")
    resident_active = keys in _resident_cases and pipeline._prefill_feature("wave_resident")
    steady_active = resident_active and keys in _steady_cases and pipeline._prefill_feature("wave_steady")
    softmax_active = steady_active and keys in _softmax_cases and pipeline._prefill_feature("wave_softmax")
    center_active = softmax_active and keys in _center_cases and pipeline._prefill_feature("wave_cached_center")
    fragment_active = (center_active and _resident_fused_pack and keys in _fragment_cases
                       and pipeline._prefill_feature("wave_fragment_schedule"))
    query_active = (center_active and _resident_fused_pack and keys in _query_cases
                    and pipeline._prefill_feature("wave_token_query"))
    if query_active:
        entry, variant = _query_entry, _query_cases[keys]
    elif fragment_active:
        entry, variant = _fragment_entry, _fragment_cases[keys]
    elif center_active:
        entry, variant = _center_entry, _center_cases[keys]
    elif softmax_active:
        entry, variant = _softmax_entry, _softmax_cases[keys]
    elif steady_active:
        entry, variant = _steady_entry, _steady_cases[keys]
    elif resident_active:
        entry, variant = _resident_entry, _resident_cases[keys]
    elif factor_active:
        entry, variant = _factor_entry, _factor_cases[keys]
    else:
        entry, variant = _entry, _cases[keys]
    permute_keys = softmax_active or variant in PERMUTED_K_KEYS
    transpose_scales = not softmax_active and variant in PACKED_K_SCALES
    packed_values = isinstance(v, MatrixValuePages)
    packed_keys = isinstance(k, MatrixKeyPages)
    if resident_active and _resident_fused_pack:
        pair_key, pair_value = FRAGMENT_PAIRS.get(variant, (False, False))
        query, qs, key, ks, value = pack_wave_pages(
            q, k, v, table, lengths, keys, permuted_keys=permute_keys, transpose_scales=transpose_scales,
            value_mmac_layout=packed_values, paired_key=pair_key, paired_value=pair_value,
            token_major_query=variant in TOKEN_MAJOR_QUERY,
        )
        if packed_values:
            pipeline._record_feature("matrix_value_pages")
        if packed_keys:
            pipeline._record_feature("matrix_key_pages")
    else:
        if packed_keys:
            k = slot_major_keys(k)
        if packed_values:
            v = slot_major_values(v)
        key, value, ks, _ = stage_prefill_pages(k, v, table, lengths, keys, 64)
        query, qs, key, value = pack_operands(q, key, value, permute_keys=permute_keys)
        if transpose_scales:
            ks = ks.view(4, keys // 16, 4, 4).transpose(-1, -2).contiguous()
    geometry = complete_geometry(table, lengths, offsets, keys, 8192, 64, k.codes.shape[0]) \
        if softmax_active or variant in GEOMETRY_VARIANTS else None
    if softmax_active:
        launch_softmax_schedule(entry, (query, qs, key, ks, value), geometry,
                                out, None, 8192, keys, variant, out.dtype)
        result = out
        pipeline._record_feature("wave_softmax")
        if center_active:
            pipeline._record_feature("wave_cached_center")
        if fragment_active and not query_active:
            pipeline._record_feature("wave_fragment_schedule")
            global _fragment_reported
            if keys == 32768 and not _fragment_reported:
                import hashlib
                digest = hashlib.sha256(Path(_fragment_library._name).read_bytes()).hexdigest()
                proof = Path("/work/attention-build.json")
                if proof.exists() and digest != json.loads(proof.read_text())["binary"]:
                    raise RuntimeError("Staged and tested Attention libraries differ")
                Path("/work/attention-loaded.json").write_text(json.dumps(
                    {"variant": variant, "keys": keys, "binary": digest}))
                _fragment_reported = True
        if query_active:
            pipeline._record_feature("wave_token_query")
    else:
        result = launch_wave(entry, query, qs, key, ks, value, out, 8192, keys, variant, geometry=geometry)
    pipeline._record_feature("wave_prefill")
    if factor_active:
        pipeline._record_feature("wave_scale_fold")
    if resident_active:
        pipeline._record_feature("wave_resident")
    if steady_active:
        pipeline._record_feature("wave_steady")
    return result


def _read_wave_plan(path, supported, variants=CONFIGS):
    selected = json.loads(path.read_text())
    cases = {int(keys): variants[name] for keys, name in selected["cases"].items()}
    if not cases or not cases.keys() <= supported:
        raise ValueError("The BW1000 wave path needs validated 8K Prefill chunks")
    binary = Path(selected["library"])
    if binary.name != str(binary) or not binary.name.startswith("libbw1000-attention-wave"):
        raise ValueError("The BW1000 wave path needs the validated local binary")
    return cases, load_library(Path("/work") / binary)


class Worker(QkvWorker):
    def load_model(self, *args, **kwargs):
        global _cases, _entry, _library, _original, _p_layout_count, _superseded_p_layout_count
        global _factor_cases, _factor_entry, _factor_library
        global _resident_cases, _resident_entry, _resident_library, _resident_fused_pack
        global _steady_cases, _steady_entry, _steady_library
        global _softmax_cases, _softmax_entry, _softmax_library
        global _center_cases, _center_entry, _center_library
        global _fragment_cases, _fragment_entry, _fragment_library
        global _query_cases, _query_entry, _query_library
        _cases, (_library, _entry) = _read_wave_plan(Path("/work/picked-wave-graph.json"), _supported)
        pipeline._FEATURE_COUNTS["wave_prefill"] = 48 * len(_cases)
        factor_path = Path("/work/picked-wave-factor-graph.json")
        if factor_path.is_file():
            _factor_cases, (_factor_library, _factor_entry) = _read_wave_plan(factor_path, _cases.keys())
            pipeline._FEATURE_COUNTS["wave_scale_fold"] = 48 * len(_factor_cases)
        resident_path = Path("/work/picked-wave-resident-graph.json")
        if resident_path.is_file():
            _resident_cases, (_resident_library, _resident_entry) = _read_wave_plan(resident_path, _factor_cases.keys())
            _resident_fused_pack = json.loads(resident_path.read_text())["fused_pack"]
            pipeline._FEATURE_COUNTS["wave_resident"] = 48 * len(_resident_cases)
        steady_path = Path("/work/picked-wave-steady-graph.json")
        if steady_path.is_file():
            _steady_cases, (_steady_library, _steady_entry) = _read_wave_plan(steady_path, _resident_cases.keys())
            pipeline._FEATURE_COUNTS["wave_steady"] = 48 * len(_steady_cases)
        softmax_path = Path("/work/picked-wave-softmax-graph.json")
        if softmax_path.is_file():
            _softmax_cases, (_softmax_library, _softmax_entry) = _read_wave_plan(
                softmax_path, _steady_cases.keys(), {"combined-reverse": 91},
            )
            pipeline._FEATURE_COUNTS["wave_softmax"] = 48 * len(_softmax_cases)
        center_path = Path("/work/picked-wave-cached-center-graph.json")
        if center_path.is_file():
            _center_cases, (_center_library, _center_entry) = _read_wave_plan(
                center_path, _softmax_cases.keys(), {"cached-center-vector-kv": 111},
            )
            pipeline._FEATURE_COUNTS["wave_cached_center"] = 48 * len(_center_cases)
        fragment_path = Path("/work/picked-wave-fragment-graph.json")
        if fragment_path.is_file():
            _fragment_cases, (_fragment_library, _fragment_entry) = _read_wave_plan(
                fragment_path, _center_cases.keys(), {name: variant for variant, name in FRAGMENT_PAIR_CONFIGS.items()},
            )
            pipeline._FEATURE_COUNTS["wave_fragment_schedule"] = 48 * len(_fragment_cases)
        query_path = Path("/work/picked-wave-token-query-graph.json")
        if query_path.is_file():
            _query_cases, (_query_library, _query_entry) = _read_wave_plan(
                query_path, _center_cases.keys(),
                {name: variant for variant, name in TOKEN_QUERY_CONFIGS.items() if variant in TOKEN_MAJOR_QUERY},
            )
            pipeline._FEATURE_COUNTS["wave_token_query"] = 48 * len(_query_cases)
        loaded = super().load_model(*args, **kwargs)
        _p_layout_count = pipeline._FEATURE_COUNTS["p_layout"]
        layout_keys = set(json.loads(Path("/work/pv-layout-keys.json").read_text()))
        _superseded_p_layout_count = 48 * len(_cases.keys() & layout_keys)
        _original = pipeline._low_bit_paged_attention
        pipeline._low_bit_paged_attention = _native_prefill
        return loaded


class Audit(QkvAudit):
    def configure_prefill_recipe(self, recipe):
        features = recipe.get("features", ()) if recipe else ()
        count = _superseded_p_layout_count if "wave_prefill" in features else 0
        pipeline._FEATURE_COUNTS["p_layout"] = _p_layout_count - count
        fragment_keys = _fragment_cases.keys()
        if "wave_token_query" in features:
            fragment_keys = fragment_keys - _query_cases.keys()
        pipeline._FEATURE_COUNTS["wave_fragment_schedule"] = 48 * len(fragment_keys)
        return super().configure_prefill_recipe(recipe)


class ProfileAudit(ProfilingMixin, Audit):
    pass
