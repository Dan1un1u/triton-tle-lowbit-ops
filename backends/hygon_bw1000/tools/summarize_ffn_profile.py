"""Attribute the BW1000 specialized graph to the same Transformer modules."""

import argparse
from collections import Counter
import json
from pathlib import Path

from profile_details import details
from scan_profile import scan
import summarize_profile as old


def specialized_graph(profile, direct_decode=False, matrix_value=False, norm_rope=False, query_in_rope=False):
    nodes = profile["graph"]
    slots = (*old.PORTABLE_SLOTS[:10], "cache_quant", *old.PORTABLE_SLOTS[21:])
    anchors = {i if i < 10 else i-10: name for i, name in old.PORTABLE_ANCHORS.items()}
    anchors[10] = "_encode_o_projection"
    for offset in (1, 11, 15, 17):
        anchors[offset] = "_decode_gemv"
    slots = slots[:18]
    anchors[17] = "_decode_down_and_combine"
    if direct_decode:
        anchors[8] = "_decode_one_page"
        anchors[9] = "_merge_columns"
    if matrix_value:
        # Packed V is written beside K by one batched encoder.
        anchors[5] = "_encode_kv"
        anchors[8] = "decode_page_wave"
        anchors = {i - int(i > 6): name for i, name in anchors.items() if i != 6}
        slots = (*slots[:6], *slots[7:])
    if norm_rope:
        anchors = {i - (2 if i >= 5 else 0): name for i, name in anchors.items() if i not in (2, 3, 4)}
        anchors[2] = "_normalize_and_rotate"
        slots = (*slots[:2], "qk_norm_rope", *slots[5:])
    if query_in_rope:
        if not (norm_rope and matrix_value and anchors.get(4) == "_quantize_token_heads"):
            raise RuntimeError("Fused query encoding needs the audited packed KV and Q/K RoPE graph")
        anchors = {i - int(i > 4): name for i, name in anchors.items() if i != 4}
        slots = (*slots[:4], *slots[5:])
    size = len(slots)
    if profile["same_layout_replays"] != 127 or len(nodes) != 48*size+3:
        raise RuntimeError(f"Expected 127 complete replays and {48*size+3} nodes, observed {len(nodes)}")
    labels = ["other", "other"]
    for layer in range(48):
        base = 2 + size*layer
        for offset, name in anchors.items():
            actual = nodes[base+offset]["name"]
            if actual != name and not (name == "decode_page_wave" and name in actual):
                raise RuntimeError(f"Layer {layer} node {offset} is {nodes[base+offset]['name']}, expected {name}")
        if not norm_rope:
            assert "rotary_embedding" in nodes[base+4]["name"]
        assert "topkGatingSoftmax" in nodes[base+14-int(matrix_value)-2*int(norm_rope)-int(query_in_rope)]["name"]
        labels.extend(slots)
    if nodes[-1]["name"] != "_rmsnorm":
        raise RuntimeError("Missing final RMSNorm in the Decode graph")
    return zip((*labels, "rmsnorm"), nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prefix", default="graph-ffn")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    trace = args.trace or root/f"{args.prefix}.trace.json"
    log = json.loads((root/f"{args.prefix}.json").read_text())
    audit = log["profiled"]["audit"]
    assert log["complete"] and log["graph_mode"] == "FULL_DECODE_ONLY"
    assert audit["graph_replays"] == 127 and [n for n in audit["scheduled_items"] if n > 1] == [8192]*4
    assert log["portable_capture"]["fused_decode_o"] == 48
    assert log["portable_capture"]["split_decode_attention"] == 48
    assert log["portable_capture"]["fused_down_combine"] == 48
    assert len(log["portable_capture"]["packed_gemv"]) == 4
    assert all(v == 48 for v in log["portable_capture"]["packed_gemv"].values())
    result, report = scan(trace), details(trace)
    direct_decode = log["portable_capture"].get("direct_decode_attention", 0) == 48
    matrix_value = log["portable_capture"].get("matrix_value_decode", 0) == 48
    norm_rope = log["portable_capture"].get("qk_norm_rope", 0) == 48
    query_in_rope = log["portable_capture"].get("fused_decode_query", 0) == 48
    if norm_rope or "qk_norm_rope" in audit["feature_dispatch"]:
        old.GROUPS = (*old.GROUPS, "qk_norm_rope")
    old.portable_graph = lambda captured: specialized_graph(
        captured, direct_decode=direct_decode, matrix_value=matrix_value, norm_rope=norm_rope,
        query_in_rope=query_in_rope,
    )
    previous_group = old.group
    def group(row, arm):
        if row["name"] == "_normalize_and_rotate":
            return "qk_norm_rope"
        if "attention_wave<" in row["name"] or row["name"] in ("_pack_q", "_pack_kv", "_complete_geometry"):
            return "attention"
        if row["name"] in ("_gate_product","_down_projection"):
            return "moe"
        if row["name"] == "_encode_product":
            return "swiglu"
        if row["name"] == "_invert_routes":
            return "routing"
        if row["name"] in ("_encode_rows", "_encode_kv"):
            return "cache_quant"
        return previous_group(row,arm)
    old.group = group
    phases = {phase:old.phase_summary(result,"portable",phase,report) for phase in old.PHASES}
    prep = Counter()
    chunk_stats = []
    for i, chunk in enumerate(report["prefill_chunks"]):
        subset = Counter()
        for item in chunk["signatures"]:
            name = item["name"]
            if name == "_attention" or "attention_wave<" in name:
                subset["attention_main_ms"] += item["ms"]
            elif "_stage_prefill_pages" in name or name == "_pack_kv":
                subset["attention_stage_pages_ms"] += item["ms"]
            elif name == "_pack_q":
                subset["attention_pack_query_ms"] += item["ms"]
            elif name == "_encode_o_projection":
                subset["o_proj_int8_quant_ms"] += item["ms"]
            elif name in ("_encode_rows", "_encode_kv", "_quantize_token_heads"):
                subset["qkv_prefill_encode_ms"] += item["ms"]
            elif name in ("_gather_routes", "_combine_routes", "_invert_routes"):
                subset["routes_fused_ms"] += item["ms"]
            elif name == "_swiglu_768":
                subset["swiglu_int8_ms"] += item["ms"]
        prep.update(subset)
        chunk_stats.append(dict(kv_tokens=(i+1)*8192, **subset))
    o_quant = sum(item["ms"] for item in report["graph"] if item["name"] == "_encode_o_projection")
    dispatch = dict(graph_replays=report["graph_count"], same_layout_replays=report["same_layout_replays"],
                    nodes_in_each_graph=report["nodes_in_each_graph"], prefill_features=audit["feature_dispatch"])
    payload = dict(phases=phases, dispatch=dispatch, prefill_kernel_detail_ms=dict(prep),
                   decode_o_quant_ms=o_quant, prefill_chunks=chunk_stats, medians=log["median"])
    args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print("BW1000_FFN_PROFILE", json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
