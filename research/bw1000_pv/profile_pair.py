"""Replay the handoff's trace attribution, verify exact Decode nodes and count PV launches."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from fixed import audit

TOOLS = Path(__file__).resolve().parents[2] / "backends" / "hygon_bw1000" / "tools"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root, name, pair, extract):
    trace = root / f"{name}.trace.json"
    nodes = root / f"{name}.nodes.json"
    modules = root / f"{name}.ffn.json"
    if extract:
        subprocess.run(
            [sys.executable, "-B", str(TOOLS / "profile_details.py"), str(trace), "--output", str(nodes)],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(TOOLS / "summarize_ffn_profile.py"),
                "--run",
                str(root),
                "--prefix",
                name,
                "--trace",
                str(trace),
                "--out",
                str(modules),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    summary = json.loads(modules.read_bytes())
    details = json.loads(nodes.read_bytes())
    profile = json.loads((root / f"{name}.json").read_bytes())
    assert profile["complete"] and profile["binary"] == pair["binary"] and profile["stage"] == pair["stage"]
    a = profile["profiled"]["audit"]
    assert a["frozen_output_steps"] == 128 and a["graph_replays"] == 127
    assert profile["profiled"]["output_token_sha256"] == pair["fixed_output"]
    assert details["graph_count"] == details["same_layout_replays"] == 127
    graph = [(row["cat"], row["name"]) for row in details["graph"]]
    assert graph and not any("bwpv" in n for _, n in graph)
    out = dict(
        trace_sha256=digest(trace),
        graph_nodes=len(graph),
        replays=127,
        graph_layout=hashlib.sha256(json.dumps(graph).encode()).hexdigest(),
        phase={
            k: {
                field: item[field]
                for field in ["classified_ms", "share_pct", "device_sum_ms", "device_union_ms"]
            }
            for k, item in summary["phases"].items()
        },
        chunk=[],
    )
    assert len(details["prefill_chunks"]) == 4
    for i, data in enumerate(details["prefill_chunks"]):
        n = (i + 1) * 8192
        calls = Counter()
        count = Counter()
        for s in data["signatures"]:
            k = s["name"]
            if "bwpv::block127<" in k:
                tag = "pv_main"
                key = "first_kernel" if n == 8192 else "kernel"
                out.setdefault(key, k)
                assert out[key] == k
            elif "attention_wave<" in k:
                tag = "old_main"
            elif k in ("_stats", "_stats_words", "_combine"):
                tag = "fit"
            elif k in ("_pack_kv", "_pack_q", "_pack_dwords", "_seeds"):
                tag = "stage"
            elif k == "_rescue":
                tag = "check_and_rescue"
            elif k in ("_encode_rows", "_encode_kv", "_complete_geometry") and "attention" in s["scopes"]:
                tag = "encode_and_geometry"
            else:
                continue
            calls[tag] += s["ms"]
            count[tag] += s["n"]
        wanted = len(pair["coverage"][str(n)]) if name == "pv" else 0
        assert count["pv_main"] == count["check_and_rescue"] == wanted
        assert count["old_main"] == 48 - wanted
        out["chunk"].append(
            dict(
                kv=n,
                all_ms=data["gpu_ms"],
                calls=dict(count),
                ms=dict(calls),
                attention_scope_ms=sum(calls.values()),
            )
        )
    if name == "pv":
        assert {str(k): v for k, v in a["pv"]["by_keys"].items()} == pair["hits"]
        assert sum(v["calls"].get("fit", 0) for v in out["chunk"]) == 2 * a["pv"].get(
            "fit_calls", a["pv"]["fit_layers"]
        )
        out["observed"] = a["pv"]
    else:
        assert a["pv"] is None
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--reuse", action="store_true", help="Use named .nodes and .ffn reports already generated"
    )
    a = p.parse_args()
    if not __debug__ or a.output.exists():
        raise ValueError("Use assertions and a fresh output")
    pair = audit(json.loads((a.root / "paired.json").read_bytes()))
    result = dict(policy=pair["policy"], binary=pair["binary"], stage=pair["stage"], device=pair["device"])
    for name in ("frozen", "pv"):
        result[name] = summarize(a.root, name, pair, not a.reuse)
    assert result["frozen"]["graph_layout"] == result["pv"]["graph_layout"]
    deltas = []
    for base, new in zip(result["frozen"]["chunk"], result["pv"]["chunk"], strict=True):
        deltas.append(
            {
                "kv": base["kv"],
                "attention_scope_ms": base["attention_scope_ms"] - new["attention_scope_ms"],
                "all_ms": base["all_ms"] - new["all_ms"],
            }
        )
    print(deltas)
    result["saved"] = deltas
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
