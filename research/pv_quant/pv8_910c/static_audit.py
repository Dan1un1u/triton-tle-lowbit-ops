"""Verify the one-time scale install, both ranks, and complete PyTorch replay."""

import argparse
import json
import hashlib
from pathlib import Path

import calibrated_audit as panel
import mixed_audit
import static_calibration as runtime
from run import digest


OUT = panel.BASE / "diagnostics" / "static_kv"


def inspect(doc, tables):
    ev = doc["details"]
    assert ev["source"] == digest(panel.BASE / "static_calibration.py")
    assert len(ev["host"]) == 64
    assert ev["scales"] == [runtime.key_live.SCALES, runtime.value_live.SCALES]
    assert ev["input_hash"] == runtime.key_live.REQUEST
    assert ev["checkpoint"] == panel.INFO["checkpoint_index_sha256"]
    states = doc["before"]
    assert states == doc["after"] and [r["rank"] for r in states] == [0, 1]
    assert [r["tables"] for r in states] == tables
    for r in states:
        assert len(r["checks"]) == 48
        for kv in r["checks"]:
            assert len(kv) == 2 and all(len(s) == 64 for s in kv)
    assert len(doc["sha"]) == 64
    assert doc["replays"] == [127, 127]
    assert doc["shadow"] == [144, 144]
    assert doc["physical"] == [panel.INFO["board"], *panel.INFO["dies"]]
    assert doc["peak"] < 0.01 and doc["peak"] >= 0


def describe(path):
    raw = panel.read(path)
    cfg = raw["pv"]
    assert raw["config"]["checkpoint_index_sha256"] == cfg["fixed_kv"]["checkpoint"]
    assert cfg["depth_policy"] == panel.PLAN
    assert raw["host_modes"] == ["arg_cache"] and raw["prefill_swiglu_arms"] == ["pipe8"]
    assert raw["config"]["config"]["compilation_config"]["cudagraph_mode"] == panel.INFO["graph"]
    assert raw["config"]["output_tokens"] == 128 and raw["config"]["config"]["tensor_parallel_size"] == 2
    capture = cfg["capture"]
    assert capture == cfg["natural"] and capture != raw["completed"]
    assert len(raw["samples"]) == (0 if capture else 16)
    assert len(raw["warmups"]) == (0 if capture else 2)
    workers = sorted(raw["arg_reference"], key=lambda w: w["rank"])
    shadow = sorted(raw["pv_shadow"], key=lambda w: w["rank"])
    assert [w["rank"] for w in workers] == [w["rank"] for w in shadow] == [0, 1]
    for w in workers:
        assert w["verified_layers"] == 127 * 48 and w["graph_fallbacks"] == {}
    for w in shadow:
        assert w["mode"] == "shadow"
        assert {(a["layer"], a["context"]) for a in w["checks"]} == {
            (l, c) for l in range(48) for c in panel.qa.CTX
        }
        assert all(a["rejection_exact"] and 0 <= a["l2"] < .01 for a in w["checks"])
    assert raw["config"]["input_token_sha256"] == panel.INFO["input_sha256"]
    return {
        "physical": [raw["physical_board"], *raw["physical_devices"]],
        "replays": [w["graph_calls"] for w in workers],
        "shadow": [len(w["checks"]) for w in shadow],
        "peak": max(a["l2"] for w in shadow for a in w["checks"]),
        "capture": capture,
        "sha": digest(path),
        "before": raw["kv_install"], "after": raw["kv_after"], "details": cfg["fixed_kv"]
    }


def timing_lf(f):
    return hashlib.sha256(f.read_bytes().rstrip(b"\r\n") + b"\n").hexdigest()


def verify(doc, folder, fixed):
    expected = panel.scale_ids(panel.read(fixed))["dev_pv"]
    for k in ("natural", "timing"):
        inspect(doc[k], expected)
        assert doc[k]["capture"] == (k == "natural")
    assert doc["natural"]["before"] == doc["timing"]["before"]
    summary = panel.read(folder / "run.json")
    for key in (
        "board", "dies", "vllm", "host", "swiglu", "trajectory_sha256",
        "checkpoint_index_sha256", "input_sha256", "graph", "center_sha256",
    ):
        assert summary[key] == panel.INFO[key]
    checked = mixed_audit.verify(folder)
    assert "layers" in checked and "full" in checked
    assert summary["timing_json_lf"] == doc["timing_lf"]
    if "repeat" in doc:
        second = folder / "repeat"
        inspect(doc["repeat"], expected)
        assert not doc["repeat"]["capture"]
        assert doc["repeat"]["before"] == doc["timing"]["before"]
        assert doc["repeat"]["details"] == doc["timing"]["details"]
        assert doc["repeat"]["sha"] != doc["timing"]["sha"]
        repeat = panel.read(second / "run.json")
        assert repeat["timing_json_lf"] == doc["repeat_lf"] != doc["timing_lf"]
        for k in ("board", "dies", "graph", "host", "swiglu", "vllm", "tp",
                  "input_sha256", "trajectory_sha256", "checkpoint_index_sha256",
                  "binaries", "depth_policy", "center_sha256", "inner_query", "outer"):
            assert summary[k] == repeat[k]
        checked["repeat"] = mixed_audit.verify(second)["full"]
    else:
        assert not (folder / "repeat" / "run.json").is_file()
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--fixed", type=Path, default=panel.HOME / "fixed.json")
    p.add_argument("--timing", type=Path)
    p.add_argument("--natural", type=Path)
    p.add_argument("--repeat", type=Path)
    args = p.parse_args()
    path = args.out / "installed.json"
    if args.timing:
        doc = {
            "natural": describe(args.natural), "timing": describe(args.timing),
            "timing_lf": timing_lf(args.timing),
        }
        if args.repeat:
            doc.update(repeat=describe(args.repeat), repeat_lf=timing_lf(args.repeat))
        verify(doc, args.out, args.fixed)
        panel.save(path, doc)
    out = verify(panel.read(path), args.out, args.fixed)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all validation checks")
    main()
