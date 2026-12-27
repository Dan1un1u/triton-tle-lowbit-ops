"""Fail-closed offline checks for BW1000 follow-up evidence. Python >=3.10, no accelerator."""

import hashlib
import json
import math
import re
from pathlib import Path

from schedule_audit import analyze


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(directory):
    m = json.loads((directory / "manifest.json").read_bytes())
    assert re.fullmatch("[0-9a-f]{40}", m["source"])
    bus = int(m["board"].split(":")[1], 16)
    records = {}
    for name, digest in m["files"].items():
        assert re.fullmatch(r"[a-z0-9_-]+\.json", name)
        path = directory / name
        assert sha(path) == digest, path
        records[path.stem] = json.loads(path.read_bytes())
    assert records
    binary = stage = None
    for key, obj in records.items():
        if not isinstance(obj, dict):
            continue
        if obj.get("binary") and isinstance(obj["binary"], str):
            binary = binary or obj["binary"]
            assert obj["binary"] == binary, (directory, key)
        if isinstance(obj.get("stage"), str) and len(obj["stage"]) == 64:
            stage = stage or obj["stage"]
            assert obj["stage"] == stage, (directory, key)
    for key in ("tail", "both", "real"):
        if key not in records:
            continue
        op = records[key]
        assert op["verified"] and op["args"]["verify"] and op["args"]["tail"] == 256
        ids = list(map(str, op["args"]["variants"]))
        expected = {(n, dt, l) for n in op["args"]["keys"] for dt in op["args"]["dtypes"]
                    for l in op["args"]["layers"]}
        assert len(expected) == len(op["tests"])
        for t in op["tests"]:
            expected.remove((t["keys"], t["dtype"], t["layer"]))
            for v in ids:
                a = t["accuracy"][v]
                assert a["elements"] == 8192 * 32 * 128 and a["full_matches_ready"]
                assert math.isfinite(a["same_l2"]) and 0 <= a["same_l2"] < 0.01
                assert math.isfinite(a["pv_only_l2"]) and a["pv_only_l2"] >= 0
                if t.get("time"):
                    assert t["time"]["median_us"][f"pv{v}_full"] > 0
    if "equiv" in records:
        eq = records["equiv"]
        assert eq["complete"]
        for t in eq["tests"]:
            for x in t["results"].values():
                assert x["replays"] > 0 and not any(v for k, v in x.items() if k != "replays")
    if "switch" in records:
        run = records["switch"]
        op = records["both"]
        assert bus == run["board"]
        assert m["files"]["both.json"] == run["proof"]
        assert set(run["ids"]) <= set(op["args"]["variants"])
        assert set(op["args"]["keys"]) == {8192, 16384, 24576, 32768}
        assert set(op["args"]["dtypes"]) == {"fp16", "bf16"}
        assert analyze(run) == run["summary"]
    if "recheck" in records:
        r = records["recheck"]
        assert r["graph"] == "FULL_DECODE_ONLY" and r["replays"] == 127
        assert list(r["hits"].values()) == [48] * 4 and r["variant"] == 1119
        assert r["source"] == m["source"] and records["fixed"]["device"] == bus
        assert records["receipt"]["proof"]["sha256"] == m["files"]["both.json"]
        prof = records["profile"]
        assert prof["same_layout_replays"] == prof["graph_count"] == 127
    print(directory.name, m["source"][:12], len(records), "records")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    base = Path(__file__).with_name("next_evidence")
    assert (base / "r0").is_dir()
    for x in sorted(base.iterdir()):
        if x.is_dir():
            check(x)
