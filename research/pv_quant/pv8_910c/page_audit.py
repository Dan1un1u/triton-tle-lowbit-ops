"""Retain the old three-page metadata and API except for the tagged tail binary."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import audit
import pack_results as pack
from threshold_replay import EXTRA

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "diagnostics" / "phase_live"
TABLES = ("model.csv", "downstream.csv", "downstream_layers.csv.gz")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_config(d, full=True):
    earlier = pack.read(BASE / "evidence_3" / "run.json")
    for k in (
        "board",
        "dies",
        "model",
        "vllm",
        "graph",
        "warmups",
        "outer",
        "inner_query",
        "output_tokens",
        "tp",
        "host",
        "swiglu",
        "input_sha256",
        "checkpoint_index_sha256",
        "trajectory_sha256",
        "center_sha256",
    ):
        assert d[k] == earlier[k], k
    assert d["binaries"] == earlier["binaries"] | {"pv8_32": EXTRA["page3"]}
    if full:
        assert d["benchmark"] == earlier["benchmark"]
        for k in ("checkpoint_index_sha256", "trajectory_sha256"):
            assert d["bf16"][k] == earlier["bf16"][k]


def timing(path, out):
    from argparse import Namespace

    x = pack.read(path)
    assert x["completed"] and not x["pv"].get("depth_policy")
    assert x["pv"]["layers"] == list(range(48)) and x["pv"]["no_expand"]
    assert not x["pv"]["capture"]
    out.mkdir(parents=True, exist_ok=False)
    c = pack.full_model(x, Namespace(out=out))
    check_config(c, full=False)
    return c, pack.bins(x)


def build(a):
    cfg, bins = timing(a.time, a.out)
    pack.tasks(a, cfg, bins)
    check_config(cfg)
    cfg["tables"] = {n: sha(a.out / n) for n in TABLES}
    cfg["record_sha256"] = [sha(f) for f in (a.time, a.manifest, a.bf16, *a.tasks)]
    with (a.out / "run.json").open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(cfg, indent=2, allow_nan=False) + "\n")


def verify(out):
    cfg = pack.read(out / "run.json")
    check_config(cfg)
    assert len(cfg["record_sha256"]) == len(set(cfg["record_sha256"])) == 10
    assert cfg["tables"] == {n: sha(out / n) for n in TABLES}
    known = audit.rows(BASE / "diagnostics" / "mixed" / "downstream.csv")
    rows = audit.rows(out / "downstream.csv")
    assert len(rows) == len(known)
    for old, new in zip(known, rows, strict=True):
        for k in ("item", "index", "block", "origin_tokens", "bf16", "bf16_no_choice"):
            assert old[k] == new[k], k
    return {"timing": audit.check_model(out, cfg), "tasks": audit.check_tasks(out, cfg)}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--time", type=Path)
    p.add_argument("--bf16", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--tasks", type=Path, nargs=7)
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args()
    if any((a.time, a.bf16, a.manifest, a.tasks)):
        if not all((a.time, a.bf16, a.manifest, a.tasks)):
            p.error("Provide all inputs for export")
        build(a)
    print(json.dumps(verify(a.out), allow_nan=False))
