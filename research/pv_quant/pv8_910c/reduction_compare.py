"""Check individual elements of archived and alternative A3 reduction traces.

Run with CPU PyTorch in a network-disabled container, mounting each job's
replay directory read-only under /D6, /M, /S, /MS. No inputs are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

KEYS = ("q", "k", "v", "qc", "qs", "kc", "vc", "sk", "sv")


def digest(tensor):
    return hashlib.sha256(
        tensor.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def proof(root, rank):
    rec = torch.load(
        root / f"proof{rank}.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert rec["rank"] == rank and rec["vc"].shape[0] == 32768
    for k in ("s8", "pv8"):
        v = rec["outputs"][k]
        assert (
            v.dtype == torch.bfloat16
            and v.shape == (8192, 16, 128)
            and v.isfinite().all()
        )
    return rec


def compare(roots):
    meta = {k: json.loads((p / "report.json").read_bytes()) for k, p in roots.items()}
    assert all(v["completed"] for v in meta.values())
    out = {"artifacts": {k: m["sha256"] for k, m in meta.items()}, "ranks": []}
    for rank in (0, 1):
        refs = {k: proof(p, rank) for k, p in roots.items()}
        base = refs["D6"]
        rows = {}
        for k, v in refs.items():
            assert all(base[n].equal(v[n]) for n in KEYS)
            assert base["outputs"]["s8"].equal(v["outputs"]["s8"])
            assert base["centers"]["pv8"].equal(v["centers"]["pv8"])
            target = v["outputs"]["pv8"]
            original = base["outputs"]["pv8"]
            err = (target.float() - original.float()).square().sum(dtype=torch.float64)
            norm = original.float().square().sum(dtype=torch.float64)
            rows[k] = {
                "changed": int((target != original).sum()),
                "output": digest(target),
                "l2": float((err / norm).sqrt()),
            }
        out["ranks"].append({"frozen": digest(base["outputs"]["s8"]), "results": rows})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    roots = {p.name: p for p in a.runs}
    assert set(roots) == {"D6", "M", "S", "MS"} and len(a.runs) == 4
    torch.set_num_threads(2)
    print(json.dumps(compare(roots), indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    main()
