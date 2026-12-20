"""Repetition stress for the P->PV transition only. No model/task claims.

Copy a real long document's K/V codes for the first p positions of page 32
into every interior position. Q, scales, the first page, the causal mask
and the current page are unchanged. Compare to unquantized P on the same
constructed inputs. No query rows from other tasks are used for selection.
"""

import argparse
import json
import math
from multiprocessing import get_context
from pathlib import Path

from guard_policy import OUTER_EIGHT

NAMES = ("legacy", "rotate", "roll", "orbit")
PERIODS = (0, 16, 18, 32, 64, 128, 512)


def aggregate(rows):
    result = {}
    assert len(rows) == 80
    assert {(r["rank"], r["layer"]) for r in rows} == {
        (i, j) for i in (0, 1) for j in range(48) if j not in OUTER_EIGHT
    }
    assert all(r["indices"] == rows[0]["indices"] for r in rows)
    for p in PERIODS:
        result[str(p)] = {}
        for k in NAMES:
            values = [r["periods"][str(p)] for r in rows]
            assert all(
                math.isfinite(t[k]) and t[k] >= 0 and t["norm"] > 0 for t in values
            )
            l2 = [100 * math.sqrt(t[k] / t["norm"]) for t in values]
            result[str(p)][k] = {
                "global_pct": 100
                * math.sqrt(
                    math.fsum(t[k] for t in values)
                    / math.fsum(t["norm"] for t in values)
                ),
                "max_pct": max(l2),
                "over": sum(x >= 1 for x in l2),
                "n": len(rows),
            }
    return result


def case(job):
    import torch

    from contract import affine_input, reference, score_reference
    from screen_pages import load

    root, rank, layer, samples = job
    base = root / f"pv-r{rank}"
    cache = load(base / f"cache-{layer}.pt")
    row = load(base / f"rows-{layer}-32768.pt")
    idx = torch.linspace(0, 8191, samples).round().long()
    rec = {"rank": rank, "layer": layer, "indices": idx.tolist(), "periods": {}}
    # Work one 512-key terminal page at a time so every sampled query
    # keeps its actual causal page untouched.
    for i in idx:
        pos = i.item() + 24576
        width = (pos // 512 + 1) * 512
        keys = torch.arange(width)
        for g in range(2):
            sl = slice(8 * g, 8 * g + 8)
            q = row["qc"][i, sl].reshape(8, 128).float()
            qs = row["qs"][i, sl].reshape(8, 1).float()
            k, v = (
                cache[t][: width // 512, g]
                .permute(0, 2, 1, 3)
                .reshape(width, 128)
                .float()
                for t in ("k", "v")
            )
            sv = cache["sv"][g].float()
            dot = q @ k.T
            for p in PERIODS:
                t = rec["periods"].setdefault(
                    str(p), dict.fromkeys(["norm", *NAMES], 0.0)
                )
                indices = keys.clone()
                if p:
                    indices[512:-512] = 16384 + (indices[512:-512] - 512) % p
                vv = v.index_select(0, indices)
                dd = dot.index_select(1, indices)
                x = score_reference(dd, qs, False)
                x.masked_fill_(keys[None, :] > pos, -torch.inf)
                a = affine_input(dd, qs, False)
                args = (x, vv, sv, torch.full((8,), pos - width + 8192))
                fp = reference(*args, unscaled=a, first_pages=width // 512)
                t["norm"] += float(fp.double().square().sum())
                for name in NAMES:
                    obs = reference(*args, unscaled=a, thresholds=name)
                    t[name] += float((obs - fp).double().square().sum())
    return rec


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--samples", type=int, default=8)
    a = cli.parse_args()
    header = json.loads((a.panel / "c8-result.json").read_bytes())
    assert (
        header["pv"]["panel_case"] == 184
        and header["config"]["input_kind"] == "longbench-32k-panel"
    )
    jobs = [
        (a.panel, i, l, a.samples)
        for l in range(48)
        if l not in OUTER_EIGHT
        for i in (0, 1)
    ]
    recs = []
    with get_context("spawn").Pool(a.workers) as pool:
        for j, v in enumerate(pool.imap(case, jobs), 1):
            recs.append(v)
            if j % 8 == 0:
                print(j, len(jobs), flush=True)
    report = aggregate(recs)
    with a.out.open("x") as f:
        json.dump(
            {"input": header["pv"]["panel_prompt"], "rows": recs, "summary": report},
            f,
            allow_nan=False,
        )
    print(
        {
            k: {m: round(v["global_pct"], 4) for m, v in row.items()}
            for k, row in report.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
