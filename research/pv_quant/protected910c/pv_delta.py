"""Measure PV-only error between actual outputs at a fixed 910C schedule.

The denominator of the primary comparison is the norm of the FP16-PV
control with the new schedule. Do not subtract two relative L2 values.
"""

import json
import math
from pathlib import Path

import guard_policy

N = 8192 * 16 * 128


def measure(mixed, floating, frozen):
    import torch

    assert frozen.shape == floating.shape == mixed.shape and len(frozen.shape) == 3
    assert frozen.dtype == floating.dtype == mixed.dtype == torch.bfloat16
    assert frozen.device.type == floating.device.type == mixed.device.type == "cpu"

    def squared(x):
        return x.square().sum((0, 2), dtype=torch.float64)

    x, f, c = (z.double() for z in (mixed, floating, frozen))
    change = x - f
    rewrite = f - c
    energy = squared(f)
    assert energy.min().item() > 0
    noise = squared(change)
    return {
        "elements": int(x.numel()),
        "same": int((mixed == floating).sum()),
        "pv_only_sq": float(noise.sum()),
        "float_sq": float(energy.sum()),
        "c8_sq": float(squared(c).sum()),
        "rewrite_sq": float(squared(rewrite).sum()),
        "mixed_sq": float(squared(x - c).sum()),
        "cross": float((change * rewrite).sum()),
        "head_l2": (noise / energy).sqrt().tolist(),
    }


def validate(x, ref):
    assert x["elements"] == N and 0 <= x["same"] <= N
    assert len(x["head_l2"]) == 16
    assert all(math.isfinite(v) and v >= 0 for v in x["head_l2"])
    for key in ("float_sq", "c8_sq", "mixed_sq", "rewrite_sq", "pv_only_sq"):
        assert math.isfinite(x[key]) and x[key] > 0
    assert math.isclose(
        x["mixed_sq"], x["rewrite_sq"] + x["pv_only_sq"] + 2 * x["cross"], rel_tol=1e-9
    )
    for mode, field in (("inner16", "rewrite_sq"), ("pv8", "mixed_sq")):
        rec = ref["metrics"][mode]
        assert ref["bitwise"] and not rec["flag_diff"] and rec["common_fallback_exact"]
        assert math.isclose(rec["sq_norm"], x["c8_sq"], rel_tol=3e-6)
        assert math.isclose(rec["sq_error"], x[field], rel_tol=3e-6)


def compute():
    import torch

    from full_reference import load

    panel = Path("/data")
    d = json.loads((panel / "report.json").read_bytes())
    cfg = d["config"]
    assert d["completed"] and cfg["export_all"] and cfg["advance_tiles"]
    batch = []
    for item in d["records"]:
        rank, layer, ctx = (item[k] for k in ("rank", "layer", "context"))
        saved = load(panel / f"rows-{rank}-{layer}-{ctx}.pt")
        y = saved["outputs"]
        assert torch.equal(saved["indices"], torch.arange(8192))
        assert torch.equal(saved["fallback"], saved["c8_fallback"])
        c = load(Path("/live") / f"pv-r{rank}" / f"rows-{layer}-{ctx}.pt")["bf"]
        assert c.shape == (8192, 16, 128)
        x = measure(y["pv8"], y["inner16"], c)
        validate(x, item)
        batch.append(
            {"rank": rank, "layer": layer, "context": ctx, "hashes": d["sha256"], **x}
        )
        if len(batch) % 16 == 0:
            print("CPU_PV_DELTA", len(batch), flush=True)
    Path("/out/paired.json").write_text(
        json.dumps(batch, allow_nan=False, indent=2) + "\n"
    )


def summary(rows, panel):
    assert panel["completed"] and len(rows) == len(panel["records"])
    all_ids = set()
    for r, t in zip(rows, panel["records"]):
        assert all(r[k] == t[k] for k in ("context", "layer", "rank"))
        assert r["hashes"] == panel["sha256"]
        validate(r, t)
        all_ids.add((r["context"], r["rank"], r["layer"]))
    cfg = panel["config"]
    assert all_ids == {
        (c, h, l) for c in cfg["contexts"] for h in (0, 1) for l in range(48)
    }
    assert len(all_ids) == len(rows)

    def group(records, mask=False):
        use = [
            r for r in records if not mask or r["layer"] not in guard_policy.OUTER_EIGHT
        ]

        def active(k):
            return sum(x[k] for x in use)

        f2 = sum(r["float_sq"] for r in records)
        c2 = sum(r["c8_sq"] for r in records)
        total_change = active("pv_only_sq")
        rewrite = sum(r["rewrite_sq"] for r in records)
        combined = total_change + rewrite + 2 * active("cross")
        worst = max(use, key=lambda r: r["pv_only_sq"] / r["float_sq"])
        return {
            "n": len(records),
            "changed_layers_times_ranks": len(use),
            "vs_same_float_pct": 100 * math.sqrt(total_change / f2),
            "float_vs_c8_pct": 100 * math.sqrt(rewrite / c2),
            "vs_c8_pct": 100 * math.sqrt(combined / c2),
            "worst_pct": 100 * math.sqrt(worst["pv_only_sq"] / worst["float_sq"]),
            "worst_rank_layer": [worst["rank"], worst["layer"]],
            "heads_max_pct": 100 * max(max(r["head_l2"]) for r in use),
            "over_budget": sum(r["pv_only_sq"] >= 1e-4 * r["float_sq"] for r in use),
            "numeric_equal_pct": 100
            * (1 - sum(r["elements"] - r["same"] for r in use) / (N * len(records))),
            "cosine": active("cross") / math.sqrt(total_change * rewrite),
        }

    out = {}
    for c in cfg["contexts"]:
        cases = [r for r in rows if r["context"] == c]
        subset = [r for r in cases if r["layer"] not in guard_policy.OUTER_EIGHT]
        out[str(c)] = {
            "mixed_layers": group(subset),
            "eight_policy": group(cases, True),
            "all_mixed": group(cases),
        }
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required.")
    compute()
