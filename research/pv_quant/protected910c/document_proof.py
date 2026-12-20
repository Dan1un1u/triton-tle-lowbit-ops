"""Per-layer, fixed-state audit of all 32K task prompts. No model answers are scored here."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

CONTEXTS = (16384, 24576, 32768)
LAYERS = 48
SITES = {(i, c) for i in range(LAYERS) for c in CONTEXTS}
DOCS = 387
LIMIT = 0.01


def _energy(a, b):
    a, b = a.float(), b.float()
    return (a - b).square().sum(-1), a.square().sum(-1)


def measure(ref, pred, selected, calibrate):
    """Full unrounded per-row sums. Recompute on CPU for control, fallback or large errors."""
    import torch

    assert ref.shape == pred.shape == (8192, 16, 128)
    assert ref.dtype == pred.dtype == torch.bfloat16
    assert ref.device == pred.device
    assert selected.shape == ref.shape[:2] and selected.dtype == torch.bool
    assert selected.device.type == "cpu"
    with torch.no_grad():
        # Bound the temporary memory used by FP32 casts in the live worker.
        d, n = _energy(ref[:4096], pred[:4096])
        d2, n2 = _energy(ref[4096:], pred[4096:])
        d = torch.cat((d, d2)).cpu()
        n = torch.cat((n, n2)).cpu()
        assert torch.isfinite(d).all() and torch.isfinite(n).all()
        assert n.sum() > 0
        direct = bool(
            calibrate
            or selected.any()
            or d.sum() >= 0.008**2 * n.sum()
            or (d.sum(0) >= 0.009**2 * n.sum(0)).any()
        )
        exact = True
        difference = None
        if direct:
            a, b = ref.detach().cpu(), pred.detach().cpu()
            if selected.any():
                exact = a[selected].equal(b[selected])
            dc, nc = _energy(a, b)
            assert torch.allclose(dc, d, rtol=5e-5, atol=0)
            assert torch.allclose(nc, n, rtol=5e-5, atol=0)
            difference = abs(
                float((d.sum() / n.sum()).sqrt()) - float((dc.sum() / nc.sum()).sqrt())
            )
            assert difference < 1e-6
            d, n = dc, nc
    return d, n, exact, difference


def _check_worker(r, pv, seen):
    assert r["rank"] in (0, 1) and r["rank"] not in seen and r["mode"] == "shadow"
    seen.add(r["rank"])
    assert len(r["hits"]) == len(r["checks"]) == len(SITES)
    assert {(i, c) for i, c, _ in r["hits"]} == SITES
    assert {(x["layer"], x["context"]) for x in r["checks"]} == SITES
    for layer, context, binary in r["hits"]:
        key = "mid_sha" if context == 16384 else "sha"
        if layer in pv["float_layers"]:
            key = "inner_" + key
        assert binary == pv[key]


def _energy_totals(items):
    return {
        "sq_error": math.fsum(x["sq_error"] for x in items),
        "sq_norm": math.fsum(x["sq_norm"] for x in items),
    }


def digest_case(row, cfg):
    assert cfg["all_documents"] and cfg["shadow_guard"] and cfg["no_expand"]
    assert cfg["float_layers"] == [0, 1, 42, 43]
    assert row["graph_replays"] == 127
    assert len(row["proofs"]) == 2
    seen = set()
    groups = {ctx: [] for ctx in CONTEXTS}
    for w in row["proofs"]:
        _check_worker(w, cfg, seen)
        for x in w["checks"]:
            assert x["sq_norm"] > 0 and x["sq_error"] >= 0
            assert math.isclose(
                x["l2"],
                math.sqrt(x["sq_error"] / x["sq_norm"]),
                rel_tol=2e-5,
                abs_tol=1e-7,
            )
            assert len(x["heads"]) == 16 and all(math.isfinite(h) for h in x["heads"])
            assert x["rejection_exact"] and x["flag_diff"] == 0
            if x["rejects"] or x["l2"] >= 0.008001 or max(x["heads"]) >= 0.009001:
                assert x["cpu_l2_delta"] is not None
            groups[x["context"]].append(dict(x, rank=w["rank"]))
    assert seen == {0, 1}
    out = {k: v for k, v in row.items() if k != "proofs"}
    out["groups"] = {}
    for ctx, items in groups.items():
        assert len(items) == 96
        worst = max(items, key=lambda x: x["l2"])
        highest = max(items, key=lambda x: max(x["heads"]))

        def idx(x):
            return [row["case"], x["rank"], x["layer"]]

        out["groups"][str(ctx)] = dict(
            **_energy_totals(items),
            n=len(items),
            max_l2=worst["l2"],
            worst=idx(worst),
            max_head=max(highest["heads"]),
            worst_head=idx(highest) + [highest["heads"].index(max(highest["heads"]))],
            max_row=max(x["max_row"] for x in items),
            fallback_tiles=sum(x["rejects"] for x in items),
            over=[idx(x) for x in items if x["l2"] >= LIMIT],
            heads_over=sum(h >= LIMIT for x in items for h in x["heads"]),
            cpu_checks=sum(x["cpu_l2_delta"] is not None for x in items),
            max_delta=max((x["cpu_l2_delta"] or 0) for x in items),
        )
    return out


def store(output, row, cfg):
    """Large worker records remain next to the run on the server."""
    directory = Path(output).parent / "document-evidence"
    directory.mkdir(exist_ok=True, mode=0o700)
    record = digest_case(row, cfg)
    raw = json.dumps(row, separators=(",", ":"), allow_nan=False).encode()
    with (directory / f"{row['case']:03d}.json").open("xb") as stream:
        stream.write(raw)
    record["sha256"] = sha256(raw).hexdigest()
    return record


def summary(data, manifest):
    from longbench import DATA, TEMPLATE

    assert manifest["data"] == DATA and manifest["template"] == TEMPLATE
    rows = data["document_checks"]
    cfg = data["pv"]
    assert data["documents_completed"] and data["shadow_only"] and not data["samples"]
    assert cfg["benchmark"] == "longbench_v2_32k" and cfg["all_documents"]
    assert (
        cfg["documents"] == list(range(DOCS))
        and len(rows) == len(manifest["rows"]) == DOCS
    )
    assert len({r["sha256"] for r in rows}) == DOCS
    for i, row in enumerate(rows):
        assert (
            row["case"] == i
            and row["input_token_sha256"] == manifest["rows"][i]["sha256"]
        )
        assert row["graph_replays"] == 127
        assert set(row["groups"]) == {str(c) for c in CONTEXTS}
    answer = {"prompts": len(rows)}
    for ctx in CONTEXTS:
        key = str(ctx)
        parts = [r["groups"][key] for r in rows]
        assert all(x["n"] == 96 and x["max_delta"] < 1e-6 for x in parts)
        totals = _energy_totals(parts)
        worst = max(parts, key=lambda x: x["max_l2"])
        h = max(parts, key=lambda x: x["max_head"])
        answer[key] = {
            "n": sum(x["n"] for x in parts),
            "global_pct": 100 * math.sqrt(totals["sq_error"] / totals["sq_norm"]),
            "worst_pct": 100 * worst["max_l2"],
            "worst": worst["worst"],
            "over_budget": sum(len(x["over"]) for x in parts),
            "worst_head_pct": 100 * h["max_head"],
            "worst_head": h["worst_head"],
            "heads_over_budget": sum(x["heads_over"] for x in parts),
            "worst_row_pct": 100 * max(x["max_row"] for x in parts),
            "fallback_tiles": sum(x["fallback_tiles"] for x in parts),
            "cpu_checks": sum(x["cpu_checks"] for x in parts),
            "max_cpu_l2_delta": max(x["max_delta"] for x in parts),
        }
    return answer


def verify_raw(path):
    data = json.loads(path.read_bytes())
    assert data["documents_completed"] and len(data["document_checks"]) == DOCS
    for i, rec in enumerate(data["document_checks"]):
        assert rec["case"] == i
        raw = (path.parent / "document-evidence" / f"{i:03d}.json").read_bytes()
        result = digest_case(json.loads(raw), data["pv"])
        assert {**result, "sha256": sha256(raw).hexdigest()} == rec
    return len(data["document_checks"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python assertions.")
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    path = parser.parse_args().report
    print("Verified full per-layer evidence for", verify_raw(path), "requests.")
