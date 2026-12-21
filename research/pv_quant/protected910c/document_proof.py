"""Same-input audits along frozen or candidate trajectories. No task answers are scored."""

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


def paired_mixed(ref, alternate, frozen, flags, binary, layer, context):
    """One extra mixed-PV call on exactly the protected layer's state."""
    common = ~frozen.all(1) & ~flags.all(1)
    rows = common.view(8, 128).T.repeat_interleave(64, 0).repeat_interleave(2, 1)
    d, n, exact, delta = measure(ref, alternate, rows, layer == 45 and context == 24576)
    return {
        "layer": layer,
        "context": context,
        "sha256": binary,
        "cpu_l2_delta": delta,
        "rejection_exact": exact,
        "flag_diff": int((flags != frozen).sum()),
        "routes": routing(frozen, flags, d, n),
        "rejects": int((~flags.all(1)).sum()),
        "l2": float((d.sum() / n.sum()).sqrt()),
        "sq_error": float(d.sum()),
        "sq_norm": float(n.sum()),
        "heads": (d.sum(0) / n.sum(0).clamp_min(1e-30)).sqrt().tolist(),
        "max_row": float((d / n.clamp_min(1e-30)).max().sqrt()),
        "p99": float((d / n.clamp_min(1e-30)).sqrt().quantile(0.99)),
    }


def paired_check(x, cfg):
    paired = bool(cfg.get("pair_protection") and x["layer"] in cfg["float_layers"])
    assert ("mixed_control" in x) == paired
    if not paired:
        return
    assert cfg["route_audit"] and cfg["outer_eight"]
    p = x["mixed_control"]
    for k in ("layer", "context"):
        assert p[k] == x[k]
    key = "mid_sha" if x["context"] == 16384 else "sha"
    assert p["sha256"] == cfg[key] != cfg["inner_" + key]
    assert math.isclose(p["sq_norm"], x["sq_norm"], rel_tol=2e-6)
    assert p["sq_error"] >= 0 and math.isclose(
        p["l2"], math.sqrt(p["sq_error"] / p["sq_norm"]), rel_tol=2e-5, abs_tol=1e-7
    )
    assert len(p["heads"]) == 16 and all(math.isfinite(v) for v in p["heads"])
    assert p["routes"]["frozen_rejects"] == x["routes"]["frozen_rejects"]
    check_routes(p)
    if p["rejects"] or p["l2"] >= 0.008001 or max(p["heads"]) >= 0.009001:
        assert p["cpu_l2_delta"] is not None
    if x["layer"] == 45 and x["context"] == 24576:
        assert p["cpu_l2_delta"] is not None and x["cpu_l2_delta"] is not None


def routing(base, candidate, d, n):
    """Report actual differences on the 64-query, two-head guard units."""
    assert base.shape == candidate.shape and base.shape[0] == 1024
    assert d.shape == n.shape == (8192, 16)
    result = {
        "frozen_rejects": int((~base.all(1)).sum()),
        "bits": base.shape[1],
        "diffs": [],
    }
    for idx in (base != candidate).any(1).nonzero().flatten().tolist():
        pair, block = divmod(idx, 128)
        sl = (slice(64 * block, 64 * (block + 1)), slice(2 * pair, 2 * pair + 2))
        a, b = d[sl], n[sl]
        assert b.sum() > 0
        result["diffs"].append(
            {
                "tile": idx,
                "frozen_ok": base[idx].tolist(),
                "candidate_ok": candidate[idx].tolist(),
                "sq_error": float(a.sum()),
                "sq_norm": float(b.sum()),
                "tile_l2": float((a.sum() / b.sum()).sqrt()),
                "row_max": float((a / b.clamp_min(1e-30)).sqrt().max()),
            }
        )
    return result


def check_routes(x):
    """All accepted and all divergent outputs enter the same full-tensor error."""
    v = x["routes"]
    details = v["diffs"]
    assert v["bits"] > 0 and x["rejection_exact"]
    assert len({p["tile"] for p in details}) == len(details)
    diff = plus = minus = 0
    for record in details:
        assert 0 <= record["tile"] < 1024
        a, b = record["frozen_ok"], record["candidate_ok"]
        assert len(a) == len(b) == v["bits"] and a != b
        assert all(type(bit) is bool for bit in a + b)
        diff += sum(i != j for i, j in zip(a, b))
        assert record["sq_norm"] > 0 and record["sq_error"] >= 0
        assert math.isclose(
            record["tile_l2"],
            math.sqrt(record["sq_error"] / record["sq_norm"]),
            rel_tol=1e-5,
            abs_tol=1e-7,
        )
        if all(a) and not all(b):
            plus += 1
        elif not all(a) and all(b):
            minus += 1
        else:
            assert record["sq_error"] == 0
    assert diff == x["flag_diff"]
    assert v["frozen_rejects"] + plus - minus == x["rejects"]
    if diff:
        assert x["cpu_l2_delta"] is not None
    return plus, minus


def propagate(output, candidate, record, binary):
    """The two measurements finish before output becomes the next layer's input."""
    import torch

    assert output.shape == candidate.shape and output.dtype == candidate.dtype
    assert output.data_ptr() != candidate.data_ptr()
    output.copy_(candidate)
    assert torch.equal(output, candidate)
    record["propagated_sha"] = binary


def _check_worker(r, pv, seen):
    assert r["rank"] in (0, 1) and r["rank"] not in seen and r["mode"] == "shadow"
    seen.add(r["rank"])
    assert len(r["hits"]) == len(r["checks"]) == len(SITES)
    assert {(i, c) for i, c, _ in r["hits"]} == SITES
    assert {(x["layer"], x["context"]) for x in r["checks"]} == SITES
    used = {(x["layer"], x["context"]): x.get("propagated_sha") for x in r["checks"]}
    for layer, context, binary in r["hits"]:
        assert used[layer, context] == (binary if pv.get("candidate_states") else None)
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
    import guard_policy

    guard_policy.checked(cfg)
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
            if cfg.get("route_audit"):
                check_routes(x)
            else:
                assert x["rejection_exact"] and x["flag_diff"] == 0
            if x["rejects"] or x["l2"] >= 0.008001 or max(x["heads"]) >= 0.009001:
                assert x["cpu_l2_delta"] is not None
            paired_check(x, cfg)
            groups[x["context"]].append(dict(x, rank=w["rank"]))
    assert seen == {0, 1}
    out = {k: v for k, v in row.items() if k != "proofs"}
    if cfg.get("vector_trial"):
        import vector_pair

        out["bit_exact_vector_calls"] = vector_pair.check_pair(cfg, row["proofs"])
        if cfg.get("peer_control"):
            out["bit_exact_protected_calls"] = sum(
                "peer_equal" in site
                for worker in row["proofs"]
                for site in worker["checks"]
            )
            assert out["bit_exact_protected_calls"] == 48
    if cfg.get("candidate_states"):
        out["candidate_forwards"] = sum(len(items) for items in groups.values())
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
        if cfg.get("paired_phases"):
            import phase_pair

            out["groups"][str(ctx)]["phase_comparison"] = phase_pair.extract(
                items, cfg, row["case"], ctx
            )
        if cfg.get("route_audit"):
            report = out["groups"][str(ctx)]
            report["flag_differences"] = sum(x["flag_diff"] for x in items)
            report["frozen_fallback_tiles"] = sum(
                x["routes"]["frozen_rejects"] for x in items
            )
            report["different"] = [
                {
                    "at": idx(x),
                    "l2": x["l2"],
                    "extra": check_routes(x)[0],
                    "fewer": check_routes(x)[1],
                    "tiles": x["routes"]["diffs"],
                }
                for x in items
                if x["flag_diff"]
            ]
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


def dataset_size(cfg):
    if "audit_set" not in cfg:
        assert cfg["benchmark"] == "longbench_v2_32k"
        return DOCS
    assert cfg["all_documents"] and cfg["outer_eight"] and cfg["route_audit"]
    if cfg["audit_set"] == "format":
        import format_stress

        assert cfg["benchmark"] == format_stress.FORMAT
        return format_stress.TOTAL
    if cfg["audit_set"] == "retrieval":
        assert cfg["benchmark"] == "retrieval"
        return 216
    from continuation import FORMAT

    assert cfg["audit_set"] == "source" and cfg["benchmark"] == FORMAT
    return 344


def prompt_digests(cfg, manifest):
    from longbench import DATA, TEMPLATE

    length = dataset_size(cfg)
    if cfg.get("audit_set") == "format":
        import format_stress

        return format_stress.check(manifest)
    if cfg.get("audit_set") == "retrieval":
        runs = manifest["retrieval"]
        assert manifest["completed"] and [x["case"] for x in runs] == list(
            range(length)
        )
        return [x["input_token_sha256"] for x in runs]
    assert manifest["data"] == DATA
    if cfg.get("audit_set") == "source":
        assert manifest["format"] == cfg["benchmark"]
        return [x["prompt"] for x in manifest["rows"]]
    assert manifest["template"] == TEMPLATE
    return [x["sha256"] for x in manifest["rows"]]


def summary(data, manifest):
    rows = data["document_checks"]
    cfg = data["pv"]
    length = dataset_size(cfg)
    expected = prompt_digests(cfg, manifest)
    assert data["documents_completed"] and data["shadow_only"] and not data["samples"]
    assert cfg["all_documents"] and cfg["documents"] == list(range(length))
    assert len(rows) == len(expected) == length
    assert len({r["sha256"] for r in rows}) == length
    for i, row in enumerate(rows):
        assert row["case"] == i and row["input_token_sha256"] == expected[i]
        assert row["graph_replays"] == 127
        assert set(row["groups"]) == {str(c) for c in CONTEXTS}
    answer = {"prompts": len(rows)}
    if cfg.get("candidate_states"):
        assert (
            cfg["outer_eight"] and cfg["route_audit"] and not cfg.get("pair_protection")
        )
        assert all(r["candidate_forwards"] == 288 for r in rows)
        answer["candidate_forwards"] = sum(r["candidate_forwards"] for r in rows)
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
        if cfg.get("route_audit"):
            affected = [q for p in parts for q in p["different"]]
            extra = sum(q["extra"] for q in affected)
            fewer = sum(q["fewer"] for q in affected)
            old = sum(p["frozen_fallback_tiles"] for p in parts)
            assert old + extra - fewer == answer[key]["fallback_tiles"]
            answer[key]["routing"] = {
                "affected_outputs": len(affected),
                "different_outputs": sum(q["extra"] + q["fewer"] > 0 for q in affected),
                "flag_differences": sum(p["flag_differences"] for p in parts),
                "frozen_fallback_tiles": old,
                "extra": extra,
                "fewer": fewer,
                "tile_count": answer[key]["n"] * 1024,
                "worst_changed_tile_pct": 100
                * max((a["tile_l2"] for q in affected for a in q["tiles"]), default=0),
                "worst_affected_output_pct": 100
                * max((q["l2"] for q in affected), default=0),
                "strict_flags_match": not affected,
            }
    return answer


def verify_raw(path):
    data = json.loads(path.read_bytes())
    assert data["documents_completed"] and len(data["document_checks"]) == dataset_size(
        data["pv"]
    )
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
