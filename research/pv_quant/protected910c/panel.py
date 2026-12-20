"""Replay exported vLLM layers and optionally time the per-case device graphs."""

import sys
from hashlib import sha256
from pathlib import Path

import torch

from raw_value import pack_raw_bf16
from sweep_device import (
    BASELINE,
    BASELINE_SHA,
    CFG,
    F16_SHA,
    PINS,
    ROOT,
    PagedInt8PVLink,
    Replay,
    SharedNZPrefill,
    capture,
    graph_samples,
    save,
)


def read(p):
    return torch.load(p, map_location="cpu", mmap=True, weights_only=True)


def compare(pred, ref):
    d = (pred.float() - ref.float()).square().sum(-1)
    n = ref.float().square().sum(-1)
    e = d / n.clamp_min(1e-30)
    err = float((d.sum() / n.sum()).sqrt())
    assert err >= 0 and err < 1e9
    return {
        "l2": err,
        "sq_error": float(d.sum()),
        "sq_norm": float(n.sum()),
        "max_row": float(e.max().sqrt()),
        "p99": float(e.quantile(0.99).sqrt()),
        "heads": (d.sum(0) / n.sum(0).clamp_min(1e-30)).sqrt().tolist(),
    }


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    assert torch.npu.device_count() == 1
    from center_runtime import Center

    replay = Replay(Path("/real-fixtures"), 0, out.parent)
    assert replay.sha == PINS[0]
    device = replay.q.device
    bins = {BASELINE: Path(f"/shared-scalar/shared-{BASELINE}.o")}
    if CFG["wide"]:
        bins["f16"] = Path("/shared-scalar/shared-f16.o")
        assert sha256(bins["f16"].read_bytes()).hexdigest() == F16_SHA
    bins.update({n: ROOT / (n + ".o") for n in CFG["names"]})
    shas = {name: sha256(path.read_bytes()).hexdigest() for name, path in bins.items()}
    assert shas[BASELINE] == BASELINE_SHA
    shared = SharedNZPrefill(replay.module, device, out.parent / "layers", bins)
    packed = tuple(
        torch.zeros((65, 2, 4, 512, 32), device=device, dtype=torch.int8)
        for _ in range(2)
    )
    scales = tuple(
        torch.ones((2, 128), device=device, dtype=torch.bfloat16) for _ in range(2)
    )
    live_values = torch.zeros((32768, 2, 128), device=device, dtype=torch.bfloat16)
    centers = {}
    modes = list(bins)
    if CFG.get("raw_control"):
        assert "f16" in bins
        modes.append("raw16")
        shas["raw16"] = shas["f16"]
    buffers = {n: torch.empty_like(replay.q) for n in modes}
    for n in CFG["names"]:
        if n == "deep":
            assert (
                CFG["fixed_control"] == shas[n]
                and CFG["contexts"] == [32768]
                and not CFG["wide"]
            )
            shared.links[n] = PagedInt8PVLink(shared.links[n], packed[1], scales[1])
            continue
        c = centers[n] = Center(packed[1], scales[1], live_values)
        if CFG.get("thresholds"):
            import phase_pages

            phase_pages.deploy(CFG, n, c)
        link = PagedInt8PVLink(shared.links[n], c.storage, scales[1])
        c.bind(link, wide=CFG["wide"])
        shared.links[n] = link

    def run(n, ctx):
        if n == "raw16":
            pack_raw_bf16[(2048,)](
                live_values, shared.values_bf16, num_warps=4, multibuffer=False
            )
        elif n == "cached8":
            from center_runtime import Center as CachedCenter

            CachedCenter.prepare(centers["pv8"])
            CachedCenter.write(centers["pv8"], 0)
        elif n == "deep":
            assert ctx == 32768 and CFG["fixed_control"]
        elif n not in CFG["names"]:
            shared.prepare_value(packed[1], scales[1])
        else:
            centers[n].prepare()
            centers[n].write(0)
        mode = {"raw16": "f16", "cached8": "pv8"}.get(n, n)
        shared.attend(packed, scales, ctx, buffers[n], mode, observe=True)

    calls = {}
    flags = {}
    report = {"sha256": shas, "config": CFG, "records": [], "completed": False}
    ix = (
        torch.arange(8192)
        if CFG.get("export_all")
        else torch.cat([torch.arange(i, i + 64) for i in (0, 4096, 8128)])
    )
    cases = CFG.get("cases") or [(r, l) for l in range(48) for r in CFG["ranks"]]
    jobs = [
        (number, capture_path, rank, layer)
        for number, capture_path in enumerate(
            [CFG["panel"], *CFG.get("extra_panels", [])]
        )
        for rank, layer in cases
    ]
    reports = {0: report}
    for number, capture_path, rank, layer in jobs:
        file = out if not number else out.with_name(f"extra-{number}.json")
        if number not in reports:
            reports[number] = {
                "sha256": shas,
                "config": dict(
                    CFG,
                    panel=capture_path,
                    export=False,
                    export_all=False,
                    panel_rounds=0,
                ),
                "records": [],
                "completed": False,
            }
        report = reports[number]
        path = Path(f"/live{number}/pv-r{rank}")
        d = read(path / f"cache-{layer}.pt")
        live_values.copy_(read(path / f"value-{layer}.pt"))
        for i, k in enumerate(["k", "v"]):
            packed[i][:64].copy_(d[k])
            scales[i].copy_(d["s" + k])
        for ctx in CFG["contexts"]:
            row = read(path / f"rows-{layer}-{ctx}.pt")
            if "index" in row and not CFG.get("export_all"):
                ix = (
                    row["index"]
                    if row["index"].numel() == 192
                    else torch.arange(192) * 8191 // 191
                )
            shared.query.codes.copy_(row["qc"])
            shared.query.scales.copy_(row["qs"])
            shared.handoff_scale.copy_(row["qs"] * 8.0)
            rec = {"rank": rank, "layer": layer, "context": ctx, "metrics": {}}
            report["records"].append(rec)
            if ctx not in calls:
                calls[ctx] = {}
                for n in modes:
                    run(n, ctx)
                    calls[ctx][n] = capture(lambda n=n, ctx=ctx: run(n, ctx))
                    flags[ctx, n] = shared.reject_flags
            sample = {}
            advance = {}
            candidate_rows = None
            matched_flags = None
            for n in modes:
                calls[ctx][n]()
                if n == "raw16":
                    expect = (
                        live_values.view(256, 128, 2, 8, 16)
                        .permute(0, 2, 3, 1, 4)
                        .contiguous()
                    )
                    assert torch.equal(shared.values_bf16, expect)
                actual = buffers[n].cpu()
                mask = flags[ctx, n].cpu().bool()
                if n == BASELINE:
                    ref_flags = mask
                    matched_flags = mask
                    matched_output = actual
                    rec["bitwise"] = row["bf"].equal(actual)
                    if not rec["bitwise"]:
                        rec["baseline_diff"] = compare(actual, row["bf"])
                        raise AssertionError(rec)
                    continue
                if n == "f16":
                    matched_flags = mask
                    matched_output = actual
                metric = rec["metrics"][n] = compare(actual, row["bf"])
                metric["rejects"] = int((~mask.all(1)).sum())
                if CFG.get("advance_tiles"):
                    if n in ("pv8", "inner16"):
                        advance[n] = actual, mask
                    if n in ("prior8", "prior16"):
                        key = "pv8" if n == "prior8" else "inner16"
                        y, f = advance[key]
                        same = actual.view(torch.uint8).equal(
                            y.view(torch.uint8)
                        ) and mask.equal(f)
                        rec["metrics"][key]["same_v2"] = same
                        assert same, (rank, ctx, layer, n)
                if n == CFG.get("panel_trial"):
                    # Same replay, updated scheduling only. Check bytes and
                    # routes for every layer, even those guarded in production.
                    original, flags_original = advance["pv8"]
                    assert torch.isfinite(actual).all()
                    assert torch.equal(
                        actual.view(torch.int16), original.view(torch.int16)
                    )
                    assert torch.equal(mask, flags_original)
                    metric["same_orbit"] = True
                metric["flag_diff"] = int((ref_flags != mask).sum())
                rows = (
                    (~mask.all(1))
                    .view(8, 128)
                    .T.repeat_interleave(64, 0)
                    .repeat_interleave(2, 1)
                )
                frozen_rows = (
                    (~ref_flags.all(1))
                    .view(8, 128)
                    .T.repeat_interleave(64, 0)
                    .repeat_interleave(2, 1)
                )
                matched = (
                    (~matched_flags.all(1))
                    .view(8, 128)
                    .T.repeat_interleave(64, 0)
                    .repeat_interleave(2, 1)
                )
                metric["matched_diff"] = int((mask != matched_flags).sum())
                if n == "pv8":
                    candidate_rows = rows
                if n in ("raw16", "cached8", "floor8"):
                    assert metric["matched_diff"] == 0
                metric["matched_exact"] = actual[matched & rows].equal(
                    matched_output[matched & rows]
                )
                assert metric["matched_exact"]
                common = rows & frozen_rows
                metric["frozen_rejects"] = int((~ref_flags.all(1)).sum())
                metric["common_fallback_exact"] = actual[common].equal(
                    row["bf"][common]
                )
                metric["route_diff"] = int((rows != frozen_rows).sum())
                assert metric["common_fallback_exact"]
                if CFG["export"] and not number:
                    sample[n] = actual[ix]
            if CFG.get("panel_rounds") and not number:
                # Each individual graph here rebuilds its own whole 32K V stage.
                # This isolates one context. Never sum these as the model latency,
                # where one V stage is shared by all three post-8K contexts.
                rec["panel_ms"] = graph_samples(calls[ctx], CFG["panel_rounds"])
                assert buffers[BASELINE].cpu().equal(row["bf"])
                for name, y in sample.items():
                    assert buffers[name].cpu()[ix].equal(y)
            if sample:
                assert candidate_rows is not None
                if trial := CFG.get("panel_trial"):
                    from guard_policy import OUTER_EIGHT

                    active = "inner16" if layer in OUTER_EIGHT else trial
                    sample = {active: sample[active]}
                torch.save(
                    {
                        "indices": ix,
                        # Graph repeats above still compare all control outputs.
                        # Retain the two independent reference arms, not five
                        # additional copies of each 32 MiB diagnostic output.
                        "outputs": (
                            {k: sample[k] for k in ("pv8", "inner16")}
                            if CFG.get("phase_controls")
                            else sample
                        ),
                        "wide": CFG["wide"],
                        "fallback": candidate_rows[ix],
                        "matched_fallback": matched[ix],
                        "c8_fallback": frozen_rows[ix],
                    },
                    out.parent / f"rows-{rank}-{layer}-{ctx}.pt",
                )
            print(
                "REAL",
                rank,
                layer,
                ctx,
                rec["bitwise"],
                [round(100 * x["l2"], 4) for x in rec["metrics"].values()],
                flush=True,
            )
        if layer % 8 == 0:
            save(file, report)
    for number, report in reports.items():
        assert len(report["records"]) == len(cases) * len(CFG["contexts"])
        report["completed"] = True
        save(out if not number else out.with_name(f"extra-{number}.json"), report)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
