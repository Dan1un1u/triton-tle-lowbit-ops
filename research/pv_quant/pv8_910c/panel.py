"""Replay exported vLLM layers and optionally time the per-case device graphs."""

import sys
from hashlib import sha256
from pathlib import Path

import torch

from center_runtime import Center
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
    assert CFG["names"] == ["pv8"] and list(bins) == [BASELINE, "pv8"]
    modes = list(bins)
    buffers = {name: torch.empty_like(replay.q) for name in modes}
    center = Center(packed[1], scales[1], CFG["contexts"][0])
    link = PagedInt8PVLink(shared.links["pv8"], center.storage, scales[1])
    center.bind(link, wide=CFG["wide"])
    shared.links["pv8"] = link

    def run(n, ctx):
        if n == BASELINE:
            shared.prepare_value(packed[1], scales[1])
        else:
            center.prepare(ctx)
            center.write(0, 16384 if ctx == 16384 else 32768)
        shared.attend(packed, scales, ctx, buffers[n], n, observe=True)

    calls = {}
    flags = {}
    report = {"sha256": shas, "config": CFG, "records": [], "completed": False}
    ix = (
        torch.arange(8192)
        if CFG.get("export_all")
        else torch.cat([torch.arange(i, i + 64) for i in (0, 4096, 8128)])
    )
    cases = CFG.get("cases") or [(r, l) for l in range(48) for r in CFG["ranks"]]
    for rank, layer in cases:
        path = Path(f"/live/pv-r{rank}")
        d = read(path / f"cache-{layer}.pt")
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
            candidate_rows = None
            matched_flags = None
            for n in modes:
                calls[ctx][n]()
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
                metric = rec["metrics"][n] = compare(actual, row["bf"])
                metric["rejects"] = int((~mask.all(1)).sum())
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
                if CFG["export"]:
                    sample[n] = actual[ix]
            if CFG.get("panel_rounds"):
                # Each individual graph here rebuilds its own whole 32K V stage.
                # This isolates one context. Never sum these as the model latency,
                # where 24K and 32K reuse the same prepared V.
                rec["panel_ms"] = graph_samples(calls[ctx], CFG["panel_rounds"])
                assert buffers[BASELINE].cpu().equal(row["bf"])
                for name, y in sample.items():
                    assert buffers[name].cpu()[ix].equal(y)
            if sample:
                assert candidate_rows is not None
                torch.save(
                    {
                        "indices": ix,
                        "outputs": sample,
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
            save(out, report)
    report["completed"] = True
    save(out, report)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
