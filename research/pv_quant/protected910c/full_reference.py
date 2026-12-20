"""Full PyTorch verification of real aligned C8 page replays, CPU only.

Use one small block of query rows at a time. Each worker owns one case at a time.
"""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import torch

import guard_policy
from contract import (
    guarded_reference,
    score_reference,
)


def load(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def norm(a, b):
    d = (a - b).square().sum(-1)
    n = b.square().sum(-1)
    r = (d / n.clamp_min(1e-30)).sqrt()
    assert torch.isfinite(r).all() and n.sum() > 0
    return {
        "l2": float((d.sum() / n.sum()).sqrt()),
        "sq_error": float(d.sum()),
        "sq_norm": float(n.sum()),
        "p99": float(r.quantile(0.99)),
        "max_row": float(r.max()),
    }


def init(workers, threads, offset, step):
    os.nice(15)
    # Respect the existing cpuset. Keep each worker on one NUMA node if possible.
    import multiprocessing

    nb = multiprocessing.current_process()._identity[0] - 1
    allowed = set(os.sched_getaffinity(0))
    if len(allowed) >= workers * threads:
        stride = len(allowed) // workers
        start = (nb % workers) * stride + offset
        assigned = sorted(allowed)[start : start + threads * step : step]
        assert len(assigned) == threads
        os.sched_setaffinity(0, assigned)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(threads)


@torch.inference_mode()
def case(job):
    args, item = job
    rank, layer, ctx = (item[k] for k in ("rank", "layer", "context"))
    stamp = time.monotonic()
    path = args.data / f"pv-r{rank}"
    panel = load(args.panel / f"rows-{rank}-{layer}-{ctx}.pt")
    index = panel["indices"]
    assert index.numel() >= 192 and torch.unique(index).numel() == index.numel()
    if not args.partial:
        assert index.equal(torch.arange(8192))
    arm = (
        "inner16"
        if args.guard and layer in guard_policy.select(args.outer_eight)
        else args.mixed
    )
    if args.guard:
        # The panel stores one fallback mask. It can be shared only after verifying
        # that both candidates and the frozen execution took identical branches.
        assert not args.partial and item["bitwise"]
        if args.mixed != "pv8":
            assert set(panel["outputs"]) == {arm}
            assert item["metrics"][args.mixed]["same_orbit"]
        for which in ("inner16", "pv8", args.mixed):
            metric = item["metrics"][which]
            assert not metric["flag_diff"] and metric["common_fallback_exact"]
        assert torch.equal(panel["fallback"], panel["c8_fallback"])
    observed = panel["outputs"][arm].float()
    cache = load(path / f"cache-{layer}.pt")
    v0 = load(path / f"value-{layer}.pt")
    row = load(path / f"rows-{layer}-{ctx}.pt")
    archived = row["bf"][index].float()
    matched = panel["outputs"].get("f16", archived).float()
    wide = panel["wide"]
    full_reference = "query" in row and (args.partial or row["index"].numel() == 8192)
    if full_reference:
        if row["index"].numel() == 8192:
            assert torch.equal(row["index"], torch.arange(8192))
            post_q = row["query"][index].float()
        else:
            assert torch.equal(row["index"], index)
            post_q = row["query"].float()
        post_k = load(path / f"key-{layer}.pt")
        ideal = torch.empty_like(observed)
    expected = torch.empty_like(observed)
    high = torch.empty_like(observed)
    deq = torch.empty_like(observed)
    positions = torch.arange(ctx)
    row255 = torch.empty_like(observed)
    # Use identical masked scores for the old single-row scheme, the
    # candidate, and an undistorted floating PV. All read the same V codes.
    for group in range(2):

        def flatten(key, group=group):
            return (
                cache[key][: ctx // 512, group]
                .permute(0, 2, 1, 3)
                .contiguous()
                .view(ctx, 128)
                .float()
            )

        k = flatten("k")
        v = flatten("v")
        sv = cache["sv"][group].float()
        raw = v0[:ctx, group].float().contiguous()
        assert torch.isfinite(raw).all() and (sv > 0).all()
        assert (raw / sv).round().clamp(-127, 127).equal(v)
        dequant = (v * sv).bfloat16().float()
        if full_reference:
            post_key = post_k[:ctx, group].float().contiguous()
        for head in range(group * 8, group * 8 + 8):
            q = row["qc"][index, head].float().contiguous()
            for lo in range(0, len(index), args.block):
                sl = slice(lo, lo + args.block)
                ix = index[sl]
                # All integer accumulations are exact in FP32 for D=128.
                visible = ctx - 8192 + ix[:, None]
                size = ((int(ix.max()) + ctx - 8192) // 512 + 1) * 512
                dot = q[sl] @ k[:size].T
                x = score_reference(dot, row["qs"][ix, head, None], wide)
                x.masked_fill_(positions[None, :size] > visible, -torch.inf)
                expected[sl, head], p = guarded_reference(
                    x,
                    dot,
                    row["qs"][ix, head],
                    v[:size],
                    sv,
                    ix + (ctx - size),
                    panel["fallback"][sl, head],
                    panel["matched_fallback"][sl, head],
                    wide,
                    float_inner=(arm == "inner16"),
                    thresholds=args.thresholds,
                )
                high[sl, head] = p @ raw[:size]
                deq[sl, head] = p @ dequant[:size]
                peak = p.amax(-1, True).clamp_min(1e-30)
                row255[sl, head] = (
                    ((p * (255 / peak)).round() @ v[:size]) * (peak / 255) * sv
                )
                if full_reference:
                    fp = (post_q[sl, head].contiguous() @ post_key[:size].T) * (
                        128**-0.5
                    )
                    fp.masked_fill_(positions[None, :size] > visible, -torch.inf)
                    ideal[sl, head] = fp.softmax(1) @ raw[:size]
    assert torch.isfinite(observed).all() and torch.isfinite(expected).all()
    result = {
        "rank": rank,
        "layer": layer,
        "context": ctx,
        "arm": arm,
        "rows": len(index),
        "heads": 16,
        "contract": norm(observed, expected),
        "raw": norm(observed, high),
        "matched_raw": norm(matched, high),
        "fixed": norm(observed, deq),
        "matched_fixed": norm(matched, deq),
        "row255_vs_c8": norm(row255.bfloat16().float(), archived),
        "vs_c8": norm(observed, archived),
        "vs_matched": norm(observed, matched),
        "wide": wide,
        "fallback_rows": int(panel["fallback"].sum()),
        "route_diff": int((panel["fallback"] != panel["c8_fallback"]).sum()),
        "elapsed": time.monotonic() - stamp,
    }
    if args.thresholds != "legacy":
        result["thresholds"] = args.thresholds
        result["threshold_sha256"] = args.threshold_sha256
    if full_reference:
        result.update(
            archive_full=norm(archived, ideal),
            matched_full=norm(matched, ideal),
            full=norm(observed, ideal),
            qk_only=norm(high, ideal),
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--cpu-offset",
        type=int,
        default=0,
        help="Skip cores reserved for a concurrent checker within each CPU partition.",
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--cpu-step",
        type=int,
        choices=(1, 2),
        default=1,
        help="Use 2 only on hosts whose sibling CPU pairs are adjacent.",
    )
    ap.add_argument("--block", type=int, default=96)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--outer-eight", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.outer_eight and not args.guard:
        ap.error("--outer-eight requires --guard")
    if args.cpu_offset < 0 or args.threads < 1 or args.workers < 1:
        ap.error("Invalid CPU placement")
    width = len(os.sched_getaffinity(0)) // args.workers
    if (
        width >= args.threads
        and args.cpu_offset + (args.threads - 1) * args.cpu_step >= width
    ):
        ap.error("Requested CPU placement extends outside an assigned worker partition")
    doc = json.loads((args.panel / "report.json").read_text())
    assert doc["completed"] and "pv8" in doc["sha256"]
    args.mixed = doc["config"].get("panel_trial", "pv8")
    if args.mixed != "pv8":
        assert (
            args.guard
            and args.outer_eight
            and doc["config"]["vector_study"] == [args.mixed]
        )
    args.thresholds = doc["config"].get("thresholds", "legacy")
    args.threshold_sha256 = doc["config"].get("threshold_sha256")
    assert all(a["bitwise"] for a in doc["records"])
    if args.guard:
        assert "inner16" in doc["sha256"] and not args.partial and not args.limit
        assert doc["config"]["mid"] == doc["config"]["wide"]
    args.out.mkdir(parents=True, exist_ok=True)

    def path(k):
        return args.out / f"{k['rank']}-{k['layer']:02d}-{k['context']}.json"

    tasks = doc["records"][: args.limit]
    remaining = [(args, it) for it in tasks if not path(it).is_file()]
    stamp = time.monotonic()
    if remaining:
        with get_context("spawn").Pool(
            args.workers,
            initializer=init,
            initargs=(args.workers, args.threads, args.cpu_offset, args.cpu_step),
        ) as pool:
            for n, v in enumerate(pool.imap_unordered(case, remaining), 1):
                v["binary"] = doc["sha256"][v["arm"]]
                tmp = path(v).with_suffix(".tmp")
                tmp.write_text(json.dumps(v, allow_nan=False) + "\n")
                tmp.replace(path(v))
                print(
                    "REF",
                    n,
                    len(remaining),
                    v["rank"],
                    v["layer"],
                    v["context"],
                    *(
                        round(v[k]["l2"] * 100, 5)
                        for k in ("contract", "matched_raw", "raw")
                    ),
                    round(v["elapsed"], 2),
                    round(time.monotonic() - stamp, 1),
                    flush=True,
                )
    results = [json.loads(path(k).read_text()) for k in tasks]
    for r in results:
        arm = (
            "inner16"
            if args.guard and r["layer"] in guard_policy.select(args.outer_eight)
            else args.mixed
        )
        assert r["binary"] == doc["sha256"][arm] and r.get("arm", "pv8") == arm
        assert r.get("thresholds", "legacy") == args.thresholds
        assert r.get("threshold_sha256") == args.threshold_sha256
    (args.out / "all.json").write_text(json.dumps(results, indent=1) + "\n")
    print("DONE", len(results), flush=True)
    assert all(i["contract"]["l2"] < 0.01 for i in results)
