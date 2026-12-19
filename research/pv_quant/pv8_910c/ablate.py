"""Numerical ablations on a full 32K Qwen capture. CPU-only, no speed claims."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def case(job):
    import torch

    from contract import (
        FINE_PAGES,
        center_reference,
        reference,
        score_reference,
        split_codes,
    )
    from full_reference import load, norm

    rank, layer = job
    ctx = 32768
    live = Path("/live") / f"pv-r{rank}"
    row = load(live / f"rows-{layer}-{ctx}.pt")
    cache = load(live / f"cache-{layer}.pt")
    panel = load(Path("/panel") / f"rows-{rank}-{layer}-{ctx}.pt")
    assert panel["indices"].equal(torch.arange(8192))
    # These comparisons do not approximate the fallback. Abort on a mixed trace.
    assert not panel["fallback"].any() and not panel["c8_fallback"].any()
    ix = torch.arange(192) * 8191 // 191
    baseline = row["bf"][ix].float()
    actual = panel["outputs"]["pv8"][ix].float()
    variants = [
        ("page", False, 0, False),
        ("first", True, 0, False),
        ("recent", False, FINE_PAGES, False),
        ("first_recent", True, FINE_PAGES, False),
        ("center", False, 0, True),
        ("no_anchors", False, FINE_PAGES, True),
        ("no_digits", True, 0, True),
        ("all", True, FINE_PAGES, True),
    ]
    outputs = {k: torch.empty_like(actual) for k, _, _, _ in variants}
    # Diagnose V without a quantized P. Keep the original prototype's
    # single anchor and four nearest visible keys in the first control.
    for key in ("ideal", "one_anchor_v", "two_anchor_v"):
        outputs[key] = torch.empty_like(actual)
    mass = torch.zeros((len(ix), 16, 3), dtype=torch.float32)
    positions = torch.arange(ctx)
    for group in (0, 1):

        def unpack(name, group=group):
            return (
                cache[name][:64, group]
                .permute(0, 2, 1, 3)
                .contiguous()
                .view(ctx, 128)
                .float()
            )

        v = unpack("v")
        k = unpack("k")
        sv = cache["sv"][group].float()
        center = center_reference(v, ctx)
        zero = torch.zeros_like(center)
        main, alpha = split_codes(v, center)
        bulk = (main.float() * alpha.repeat_interleave(512, 0) + center) * sv
        untouched = v * sv
        restored = untouched.bfloat16().float()
        delta_page = untouched - bulk
        delta_diag = restored - untouched
        for h in range(8 * group, 8 * group + 8):
            query = row["qc"][ix, h].float().contiguous()
            for a in range(0, len(ix), 32):
                s = slice(a, a + 32)
                loc = ix[s]
                visible = loc + ctx - 8192
                size = ((int(visible.max()) // 512) + 1) * 512
                x = score_reference(
                    query[s] @ k[:size].T, row["qs"][loc, h, None], False
                )
                x.masked_fill_(positions[None, :size] > visible[:, None], -torch.inf)
                p = x.softmax(1)
                outputs["ideal"][s, h] = p @ restored[:size]
                base = p @ bulk[:size] + p[:, :1] * (restored[0] - bulk[0])
                page = visible // 512
                recent = visible[:, None] - torch.arange(4)[None, :]
                diag = p.gather(1, recent) * (recent // 512 == page[:, None])
                base += (diag[:, :, None] * delta_diag[recent]).sum(1)
                mass[s, h, :2] = p[:, :2]
                for j in page.unique().tolist():
                    who = page == j
                    win = slice(j * 512, (j + 1) * 512)
                    base[who] += p[who, win] @ delta_page[win]
                    span = slice((j - FINE_PAGES + 1) * 512, (j + 1) * 512)
                    mass[s, h, 2][who] = p[who, span].sum(1)
                outputs["one_anchor_v"][s, h] = base
                outputs["two_anchor_v"][s, h] = base + p[:, 1:2] * (
                    restored[1] - bulk[1]
                )
                for name, first, additional, shift in variants:
                    outputs[name][s, h] = reference(
                        x,
                        v[:size],
                        sv,
                        center if shift else zero,
                        loc + (ctx - size),
                        keep_first=first,
                        fine_pages=additional,
                    )
    metrics = {name: norm(y, baseline) for name, y in outputs.items()}
    metrics["one_v_only"] = norm(outputs["one_anchor_v"], outputs["ideal"])
    metrics["two_v_only"] = norm(outputs["two_anchor_v"], outputs["ideal"])
    metrics["real_pv8"] = norm(actual, baseline)
    metrics["contract"] = norm(actual, outputs["all"])
    return {
        "rank": rank,
        "layer": layer,
        "rows": len(ix),
        "weights": mass.mean((0, 1)).tolist(),
        "context": ctx,
        "metrics": metrics,
    }


def worker():
    import multiprocessing

    from full_reference import init

    w, t = int(sys.argv[2]), int(sys.argv[3])
    jobs = [(r, l) for l in range(48) for r in range(2)]
    results = []
    with multiprocessing.get_context("spawn").Pool(
        w, initializer=init, initargs=(w, t, 2, 2)
    ) as pool:
        for i, result in enumerate(pool.imap_unordered(case, jobs), 1):
            results.append(result)
            print(
                "ABLATE", i, round(100 * result["metrics"]["all"]["l2"], 4), flush=True
            )
    results.sort(key=lambda v: (v["rank"], v["layer"]))
    assert (
        len(results) == len(jobs)
        and max(v["metrics"]["contract"]["l2"] for v in results) < 0.01
    )
    Path("/out/ablation.json").write_text(json.dumps(results, allow_nan=False) + "\n")


def host():
    from run import HERE, REPLAY, REPORTS
    from verify import PIN, mount

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="24K+32K full panel replay work directory")
    cli.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    cli.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    a = cli.parse_args()
    src = (a.work / REPLAY).resolve(strict=True)
    assert REPORTS in src.parents
    data = json.loads((src / "report.json").read_text())
    assert (
        data["completed"]
        and data["config"]["export_all"]
        and len(data["records"]) == 192
    )
    orig = Path(data["config"]["panel"]).resolve(strict=True)
    assert REPORTS in orig.parents
    out = Path(tempfile.mkdtemp(prefix="pv8-cpu-ablation-", dir=src))
    print("CHECKS", out / "ablation.json", flush=True)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--runtime=runc",
            "--network",
            "none",
            "--pull=never",
            "--ipc=private",
            "-e",
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            f"OMP_NUM_THREADS={a.threads}",
            *mount(src, "/panel"),
            *mount(orig, "/live"),
            *mount(HERE, "/src"),
            *mount(out, "/out", "rw"),
            "-w",
            "/src",
            "--entrypoint",
            "python3",
            PIN,
            "-u",
            "ablate.py",
            "--worker",
            str(a.workers),
            str(a.threads),
        ],
        check=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Numerical checks require assertions")
    if sys.argv[1:2] == ["--worker"]:
        worker()
    else:
        host()
