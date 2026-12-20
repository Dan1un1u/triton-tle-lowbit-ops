"""Untimed rounding analysis on the unscored 32K development prompt.

Reuse each fixed QK score and all the recent-page residuals. Only the
history rounding changes. Every variant operates on the same 192 query
positions in each real layer and rank. Run from the 910C host.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def encoders(e):
    import torch

    # An FP16 number around -127 has spacing 1/16. Floor is applied after
    # the half-precision subtraction in the first two cases.
    a = (e - 127.5).floor().clamp(-128, 127).float() + 128
    b = (e - 127.5625).floor().clamp(-128, 127).float() + 128
    even = (e - 128).round().clamp(-128, 127).float() + 128
    yield "half_floor", a
    yield "shift_floor", b
    yield "half_even", even
    yield "integer_first", e.float().round().clamp(0, 255)
    yield "key_pair", torch.where(torch.arange(e.shape[-1]) % 2 == 0, a, b)
    yield (
        "page_pair",
        torch.where((torch.arange(e.shape[1]) % 2 == 0)[None, :, None], a, b),
    )
    c = (e - 127.4375).floor().clamp(-128, 127).float() + 128
    yield "lower_one", c
    yield "lower_two", (e - 127.375).floor().clamp(-128, 127).float() + 128
    yield "lower_key", torch.where(torch.arange(e.shape[-1]) % 2 == 0, a, c)
    yield (
        "lower_page",
        torch.where((torch.arange(e.shape[1]) % 2 == 0)[None, :, None], a, c),
    )
    yield "subhalf", e.float()


def outputs(x, center, code, step, vc, sv, ix):
    import torch
    from contract import EXP_GAIN, digits

    n, p = x.shape[0], x.shape[1] // 512
    last = (ix + 24576) // 512
    assert int(last.min()) > 6
    u = x.reshape(n, p, 512).to(dtype=torch.float16, copy=True)
    left = u[:, 0, :2].float().exp() * EXP_GAIN
    u[:, 0, :2] = -10000
    peak = u.amax(-1, True).clamp_min(-80)
    e = (u - (peak - 5.53125)).float().exp().half()
    mult = peak.float().exp()
    z = e.view(n, p, 4, 128)
    z = (z[:, :, 0] + z[:, :, 1]) + (z[:, :, 2] + z[:, :, 3])
    norm = (z.float().sum(-1) / 2).half().float() * 2 * mult.squeeze(-1)
    mass = norm.sum(1, True) + left.sum(1, True)
    raw = (vc[:2] * sv).bfloat16().float()
    front = left @ (raw / sv - center) / 512
    # Store the correction contributions once, with both high and low bytes.
    corrected = torch.zeros((n, p, 128))
    for j in last.unique().tolist():
        take = last == j
        for pg in range(j - 5, j + 1):
            high, low = digits(e[take, pg])
            v = vc[pg * 512 : (pg + 1) * 512]
            corrected[take, pg] = (high @ v / 512).half().float() + (
                low @ v / (512 * 128)
            ).half().float()
    history = {d: torch.arange(p)[None, :] <= last[:, None] - d for d in [3, 6]}
    centers = {d: (norm * history[d]).sum(1, True) + left.sum(1, True) for d in history}
    for name, q in encoders(e):
        dot = torch.bmm(q.transpose(0, 1).contiguous(), code[:p])
        part = (dot.transpose(0, 1) * step[None, :p] / 512).half().float()
        for d in history:
            used = torch.where(history[d][..., None], part, corrected)
            acc = (used * mult).sum(1) + front
            value = (acc * sv * 512 + center * sv * centers[d]) / mass
            yield f"d{d}_{name}", value.bfloat16().float()


def case(job):
    import torch
    from contract import center_reference, reference, score_reference, split_codes
    from full_reference import load

    rank, layer = job
    folder = Path(f"/live/pv-r{rank}")
    row = load(folder / f"rows-{layer}-32768.pt")
    state = load(folder / f"cache-{layer}.pt")
    panel = load(Path(f"/panel/rows-{rank}-{layer}-32768.pt"))
    assert panel["indices"].equal(torch.arange(8192))
    assert not panel["fallback"].any() and not panel["c8_fallback"].any()
    ix = torch.arange(192) * 8191 // 191
    frozen = row["bf"][ix].float()
    actual = panel["outputs"]["pv8"][ix].float()
    values = {}
    ideal = torch.empty_like(actual)
    for group in (0, 1):

        def unpack(name, group=group):
            return (
                state[name][:64, group]
                .permute(0, 2, 1, 3)
                .contiguous()
                .view(32768, 128)
                .float()
            )

        k, v = unpack("k"), unpack("v")
        sv = state["sv"][group].float()
        restored = (v * sv).bfloat16().float()
        center = center_reference(v)
        code, step = split_codes(v, center)
        code = code.float().view(64, 512, 128)
        for h in range(8 * group, 8 * group + 8):
            for a in range(0, len(ix), 32):
                seg = slice(a, a + 32)
                loc = ix[seg]
                visible = loc + 24576
                size = (int(visible.max()) // 512 + 1) * 512
                query = row["qc"][loc, h].float().contiguous()
                x = score_reference(query @ k[:size].T, row["qs"][loc, h, None], False)
                x.masked_fill_(
                    torch.arange(size)[None, :] > visible[:, None], -torch.inf
                )
                ideal[seg, h] = x.softmax(1) @ restored[:size]
                for name, y in outputs(x, center, code, step, v, sv, loc):
                    if name not in values:
                        values[name] = torch.empty_like(actual)
                    values[name][seg, h] = y
                if not a and h == 8 * group:
                    old = reference(x, v[:size], sv, center, loc + (32768 - size))
                    assert old.equal(values["d6_half_floor"][seg, h])

    def sum2(t):
        assert t.isfinite().all()
        return float(t.square().sum(dtype=torch.float64))

    stats = {}
    for key, ref in [("frozen", frozen), ("ideal", ideal)]:
        stats[key] = {
            "norm": sum2(ref),
            "error": {k: sum2(y - ref) for k, y in values.items()},
        }
    return {
        "layer": layer,
        "rank": rank,
        "stats": stats,
        "anchor_err": sum2(values["d6_half_floor"] - actual),
        "anchor_norm": sum2(actual),
    }


def worker(a):
    import multiprocessing as mp

    paths = [(rank, layer) for layer in range(a.layers) for rank in (0, 1)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        result = []
        for x in pool.imap_unordered(case, paths):
            result.append(x)
            print("DONE", len(result), x["rank"], x["layer"], flush=True)
    result.sort(key=lambda x: (x["rank"], x["layer"]))
    with open("/out/rounds.json", "x", encoding="utf8") as f:
        f.write(json.dumps(result, allow_nan=False) + "\n")


def host(a):
    from matched_fast import PINS
    from run import HERE, REPLAY, REPORTS
    from verify import PIN, mount

    base = (a.work / REPLAY).resolve(strict=True)
    doc = json.loads((base / "report.json").read_bytes())
    capture = Path(doc["config"]["panel"]).resolve(strict=True)
    assert REPORTS in base.parents and REPORTS in capture.parents
    assert (
        doc["completed"] and doc["config"]["export_all"] and len(doc["records"]) == 192
    )
    assert doc["sha256"]["pv8"] == PINS["pv8"]
    saved = json.loads((capture / "c8-result.json").read_bytes())
    assert (
        saved["config"]["input_token_sha256"]
        == "4f1c0f5efdb95ad57c0fd54b853bf18b025d175384b81ef742b921714bb4511f"
    )
    out = Path(tempfile.mkdtemp(prefix="round-check-", dir=base))
    print("CHECKS", out / "rounds.json", flush=True)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--runtime=runc",
        "--network",
        "none",
        "--pull=never",
        "--ipc=private",
        "--cpus",
        str(a.workers * a.threads),
        "-e",
        "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        f"OMP_NUM_THREADS={a.threads}",
        *mount(base, "/panel"),
        *mount(capture, "/live"),
        *mount(HERE, "/src"),
        *mount(out, "/out", "rw"),
        "-w",
        "/src",
        "--entrypoint",
        "/usr/bin/nice",
        PIN,
        "-n",
        "15",
        "python3",
        "-B",
        "-u",
        "rounding_scan.py",
        "--worker",
        "--workers",
        str(a.workers),
        "--layers",
        str(a.layers),
    ]
    subprocess.run(cmd, check=True)
    print("COMPLETE", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, nargs="?")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    p.add_argument("--threads", type=int, default=3, choices=range(1, 5))
    p.add_argument("--layers", type=int, default=48, choices=[1, 48])
    a = p.parse_args()
    if a.worker:
        worker(a)
    elif not a.work:
        p.error("specify a captured panel")
    else:
        host(a)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    main()
