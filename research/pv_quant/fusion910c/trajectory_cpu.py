"""Rescore actual served Attention outputs on their own propagated inputs.

Separate from the ordinary C8 shadow capture. The algorithmic control holds
the INT8 inputs, FP16 score handoff and the observed fallback mask constant.
No tensor data are copied from the host.
"""

import argparse
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import tempfile

import reference as ref
import trajectory


def pin(data):
    h = sha256((data / "c8-result.json").read_bytes())
    for f in (
        "trajectory_cpu.py",
        "trajectory.py",
        "reference.py",
        "torch_variant.py",
        "layer_plan.py",
        "../protected910c/contract.py",
    ):
        h.update((ref.HERE / f).read_bytes())
    return h.hexdigest()


def evaluate(job):
    import torch
    import contract
    import layer_plan
    import torch_variant

    folder, cfg, rank, lid, ctx = job
    data = folder / f"pv-r{rank}"
    rec = ref.read(data / f"served-{lid}-{ctx}.pt")
    assert (rec["rank"], rec["layer"], rec["context"]) == (rank, lid, ctx)
    arm = layer_plan.select(cfg, "guard", lid, ctx)
    binary = layer_plan.proof(cfg, "guard", lid, ctx)
    assert (rec["arm"], rec["binary"]) == (arm, binary)
    assert arm in ("control16", "pv16", "mix16") and cfg["fusion_policy"]["fp16_scores"]
    variant = cfg["fusion_policy"]["series"][str(ctx)]["recipe"]
    inp = ref.read(data / f"rows-{lid}-{ctx}.pt")
    kv = ref.read(data / f"cache-{lid}.pt")
    observed = inp["bf"].float().reshape(8192, 16, 128)
    q = inp["qc"].reshape_as(observed)
    qs = inp["qs"].reshape(8192, 16).float()
    mask = rec["reject"].view(8, 128).T.repeat_interleave(64, 0).repeat_interleave(2, 1)
    actual = torch.empty_like(observed)
    fp = torch.empty_like(observed)
    raw = ref.read(data / f"value-{lid}.pt")
    assert q.dtype == kv["v"].dtype == kv["k"].dtype == torch.int8
    for group in (0, 1):

        def unpack(key):
            return (
                kv[key][: ctx // 512, group]
                .permute(0, 2, 1, 3)
                .contiguous()
                .view(ctx, 128)
                .float()
            )

        k, v = unpack("k"), unpack("v")
        s = kv["sv"][group].float()
        assert torch.isfinite(s).all() and (s > 0).all()
        assert ((raw[:ctx, group].float() / s).round().clamp(-127, 127) == v).all()
        for head in range(group * 8, group * 8 + 8):
            for lo in range(0, 8192, 256):
                unit = slice(lo, lo + 256)
                end = (ctx - 8192 + lo + 256 + 511) // 512 * 512
                # Integer dot products, including partial sums, fit 24 bits.
                dots = q[unit, head].float().contiguous() @ k[:end].T
                scale = qs[unit, head].contiguous()
                x = contract.score_reference(dots, scale[:, None], True)
                positions = torch.arange(lo, lo + 256)
                causal = torch.arange(end)[None, :] > ctx - 8192 + positions[:, None]
                x.masked_fill_(causal, -torch.inf)
                accept = ~mask[unit, head]
                y, z = actual[unit, head], fp[unit, head]
                if accept.any():
                    affine = contract.affine_input(dots[accept], scale[accept], True)
                    pos = positions[accept] + ctx - end
                    args = (x[accept], v[:end], s, pos)
                    z[accept] = contract.reference(
                        *args,
                        unscaled=affine,
                        first_pages=end // 512,
                        thresholds="orbit",
                    )
                    if arm == "mix16":
                        y[accept] = torch_variant.reference(variant, *args, affine)
                    elif arm == "pv16":
                        y[accept] = contract.reference(
                            *args, unscaled=affine, thresholds="orbit"
                        )
                    else:
                        y[accept] = z[accept]
                if not accept.all():
                    logits = dots[~accept] * (scale[~accept, None] * (128**-0.5))
                    logits.masked_fill_(causal[~accept], -torch.inf)
                    y[~accept] = contract.online_fallback(
                        logits, (v[:end] * s).bfloat16().float()
                    )
                    z[~accept] = y[~accept]
    return dict(
        rank=rank,
        layer=lid,
        context=ctx,
        arm=arm,
        binary=binary,
        rejects=int(rec["reject"].sum()),
        implementation=ref.error(observed, actual),
        floating_pv=ref.error(observed, fp),
    )


def run(opt):
    cfg, _ = trajectory.verified(opt.data)
    target = opt.out
    signature = pin(opt.data)
    stamp = target / "pin"
    if stamp.exists():
        assert stamp.read_text() == signature
    else:
        stamp.write_text(signature)
    jobs = [
        (opt.data, cfg, r, i, c)
        for i in [2, 45] + [n for n in range(48) if n not in (2, 45)]
        for r in (0, 1)
        for c in ref.BANDS
    ]

    def out(r, i, c):
        return target / f"{r}-{i:02d}-{c}.json"

    pending = [item for item in jobs if not out(*item[2:]).exists()]
    if pending:
        with mp.get_context("spawn").Pool(
            opt.workers, initializer=ref.configure, initargs=(opt.threads, opt.workers)
        ) as pool:
            for row in pool.imap_unordered(evaluate, pending):
                dest = out(row["rank"], row["layer"], row["context"])
                temp = dest.with_suffix(".tmp")
                temp.write_text(json.dumps(row, allow_nan=False))
                temp.replace(dest)
                print(
                    "SERVED",
                    dest.stem,
                    row["implementation"]["l2"],
                    row["floating_pv"]["l2"],
                    flush=True,
                )
    rows = [json.loads(out(*item[2:]).read_bytes()) for item in jobs]
    assert len(rows) == 288 and max(z["implementation"]["l2"] for z in rows) < 0.01
    (target / "results.json").write_text(
        json.dumps(dict(pin=signature, rows=rows), allow_nan=False)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path)
    p.add_argument("--matched", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--inside", action="store_true")
    opt = p.parse_args()
    if opt.inside:
        return run(opt)
    import verify

    data = opt.data.resolve(strict=True)
    assert verify.REPORTS in data.parents and data.name == "paired"
    assert 1 <= opt.threads <= 8 and 1 <= opt.workers <= 16
    assert opt.save and opt.matched
    trajectory.verified(data, opt.matched)
    out = opt.out or Path(tempfile.mkdtemp(dir=data, prefix="served-"))
    out = out.resolve(strict=True)
    assert out.parent == data and out.name.startswith("served-")
    print("TRAJECTORY", out, flush=True)
    assert (
        subprocess.check_output(
            ["docker", "image", "inspect", verify.IMAGE, "--format", "{{.Id}}"],
            text=True,
        ).strip()
        == verify.PIN
    )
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
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            f"OMP_NUM_THREADS={opt.threads}",
            "--cpus",
            str(opt.workers * opt.threads),
            *verify.mount(ref.HERE.parent, "/src"),
            *verify.mount(data, "/data"),
            *verify.mount(out, "/out", "rw"),
            "--entrypoint",
            "/usr/bin/nice",
            verify.IMAGE,
            "-n",
            "12",
            "python3",
            "-B",
            "-u",
            "/src/fusion910c/trajectory_cpu.py",
            "/data",
            "--out",
            "/out",
            "--inside",
            "--workers",
            str(opt.workers),
            "--threads",
            str(opt.threads),
        ],
        check=True,
    )
    trajectory.save_summary(data, opt.matched, out / "results.json", opt.save)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
