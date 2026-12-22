"""Read an existing graph audit on CPU. Diagnose page range and actual rejection.

Use the captured INT8 codes, Q scale, Fixpipe half scores and causal mask.
No generated text, tokens, weights or raw activation rows leave the machine.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
import reference  # noqa: E402
from score import check_cfg, read, tensor_rows  # noqa: E402


def recover(dot, qs, pos, size):
    import torch
    import contract

    wide = contract.score_reference(dot, qs[:, None], True)
    keys = torch.arange(size)
    wide.masked_fill_(keys[None, :] > pos[:, None], -torch.inf)
    valid = torch.isfinite(wide)
    rows = len(pos)
    scores = wide.half().view(rows, -1, 512)
    mx = scores.amax(2, True).clamp_min(-80.0)
    affine = contract.affine_input(dot, qs, True).reshape_as(scores)
    pages = torch.arange(size // 512)[None, :]
    edge = ((pages == 0) | (pages >= pos[:, None] // 512)).unsqueeze(2)
    d = torch.where(edge, scores.float(), affine) - (mx - 4.84375).float()
    weights = d.half().float().exp().half()
    v = weights.reshape(rows, -1, 4, 128)
    area = (
        ((v[:, :, 0] + v[:, :, 1]) + (v[:, :, 2] + v[:, :, 3]))
        .float()
        .sum(2)
        .half()
        .float()
    )
    # Compare log mass to both guard limits without overflowing exp(max).
    log_area = area.log() + mx.squeeze(-1).float() - 4.84375
    lse = torch.logsumexp(log_area, dim=1)
    unrounded = (dot * qs[:, None]) * (128**-0.5)
    unrounded.masked_fill_(~valid, -torch.inf)
    return torch.stack(
        [
            lse,
            torch.logsumexp(unrounded, dim=1),
            mx.squeeze(-1).amax(1),
            area.amax(1),
            weights.reshape(rows, -1).amax(1).float(),
        ],
        dim=1,
    )


def one(root, rank, layer, ctx, full, log_upper=52):
    import torch

    target = root / f"pv-r{rank}"

    def fetch(name):
        return torch.load(target / name, map_location="cpu", weights_only=True)

    rows = fetch(f"rows-{layer}-{ctx}.pt")
    record = fetch(f"observed-{layer}-{ctx}.pt")
    cache = fetch(f"cache-{layer}.pt")
    q = rows["qc"].reshape(8192, 16, 128)
    scale = rows["qs"].reshape(8192, 16)
    fallback = record["fallback"].bool().view(8, 128)
    assert record["arm"] == "mix16" and q.dtype == torch.int8
    sampled = fallback.clone()
    sampled[:, :: 1 if full else 16] = True
    assert log_upper in (52, 68)
    limits = {str(k): 0 for k in (52, 60, 68, 76, 84)}
    hit = bad = high = low = 0
    all_rows = []
    tile_ids = []
    for g in (0, 1):
        keys = (
            cache["k"][: ctx // 512, g]
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(ctx, 128)
            .float()
        )
        for pair in range(4 * g, 4 * g + 4):
            for tile in torch.where(sampled[pair])[0].tolist():
                pos = torch.arange(tile * 64, (tile + 1) * 64)
                visible = pos + ctx - 8192
                size = (int(visible[-1]) // 512 + 1) * 512
                by_head = []
                for head in [2 * pair, 2 * pair + 1]:
                    qq = q[pos, head].float()
                    s = scale[pos, head].float()
                    assert (s > 0).all() and torch.isfinite(s).all()
                    by_head.append(recover(qq @ keys[:size].T, s, visible, size))
                v = torch.cat(by_head)
                lse = v[:, 0]
                valid = torch.isfinite(lse)
                high += int((lse > 52).sum())
                low += int((lse < -40).sum())
                for k in limits:
                    outside = ~valid | (lse > int(k)) | (lse < -40)
                    limits[k] += int(outside.any())
                hit += int(
                    bool(fallback[pair, tile])
                    == bool((~valid | (lse > log_upper) | (lse < -40)).any())
                )
                bad += int((~valid).sum())
                all_rows.append(v)
                if fallback[pair, tile]:
                    tile_ids.append(pair)
    a = torch.cat(all_rows)
    finite = a[torch.isfinite(a).all(1)]
    assert len(finite) > 0
    return dict(
        tiles=len(all_rows),
        rejected=len(tile_ids),
        rejected_by_pair=[tile_ids.count(i) for i in range(8)],
        log_upper=log_upper,
        predicted_by_upper=limits,
        mask_mismatch=len(all_rows) - hit,
        rows=len(a),
        high=high,
        low=low,
        nonfinite=bad,
        valid=len(finite),
        min_log_mass=float(finite[:, 0].min()),
        max_log_mass=float(finite[:, 0].max()),
        max_qk=float(finite[:, 2].max()),
        max_raw_lse=float(finite[:, 1].max()),
        max_area=float(finite[:, 3].max()),
        max_weight=float(finite[:, 4].max()),
        max_lse_bias=float((finite[:, 0] - finite[:, 1]).abs().max()),
    )


def assess(root, full, layer):
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    file = root / "c8-result.json"
    data = read(file)
    check_cfg(data, data["physical_board"])
    cfg = reference.inputs(root)
    assert cfg["fusion_policy"]["fp16_scores"]
    if cfg.get("mass_limits"):
        assert cfg["mass_limits"]["wide"]["limit"] == 68
    proof = tensor_rows(root, data["retrieval"][0])
    rows = []
    for rank in [1, 0]:
        for ctx in (32768, 24576, 16384):
            q = one(root, rank, layer, ctx, full, 68 if cfg.get("mass_limits") else 52)
            (t,) = [
                t
                for t in proof
                if (t["rank"], t["context"], t["layer"]) == (rank, ctx, layer)
            ]
            assert t["rejects"] == q["rejected"]
            rows.append(dict(rank=rank, context=ctx, layer=layer, **q))
    return dict(
        input=sha256(file.read_bytes()).hexdigest(),
        rows=rows,
        full=full,
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        reference=sha256(
            (HERE.parent / "protected910c" / "contract.py").read_bytes()
        ).hexdigest(),
    )


def audit(path, full=False, layer=2):
    import verify

    path = path.resolve(strict=True)
    assert verify.REPORTS in path.parents and path.name == "paired" and 0 <= layer < 48
    version = subprocess.check_output(
        ["docker", "image", "inspect", verify.IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()
    assert version == verify.PIN
    raw = subprocess.check_output(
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
            "OMP_NUM_THREADS=4",
            "--cpus",
            "4",
            *verify.mount(HERE.parent, "/src"),
            *verify.mount(path, "/data"),
            "--entrypoint",
            "/usr/bin/nice",
            verify.IMAGE,
            "-n",
            "12",
            "python3",
            "-B",
            "-u",
            "/src/fusion910c/peak_range.py",
            "/data",
            "--inside",
            "--layer",
            str(layer),
            *(["--full"] if full else []),
        ],
        text=True,
    )
    return json.loads(raw.strip().splitlines()[-1])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--inside", action="store_true")
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--save", type=Path)
    cli.add_argument("--layer", type=int, default=2)
    args = cli.parse_args()
    if args.inside:
        print(json.dumps(assess(args.root, args.full, args.layer), allow_nan=False))
    else:
        out = audit(args.root, args.full, args.layer)
        with args.save.open("x") as file:
            print(json.dumps(out, indent=2, allow_nan=False), file=file)
        for q in out["rows"]:
            print(
                q["context"],
                q["rank"],
                q["rejected"],
                q["mask_mismatch"],
                q["max_log_mass"],
            )
