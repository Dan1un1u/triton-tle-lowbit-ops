"""Check only changed routing units against PyTorch, the shadow, and unrounded QK.

The holder of a 'before' fallback is the full floating PV shadow with the same
FP16 scores and the original bound. It is intentionally NOT a different prompt
replay with independent upstream noise. This check supplements the all-layer
reference. It never substitutes an FP32 oracle for the low-bit contract.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import layer_plan
from peak_range import recover
import reference
from score import check_cfg, read, tensor_rows

HERE = Path(__file__).resolve().parent


def summarize(items):
    import torch

    assert items
    pred = torch.cat([v[0] for v in items])
    labels = ["torch", "floating_shadow", "unrounded"]
    groups = {}
    mass = torch.cat([v[-1] for v in items])
    assert mass.shape == pred.shape[:1] and torch.isfinite(mass).all()
    for idx, label in enumerate(labels, start=1):
        ref = torch.cat([v[idx] for v in items])
        assert ref.shape == pred.shape
        shape = (-1, 128, 128)
        sq = (pred - ref).double().square().reshape(shape).sum(-1)
        energy = ref.double().square().reshape(shape).sum(-1)
        tile = (sq.sum(1) / energy.sum(1)).sqrt()
        row = (sq / energy.clamp_min(1e-30)).sqrt()
        over = mass > 52
        summary = reference.error(pred, ref)
        groups[label] = dict(
            **summary,
            tile_max=tile.max().item(),
            tile_above=int((tile >= 0.01).sum()),
            row_p99=torch.quantile(row.flatten(), 0.99).item(),
            row_max=row.max().item(),
            high_only=reference.error(pred[over], ref[over]) if over.any() else None,
        )
    return dict(
        rows=len(mass),
        over52=int((mass > 52).sum()),
        range_log=[mass.min().item(), mass.max().item()],
        comparison=groups,
    )


def changed(root, cfg, entry):
    import torch
    import contract
    import torch_variant

    rank, lid, ctx = (entry[k] for k in ("rank", "layer", "context"))
    folder = root / f"pv-r{rank}"

    def get(name):
        return torch.load(folder / name, map_location="cpu", weights_only=True)

    rec = get(f"observed-{lid}-{ctx}.pt")
    assert rec["arm"] == layer_plan.select(cfg, "guard", lid, ctx) == "mix16"
    assert (
        rec["binary"]
        == layer_plan.proof(cfg, "guard", lid, ctx)
        == cfg["mass_limits"]["wide"]["sha"]
    )
    recipe = cfg["fusion_policy"]["series"][str(ctx)]["recipe"]
    old = rec["c8_fallback"].bool().reshape(8, 128)
    now = rec["fallback"].bool().reshape_as(old)
    assert int(old.sum()) == entry["routes"]["frozen_rejects"]
    assert int(now.sum()) == entry["rejects"]
    assert not (now & ~old).any()
    restored = (old & ~now).nonzero().tolist()
    if not restored:
        return [], 0
    rows = get(f"rows-{lid}-{ctx}.pt")
    cache = get(f"cache-{lid}.pt")
    q = rows["qc"].reshape(8192, 16, 128)
    qs = rows["qs"].reshape(8192, 16)
    reported = rec["observed"].float().reshape(q.shape)
    control = rows["bf"].float().reshape(q.shape)
    assert q.dtype == torch.int8
    selected = []
    below = 0
    for g in (0, 1):

        def unpack(key):
            return (
                cache[key][: ctx // 512, g]
                .permute(0, 2, 1, 3)
                .contiguous()
                .view(ctx, 128)
                .float()
            )

        k, v = unpack("k"), unpack("v")
        sv = cache["sv"][g].float()
        assert torch.isfinite(sv).all() and 0 < sv.min() <= sv.max() <= 16
        for pair, tile in restored:
            if pair // 4 != g:
                continue
            pos = torch.arange(tile * 64, tile * 64 + 64).repeat(2)
            head = torch.arange(2 * pair, 2 * pair + 2).repeat_interleave(64)
            visible = pos + ctx - 8192
            size = (int(visible.max()) // 512 + 1) * 512
            qs0 = qs[pos, head].float()
            dot = q[pos, head].float() @ k[:size].T
            wide = contract.score_reference(dot, qs0[:, None], True)
            masked = torch.arange(size)[None, :] > visible[:, None]
            wide.masked_fill_(masked, -torch.inf)
            affine = contract.affine_input(dot, qs0, True)
            oracle = torch_variant.reference(
                recipe, wide, v[:size], sv, pos + ctx - size, affine
            )
            logits = dot * (qs0[:, None] * (128**-0.5))
            logits.masked_fill_(masked, -torch.inf)
            prob = logits.softmax(-1)
            fp = prob @ (v[:size] * sv)
            mass = recover(dot, qs0, visible, size)[:, 0]
            below += int(not (mass > 52).any())
            selected.append((reported[pos, head], oracle, control[pos, head], fp, mass))
    assert len(selected) == len(restored)
    return selected, below


def check(root):
    import torch

    reference.torch = torch
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    path = root / "c8-result.json"
    data = read(path)
    check_cfg(data, data["physical_board"])
    cfg = reference.inputs(root)
    assert (
        cfg["mass_limits"]["wide"]["limit"] == 68
        and cfg["fusion_policy"]["fp16_scores"]
    )
    rows = tensor_rows(root, data["retrieval"][0])
    out = dict(
        source=sha256(path.read_bytes()).hexdigest(),
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        board=data["physical_board"],
        per_tensor=[],
        checked=len(rows),
        old_tiles=sum(e["routes"]["frozen_rejects"] for e in rows),
        new_tiles=sum(e["rejects"] for e in rows),
        worst_whole_vs_floating=max(e["l2"] for e in rows),
    )
    items = []
    for e in rows:
        if not e["flag_diff"]:
            continue
        a, below = changed(root, cfg, e)
        if not a:
            continue
        items += a
        out["per_tensor"].append(
            dict(
                rank=e["rank"],
                layer=e["layer"],
                context=e["context"],
                tiles=len(a),
                near_boundary=below,
                **summarize(a),
            )
        )
    assert len(items) == out["old_tiles"] - out["new_tiles"]
    out["recovered_tiles"] = len(items)
    out["aggregate"] = summarize(items) if items else None
    return out


def run(root):
    import verify

    root = root.resolve(strict=True)
    assert verify.REPORTS in root.parents and root.name == "paired"
    image = subprocess.check_output(
        ["docker", "image", "inspect", verify.IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()
    assert image == verify.PIN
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
            *verify.mount(root, "/data"),
            "--entrypoint",
            "/usr/bin/nice",
            verify.IMAGE,
            "-n",
            "12",
            "python3",
            "-B",
            "-u",
            "/src/fusion910c/recovered.py",
            "/data",
            "--inside",
        ],
        text=True,
    )
    return json.loads(raw.strip().splitlines()[-1])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("--save", type=Path)
    opt = parser.parse_args()
    if opt.inside:
        print(json.dumps(check(opt.root), allow_nan=False))
    else:
        result = run(opt.root)
        with opt.save.open("x") as h:
            print(json.dumps(result, indent=2, allow_nan=False), file=h)
        print(result["aggregate"])
