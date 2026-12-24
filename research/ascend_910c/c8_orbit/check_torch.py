"""Full two-rank Orbit reference on normal no-rejection replay fixtures (CPU)."""

from pathlib import Path
import hashlib
import sys
import json
import torch
import contract
import torch_variant


@torch.inference_mode()
def check(folder, rank, name):
    report = json.loads((folder / "report.json").read_text())
    assert (
        report["completed"]
        and report["ranks"][str(rank)]["stats"][name]["rejects"] == 0
    )
    d = torch.load(
        folder / f"proof{rank}.pt", map_location="cpu", weights_only=True, mmap=True
    )
    actual = d["outputs"][name].reshape(8192, 16, 128)
    assert torch.equal(actual, d["outputs"]["var0"].reshape_as(actual))
    ctx = d["vc"].shape[0]
    q = d["qc"].reshape(8192, 16, 128).float()
    scale = d["qs"].reshape(8192, 16).float()
    expected = torch.empty_like(actual, dtype=torch.float32)
    for h in range(16):
        g = h // 8
        k, v = [d[a][:, g].contiguous().float() for a in ("kc", "vc")]
        sv = d["sv"][g].float()
        for start in range(0, 8192, 256):
            sel = slice(start, start + 256)
            ids = torch.arange(start, start + 256)
            size = ctx - 8192 + (start // 512 + 1) * 512
            dot = q[sel, h].contiguous() @ k[:size].T
            qs = scale[sel, h].contiguous()
            x = contract.score_reference(dot, qs[:, None], True)
            x.masked_fill_(
                torch.arange(size)[None, :] > ctx - 8192 + ids[:, None], -torch.inf
            )
            z = contract.affine_input(dot, qs, True)
            expected[sel, h] = torch_variant.reference(
                "r7+den+center+native+prefix", x, v[:size], sv, ids + ctx - size, z
            )
    l2 = float((actual.float() - expected).norm() / expected.norm())
    print(
        json.dumps(
            dict(
                panel=hashlib.sha256((folder / "report.json").read_bytes()).hexdigest(),
                rank=rank,
                context=ctx,
                l2=l2,
                sha=report["sha256"][name],
                elements=actual.numel(),
            )
        ),
        flush=True,
    )
    assert l2 < 0.01


if __name__ == "__main__":
    torch.set_num_threads(6)
    check(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
