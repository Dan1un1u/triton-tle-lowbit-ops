"""Capture during the verification request only. Never part of timing."""

import hashlib
from pathlib import Path

import torch

from qwen3_int8.t150_prefill_attention import _prepare_kv_tiles

POSITIONS = (
    0,
    1024,
    2048,
    3072,
    4096,
    5120,
    6144,
    7168,
    8191,
    207,
    972,
    2261,
    3509,
    4540,
    5359,
    6101,
    7223,
    8065,
)


def capture(q, k, v, table, context, layer, scale, out, live_arm=None):
    rank = torch.distributed.get_rank()
    kc, vc, ks, vs = _prepare_kv_tiles(k, v, table, context, 128, False, torch.int8)
    idx = torch.tensor(POSITIONS, device=q.codes.device)
    row = {
        "context": context,
        "layer": layer,
        "rank": rank,
        "positions": POSITIONS,
        "scale": float(scale),
        "q": q.codes.index_select(1, idx).cpu(),
        "qs": q.scales.index_select(1, idx).cpu(),
        "k": kc.cpu(),
        "ks": ks.cpu(),
        "v": vc.cpu(),
        "vs": vs.cpu(),
        "observed": out.index_select(0, idx).cpu(),
    }
    if layer in (0, 8, 16, 24, 32, 40, 47):
        row.update(full_q=q.codes.cpu(), full_qs=q.scales.cpu())
    directory = Path("/reports")
    if live_arm is not None:
        directory = directory / live_arm
        directory.mkdir(mode=0o700, exist_ok=True)
        data = out.detach().contiguous().view(torch.uint8).cpu().numpy()
        row.update(
            full_q=q.codes.cpu(),
            full_qs=q.scales.cpu(),
            live_arm=live_arm,
            live_hash=hashlib.sha256(memoryview(data)).hexdigest(),
        )
    target = directory / f"pv-{context}-{rank}-{layer:02d}.pt"
    if live_arm is not None and target.exists():
        raise RuntimeError("Duplicate live PV fixture")
    torch.save(row, target)
