"""Independent PyTorch views of projected QKV on a single BW1000."""

import json
from pathlib import Path

import torch


def request(layer, keys, dtype, device="cuda"):
    assert keys in (8192, 16384, 24576, 32768) and 0 <= layer < 48
    if Path("/cases/inputs.json").exists():
        root = Path("/cases")
        split = keys == 8192 and Path("/first/inputs.json").is_file()
        if split:
            root = Path("/first")
        meta = json.loads((root / "inputs.json").read_bytes())
        assert meta["complete"] and meta["counts"] == {"q": 192, "kv": 192}
        if not meta.get("all_chunks"):
            assert bool(meta.get("first_only", False)) == (keys == 8192)
        q = torch.load(root / f"q-{keys // 8192}-{layer}.pt", weights_only=True, map_location="cpu")
        chunks = [
            torch.load(root / f"kv-{i}-{layer}.pt", weights_only=True, map_location="cpu")
            for i in range(1, keys // 8192 + 1)
        ]
        k, v = (torch.cat(x) for x in zip(*chunks, strict=True))
        if split:
            other = json.loads(Path("/cases/inputs.json").read_bytes())
            if other.get("input_hash"):
                assert other["input_hash"] == meta["input_hash"]
            prev = torch.load(Path("/cases") / f"kv-1-{layer}.pt", weights_only=True, map_location="cpu")
            assert torch.equal(prev[0], k) and torch.equal(prev[1], v), (
                "First and later replays have different live KV"
            )
    else:
        assert (layer, keys) == (47, 32768), "Earlier chunks need their own Q, use --inputs"
        q, k, v = torch.load(
            "/fixtures/pipeline-attention-layer47.pt", weights_only=True, map_location="cpu"
        )["qkv"]
    assert q.shape == (8192, 32, 128) and k.shape == v.shape == (keys, 4, 128)
    return tuple(t.contiguous().to(device, dtype) for t in (q, k, v))


def encode(x):
    v = x.float()
    peak = v.abs().amax(-1)
    s = torch.where(peak > 0, peak * (1.0 / 127.0), 1.0)
    return (v / s[..., None]).round().clamp_(-127, 127).to(torch.int8), s


def layout(codes, key):
    """Independent permutation for slot-major [page,64,4,128] -> packed byte order."""
    if key:
        x = codes.reshape(-1, 4, 4, 4, 4, 16, 8)  # page, tile, row group, member, head, depth, sub
        return x.permute(0, 4, 1, 5, 3, 2, 6).contiguous().reshape(-1, 32768)
    x = codes.reshape(-1, 4, 4, 4, 4, 8, 16)
    return x.permute(0, 4, 1, 5, 2, 6, 3).contiguous().reshape(-1, 32768)


def check_cache(q, k, v, qc, kc, vc, table):
    """Compare all prepared Q and live KV bytes and scales against projected BF16/FP16."""
    stats = {}
    live = table[0, : k.size(0) // 64].long()
    for name, raw, actual in (("q", q, qc), ("k", k, kc), ("v", v, vc)):
        code, s = encode(raw)
        if name == "q":
            got, scale = actual.codes, actual.scales.reshape_as(s)
        else:
            code = layout(code, name == "k")
            got = actual.codes.index_select(0, live).reshape_as(code)
            scale = actual.scales.index_select(0, live).reshape_as(s)
        stats[name] = [int((code != got).sum()), int((s != scale).sum())]
    if any(a or b for a, b in stats.values()):
        raise ValueError(f"cache code/scale mismatches {stats}")
    return stats
