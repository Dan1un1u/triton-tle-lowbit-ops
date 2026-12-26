"""Detect out-of-prefix V scale changes on unscored activations. No task answers."""

import argparse
import json
from pathlib import Path

import torch
from fixtures import encode


@torch.no_grad()
def study(root):
    assert json.loads((root / "inputs.json").read_bytes())["counts"] == dict(kv=192, q=192)
    rows = []
    for layer in range(48):
        values = []
        for it in (1, 2, 3, 4):
            _, v = torch.load(root / f"kv-{it}-{layer}.pt", weights_only=True, map_location="cpu")
            assert v.shape == (8192, 4, 128)
            code, s = encode(v)
            z = code * s[..., None]
            if it > 1:
                h = torch.cat(values)
                low, hi = torch.aminmax(h, dim=0)
                mean = h.mean(0)
                limit = torch.maximum(
                    torch.maximum(low.abs(), hi.abs()), torch.maximum(hi - mean, mean - low)
                ).clamp_min_(1e-5)
                # Last 256 tokens always run on floating-point operands.
                ratio = ((z[:-256] - mean).abs() / limit).view(-1, 32, 4, 128)
                n = (ratio > 1.0).sum((1, 3))
                peak = ratio.amax((1, 3))
                for head in range(4):
                    count = n[:, head]
                    upper = peak[:, head]
                    row = dict(
                        layer=layer,
                        head=head,
                        kv=it * 8192,
                        clips=int(count.sum()),
                        max_group=int(count.max()),
                        max_ratio=float(upper.max()),
                    )
                    sites = {}
                    checks = {
                        **{f"n{a}": count >= a for a in (1, 4, 8, 16, 32, 64, 128)},
                        **{f"r{a}": upper > a for a in (1.25, 1.5, 2, 3, 4, 8)},
                    }
                    for k, b in checks.items():
                        nz = b.nonzero()
                        if nz.numel():
                            sites[k] = int(nz[0, 0]) * 32
                    row["first"] = sites
                    rows.append(row)
            values.append(z[256:] if it == 1 else z)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("heldout", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    data = {}
    for name in ("base", "lookup277", "squad96"):
        rows = data[name] = study(a.base if name == "base" else a.heldout / name)
        print(
            name,
            len(rows),
            max(t["max_group"] for t in rows),
            max(t["max_ratio"] for t in rows),
            flush=True,
        )
    with a.out.open("x") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
