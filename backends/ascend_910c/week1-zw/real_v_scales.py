"""Measure the real model V's head-scale / row-scale ratio.

Week 1 ran headwise validation on torch.randn, whose rows have fairly even
dynamic range -- close to the best case for a single fixed scale per KV head.
This reads the captured layer-2 tensors and reports the same statistic on real
data, so the accuracy numbers can be qualified or confirmed.

CPU only. Does not touch the NPU.
"""

import json
from pathlib import Path

import torch

SOURCE = Path("/real-fixtures/rank0-layer2.pt")
OUT = Path("/result/week2/real-v-scales.json")


def main():
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    report = {"keys": sorted(k for k in data), "shapes": {}}
    for key, value in data.items():
        if hasattr(value, "shape"):
            report["shapes"][key] = [list(value.shape), str(value.dtype)]
        else:
            report["shapes"][key] = repr(value)[:120]

    value = data["value"].float()
    report["value_shape"] = list(value.shape)
    head_dim = value.shape[-1]
    flat = value.reshape(-1, value.shape[-2], head_dim) if value.dim() == 3 else value.reshape(-1, 1, head_dim)

    row = flat.abs().amax(dim=-1) / 127.0
    head = flat.abs().amax(dim=(0, 2)) / 127.0
    ratio = (head[None, :] / row.clamp_min(1e-12)).flatten()

    stats = {
        "min": float(ratio.min()), "median": float(ratio.median()),
        "mean": float(ratio.mean()), "p99": float(ratio.quantile(0.99)),
        "max": float(ratio.max()),
    }
    report["ratio"] = stats
    report["bits_lost_typical"] = float(torch.log2(ratio.median()))
    report["bits_lost_worst"] = float(torch.log2(ratio.max()))
    report["stored_head_scales"] = data["value_head_scales"].float().tolist()
    report["derived_head_scales"] = head.tolist()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("ratio min %.3f median %.3f mean %.3f p99 %.3f max %.3f"
          % (stats["min"], stats["median"], stats["mean"], stats["p99"], stats["max"]))
    print("typical bits lost %.2f, worst %.2f"
          % (report["bits_lost_typical"], report["bits_lost_worst"]))
    print("stored head scales", report["stored_head_scales"])
    print("derived head scales", report["derived_head_scales"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
