"""Test whether input RMSNorm and QKV weights co-vary across the two public models."""
import json
import math
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from components import MODEL


class Read:
    def __init__(self, folder):
        self.root = folder
        self.index = json.loads((folder/"model.safetensors.index.json").read_bytes())["weight_map"]

    def __call__(self, name):
        with safe_open(self.root/self.index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).float()


def l2(actual, reference):
    return float(torch.linalg.vector_norm(actual - reference) / torch.linalg.vector_norm(reference))


def run(root):
    torch.set_num_threads(5)
    a, b = Read(root/MODEL), Read(root/(MODEL+"-RedHatAI-W8A8"))
    rows = []
    for i in range(48):
        prefix = f"model.layers.{i}."
        x, y = [load(prefix+"input_layernorm.weight") for load in (a, b)]
        nz = (x.abs() > 0) & (y.abs() > 0)
        ratio = (y[nz] / x[nz]).quantile(torch.tensor([0., .5, 1.]))
        metrics = dict(layer=i, norm=l2(y, x), ratio=ratio.tolist(), valid=int(nz.sum()), projections={})
        for key in "qkvo":
            name = prefix+"self_attn."+key+"_proj.weight"
            left, raw = a(name), b(name)
            scale = b(name+"_scale").reshape(-1, 1)
            right = raw * scale
            assert left.shape == right.shape and scale.shape[0] == len(right)
            item = {"plain": l2(right, left)}
            if key != "o":
                item["folded"] = l2(right * y, left * x)
                item["norm_only"] = l2(left * y, left * x)
            metrics["projections"][key] = item
        rows.append(metrics)
    return rows


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])), indent=2)+"\n")
