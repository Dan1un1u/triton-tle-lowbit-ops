"""CPU check of an untimed 24-request BF16 continuation run. Reads only local artifacts."""

import argparse
import json
import math
from pathlib import Path


def run(root):
    import torch

    report = json.loads((root / "requests.json").read_text())
    targets = json.loads((root / "continuation-targets.json").read_text())
    assert len(targets) == len(report["samples"]) == 24
    assert report["arm"] == "bf16" and report["completed"] and report["diagnostic_only"]
    losses = []
    hits = 0
    largest = 0.0
    for i, (target, row) in enumerate(zip(targets, report["samples"], strict=True)):
        obj = torch.load(
            root / f"teacher-{i}.pt", map_location="cpu", weights_only=True
        )
        logp = obj["distribution"]
        ids = torch.tensor(target, dtype=torch.long)
        assert ids.numel() == 128 and torch.equal(ids, obj["trajectory"].reshape(-1))
        assert torch.max(logp.logsumexp(dim=-1).abs()).item() < 0.001
        loss = math.fsum((-logp[torch.arange(128), ids]).tolist())
        nhit = int((logp.argmax(-1) == ids).sum())
        assert loss + 1.0e-3 >= (128 - nhit) * math.log(2)
        for w in row["workers"]:
            recorded = w["distances"]
            assert recorded["target_top1"] == nhit
            delta = abs(loss - recorded["nll_sum"])
            largest = max(largest, delta)
            assert delta < 1.0e-5, (i, loss, recorded["nll_sum"])
        hits += nhit
        losses.append(loss)
    nll = math.fsum(losses) / (128 * len(losses))
    return {
        "samples": len(losses),
        "target_top1": hits,
        "token_count": len(losses) * 128,
        "nll_per_token": nll,
        "ppl": math.exp(nll),
        "max_nll_sum_delta": largest,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", type=Path)
    print(json.dumps(run(p.parse_args().teacher), allow_nan=False))
