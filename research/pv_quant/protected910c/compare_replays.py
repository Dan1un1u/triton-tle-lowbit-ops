"""Verify exact tensor identity before reusing a PyTorch proof after scheduling changes.

Run in the existing CPU image, with two private panel result directories
mounted read-only. No original tensors or text are exported.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch


def load(folder):
    value = json.loads((folder / "report.json").read_bytes())
    assert value["completed"] and value["config"]["export_all"]
    assert all(row["bitwise"] for row in value["records"])
    return value


def compare(first, second):
    a, b = load(first), load(second)
    for field in ["contexts", "ranks", "wide", "panel", "center_sha256"]:
        assert a["config"][field] == b["config"][field]
    assert a["config"]["ranks"] == [0, 1]
    results = []
    torch.set_num_threads(2)
    for ctx in a["config"]["contexts"]:
        for rank in (0, 1):
            for layer in range(48):
                name = f"rows-{rank}-{layer}-{ctx}.pt"
                x, y = (
                    torch.load(
                        root / name, map_location="cpu", weights_only=True, mmap=True
                    )
                    for root in [first, second]
                )
                assert torch.equal(x["indices"], torch.arange(8192))
                assert x["wide"] == y["wide"] and x["wide"] == a["config"]["wide"]
                for field in ("indices", "fallback", "matched_fallback", "c8_fallback"):
                    assert torch.equal(x[field], y[field]), (name, field)
                left, right = (d["outputs"]["pv8"] for d in (x, y))
                assert left.dtype == right.dtype == torch.bfloat16
                assert left.shape == right.shape == (8192, 16, 128)
                # Include signed zeros and reject any NaN, even if the payload matches.
                assert torch.equal(left.view(torch.int16), right.view(torch.int16)), (
                    name
                )
                assert torch.isfinite(left).all(), name
                digest = sha256(
                    left.contiguous().view(torch.int16).numpy().tobytes()
                ).hexdigest()
                results.append(
                    {"context": ctx, "layer": layer, "rank": rank, "sha256": digest}
                )
    assert len(results) == len(a["records"]) == len(b["records"])
    return {
        "from": a["sha256"]["pv8"],
        "to": b["sha256"]["pv8"],
        "identical": True,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = compare(args.first, args.second)
    args.out.write_text(json.dumps(data, sort_keys=True))
    print("IDENTICAL", len(data["results"]), data["from"], data["to"])
