"""Bind every live PyTorch grid range to a same-device, same-build operator replay.

Generate a replay receipt on an auxiliary board used only for untimed grid
verification. If a board already has a fixed or natural receipt, reuse that
receipt. No device ID or output path is compiled into a candidate.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import audit_bundle
import receipt

CHUNKS = (8192, 16384, 24576, 32768)
KERNEL = ("pv_wave.hip", "build.sh")
OP = ("pv_op.py", "pv_ref.py", "operator_base.py", "fixtures.py", "pv_stage.py", "risk.py")
INTEGRATION = ("pv_model.py", "pv_worker.py", "pv_common.py", "pv_stage.py", "risk.py")


def extract(folder, variant):
    compiled = folder / "build"
    replay = folder / "replay"
    meta = receipt.origin(replay)
    build = receipt.read(compiled / "run.json")
    proof = receipt.op_check(replay, variant, 256)
    assert build["binary"] == receipt.sha(compiled / "pv_wave.so") == proof["binary"]
    assert set(build["source"]) == set(KERNEL)
    assert all(meta["source"][k] == build["source"][k] == receipt.sha(compiled / k) for k in KERNEL)
    return dict(
        proof=proof,
        variant=variant,
        scaffold=meta["scaffold"],
        image=meta["image"],
        pci=meta["pci"],
        kernel_source=build["source"],
        op_source={k: meta["source"][k] for k in OP},
        integration_source={},
        pair="operator_only",
    )


def identities(tag, names, path=None):
    """Read original replay files. Match on the digest, then check board and sources."""
    root = path or (Path(__file__).parent / "evidence")
    pin = receipt.read(root / f"{tag}-release.json")
    v = pin["variant"]
    all_ids = {}
    for name in names:
        replay = root / f"{name}-replay.json"
        rec = receipt.read(root / f"{name}-receipt.json")
        proof = rec["proof"]
        assert rec["variant"] == v
        assert set(rec["kernel_source"]) == set(KERNEL) and set(rec["op_source"]) == set(OP)
        assert set(rec["integration_source"]) == (
            set() if rec["pair"] == "operator_only" else set(INTEGRATION)
        )
        audit_bundle.check_source(rec, pin["source"])
        assert proof["binary"] == pin["binary"] and proof["stage"] == rec["op_source"]["pv_stage.py"]
        assert {tuple(c) for c in proof["cases"]} == {
            (dt, n, 47, 256) for dt in ("bf16", "fp16") for n in CHUNKS
        }
        audit_bundle.read_op(replay, CHUNKS, (v, proof["binary"], proof["stage"]))
        h = receipt.sha(replay)
        assert h == proof["sha256"] and h not in all_ids
        all_ids[h] = dict(
            board=int(rec["pci"][5:7], 16),
            image=rec["image"],
            binary=proof["binary"],
            stage=proof["stage"],
            source=pin["source"],
            variant=v,
        )
    return all_ids


def match(parts, proofs, complete=True):
    seen = Counter()
    for piece in parts:
        assert piece["op"] in proofs
        source = proofs[piece["op"]]
        for k in ("board", "image", "binary", "source", "stage", "variant"):
            if k == "variant":
                assert source[k] == piece.get(k, 1099)
            else:
                assert source[k] == piece[k], (k, piece["op"])
        seen[piece["op"]] += len(piece["requests"])
    if complete:
        assert seen.keys() == proofs.keys() and sum(seen.values()) == 384
    return {k: seen[k] for k in sorted(seen)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("variant", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    item = extract(a.folder, a.variant)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(item, f, indent=2, allow_nan=False)
        f.write("\n")
