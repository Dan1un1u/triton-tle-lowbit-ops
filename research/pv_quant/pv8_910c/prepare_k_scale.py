"""Build a private K table from the same unscored activation as the V control."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_v_scale import DEVELOPMENT, REQUEST, fingerprint

SCHEME = "independent_dev_k_per_channel"


def make(root, panel):
    import torch

    torch.set_num_threads(2)
    raw = (root / "c8-result.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DEVELOPMENT == panel["config"]["capture"]
    owner = json.loads(raw)
    cfg = owner["config"]
    assert cfg["input_token_sha256"] == REQUEST != owner["calibration_input_sha256"]
    assert cfg["input_kind"] == "public-short-composed-articles"
    assert owner["physical_board"] == 6 and owner["physical_devices"] == [12, 13]
    records = {}
    for item in panel["records"]:
        r, lid = item["rank"], item["layer"]
        assert (r, lid) not in records
        k = torch.load(root / f"pv-r{r}" / f"key-{lid}.pt", map_location="cpu", weights_only=True)
        assert k.shape == (32768, 2, 128) and k.dtype == torch.bfloat16
        assert fingerprint(k) == item["qkv"][1]
        new = (k.float().abs().amax(dim=0) / 127).bfloat16()
        assert torch.isfinite(new).all() and (new > 0).all()
        records[r, lid] = {
            "activation": fingerprint(k),
            "scale": fingerprint(new),
            "values": new.float().tolist(),
        }
    assert len(records) == 96
    return {
        "capture": DEVELOPMENT,
        "request": REQUEST,
        "policy": SCHEME,
        "checkpoint": cfg["checkpoint_index_sha256"],
        "ranks": [[records[r, lid] for lid in range(48)] for r in range(2)],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    content = make(a.root, json.loads(a.panel.read_bytes()))
    data = json.dumps(content, allow_nan=False, separators=(",", ":")).encode("ascii")
    with a.out.open("xb") as f:
        f.write(data)
    print("K_CAL", hashlib.sha256(data).hexdigest())
