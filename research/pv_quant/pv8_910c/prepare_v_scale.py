"""Derive static V scales from the unlabelled development capture once, on CPU.

Only the resulting private calibration file is used during model startup.
Do not commit it or the original tensors. Caller supplies the boundary
replay for the development text. No scored input is accepted.
"""

import argparse
import hashlib
import json
from pathlib import Path

DEVELOPMENT = "e1cfcec05f90a2eafb81c0156ae49d33ccaeef66d4fc77e423a6072613a653dd"
REQUEST = "4f1c0f5efdb95ad57c0fd54b853bf18b025d175384b81ef742b921714bb4511f"


def fingerprint(v):
    import torch
    return hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def make(root, panel):
    import torch

    torch.set_num_threads(3)
    raw = (root / "c8-result.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DEVELOPMENT == panel["config"]["capture"]
    model = json.loads(raw)
    cfg = model["config"]
    assert cfg["input_kind"] == "public-short-composed-articles"
    assert cfg["input_token_sha256"] == REQUEST != model["calibration_input_sha256"]
    assert model["physical_devices"] == [12, 13] and model["physical_board"] == 6
    full = {}
    for rec in panel["records"]:
        r, l = rec["rank"], rec["layer"]
        assert (r, l) not in full
        v = torch.load(root / f"pv-r{r}" / f"value-{l}.pt", map_location="cpu", weights_only=True)
        assert v.shape == (32768, 2, 128) and v.dtype == torch.bfloat16
        assert fingerprint(v) == rec["qkv"][2]
        new = (v.float().abs().amax(dim=0) / 127).bfloat16()
        assert (new > 0).all() and torch.isfinite(new).all()
        full[r, l] = dict(raw=rec["qkv"][2], quantized=fingerprint(new), values=new.float().tolist())
    assert len(full) == 96
    return {
        "capture": DEVELOPMENT, "request": REQUEST, "checkpoint": cfg["checkpoint_index_sha256"],
        "policy": "dev_value_per_channel_only",
        "rows": [[full[r, l] for l in range(48)] for r in range(2)],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep validation enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("file", type=Path)
    args = p.parse_args()
    result = make(args.capture, json.loads(args.panel.read_bytes()))
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode("ascii")
    with args.file.open("xb") as f:
        f.write(data)
    print("V_CAL", hashlib.sha256(data).hexdigest())
