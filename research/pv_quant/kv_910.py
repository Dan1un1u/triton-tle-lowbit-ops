"""Read the original, pinned 910C tables without reshaping the channel order."""

import hashlib
import json
from pathlib import Path

import torch

KEY = "a2cf0c9d9412bc332bffd49e032f70e9e2c39d9aed3a69310ae1db83ba91b18a"
VALUE = "56eac415dd221d665099288ee6fb8470f3730179a314a6596df83fb7f31222ce"
CHECKPOINT = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"


def tables(root, rank):
    def read(name, pin, group, field):
        blob = (Path(root) / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != pin:
            raise ValueError("Unexpected calibration artifact")
        raw = json.loads(blob)
        assert raw["checkpoint"] == CHECKPOINT
        items = raw[group][rank]
        x = torch.tensor(
            [v["values"] for v in items], device="cpu", dtype=torch.bfloat16
        )
        assert x.shape == (48, 2, 128) and torch.isfinite(x).all() and x.min() > 0
        for t, r in zip(x, items):
            assert (
                hashlib.sha256(
                    t.contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest()
                == r[field]
            )
        return x.float().cuda()

    return read("keyScale1/dev_k.json", KEY, "ranks", "scale"), read(
        "vcal1/dev_scale.json", VALUE, "rows", "quantized"
    )


def encode(x, scale):
    return (x.float() / scale).round().clamp(-127, 127).to(torch.int8)
