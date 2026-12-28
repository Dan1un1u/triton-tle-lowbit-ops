"""Inspect only W8A8 Down scale vectors via the safetensors index."""

from pathlib import Path
from array import array
from contextlib import ExitStack
import struct
import json
import sys


def scan(root):
    root = Path(root).resolve(strict=True)
    mapping = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    maxima = []
    with ExitStack() as stack:
        files = {}
        for layer in range(48):
            peak = 0
            for expert in range(128):
                key = (
                    f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight_scale"
                )
                name = mapping[key]
                if name not in files:
                    p = (root / name).resolve(strict=True)
                    assert p.parent == root
                    f = stack.enter_context(p.open("rb"))
                    size = int.from_bytes(f.read(8), "little")
                    assert 0 < size < 100000000
                    files[name] = (f, 8 + size, json.loads(f.read(size)))
                f, start, header = files[name]
                d = header[key]
                a, b = d["data_offsets"]
                assert (
                    d["dtype"] == "BF16" and d["shape"] == [2048, 1] and b - a == 4096
                )
                f.seek(start + a)
                words = array("H")
                words.fromfile(f, 2048)
                if sys.byteorder != "little":
                    words.byteswap()
                high = max(words)
                assert high < 0x7F80
                peak = max(peak, high)
            maxima.append(struct.unpack("<f", struct.pack("<I", peak << 16))[0])
    return dict(
        layers=48,
        experts=128,
        entries=48 * 128 * 2048,
        maximum=max(maxima),
        above_1_over_32=[i for i, x in enumerate(maxima) if x > 1 / 32],
        peaks=maxima,
    )


if __name__ == "__main__":
    print(json.dumps(scan(sys.argv[1]), indent=1))
