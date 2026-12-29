"""Audit all non-quantized checkpoint tensors without a model or a device."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct
import sys

MODEL = "Qwen3-30B-A3B-Instruct-2507"


@lru_cache(maxsize=128)
def header(path):
    with path.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        assert 0 < n < 1 << 26
        return n + 8, json.loads(f.read(n))


def record(root, weights, name, include_data):
    path = root / weights[name]
    base, table = header(path)
    item = table[name]
    a, b = item["data_offsets"]
    digest = None
    if include_data:
        h = hashlib.sha256()
        with path.open("rb") as f:
            f.seek(base + a)
            while b > a:
                part = f.read(min(1 << 20, b-a))
                assert part
                h.update(part)
                a += len(part)
        digest = h.hexdigest()
    return item["dtype"], item["shape"], digest


def check(model_dir):
    a = model_dir / MODEL
    b = model_dir / (MODEL + "-RedHatAI-W8A8")
    i, j = (json.loads((p / "model.safetensors.index.json").read_bytes())["weight_map"]
            for p in (a, b))
    counts, mismatched = Counter(), []
    all_unchanged = hashlib.sha256()
    assert set(i).issubset(j)
    for key in sorted(i):
        is_quant = key + "_scale" in j
        dtype, size, before = record(a, i, key, not is_quant)
        other, shape, after = record(b, j, key, not is_quant)
        assert dtype == "BF16" and size == shape
        if is_quant:
            ty, sc, _ = record(b, j, key+"_scale", False)
            assert ty in {"F32", "BF16"} and sc in ([size[0]], [size[0], 1]) and other == "I8"
            counts[key.split(".")[-2]] += 1
        elif (dtype, before) != (other, after):
            mismatched.append(key)
        else:
            counts["byte_identical"] += 1
            all_unchanged.update((key + before).encode())
    assert len(j) == len(i) + sum(v for k, v in counts.items() if k != "byte_identical")
    config_a, config_b = [json.loads((p / "config.json").read_bytes()) for p in (a, b)]
    different = [k for k in sorted(config_a.keys() | config_b.keys()) if config_a.get(k) != config_b.get(k)]
    return dict(counts=counts, unquantized_different=mismatched,
                unquantized_sha=all_unchanged.hexdigest(), config_differences=different)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
