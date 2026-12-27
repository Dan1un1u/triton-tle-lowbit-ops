"""Additional held-out S5000 evaluation, never part of the 384-run benchmark.

Use the existing request pack and unmodified lookup generator only. Run this
module on a pre-existing tokenizer and tasks directory. No network or new
answers are needed. All 16 shards must match the original pinned manifest.
"""
import hashlib
import json
from pathlib import Path
import random

from .cases import MANIFEST, TOKENIZER
from .unseen32 import reserve, sha


def extended(tok, folder, first, count):
    if not __debug__:
        raise RuntimeError("input verification requires Python assertions")
    assert 0 <= first < 832 and 1 <= count <= 832-first
    rows = reserve(tok, folder, 0, 128)
    source = Path(folder) / "fresh1/inputs"
    data = (source / "manifest.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == MANIFEST
    meta = json.loads(data)
    assert meta["tokenizer_sha256"] == TOKENIZER
    seen = set()
    for i in range(16):
        name = f"block{i:02d}.json"
        spec = meta["batches"][i]
        block = (source / name).read_bytes()
        assert spec["file"] == name and hashlib.sha256(block).hexdigest() == spec["sha256"]
        requests = json.loads(block)
        assert len(requests) == 64
        for r in requests:
            assert r["domain"] == ("hotpot" if i >= 8 else "squad")
            assert r["answer"] and r["tokens"] >= 32768 and sha(r["input"]) == r["request_sha256"]
            key = (r["domain"], r["id"])
            assert key not in seen
            seen.add(key)
            if 2 <= i < 8 or 11 <= i < 16:
                rows.append([r["domain"], r["input"], r["answer"]])
    random.Random(441227).shuffle(rows)
    ids = [sha(r[1]) for r in rows]
    pinned = Path(__file__).with_name("extended44.txt")
    assert ids == pinned.read_text().splitlines()
    main = Path(__file__).with_name("request_ids.txt").read_text().splitlines()
    assert len(set(ids + main)) == 1216 and len(ids) == 832
    return rows[first:first+count]
