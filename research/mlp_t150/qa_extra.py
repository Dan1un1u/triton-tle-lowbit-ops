"""Pre-register remaining long-form QA pairs from the project's existing pinned assets.

Only SHA-256 commitments and counts belong in source control. No prompts or answers.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import struct

MANIFEST = "f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"
BLOCKS = {"squad": tuple(range(2, 8)), "hotpot": tuple(range(11, 16))}
SEED = 4192628


def counts(i):
    assert i in range(6)
    return {"squad": 64, "hotpot": 53 + int(i < 2)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def commitment(keys):
    return sha256("".join(keys).encode("ascii")).hexdigest()


def pack(spec, fetch, shard):
    assert sha256(spec).hexdigest() == MANIFEST
    meta = json.loads(spec)
    keys = set()
    selected = []
    for name, blocks in BLOCKS.items():
        batch = []
        for j in blocks:
            record = meta["batches"][j]
            filename = f"block{j:02}.json"
            assert record["file"] == filename
            payload = fetch(filename)
            assert sha256(payload).hexdigest() == record["sha256"]
            entries = json.loads(payload)
            assert len(entries) == 64
            for row in entries:
                assert (
                    row["domain"] == name and row["answer"] and row["tokens"] == 32768
                )
                assert row["request_sha256"] not in keys
                keys.add(row["request_sha256"])
                batch.append(row)
        selected += batch[shard::6]
    assert len(keys) == 704
    random.Random(SEED + shard).shuffle(selected)
    rows = []
    ordered = []
    for v in selected:
        ids = v["input"]
        ck = sha256(struct.pack("<32768I", *ids)).hexdigest()
        assert ck == v["request_sha256"]
        ordered.append(ck)
        rows.append([v["domain"], ids, v["answer"]])
    assert Counter(v[0] for v in rows) == counts(shard)
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode()
    return payload, ordered


EXPECTED = [
    (
        "0115972d1ff5cf9dfb14279e041fcdd7239db3af23244fff43d268fd81f74efe",
        "7f08711fa44a50f8192c45283b70db20f11988b9e731da5785b322a73e458c9e",
    ),
    (
        "a792e19a277c5cbcba1c128bfa542995a1256091e90b0c1970e11ad7fba2f51c",
        "1a423ae39dd1898b683f034ba8663e3a52c1532aca44e41a666a3c5a1bf75fde",
    ),
    (
        "1720891f2003cebab1f22b5de753bd6269123d84c2be50ea274c62028f3d3959",
        "876eefcf34635c6fde0cfcd6a69ba4a9dea9cc9cbc33faeb65de8c9428351c94",
    ),
    (
        "b88eff5f58a4bbc4c6ce88f02a6c899825399b029b34afa686ad6e1ccbc7409b",
        "bf4d26de9722d4400e2803c9a154b65eaaa71962caddcc81e9c26e5b3f0270fd",
    ),
    (
        "e7426e20936d74d3dfd853eed92a9af4ec77f8fc77da93ed15d1e11fba664dee",
        "8d917cdf8a207414b21c01de379a2a964052718635dbbfcb902475d76a4e3cb1",
    ),
    (
        "facf25b8985a913cc46945dfdd556ffd6b7da5d63f995101529723982630b8fe",
        "13408de4506f6aa526dc4dfa8b3d6772c03d9b885d531b3dffd04936e78185b0",
    ),
]


def install(folder, shard, dst):
    src = Path(folder)
    data, keys = pack(
        (src / "manifest.json").read_bytes(), lambda f: (src / f).read_bytes(), shard
    )
    signature = sha256(data).hexdigest()
    assert (signature, commitment(keys)) == EXPECTED[shard]
    path = dst / "stage_inputs.json"
    path.write_bytes(data)
    assert digest(path) == signature
    return signature


def check(rows, idx, input_hash):
    assert Counter(r["domain"] for r in rows) == counts(idx)
    assert (input_hash, commitment([r["input_hash"] for r in rows])) == EXPECTED[idx]
