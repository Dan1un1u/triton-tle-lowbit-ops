"""Task construction and scoring from t150-orbit-transfer 5faa5c0."""

import hashlib
import json
import random
import struct

from pathlib import Path

TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
MANIFEST = "f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"


def prepare(root, shard, count=64):
    def load(name, want):
        data = (root / "fresh1/inputs" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == want
        return json.loads(data)

    manifest = load("manifest.json", MANIFEST)
    assert manifest["tokenizer_sha256"] == TOKENIZER and 0 <= shard < 6
    rows = []
    for domain, blocks, n in (("hotpot", [8, 9, 10], 32), ("squad", [0, 1], 16)):
        pool = []
        for i in blocks:
            spec = manifest["batches"][i]
            pool.extend(load(spec["file"], spec["sha256"]))
        for r in pool[shard * n : (shard + 1) * n]:
            assert r["domain"] == domain and r["answer"] and r["tokens"] >= 32768
            assert (
                hashlib.sha256(struct.pack("<32768I", *r["input"])).hexdigest()
                == r["request_sha256"]
            )
            rows.append([domain, r["input"], r["answer"]])
    rows.extend(["lookup", i, None] for i in range(280 + 16 * shard, 296 + 16 * shard))
    assert len(rows) == 64
    random.Random(5693 + shard).shuffle(rows)
    if not 1 <= count <= len(rows):
        raise ValueError("Use 1 to 64 cases per shard")
    if count < 64:
        # Smoke runs include all domains once at least three cases are requested.
        first = [
            next(i for i, x in enumerate(rows) if x[0] == d)
            for d in ("hotpot", "squad", "lookup")
        ]
        rows = [rows[i] for i in first + [i for i in range(64) if i not in first]]
    return rows[:count]


def grade(tok, item, ids):
    if item[0] == "lookup":
        from .lookup import score

        r = score(tok, ids, item[2], item[3])
        return {
            "correct": r["exact"],
            "fields": r["correct"] / 8,
            "response_tokens": r["tokens_before_eos"],
        }
    from .qa import benchmark_score

    return benchmark_score(tok.backend_tokenizer, ids, item[2])


def cases(folder, first, limit, unseen=False, extended44=False):
    from transformers import AutoTokenizer
    from .lookup import example
    model = Path("/models/float")
    assert hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest() == TOKENIZER
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if extended44:
        from .extended44 import extended
        assert not unseen
        return tok, extended(tok, folder, first, limit)
    if unseen:
        from .unseen32 import reserve
        return tok,reserve(tok,folder,first,limit)
    assert 0 <= first < 384 and 1 <= limit <= 384 - first
    expected = Path(__file__).with_name("request_ids.txt").read_text().splitlines()
    assert len(set(expected)) == len(expected) == 384
    rows = []
    for shard in range(first // 64, (first + limit - 1) // 64 + 1):
        for i, row in enumerate(prepare(folder, shard)):
            index = shard*64 + i
            if not first <= index < first+limit:
                continue
            if row[0] == "lookup":
                row[1:] = example(tok, row[1])
            assert len(row[1]) == 32768
            assert hashlib.sha256(struct.pack("<32768I", *row[1])).hexdigest() == expected[index]
            rows.append(row)
    return tok, rows
