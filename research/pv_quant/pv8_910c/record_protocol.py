"""Prepare the paired 32K periodic-document and table lookup controls.

The unmodified input definitions in record_inputs are from this project's
protected910c study, commit d6ad292c270295e29ecebcd7df96b0af28424ff8.
The ledger set has NO score. For the real lookup test, gold keys are
accessible only to a CPU scorer after generation. The GPU model receives
integers and fixed lengths. No question or answer is committed to the study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "pv8-ledger-recall-1"
PINS = {
    "format_stress.py": "3afb8a554d348c459d3d18037fcf6071e1d1be41e8d5042cb2f1c30dec6960d1",
    "recall.py": "3c6a3bfde8a6ba33740bcdb1c5f1662fdc4b8f7de63ad2c4d0b266b9583f6080",
}
COUNTS = (48, 48, 54, 54, 54, 54)
DATA = hashlib.sha256(json.dumps(PINS, sort_keys=True).encode()).hexdigest()
TEMPLATE = hashlib.sha256((VERSION + "/record_inputs").encode()).hexdigest()
TOKEN_HASH = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, v):
    with p.open("xb") as f:
        f.write((json.dumps(v, sort_keys=True, separators=(",", ":")) + "\n").encode())


def prepare(out):
    for name, h in PINS.items():
        assert digest(ROOT / "record_inputs" / name) == h
    assert digest("/models/float/tokenizer.json") == TOKEN_HASH
    from record_inputs import format_stress as periods, recall

    tok = recall.tokenizer()
    assert periods.TOTAL == 96 and recall.REQUESTS == 216
    out.mkdir(mode=0o700, exist_ok=False)
    # Ledger cases are solely for the numerical guard. Score only the
    # randomized retrieval prompts with real six-digit targets.
    main = {
        "version": VERSION,
        "total": sum(COUNTS),
        "data_sha256": DATA,
        "template_sha256": TEMPLATE,
        "sources": PINS,
        "tokenizer_sha256": TOKEN_HASH,
        "builder": digest(__file__),
        "batches": [],
        "rows": [],
    }
    spec = {"format": periods.FORMAT, "rows": []}
    for block, count in enumerate(COUNTS):
        file = out / f"block{block:02d}.json"
        rows = []
        for n in range(count):
            j = n + sum(COUNTS[:block])
            if j < 96:
                ids, m = periods.example(tok, j)
                spec["rows"].append(m)
                category = "ledger"
                extra = {"prefix": m["prefix"], "width": m["width"], "offset": m["shift"]}
                target = []
                title = f"ledger-{j:03d}"
                cluster = f"width-{m['width']}"
            else:
                i = j - 96
                ids, target, pos = recall.example(tok, i)
                assert len(target) == len(set(target)) == 8
                category = ("english", "chinese", "xml")[i % 3]
                extra = {"positions": pos}
                title, cluster = f"table-{i:03d}", f"table-{i:03d}"
            sha = hashlib.sha256(struct.pack("<32768I", *ids)).hexdigest()
            if j < 96:
                assert sha == m["sha256"]
            assert tok.eos_token_id == tok.convert_tokens_to_ids("<|im_end|>")
            meta = dict(id=title, tokens=32768, domain=category, length_bin=cluster,
                        difficulty="synthetic", request_sha256=sha)
            main["rows"].append(dict(meta, **extra))
            rows.append(dict(meta, input=ids, answer=target))
        save(file, rows)
        main["batches"].append(dict(file=file.name, count=count, sha256=digest(file)))
        print("ready", file.name, count, flush=True)
    periods.check(spec)
    assert len({r["request_sha256"] for r in main["rows"]}) == sum(COUNTS)
    save(out / "manifest.json", main)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    prepare(p.parse_args().out)
