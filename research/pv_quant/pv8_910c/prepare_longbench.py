"""Prepare immutable 32K LongBench v2 pairs offline.

Read the upstream data.json and prompts/0shot.txt. Their exact contents never
enter this repository. Include *all* examples long enough for a 32768-token
chat request. Retain start and end exactly, without any label-based selection.
"""

import argparse
import json
import os
import struct
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

DATA = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
TEMPLATE = "68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950"
LENGTH = 32768
VERSION = "LongBench-v2-C8-32K-v1"


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


TOKENIZER = None


def row(i):
    from tokenizers import Tokenizer

    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = Tokenizer.from_file(str(TOKEN_PATH))
    x = RECORDS[i]
    template = TEMPLATE_TEXT
    values = {
        "DOC": "context",
        "Q": "question",
        **{f"C_{c}": f"choice_{c}" for c in "ABCD"},
    }
    for k, attr in values.items():
        template = template.replace("$" + k + "$", x[attr].strip())
    # The archived Qwen3-30B-A3B-Instruct-2507 template has no system prelude.
    query = "<|im_start|>user\n" + template + "<|im_end|>\n<|im_start|>assistant\n"
    ids = TOKENIZER.encode(query, add_special_tokens=False).ids
    original = len(ids)
    assert x["answer"] in ("A", "B", "C", "D")
    item = {
        "id": x["_id"],
        "domain": x["domain"],
        "difficulty": x["difficulty"],
        "length_bin": x["length"],
        "tokens": original,
        "eligible": original >= LENGTH,
    }
    if item["eligible"]:
        ids = ids[: LENGTH // 2] + ids[-LENGTH // 2 :]
        assert len(ids) == LENGTH
        item["request_sha256"] = sha256(struct.pack("<32768I", *ids)).hexdigest()
        item["input"] = ids
        item["answer"] = x["answer"]
    return item


def prepare(args):
    global TOKEN_PATH, RECORDS, TEMPLATE_TEXT
    assert digest(args.data) == DATA and digest(args.template) == TEMPLATE
    os.umask(0o077)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    TOKEN_PATH = args.tokenizer
    RECORDS = json.loads(args.data.read_bytes())
    TEMPLATE_TEXT = args.template.read_text(encoding="utf-8")
    assert len(RECORDS) == 503 and len({t["_id"] for t in RECORDS}) == 503
    assert all(
        template in TEMPLATE_TEXT for template in ("$DOC$", "$Q$", "$C_A$", "$C_D$")
    )
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with get_context("fork").Pool(args.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(row, range(len(RECORDS)))):
            rows.append(r)
            if i % 25 == 24:
                print(i + 1, "tokenized", flush=True)
    rows.sort(key=lambda t: sha256(t["id"].encode()).hexdigest())
    eligible = [t for t in rows if t["eligible"]]
    order = range(0, len(eligible), args.batch)
    batches = []
    for j, first in enumerate(order):
        part = eligible[first : first + args.batch]
        name = f"block{j:02d}.json"
        path = args.out / name
        path.write_text(json.dumps(part, separators=(",", ":")))
        batches.append({"file": name, "count": len(part), "sha256": digest(path)})
    shared = {
        "version": VERSION,
        "data_sha256": DATA,
        "template_sha256": TEMPLATE,
        "tokenizer_sha256": digest(TOKEN_PATH),
        "eligible": len(eligible),
        "total": len(rows),
        "batches": batches,
    }
    print(shared)
    for item in rows:
        item.pop("input", None)
        item.pop("answer", None)
    shared["samples"] = rows
    (args.out / "manifest.json").write_text(json.dumps(shared, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("template", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=64, choices=range(1, 81))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    prepare(p.parse_args())
