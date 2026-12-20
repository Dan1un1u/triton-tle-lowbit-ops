"""Prepare and score the 32K subset of LongBench v2 for paired C8 experiments.

The prompt is the upstream 0shot.txt. Use identical Qwen token IDs on each arm.
Only stored answers and IDs are used for scoring. No dataset or prompts in Git.
"""

import argparse
import json
import re
import struct
from collections import Counter
from hashlib import sha256
from pathlib import Path

N = 32768
DATA = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
TEMPLATE = "68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950"
MARKER = "_LONG_BENCH_PROMPT_"
TOKENS = struct.Struct("<32768I")


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("/models/float", local_files_only=True)


def prepare(folder):
    tok = tokenizer()
    raw = (folder / "data.json").read_bytes()
    template = (folder / "prompt.txt").read_bytes()
    assert sha256(raw).hexdigest() == DATA and sha256(template).hexdigest() == TEMPLATE
    records = json.loads(raw)
    del raw
    assert len(records) == 503 and len({r["_id"] for r in records}) == 503
    template = template.decode("utf8")
    for tag in ["$DOC$", "$Q$", "$C_A$", "$C_B$", "$C_C$", "$C_D$"]:
        assert template.count(tag) == 1
    prefix, suffix = tok.apply_chat_template(
        [{"role": "user", "content": MARKER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split(MARKER)
    root = folder / "prepared"
    root.mkdir(exist_ok=False)
    rows = []
    seen = set()
    with (root / "inputs.bin").open("xb") as output:
        for i, item in enumerate(records):
            text = template.replace("$DOC$", item["context"].strip()).replace(
                "$Q$", item["question"].strip()
            )
            for a in "ABCD":
                text = text.replace("$C_" + a + "$", item["choice_" + a].strip())
            ids = tok.encode(
                prefix + text + suffix, add_special_tokens=False, verbose=False
            )
            if len(ids) < N:
                continue
            kept = ids[: N // 2] + ids[-N // 2 :]
            blob = TOKENS.pack(*kept)
            digest = sha256(blob).hexdigest()
            assert digest not in seen
            seen.add(digest)
            assert item["answer"] in set("ABCD")
            output.write(blob)
            rows.append(
                {
                    "index": i,
                    "sha256": digest,
                    "uid": item["_id"],
                    "tokens": len(ids),
                    "domain": item["domain"],
                    "difficulty": item["difficulty"],
                    "length": item["length"],
                    "gold": item["answer"],
                }
            )
            if len(rows) % 50 == 0:
                print("PREPARED", len(rows), i + 1, flush=True)
    meta = {"data": DATA, "template": TEMPLATE, "rows": rows}
    (root / "manifest.json").write_text(json.dumps(meta, sort_keys=True))
    print("READY", len(rows), Counter(x["length"] for x in rows), flush=True)
    print(
        "MANIFEST",
        sha256((root / "manifest.json").read_bytes()).hexdigest(),
        flush=True,
    )


def check(folder):
    meta = json.loads((folder / "manifest.json").read_bytes())
    assert meta["data"] == DATA and meta["template"] == TEMPLATE
    items = meta["rows"]
    assert (folder / "inputs.bin").stat().st_size == len(items) * TOKENS.size
    assert 1 <= len(items) <= 503 and all(x["tokens"] >= N for x in items)
    assert len({x["uid"] for x in items}) == len(items)
    return items


def deploy(stage, source, *, reserve=False):
    """Copy the validated 32K token file only, leaving source texts off the worker."""
    import shutil

    from run import HERE, REPORTS

    if source is None:
        target = stage / "recall.py"
        shutil.copyfile(HERE / "recall.py", target)
        if reserve:
            text = target.read_text(encoding="utf8")
            assert text.count("USE_RESERVE = False") == 1
            target.write_text(
                text.replace("USE_RESERVE = False", "USE_RESERVE = True"),
                encoding="utf8",
            )
        return
    assert not reserve
    directory = source.resolve(strict=True)
    if REPORTS not in directory.parents or directory.name != "prepared":
        raise ValueError("Expected the private prepared directory under reports")
    check(directory)
    out = stage / "longbench"
    out.mkdir()
    for name in ("manifest.json", "inputs.bin"):
        if (directory / name).is_symlink():
            raise ValueError(name)
        shutil.copyfile(directory / name, out / name)
    check(out)
    shutil.copyfile(HERE / "longbench.py", stage / "recall.py")


def shadow_cases(items):
    """One fixed prompt per populated (domain, original length) cell, no labels."""
    chosen = {}
    for i, item in enumerate(items):
        cell = item["domain"], item["length"]
        pair = (item["sha256"], i)
        if cell not in chosen or pair < chosen[cell]:
            chosen[cell] = pair
    return sorted(i for _, i in chosen.values())


def input_rows(ranges):
    root = Path(__file__).resolve().parent / "longbench"
    rows = check(root)
    tok = tokenizer()
    with (root / "inputs.bin").open("rb") as f:
        for start, n in ranges:
            assert start >= 0 and 0 < n <= len(rows) - start
            f.seek(TOKENS.size * start)
            for i in range(start, start + n):
                blob = f.read(TOKENS.size)
                row = rows[i]
                assert sha256(blob).hexdigest() == row["sha256"]
                yield i, tok, (list(TOKENS.unpack(blob)), row["gold"], row)


def extract(text):
    plain = text.replace("*", "")
    for rule in (
        r"The correct answer is \(([A-D])\)",
        r"The correct answer is ([A-D])",
    ):
        if match := re.search(rule, plain):
            return match[1]
    return None


def score(tok, ids, gold, row):
    assert len(ids) == 128 and gold == row["gold"]
    end = next((i for i, t in enumerate(ids) if t == tok.eos_token_id), len(ids))
    text = tok.decode(ids[:end], skip_special_tokens=True)
    pred = extract(text)
    return {
        "uid": row["uid"],
        "gold": gold,
        "predicted": pred,
        "correct": int(pred == gold),
        "tokens_before_eos": end,
        "domain": row["domain"],
        "difficulty": row["difficulty"],
        "length": row["length"],
        "input_length": row["tokens"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    prepare(args.folder)
    check(args.folder / "prepared")
