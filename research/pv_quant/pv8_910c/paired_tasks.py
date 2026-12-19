"""Deterministic 32K instruction probes. No network, model tensors or generated text in evidence."""

import re
from random import Random

KINDS = ("lookup", "two_keys", "join", "maximum")
DEPTHS = (2, 16, 29, 41, 57, 68, 82, 94)


def workload(tok, suite, index, length=32768):
    assert 0 <= index < 32 and 0 <= suite < 1000
    rnd = Random(90210 + suite * 1009 + index)
    kind = KINDS[index % 4]
    key, other = rnd.sample(range(10000, 99000), 2)
    keys = rnd.sample([v for v in range(10000, 99000) if v not in (key, other)], 2600)
    code, second, label, *noise = rnd.sample(range(100000, 999999), 2603)
    depth = DEPTHS[index // 4]
    d2 = DEPTHS[(5 * int(index // 4) + 3 + suite * 2) % 8]
    assert d2 != depth

    def record(k, n):
        return f"档案 {k} 的核验值是 {n}。\n"

    first = record(key, code)
    last = record(other, second)
    if kind == "lookup":
        question = f"请查出档案 {key} 的核验值，只回复这个六位数。"
        answer = [code]
    elif kind == "two_keys":
        question = f"依次给出档案 {key} 和档案 {other} 的核验值。只写两个六位数，中间用一个空格隔开。"
        answer = [code, second]
    elif kind == "join":
        first = f"批次 {label} 对应档案 {other}。\n"
        question = f"批次 {label} 对应的档案的核验值是多少？只回复这个六位数。"
        answer = [second]
    elif kind == "maximum":
        question = (
            f"档案 {key} 和档案 {other} 中，较大的核验值是多少？只回复较大的六位数。"
        )
        answer = [max(code, second)]

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    start = enc(
        "<|im_start|>user\n以下是一批档案的核验信息。请根据记录回答文末的问题。\n"
    )
    end = enc("\n" + question + "<|im_end|>\n<|im_start|>assistant\n")
    # The three kinds of distractor occur independently of the ground truth.
    rows = []
    for i, (k, n) in enumerate(zip(keys, noise, strict=True)):
        if kind == "join" and i % 4 == 1:
            rows.append(f"批次 {n} 对应档案 {keys[i - 1]}。\n")
        else:
            rows.append(record(k, n))
        if i % 5 == 1:
            rows.append(
                rnd.choice(
                    [
                        "资料已核定，存放于东区资料室。\n",
                        "复查完毕，本条与存档副本一致。\n",
                        "变更登记由复核员签字确认。\n",
                    ]
                )
            )
    background = enc("".join(rows))
    slots = sorted(
        [(length * depth // 100, enc(first)), (length * d2 // 100, enc(last))]
    )
    body = start[:]
    i = 0
    for at, entry in slots + [(length - len(end), end)]:
        n = at - len(body)
        assert 0 < n <= len(background) - i
        body.extend(background[i : i + n])
        i += n
        # Insert on a new line. This removes any accidental partial neighbor.
        body[-1] = enc("\n")[0]
        body.extend(entry)
    assert len(body) == length
    assert body.count(tok.token_to_id("<|im_start|>")) == 2
    assert body.count(tok.token_to_id("<|im_end|>")) == 1
    return body, {
        "index": index,
        "kind": kind,
        "depth": depth,
        "depth2": d2,
        "answer": answer,
    }


def score(tok, tokens, answer):
    out = list(tokens)
    eos = tok.token_to_id("<|im_end|>")
    if eos in out:
        out = out[: out.index(eos)]
    text = tok.decode(out, skip_special_tokens=False).strip()
    values = re.findall(r"[0-9]+", text)
    target = list(map(str, answer))
    return {
        "correct": values == target,
        "exact": text == " ".join(target),
        "response_tokens": len(out),
    }


def load_block(path, stage):
    """Only mount a manifest-validated block. Never import code from the input directory."""
    import json
    import shutil
    from pathlib import Path

    from prepare_longbench import DATA, TEMPLATE, VERSION, digest

    path = Path(path).resolve(strict=True)
    manifest = json.loads((path.parent / "manifest.json").read_text())
    assert manifest["data_sha256"] == DATA and manifest["version"] == VERSION
    assert manifest["template_sha256"] == TEMPLATE and manifest["total"] == 503
    assert manifest["tokenizer_sha256"] == digest(
        Path("/data/flagos-qwen3-int8-2507/models/int8/tokenizer.json")
    )
    (block,) = [b for b in manifest["batches"] if b["file"] == path.name]
    assert digest(path) == block["sha256"]
    assert 0 < block["count"] <= 80
    dst = stage / "longbench-block.json"
    shutil.copyfile(path, dst)
    assert digest(dst) == block["sha256"]
    return block


def get_benchmark():
    import json
    from pathlib import Path

    return json.loads(
        (Path(__file__).resolve().parent / "longbench-block.json").read_text()
    )


def long_pair(rows, index):
    import struct
    from hashlib import sha256

    row = rows[index]
    ids = row["input"]
    assert len(ids) == 32768 and row["tokens"] >= len(ids)
    assert sha256(struct.pack("<32768I", *ids)).hexdigest() == row["request_sha256"]
    return ids, {
        "id": row["id"],
        "index": index,
        "kind": row["domain"],
        "tokens": row["tokens"],
        "length_bin": row["length_bin"],
        "difficulty": row["difficulty"],
        "answer": row["answer"],
    }


def benchmark_score(tok, tokens, answer):
    # Match the official direct-answer parser after the first end-of-message.
    eos = tok.token_to_id("<|im_end|>")
    ids = list(tokens)
    if eos in ids:
        ids = ids[: ids.index(eos)]
    text = tok.decode(ids, skip_special_tokens=False).replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", text)
    if not match:
        match = re.search(r"The correct answer is ([A-D])", text)
    picked = match.group(1) if match else None
    return {"correct": picked == answer, "choice": picked, "response_tokens": len(ids)}
