"""Fixed structured 32K holdout for local Attention checks only, not QA."""

import hashlib
import json
import random
import struct

FORMAT = "record-period-32k-v1"
WIDTHS = (16, 17, 18, 20, 24, 32, 33, 48, 64, 128, 256, 512)
OFFSETS = (0, 1, 3, 6, 8, 11, 12, 15)
TOTAL = len(WIDTHS) * len(OFFSETS)
N = 32768


def spec(i):
    if i not in range(TOTAL):
        raise ValueError(i)
    return WIDTHS[i % len(WIDTHS)], OFFSETS[i // len(WIDTHS)]


def line(width, index, rng):
    def digits(length):
        return "".join(str(rng.randrange(10)) for _ in range(length))

    # Each digit is a separate token for this model. The four fixed
    # fields between long digit strings form ordinary log-like rows.
    s = f"Record {index:04d} | cost " + digits(6)
    remain = width - 16
    j = 0
    while remain >= 9:
        label = ("code", "time", "type", "count")[j % 4]
        s += f" | {label} " + digits(6)
        remain -= 9
        j += 1
    if remain >= 4:
        s += " | sum " + digits(remain - 3)
    else:
        s += digits(remain)
    return s + "\n"


def example(tok, i):
    width, shift = spec(i)
    # For a fixed width keep the entire table identical across offsets.
    rng = random.Random(41052963 + width)
    lines = [line(width, j, rng) for j in range(N // width + 1)]
    text = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Read this ledger. Batch "
                + "7" * (shift + 1)
                + ".\n{{data}}\nList the first five costs without explanation.",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    a, b = text.split("{{data}}")
    left = tok.encode(a, add_special_tokens=False)
    right = tok.encode(b, add_special_tokens=False)
    pieces = tok(lines, add_special_tokens=False)["input_ids"]
    assert all(len(p) == width for p in pieces), (
        width,
        sorted({len(p) for p in pieces}),
    )
    total = N - len(left) - len(right)
    ledger = [t for p in pieces for t in p]
    ids = left + ledger[:total] + right
    assert len(ids) == N
    assert tok.decode(ids[len(left) : len(left) + width]) == lines[0]
    return ids, {
        "width": width,
        "shift": shift,
        "prefix": len(left),
        "complete_rows": total // width,
        "table": hashlib.sha256(struct.pack(f"<{len(ledger)}I", *ledger)).hexdigest(),
        "sha256": hashlib.sha256(struct.pack("<32768I", *ids)).hexdigest(),
    }


def input_rows(ranges):
    from recall import tokenizer

    tok = tokenizer()
    for start, count in ranges:
        for i in range(start, start + count):
            ids, meta = example(tok, i)
            yield i, tok, (ids, None, meta)


def check(manifest):
    assert manifest["format"] == FORMAT and len(manifest["rows"]) == TOTAL
    rows = manifest["rows"]
    assert len({r["sha256"] for r in rows}) == TOTAL
    for i, r in enumerate(rows):
        assert (r["width"], r["shift"]) == spec(i)
        assert r["complete_rows"] >= 63
        assert r["prefix"] - r["shift"] == rows[0]["prefix"]
        assert r["table"] == rows[i % len(WIDTHS)]["table"]
    return [r["sha256"] for r in rows]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    manifest = {
        "format": FORMAT,
        "rows": [p[2] for _, _, p in input_rows([(0, TOTAL)])],
    }
    check(manifest)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(manifest, f, indent=2)
    print("Recorded", TOTAL, "ledger hashes.")
