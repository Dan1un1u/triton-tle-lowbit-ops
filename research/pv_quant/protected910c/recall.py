"""Synthetic long-context retrieval with natural greedy decoding, no training text.

Every test contains eight distinct six-digit values. The query gives record IDs
only. Every 4K band contributes one value. Generated sequences are NOT forced.
Keep numeric runs for format diagnostics. Do not save decoded text or prompts.
"""

import random
import re

REQUESTS = 216
PRIMARY = 81934062
RESERVE = 2026122100
USE_RESERVE = False
SEED = RESERVE if USE_RESERVE else PRIMARY


def example(tok, i):
    if not 0 <= i < 216:
        raise ValueError(i)
    rng = random.Random(SEED + i)
    values = rng.sample(range(100000, 1000000), 3000)
    formats = (
        "Row {r:04d} | value {v}\n",
        "第{r:04d}条，编号 {v}。\n",
        '<item key="{r:04d}" value="{v}"/>\n',
    )
    rows = [formats[i % len(formats)].format(r=j, v=v) for j, v in enumerate(values)]
    names = list(range(8))
    rng.shuffle(names)
    cn = i % len(formats) == 1

    def envelope(keys):
        fmt = ", ".join(f"{k:04d}" for k in keys)
        if cn:
            msg = (
                "请阅读下列记录，按最后指定的顺序查表。\n{{rows}}\n请按这个顺序返回各条记录的六位编号 "
                + fmt
                + "。只输出这八个六位数，用英文逗号分隔。不要包含行号或解释。"
            )
        else:
            msg = (
                "Look up the values in this table.\n{{rows}}\nReturn the six-digit values for these record keys, in this order "
                + fmt
                + ". Return exactly eight six-digit numbers, comma separated. No keys or explanation."
            )
        text = tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        a, b = text.split("{{rows}}")
        return (
            tok.encode(a, add_special_tokens=False),
            tok.encode(b, add_special_tokens=False),
        )

    left, right = envelope([0] * 8)
    parts = tok(rows, add_special_tokens=False)["input_ids"]
    positions = []
    content = []
    for seq in parts:
        positions.append(len(left) + len(content))
        content.extend(seq)
    assert len(content) > 32768
    keys = [
        rng.choice(
            [
                j
                for j, p in enumerate(positions)
                if k * 4096 + 384 <= p < (k + 1) * 4096 - 384
            ]
        )
        for k in names
    ]
    a, b = envelope(keys)
    assert left == a and len(b) == len(right)
    ids = a + content[: 32768 - len(a) - len(b)] + b
    pos = [positions[j] for j in keys]
    gold = [str(values[j]) for j in keys]
    assert all(
        tok.decode(ids[p : p + len(parts[j])]) == rows[j]
        for p, j in zip(pos, keys, strict=True)
    )
    assert sorted(p // 4096 for p in pos) == list(range(8)) and len(ids) == 32768
    return ids, gold, pos


def score(tok, ids, gold, positions):
    assert len(ids) == 128 and len(gold) == len(set(gold)) == 8
    first_end = next((i for i, t in enumerate(ids) if t == tok.eos_token_id), len(ids))
    output = tok.decode(ids[:first_end], skip_special_tokens=True)
    pred = re.findall(r"(?<!\d)[0-9]{6}(?!\d)", output)
    ordered = [k < len(pred) and pred[k] == v for k, v in enumerate(gold)]
    return {
        "gold": gold,
        "predicted": pred,
        # Diagnostic only. Keep the exact historical six-digit-only scoring rule.
        "table_seed": SEED,
        "digit_runs": re.findall(r"\d+", output),
        "positions": positions,
        "ordered": ordered,
        "correct": sum(ordered),
        "exact": pred == gold,
        "retrieved": len(set(gold) & set(pred)),
        "tokens_before_eos": first_end,
    }


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("/models/float", local_files_only=True)


def input_rows(ranges):
    tok = tokenizer()
    for start, num in ranges:
        for i in range(start, start + num):
            yield i, tok, example(tok, i)
