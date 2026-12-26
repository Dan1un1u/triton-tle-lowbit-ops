"""Synthetic long-context retrieval with natural greedy decoding, no training text.

Every test contains eight distinct six-digit values. The query gives record IDs
only. Every 4K band contributes one value. Generated sequences are NOT forced.
Only the parsed numbers and token hashes are saved. Never include timings.
"""

import os
import random
import re
from pathlib import Path

REQUESTS = 24


def example(tok, i):
    if not 0 <= i < 376:
        raise ValueError(i)
    rng = random.Random(81934062 + i)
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
        "positions": positions,
        "ordered": ordered,
        "correct": sum(ordered),
        "exact": pred == gold,
        "retrieved": len(set(gold) & set(pred)),
        "tokens_before_eos": first_end,
    }


def inject(path, bf16):
    target = Path(path) / "bench_vllm_graph_32k.py"
    s = target.read_text()

    def rep(x, y):
        nonlocal s
        assert s.count(x) == 1, x
        s = s.replace(x, y)

    rep(
        "result.sampled_token_ids = self.tokens[sampled.dtype][self.index:self.index + 1].view_as(sampled)",
        "# Let the actual greedy choice pass unchanged.",
    )
    rep(
        '    if list(result.token_ids) != output:\n        raise RuntimeError("generated tokens differ from the fixed 910C trajectory")',
        "    assert len(result.token_ids)==OUTPUT_TOKENS",
    )
    rep(
        '        "output_token_sha256": OUTPUT_HASH,',
        '        "output_token_sha256": token_hash(result.token_ids),\n        "_generated": list(result.token_ids),',
    )
    rep(
        '    for stage, count in (("warmup", args.warmup), ("samples", args.repeats)):',
        """    from recall import example,score
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("/models/float",local_files_only=True)
    start_id, count = __RECALL_RANGE__
    inputs = [example(tok,start_id+k) for k in range(count)]
    report["recall_start"]=start_id
    report.pop("output_token_sha256")
    report.pop("input_token_sha256")
    report["diagnostic_only"]="Greedy retrieval, no token forcing, no timing"
    report["forced_tokens"]=0
    for stage, count in (("samples", args.repeats),):""",
    )
    if bf16:
        rep(
            "            sample = measure(engine, ids, output, sampler, index)",
            """            q_index=index
            ids,gold,pos=inputs[q_index]
            sample=measure(engine,ids,output,sampler,index)
            sample["arm"]=report["arm"]""",
        )
    else:
        rep(
            "            order=arms if index//len(arms)%2==0 else arms[::-1]",
            """            order=arms
            q_index=index//len(arms)
            ids,gold,pos=inputs[q_index]""",
        )
    rep(
        "            report[stage].append(sample)",
        """            sample["case"]=q_index
            sample["input_token_sha256"]=token_hash(ids)
            sample["retrieval"]=score(tok,sample.pop("_generated"),gold,pos)
            for metric in METRICS:
                sample.pop(metric,None)
            report[stage].append(sample)""",
    )
    start = s.index('    report["median"] =' if bf16 else '    report["arm_medians"]')
    stop = s.index("    if trace_after:", start)
    s = s[:start] + s[stop:]
    rep(
        'print("FLAGOS_GRAPH_RESULT", json.dumps(report["median"]), flush=True)',
        'print("RECALL",report["diagnostic_only"],flush=True)',
    )
    # The existing counter counts the observed decode steps. Label it explicitly.
    rep(
        '            "replaced": self.flagos_fixed_decode.finish(),',
        '            "observed": self.flagos_fixed_decode.finish(),',
    )
    rep(
        'replaced = {worker["replaced"] for worker in workers}',
        'replaced = {worker["observed"] for worker in workers}',
    )
    split = int(os.environ.get("PV_RECALL_SUITE", "0"))
    if split not in range(9):
        raise ValueError(
            "Expected 0 for initial, 1-3 for original holdout, 4-6 for window holdout, 7-8 for direct V"
        )
    block = (24 + 32 * (split - 1), 32) if split else (0, REQUESTS)
    if "PV_RECALL_PART" in os.environ:
        part = int(os.environ["PV_RECALL_PART"])
        assert split in (7, 8) and part in (0, 1) and not bf16
        block = (block[0] + 16 * part, 16)
    rep("__RECALL_RANGE__", repr(block))
    target.write_text(s)
