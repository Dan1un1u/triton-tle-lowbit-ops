"""Prepare and instrument one natural generation arm in its own disposable export."""

import hashlib
import json
import random
import struct
import sys
from pathlib import Path

TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
MANIFEST = "f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"


def prepare(root, shard, dst, count=64):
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
    (dst / "stage_inputs.json").write_text(json.dumps(rows[:count]))


def install(dst, custom):
    bench = dst / "bench_vllm_graph_32k.py"
    src = bench.read_text()

    def change(old, new):
        nonlocal src
        assert src.count(old) == 1, old
        src = src.replace(old, new)

    change(
        "result.sampled_token_ids = self.tokens[sampled.dtype][self.index:self.index + 1].view_as(sampled)",
        "# Observe the real greedy sampler without changing the tokens.",
    )
    change(
        '    if list(result.token_ids) != output:\n        raise RuntimeError("generated tokens differ from the fixed 910C trajectory")',
        "    assert len(result.token_ids)==OUTPUT_TOKENS",
    )
    change(
        '        "output_token_sha256": OUTPUT_HASH,',
        '        "output_token_sha256": token_hash(result.token_ids),\n        "_tokens": list(result.token_ids),',
    )
    change(
        '"replaced": self.flagos_fixed_decode.finish()',
        '"observed": self.flagos_fixed_decode.finish()',
    )
    change('worker["replaced"]', 'worker["observed"]')
    loop = (
        '    for stage, count in (("warmup", args.warmup), ("samples", args.repeats)):'
    )
    change(
        loop,
        """    from stage_eval import inputs, grade
    tok, samples = inputs()
    report.pop("input_token_sha256")
    report.pop("output_token_sha256")
    report["forced_tokens"] = 0
    assert args.repeats==len(samples)
"""
        + loop,
    )
    if custom:
        change(
            "            arms=['frozen', 'full_block127']",
            "            arms=['full_block127']",
        )
    change(
        "        for index in range(count):",
        """        for index in range(count):
            item = samples[index] if stage=="samples" else None
            if item is not None:
                ids = item[1]""",
    )
    change(
        "            report[stage].append(sample)",
        """            generated = sample.pop("_tokens")
            sample["input_token_sha256"] = token_hash(ids)
            if item is not None:
                sample["domain"]=item[0]
                sample["score"]=grade(tok,item,generated)
            report[stage].append(sample)""",
    )
    bench.write_text(src)


def inputs():
    from stage_lookup import example
    from transformers import AutoTokenizer

    assert (
        hashlib.sha256(Path("/models/float/tokenizer.json").read_bytes()).hexdigest()
        == TOKENIZER
    )
    tok = AutoTokenizer.from_pretrained("/models/float", local_files_only=True)
    rows = json.loads(Path(__file__).with_name("stage_inputs.json").read_bytes())
    for row in rows:
        if row[0] == "lookup":
            row[1:] = example(tok, row[1])
        assert len(row[1]) == 32768
    return tok, rows


def grade(tok, item, ids):
    if item[0] == "lookup":
        from stage_lookup import score

        r = score(tok, ids, item[2], item[3])
        return {
            "correct": r["exact"],
            "fields": r["correct"] / 8,
            "response_tokens": r["tokens_before_eos"],
        }
    from stage_qa import benchmark_score

    return benchmark_score(tok.backend_tokenizer, ids, item[2])


if __name__ == "__main__":
    root, shard, tree, arm = sys.argv[1:]
    dst = Path(tree) / "qwen3_int8"
    prepare(Path(root), int(shard), dst)
    install(dst, arm == "block")
