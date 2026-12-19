"""Construct unlabeled development prompts from the excluded short split.

Use the public template, Qwen tokenizer and version pins from the local
regression harness. No questions in these prompts appear in the 387 scored pairs.
"""

import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 4:
        raise SystemExit(
            "development.py MANIFEST ASSET_DIR articles|mixed|chat|extra WORK --mid WORK ... --transfer"
        )
    manifest_path = Path(sys.argv.pop(1)).resolve(strict=True)
    data = Path(sys.argv.pop(1)).resolve(strict=True)
    variant = sys.argv.pop(1)
    if not __debug__:
        raise RuntimeError("Assertions are required")
    assert variant in ("articles", "mixed", "chat", "extra")
    import live
    from prepare_longbench import DATA, TEMPLATE, VERSION, digest

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["data_sha256"] == digest(data / "data.json") == DATA
    assert (
        manifest["version"] == VERSION
        and manifest["template_sha256"] == digest(data / "0shot.txt") == TEMPLATE
    )
    short = [z for z in manifest["samples"] if not z["eligible"]]
    assert len(short) == 116 and all(z["tokens"] < 32768 for z in short)
    actual = json.loads((data / "data.json").read_bytes())
    source = {z["_id"]: z for z in actual}

    def pick(domain, i):
        z = sorted(
            (u for u in short if u["domain"] == domain), key=lambda t: -t["tokens"]
        )[i]
        return source[z["id"]]

    groups = {
        "articles": [("Multi-Document QA", 0), ("Single-Document QA", 0)],
        "mixed": [
            ("Code Repository Understanding", 0),
            ("Long In-context Learning", 0),
        ],
        "chat": [("Long-dialogue History Understanding", 0), ("Multi-Document QA", 1)],
        "extra": [("Single-Document QA", 1), ("Long Structured Data Understanding", 0)],
    }
    base, other = [pick(*z) for z in groups[variant]]
    prompt = (data / "0shot.txt").read_text(encoding="utf-8")
    for token, k in {
        "DOC": "context",
        "Q": "question",
        **{"C_" + c: "choice_" + c for c in "ABCD"},
    }.items():
        v = base[k].strip()
        if k == "context":
            v = v + "\n\n" + other["context"].strip()
        prompt = prompt.replace("$" + token + "$", v)
    prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
    parent = live.patch

    def custom(m, stage, args, cfg):
        assert args.transfer and args.natural and not args.shift and not args.rounds
        parent(m, stage, args, cfg)
        (stage / "long-context.txt").write_text(prompt, encoding="utf8")
        (stage / "heldout.py").write_text(
            """def code_prompt(n):
    from pathlib import Path
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('/models/int8/tokenizer.json')
    ids=tok.encode((Path(__file__).parent/'long-context.txt').read_text(),add_special_tokens=False).ids
    assert len(ids)>n
    return ids[:n//2]+ids[-n//2:]
""",
            encoding="utf8",
        )
        m.replace_once(
            stage / "bench_c8_vllm_32k.py",
            "synthetic-python-static-kv-v1",
            "public-short-composed-" + variant,
        )

    live.patch = custom
    live.main()


if __name__ == "__main__":
    main()
