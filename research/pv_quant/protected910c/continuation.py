"""Label-free continuation scoring on the 128 tokens immediately after a 32K prefix.

Build from document text only, without answer choices or prompts. Report average
negative log likelihood in nats and token accuracy, never the forced text or
logits. This is a paired diagnostic, separate from free generation and timings.
"""

import argparse
import json
import math
import shutil
import struct
from collections import Counter
from hashlib import sha256
from pathlib import Path

PROMPT = 32768
TAIL = 128
FORMAT = "lbv2-document-32768-128-v1"
BLOCK = struct.Struct(f"<{PROMPT + TAIL}I")


def prepare(raw, directory):
    from longbench import DATA, tokenizer

    data = raw.read_bytes()
    assert sha256(data).hexdigest() == DATA
    source = json.loads(data)
    del data
    assert len(source) == 503 and len({r["_id"] for r in source}) == len(source)
    directory.mkdir(mode=0o700)
    tok = tokenizer()
    rows = []
    skipped = Counter()
    used = set()
    docs = set()
    with (directory / "blocks.bin").open("xb") as out:
        for item in source:
            content = item["context"].strip()
            digest = sha256(content.encode("utf8")).hexdigest()
            if digest in docs:
                skipped["duplicate_text"] += 1
                continue
            docs.add(digest)
            ids = tok.encode(content, add_special_tokens=False, verbose=False)
            if len(ids) < PROMPT + TAIL:
                skipped["short"] += 1
                continue
            blob = BLOCK.pack(*ids[: PROMPT + TAIL])
            prompt = sha256(blob[: 4 * PROMPT]).hexdigest()
            if prompt in used:
                skipped["duplicate_prefix"] += 1
                continue
            used.add(prompt)
            rows.append(
                {
                    "prompt": prompt,
                    "target": sha256(blob[4 * PROMPT :]).hexdigest(),
                    "domain": item["domain"],
                    "tokens": len(ids),
                }
            )
            out.write(blob)
            if len(rows) % 50 == 0:
                print("TEXT", len(rows), flush=True)
    assert rows and len(rows) + sum(skipped.values()) == 503
    meta = {"format": FORMAT, "data": DATA, "rows": rows, "skipped": dict(skipped)}
    (directory / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
    print("READY", len(check(directory)), dict(skipped), flush=True)


def check(root):
    from longbench import DATA

    meta = json.loads((root / "metadata.json").read_bytes())
    assert meta["format"] == FORMAT and meta["data"] == DATA
    assert len(meta["rows"]) + sum(meta["skipped"].values()) == 503
    assert len({r["prompt"] for r in meta["rows"]}) == len(meta["rows"]) > 0
    with (root / "blocks.bin").open("rb") as stream:
        for r in meta["rows"]:
            buf = stream.read(BLOCK.size)
            assert len(buf) == BLOCK.size and r["tokens"] >= PROMPT + TAIL
            assert sha256(buf[: 4 * PROMPT]).hexdigest() == r["prompt"]
            assert sha256(buf[4 * PROMPT :]).hexdigest() == r["target"]
        assert not stream.read(1)
    return meta["rows"]


def stage_files(stage, dataset):
    from run import HERE, REPORTS

    src = dataset.resolve(strict=True)
    if REPORTS not in src.parents or src.name != "continuations":
        raise ValueError("expected continuations folder under reports")
    check(src)
    dst = stage / "continuations"
    dst.mkdir()
    for file in ("metadata.json", "blocks.bin"):
        if (src / file).is_symlink():
            raise ValueError(file)
        shutil.copyfile(src / file, dst / file)
    for f in ("continuation.py", "longbench.py"):
        shutil.copyfile(HERE / f, stage / f)
    check(dst)


def texts(start, count):
    root = Path(__file__).resolve().parent / "continuations"
    rows = check(root)
    assert 0 <= start < start + count <= len(rows)
    with (root / "blocks.bin").open("rb") as store:
        store.seek(start * BLOCK.size)
        for i in range(start, start + count):
            tokens = BLOCK.unpack(store.read(BLOCK.size))
            yield i, list(tokens[:PROMPT]), list(tokens[PROMPT:]), rows[i]


def measure(logits, tokens):
    """Compute the per-document loss in FP64 after both sampling and replay."""
    import torch

    assert len(logits) == len(tokens) == TAIL
    scores = torch.cat(logits, 0).cpu().double()
    assert scores.ndim == 2 and scores.size(0) == TAIL and scores.size(1) > max(tokens)
    labels = torch.tensor(tokens, dtype=torch.int64)
    preds = scores.argmax(1)
    nll = scores.logsumexp(1) - scores[torch.arange(TAIL), labels]
    assert nll.isfinite().all() and nll.min() >= -1e-10
    top = preds == labels
    return {
        "n": TAIL,
        "nll": float(nll.mean()),
        "correct": int(top.sum()),
        "nll_by_32": [float(v.mean()) for v in nll.split(32)],
    }


class Capture:
    """Keep the actual sampler, observe scores before it sees the forced tokens."""

    def __init__(self, runner, tokens, rank):
        from fixed_decode_tokens import FixedDecodeTokens

        self.replay = FixedDecodeTokens(runner, tokens)
        self.ref = list(tokens)
        self.rank = rank
        self.sequence = []
        self.replay.begin()

    def __call__(self, logits, spec_decode_metadata):
        if self.rank == 0:
            import torch

            assert logits.ndim == 2 and logits.shape[0] == 1 and logits.numel() > 100000
            assert logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
            self.sequence.append(logits.detach().clone())
        return self.replay(logits, spec_decode_metadata)

    def finish(self, runner):
        assert runner._sample is self
        runner._sample = self.replay.original
        count = self.replay.finish()
        assert count == TAIL
        result = {"rank": self.rank, "count": count, "observed": len(self.sequence)}
        if self.rank == 0:
            result.update(measure(self.sequence, self.ref))
        self.sequence.clear()
        return result


METHODS = """
    def flagos_text_begin(self,tokens):
        from continuation import Capture
        assert not isinstance(self.model_runner._sample,Capture)
        self.model_runner._sample=Capture(self.model_runner,tokens,self.rank)
        return self.rank

    def flagos_text_finish(self):
        return self.model_runner._sample.finish(self.model_runner)
"""


def start(engine, labels):
    assert len(labels) == TAIL
    ranks = engine.collective_rpc("flagos_text_begin", timeout=60, args=(labels,))
    assert sorted(ranks) == [0, 1]


def stop(engine):
    workers = sorted(
        engine.collective_rpc("flagos_text_finish", timeout=120),
        key=lambda x: x["rank"],
    )
    assert [w["rank"] for w in workers] == [0, 1]
    assert [w["count"] for w in workers] == [TAIL, TAIL]
    assert [w["observed"] for w in workers] == [TAIL, 0]
    result = workers[0]
    assert math.isfinite(result["nll"]) and result["nll"] >= -1e-9
    assert abs(result["nll"] - sum(result["nll_by_32"]) / 4) < 1e-8
    return {k: result[k] for k in ("n", "nll", "correct", "nll_by_32")} | {
        "replaced": [TAIL, TAIL]
    }


BF16_PHASE = """
    from continuation import texts, start, stop
    from e2e_bench_common import token_hash
    report=dict(completed=False, setup=config, physical_devices=DIES, retrieval=[],
               diagnostic="Document continuation loss. Forced original text. No timing.")
    for i in range(2):
        request(engine,ids,sampler,arm,f"warm-{i}")
    for case,prompt,labels,meta in texts(FIRST,COUNT):
        assert token_hash(prompt)==meta["prompt"] and token_hash(labels)==meta["target"]
        start(engine,labels)
        sample,generated=request(engine,prompt,sampler,arm,f"doc-{case}")
        result=stop(engine)
        assert list(generated)==labels and sample["output_token_sha256"]==meta["target"]
        result["output_token_sha256"]=meta["target"]
        report["retrieval"].append(dict(case=case,input_token_sha256=meta["prompt"],bf16=result))
        print("NLL",case,result["nll"],flush=True)
        write(output,report)
    assert len(report["retrieval"])==COUNT
    report["completed"]=True
    write(output,report)
"""


def inject_text(m, bench, *, grid=False):
    """Use the same dispatch, order and graph checks as the free-generation job."""
    m.replace_once(
        bench,
        "        from recall import input_rows, score",
        "        from continuation import texts, start, stop",
    )
    m.replace_once(
        bench,
        "Greedy retrieval. No forced tokens. No timing.",
        "Document continuation loss. Forced original text. No timing.",
    )
    m.replace_once(
        bench,
        "        for case,tok,(prompt,gold,locations) in input_rows([pv_cfg['recall']]):",
        """        for case,prompt,labels,text_meta in texts(*pv_cfg['recall']):
            assert token_hash(prompt)==text_meta["prompt"]
            assert token_hash(labels)==text_meta["target"]""",
    )
    m.replace_once(
        bench,
        "                sample = run(candidate,label)",
        """                start(engine,labels)
                sample = run(candidate,label)
                text_score=stop(engine)""",
    )
    m.replace_once(
        bench,
        "                result[mode] = dict(score(tok,generated,gold,locations),",
        """                assert list(generated)==labels and token_hash(generated)==text_meta["target"]
                result[mode] = dict(text_score,""",
    )
    tag = "SCORE4" if grid else "QA4"
    m.replace_once(
        bench,
        f'print("{tag}",case,*(result[x]["correct"] for x in modes),flush=True)',
        'print("NLL",case,*(result[x]["nll"] for x in modes),flush=True)',
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prepare(args.raw, args.directory)
