"""The next 512 questions per corpus, using exactly the original input protocol."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import prepare_short_qa as base

FIRST = "3003f4f2990d754d8529595b9eb136f01e23d1280a24d8e903938a163a65b9b1"
BUILDER = "cad95bcf78c873184a733d12b7d21560ea253603513529d61f0463a7a05ef04c"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
RULE = "next512-distinct-question-v1"


def normalize(txt):
    return " ".join(txt.casefold().split())


def select(pool, name, size=512):
    ranked = sorted(pool, key=lambda q: base.key("sample", name, q[0]))
    assert len(set(q[0] for q in ranked)) == len(ranked)
    original = ranked[:size]
    used = {normalize(q[1]) for q in original}
    fresh = []
    skipped = 0
    for q in ranked[size:]:
        tag = normalize(q[1])
        if tag in used:
            skipped += 1
            continue
        used.add(tag)
        fresh.append(q)
        if len(fresh) == size:
            break
    assert len(fresh) == size and len(original) == size
    return original, fresh, skipped


def encode_all(tok, name, texts, subset):
    def encode(txt):
        return tok.encode(txt, add_special_tokens=False).ids

    head = encode(base.HEADER)
    paragraphs = {
        k: encode(title + "\n" + body + "\n\n") for k, (title, body) in texts.items()
    }
    for uid, question, answers, targets, cluster in subset:
        tail = encode(base.SUFFIX.format(question.strip()))
        ids, starts, n = base.fill(texts, paragraphs, head, tail, uid, targets)
        assert ids.count(tok.token_to_id("<|im_start|>")) == 2
        assert ids.count(tok.token_to_id("<|im_end|>")) == 1
        yield dict(
            id=base.key("row", name, uid), domain=name, length_bin=cluster,
            tokens=32768, difficulty=len(targets),
            request_sha256=sha256(struct.pack("<32768I", *ids)).hexdigest(),
            answer=answers, input=ids, starts=starts, docs=n,
        )


def anonymous(row):
    identity = row["id"] + "/" + row["request_sha256"]
    return sha256(identity.encode("utf8")).hexdigest()[:20]


def pack_domain(args, tok, summary, name, old_spec):
    source = args.assets / (name + ".json")
    assert base.digest(source) == base.PINS[name]
    texts, pool = getattr(base, name)(json.loads(source.read_bytes()))
    old, fresh, skipped = select(pool, name)
    assert not {normalize(q[1]) for q in fresh}.intersection(normalize(q[1]) for q in old)
    prior, ids, inputs = [], set(), set()
    for spec in old_spec:
        path = args.first / spec["file"]
        assert base.digest(path) == spec["sha256"]
        for row in json.loads(path.read_bytes()):
            assert row["domain"] == name
            prior.append(anonymous(row))
            ids.add(row["id"])
            inputs.add(row["request_sha256"])
    assert len(prior) == len(ids) == len(inputs) == 512
    assert {base.key("row", name, q[0]) for q in old} == ids
    if name == "squad":
        assert len({q[3][0] for q in old + fresh}) == 1024
    stream = encode_all(tok, name, texts, fresh)
    groups = []
    for _ in range(8):
        block = [next(stream) for i in range(64)]
        dest = args.out / f"block{len(summary['batches']):02}.json"
        dest.write_text(json.dumps(block, separators=(",", ":")), encoding="utf8")
        for row in block:
            assert row["id"] not in ids and row["request_sha256"] not in inputs
            ids.add(row["id"])
            inputs.add(row["request_sha256"])
            groups.append([anonymous(row), row["length_bin"][:16]])
        summary["batches"].append(dict(count=64, file=dest.name, sha256=base.digest(dest)))
    assert next(stream, None) is None
    assert len(ids) == len(inputs) == 1024 and len(groups) == 512
    summary["selection"][name] = dict(
        items=groups, original=base.key("roster", prior), duplicate_texts_skipped=skipped,
        candidates=len(pool),
    )
    print(name, "skipped", skipped, "new", len(groups), "no repeated question or input")


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "tokenizer", "first", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    assert base.digest(base.__file__) == BUILDER
    assert base.digest(args.tokenizer) == TOKENIZER
    manifest = args.first / "manifest.json"
    assert base.digest(manifest) == FIRST
    old = json.loads(manifest.read_bytes())
    assert old["builder_sha256"] == BUILDER and len(old["batches"]) == 16
    assert old["data_sha256"] == base.DATA and old["template_sha256"] == base.TEMPLATE
    tok = Tokenizer.from_file(str(args.tokenizer))
    args.out.mkdir(exist_ok=False, mode=0o700)
    summary = dict(
        old, builder_sha256=base.digest(__file__), batches=[],
        sampling=RULE, previous=FIRST, selection={},
    )
    for i, domain in enumerate(("squad", "hotpot")):
        pack_domain(args, tok, summary, domain, old["batches"][8*i:8*i+8])
    assert len({r[0] for x in summary["selection"].values() for r in x["items"]}) == 1024
    out = args.out / "manifest.json"
    out.write_text(json.dumps(summary, ensure_ascii=True, indent=2)+"\n", encoding="utf8")
    print("manifest", base.digest(out))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep validation enabled")
    main()
