"""Blind, paragraph-disjoint SQuAD check of the T150 MLP.

Uses the project's pv-short32-v1 builder (prepare_short_qa.py,
cad95bcf78c873184a733d12b7d21560ea253603513529d61f0463a7a05ef04c).
Reproduce all 512 existing SQuAD inputs before building the complement.
Keep all questions and answer material out of the audit and out of Git.
"""

import argparse
import json
import struct
from hashlib import sha256
from pathlib import Path
from random import Random

from qa_extra import MANIFEST, commitment

TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
PINS = {
    "squad": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    "hotpot": "e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8",
}
VERSION = "pv-short32-v1"
HEADER = (
    "<|im_start|>user\nUse the following passages to answer the question. "
    "Write only the short answer, without explanation. For a yes/no question, "
    "write just yes or no.\n\n"
)
SUFFIX = "\n\nQuestion: {}\nAnswer:<|im_end|>\n<|im_start|>assistant\n"


def key(*parts):
    return sha256(
        json.dumps(
            [VERSION, *parts], ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


DATA = key(PINS["squad"], PINS["hotpot"])
TEMPLATE = key(HEADER, SUFFIX)


def squad(rows):
    texts, pool = {}, []
    for group in rows["data"]:
        title = group["title"].replace("_", " ")
        for para in group["paragraphs"]:
            body = para["context"].strip()
            k = key(title, body)
            if k in texts:
                continue
            texts[k] = (title, body)
            valid = [a for a in para["qas"] if not a["is_impossible"]]
            if not valid:
                continue
            q = min(valid, key=lambda a: key("pick", a["id"]))
            answers = sorted({a["text"] for a in q["answers"]})
            assert answers and all(a and a in body for a in answers)
            pool.append((q["id"], q["question"], answers, [k], key("cluster", title)))
    return texts, pool


def fill(texts, encoded, prefix, suffix, uid, required):
    """Scatter intact source paragraphs; only the final filler may be cut."""

    rng = Random(int(key("documents", uid), 16))
    fillers = []
    budget = 32768 - len(prefix) - len(suffix)
    need = budget - sum(len(encoded[k]) for k in required)
    assert need >= 0
    seen = {texts[k][0] for k in required}
    universe = list(texts)
    # Avoid title overlap for the required group. Additional titles may repeat.
    used = set(required)
    while need:
        k = rng.choice(universe)
        if k in used or texts[k][0] in seen:
            continue
        used.add(k)
        if len(encoded[k]) >= need:
            last = encoded[k][:need]
            break
        fillers.append(k)
        need -= len(encoded[k])
    else:
        last = []
    docs = fillers + list(required)
    rng.shuffle(docs)
    ids = list(prefix)
    starts = []
    for k in docs:
        if k in required:
            starts.append(len(ids))
        ids.extend(encoded[k])
    assert len(starts) == len(required)
    ids.extend(last)
    ids.extend(suffix)
    assert len(ids) == 32768
    return ids, starts, len(docs)


INDEX = "a6ea0b4b5e3b8988d6c024dbb46d6c3ffd50714a9c82ab33e6388bc1fd873cda"


def index(path):
    assert digest(path) == INDEX
    result = json.loads(path.read_bytes())
    assert result["total"] == 692 and result["replicated"] == 512
    return result["shards"]


def count(shard):
    assert 0 <= shard < 6
    return 115 + int(shard < 2)


def check(records, shard, content_sha, info):
    key = info[str(shard)]
    assert len(records) == key["n"] == count(shard)
    assert all(r["domain"] == "squad" for r in records)
    assert content_sha == key["sha256"]
    assert commitment(r["input_hash"] for r in records) == key["inputs"]


def install(folder, shard, dest):
    folder = Path(folder)
    key = index(folder / "index.json")[str(shard)]
    data = (folder / f"fixed{shard}.json").read_bytes()
    assert sha256(data).hexdigest() == key["sha256"]
    assert len(json.loads(data)) == key["n"] == count(shard)
    path = dest / "stage_inputs.json"
    path.write_bytes(data)
    assert digest(path) == key["sha256"]
    return key["sha256"]


def canonical(text):
    return " ".join(text.casefold().split())


def select(candidates):
    ranked = sorted(candidates, key=lambda row: key("sample", "squad", row[0]))
    assert len(ranked) == 1204 and len({q[3][0] for q in ranked}) == len(ranked)
    first = ranked[:512]
    seen = {canonical(q[1]) for q in first}
    previous = []
    for q in ranked[512:]:
        name = canonical(q[1])
        if name not in seen:
            seen.add(name)
            previous.append(q)
        if len(previous) == 512:
            break
    assert len(previous) == 512
    exclude = {canonical(q[1]) for q in previous}
    included = []
    for q in ranked:
        name = canonical(q[1])
        if name not in exclude:
            exclude.add(name)
            included.append(q)
    assert not {x[3][0] for x in previous}.intersection(x[3][0] for x in included)
    Random(15020261228).shuffle(included)
    return previous, included


def build(raw, vocabulary, previous, out):
    from tokenizers import Tokenizer

    assert digest(raw) == PINS["squad"] and digest(vocabulary) == TOKENIZER
    assert digest(previous) == MANIFEST
    original = json.loads(previous.read_bytes())["selection"]["squad"]
    tok = Tokenizer.from_file(str(vocabulary))
    texts, pool = squad(json.loads(raw.read_bytes()))
    before, after = select(pool)

    def encode(x):
        return tok.encode(x, add_special_tokens=False).ids

    head = encode(HEADER)
    docs = {
        k: encode(title + "\n" + body + "\n\n") for k, (title, body) in texts.items()
    }

    def make(q):
        uid, question, answers, required, cluster = q
        tail = encode(SUFFIX.format(question.strip()))
        ids, _, _ = fill(texts, docs, head, tail, uid, required)
        ident = key("row", "squad", uid)
        request = sha256(struct.pack("<32768I", *ids)).hexdigest()
        stamp = sha256((ident + "/" + request).encode("utf8")).hexdigest()[:20]
        return [stamp, cluster[:16]], request, ["squad", ids, answers]

    original_keys = set()
    for q, fingerprint in zip(before, original["items"]):
        z, req, _ = make(q)
        assert z == fingerprint
        original_keys.add(req)
    assert len(original_keys) == 512 == len(original["items"])
    out.mkdir(mode=0o700, exist_ok=False)
    items = {}
    seen = set(original_keys)
    for shard in range(6):
        qs = after[shard::6]
        records = []
        requests = []
        topics = []
        for q in qs:
            stamp, req, sample = make(q)
            assert req not in seen
            seen.add(req)
            requests.append(req)
            records.append(sample)
            topics.append(stamp[1])
        path = out / f"fixed{shard}.json"
        path.write_text(
            json.dumps(records, separators=(",", ":"), ensure_ascii=True),
            encoding="utf-8",
        )
        items[str(shard)] = dict(
            n=len(records),
            sha256=digest(path),
            inputs=commitment(requests),
            topics=topics,
        )
    metadata = dict(
        pinned_dataset=PINS["squad"],
        tokenizer=TOKENIZER,
        previous_manifest=MANIFEST,
        replicated=512,
        total=len(after),
        normalized_duplicates_excluded=len(pool) - len(before) - len(after),
        shards=items,
    )
    (out / "index.json").write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n"
    )
    index(out / "index.json")
    print(
        "verified prior",
        len(original_keys),
        "extra",
        len(after),
        "index",
        digest(out / "index.json"),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks must stay enabled")
    parser = argparse.ArgumentParser()
    for name in ("source", "tokenizer", "earlier", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.source, args.tokenizer, args.earlier, args.output)
