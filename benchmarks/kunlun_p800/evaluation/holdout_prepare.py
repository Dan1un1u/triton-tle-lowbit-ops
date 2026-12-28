"""P800 holdout v1. Keep the 910C short-QA template, salt and document packing."""

import argparse
import json
import random
import struct
from hashlib import sha256
from pathlib import Path

from lookup import example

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


def hotpot(rows):
    texts, pool = {}, []
    for q in rows:
        support = {name for name, _ in q["supporting_facts"]}
        assert support <= {name for name, _ in q["context"]}
        ks = []
        for name, parts in q["context"]:
            body = "".join(parts).strip()
            k = key(name, body)
            texts[k] = (name, body)
            ks.append(k)
        assert q["answer"] and ks
        pool.append(
            (q["_id"], q["question"], [q["answer"]], ks, key("cluster", q["_id"]))
        )
    return texts, pool


def fill(texts, encoded, prefix, suffix, uid, required):
    """Scatter intact source paragraphs; only the final filler may be cut."""
    from random import Random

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


def normalize(txt):
    return " ".join(txt.casefold().split())


def previous(pool, name, size=512):
    ranked = sorted(pool, key=lambda q: key("sample", name, q[0]))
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


TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
PROTOCOL = "p800-independent-32k-v1"
EACH = {"hotpot": 32, "squad": 16, "lookup": 16}


def select(pools, per_shard=EACH, size=512):
    """Exclude both previous selections, even rows never scored in P800."""
    excluded, questions, passages, identifiers = {}, set(), set(), set()
    for name, pool in pools.items():
        first, fresh, _ = previous(pool, name, size=size)
        excluded[name] = len(first + fresh)
        for uid, question, _, required, _ in first + fresh:
            identifiers.add(uid)
            questions.add(normalize(question))
            passages.update(required)
    out = {}
    for name, pool in pools.items():
        candidates = sorted(pool, key=lambda q: key("sample", name, q[0]))
        picked = []
        for q in candidates:
            uid, question, _, required, _ = q
            if uid in identifiers or normalize(question) in questions or passages.intersection(required):
                continue
            picked.append(q)
            identifiers.add(uid)
            questions.add(normalize(question))
            passages.update(required)
            if len(picked) == per_shard[name] * 6:
                break
        if len(picked) != per_shard[name] * 6:
            raise ValueError(f"{name} has only {len(picked)} eligible questions")
        out[name] = picked
    return out, excluded


def prompts(tok, texts, picked):
    def encode(txt):
        return tok.encode(txt, add_special_tokens=False).ids

    head = encode(HEADER)
    encoded = {k: encode(title + "\n" + body + "\n\n") for k, (title, body) in texts.items()}
    for uid, question, answers, targets, _ in picked:
        suffix = encode(SUFFIX.format(question.strip()))
        ids, _, _ = fill(texts, encoded, head, suffix, uid, targets)
        assert ids.count(tok.token_to_id("<|im_start|>")) == 2
        assert ids.count(tok.token_to_id("<|im_end|>")) == 1
        yield uid, ids, answers, []


def fingerprint(ids):
    return sha256(struct.pack("<32768I", *ids)).hexdigest()


def build(assets, model, out):
    from transformers import AutoTokenizer

    if not __debug__:
        raise RuntimeError("Run without Python -O")
    if digest(model / "tokenizer.json") != TOKENIZER:
        raise ValueError("Unexpected tokenizer")
    texts, pools = {}, {}
    for domain, make in (("hotpot", hotpot), ("squad", squad)):
        path = assets / (domain + ".json")
        if digest(path) != PINS[domain]:
            raise ValueError(f"Wrong public data file: {domain}")
        texts[domain], pools[domain] = make(json.loads(path.read_bytes()))
    chosen, excluded = select(pools)
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    items = {name: list(prompts(tok.backend_tokenizer, texts[name], batch))
             for name, batch in chosen.items()}
    items["lookup"] = [(i, *example(tok, i)) for i in range(1_000_000, 1_000_096)]
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    file = out / "questions.jsonl"
    with file.open("x", encoding="utf-8", newline="\n") as dest:
        for shard in range(6):
            group = [(domain, *row) for domain, n in EACH.items()
                     for row in items[domain][n * shard:n * (shard + 1)]]
            random.Random(5693 + shard).shuffle(group)
            for name, uid, ids, answers, positions in group:
                rows.append([name, str(uid), fingerprint(ids)])
                dest.write(json.dumps([name, ids, answers, positions], separators=(",", ":")) + "\n")
    assert len(rows) == len({r[2] for r in rows}) == 384
    manifest = dict(protocol=PROTOCOL, tokenizer=TOKENIZER, data=PINS, template=TEMPLATE,
                    excluded=excluded, cases=rows, file_sha256=digest(file))
    with (out / "manifest.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print(PROTOCOL, len(rows), digest(out / "manifest.json"))


def check(out):
    manifest = out / "manifest.json"
    pin = Path(__file__).with_name("holdout.sha256").read_text().strip()
    if digest(manifest) != pin:
        raise ValueError("Unexpected holdout manifest")
    data = json.loads(manifest.read_bytes())
    if data["protocol"] != PROTOCOL or digest(out / "questions.jsonl") != data["file_sha256"]:
        raise ValueError("Unexpected holdout data")
    return data


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["--check"]:
        check(Path(sys.argv[2]))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "model", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    build(args.assets, args.model, args.out)
