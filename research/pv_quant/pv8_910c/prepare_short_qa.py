"""Rebuild an independent 32K short-answer panel from the two public dev sets.

No external data is imported as code. This is a project-specific test, NOT RULER.
The model sees source passages and question only. No answer is used to place text.
"""

import argparse
import json
import struct
from hashlib import sha256
from pathlib import Path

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


def build(tok, name, documents):
    texts, pool = (squad if name == "squad" else hotpot)(documents)
    assert len(pool) >= 512
    picks = sorted(pool, key=lambda q: key("sample", name, q[0]))[:512]
    assert len({x[0] for x in picks}) == 512

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    head = encode(HEADER)
    encoded = {
        k: encode(title + "\n" + body + "\n\n") for k, (title, body) in texts.items()
    }
    seen = set()
    for uid, question, answers, targets, cluster in picks:
        suffix = encode(SUFFIX.format(question.strip()))
        ids, starts, ndocs = fill(texts, encoded, head, suffix, uid, targets)
        # Protect message boundaries, including from strings in public passages.
        assert ids.count(tok.token_to_id("<|im_start|>")) == 2
        assert ids.count(tok.token_to_id("<|im_end|>")) == 1
        fingerprint = sha256(struct.pack("<32768I", *ids)).hexdigest()
        assert fingerprint not in seen
        seen.add(fingerprint)
        yield {
            "id": key("row", name, uid),
            "domain": name,
            "length_bin": cluster,
            "tokens": 32768,
            "difficulty": len(targets),
            "request_sha256": fingerprint,
            "answer": answers,
            "input": ids,
            "starts": starts,
            "docs": ndocs,
        }


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    a.out.mkdir(mode=0o700, exist_ok=False)
    manifest = {
        "data_sha256": DATA,
        "version": VERSION,
        "template_sha256": TEMPLATE,
        "tokenizer_sha256": digest(a.tokenizer),
        "total": 1024,
        "batches": [],
        "builder_sha256": digest(__file__),
        "assets": PINS,
    }
    seen = set()
    for name, pin in PINS.items():
        src = a.assets / (name + ".json")
        assert digest(src) == pin
        it = build(tok, name, json.loads(src.read_bytes()))
        for i in range(8):
            batch = [next(it) for _ in range(64)]
            path = a.out / f"block{len(manifest['batches']):02}.json"
            path.write_text(json.dumps(batch, separators=(",", ":")), encoding="utf-8")
            batch_info = {
                "count": len(batch),
                "file": path.name,
                "sha256": digest(path),
            }
            manifest["batches"].append(batch_info)
            seen.update(t["request_sha256"] for t in batch)
            print(name, path.name, len(seen), min(t["docs"] for t in batch), flush=True)
        assert next(it, None) is None
    assert len(seen) == 1024
    (a.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
