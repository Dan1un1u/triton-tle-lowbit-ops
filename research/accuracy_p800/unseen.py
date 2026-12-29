"""Third-round held-out evaluation after policy lock. No private prompts under Git."""
from collections import Counter
import json
from pathlib import Path
import random

import holdout_prepare as h

PROTOCOL = "p800-attribution-fresh-576-v1"
EACH = dict(hotpot=40, squad=14, lookup=42)
LOCK = Path(__file__).with_name("lock.json")


def choose(pools):
    # Exact prefix of the published selection, followed by eligible unseen items.
    all_choices, history = h.select(pools, {"hotpot": 72, "squad": 30})
    previous, excluded = h.select(pools)
    assert history == excluded == {"hotpot": 1024, "squad": 1024}
    ids, normalized, passages = set(), set(), set()
    remaining = {}
    for k, selected in previous.items():
        assert selected == all_choices[k][:len(selected)]
        remaining[k] = all_choices[k][len(selected):]
        old1, old2, _ = h.previous(pools[k], k)
        for uid, question, _, required, _ in old1 + old2 + selected:
            ids.add(uid)
            normalized.add(h.normalize(question))
            passages.update(required)
    for items in remaining.values():
        for uid, question, _, required, _ in items:
            assert uid not in ids and h.normalize(question) not in normalized
            assert not passages.intersection(required)
            ids.add(uid)
            normalized.add(h.normalize(question))
            passages.update(required)
    return remaining


def build(assets, model, old, out):
    from transformers import AutoTokenizer
    from fresh_lookup import example
    assert __debug__ and h.digest(model / "tokenizer.json") == h.TOKENIZER
    known = h.check(old)
    pools, texts = {}, {}
    for k, build_pool in (("hotpot", h.hotpot), ("squad", h.squad)):
        path = assets / (k + ".json")
        assert h.digest(path) == h.PINS[k]
        texts[k], pools[k] = build_pool(json.loads(path.read_bytes()))
    groups = choose(pools)
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    rows = {k: list(h.prompts(tok.backend_tokenizer, texts[k], picked)) for k, picked in groups.items()}
    rows["lookup"] = [(i, *example(tok, i)) for i in range(2_000_000, 2_000_252)]
    assert all(len(rows[k]) == 6*v for k, v in EACH.items())
    cases = []
    inputs = out / "questions.jsonl"
    with inputs.open("x", encoding="utf8", newline="\n") as f:
        for i in range(6):
            batch = [(k, *row) for k, n in EACH.items() for row in rows[k][i*n:(i+1)*n]]
            random.Random(104729 + i).shuffle(batch)
            for domain, uid, ids, answers, pos in batch:
                assert len(ids) == 32768
                cases.append([domain, str(uid), h.fingerprint(ids)])
                f.write(json.dumps([domain, ids, answers, pos], separators=(",", ":")) + "\n")
    assert len({c[2] for c in cases}) == len(cases) == 576
    assert not {c[2] for c in known["cases"]}.intersection(c[2] for c in cases)
    assert not {(c[0], c[1]) for c in known["cases"]}.intersection((c[0], c[1]) for c in cases)
    data = dict(protocol=PROTOCOL, tokenizer=h.TOKENIZER, template=h.TEMPLATE, data=h.PINS,
                prior=h.digest(old/"manifest.json"), excluded=dict(hotpot=1216, squad=1120),
                cases=cases, file_sha256=h.digest(inputs))
    path = out / "manifest.json"
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n")
    print(PROTOCOL, len(cases), h.digest(path))


def validate_unseen(path):
    lock = json.loads(LOCK.read_bytes())
    assert __debug__ and h.digest(path/"manifest.json") == lock["manifest"]
    d = json.loads((path / "manifest.json").read_bytes())
    assert d["protocol"] == PROTOCOL and d["file_sha256"] == h.digest(path/"questions.jsonl")
    assert d["data"] == h.PINS and d["template"] == h.TEMPLATE and d["tokenizer"] == h.TOKENIZER
    assert len({c[2] for c in d["cases"]}) == len(d["cases"]) == 576
    assert Counter(c[0] for c in d["cases"]) == {k: 6*v for k, v in EACH.items()}
    return d


if __name__ == "__main__":
    build(*map(Path, ("/assets", "/model", "/old", "/out")))
