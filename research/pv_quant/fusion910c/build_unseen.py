"""Reserve previously unscored questions using route A's exact 32K protocol.

All 180 remaining distinct SQuAD questions, plus the next 512 distinct
HotpotQA questions. Never inspect model outputs during selection.
"""

from hashlib import sha256
import json
from pathlib import Path
import sys

PINS = {
    "prepare_short_qa.py": "cad95bcf78c873184a733d12b7d21560ea253603513529d61f0463a7a05ef04c",
    "fresh_inputs.py": "9daffd7dde6914a9d47e2ec9e4ac9eb564035dc075360bd6bb44ba10b4fd1471",
}
FIRST = "3003f4f2990d754d8529595b9eb136f01e23d1280a24d8e903938a163a65b9b1"
SECOND = "f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"
SPECS = (("squad", "dev-v2.0.json", 3, 60), ("hotpot", "hotpot-dev.json", 8, 64))


def read_verified(path, pin):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == pin
    return json.loads(raw)


def unused(pool, old, size, key, normalize):
    prior = {x[0] for x in old}
    used = {normalize(x[1]) for x in old}
    chosen = []
    for row in sorted(pool, key=key):
        text = normalize(row[1])
        if row[0] in prior or text in used:
            continue
        chosen.append(row)
        used.add(text)
    assert len(chosen) >= size
    return chosen[:size], len(chosen)


def build(root, tokenizer, output):
    from tokenizers import Tokenizer

    src = root / "fresh1/src"
    for k, v in PINS.items():
        assert sha256((src / k).read_bytes()).hexdigest() == v
    sys.path.insert(0, str(src))
    import prepare_short_qa as base
    import fresh_inputs as nxt

    assert base.digest(tokenizer) == nxt.TOKENIZER
    tok = Tokenizer.from_file(str(tokenizer))
    prev = [(root / "qa32/inputs", FIRST), (root / "fresh1/inputs", SECOND)]
    prior = {k: set() for k, *_ in SPECS}
    fingerprints = set()
    for folder, pin in prev:
        parent = read_verified(folder / "manifest.json", pin)
        assert (
            parent["template_sha256"] == base.TEMPLATE
            and parent["data_sha256"] == base.DATA
        )
        for batch in parent["batches"]:
            for item in read_verified(folder / batch["file"], batch["sha256"]):
                prior[item["domain"]].add(item["id"])
                fingerprints.add(item["request_sha256"])
    assert len(fingerprints) == 2048
    out = output / "fresh1/inputs"
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        version=base.VERSION,
        data_sha256=base.DATA,
        template_sha256=base.TEMPLATE,
        tokenizer_sha256=nxt.TOKENIZER,
        builder_sha256=base.digest(__file__),
        total=692,
        batches=[],
        sampling="next-unseen-180-512-v1",
        previous=[FIRST, SECOND],
        selection={},
    )
    for name, file, blocks, n in SPECS:
        texts, pool = getattr(base, name)(
            read_verified(root / "qa_public" / file, base.PINS[name])
        )
        first, second, _ = nxt.select(pool, name)
        old = first + second
        assert {base.key("row", name, q[0]) for q in old} == prior[name] and len(
            prior[name]
        ) == 1024
        chosen, left = unused(
            pool,
            old,
            blocks * n,
            lambda x: base.key("sample", name, x[0]),
            nxt.normalize,
        )
        assert left == (180 if name == "squad" else 6381)
        if name == "squad":
            assert len(set(q[3][0] for q in old + chosen)) == 1204
        manifest["selection"][name] = dict(count=len(chosen), remaining_before=left)
        encoded = nxt.encode_all(tok, name, texts, chosen)
        for _ in range(blocks):
            rows = [next(encoded) for i in range(n)]
            for r in rows:
                assert (
                    r["id"] not in prior[name]
                    and r["request_sha256"] not in fingerprints
                )
                prior[name].add(r["id"])
                fingerprints.add(r["request_sha256"])
            p = out / f"block{len(manifest['batches']):02d}.json"
            p.write_text(json.dumps(rows, separators=(",", ":")))
            manifest["batches"].append(
                dict(file=p.name, count=n, sha256=base.digest(p))
            )
        assert next(encoded, None) is None
    assert len(fingerprints) == 2740
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("Reserved", manifest["selection"], base.digest(path), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    build(*map(Path, sys.argv[1:]))
