"""Build two predeclared extra retrieval sets, using A's template and B's seeded generator.

Only use blocks 02..05 for scoring. The leading 96 ledger guards are identical by
construction. Their checksums protect tokenizer and formatting compatibility.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

SEEDS = (2026122500, 2026123000)
PROTOCOL = "26ad0d4718d5b9c1b4aa669b739ba7e598669d1d10f0ce2137b338f85fa5fe92"
GENERATOR = "0fb681a904523d8640d558fa1743681110733e4657e6cdf718352de512ec5472"
BASE = "b5ffa1a4735acfbd288d04fa063a8d5de3496572bb2a6557c3729917044407db"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build(source, generator, target):
    assert digest(source / "record_protocol.py") == PROTOCOL
    assert digest(generator / "recall.py") == GENERATOR
    assert digest(source / "inputs/manifest.json") == BASE
    sys.path[0:0] = [str(source), str(generator)]
    import record_protocol as api
    for name, pin in api.PINS.items():
        assert digest(source / "record_inputs" / name) == pin
    import recall
    from record_inputs import recall as old

    assert Path(recall.__file__).resolve() == generator / "recall.py"
    assert Path(old.__file__).resolve() == source / "record_inputs/recall.py"
    assert recall.REQUESTS == old.REQUESTS == 216
    tok = recall.tokenizer()
    for i in (0, 19, 215):
        assert recall.example(tok, i) == old.example(tok, i)
    old.example = recall.example
    primary = json.loads((source / "inputs/manifest.json").read_bytes())
    seen = {x["request_sha256"] for x in primary["rows"]}
    assert len(seen) == 312
    for seed in SEEDS:
        assert all(abs(seed - s) >= 216 for s in (recall.PRIMARY, recall.RESERVE))
        recall.SEED = seed
        base = target / str(seed) / "records1"
        base.mkdir(mode=0o700, parents=True, exist_ok=False)
        out = base / "inputs"
        api.prepare(out)
        meta = out / "manifest.json"
        data = json.loads(meta.read_bytes())
        assert data["batches"][:2] == primary["batches"][:2]
        new = {r["request_sha256"] for r in data["rows"][96:]}
        assert len(new) == 216 and not new & seen
        seen.update(new)
        data.update(generator=GENERATOR, seed=seed, primary=BASE)
        meta.write_bytes((json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode())
        print("MANIFEST", seed, digest(meta), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "generator", "target"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    build(a.source.resolve(), a.generator.resolve(), a.target.resolve())
