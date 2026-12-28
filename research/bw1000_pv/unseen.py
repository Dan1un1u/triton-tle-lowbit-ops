"""Pre-register and reconstruct independent 384-prompt panels, outside Git.

Export the two legacy builders locally. Build inside the existing offline image
with verified corpora, the original T150 cases and local tokenizer mounted read-only.
No candidate output is used for selection. Never commit the input files or answers.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import random
import struct
import subprocess
import types

BUILDERS = {
    "prepare_short_qa.py": "cad95bcf78c873184a733d12b7d21560ea253603513529d61f0463a7a05ef04c",
    "fresh_inputs.py": "9daffd7dde6914a9d47e2ec9e4ac9eb564035dc075360bd6bb44ba10b4fd1471",
}
ORIGIN = "b78ae80169bc771fff3eac7307504eb3a3d7ed34:research/pv_quant/pv8_910c/"
LOOKUP = "d7a02efbdf5e2636c5e8407d1ac9b24d5d606c00101ad2c2b206eb1cefac17ad"
PRIMARY = "5e4aae417ac07b5e6039e8bf8ace708cf924fc9ec99dc4cb2608a4e0eec36714"
PROTOCOL = "bw-followup-distinct-v1"
# Assigned after packaging, before any inference on this set.
SEAL = "cdf4662754c99efdafd625a482d14d761639f321faee75f209e289cda1482417"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def token_hash(ids):
    assert len(ids) == 32768
    return sha256(struct.pack("<32768I", *ids)).hexdigest()


def export(out):
    out.mkdir(exist_ok=False, parents=True, mode=0o700)
    for name, expected in BUILDERS.items():
        data = subprocess.check_output(["git", "show", ORIGIN + name])
        assert sha256(data).hexdigest() == expected
        (out / name).write_bytes(data)


def load_builders(source):
    # Do not add the public asset directory to sys.path.
    import sys
    for name, expected in BUILDERS.items():
        data = (source / name).read_bytes()
        assert sha256(data).hexdigest() == expected
        module = name.removesuffix(".py")
        obj = types.ModuleType(module)
        sys.modules[module] = obj
        exec(compile(data, name, "exec"), obj.__dict__)
    return sys.modules["prepare_short_qa"], sys.modules["fresh_inputs"]


def questions(pool, domain, count, base, fresh):
    old, recent, _ = fresh.select(pool, domain)
    used = {fresh.normalize(row[1]) for row in old + recent}
    old_ids = {r[0] for r in old + recent}
    selected = []
    # Same deterministic hash ranking. Exclude BOTH historical 512-item
    # panels per domain and duplicate questions (including case/whitespace).
    for row in sorted(pool, key=lambda q: base.key("sample", domain, q[0])):
        tag = fresh.normalize(row[1])
        if row[0] in old_ids or tag in used:
            continue
        used.add(tag)
        selected.append(row)
        if len(selected) == count:
            return selected
    raise ValueError(f"Insufficient unseen questions for {domain}: {len(selected)}")


def panel_rows(pool, domain, count, base, fresh, series):
    # Select by fixed source order before tokenization or access to predictions.
    assert series in (1, 2)
    rows=questions(pool, domain, series*count, base, fresh)
    known=rows[:-count]
    picked=rows[-count:]
    assert len(picked)==count and len(known)==(series-1)*count
    for key in (lambda q:q[0], lambda q:fresh.normalize(q[1])):
        assert set(map(key,picked)).isdisjoint(map(key,known))
    return picked


def build(source, cases, tokenizer, out, series=1):
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    base, fresh = load_builders(source)
    primary = json.loads((cases / "source.json").read_bytes())
    assert sha256(json.dumps(primary, sort_keys=True).encode()).hexdigest() == PRIMARY
    assert digest(tokenizer / "tokenizer.json") == fresh.TOKENIZER
    raw = Tokenizer.from_file(str(tokenizer / "tokenizer.json"))
    bot = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
    assert series in (1, 2)
    start=2048+(series-1)*96
    protocol=PROTOCOL if series==1 else "bw-followup-distinct-v2"
    result = dict(protocol=protocol, parent=PRIMARY, builders=BUILDERS, source=base.PINS,
                  lookup=LOOKUP, tokenizer=fresh.TOKENIZER, lookup_seeds=[start, start+96],
                  excluded_qa_per_domain=1024, inputs={}, identities={}, files={})
    deck = [[] for _ in range(6)]
    def add(i, item, identity, group):
        h = token_hash(item[1])
        assert h not in result["inputs"] and h not in primary["inputs"]
        assert identity not in result["identities"]
        result["inputs"][h] = item[0]
        result["identities"][identity] = [h, group]
        deck[i].append(item)

    for name, n in (("squad", 16), ("hotpot", 32)):
        src = source / (name + ".json")
        assert digest(src) == base.PINS[name]
        texts, pool = getattr(base, name)(json.loads(src.read_bytes()))
        rows = panel_rows(pool, name, n*6, base, fresh, series)
        print(name, len(pool), len(rows), flush=True)
        for j, row in enumerate(fresh.encode_all(raw, name, texts, rows)):
            assert token_hash(row["input"]) == row["request_sha256"]
            add(j // n, [name, row["input"], row["answer"]], row["id"], row["length_bin"][:16])

    data = (cases / "stage_lookup.py").read_bytes()
    assert sha256(data).hexdigest() == LOOKUP
    # Only the admissible seed interval changes. Preserve all record generation,
    # output fields, position checks, prompts and the exact evaluation script.
    literal = b"if not 0 <= i < 376:"
    assert data.count(literal) == 1
    ext = types.ModuleType("bw_lookup_next")
    allowed=f"if not {start} <= i < {start+96}:".encode()
    exec(compile(data.replace(literal, allowed), "extended_lookup", "exec"), ext.__dict__)
    for j in range(96):
        seed = start+j
        ident = base.key("lookup", seed)
        add(j//16, ["lookup", *ext.example(bot, seed)], ident, ident[:16])
    out.mkdir(exist_ok=False, mode=0o700)
    for i, example in enumerate(deck):
        assert len(example) == 64
        random.Random(5693+i).shuffle(example)
        name = f"shard{i}.json"
        (out / name).write_bytes(json.dumps(example, separators=(",", ":")).encode())
        result["files"][name] = digest(out / name)
    assert len(result["inputs"]) == len(result["identities"]) == 384
    info = out / "panel.json"
    info.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print("seal", digest(info))
    if series==1:
        assert digest(info) == SEAL


def verify(where):
    path = where / "panel.json"
    assert not path.is_symlink() and SEAL and digest(path) == SEAL
    meta = json.loads(path.read_bytes())
    assert meta["parent"] == PRIMARY and meta["protocol"] == PROTOCOL
    assert set(meta["files"]) == {f"shard{i}.json" for i in range(6)}
    for name, want in meta["files"].items():
        assert not (where / name).is_symlink() and digest(where / name) == want
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "build", "verify"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--cases", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--series",type=int,choices=(1,2),default=1)
    args = p.parse_args()
    if args.action == "export":
        export(args.out)
    if args.action == "build":
        build(args.source, args.cases, args.tokenizer, args.out, args.series)
    if args.action == "verify":
        print(len(verify(args.out)["inputs"]), SEAL)
