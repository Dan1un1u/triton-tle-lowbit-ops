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


SEAL2 = "9d610d04404ba7a449f2ff57717f5b8e46b0f5222c5079bab4da1b5ba04940ff"
PROTOCOLS={SEAL:PROTOCOL, SEAL2:"bw-followup-distinct-v2"}
# MoE-only, pre-registered before candidate selection. The original panels
# and inputs remain byte-identical. See ../moe_bw1000/panels.py.
SEAL3="70483650e0bba6229961a5996693fa9a39cf48c07741d21845e1dc67c9e0753d"
SEAL4="000d117f8ebce65b0d6d65807af851fb2d30556f33a4d66a690252a639579361"
SEAL5="0da9d927ae2d6b1019e49a5fcf115c7c8afb00176af69382c5309ad5a43a324a"
PROTOCOLS.update({SEAL3:"bw-moe-reserve-v3",SEAL4:"bw-moe-reserve-v4",SEAL5:"bw-moe-reserve-v5"})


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


def squad_supplement(data, pool, base, fresh, count=12):
    """Second question on historical passages. Never reuse a QA pair or paragraph within this panel."""
    old, _, _ = fresh.select(pool, "squad")
    allowed={r[3][0] for r in old}
    used_ids={r[0] for r in pool}
    used_names={fresh.normalize(r[1]) for r in pool}
    options=[]
    for group in data["data"]:
        title=group["title"].replace("_"," ")
        for para in group["paragraphs"]:
            body=para["context"].strip()
            section=base.key(title,body)
            if section not in allowed:
                continue
            for q in para["qas"]:
                if q["is_impossible"] or q["id"] in used_ids:
                    continue
                answers=sorted({a["text"] for a in q["answers"]})
                assert answers and all(a and a in body for a in answers)
                options.append((q["id"],q["question"],answers,[section],base.key("cluster",title)))
    extra=[]
    for row in sorted(options,key=lambda item:base.key("second-squad",item[0])):
        tag=fresh.normalize(row[1])
        if tag in used_names or row[3][0] not in allowed or row[0] in used_ids:
            continue
        extra.append(row)
        used_names.add(tag)
        used_ids.add(row[0])
        allowed.remove(row[3][0])
        if len(extra)==count:
            return extra
    raise ValueError("Insufficient held-out secondary questions")


def panel_rows(pool, domain, count, base, fresh, series, data=None):
    # Select by fixed source order before tokenization or access to predictions.
    assert series in (1, 2)
    if domain=="squad" and series==2:
        assert count==96 and data
        # Only 180 first-choice SQuAD questions survive the two old panels.
        rows=questions(pool,domain,180,base,fresh)+squad_supplement(data,pool,base,fresh)
    else:
        rows=questions(pool, domain, series*count, base, fresh)
    known=rows[:-count]
    picked=rows[-count:]
    assert len(picked)==count and len(known)==(series-1)*count
    for key in (lambda q:q[0], lambda q:fresh.normalize(q[1])):
        assert set(map(key,picked)).isdisjoint(map(key,known))
    if domain=="squad" and series==2:
        assert len({q[3][0] for q in picked})==count
        random.Random(27102).shuffle(picked)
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
        raw_source=json.loads(src.read_bytes())
        texts, pool = getattr(base, name)(raw_source)
        rows = panel_rows(pool, name, n*6, base, fresh, series, raw_source)
        if series==2 and name=="squad":
            first={q[0] for q in pool}
            result["squad_alternate"]=sorted(q[0] for q in rows if q[0] not in first)
            assert len(result["squad_alternate"])==12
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
    assert digest(info)==(SEAL if series==1 else SEAL2)


def verify(where):
    path = where / "panel.json"
    assert not path.is_symlink()
    raw=path.read_bytes()
    seal=sha256(raw).hexdigest()
    assert seal in PROTOCOLS
    meta=json.loads(raw)
    assert meta["parent"]==PRIMARY and meta["protocol"]==PROTOCOLS[seal]
    assert len(meta["inputs"])==len(meta["identities"])==384
    seeds={SEAL:[2048,2144],SEAL2:[2144,2240],SEAL3:[13000,13096],SEAL4:[13096,13192],
           SEAL5:[13192,13288]}
    assert meta["lookup_seeds"]==seeds[seal]
    if seal in (SEAL3,SEAL4):
        assert meta["earlier"]==[SEAL,SEAL2] and meta["squad_secondary"]==96
    if seal==SEAL5:
        assert meta["earlier"]==[SEAL,SEAL2,SEAL3,SEAL4] and meta["squad_secondary"]==96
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
        print(len(verify(args.out)["inputs"]), digest(args.out/"panel.json"))
