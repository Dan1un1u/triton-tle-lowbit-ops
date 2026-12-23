"""Pair route A's exact 32K held-out prompts and parsers with B's graph checks."""
from hashlib import sha256
import json
import shutil
import struct

from native import verify
import tables

MANIFESTS = {
    "fresh": ("short", "fresh1/inputs", "f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"),
    "old": ("short", "qa32/inputs", "3003f4f2990d754d8529595b9eb136f01e23d1280a24d8e903938a163a65b9b1"),
    "long": ("long", "lb_public/lb32", "fe5702a1935c95063637f95fc2594f9a74f5ac48ea2a4d881dd776cdd1297c1c"),
    "lookup": ("lookup", "records1/inputs", "b5ffa1a4735acfbd288d04fa063a8d5de3496572bb2a6557c3729917044407db"),
}
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def trusted(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Input file changed: {path.name}")
    return json.loads(raw)


# Alternate lookup manifests are opt-in via an explicit asset root named
# after the seed. No fallback to a different seed on a primary-manifest mismatch.
RESERVED = "fd4b0b1996a8ad0b4fb28af4c1705ff6aacc73b79d5305361c04680675225969"
CONFIRM = {
    "fresh512a": "0dbbad6687e5200e8026bec53ddcc28b8c8e2db37338a75bf81d3de02fbe3a33",
    "fresh512b": "176df4b0c74422d2e8440cf0a321b31e7c01568a0f78afa8b91580dd373a1fcc",
}
EXTRA = {
    "2026122500": "449cdc586dd4610f6f5bf510c4be37b324d8023fa136823f72e7aa2873de6cf7",
    "2026123000": "159d05e0c72fa57c5a1c8963177b3acba3f3796d5dda2e6b1068e13ee4245015",
}


def select(root, parts):
    """Each slice = dataset, block index, offset inside block, count."""
    records = []
    seen = set()
    for name, block, start, n in parts:
        kind, sub, pin = MANIFESTS[name]
        folder = root / sub
        if name == "fresh" and root.name == "reserved692":
            manifest = trusted(folder / "manifest.json", RESERVED)
            assert manifest["previous"] == [MANIFESTS[x][2] for x in ("old", "fresh")]
            assert manifest["sampling"] == "next-unseen-180-512-v1" and manifest["total"] == 692
        elif name == "fresh" and root.name in CONFIRM:
            manifest = trusted(folder / "manifest.json", CONFIRM[root.name])
            assert manifest["previous"] == [MANIFESTS["old"][2], MANIFESTS["fresh"][2], RESERVED]
            assert manifest["arm"] == root.name and manifest["total"] == 512
            assert manifest["sampling"] == "after-2740-hotpot-v1"
        elif name == "lookup" and root.name in EXTRA:
            manifest = trusted(folder / "manifest.json", EXTRA[root.name])
            assert manifest["seed"] == int(root.name) and manifest["primary"] == pin
            assert block >= 2
        else:
            manifest = trusted(folder / "manifest.json", pin)
        assert manifest["tokenizer_sha256"] == TOKENIZER
        assert 0 <= block < len(manifest["batches"])
        spec = manifest["batches"][block]
        assert spec["file"] == f"block{block:02d}.json"
        rows = trusted(folder / spec["file"], spec["sha256"])
        assert len(rows) == spec["count"] and 0 <= start < start+n <= len(rows)
        for i, row in enumerate(rows[start:start+n], start):
            h = sha256(struct.pack("<32768I", *row["input"])).hexdigest()
            assert h == row["request_sha256"] and h != tables.REQUEST and h not in seen
            seen.add(h)
            assert row["answer"] and row["tokens"] >= 32768
            meta = dict(dataset=name, block=block, index=i, kind=kind,
                        domain=row["domain"], task_id=sha256(row["id"].encode()).hexdigest()[:16],
                        input_token_sha256=h)
            records.append(dict(meta=meta, ids=row["input"], target=row["answer"]))
    return records


def stage_files(root, stage, parts):
    rows = select(root, parts)
    kinds = sorted({r["meta"]["kind"] for r in rows})
    for kind in kinds:
        src = root / "native1" / kind
        verify(src, kind)
        shutil.copyfile(src / "paired_tasks.py", stage / f"score_{kind}.py")
    buf = json.dumps(rows, separators=(",", ":")).encode()
    (stage / "cases.json").write_bytes(buf)
    return dict(sha=sha256(buf).hexdigest(), count=len(rows), kinds=kinds,
                parts=parts, tokenizer=TOKENIZER)


BEGIN = """
        import importlib
        from hashlib import sha256
        from tokenizers import Tokenizer
        from e2e_bench_common import token_hash
        meta = pv_cfg['task_pack']
        assert not rounds and len(pv_cfg['qa_modes']) > 0
        data = Path('/mid-ab/cases.json').read_bytes()
        assert sha256(data).hexdigest() == meta['sha']
        cases = json.loads(data)
        assert len(cases) == meta["count"]
        tokenizer = Path('/models/int8/tokenizer.json')
        assert sha256(tokenizer.read_bytes()).hexdigest() == meta['tokenizer']
        tok = Tokenizer.from_file(str(tokenizer))
        scores = {k:importlib.import_module('score_'+k).benchmark_score for k in meta['kinds']}
        report["shadow_only"] = True
        report["diagnostic"] = "Unforced, greedy, fixed length. No latency measurements."
        report["retrieval"] = []
        for case,item in enumerate(cases):
            ids = item["ids"]
            info = item['meta']
            assert len(ids) == 32768 and token_hash(ids)==info["input_token_sha256"]
            result = dict(info, case=case)
            order = list(pv_cfg['qa_modes'])
            if case%2:
                order.reverse()
            result['order'] = order
"""


def patch(m, bench):
    s = bench.read_text()
    left = s.index("        from recall import input_rows, score")
    right = s.index("            for mode in order:", left)
    m.replace_once(bench, s[left:right], BEGIN)
    m.replace_once(bench, 'dict(score(tok,generated,gold,locations),',
                   "dict(scores[info['kind']](tok,generated,item['target']),")
    m.replace_once(bench, 'print("QA4",case,*(result[x]["correct"] for x in modes),flush=True)',
                   'print("FUSION_QA",case,info["dataset"],*(result[x]["correct"] for x in pv_cfg["qa_modes"]),flush=True)')


def shadow_patch(m, bench):
    """Evaluate both float and mixed outputs on all 288 operator boundaries per prompt."""
    m.replace_once(bench, '            for mode in order:\n                enable(engine,\'flagos_select_pv\',mode)',
                   """            for mode in order:
                worker_mode = "shadow" if mode=="frozen" else mode
                enable(engine,'flagos_select_pv',worker_mode)""")
    m.replace_once(bench, '                proof = validate(mode)',
                   '                proof = validate(worker_mode)')
    code = """                if worker_mode == "shadow":
                    import gzip
                    path = output.parent/f"tensors-{case:04}.json.gz"
                    rows = [dict(rank=w["rank"], **row) for w in proof for row in w["checks"]]
                    assert {(x["rank"],x["layer"],x["context"]) for x in rows} == {
                        (r,i,c) for r in (0,1) for i in range(48) for c in (16384,24576,32768)}
                    assert len(rows) == 288 and all(z["rejection_exact"] for z in rows)
                    for z in rows:
                        assert z["l2"]>=0 and z["l2"] < 1000
                    raw = json.dumps(rows,allow_nan=False,separators=(',',':')).encode()
                    path.write_bytes(gzip.compress(raw,compresslevel=2,mtime=0))
                    result["tensors"] = dict(count=len(rows),file=path.name,
                                             sha=sha256(raw).hexdigest(),
                                             max_l2=max(x['l2'] for x in rows),
                                             flag_diff=sum(x['flag_diff'] for x in rows))
"""
    m.replace_once(bench, "            report['retrieval'].append(result)",
                   code + "            report['retrieval'].append(result)")
