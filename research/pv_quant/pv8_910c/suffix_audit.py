"""Offline same-table last-query patch check and placebo repeat.

This intervention double-computes the 32K chunk and cannot measure a practical
speedup. Score only. The controls are fixed before the four batches start.
"""
import argparse
from pathlib import Path

import numpy as np

import calibrated_audit as panel
import fresh_audit as fresh
import native_audit as native
import static_audit as static
import suffix_live as live

HOME = panel.BASE / "diagnostics" / "suffix"
FILES = {
    "bench_c8_vllm_32k.py":"5f5a9407364d6f6d03c0eb62922c2b27dbcc6ed4e4ca94df03552655c7c2b273",
    "c8_live_joint.py":"d759f9f3dbfa4116f7f0e894227cad9fc032d2dbee41ff1c02493f64aeace6a7",
    "c8_shared_prefill.py":live.ORIGINAL["c8_shared_prefill.py"],
    "live_probe.py":"6bd67c1070ae3bc6b5a321209d5dd86a0d4c6ab9ab96b28e5c331cf708266092",
}


def spec(i):
    assert i in live.BLOCKS
    return panel.load(panel.path("short", i))


def collect(i, candidate, native_path):
    archive = spec(i)
    raw = panel.read(candidate)
    ref = panel.read(native_path)
    k = raw["config"]
    assert k["config"]["compilation_config"]["cudagraph_mode"] == panel.INFO["graph"]
    assert k["checkpoint_index_sha256"] == panel.INFO["checkpoint_index_sha256"]
    assert k["config"]["tensor_parallel_size"] == 2
    assert k["input_tokens"] == 32768 and k["output_tokens"] == 128
    native.check_work(ref, "short")
    batch = archive["pv"]["benchmark"]
    assert batch in ref["batches"] and raw["pv"]["benchmark"] == batch
    others = [v for v in ref["tasks"] if v["block"] == batch["file"]]
    assert len(others) == len(raw["tasks"]) == 64
    rows = []
    for j, (a, b) in enumerate(zip(raw["tasks"], others, strict=True)):
        panel.check_input(a, b, "short", j)
        assert a["suite"] == 0 and a["order"] == list(live.ORDERS[j%4])
        equal, answers, scores = [], [], {}
        for name in live.ARMS:
            data = a[name]
            assert data["hits"] == ([0,0] if name == "frozen" else [144,144])
            assert data["v_expansions"] == ([48,48] if name in ("suffix","frozen") else [0,0])
            if name != "suffix":
                assert data["changed"] == []
            scores[name] = panel.respond(data, "short")
            tag = data["answer_sha"]
            assert len(tag) == 64
            answers.append(tag)
            equal.append(answers.index(tag))
        rows.append(dict(item=native.item_id(a,"short"), scores=scores, same=equal, order=a["order"],
                         changed=a["suffix"]["changed"], native=list(native.metrics(b,"short"))))
    return dict(block=i, original=panel.digest(native_path), installation=fresh.install(raw,candidate),
                config=raw["pv"], rows=rows)


def valid_rows(doc, refs, scales):
    i = doc["block"]
    original = spec(i)
    install = doc["installation"]
    static.inspect(install,scales)
    cfg = doc["config"]
    assert cfg["fixed_kv"] == install["details"]
    assert cfg["fixed_kv"]["host"] == FILES["bench_c8_vllm_32k.py"]
    assert cfg["fixed_kv"]["fresh_driver"] == live.PARENT
    assert cfg["suffix_audit"] == dict(
        driver=panel.digest(Path(live.__file__)), files=FILES, frozen=live.BASE, width=64, extra_calls=48
    )
    assert cfg["benchmark"] == original["pv"]["benchmark"]
    assert cfg["depth_policy"] == panel.PLAN
    assert cfg["baseline"] == live.BASE and cfg["task_sha"] == fresh.stage_fresh.ADAPTER
    assert cfg["task_count"] == 64 and cfg["natural"] and cfg["no_expand"]
    assert cfg["contexts"] == [16384,24576,32768] and cfg["layers"] == list(range(48))
    assert all(cfg[k] == panel.PLAN["digests"][label] for k,label in (
        ("mid_sha","mid"), ("sha","long"), ("three_sha","short")
    ))
    assert doc["original"] == refs["runs"][i // 8]["source"]
    answers = {t["item"]:t["native"] for t in refs["matches"]}
    assert len(doc["rows"]) == 64
    for j, (row, expected) in enumerate(zip(doc["rows"],original["rows"],strict=True)):
        assert row["item"] == expected["item"]
        assert row["native"] == answers[row["item"]]
        assert row["order"] == list(live.ORDERS[j%4])
        assert len(row["same"]) == len(live.ARMS) and list(sorted(row["scores"]))==sorted(live.ARMS)
        for k,arm in enumerate(live.ARMS):
            tie = row["same"][k]
            assert 0 <= tie <= k and row["same"][tie] == tie
            hit,f1,n = row["scores"][arm]
            assert 0 <= n <= 128 and hit in (0,1) and 0 <= f1 <= 1
            assert not hit or f1 == 1
            assert [hit,f1] == row["scores"][live.ARMS[tie]][:2]
        assert len(row["changed"]) == 2
        for v in row["changed"]:
            assert len(v)==48 and all(isinstance(x,int) and 0<=x<=64*16*128 for x in v)
            assert sum(v) > 0
        yield dict(row, cluster=expected["cluster"], domain=expected["domain"])


def analyze(rows):
    assert len({r["domain"] for r in rows})==1
    assert len({r["item"] for r in rows}) == len(rows)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["cluster"] if r["domain"]=="squad" else r["item"],[]).append(i)
    arms = (*live.ARMS, "native")
    mat = np.array([[r["scores"][k][:2] for k in live.ARMS] + [r["native"]] for r in rows])
    assert mat.shape == (len(rows),5,2)
    ties = np.array([r["same"] for r in rows])
    counts = np.array([r["changed"] for r in rows])
    # Resample source articles for SQuAD and whole items for HotpotQA.
    gr = list(groups.values())
    totals = np.stack([mat[g].sum(axis=0) for g in gr])
    n = np.array(list(map(len,gr)))
    draws = np.random.default_rng(122204).integers(len(gr),size=(5000,len(gr)))
    boot = totals[draws].sum(axis=1) / n[draws].sum(axis=1)[:,None,None]
    effects = {}
    for key, weights in {
        "suffix_vs_two_pv":[0,-.5,-.5,1,0],
        "repeat_vs_pv":[0,-1,1,0,0],
        "suffix_vs_frozen":[-1,0,0,1,0],
        "suffix_vs_native":[0,0,0,1,-1],
    }.items():
        delta = 100 * np.array(weights) @ mat.mean(axis=0)
        samples = 100*np.einsum("i,sij->sj",weights,boot)
        effects[key] = [delta.tolist(), *np.quantile(samples,[.025,.975],axis=0).tolist()]
    return {
        "n":len(rows), "units":len(groups),
        "counts":{arm:[int(mat[:,i,0].sum()),float(mat[:,i,1].mean())] for i,arm in enumerate(arms)},
        "same_answer":{arms[i]+"-"+arms[j]:int((ties[:,i]==ties[:,j]).sum())
                       for i,j in ((1,2),(1,3),(2,3),(0,3),(0,1))},
        "correctness_changes":{arms[i]+"-"+arms[j]:int((mat[:,i,0]!=mat[:,j,0]).sum())
                               for i,j in ((1,2),(1,3),(2,3),(0,3),(0,1))},
        "changed_fraction":float(counts.mean()/(64*16*128)), "comparisons":effects,
    }


def main():
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HOME)
    p.add_argument("--block",type=int,choices=live.BLOCKS)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--native",type=Path)
    opts = p.parse_args()
    refs = panel.read(native.OUT / "short.json")
    tables = panel.scale_ids(panel.read(panel.HOME/"fixed.json"))["dev_pv"]
    path = lambda i:opts.folder / f"block{i:02}.json.gz"
    if opts.block is not None:
        assert opts.candidate and opts.native
        doc = collect(opts.block,opts.candidate,opts.native)
        list(valid_rows(doc,refs,tables))
        fresh.exact_file(path(opts.block),doc)
        data = analyze(list(valid_rows(panel.load(path(opts.block)),refs,tables)))
    else:
        assert not opts.candidate and not opts.native
        groups = {"squad":[],"hotpot":[]}
        for i in live.BLOCKS:
            doc = panel.load(path(i))
            assert doc["block"]==i
            groups["squad" if i<8 else "hotpot"].extend(valid_rows(doc,refs,tables))
        assert all(len(v)==128 for v in groups.values())
        data = {k:analyze(v) for k,v in groups.items()}
    print(json.dumps(data,allow_nan=False,indent=2))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
