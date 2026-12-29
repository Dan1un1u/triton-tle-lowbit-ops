"""Paired, stratified natural generation checks for independent BW1000 research arms.

Use one card, one case set, same ordered shards, per comparison. Artifacts keep
opaque case and response digests, not text, tokens, paths or machine credentials.
The two panels are reported separately, never selected or pooled after scoring.
"""
import argparse
import hashlib
import json
import math
import re
import statistics as st
from pathlib import Path
from collections import Counter

from stage import TIMES, COUNTS, verify_dispatch
from unseen import PRIMARY, PROTOCOL, SEAL, PROTOCOLS

GRAPH = "FULL_DECODE_ONLY"
CHECKS = dict(tensor_parallel_size=1, enable_prefix_caching=False, max_num_seqs=1,
              enforce_eager=False, max_num_batched_tokens=8192, max_model_len=32896)
KEYS = dict.fromkeys(("8192", "16384", "24576", "32768"), 48)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path):
    return checked_arm(path, json.loads(path.read_bytes()))


def checked_arm(path, run):
    """Apply the same checks to one arm of a verified interleaved study.

    The source digest always refers to the original, unsplit report.
    """
    from system_study import hit_proof, mix_stamp

    verify_dispatch(run)
    for key, v in CHECKS.items():
        assert run["options"][key] == v
    assert run["case_set"] in (PRIMARY,*PROTOCOLS)
    assert run["shards"] in ([0], list(range(6)))
    if run["case_set"] in PROTOCOLS:
        assert run["source_set"] == PRIMARY and run["independent"] == PROTOCOLS[run["case_set"]]
        assert len(run["shards"]) == 6
    assert len(run["samples"]) == 64 * len(run["shards"])
    assert run["median"] == {k:st.median(t[k] for t in run["samples"]) for k in TIMES}
    if run["arm"] == "pv":
        assert {k:len(v) for k,v in run["coverage"].items()} == KEYS
        assert run["variant"] and len(run["binary"]) == 64
        proof = path.with_name("proof.json")
        if proof.exists():
            op = json.loads(proof.read_bytes())
            assert op["verified"] and op["binary"] == run["binary"]
            assert run["variant"] in op["args"]["variants"]
            assert op["stage"] == run["stage"]
    if "producer_check" in run:
        joint = path.with_name("joint.json")
        assert sha(joint) == run["producer_check"]["sha256"]
        x = json.loads(joint.read_bytes())
        assert x["calls"] == len(x["records"]) == 192 and x["query_exact"] and x["page_bytes_exact"]
    if "route" in run:
        r = run["route"]
        assert r["verified"] and r["rows"] == 6096 and r["calls"] == 48
        assert r["native_id_mismatch"] == r["stable_id_mismatch"] == 0
        assert r["bus"] == run["dispatch"]["pci_bus_id"] and r["attention"] == run["binary"]
    from bridge_check import KEYS as DECODE_EDITS, bound
    changed={k:run[k] for k in DECODE_EDITS.values() if k in run}
    for item in run["warmup"] + run["samples"]:
        a = item["audit"]
        if changed or any(k in a or k in run.get("mv_proof",{}) for k in DECODE_EDITS.values()):
            assert bound(a,run["mv_proof"],bus=run["dispatch"]["pci_bus_id"],
                         binary=run["binary"],plan=run["refinement"])==changed
        if "dataflow" in run:
            hit_proof(a,run["dataflow"],run["expert_proof"])
            mix_stamp(run, a)
        if "refinement" in run:
            plan = run["refinement"]
            assert plan == a["pv"]["refinement"]
            if plan.get("format")==2:
                from prefill_rules import validated
                validated(plan)
                assert a["pv"]["effective"] == plan["counts"] and run["variant"]==plan["default"]
                assert run["policy"].endswith("-sites-"+plan["sha256"][:16])
            else:
                assert plan["layers"]==sorted(set(plan["layers"]))
                n = plan["layer_count"] * 4
                assert n==4*len(plan["layers"]) and 0<n<192
                assert a["pv"]["effective"] == {str(run["variant"]):192-n,str(plan["variant"]):n}
        if "producer_check" in run:
            spec = a["producer"]
            assert spec["binary"] == x["producer"] and not spec["checked"]
            if "out_rows" in x or "out_rows" in spec:
                from o_contract import validate as validate_rows
                validate_rows(x["out_rows"],run["mv_proof"]["out_rows"],spec["out_rows"])
            assert spec["captured"] == (0 if spec["setting"]=="prefill" else 48)
            assert spec["calls"] == (0 if spec["setting"]=="decode" else 192)
        if "page_proof" in run:
            spec = a["decode_pages"]
            proof = run["page_proof"]
            assert not spec["shadow"] and spec["captured"] == 48
            assert proof["verified"] and proof["replays"] == 127 and proof["rows"] == 48*127
            assert spec["library"] == proof["library"] and spec["merge"] == proof["merge"]
            assert spec["choice"] == proof["choice"] and run["capture"]["matrix_mode5"] == 0
        if "mv_proof" in run:
            mv=a["decode_mv"]
            v=run["mv_proof"]
            assert v["verified"] and v["steps"]==6096 and v["replays"]==127
            assert mv==run["capture"]["projection_capture"] and not mv["shadow"]
            assert mv["library"]==v["library"] and mv["modes"].items()<=v["modes"].items()
            assert all(mv["captured"][k]==48 and v["tests"][k]["changed"]==0 for k in mv["modes"])
        if "route" in run:
            spec = a["decode_route"]
            from panel_contract import verify_rank
            verify_rank(spec,a.get("decode_mv",{}),r["binary"])
    pick = ["case_set","shards","sampling","graph_mode","chunk","input_tokens","output_tokens",
            "arm","variant","binary","stage","policy","aiter_graph","aiter_prefill","dataflow","refinement"]
    args = {k: run[k] for k in pick if k in run}
    sample = run["samples"][0]["audit"]
    if "mix_reference" in run:
        args.update(mix_reference=run["mix_reference"],mix_norm=sample["mix_norm"])
    for k in ("producer","decode_route","expert_next","mixer","decode_pages","decode_mv",*DECODE_EDITS.values()):
        if k in sample:
            args[k] = sample[k]
    if "producer_check" in run:
        args["producer_sha"] = run["producer_check"]["sha256"]
    if "mv_proof" in run:
        args["mv_replay"]=run["mv_proof"]["tests"]
    if "page_proof" in run:
        args["page_replay"] = {k:run["page_proof"][k] for k in (
            "worst_l2","lengths_ok","mismatch_rows","mismatch_elements","rows","l2")}
    if "route" in run:
        args["routing"] = {k:run["route"][k] for k in ("native_id_mismatch","worst_native_l2","rows")}
    for k in ("packed_k_decode","matrix_key_decode","matrix_value_decode"):
        if k in run.get("capture",{}):
            args[k] = run["capture"][k]
    args.update(checks=CHECKS, bus=run["dispatch"]["pci_bus_id"], source_report=sha(path),
                quant=run["dispatch"]["quant_methods"], n_warmup=len(run["warmup"]))
    reduced = []
    for pos,row in enumerate(run["samples"]):
        assert (row["shard"],row["index"]) == (run["shards"][pos//64],pos%64)
        audit = row["audit"]
        pv = audit.get("pv",{})
        assert all(math.isfinite(row[k]) and row[k] > 0 for k in TIMES)
        score = {k:v for k,v in row["score"].items()
                 if k in ("correct","token_f1","fields","response_tokens")}
        reduced.append(dict(shard=row["shard"],index=row["index"],domain=row["domain"],
                            request=row["input_hash"],response=row["output_hash"],
                            replay=audit["graph_replays"],forced=audit["frozen_output_steps"],
                            calls=pv.get("calls",0),rescue=pv.get("rescue_waves",0),
                            checked=pv.get("checked_heads",0),
                            protected=sum(pv.get("shifted_heads",{}).values()),
                            protected_tiles=pv.get("shifted_tiles",0),
                            **{k:row[k] for k in TIMES},**score))
    result = dict(config=args, rows=reduced)
    validate(result)
    return result


def validate(data):
    cf,rows = data["config"], data["rows"]
    assert cf["case_set"] in (PRIMARY,*PROTOCOLS) and cf["checks"]==CHECKS
    assert cf["graph_mode"] == GRAPH and cf["n_warmup"] > 0
    assert (cf["input_tokens"],cf["output_tokens"],cf["chunk"]) == (32768,128,8192)
    assert cf["sampling"] == dict(temperature=0.0,min_tokens=0,max_tokens=128,ignore_eos=True)
    assert cf["shards"] in ([0],list(range(6))) and len(rows)==64*len(cf["shards"])
    if cf["case_set"] in PROTOCOLS:
        assert len(rows)==384
    assert len({r["request"] for r in rows}) == len(rows)
    for sh in cf["shards"]:
        assert Counter(v["domain"] for v in rows if v["shard"]==sh) == COUNTS
    arm=cf["arm"]
    assert arm in ("bf16","native","frozen","pv")
    if arm == "bf16":
        assert cf["aiter_prefill"] == 192 and max(cf["aiter_graph"].values()) >= 48
    if arm == "native":
        assert cf["quant"]["CompressedTensorsW8A8Int8MarlinMoEMethod"] == 48
    if arm in ("pv","frozen"):
        assert cf["packed_k_decode"] == 48
    for pos,r in enumerate(rows):
        assert (r["shard"], r["index"]) == (cf["shards"][pos//64],pos%64)
        assert all(re.fullmatch(r"[a-f0-9]{64}",r[k]) for k in ("request","response"))
        assert all(0 < r[k] < 600 for k in TIMES)
        assert r["replay"] == 127 and r["forced"] == 0 and r["calls"] == (192 if arm=="pv" else 0)
        assert 0 <= r["response_tokens"] <= 128 and r["correct"] in (0,1)
        assert 0 <= r["fields" if r["domain"]=="lookup" else "token_f1"] <= 1
        assert 0 <= r["protected"] <= r["checked"] and 0 <= r["rescue"]


def _paired_in_image(arms, draws):
    """Host lacks NumPy. Send only the reduced rows to the pinned CPU image."""
    import subprocess
    from runner import HERE,REPLAY,SHELL_HASH
    assert sha(REPLAY)==SHELL_HASH
    image=next(t.split("=",1)[1] for t in REPLAY.read_text().splitlines() if t.startswith("image="))
    assert re.search(r"@sha256:[a-f0-9]{64}$",image)
    for value in arms.values():
        validate(value)
    code=("import json,sys,numpy; from next_stage import comparison; "
          "arms,n=json.load(sys.stdin); print(json.dumps(comparison(arms,n),allow_nan=False))")
    cmd=["docker","run","--rm","--pull","never","-i","--network","none","--read-only",
         "-e","OPENBLAS_NUM_THREADS=1","-w","/stat"]
    for mod in ("next_stage","risk","stage","unseen"):
        source=HERE/(mod+".py")
        assert source.is_file() and not source.is_symlink()
        cmd+=["-v",str(source)+":/stat/"+source.name+":ro"]
    cmd+=["--entrypoint","python3",image,"-B","-c",code]
    payload=json.dumps([arms,draws],allow_nan=False).encode()
    return json.loads(subprocess.check_output(cmd,input=payload))


def keep_primary_passages(base, excluded):
    assert len(base)==384 and len(excluded)==len(set(excluded))==12
    assert len({row["request"] for row in base})==384
    assert set(excluded).issubset({row["request"] for row in base if row["domain"]=="squad"})
    return [i for i,row in enumerate(base) if row["request"] not in excluded]


def comparison(arms, draws=20000, *, exclude_alternates=None):
    """Validate all 384 records before the one predeclared 372-item sensitivity cut."""
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        if exc.name!="numpy" or exclude_alternates is not None:
            raise
        return _paired_in_image(arms,draws)
    assert __debug__ and len(arms)>=2
    for one in arms.values():
        validate(one)
    assert len({(a["config"]["bus"], a["config"]["case_set"]) for a in arms.values()})==1
    def ids(rows):
        return [(x["shard"],x["index"],x["domain"],x["request"]) for x in rows]
    base = next(iter(arms.values()))["rows"]
    assert all(ids(v["rows"])==ids(base) for v in arms.values())
    if exclude_alternates is not None:
        from unseen import SEAL2
        assert len(base) == 384 and all(x["config"]["case_set"] == SEAL2 for x in arms.values())
        keep = keep_primary_passages(base, exclude_alternates)
        arms = {k: dict(v, rows=[v["rows"][i] for i in keep]) for k,v in arms.items()}
        base = next(iter(arms.values()))["rows"]
    domains = np.array([x["domain"] for x in base])
    shards = np.array([x["shard"] for x in base])
    rng = np.random.default_rng(261226)
    sel = {}
    for domain,n in COUNTS.items():
        groups = [np.flatnonzero((domains==domain)&(shards==s)) for s in sorted(set(shards))]
        if exclude_alternates is not None and domain=="squad":
            assert all(0<len(g)<=n for g in groups) and sum(map(len,groups))==84
        else:
            assert all(len(g)==n for g in groups)
        sel[domain] = np.hstack([rng.choice(g,(draws,len(g))).astype(np.int16) for g in groups])
    sel["all"] = np.hstack(list(sel.values()))
    def interval(seq):
        return np.percentile(seq,[2.5,97.5]).tolist()
    def vec(name,key):
        return np.array([r.get(key,np.nan) for r in arms[name]["rows"]],dtype=float)
    def values(name,domain,key):
        v = vec(name,key)
        return v if domain=="all" else v[domains==domain]
    out = dict(n=len(base),draws=draws,seed=261226,strata="domain x shard", arms={},pairs={})
    for name in arms:
        x = out["arms"][name] = dict(times={},tasks={})
        for t in TIMES:
            v = vec(name,t)
            x["times"][t] = dict(mean=float(v.mean()),p50=float(np.median(v)),p95=float(np.percentile(v,95)))
        for domain in sel:
            hit = values(name,domain,"correct")
            y = x["tasks"][domain] = dict(n=len(hit),hits=int(hit.sum()),em=float(hit.mean()),
                no_eos=int((values(name,domain,"response_tokens")==128).sum()))
            if domain!="all":
                extra = "fields" if domain=="lookup" else "token_f1"
                y[extra] = float(values(name,domain,extra).mean())
        x["macro_em"] = float(np.mean([x["tasks"][k]["em"] for k in COUNTS]))
        x["rescue_waves"] = int(vec(name,"rescue").sum())
        x["protected"] = int(vec(name,"protected").sum())
        x["checked"] = int(vec(name,"checked").sum())
    for a in arms:
        for b in arms:
            site_test=(a,b)==("p127_sites","fp_sites")
            if a==b or (b not in ("bf16","native","frozen","v1119") and a!=list(arms)[-1] and not site_test):
                continue
            if a in ("bf16","native","frozen","v1119") and list(arms).index(a) < list(arms).index(b):
                continue
            pair = out["pairs"][a+"_vs_"+b] = dict(speed={},tasks={})
            for t in TIMES:
                x,y = vec(b,t),vec(a,t)
                idx = sel["all"]
                bx,by = x[idx].mean(1),y[idx].mean(1)
                pair["speed"][t] = dict(ratio=float(x.mean()/y.mean()),ratio_ci95=interval(bx/by),
                    saved_ms=float((x-y).mean()*1000),saved_ci95_ms=interval((bx-by)*1000),wins=int((x>y).sum()))
            em = vec(a,"correct")-vec(b,"correct")
            for domain,idx in sel.items():
                local = em if domain=="all" else em[domains==domain]
                w,l = int((local>0).sum()),int((local<0).sum())
                y = pair["tasks"][domain] = dict(delta=float(local.mean()),ci95=interval(em[idx].mean(1)),
                    won=w,lost=l,exact_p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)))
                if domain!="all":
                    k = "fields" if domain=="lookup" else "token_f1"
                    gap = vec(a,k)-vec(b,k)
                    y[k] = dict(delta=float(gap[domains==domain].mean()),ci95=interval(gap[idx].mean(1)))
            pair["macro_em"] = dict(delta=out["arms"][a]["macro_em"]-out["arms"][b]["macro_em"],
                ci95=interval(np.mean([em[sel[k]].mean(1) for k in COUNTS],axis=0)))
            pair["identical_128"] = sum(x["response"]==y["response"]
                                        for x,y in zip(arms[a]["rows"],arms[b]["rows"],strict=True))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs="+", help="name=path/to/requests.json, ordered controls first")
    args = parser.parse_args()
    data = {}
    for item in args.runs:
        key,path = item.split("=",1)
        assert re.fullmatch("[a-z][a-z0-9_]*",key) and key not in data
        data[key]=extract(Path(path))
    summary = comparison(data)
    args.out.mkdir(exist_ok=False,parents=True)
    for k,v in {**data,"summary":summary}.items():
        (args.out/(k+".json")).write_text(json.dumps(v,allow_nan=False)+"\n")
    print(json.dumps(summary["arms"],indent=2))


if __name__=="__main__":
    main()
