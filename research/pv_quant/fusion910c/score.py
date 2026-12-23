"""Pair actually generated answers with stock W8A8 by hash of all 32768 input IDs.

Never store questions, targets, responses, weights or cache data in the exported
summary. Report retrieval per field and per document. Resample whole requests.
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics

from campaign import SETS, parts
from native import PINS
from tables import CHECKPOINT, KEY, VALUE, REQUEST
from tasks import TOKENIZER


def read(f):
    return json.loads(f.read_bytes())


def pointer(root, key):
    return Path((root/(key+".path")).read_text().strip()).resolve(strict=True)


def check_cfg(data,board,native=False):
    cfg=data["config"]
    assert cfg["checkpoint_index_sha256"]==CHECKPOINT
    assert cfg["input_tokens"]==cfg["prefill_chunk"]==32768 and cfg["output_tokens"]==128
    assert cfg["graph"]=="FULL_DECODE_ONLY"
    opts=cfg["config"]
    assert opts["tensor_parallel_size"]==2 and opts["max_num_seqs"]==1
    assert not opts["enforce_eager"] and not opts["enable_prefix_caching"]
    if native:
        assert data["completed"] and board==data["board"]
        proof=data["identity"]
        assert proof["method"]=="compressed-tensors"
        assert sorted(b["rank"] for b in proof["backend"])==[0,1]
        for b in proof["backend"]:
            assert b["count"]==48 and b["cache"]=={"torch.bfloat16":96}
            assert b["attention"].endswith("AscendAttentionBackendImpl")
    else:
        assert board==data["physical_board"] and data["physical_devices"]==[board*2,board*2+1]
        pv=data["pv"]
        if pv.get("verified_host"):
            import bridge
            bridge.check_report(data)
        if pv.get("gate_math"):
            from gate_live import proof
            expected=proof(pv["gate_math"])
            assert [z["rank"] for z in data["pv_shadow"]]==[0,1]
            assert all(w["arithmetic"]==expected for w in data["pv_shadow"])
            for trial in data.get("retrieval",[]):
                worker_proof=[dict(rank=r,**expected) for r in range(2)]
                assert trial["arithmetic_workers"]==worker_proof
                if pv.get("fusion_capture") or pv.get("all_documents"):
                    assert trial["shadow_arithmetic_workers"]==worker_proof
        if pv.get("reduction"):
            from route_patch import PINS as route_binaries
            plan=pv["reduction"]
            assert route_binaries==plan["binaries"]
            kind=plan["kind"]
            assert data["prefill_down_for_guard"]==route_binaries[kind]!=data["prefill_down_binary"]
            for trial in data.get("retrieval",[]):
                rank_info=trial["reduction_workers"]
                assert [w["rank"] for w in rank_info]==[0,1]
                for w in rank_info:
                    assert w["layers"]==list(range(48)) and w["kind"]==kind and w["binary"]==route_binaries[kind]
                    checks=w["checks"]
                    assert [z["layer"] for z in checks]==(list(range(48)) if plan["audit"] else [])
                    for z in checks:
                        assert z["second_run_equal"] and z["rows"]>=258
                        assert max(z["torch_l2"],z["vs_fp32_tree"])<.01
                        assert 0<=z["highest"]<3.4e38
        if pv.get("value_writer"):
            assert all(z["v_calls"]==z["v_layers"]==z["v_checked"]==48 for z in data["pv_shadow"])
        if pv.get("token_writer"):
            assert [t["rank"] for t in data["token_proof"]]==[0,1]
            for t in data["token_proof"]:
                assert t["layers"]==48 and t["slot"] in ("torch.int32","torch.int64")
                if pv["token_writer"].get("debug"):
                    assert t["checked"]==48*127*512
        if pv.get("decode_writer"):
            assert data["writer_proof"]==[dict(rank=r,captured=48) for r in (0,1)]
        if pv.get("slot_tiles"):
            assert all((w["slots_verified"],w["slots_prefill"],w["slots_decode"])==(128,1,127)
                       for w in data["arg_reference"])
        assert pv["board"]==board and pv["no_expand"] and pv["shadow_guard"] and pv["outer_eight"]
        assert pv["layers"]==list(range(48)) and pv["contexts"]==[16384,24576,32768]
        assert pv.get("task_pack",{"tokenizer":TOKENIZER})["tokenizer"]==TOKENIZER
        if "fixed_kv" in pv:
            if "projected" in pv:
                import scale_pair
                assert pv["projected"]["source"]==VALUE and pv["projected"]["selected"]==scale_pair.PROJECTED
                assert pv["fixed_kv"]["scales"]==[KEY,scale_pair.PROJECTED]
                if pv["projected"]["paired"]:
                    scale_pair.proof(data)
            else:
                assert pv["fixed_kv"]["scales"]==[KEY,VALUE]
            assert data["kv_install"]==data["kv_after"] and len(data["kv_after"])==2
            assert all(len(z["checks"])==48 for z in data["kv_install"])
        assert [w["rank"] for w in data["pv_shadow"]]==[0,1]
        for w in data["pv_shadow"]:
            assert len(w["hits"])==144 and len(w["checks"])==144
    return cfg["model_config_sha256"]


def paired(left,right,seed=3911,resamples=5000):
    """Point estimate and a paired bootstrap interval, in percentage points."""
    assert len(left) == len(right) > 0
    delta=[(b-a)*100 for a,b in zip(left,right)]
    q=random.Random(seed)
    n=len(delta)
    if min(delta)!=max(delta):
        sample=sorted(sum(q.choices(delta,k=n))/n for _ in range(resamples))
        ci=[sample[int(.025*resamples)],sample[int(.975*resamples)-1]]
    else:
        ci=[delta[0]]*2
    return dict(n=n,better=sum(x>0 for x in delta),worse=sum(x<0 for x in delta),
                pp=statistics.fmean(delta),interval=ci)


def metrics(rows):
    modes=sorted(rows[0])
    for r in rows:
        assert sorted(r)==modes
    out={}
    for name in ("correct","fields","token_f1"):
        if name not in rows[0]["guard"]:
            continue
        groups={mode:[float(z[mode][name]) for z in rows] for mode in modes}
        assert all(0<=min(a)<=max(a)<=1 for a in groups.values())
        out[name]={
            "rate":{m:statistics.fmean(a) for m,a in groups.items()},
            "count":{m:round((8 if name=="fields" else 1)*sum(a))
                     for m,a in groups.items()} if name!="token_f1" else {},
            "guard_minus":{m:paired(a,groups["guard"]) for m,a in groups.items() if m!="guard"},
        }
    return out


def score(row,ds):
    res={"correct":int(row["correct"])}
    if ds in ("squad","hotpot"):
        res["token_f1"]=row["token_f1"]
    if ds=="records":
        mask=row["field_mask"]
        assert len(mask)==8 and set(mask)<={0,1}
        # recovered is order-agnostic. Count a field only in its exact slot.
        assert sum(mask)<=row["recovered"]<=min(row["numbers"],8)
        assert bool(row["correct"])==(all(mask) and row["numbers"]==8)
        res["fields"]=sum(mask)/8
    return res


def tensor_rows(parent,z):
    ref=z["tensors"]
    assert ref["count"]==288 and ref["file"]==f'tensors-{z["case"]:04}.json.gz'
    raw=gzip.decompress((parent/ref["file"]).read_bytes())
    assert sha256(raw).hexdigest()==ref["sha"]
    rows=json.loads(raw)
    assert len(rows)==288 and all(x["rejection_exact"] for x in rows)
    assert max(t["l2"] for t in rows)==ref["max_l2"]
    assert {(x["rank"],x["layer"],x["context"]) for x in rows}=={
        (r,i,c) for r in (0,1) for i in range(48) for c in (16384,24576,32768)}
    return rows


def audit(args):
    root=args.output
    summary={"board":args.board,"datasets":{},"sources":{}}
    inputs=set()
    identity=set()
    for ds in args.sets:
        kind,_,counts,_=SETS[ds]
        src=pointer(root,args.native+"-"+ds)
        d=read(src)
        identity.add(check_cfg(d,args.board,True))
        proof=d["identity"]
        assert proof["scorer"]==PINS["short" if kind=="fresh" else kind][1]
        stock={x["input_sha"]:x for x in d["tasks"]}
        assert len(stock)==len(d["tasks"])==sum(counts)
        assert not (inputs & stock.keys()) and REQUEST not in stock
        inputs.update(stock)
        assert all(x["replays"]==[127,127] for x in stock.values())
        summary["sources"][args.native+"-"+ds]=sha256(src.read_bytes()).hexdigest()
        rows={}
        audits=dict(tensors=0,over=0,worst=0,flag_differences=0)
        for source in [args.prefix]+([args.compare] if args.compare else []):
            seen=set()
            for name,i,sections in parts():
                if ds!=name:
                    continue
                run=source+"-"+name+str(i)
                path=pointer(root,run)
                raw=read(path)
                identity.add(check_cfg(raw,args.board))
                pv=raw["pv"]
                dynamic=getattr(args,"original",False) and source==args.prefix
                assert bool(pv.get("fixed_kv"))!=dynamic
                assert pv["fusion"]["calibration"]==("original" if dynamic else "static")
                assert pv["natural"] and raw["retrieval_completed"]
                expected=[[kind,*map(int,s.split(":")[1:])] for s in sections]
                assert pv["task_pack"]["parts"]==expected
                expected_arms=pv["qa_modes"]
                assert len(raw["retrieval"])==pv["task_pack"]["count"]
                summary["sources"][run]=sha256(path.read_bytes()).hexdigest()
                for z in raw["retrieval"]:
                    k=z["input_token_sha256"]
                    assert k not in seen and k in stock
                    seen.add(k)
                    assert z["dataset"]==kind and set(z["order"])==set(expected_arms)
                    assert stock[k]["block"]==f'block{z["block"]:02d}.json'
                    if kind=="fresh":
                        assert z["domain"]==ds
                    for m in expected_arms:
                        assert z[m]["graph_replays"]==127
                        if m=="guard":
                            assert z[m]["calls"]==[144,144]
                            policy=pv.get("fusion_policy",{})
                            expected=len(set(pv["float_layers"]+policy.get("extra_fp",[])))
                            expected=3*expected if not pv.get("float_mid") else 2*expected+48
                            assert z[m]["floating_calls"]==[expected]*2
                    pack=rows.setdefault(k,{"native":score(stock[k],ds)})
                    pack["guard" if source==args.prefix else "static_B"]=score(z["guard"],ds)
                    if "a_table" in z:
                        assert pv["projected"]["paired"]
                        pack["a_table"]=score(z["a_table"],ds)
                    if "frozen" in z and "c8_table" not in pack:
                        pack["c8_table"]=score(z["frozen"],ds)
                    if "tensors" in z and source==args.prefix:
                        entries=tensor_rows(path.parent,z)
                        audits["tensors"]+=len(entries)
                        audits["over"]+=sum(x["l2"]>=.01 for x in entries)
                        audits["worst"]=max(audits["worst"],z["tensors"]["max_l2"])
                        audits["flag_differences"]+=z["tensors"]["flag_diff"]
            assert seen==stock.keys()
        results=metrics(list(rows.values()))
        summary["datasets"][ds]=dict(n=len(stock),metrics=results,shadow=audits,
            inputs=sha256("".join(sorted(stock)).encode()).hexdigest())
        print(ds,len(stock),{k:{a:round(100*x,3) for a,x in v["rate"].items()} for k,v in results.items()},audits,flush=True)
    assert len(identity)==1
    return summary


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--prefix",required=True)
    ap.add_argument("--native",default="n")
    ap.add_argument("--sets",choices=SETS,nargs="+",default=list(SETS))
    ap.add_argument("--compare")
    ap.add_argument("--original",action="store_true",help="Audit route B with its unmodified scales")
    ap.add_argument("--board",type=int,required=True)
    ap.add_argument("--save",type=Path,required=True)
    args=ap.parse_args()
    summary=audit(args)
    args.save.write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
