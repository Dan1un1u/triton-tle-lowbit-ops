"""Recheck two live workers against the 240 execution identity or one another.

Ported from the research branch at e84b068c. Only the signature fields
and the reconstruction logic are needed. No stored user outputs.
"""
from __future__ import annotations
from argparse import ArgumentParser
from copy import deepcopy
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_model import KEYS, dist, verify_link


def require(value, where):
    if not value:
        raise ValueError("inconsistent execution evidence: "+where)


def read(path):
    return json.loads(Path(path).read_bytes())


def signature(report):
    board=report["board"]
    require(report["devices"]==[2*board,2*board+1],"logical dies")
    name=report["choice"]
    workers=report["audit"][name]
    require([w["rank"] for w in workers]==[0,1],"TP ranks")
    ids=[]
    for w in workers:
        require(w["choice"]==name,"candidate arm")
        actual=deepcopy(w["actual"])
        loaded=deepcopy(w["loaded"])
        loaded.pop("plan",None)
        proof=actual.get("graph",{}).get("proof")
        if proof:
            proof.pop("separate_pool_bytes",None)
            require(proof["extra_weight_bytes"]==0,"expert weight replica")
        if report.get("nz_storage"):
            # A paired model must also serve the legacy control. Its cache
            # is legal only in that model and must be absent in standalone
            # runs. Check actual storage separately before matching arms.
            layout=report["nz_storage"]
            mode="paired" if report["mode"]=="pair" else "isolated"
            require(layout["mode"]==mode,"weight lifetime")
            storage=actual["nz_storage"]
            verify_storage(storage,layout=layout["layout"],n=w["layers"]["down"],
                           is_direct=True,mode=mode)
            for k in ("mode","copies","copy_bytes","transient_calls","allocated","reserved"):
                storage.pop(k)
        else:
            require("nz_storage" not in actual,"unplanned physical layout")
        if report.get("fold"):
            info=actual["columns"]["fold"]
            require(info["kind"]==report["fold"] and
                    info["binary"]==report["compiled"]["moe_fold.o"] and
                    info["exact"]==info["hits"]==w["layers"]["down"],"fold")
        require(w["probe"]=="audit","audit request")
        ids.append({"rank":w["rank"],"actual":actual,"loaded":loaded,
                    "layers":w["layers"],"shapes":w["shapes"]})
    pins=("attention","commit","bundle","compiled","trajectory","contract","mixed_down","fold")
    return {"candidate":name, "pins":{k:report.get(k) for k in pins}, "workers":ids}


def verify_storage(s, *, layout, n, is_direct, mode):
    copied=n if mode=="paired" else 0
    require(mode in ("paired","isolated") and layout in ("nz-strided","nz-bulk"),"known mode")
    require(s["mode"]==mode and s["format"]==29,"actual weight format")
    require(s["layout"]==(layout if is_direct else "packed"),"consumer")
    require(s["same_storage_layers"]==n==s["original_layers"] and n>0,"pointer correspondence")
    require(s["direct_layers"]==(n if is_direct else 0),"physical consumer")
    required=128*384*2048
    require(s["original_bytes"]==n*required and s["copy_bytes"]==copied*required and
            s["copies"]==copied,"resident copies")
    require(s["reserved"]>=s["allocated"]>=s["original_bytes"]+s["copy_bytes"],"allocation")
    require((mode=="paired" and s["transient_calls"]==0) or
            (mode=="isolated" and s["transient_calls"]>0),"unmeasured calibration")
    return s["copy_bytes"]


def verify_worker_inputs(run, manifest):
    """Rejoin the staged, loaded and actually used components for this run."""
    arm=run["arm"]
    d=run["dispatch"]
    digest=sha256(json.dumps(manifest,sort_keys=True,indent=2).encode()).hexdigest()
    require((d["commit"],d["bundle"])==(manifest["commit"],digest),"source archive")
    workers=d["audit"][arm]
    require([w["rank"] for w in workers]==[0,1],"rank order")
    require(workers[0]["loaded"]==workers[1]["loaded"],"worker mismatch")
    link=d.get("decode_link")
    nz=d.get("nz_storage")
    stable=[]
    for rank,w in enumerate(workers):
        seen=w["loaded"]
        modules=seen["modules"]
        require(modules["moe_live.py"]==seen["worker"] and
                modules["moe_variant.py"]==seen["candidate"],"staged modules")
        require(all(manifest["files"].get(k)==v for k,v in modules.items()),"module digest")
        actual=w["actual"]
        require(w["choice"]==arm and actual["algorithm"]==
                ("orbit-bound-zw" if arm=="base" else arm),"algorithm")
        if arm=="base":
            require(not link and not nz and "columns" not in actual,"control")
            continue
        spec=d.get("mixed_down")
        if spec and spec["parts"]>1:
            cols=actual["columns"]
            objs=cols["objects"]
            require(objs and cols["layers"]==w["layers"]["down"],"Down execution")
            if spec.get("policy"):
                from pathlib import Path
                import sys
                sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
                try:
                    from moe_policy import validate
                    validate(spec,cols,w["layers"]["down"])
                finally:
                    sys.path.pop(0)
                require(objs[0]["down"]==seen["down"]==spec["binary"],"active Down")
            else:
                require(all(t["down"]==seen["down"]==spec["binary"] and
                            t["restore"]==spec["restore"] for t in objs),
                        "actual column kernels")
        if nz:
            # Only a same-engine control needs the packed Down at measurement time.
            # Standalone workers cannot carry either control's resident cache.
            mode="paired" if d["mode"]=="pair" else "isolated"
            require(nz["mode"]==mode and "moe_nz.py" in modules,"storage lifecycle")
            layout=nz["layout"]
            storage=actual["nz_storage"]
            verify_storage(storage,layout=layout,n=w["layers"]["down"],is_direct=True,mode=mode)
            require(spec["settings"]["weight_layout"]==layout and spec["parts"]>1 and
                    all(o["weight_layout"]==layout for o in actual["columns"]["objects"]),
                    "layout")
        else:
            require("nz_storage" not in actual,"unplanned storage")
        graph=actual.get("graph")
        if link:
            require(graph and graph["tag"]=="moe_link","Decode graph")
        if graph:
            proof=graph["proof"]
            verify_link(proof,link,rank)
            if link:
                close=dict(rank=rank,closed=True,sent=proof["link"]["sent"])
                if d.get("intervention")=="gate_read":
                    close["control"]=dict(closed=True,sent=proof["link"]["sent"])
                require(d["link_close"][rank]==close,"IPC close")
            stable.append(dict(tag=graph["tag"],link=proof.get("link"),
                               objects=proof["objects"],options=proof["options"]))
    # Plan hashes and board-dependent IPC handles may differ between engines.
    return dict(loaded={k:v for k,v in workers[0]["loaded"].items() if k!="plan"},
                settings={k:v for k,v in d.items() if k not in ("devices","board","audit")},
                graphs=stable)


def check_monitor(observed,board):
    require(observed["board"]==board and observed["completed"] and observed["dual_present"]>0,
            "monitor")
    require(observed["uncertain"]==observed["conflict"]==0,"contested")
    points=observed["samples"]
    require(observed["fields"]==["own","other","unknown"] and
            all(len(row)==3 and all(len(v)==3 and v[0]>=0 and v[1:]==[0,0] for v in row[1:]) for row in points),
            "observation")
    require(sum(a[0]>0 and b[0]>0 for _,a,b in points)==observed["dual_present"],"missing active samples")


def near(actual,ref,key):
    # The exported times are rounded to 1 ns. A difference of two times
    # can therefore move by at most 1 ns. Account for binary64 rounding.
    tol=1.01e-6
    if isinstance(ref,list):
        require(isinstance(actual,list) and len(actual)==len(ref),key)
        # The length check above also works on the Python 3.9 device host.
        for a,b in zip(actual,ref):
            near(a,b,key)
    elif isinstance(ref,int):
        require(actual==ref,key)
    else:
        require(math.isclose(actual,ref,rel_tol=0,abs_tol=tol),key)


def paired(trial,output=None,*,down_pairs=36):
    require(trial["mode"]=="pair","pair mode")
    expected={"samples":("base",24),"down_samples":("parent",down_pairs),"free_output":("base",8)}
    if down_pairs==0:
        require("down_samples" not in trial and "parent" not in trial["audit"],"unexpected third arm")
        del expected["down_samples"]
    exported=[]
    for key,(ref,count) in expected.items():
        s=trial[key]
        rows=s["timings_ms"]
        require(len(rows)==s["pairs"]==count and s["reference"]==ref,"record count")
        require(s["token_equal"]==sum(x[1] for x in rows)==count,"output differs")
        first=[]
        for i,row in enumerate(rows):
            require(len(row)==8 and row[1]==1,"per-request agreement")
            require(row[0]==1-(i%2),"order")
            require(all(math.isfinite(x) and x>0 for x in row[2:]),"invalid time")
            for j in (2,5):
                require(row[j+2]>=row[j]+row[j+1]-.000002,"wall time misses a stage")
            first.append(bool(row[0]))
            exported.append([key,ref,i+1,ref if row[0] else trial["choice"],*row[1:]])
        for j,metric in enumerate(KEYS):
            rebuilt=dist([r[2+j] for r in rows],[r[5+j] for r in rows],first)
            for name,v in rebuilt.items():
                near(s[metric][name],v,metric+"."+name)
    if output:
        with output.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(["测量组","对照","序号","先执行","生成轨迹相同",
                        "对照 Prefill ms","对照 Decode ms","对照整请求 ms",
                        "候选 Prefill ms","候选 Decode ms","候选整请求 ms"])
            w.writerows(exported)
    return len(exported)


def summarize(manifest,studies,*,release=None):
    # One A/B uses one board. Separate jobs may move to another free board.
    results=[]
    contract={"graph":"FULL_DECODE_ONLY","input_tokens":32768,"output_tokens":128,
              "prefill_chunk":32768}
    anchor=None
    require(release in (None,"240"),"unknown release")
    for label,run,observer in studies:
        check_monitor(observer,run["board"])
        require(run["contract"]==contract and run["attention"].startswith("6592cdc84f13"),
                "whole-layer inputs or Orbit changed")
        require(run["mode"] in ("audit","pair","trace","panel"),"not a deployment or timing study")
        arm=run["choice"]
        require(run.get("decode_link") and run.get("nz_storage"),"missing direct NZ or Decode link")
        verify_worker_inputs(dict(arm=arm,dispatch=run),manifest)
        actual=signature(run)
        if release:
            digest=sha256(json.dumps(actual,sort_keys=True,indent=2).encode()).hexdigest()
            require(digest=="60d28541a2387c76404ceeec6ccf6905febe00d70fd07c1fe04a24a99fcd8aae", "240 execution identity")
        if anchor is None:
            anchor=actual
        require(actual==anchor,"unequal modules, graph, computation or operator contract")
        if run["mode"]=="audit":
            detail=deepcopy(run)
            detail["audit"][arm]=run["audit_moe"]
            require(signature(detail)==actual,"independent audit")
        summary=[]
        for worker in run["audit"][arm]:
            trace=worker["actual"]
            n=worker["layers"]["down"]
            graph=trace["graph"]["proof"]
            columns=trace["columns"]
            storage=trace["nz_storage"]
            require(set(worker["layers"].values())=={n} and graph["attention_layers"]==n
                    and n==48,"incomplete Transformer")
            require(trace["coverage"]==list(range(n))==trace["exact"]==trace["down_exact"]
                    and columns["fold"]["exact"]==n,"numerical replay incomplete")
            require(columns["collectives"]==columns["complete"]>0 and
                    trace["epilogue"]["qkv_links"]+trace["epilogue"]["after_tp"]==n,
                    "cross-die or residual handoff")
            require(graph["link"]["sent"]==n and graph["link"]["stores"]==n,"decode publications")
            summary.append(dict(rank=worker["rank"],layers=n,
                                same_addresses=storage["same_storage_layers"],
                                resident_reference_bytes=storage["copy_bytes"],
                                collectives_completed=columns["complete"],
                                graph_reductions=graph["link"]["sent"]))
        item=dict(stage=label,mode=run["mode"],board=run["board"],workers=summary)
        if run["mode"]=="pair":
            points=run["samples"]
            item["fixed"]=dict(pairs=points["pairs"],token_equal=points["token_equal"],
                               **{k:points[k] for k in ("prefill_s","decode_s","wall_s")})
            if release:
                paired(run,down_pairs=0)
        results.append(item)
    require(results,"no sessions")
    pins=anchor["pins"]
    return dict(reference="archived "+release if release else "first supplied run",
                commit=pins["commit"],bundle=pins["bundle"],attention=pins["attention"],
                down=pins["mixed_down"]["binary"],jobs=results)



if __name__ == "__main__":
    if not __debug__:
        raise ValueError("do not disable assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--exact-240", dest="release", action="store_const", const="240")
    opt = parser.parse_args()
    data = [(p.stem, read(p), read(p.with_name(p.stem+"-board.json"))) for p in opt.runs]
    print(json.dumps(summarize(read(opt.sources), data, release=opt.release), indent=2))
