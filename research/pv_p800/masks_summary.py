"""Summarize synthetic addressing probes. A mismatched arm can never be timed."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summarize(d):
    report=dict(files={},selection={},matched={},witness={})
    seen=set()
    def load(path):
        f=(d/path).read_bytes()
        report["files"][path]=sha256(f).hexdigest()
        j=json.loads(f)
        if "board" in j:
            seen.add(j["board"])
        return j
    funcs={f.name:ast.dump(ast.Module(body=f.body,type_ignores=[])) for f in
           ast.parse(Path(__file__).with_name("selection_trial.py").read_bytes()).body
           if isinstance(f,ast.FunctionDef)}
    assert funcs["simple"]==funcs["marked"]
    report["common_ast"]=sha256(funcs["simple"].encode()).hexdigest()
    for dispatch,file in (("0","selection.json"),("1","per-op-1/selection.json")):
        j=load(file)
        assert j["decision"]==dispatch
        assert report.setdefault("compiler",j["fingerprint"])==j["fingerprint"]
        route=report["selection"][dispatch]={}
        for name in ("default","off","on","comment","comment_off"):
            a=j["cases"][name]
            assert a["route"]==(name in ("on","comment","comment_off"))
            assert [v["arm"] for v in a["observations"]]==["even","empty","full","odd"]
            for row in a["observations"]:
                assert row["written"]==row["n"]==32768 and row["stable"]
                assert (row["mismatched"]>0)==a["route"]
                assert (row["got"]==row["expected"])==(row["mismatched"]==0)
            route[name]=dict(route=a["route"],requested=a["requested"],ir=a["ir"],
                got=[v["got"] for v in a["observations"]],
                different=[v["mismatched"] for v in a["observations"]])
        assert route["off"]["got"]==route["default"]["got"]
        assert route["on"]["got"]==route["comment"]["got"]==route["comment_off"]["got"]
        assert len(set(route["on"]["got"]))==1
    repeat=load("selector-v1/routes.json")
    for name,arm in repeat.items():
        assert [item["got"] for item in arm["observations"]]==report["selection"]["0"][name]["got"]
    c=load("causal.json")["cases"]
    assert len(c)==44 and all(not item["route"] and item["n"]==item["written"]==4194304 and
                              item["wrong"]==0 and item["stable"] for item in c.values())
    report["without_dot_cases"]=len(c)
    r=load("mask.json")
    for s in range(4):
        assert r["ir"][f"s{s}m0"]["sdnn"] and r["ir"][f"s{s}m4"]["sdnn"]
        for mode in (0,4):
            key=f"s{s}m{mode}r0"
            item=r["runs"][key]
            assert not item["nondeterministic"]
            counts=[]
            for field in ("mask","mass","peak","pv"):
                if field not in item:
                    continue
                assert item[field]["n"]==item[field]["written"]
                counts.append(item[field]["wrong"])
            assert bool(sum(counts))==bool(mode)
            report["witness"][key]={k:v for k,v in item.items() if isinstance(v,dict)}
    for mode in (0,4):
        k=f"s3m{mode}r1"
        report["witness"][k]=r["runs"][k]
        assert (report["witness"][k]["pv"]["l2"]<.01)==(mode==0)
    m=load("matched-masks.json")["cases"]
    for lanes,a in m.items():
        times={}
        invalid={}
        for k,v in a.items():
            assert v["n"]==v["written"]==int(lanes)*8192*128
            if "timing" in v:
                assert v["stable"] and v["wrong"]==0
                t=v["timing"]
                assert len(t["samples_ms"])==9 and t["ms"]==median(t["samples_ms"])
                times[k]=t
            else:
                assert k.startswith("sdnn") and v["route"] and v["wrong"]>0
                invalid[k]=v["wrong"]
        assert len({a[k]["digest"] for k in times})==1
        assert set(times)=={"native","dsl1","dsl4","dsl8"} and len(invalid)==3
        ratio=min(v["ms"] for k,v in times.items() if k!="native")/times["native"]["ms"]
        report["matched"][lanes]=dict(ms=times,wrong_sdnn=invalid,relative=ratio,
                                      n=a["native"]["n"],digest=a["native"]["digest"])
    dims=load("broadcast.json")
    summary=report["address_sweep"]={}
    for key,item in dims["cases"].items():
        dim,mode=key.rsplit("_",1)
        status=summary.setdefault(dim,dict(valid=[],compile_failure=[],mismatch=[],unstable=[]))
        if "error" in item:
            status["compile_failure"].append(mode)
        elif not item["stable"]:
            status["unstable"].append(mode)
        elif item["mismatched"] or item["written"]!=item["n"]:
            status["mismatch"].append(mode)
        else:
            status["valid"].append(mode)
    assert len(seen)==1
    report["board"]=seen.pop()
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    out=summarize(args.folder)
    args.out.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    print(out["board"],[(n,round(v["relative"],2)) for n,v in out["matched"].items()])
