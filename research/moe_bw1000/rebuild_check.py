"""Compare independent S296 captures and MoE re-builds entirely on the host.

Reads only recorded JSON and the uncompressed bytes of torch.save archives.
Never exports tensor values, per-prompt identifiers or filesystem paths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def read(path):
    return json.loads(path.read_bytes())


def stamp(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_compare(p,q):
    """Test equality of the pickle metadata and every tensor storage.

    Ignore ZIP container offsets and .data/serialization_id. Do not unpickle
    or re-encode a tensor. Mismatches are recorded, never rounded away.
    """
    assert not p.samefile(q)
    def index(z):
        entries={a.filename.split("/",1)[1]:a for a in z.infolist()}
        assert len(entries)==len(z.infolist()) and "data.pkl" in entries
        return {k:v for k,v in entries.items() if k!=".data/serialization_id"}
    def unequal(a,b):
        while True:
            x=a.read(2**20)
            if x!=b.read(2**20):return True
            if not x:return False
    with zipfile.ZipFile(p) as a,zipfile.ZipFile(q) as b:
        m,n=index(a),index(b)
        assert m.keys()==n.keys()
        diff=0
        total=0
        payloads=0
        for name in sorted(m):
            if name.startswith("data/"):
                payloads+=1
                total+=m[name].file_size
            with a.open(m[name]) as x,b.open(n[name]) as y:
                diff+=int(unequal(x,y))
    assert payloads>0
    return dict(storages=payloads,storage_bytes=total,records=len(m),different=diff)


def captures(a,b):
    index=read(a/"index.json")
    assert index==read(b/"index.json")
    assert index["post"] and index["profile"]=="s296" and index["graph_replays"]==127
    assert index["decode"]["steps"]==127 and index["decode"]["untimed"]
    assert index["shape"]==[192,128] and index["panel"]==[16,64]
    assert [x["call"] for x in index["records"]]==[0,60,120,191]
    files={x.name for x in a.glob("*.pt")}
    assert files=={x.name for x in b.glob("*.pt")} and {"counts.pt","decode.pt"}<=files
    assert len(files)==6
    details=[archive_compare(a/n,b/n) for n in sorted(files)]
    return {"archives":len(details),**{k:sum(x[k] for x in details) for k in details[0]}}


def operator_stats(op,dec,co,name,mode):
    assert [x["site"] for x in op["tests"]]==[0,60,120,191]
    assert dec["count"]==co["sites"]==508
    assert dec["checks"]["rgt"]==[0]*12
    if mode in ("160","164","168"):
        from ffn_product_link import bind_product
        wire=bind_product(co,dec,int(mode),60,op["study"])
        assert wire["checks"]==[0]*4 and wire["chain_mismatch"]==0
        physical=wire["layout"]
        if name in ("p_top8","p_issue","p_duet"):
            if name in ("p_issue","p_duet"):
                from ffn_recipe import validate_grid
                validate_grid(name,op)
            assert set(op["selection_edge"])=={"concentrated","balanced","rotating","ties","wide"}
            assert all(check["diff"]==[0]*8 for check in op["selection_edge"].values())
            assert len(op["libraries"]["ffn_top8"])==64
    else:
        assert co["checks"][mode]==[0]*4 and co["chain_mismatch"][mode]==0
        assert dec["libraries"]==co["libraries"]
        physical=co["sector_map"][mode]
    assert op["reference"]==op["binaries"]["s296"]
    peak={}
    for test in op["tests"]:
        result=test["checks"][name]
        assert result["ok"] and result["exact"] and test["timed_output_exact"]
        if test["site"]!=191:assert test["norm_boundary"]["exact"]
        assert result["gate_bits"]==65536*768
        for key in ("product_l2","down_l2","output_l2"):
            assert 0<=result[key]<.01
            peak[key]=max(peak.get(key,0),result[key])
    return dict(captures=len(op["tests"]),decode_sites=co["sites"],
                physical=physical,max_relative_l2=peak)


def compare(original,copy,first,second,name="p_u1",mode="64"):
    stats=captures(first,second)
    out=dict(verified=False,recipe=name,mode=mode,tensors=stats,records={})
    by_run=[[],[]]
    handoff="ffn-handoff" if mode in ("160","164","168") else "ffn-compact"
    for key,f in [("op","ffn-lab"),("dec","ffn-dec-pair"),("co",handoff)]:
        files=[]
        for i,(base,source) in enumerate(((original,first),(copy,second))):
            d=base.with_name(base.name+key)
            path=d/(f+".json")
            files.append(path)
            x=read(path)
            p=read(d/"ffn-plan.json")
            assert x["verified"] and p["study"]["verified"] and p["ref"]["verified"]
            assert x["index"]==p["index"]==stamp(source/"index.json")
            assert x["contracts"]==p["overlay"]
            assert x["ref"]==p["ref"]["source"] and x["study"]==p["study"]["source"]
            identity={k:p[k] for k in ("study","ref","launcher","runner")}
            assert out.setdefault("identity",identity)==identity
            by_run[i].append(x)
        assert not files[0].samefile(files[1])
        x,y=[a[-1] for a in by_run]
        if key=="op" and name=="p_duet":
            from ffn_budget import check_copy,lab_request
            check_copy(x,y)
            def external(a):
                return [site["vendor"]["boundary_binaries"].get("wave_restore") for site in a["tests"]]
            assert external(x)==external(y)
            for observed in (x,y):
                lab_request(observed)
            if "wave_budget" in x:
                out["wave_budget"]=x["wave_budget"]
            from issue_receipt import checked_metadata
            for record in ("gate_issue","down_issue"):
                assert checked_metadata(x[record])==checked_metadata(y[record])
        for k in ("bus","index","contracts","libraries","binaries","reference","norm","routers",
                  "baseline","selection_edge","product_layout","producer_modes","comparison"):
            if k in x or k in y:assert x[k]==y[k],(key,k)
        out["records"][key]=[stamp(z) for z in files]
    for k,z in zip(("first","second"),by_run,strict=True):
        out[k]=operator_stats(*z,name,mode)
    op,dec,co=by_run[0]
    out.update(binaries=op["binaries"][name],libraries={**op["libraries"],**dec["libraries"],**co["libraries"]},
               identical_archives=stats["different"]==0)
    out["verified"]=out["identical_archives"]
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("run without -O")
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("original","copy","first","second","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--name",default="p_u1")
    parser.add_argument("--mode",default="64")
    arg=parser.parse_args()
    res=compare(arg.original,arg.copy,arg.first,arg.second,arg.name,arg.mode)
    with arg.out.open("x") as g:json.dump(res,g,sort_keys=True,allow_nan=False)
    print(res["verified"],res["tensors"],res["second"])
    if not res["verified"]:raise SystemExit(2)
