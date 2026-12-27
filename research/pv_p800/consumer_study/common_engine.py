"""Interleave P127 tables inside one model instance, without changing a binary.

All arms keep the same compiled policy, sampling, page map and graph. Only
the contents of the pre-existing float32[48,4] table are different. Prepare
the four tables once. Both RPCs, all checks and all scoring are untimed.
"""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import time

HERE=Path(__file__).resolve().parent
ARMS=("off","current","history","union")
KEY="0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"


def stamp(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def pack(v):
    assert len(v)==96 and all(len(t)==4 for t in v)
    for j,row in enumerate(v):
        for w in row:
            assert type(w) is int and 0<=w<4096
            start=1+(w>>6)
            assert (w==0 or w&63 in (2,3,4,6,8,10,12,16,20,24,28,32))
            assert start in (1,3,5,9,13,17,21,25,29,33) and start+(w&63)<=(25 if j<48 else 38)
    return [[x|(y<<12) for x,y in zip(a,b)] for a,b in zip(v[:48],v[48:])]


def read_plans(path):
    doc=json.loads(path.read_bytes())
    assert set(doc)==set(ARMS)
    t={k:pack(doc[k]) for k in ARMS}
    assert all(not any(q) for q in t["off"]) and any(any(q) for q in t["current"])
    return t


def sequence(i):
    assert i>=0
    return [ARMS[(i+k)%4] for k in (0,1,3,2)]


def pair_sequence(i):
    assert i>=0
    # Complementary ABBA and BAAB quartets. The first arm occupies each
    # slot equally; both configurations see the same prompt once.
    return (ARMS[:2] if i%4 in (0,3) else ARMS[1::-1])


def exclude(packet):
    rows=packet["rows"]
    assert packet["done"] and not packet["forced"] and packet["build"]["panel"]==96 and len(rows)==96
    keys=[]
    for i,t in enumerate(rows):
        assert [s["name"] for s in t]==sequence(i)
        assert len({s["input"] for s in t})==1
        keys.append(t[0]["input"])
    assert len(set(keys))==96 and all(len(k)==64 for k in keys)
    return sorted(keys)


def cpu_tag(name):
    # Also update the driver's untimed dispatch metadata, independently of
    # the worker check. This function can run in the worker's process.
    import pv_features as cfg
    if not hasattr(cfg,"_unmodified_pv_table"):
        cfg._unmodified_pv_table=cfg.budget_matrix
        cfg._pv_choices=read_plans(HERE/"consumer_plans.json")
        for k,i in (("off",24),("current",29)):
            assert stamp(cfg._pv_choices[k])==stamp(cfg._unmodified_pv_table(i))
        def lookup(i):
            if i==29:
                return cfg._pv_choices[cfg._active_choice]
            return cfg._unmodified_pv_table(i)
        cfg.budget_matrix=lookup
    cfg._active_choice=name
    return stamp(cfg.budget_matrix(29))


def switch(worker,name):
    import torch
    import pv_features as cfg
    import compact_full as full
    assert cfg.POLICY==full.POLICY==29 and cfg.COUNT==0 and cfg.MODE==3
    assert not getattr(worker,"_arm_active",False) and name in ARMS
    result=cpu_tag(name)
    if not hasattr(worker,"_choices_on_device"):
        device=torch.device("cuda",torch.cuda.current_device())
        worker._choices_on_device={a:torch.tensor(rows,dtype=torch.float32,device=device)
                                   for a,rows in cfg._pv_choices.items()}
        worker._choices_pointer={a:m.data_ptr() for a,m in worker._choices_on_device.items()}
        assert len(set(worker._choices_pointer.values()))==4
        torch.cuda.synchronize()
        def get_table(dev,policy):
            assert worker._arm_active and policy==29
            table=worker._choices_on_device[worker._arm_name]
            assert table.device==dev
            worker._budget_hits+=1
            return table
        full._budgets=get_table
    worker._arm_name=name
    worker._budget_hits=0
    worker._arm_active=True
    return result


def receipt(worker):
    assert worker._arm_active and worker._budget_hits==96
    name=worker._arm_name
    buf=worker._choices_on_device[name]
    assert worker._choices_pointer[name]==buf.data_ptr()
    values=buf.cpu().tolist()
    assert all(int(x)==x for w in values for x in w)
    worker._arm_active=False
    return dict(table=stamp([[int(x) for x in w] for w in values]),calls=worker._budget_hits)


def measure(engine,args,rpc,report,prompt,ask,natural):
    from length_driver import numbers,ROOT,STEM
    from p800_portable_progress import publish,token_hash
    setup=json.loads((HERE/"consumer_build.json").read_bytes())
    plans=read_plans(HERE/"consumer_plans.json")
    assert args.arm=="portable" and len(prompt)==32768
    assert sha256(report["device_uuid"].encode()).hexdigest()[:12]==setup["board"]
    assert report["effective_graph_mode"]=="FULL_DECODE_ONLY"
    assert report["live_decode_capture"]==setup["decode"]
    assert setup["k640"]==KEY==sha256((ROOT/"long_variant"/(STEM+".xpubin")).read_bytes()).hexdigest()
    for name,value in setup["files"].items():
        assert sha256((HERE/name).read_bytes()).hexdigest()==value
    opts=report["options"]
    assert opts["max_num_batched_tokens"]==8192 and opts["max_num_seqs"]==1
    assert not opts["enable_prefix_caching"] and not opts["enforce_eager"]
    assert opts["tensor_parallel_size"]==1 and opts["block_size"]==128
    assert opts["max_model_len"]==32896 and opts["enable_chunked_prefill"]
    panel=setup["panel"]
    assert (panel in (96,384)) if natural else panel==0
    excluded=set(setup.get("exclude",[]))
    assert len(excluded)==(96 if panel==384 else 0)
    doc=dict(build=setup,mode=report["effective_graph_mode"],arm=args.arm,rounds=args.repeats,
             timings=[],rows=[],warmups=[],done=False,forced=not natural,
             tables={a:stamp(v) for a,v in plans.items()},prompt=token_hash(prompt))
    if natural:
        from prefix_inputs import cases
        from stage_eval import grade
        assert args.repeats==1
        ref=json.loads((HERE/"qa_refs.json").read_bytes())
        assert ref["panel"]==panel and excluded<=set(ref["keys"])
        engine._p800_natural_sampling=True
        assert rpc(engine,"set_p800_natural_sampling",True)==[0]
        # The first stock request checks all 192 down prefixes exactly once.
        # Preserve the production auditor's transition for the next request.
        report["warmup"]=[]
        for j in range(-4,0):
            sample=ask(prompt,j)
            assert sample["audit"]["natural_sampling"] and len(sample.pop("natural_token_ids"))==128
            report["warmup"].append({"wall_s":sample["wall_s"]})
            doc["timings"].append(sample["wall_s"])
    else:
        assert args.repeats in (1,4,8,12,16,24,32)

    def run(name,i,ids,case=None):
        expected=doc["tables"][name]
        assert cpu_tag(name)==expected
        assert rpc(engine,"set_consumer_arm",name)==[expected]
        row=ask(ids,max(0,i)) if natural else ask(ids,max(0,i),"candidate")
        (got,)=rpc(engine,"read_consumer_arm")
        assert got==dict(table=expected,calls=96),got
        for meta in row["pv_dispatch"].values():
            assert meta["per_layer"]==plans[name]
        p=numbers(row,32768,"candidate",KEY,natural)
        assert p["input_moves"]==[0,96,192]
        p.update(index=i,name=name,control=got)
        if case is not None:
            tokenizer,item,h=case
            g=grade(tokenizer,item,row["natural_token_ids"])
            g.pop("answer_sha",None)
            p.update(input=h,domain=item[0],score=g)
        return p

    for name in ARMS:
        doc["warmups"].append(run(name,-1,prompt))
    start=time.monotonic()

    def block(i,ids,data):
        group=[run(k,i,ids,data) for k in (pair_sequence(i) if panel==384 else sequence(i))]
        doc["rows"].append(group)
        doc["elapsed"]=time.monotonic()-start
        publish(args.output,doc)
        print("CONSUMER_PAIR",i+1,round(doc["elapsed"],1),*[round(v["wall_s"],5) for v in group],flush=True)

    if natural:
        visited=set()
        for tok,idx,parent,item,h,count,kept in cases(Path("/cases"),args.tokenizer,panel,set(ref["keys"])):
            if len(item[1])==32768:
                assert parent==h and idx==len(visited) and h not in visited
                visited.add(h)
                if h not in excluded:
                    block(len(doc["rows"]),item[1],(tok,item,h))
        assert len(visited)==panel and excluded<=visited and len(doc["rows"])==panel-len(excluded)
    else:
        for i in range(args.repeats):
            block(i,prompt,None)
    doc["done"]=True
    publish(args.output,doc)


def stage(work,label,path,panel):
    import shutil
    sys.path.insert(0,str(HERE.parent/"prefix_study"))
    from stage_lengths import replace
    read_plans(path)
    assert label.startswith("length_") and label.isidentifier() and panel in (0,96,384)
    d=work/label
    f=json.loads((work.parent/"fixed.json").read_bytes())["formal"]
    assert f["n"]==9 and f["prefix_io"]==[0,96,192] and f["k640"]==KEY
    assert json.loads((work.parent/"case.json").read_bytes())["case"]=="prefix-live-local"
    assert d.resolve().parent==work.resolve() and not d.is_symlink()
    for name in ("common_engine.py","consumer_plans.json","consumer_build.json"):
        assert not (d/name).exists() and not (d/name).is_symlink()
    worker=d/"p800_chunk_profile_worker.py"
    timeline=d/"model_timeline.py"
    old="        run(engine,args,rpc,report,prompt,ask)" if panel else "        lengths.measure(ask,report,args,prompt)"
    patched={worker:replace(worker.read_text(),"class PackedDecodeWorker(PortableWorker):",
                 '''class PackedDecodeWorker(PortableWorker):
    def set_consumer_arm(self,name):
        import common_engine
        return common_engine.switch(self,name)

    def read_consumer_arm(self):
        import common_engine
        return common_engine.receipt(self)
'''),
        timeline:replace(timeline.read_text(),old,
            "        import common_engine\n        common_engine.measure(engine,args,rpc,report,prompt,ask,"+str(bool(panel))+")")}
    for target,data in patched.items():
        assert target.resolve().parent==d.resolve() and not target.is_symlink()
        compile(data,str(target),"exec")
        target.write_text(data)
    shutil.copyfile(Path(__file__),d/"common_engine.py")
    shutil.copyfile(path,d/"consumer_plans.json")
    files={p.name:sha256(p.read_bytes()).hexdigest() for p in
        (*patched,d/"common_engine.py",d/"consumer_plans.json",d/"length_driver.py")}
    info=dict(files=files,board=f["board"],k640=f["k640"],short=f["early_sha"],
              decode=f["live_decode"],sampler=f["sampler_sha"],panel=panel)
    if panel==384:
        parent=json.loads(Path(os.environ["PV_CONSUMER_COMPLEMENT"]).read_bytes())
        info["exclude"]=exclude(parent)
        info["parent"]=stamp(parent)
        assert all(info[k]==parent["build"][k] for k in ("board","k640","short","decode","sampler"))
        for file in ("common_engine.py","consumer_plans.json","length_driver.py"):
            assert files[file]==parent["build"]["files"][file]
    (d/"consumer_build.json").write_text(json.dumps(info))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==5
    stage(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]))
