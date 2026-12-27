"""Switch an independent prefix comparison from forced tokens to greedy generation."""
import json
from hashlib import sha256
from pathlib import Path
import shutil
import sys

from stage_lengths import replace,trajectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_cases import REF,sequence


def extend_lookup(code):
    # Change the request length and spacing only. The scoring function stays intact.
    a,b=code.split("\ndef score(",1)
    a=replace(a,"def example(tok, i):","def example(tok, i, n=32768):")
    a=replace(a,"    rng = random.Random","    assert n in (8192,16384,24576,32768)\n    band=n//8\n    rng = random.Random")
    a=a.replace("4096","band")
    a=replace(a,"content[: 32768 -","content[: n -")
    a=replace(a,"len(ids) == 32768","len(ids) == n")
    return a+"\ndef score("+b


def patch(dest,ref,arm,size):
    portable=arm=="portable"
    work=dest.parent
    assert int(size) in (48,96,192,240,384)
    stem="model_timeline" if portable else "model_timeline_official"
    f=dest/(stem+".py")
    code=f.read_text()
    assert "lengths.measure(ask,report,args,prompt)" in code
    code=replace(code,'rpc(engine, "install_native_audit", fixed)','rpc(engine, "install_native_audit", [])')
    code=replace(code,"min_tokens=OUTPUT_TOKENS, ignore_eos=True","ignore_eos=True")
    if portable:
        # Follow the same preheat order as natural_stage.py. No forced logit checks.
        code=code[:code.index('        report["warmup"] = [projection_sample("stock", 0')]+'''
        from natural_lengths import run
        def ask(p, index):
            nonlocal prompt
            prompt=p
            if index==-4:
                return projection_sample("stock",0,trace=True,projection_mode="stock",paired_gate_mode="stock")
            if index==-3:
                return projection_sample("stock",1,trace=True,paired_gate_mode="stock")
            if index==-2:
                return projection_sample("stock",2)
            return projection_sample("candidate",max(0,index))
        run(engine,args,rpc,report,prompt,ask)

if __name__=="__main__":
    main()
'''
    else:
        code=replace(code,"    ask(prompt,0,\"official\")\n    lengths.measure(ask,report,args,prompt)",
            "    from natural_lengths import run\n    run(engine,args,rpc,report,prompt,lambda p,i:ask(p,i,'official'))")
        src=work/"p800_portable_progress.py"
        (dest/src.name).write_text(trajectory(src.read_text()))
        shutil.copyfile(work/"p800_official_benchmark.py",dest/"p800_official_benchmark.py")
        worker=dest/"timeline_worker.py"
        worker.write_text(replace(worker.read_text(),"class OfficialTimelineWorker(TimelineMixin, AuditWorker):\n    pass",
            """class OfficialTimelineWorker(TimelineMixin, AuditWorker):
    def set_p800_natural_sampling(self, enabled):
        self._p800_natural_sampling=bool(enabled)
        return self.rank"""))
    for name,pin in REF.items():
        src=ref/name
        assert sha256(src.read_bytes()).hexdigest()==pin
        if name=="recall.py":
            (dest/"stage_lookup.py").write_text(extend_lookup(src.read_text()))
        else:
            shutil.copyfile(src,dest/name)
    for name in ("prefix_inputs.py","natural_lengths.py"):
        shutil.copyfile(Path(__file__).with_name(name),dest/name)
    previous=sequence((ref/"stage_pairs.json").read_bytes())
    (dest/"qa_refs.json").write_text(json.dumps(dict(panel=int(size),keys=previous)))
    compile(code,str(f),"exec")
    f.write_text(code)


if __name__=="__main__":
    patch(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
