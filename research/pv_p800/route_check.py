"""Calibrate deterministic replay. No acceptance checks or measurements are replaced."""
from pathlib import Path
import sys
import shutil
work=Path(sys.argv[1])
src=(work/"model_timeline.py").read_text()
src=src[:src.index('        # With 260 physical pages')]
if "    engine = LLM(**options)" not in src:
    raise RuntimeError("missing worker entry point")
src=src.replace("    engine = LLM(**options)",'    options["worker_extension_cls"]="route_witness.WitnessWorker"\n    engine = LLM(**options)')
src+="""
        results=[]
        for n,(arm,verify) in enumerate([("stock",False),("stock",False),("candidate",True),
                                         ("candidate",False),("candidate",True),("stock",False),
                                         ("candidate",False),("candidate",True),("stock",False)]):
            mode="record" if n==0 else "compare_fast"
            assert rpc(engine,"witness","start")==[0]
            assert rpc(engine,"set_p800_logit_audit",mode)==[0]
            row=projection_sample(arm,0,verify_routes=verify)
            (delta,)=rpc(engine,"finish_p800_logit_audit")
            (layers,)=rpc(engine,"witness",mode)
            changed=sum(a!=b for a,b in zip(layers["order"],(results[0]["layers"] if results else layers)["order"]))
            print("PAGE_CHANGE",n,changed,layers["order"][:4],layers["order"][-4:],flush=True)
            r=dict(arm=arm,mode=mode,verify=verify,delta=delta,layers=layers,
                   dispatch=row["audit"]["portable_prefill_dispatch"])
            print("P800_ROUTE_WITNESS",n,arm,delta,str(layers)[:320],flush=True)
            results.append(r)
            with open("/probe/route-witness.json","w") as f:
                json.dump(results,f,indent=2,allow_nan=False)
if __name__=="__main__":
    main()
"""
compile(src,"route_probe.py","exec")
(work/"route_probe.py").write_text(src)
if work.resolve() != Path(__file__).parent.resolve():
    shutil.copy2(Path(__file__).with_name("route_witness.py"),work)
