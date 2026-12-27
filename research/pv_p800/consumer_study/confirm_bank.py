"""Independent confirmation with the original binary and two repair paths."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from time_bank import BINARY,STEM,control_words

def run(args):
    import torch
    from confirm_layer import setup,full,cfg,measure_layer,SdnnKernel
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernel=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    assert sha256(kernel.blob).hexdigest()==BINARY and cfg.POLICY==29 and cfg.P_TARGET==127.
    ref=json.loads(Path("region_inputs.json").read_bytes())
    raw=args.plans.read_bytes()
    selections=json.loads(raw)
    # No table not admitted by the registered enumeration may reach K640.
    allowed=json.loads(Path("relax_inputs.json").read_bytes())
    assert 1<=len(selections)<=10 and not {"127","zero","off","current"}&set(selections)
    assert all(len(v)==96 for v in selections.values())
    assert not args.out.exists()
    board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12]
    run=dict(board=board,binary=BINARY,plans=sha256(raw).hexdigest(),rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.ids:
            j=i-96
            assert 0<=j<96 and i not in run["rows"]
            source=args.states/f"tail-layer-{i}.pt"
            assert sha256(source.read_bytes()).hexdigest()==ref["sources"][j]
            original=list(cfg.layer_budget(i%48))
            ctl={}
            for name,m in selections.items():
                row=m[j]
                assert row in ref["bank"][j] or row in allowed["bank"][j]
                words=[[0]*4] if row==[0]*4 else [[0]*4,row]
                ctl[name]=control_words(words,original,i)[-1]
            kernels={k:kernel for k in ("127",*ctl)}
            record=measure_layer(i,args.states,kernels,windows=ctl,
                                 safe_capture=True,check_production=True)
            record["controls"]=ctl
            run["rows"][i]=record
            if len(run["rows"])%4==0 or i==args.ids[-1]:
                args.out.write_text(json.dumps(run,separators=(",",":"),allow_nan=False)+"\n")
            print("CONFIRM_SLOT",i,len(kernels)+1,flush=True)
    print("CONFIRM_COMPLETE",len(run["rows"]),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--states",type=Path,default=Path("/states"))
    p.add_argument("--plans",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ids",type=int,nargs="+",default=list(range(96,192)))
    assert __debug__
    run(p.parse_args())
