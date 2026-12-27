"""Isolate the K tile on the two short blocks. Keep all address pitches coupled."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import os

ORIGINAL="p800_critical_early_kv"
WIDTHS=(384,512,448,320,256)


def prepare(directory,width):
    assert width in WIDTHS and width!=384
    symbol=f"px_k{width}"
    def clone(path):
        lines=path.read_text().splitlines(keepends=True)
        out=[]
        for line in lines:
            if line.startswith('#include "') and 'compact_causal_key384.hpp' in line:
                out.append(clone(directory/line.split('"')[1]))
            else:
                out.append(line)
        return "".join(out)
    code=clone(directory/(ORIGINAL+".xpu"))
    assert code.count("constexpr int keys = 384;")==1 and code.count("void "+ORIGINAL+"(")==1
    code=code.replace("constexpr int keys = 384;",f"constexpr int keys = {width};")
    code=code.replace("void "+ORIGINAL+"(","void "+symbol+"(")
    (directory/(symbol+".xpu")).write_text(code)


def run(ctx,widths):
    from boundary import prepare as pages,capture
    from block_times import replay
    import compact_full as full
    import expand_paged_kv as ek
    import expand_paged_pv as ev
    import torch

    orig=full._native_kernel
    old=full.key_tile
    keep={}
    records={}
    methods={}
    try:
        for w in widths:
            sym=ORIGINAL if w==384 else f"px_k{w}"
            def configured(n,w=w):
                return w if n==ctx else old(n)
            def kernel(symbol,device,sym=sym):
                return orig(sym if symbol==ORIGINAL else symbol,device)
            full._native_kernel=kernel
            full.key_tile=ek.key_tile=ev.key_tile=configured
            graphs,check,held,others,verify,meta=pages(ctx,0)
            task=graphs["custom"]
            launch=task.known["launch"]
            state=launch.stages[0]()
            core=launch.stages[1]
            keep[w]=(task,check,held,others,verify,meta,launch,state,graphs)
            y=held[-1].cpu().float()
            if w==384:
                base=y
                flags=task.known["decision"]
                steps=launch.shift_reference
                methods["fp16"]=graphs["fp16"]
            records[w]=dict(binary=sha256(Path(sym+".xpubin").read_bytes()).hexdigest(),
                            rel_l2=float((y-base).norm()/base.norm()),
                            bit_diffs=int((y!=base).sum()),
                            flags_changed=int((task.known["decision"]!=flags).sum()),
                            repairs=meta["repairs"])
            assert torch.isfinite(y).all()
            assert all(torch.equal(a,b) for a,b in zip(steps,launch.shift_reference))
            methods[str(w)]=task
            methods[f"core_{w}"]=capture(lambda:core(state))
            print("TILE_ADDED",ctx,w,records[w],flush=True)
        timings=replay(methods)
        for w,row in keep.items():
            task,check=row[:2]
            task.with_host()
            check()
        print("TILE_GRAPH",ctx,{k:round(v["ms"],5) for k,v in timings.items()},flush=True)
        return dict(records=records,timing=timings)
    finally:
        full.key_tile=ek.key_tile=ev.key_tile=old
        full._native_kernel=orig


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--generate",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--widths",nargs="+",type=int,default=WIDTHS)
    args=parser.parse_args()
    assert args.widths[0]==384
    if args.generate:
        for w in args.widths[1:]:
            prepare(args.generate,w)
    else:
        import torch
        from boundary import configure
        staff=configure()
        assert not args.output.exists()
        doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],blocks={})
        with torch.cuda.stream(torch.cuda.Stream()):
            for n in [8192,16384]:
                doc["blocks"][n]=run(n,args.widths)
                args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
