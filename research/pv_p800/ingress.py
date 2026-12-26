"""Byte-audited Q staging and K/V page reader comparisons.

Read actual snapshots via lab.sh. Same full production history binary, same
query order, parameters, visible pages and recovery logic. No model scores.
"""
from argparse import ArgumentParser
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import torch
from boundary import candidate, configure, CONTEXTS, STEM
from block_times import replay


def check(ctx, layer, names):
    f=torch.load(f"/pages/c{ctx}-l{layer}.pt",map_location="cpu",weights_only=True)
    assert int(f["context"])==ctx and f["enable_te"]
    inputs=tuple(f[key].cuda() for key in ("q","k","v"))
    ids=f["table"][0,:ctx//128].long().contiguous().cuda()
    assert ids.unique().numel()==ids.numel()
    slots=(ids[-64:,None]*128+torch.arange(128,device="cuda")).flatten()
    short=ctx in CONTEXTS[:2]
    variants={"old":{},**({"join":dict(fused_short=True)} if short else {
        "vector":dict(vector=True),"token":dict(token_layout=True),
        "both":dict(vector=True,token_layout=True)})}
    calls={}
    states={}
    report={}
    for label,kw in variants.items():
        if label!='old' and names and label not in names:
            continue
        seg,out,audit,n,_=candidate(f,inputs,ids,slots,layer,**kw)
        states[label]=seg,out,audit
        calls[label+"_prep"]=seg.pages
        calls[label+"_full"]=seg
        seg.with_host()
        page_modes=[*seg.known["keep"],*seg.known["pv"],seg.guard,out]
        # The two history views contain unaddressed rows in the last padded
        # tile. Only initialized positions are compared.
        sizes=[x.numel() for x in page_modes]
        tile=384 if short else 512
        start=(ctx-8192)//tile*tile
        page_modes[5]=page_modes[5][:,:ctx]
        page_modes[6]=page_modes[6][:,:ctx-start]
        values=[v.cpu().contiguous() for v in page_modes]
        if label=="old":
            reference=values
        different=[(v.view(torch.uint8)!=r.view(torch.uint8)).sum().item() for v,r in zip(values,reference)]
        print(ctx,layer,label,n,different,flush=True)
        report[label]=dict(mismatch_bytes=different,repair=n,layout=list(seg.known["keep"][0].stride()),
                           numel=sizes)
    metrics=replay(calls)
    for name,(fn,out,audit) in states.items():
        # Stage and core graphs alias a worker's actual resident workspace.
        fn.with_host()
        audit()
        assert torch.equal(out.cpu(),reference[-1]) or any(report[name]["mismatch_bytes"])
    print("CLOCK",ctx,layer,{k:round(v["ms"],4) for k,v in metrics.items()},flush=True)
    return dict(audit=report,metrics=metrics)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path("ingress.json"))
    p.add_argument('--names',nargs='*')
    p.add_argument('--contexts',nargs='+',type=int,default=list(CONTEXTS))
    a=p.parse_args()
    torch.set_num_threads(6)
    cfg=configure()
    d=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
           binary=sha256((Path("long_variant")/(STEM+".xpubin")).read_bytes()).hexdigest(),inputs={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx,layer in [(k,0) for k in a.contexts]+([(32768,47)] if 32768 in a.contexts else []):
            d['inputs'][f'{ctx}-{layer}']=check(ctx,layer,a.names)
            a.out.write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
            gc.collect()
            torch.cuda.empty_cache()
