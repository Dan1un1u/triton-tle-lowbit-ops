"""Connect the standalone post-RoPE and production fused-write boundaries.

Keep all activations private. Each arm recomputes the current block, with the
same physical history. This diagnostic carries no timing claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from contract_suite import cases, item, save

HERE=Path(__file__).resolve().parent


def capture(dst,pv,fp,writer):
    import torch
    from graph import read,capture_graph
    from projected import prepare
    from ingress_check import load,attach
    from ingress_seal import proof as writer_proof
    from vendor_ab import quantize_prefill_qkv,diff
    import fp_seal,seal
    from runtime import Workspace
    from float_path import FloatWorkspace
    from headroom import Scaled
    from v_policy import ZeroCenter,WIDE
    from prefix51 import Budget
    lo,hi=seal.verify(pv),fp_seal.verify(fp)
    fppaths=[p/"candidate.so" for p in fp_seal.paths(fp,hi)]
    paths=[p/"candidate.so" for p in seal.paths(pv)]
    fn,_=load(writer/"writer.so")
    result=dict(card=os.environ["PV_GPU"],writer=writer_proof(writer)["writer"],
                proof=dict(pv=lo,fp16=hi),cases=[])
    dest=dst
    dest.mkdir(mode=0o700)
    def digest(x):
        return hashlib.sha256(x.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
    def process(ctx,layer,kind,policies):
        row=item(ctx,layer,kind,policies)
        src=read(ctx,layer)
        q,k,v,table,_,_,_,_=src
        dev=q.codes.device
        q0,k0,v0,_,_,_=prepare(src)(layer)
        snap=torch.load(f"/fixtures/prefill-kv{ctx}-layer{layer}.pt",weights_only=True,map_location="cpu")
        launch=attach(src,snap,fn)
        touched=table[0,ctx//64-128:ctx//64].long()
        pos=torch.arange(ctx-8192,ctx,device=dev,dtype=torch.long)
        slots=(table[0].index_select(0,pos//64).long()*64+pos%64).contiguous()
        assert touched.unique().numel()==128
        def tensors(query):
            return {tag+attr: (val if tag=="q" else val.index_select(0,touched)).clone()
                    for tag,t in zip("qkv",(query,k,v))
                    for attr,val in (("",t.codes),("_scale",t.scales))}
        expected=tensors(q)
        def poison():
            for attr in ("codes","scales"):
                for t in (q,k,v):
                    a=getattr(t,attr)
                    fill=-128 if attr=="codes" else -1.
                    if t is q:
                        a.fill_(fill)
                    else:
                        a.index_fill_(0,touched,fill)
        poison()
        launch()
        assert all(torch.equal(expected[t],x) for t,x in tensors(q).items())
        row.update(writer_exact=True,post={},production={},post_vs_production_l2={})
        active=kind=="pv"
        name=lo["variant"] if active else hi["variant"]
        arms=["r44","r51"] if active else ["matched"]
        def workspace(arm):
            if not active:
                return FloatWorkspace(src,*fppaths)
            cls=Budget if arm=="r51" else ZeroCenter if layer==0 else Scaled if layer in WIDE else Workspace
            w=cls(src,*paths,lo["variant"],lo["block"],lo["cols"])
            if cls is Budget:
                w.zero=layer==0
            if cls is Scaled:
                w.factor=16
            return w
        row["name"]=name
        prod={}
        post_data={tag:x.cpu().contiguous() for tag,x in zip("qkv",(q0,k0,v0))}
        for arm in arms:
            ws=workspace(arm)
            out=torch.empty_like(q0)
            def from_projection():
                launch()
                ws.q=q
                return ws.run(out)
            expect=from_projection().clone()
            g,y=capture_graph(torch.musa,from_projection)
            y.fill_(float("nan"))
            g.replay()
            assert torch.isfinite(y).all() and torch.equal(y,expect)
            row["production"][arm]=digest(y)
            prod[arm]=expect
            del g,ws,out,y,expect
        def encode():
            z=quantize_prefill_qkv(q0,k0,v0,slots,k,v,rows=32,warps=8,head_major_v=True)
            assert z is not None
            return z
        poison()
        separated=tensors(encode())
        row["input_delta"]={}
        for tag,x in separated.items():
            prior=expected[tag]
            err=(x.float()-prior.float()).abs()
            row["input_delta"][tag]=dict(changed=int((x!=prior).sum()),peak=float(err.max()),
                                         elements=x.numel(),l2=diff(x,prior))
        for arm in arms:
            ws=workspace(arm)
            out=torch.empty_like(q0)
            def standalone():
                ws.q=encode()
                return ws.run(out)
            expect=standalone().clone()
            g,y=capture_graph(torch.musa,standalone)
            for _ in range(3):
                y.fill_(float("nan"))
                g.replay()
                assert torch.isfinite(y).all() and torch.equal(y,expect)
            row["post_vs_production_l2"][arm]=diff(y,prod[arm])
            row["post"][arm]=digest(y)
            folder=dst/row["key"]/arm
            folder.mkdir(parents=True)
            torch.save(post_data,folder/"post.pt")
            torch.save(y.cpu().contiguous(),folder/(name+".pt"))
            del ws,g,y,out,expect
        return row
    for spec in cases(True,True):
        row=process(*spec)
        result["cases"].append(row)
        print(row["key"],row["post_vs_production_l2"],
              {k:v["changed"] for k,v in row["input_delta"].items()},flush=True)
        if spec[0]==32768:
            save(dest/"partial.json",result)
    assert len(result["cases"])==192
    save(dest/"capture.json",result)


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    for x in ("dest","pv","fp","writer"):
        p.add_argument(x,type=Path)
    args=p.parse_args()
    capture(args.dest,args.pv,args.fp,args.writer)
