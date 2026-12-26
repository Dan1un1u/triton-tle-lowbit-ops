"""Compare short-chunk calibration and row placement on real staged tensors."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import os
import json
import torch
from boundary import configure, capture
from probe_history import cal, full, _select_repairs_vectorized
from block_times import replay
from pv_features import recent_layer
from pv_repair import grouped


def test(idx,root,timing):
    frame=torch.load(root/("tail-layer-%d.pt"%idx),map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(frame[x].cuda().contiguous() for x in ("q","k","v","qs","ks"))
    ctx=k.shape[1]
    assert ctx==8192*(1+idx//48) and idx<96
    q=q.transpose(0,1).contiguous().transpose(0,1)
    record={}
    calls={}
    alive=[]
    results={}
    for mode in ["base","token","heads"]:
        cal.DIRECT_QUERY_CONTEXTS=(ctx,) if mode=="token" else ()
        cal.DIAGNOSTIC_SHORT_HEADS=(ctx,) if mode=="heads" else ()
        dst=torch.full((8192,32,128),float("nan"),dtype=torch.bfloat16,device=q.device)
        flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
        job=full.build_compact(q,k,v,qs,ks,dst,flags,"p800_compact_writeback_bank_anchor",
                certified_v_gain=True,layer=idx%48,refine_peak=recent_layer(idx%48,ctx))
        job()
        plan=_select_repairs_vectorized(flags.cpu())
        repair=grouped(q,k,v,qs,ks,plan,dst,bucketed=True) if plan else None
        if repair:
            repair()
        y=dst.cpu()
        assert torch.isfinite(y).all()
        a,b=job.shift_reference
        if mode=="base":
            reference=y
            centers=a.cpu()
            back=b.cpu()
            baseplan=plan
        diffs=[int((cur!=ref).sum()) for cur,ref in ((a.cpu(),centers),(b.cpu(),back),(y,reference))]
        err=float((y.float()-reference.float()).norm()/reference.float().norm())
        record[mode]=dict(tiles=sum(len(t) for _,t in plan),elapsed_windows=len(plan),
                delta_l2=err,center_inverse_output=diffs,plan_same=plan==baseplan)
        if timing:
            def call(work=job,fix=repair):
                work(True)
                if fix:
                    fix()
            calls[mode]=capture(call)
            calls[mode+"_cal"]=capture(lambda stage=job.stages[0]:stage(True))
            alive.append((job,flags,dst,repair))
            results[mode]=y
    if timing:
        # Resident workspaces are shared. Cross-check after switching graphs.
        record["graph"]=replay(calls)
        for mode,(_,_,dst,_) in zip(results,alive):
            calls[mode].replay()
            assert torch.equal(dst.cpu(),results[mode])
    print("SHORT_STAGE",idx,[(n,v["tiles"],round(v["delta_l2"],5),v["center_inverse_output"][-1])
                for n,v in record.items() if n!="graph"],
          {k:round(v["ms"],4) for k,v in record.get("graph",{}).items()},flush=True)
    return record


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/states/w26/live-tensors"))
    p.add_argument("--timing",type=int,nargs="+",default=[0,2,4,10,14,18,30,47])
    p.add_argument("--ids",type=int,nargs="+",default=list(range(96)))
    args=p.parse_args()
    torch.set_num_threads(6)
    configure()
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
           short=sha256(Path("p800_critical_early_kv.xpubin").read_bytes()).hexdigest(),data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in args.ids:
            result["data"][idx]=test(idx,args.root,idx%48 in args.timing)
            Path("short.json").write_bytes((json.dumps(result,allow_nan=False)+"\n").encode())
