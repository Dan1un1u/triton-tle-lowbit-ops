"""Time the full incremental repair path, including selecting rows and reading back the bitset."""
from argparse import ArgumentParser
from hashlib import sha256
import os
import json
from time import perf_counter
from statistics import median
from pathlib import Path
import torch
import pv_targeted
from pv_features import POLICY,TARGETED,MERGE,direct_heads,recent_layer
from probe_history import setup, full, SYMBOL, NATIVE, STEM, cal, SdnnKernel, _mixed_launch
from compact_live import _select_repairs_vectorized
from pv_repair import grouped
from bank_replay import delta


def actual(path,index,op,n):
    state=torch.load(path,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[key].cuda() for key in ("q","k","v","qs","ks"))
    layer=index%48
    ctx=k.shape[1]
    assert ctx>=24576 and index//48==ctx//8192-1
    q=q.transpose(0,1).contiguous().transpose(0,1)
    cal.HEAD_ROWS=direct_heads(layer)
    dst=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    previous=full._native_kernel
    def select(symbol,device):
        if symbol!=NATIVE:
            return previous(symbol,device)
        return _mixed_launch(op,device,ctx,224)
    full._native_kernel=select
    try:
        job=full.build_compact(q,k,v,qs,ks,dst,flags,SYMBOL,layer=layer,
                               certified_v_gain=True,refine_peak=recent_layer(layer,ctx))
    finally:
        full._native_kernel=previous
    job(True)
    plan=_select_repairs_vectorized(flags.cpu())
    windows=sum(len(t) for _,t in plan)
    if windows<TARGETED:
        return dict(n=windows,eligible=False)
    # Check every selected row against an independent scan of production
    # masses and risk markers, without using the packed mask.
    inv=job.shift_reference[1].cpu().long().flatten()
    mass=job.mass_buffer.cpu().view(512,512)
    upper=job.upper.cpu().view(-1,1)
    bad=(~((mass>=.05*2**(-job.p_shift))&(mass<1.e20)))|((~((upper>=0)&(upper<64000)))&(mass>=64000))
    mask=bad.flatten()[inv].view(16,4,8,8,64).permute(0,2,4,1,3).reshape(8192,32)
    snapshots={}
    ms={k:[] for k in ("full","targeted")}
    converted=0
    original=dst.cpu()
    for trial in range(-1,n):
        for label in (("full","targeted") if (index+trial)%2 else ("targeted","full")):
            out=dst.clone()
            torch.cuda.synchronize()
            start=perf_counter()
            fix=None
            if label=="targeted":
                fix=pv_targeted.choose(job,q,k,v,qs,ks,plan,out)
            if fix is None:
                fix=grouped(q,k,v,qs,ks,plan,out,bucketed=True)
            fix()
            torch.cuda.synchronize()
            elapsed=(perf_counter()-start)*1000
            if trial==-1:
                if label=="targeted" and job.target_rows is not None:
                    selected=job.target_rows
                    assert torch.equal(torch.sort(selected.long()).values,torch.where(mask.flatten())[0])
                    converted=int(selected.numel())
                snapshots[label]=out.cpu()
                assert torch.isfinite(snapshots[label]).all()
            else:
                ms[label].append(elapsed)
                if trial==n-1:
                    assert torch.equal(snapshots[label],out.cpu())
    a,b=snapshots["full"],snapshots["targeted"]
    if converted:
        assert torch.equal(b[~mask],original[~mask])
    else:
        assert torch.equal(a,b)
    picked=delta(b[mask],a[mask])
    cross=delta(b,a)
    print("ROW_HOST",index,windows,converted,round(median(ms["full"]),3),round(median(ms["targeted"]),3),
          round((cross[0]/cross[1])**.5,6),flush=True)
    return dict(n=windows,rows=int(mask.sum()),converted=converted,eligible=True,wall_ms=ms,
                same_ids=True,repeat_exact=True,protected_l2=picked,delta=cross)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ids",type=int,nargs="+",default=list(range(144,192)))
    p.add_argument("--repeats",type=int,default=9)
    opt=p.parse_args()
    assert TARGETED and MERGE and POLICY==29
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    op=SdnnKernel(STEM,Path('long_variant')/(STEM+'.xpubin'))
    rec=dict(board=sha256(os.environ['P800_EXPECTED_UUID'].encode()).hexdigest()[:12],
             binary=sha256(op.blob).hexdigest(),targeted=TARGETED,policy=POLICY,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in opt.ids:
            rec["rows"][i]=actual(opt.input/f"tail-layer-{i}.pt",i,op,opt.repeats)
            opt.out.write_text(json.dumps(rec,allow_nan=False))
