"""Exact replay of the metadata from a real, full 32K expert assignment."""
from statistics import median
import torch
from decode_bench import graphify
import moe_columns
import moe_bins
import moe_fold
import ordered_down as od


def check(a,b,tag):
    assert a.shape==b.shape and a.dtype==b.dtype,(tag,a.shape,b.shape,a.dtype,b.dtype)
    actual=a.contiguous().cpu().view(-1).view(torch.int32)
    expect=b.contiguous().cpu().view(-1).view(torch.int32)
    bad=(actual!=expect)
    if bad.any():
        indices=bad.nonzero().flatten()[:5]
        raise ValueError((tag,bad.sum().item(),indices.tolist(),actual[indices].tolist(),expect[indices].tolist()))


def run(data,xs,layer,args,rank,measure,collect):
    x,_,scales,ws,counts,prob,order,bm,clear=xs
    ids=data["topk_ids"].to(x.device)
    print("FOLD_SIGNATURE",rank,bm,clear,[(v.dtype,tuple(v.shape),v.stride()) for v in
        (ids,prob,order,scales)],flush=True)
    assert ids.shape==(32768,8) and ids.is_contiguous() and ids.dtype==torch.int32
    wanted=torch.argsort(data["topk_ids"].flatten(),stable=True).int()
    check(order,wanted,"permutation")
    hist=torch.empty((48,2,128),device=x.device,dtype=torch.int32)
    moe_bins.invoke("moe_expand","moe_prefix_match",48,ids,hist)
    ref,base_inv=moe_columns.prepare(xs)
    def verify(output):
        (a,b,rows,w,plan,source,acc),inv=output
        check(source,ref[-2],"ids")
        check(inv,base_inv,"inverse shift")
        check(rows,ref[2],"coefficient")
        count=int(ref[4][-1].item())
        check(plan[-1],ref[4][-1],"plan count")
        assert 0<count<=plan[0].numel()
        for i in range(3):
            check(plan[i][:count],ref[4][i][:count],"plan "+str(i))
        assert float(acc.abs().max())==0.
    alt=lambda:moe_fold.prepare(xs,hist)
    verify(alt())
    print("FOLD_MATCH",rank,layer,od.EXPONENTS[ws.data_ptr()][1],flush=True)
    paths={"base":lambda:moe_columns.prepare(xs),"candidate":alt,
           "fold":lambda:moe_fold.fold(xs,hist),"plan":lambda:moe_fold.plan_clear(xs)}
    bench={k:graphify(f,1) for k,f in paths.items()}
    verify(bench["candidate"](None))
    samples=measure(bench,args.reps,args.inner)
    if args.trace:
        collect(bench,layer)
    verify(bench["candidate"](None))
    ms={k:round(median(r["ms"]/r["inner"] for r in samples if r["name"]==k),6) for k in bench}
    print("FOLD_TIMING",rank,layer,ms,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,compiled={k[0]:v[-1] for k,v in moe_bins.CACHE.items()},
                exponent=od.EXPONENTS[ws.data_ptr()][1],bm=bm,clear=clear,samples=samples,summarized=ms)
