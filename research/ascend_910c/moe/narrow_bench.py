"""Measure splitting only the final Down slice, with and without canonical output."""
from pathlib import Path
from statistics import median
import json

# A split here always means a pair of adjacent 256-wide panels. All early
# 512-wide operations keep the same tile, coefficient and packed BF16 address.
ARMS=("front","fill","late_tail","half","last_two","all")
ENDS=("local","packed","canonical")


def pieces(arm):
    k={"front":0,"fill":0,"late_tail":1,"half":1,"last_two":2,"all":4}[arm]
    parts=[]
    for i in range(4):
        if i<4-k:
            parts.append((i*512,512))
        else:
            parts.extend([(i*512,256),(i*512+256,256)])
    return parts


def plan(arm):
    # front/half use the deployed front16 for completed W512 slices.
    # late_tail uses a standalone reset at *every* slice boundary.
    blocks=pieces(arm)
    fused=arm not in ("fill","late_tail")
    return [(begin,w,"front16" if fused and w==512 else "fill",
             i>0 and not (fused and blocks[i-1][1]==512))
            for i,(begin,w) in enumerate(blocks)]


def run(data,xs,layer,args,rank,measure,collect,same):
    import torch
    import torch.distributed as dist
    import dma_runtime as dma
    import ordered_down
    import moe_bins
    import moe_fold
    from decode_bench import graphify
    from moe_columns import N,D,prepare,load,column,writeback
    from moe_nz import replay_nz,Panel
    from panel_down import packed
    root=Path("/columns/base")
    settings=json.loads((root/"index.json").read_bytes())["settings"]
    blocked=settings.get("load_mode")=="tileskeep"
    if (not args.operator_graph or args.inner!=2 or args.reps<2 or settings["widths"]!=[256,512] or
        settings.get("weight_layout")!="nz-bulk" or settings.get("load_mode") not in (None,"tileskeep")):
        raise ValueError("need paired W256+W512 NZ consumers and graph mode")
    dev=xs[0].device
    local=packed(data["partial"].to(dev)).view(4,N,512)
    whole=packed(data["output"].to(dev)).view(4,N,512)
    hist=torch.empty((48,2,128),device=dev,dtype=torch.int32)
    moe_bins.invoke("moe_expand","moe_prefix_match",48,data["topk_ids"].to(dev),hist)
    base,_=prepare(xs)
    dma.launch({"half":ordered_down.BINDINGS["scaled"]},"half",*base)
    expected=packed(base[-1].view(torch.int32)).view(4,N,512)
    obj={w:load(root,w,base,blocked=blocked) for w in (256,512)}
    del base
    x=xs[0]
    if blocked:
        from layout_bench import unpack
        x=x.view(8,N,12,32).transpose(1,2).contiguous().view_as(x)
        assert torch.equal(unpack(x),xs[0])
    src=x,replay_nz(xs[1]),*xs[2:]
    counts,bm,clear=src[4],src[7],src[8]
    tasks,arena=moe_fold.allocate(counts,bm,512)
    # Fixed dense allocations. Only the released [N,512] output slots are
    # touched by a canonical receiver; non-split slices never need a gather.
    result=torch.empty_like(whole)
    split=torch.empty((4,2,N,256),dtype=torch.bfloat16,device=dev)
    assert arena.is_contiguous() and result.is_contiguous() and split.is_contiguous()
    stats={}
    functions={}
    destinations={}
    def new(arm,kind):
        profile=plan(arm)
        sizes=len(profile)
        small=sum(w==256 for _,w,_,_ in profile)//2
        cfg=dict(segments=profile,completed=0,calls=0,builds=0,verified=[],
                 assembly=small if kind=="canonical" else 0)
        key=kind+":"+arm
        stats[key]=cfg
        use_tp=kind!="local"
        target=whole if use_tp else local

        def execute(audit=False):
            if audit:
                arena.fill_(7)
                result.fill_(11)
                split.fill_(13)
            moe_fold.launch(counts,bm,clear,tasks,arena)
            coeff,ids,inv=moe_fold.fold(src,hist)
            common=(src[0],src[1],coeff,src[3],tasks,ids)
            if audit:
                moe_fold.verify_reference(src,common+(arena,),inv)
            handles=[]
            for begin,w,restore,clear_first in profile:
                i,j=divmod(begin,512)
                def audit_sum(a):
                    assert a.data_ptr()==arena.data_ptr()
                    same(a,expected[i,:,j:j+w].contiguous(),key+" sum")
                    cfg["verified"].append([begin,w,N*w])
                if w==512:
                    y=column(common+(arena,),inv,begin,w,obj[w],result[i],reuse=restore,
                             audit=audit_sum if audit else None)
                    if audit and restore=="front16":
                        assert torch.equal(arena,torch.zeros_like(arena))
                else:
                    acc=arena.view(-1)[:N*w].view(N,w)
                    if clear_first:
                        acc.zero_()
                    if audit:
                        assert torch.equal(acc,torch.zeros_like(acc))
                    tile=Panel(src[1],begin,w)
                    scale=src[3][:,begin:begin+w]
                    assert scale.stride()==(D,1) and tile.data_ptr()==src[1].data_ptr()+begin*384
                    dma.launch({"half":obj[w][0]},"half",x,tile,coeff,scale,tasks,ids,acc)
                    if audit:
                        audit_sum(acc.view(torch.int32))
                    y=writeback(acc,inv,split[i,j//w],obj[w][1])
                if audit:
                    same(y,local[i,:,j:j+w].contiguous(),key+" local")
                if use_tp:
                    handles.append(dist.all_reduce(y,group=dist.group.WORLD,async_op=True))
                    cfg["calls"]+=1
            for job in handles:
                job.wait()
                cfg["completed"]+=1
            if use_tp:
                assert len(handles)==sizes
            if kind=="canonical":
                for pos in range(4-small,4):
                    torch.cat((split[pos,0],split[pos,1]),dim=1,out=result[pos])
            cfg["builds"]+=1
            return result

        def validate(out):
            assert out.data_ptr()==result.data_ptr()
            if kind=="canonical" or small==0:
                same(out,target,key)
            else:
                if small<4:
                    same(out[:4-small],target[:4-small],key+" original")
                for pos in range(4-small,4):
                    for j in range(2):
                        same(split[pos,j],target[pos,:,j*256:j*256+256].contiguous(),key+" split")
        validate(execute(True))
        runner=graphify(execute,1)
        validate(runner(None))
        functions[key]=runner
        destinations[key]=validate

    for arm in ARMS:
        for kind in ENDS:
            new(arm,kind)
        print("NARROW_MATCH",rank,layer,arm,flush=True)
    samples=measure(functions,args.reps,args.inner)
    if layer==args.layers[0]:
        for metric in args.bank_metrics:
            collect(functions,str(layer)+"-"+metric,metric=metric)
    for name,fn in functions.items():
        destinations[name](fn(None))
    medians={key:round(median(s["ms"]/s["inner"] for s in samples if s["name"]==key),6)
             for key in functions}
    active={s:d for (f,s,_),(_,d) in moe_bins.CACHE.items() if f in ("moe_expand","moe_fold","moe_reclaim")}
    print("NARROW_TIMING",rank,layer,medians,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,blocked=blocked,verified=stats,active=active,
                compiled={str(w):kernel[2] for w,kernel in obj.items()},samples=samples,summarized=medians)
