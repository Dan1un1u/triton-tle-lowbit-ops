"""Compare sparse and dense captured decode on the same addresses and page maps.

A synthetic equivalence and time screen, not a model score. Real requests
and their page table can have a different degree of physical fragmentation.
"""
import argparse
import json
from pathlib import Path
import os
from hashlib import sha256
from statistics import median
os.environ["FLAGOS_P800_INT8_SDNN"]="1"
os.environ["XMLIR_MATMUL_FAST_MODE"]="0"
import torch
import vllm_xpu._C  # noqa
from backends.kunlun_p800.native_decode_counts import native_page_counts
from backends.kunlun_p800.raw_decode import _pair_vector_bridge_kernel,_normalize_shared_page_weights_kernel
from portable.int8_dot import use_kunlun_native_int8
from decode_live import qk_reuse_query_staged,pv_one_launch,active_groups,active_words,encode_groups,pv_live,qk_static,pv_branch,qk_live,qk_pages
from boundary import capture


def timing(graphs,copies,rounds=9):
    samples={k:[] for k in graphs}
    for i in range(rounds):
        labels=list(graphs)
        idx=i%len(labels)
        for k in labels[idx:]+labels[:idx]:
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            samples[k].append(start.elapsed_time(end)*1000/copies[k])
    return {k:{"us":median(a),"samples":a} for k,a in samples.items()}


def run(args):
    assert use_kunlun_native_int8()
    rng=torch.Generator().manual_seed(1927)
    def codes(*shape):
        return torch.randint(-127,128,shape,dtype=torch.int8,generator=rng).cuda()
    def zeros(*shape,dtype=torch.float32):
        return torch.zeros(shape,dtype=dtype,device="cuda")
    def scales(*shape):
        return ((.1+torch.rand(shape,generator=rng))*.008).cuda()
    q=codes(32,128)
    k=codes(260,128,4,128)
    v=codes(260,128,4,128)
    qs=scales(32)
    ks=scales(260,4,128)
    vs=scales(260,4,128)
    # Physical order may be discontinuous. Reserve slot zero in the regular case.
    table=torch.arange(1,259,dtype=torch.int32,device="cuda")
    length=torch.tensor([8193],dtype=torch.int32,device="cuda")
    counts=native_page_counts(table,length,260,128)
    scores=zeros(260,32,128,dtype=torch.float16)
    flags=zeros(99,dtype=torch.int32 if args.words else torch.float32)
    ready=torch.empty_like(scores).view(32,260,128)
    stats=zeros(4,260,8,2)
    weights=zeros(32,260)
    out=zeros(32,33,128)
    kw=dict(enable_fp_fusion=False)
    def gen():
        if args.native_words:
            encode_groups[(5,)](counts,flags,**kw)
            return
        plan=active_words if args.words else active_groups
        plan[(33,)](counts,flags,**kw)
    def qk():
        qk_reuse_query_staged[(4,65)](q,k,scores,k.stride(0),4,True,True,True,num_stages=2,**kw)
    def sparse_qk():
        qk_live[(4,65)](q,k,scores,flags,k.stride(0),True,num_stages=2,**kw)
    def bridge():
        _pair_vector_bridge_kernel()[(17,)](scores,qs,ks,vs,counts,ready,stats,stats,
                       64,128**-.5,ks.stride(0),"group8_stats_packet",**kw)
    def merge():
        _normalize_shared_page_weights_kernel()[(4,)](stats,weights,**kw)
    def pv():
        pv_one_launch[(4,33)](ready,v,weights,out,v.stride(0),num_stages=1,**kw)
    def sparse_pv():
        pv_live[(4,33)](ready,v,weights,out,flags,v.stride(0),num_stages=1,**kw)
    def branch():
        pv_branch[(4,33)](ready,v,weights,out,flags,v.stride(0),num_stages=1,**kw)
    def base():
        qk()
        bridge()
        merge()
        pv()
    def live():
        sparse_qk()
        bridge()
        merge()
        sparse_pv()
    def repeat(f,m):
        for _ in range(m):
            f()
    fns=dict(gen=gen,qk=qk,sparse_qk=sparse_qk,bridge=bridge,merge=merge,pv=pv,sparse_pv=sparse_pv,
             base=base,live=live,branch=branch)
    if args.bridges:
        from sparse_bridge import live_bridge
        def compare_bridge(pre,tile):
            live_bridge[((1040+tile-1)//tile,)](scores,qs,ks,vs,counts,ready,stats,
                       tile,128**-.5,ks.stride(0),pre,**kw)
        def whole(pre,tile):
            sparse_qk()
            compare_bridge(pre,tile)
            merge()
            sparse_pv()
        def loop(pages):
            qk_pages[(4,(260+pages-1)//pages)](q,k,scores,flags,k.stride(0),pages,num_stages=2,**kw)
        def loop_whole(pages):
            loop(pages)
            compare_bridge(True,88)
            merge()
            sparse_pv()
        for pgs in (4,8):
            fns[f"loop_{pgs}"]=lambda pgs=pgs:loop(pgs)
            fns[f"joined_{pgs}"]=lambda pgs=pgs:loop_whole(pgs)
        for b in (True,False):
            for width in (16,32,64,88):
                tag="first" if b else "sparse"
                fns[f"bridge_{tag}{width}"]=lambda b=b,width=width:compare_bridge(b,width)
            fns[f"end_{tag}"]=lambda b=b:whole(b,64)

    if args.strides:
        assert args.bridges
        fns={k:fns[k] for k in ("gen","base","qk","bridge","merge","pv","sparse_pv","loop_4","loop_8","bridge_first88")}
        if args.words:
            fns={k:f for k,f in fns.items() if k not in ("loop_4","loop_8","sparse_pv")}
        def spread_qk(pages,step):
            n=4*((260+pages-1)//pages)
            assert __import__("math").gcd(n,step)==1
            qk_pages[(n,)](q,k,scores,flags,k.stride(0),pages,step,args.words,num_stages=2,**kw)
        def spread_pv(step):
            assert __import__("math").gcd(132,step)==1
            pv_live[(132,)](ready,v,weights,out,flags,v.stride(0),step,args.words,num_stages=1,**kw)
        def spread_bridge(tile):
            live_bridge[((1040+tile-1)//tile,)](scores,qs,ks,vs,counts,ready,stats,
                       tile,128**-.5,ks.stride(0),True,True,**kw)
        for g,steps in ((4,(1,97,69,77)),(8,(1,49,37,47))):
            for step in steps:
                fns[f"qk_{g}_{step}"]=lambda g=g,step=step:spread_qk(g,step)
        for step in (1,49,37,47):
            fns[f"pv_{step}"]=lambda step=step:spread_pv(step)
        for tile in (16,32,64,88):
            fns[f"mapped_{tile}"]=lambda tile=tile:spread_bridge(tile)
        def joint(g,step,tile,sv):
            spread_qk(g,step)
            if tile>0:
                spread_bridge(tile)
            else:
                compare_bridge(True,-tile)
            merge()
            spread_pv(sv)
        for options in ((4,97,88,49),(8,49,88,49),(4,69,16,37),(8,37,16,37),(4,77,-88,47),(8,47,-88,47)):
            fns["joint_"+"_".join(map(str,options))]=lambda opts=options:joint(*opts)
        if args.plans:
            fns={k:fn for k,fn in fns.items() if k in
                 ("gen","base","qk","merge","pv","bridge","mapped_64","mapped_88","pv_37","pv_49")}
            def scheduled(mode,step,tile,sv):
                if mode=="static1":
                    qk_static[(260,)](q,k,scores,flags,k.stride(0),step,num_stages=1,**kw)
                elif mode=="static2":
                    qk_static[(260,)](q,k,scores,flags,k.stride(0),step,num_stages=2,**kw)
                elif mode=="loop1":
                    qk_pages[(260,)](q,k,scores,flags,k.stride(0),4,step,args.words,num_stages=1,**kw)
                elif mode=="loop8":
                    qk_pages[(132,)](q,k,scores,flags,k.stride(0),8,step,args.words,num_stages=1,**kw)
                elif mode=="dense":
                    qk()
                else:
                    raise ValueError(mode)
                if tile>0:
                    spread_bridge(tile)
                    merge()
                    spread_pv(sv)
            for mode,steps in (("dense",(1,)),("static1",(69,97)),("static2",(69,97)),
                               ("loop1",(69,97)),("loop8",(37,49))):
                for step in steps:
                    if mode!="dense":
                        fns[f"qk_{mode}_{step}"]=lambda m=mode,s=step:scheduled(m,s,0,0)
                    for tile in (64,88):
                        sv=49 if args.words else 37
                        name=f"joint_{mode}_{step}_{tile}_{sv}"
                        fns[name]=lambda m=mode,s=step,t=tile,v=sv:scheduled(m,s,t,v)
    if args.rect:
        from decode_rect import variants
        fns=variants(args.rect,fns,locals())
    copies={k:24 if k not in ("base","live") else 12 for k in fns}
    graphs={}
    for key,fn in fns.items():
        print("PX_CAPTURE",key,flush=True)
        graphs[key]=capture(lambda:repeat(fn,copies[key]))
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             packed=bool(args.words),native_words=args.native_words,note="synthetic live occupancy with deduplication and arbitrary physical ids",cases={})
    for kind,num in [("contiguous",8193),("rotated",16385),("contiguous",24699),
                     ("contiguous",32895),("random",8319),("duplicates",32769),("one",1),("tail",128)]:
        key=kind+"_"+str(num)
        ids=torch.arange(1,259,dtype=torch.int32)
        if kind=="rotated":
            ids=(ids+131)%260
        if kind=="random":
            ids=torch.randperm(260,dtype=torch.int32,generator=rng)[:258]
        if kind=="duplicates":
            ids[0:255:3]=ids[1:255:3].clone()
            ids[-2]=259
        if kind=="tail":
            ids[0]=259
        table.copy_(ids)
        length.fill_(num)
        counts.copy_(native_page_counts(table,length,260,128))
        flags.fill_(-1 if args.words else float("nan"))
        graphs["gen"].replay()
        visits=counts.cpu()
        # Visit multiplicity, partial tail and group activity checked independently.
        cpu=torch.zeros(260,128)
        for j in range((num+127)//128):
            cpu[int(ids[j]),:min(num-j*128,128)]+=1.
        assert torch.equal(visits,cpu)
        a4=cpu[:,0].reshape(-1,4).sum(1)
        a8=torch.cat([a4,torch.zeros(1)]).reshape(-1,2).sum(1)
        want_flags=torch.cat([a4,torch.zeros(1),a8])
        if args.words:
            from decode_stride import pack_visits
            want_flags=torch.tensor(pack_visits(cpu[:,0].tolist()),dtype=torch.int32)
        got_flags=flags.cpu()
        if not torch.equal(got_flags,want_flags):
            bad=torch.where(got_flags!=want_flags)[0]
            print("PX_FLAGS_DIFF",key,[(int(i),float(got_flags[i]),float(want_flags[i])) for i in bad[:20]],flush=True)
            # Continue only as an isolated arithmetic check using verified CPU flags.
            # Record a failed device check. Exclude such timings from the final results.
            flags.copy_(want_flags.cuda())
        graphs["base"].replay()
        expected=[a.clone() for a in (scores,ready,stats,weights,out)]
        for a in (scores,ready,stats,weights,out):
            a.fill_(float("nan"))
        if args.strides:
            assert all(bool(torch.isfinite(e).all()) for e in expected)
            errors={}
            for name,g in graphs.items():
                if not name.startswith(("qk_","pv_","mapped_","joint_","loop_")):
                    continue
                graphs["base"].replay()
                check=()
                if name.startswith(("qk_","loop_")):
                    check=(0,)
                elif name.startswith("pv_"):
                    check=(4,)
                elif name.startswith("mapped_"):
                    check=(1,2)
                else:
                    check=(0,1,2,3,4)
                buffers=(scores,ready,stats,weights,out)
                for j in check:
                    buffers[j].fill_(float("nan"))
                g.replay()
                for j in check:
                    if j==0:
                        a,b=[t.cpu()[cpu[:,0]>0] for t in (scores,expected[0])]
                    else:
                        a,b=buffers[j],expected[j]
                    if not torch.equal(a,b):
                        errors.setdefault(name,{})[j]=int((a!=b).sum())
            graphs["base"].replay()
            nf=int((got_flags!=want_flags).sum())
            eligible={name:g for name,g in graphs.items() if name not in errors}
            times=timing(eligible,copies) if nf==0 else {}
            print("PX_DIFF",key,errors,flush=True)
            print("PX_US",key,{k:round(v["us"],1) for k,v in times.items()},flush=True)
            doc["cases"][key]=dict(pages=int((cpu[:,0]>0).sum()),live4=int((a4>0).sum()),live8=int((a8>0).sum()),
                              loop_diffs=errors,flag_errors=nf,timing=times)
            args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
            continue
        for method in ("base","branch","sparse_pv","live"):
            if method=="base":
                graphs["base"].replay()
            else:
                out.fill_(float("nan"))
                graphs[method].replay()
            test=out.cpu()
            want=expected[-1].cpu()
            bad=(test!=want).sum((0,2))
            loc=torch.where(bad>0)[0].tolist()
            err=float((test-want).norm()/want.norm().clamp_min(1.e-20))
            print("PX_BRANCH",key,method,int(bad.sum()),err,loc[:4],int(test.isnan().sum()),flush=True)
            if method=="base":
                assert int(bad.sum())==0
        for a in (scores,ready,stats,weights,out):
            a.fill_(float("nan"))
        graphs["live"].replay()
        changed=[]
        for i,(reference,t) in enumerate(zip(expected,(scores,ready,stats,weights,out))):
            assert bool(torch.isfinite(reference).all())
            if i==0:
                reference=reference.clone()
                reference.view(65,-1)[(a4==0).cuda()]=0
            changed.append(int((reference!=t).sum()))
        print("PX_MATCH",key,changed,flush=True)
        assert torch.equal(flags.cpu(),want_flags)
        loop_diffs={}
        if args.bridges:
            for width in (4,8):
                for z in (scores,ready,stats,weights,out):
                    z.fill_(float("nan"))
                graphs[f"joined_{width}"].replay()
                used=(cpu[:,0]>0)
                sq=scores.cpu()
                gold=expected[0].cpu()
                pages=(sq[used]!=gold[used]).sum((1,2))
                err=[int(pages.sum())]+[int((t!=reference).sum()) for t,reference in
                    zip((ready,stats,weights,out),expected[1:])]
                loop_diffs[width]=err
                print("PX_LOOP",key,width,err,flush=True)
            # Compare the bridge independently on the same known dense scores.
            graphs["base"].replay()
            for name,g in graphs.items():
                if name.startswith("bridge_"):
                    ready.fill_(float("nan"))
                    stats.fill_(float("nan"))
                    g.replay()
                    assert torch.equal(ready,expected[1]) and torch.equal(stats,expected[2]),(key,name)
                if name.startswith("end_") and not any(changed):
                    out.fill_(float("nan"))
                    g.replay()
                    assert torch.equal(out,expected[-1]),(key,name)
        times=timing(graphs,copies) if torch.equal(got_flags,want_flags) else {}
        print("PX_US",key,{k:round(v["us"],1) for k,v in times.items()},flush=True)
        doc["cases"][key]=dict(pages=int((cpu[:,0]>0).sum()),live4=int((a4>0).sum()),live8=int((a8>0).sum()),
                               loop_diffs=loop_diffs,flag_errors=int((got_flags!=want_flags).sum()),differences=changed,timing=times)
        args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bridges",action="store_true")
    p.add_argument("--strides",action="store_true")
    p.add_argument("--words",action="store_true")
    p.add_argument("--plans",action="store_true")
    p.add_argument("--native-words",action="store_true")
    p.add_argument("--rect",default="",choices=("io",))
    args=p.parse_args()
    assert not args.native_words or args.words
    assert not args.plans or args.strides
    assert (not args.words) or args.strides
    assert not args.output.exists()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
