"""Host-visible guard routing with and without overlap of the final output transform.

Real layer states, one stream, one 2 KiB risk vector. Times include host plan
construction and a common completion event. The producer graph and the output
graph are identical across arms. The protected recomputation is not invoked.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from boundary import configure,capture
from probe_history import full,cal,STEM,SYMBOL,_select_repairs_vectorized
from pv_features import recent_layer,direct_heads

MODES=("late","late_event","early","early_event")


def study(source, index, loops, include_matrix):
    x=torch.load(source,weights_only=True,map_location="cpu")
    ctx=8192*(1+index//48)
    q,k,v,qs,ks=(x[i].cuda().contiguous() for i in ("q","k","v","qs","ks"))
    assert k.shape[1]==ctx and q.dtype==k.dtype==torch.int8
    q=q.transpose(0,1).contiguous().transpose(0,1)
    cal.HEAD_ROWS=direct_heads(index%48)
    out=torch.full((8192,32,128),float("nan"),dtype=torch.bfloat16,device=q.device)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    sym="p800_compact_writeback_bank_anchor" if index<96 else SYMBOL
    work=full.build_compact(q,k,v,qs,ks,out,flags,sym,certified_v_gain=True,
                            layer=index%48,refine_peak=recent_layer(index%48,ctx))
    ready,mac,ranges,_,finish=work.stages
    args=ready(prepare=True)
    mac(args)
    ranges(args)
    finish(args)
    output=out.cpu().view(torch.int16)
    risk=flags.cpu()
    assert flags.numel()*flags.element_size()==2048
    selected=_select_repairs_vectorized(risk)

    def compute():
        if include_matrix:
            mac(args)
        ranges(args)

    producer=capture(compute)
    tail=capture(lambda:finish(args))
    pinned=torch.empty_like(risk,device="cpu",pin_memory=True)
    assert pinned.is_pinned()
    transfer=torch.cuda.Event(enable_timing=False)
    done=torch.cuda.Event(enable_timing=False)

    def once(mode):
        event=mode.endswith("_event")
        late=mode.startswith("late")
        t0=perf_counter_ns()
        producer.replay()
        if late:
            tail.replay()
        if event:
            pinned.copy_(flags,non_blocking=True)
            transfer.record()
        else:
            host=flags.cpu()
        if not late:
            tail.replay()
        done.record()
        if event:
            transfer.synchronize()
            host=pinned
        t1=perf_counter_ns()
        ids=_select_repairs_vectorized(host)
        t2=perf_counter_ns()
        done.synchronize()
        t3=perf_counter_ns()
        assert ids==selected and torch.equal(risk,host) and torch.equal(risk,flags.cpu())
        return [(t1-t0)/1000.,(t2-t1)/1000.,(t3-t2)/1000.,(t3-t0)/1000.]

    def check():
        for name in MODES:
            flags.fill_(-1)
            out.view(torch.int16).fill_(0x7f85)
            pinned.fill_(-2)
            torch.cuda.synchronize()
            once(name)
            assert torch.equal(output,out.cpu().view(torch.int16))
            assert not (output==0x7f85).any()
    check()
    samples={name:[] for name in MODES}
    for j in range(loops):
        for offset in (0,1,3,2):
            name=MODES[(offset+j+index)%4]
            samples[name].append(once(name))
    check()
    print("GUARD",index,*(round(median(r[-1] for r in q),2) for q in samples.values()),flush=True)
    return dict(source=sha256(source.read_bytes()).hexdigest(),tiles=sum(len(t) for _,t in selected),
                checks=True,samples_us=samples)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--slots",type=int,nargs="+",default=[0,14,47,48,62,95,96,110,143,144,158,191])
    a.add_argument("--loops",type=int,default=20)
    a.add_argument("--matrix",action="store_true")
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    assert not args.out.exists() and args.loops>0 and not args.loops%4
    torch.set_num_threads(6)
    worker=configure()
    b=Path("long_variant")/(STEM+".xpubin")
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
        binary=sha256(b.read_bytes()).hexdigest(),matrix=args.matrix,loops=args.loops,
        columns=["until_flags","cpu_selection","final_wait","wall"],data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.slots:
            src=Path("/states")/f"tail-layer-{i}.pt"
            result["data"][i]=study(src,i,args.loops,args.matrix)
            args.out.write_text(json.dumps(result,allow_nan=False))
