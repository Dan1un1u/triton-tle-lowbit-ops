"""Measure all fixed-ABI K640 windows in one graph per real layer input.

No new XPU binaries. The only graph input varied is the last 4 entries
of the existing 12-float table. The table write and *all* selection work
are before the start event. Each graph runs both waves, including their
real overlap, synchronization and output writes. Do not use these times
as end-to-end measurements.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import time

STEM="p800_history_640_depth3"
BINARY="0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"


def digest(x):
    return sha256(x).hexdigest()


def schedule(index,count,rounds):
    # A complete shuffled pass plus floating controls on either side
    # of each group of at most 16 trials. A zero in the bank is unique.
    assert repeats_ok(rounds) and 96<=index<=191 and count>0
    rng=random.Random(index*701+977)
    for j in range(rounds):
        order=list(range(1,count))
        rng.shuffle(order)
        yield j,-1
        for p,k in enumerate(order,1):
            yield j,k
            if p%16==0:
                yield j,-1
        if len(order)%16 or not order:
            yield j,-1


def repeats_ok(n):
    return n==9 or n==5


def check_words(index,rows):
    assert 96<=index<=191
    assert rows[0]==[0]*4 and all(len(x)==4 for x in rows)
    assert len(set(tuple(x) for x in rows))==len(rows)
    for row in rows:
        for word in row:
            assert type(word) is int and 0<=word<4096
            start=1+(word>>6)
            width=word&63
            assert (word==0 or width in (2,3,4,6,8,10,12,16,20,24,28,32))
            assert start in (1,3,5,9,13,17,21,25,29,33)
            assert start+width<=(25 if index<144 else 38)


def control_words(words,original,idx):
    shift=12 if idx>=144 else 0
    mask=4095<<shift
    assert all(type(x) is int and 0<=x<2**24 for x in original)
    check_words(idx,words)
    return [[(old&~mask)|(x<<shift) for x,old in zip(row,original)] for row in words]


def reference_sequence(index):
    # K640 changes the inner matrix tile, not the K512 assignment function
    # used by the production k512_sram_down_wide_history dispatch.
    ctx=8192*(1+index//48)
    assert ctx in (24576,32768)
    def priority(t):
        return (ctx-8192+(t//32)*512+(t%8)*64)//512+1
    keys=sorted(range(256),key=lambda p:(priority(2*p),p//16,p%4))
    paired=set(keys[:224])
    tasks=[(~p,1.48*priority(2*p),p) for p in paired]
    tasks.extend((t,priority(t),t//2) for t in range(512) if t//2 not in paired)
    return [x for x,w,p in sorted(tasks,key=lambda e:(e[1],e[2]),reverse=True)]


def consumer_counts(order):
    records=[Counter() for _ in range(4)]
    visited=[]
    for t in order:
        first=(~t)*2 if t<0 else t
        tasks=(first,first+1) if t<0 else (t,)
        visited.extend(tasks)
        assert len(set((u//8)%4 for u in tasks))==1
        records[first//8%4][len(tasks)]+=1
    assert sorted(visited)==list(range(512))
    assert all(c=={2:56,1:16} for c in records),records
    return [list((r[1],r[2])) for r in records]


class Bank:
    def __init__(self,idx,ops,kernel,rounds):
        self.idx=idx
        self.words=ops
        check_words(idx,ops)
        self.kernel=kernel
        self.rounds=rounds
        self.collecting=False
        self.rows={}

    def __call__(self,*args,clusters,cores):
        if self.collecting:
            self.calls.append((int(args[14]),int(clusters),int(cores)))
            assert args[12]==0 and args[13]==288
            assert args[18]==8192*(1+self.idx//48)
            self.order=args[11]
            self.out=(args[6],args[7],args[9])
            self.table=args[-1]
        self.kernel(*args,clusters=clusters,cores=cores)

    def snapshot(self):
        return [digest(x.detach().cpu().contiguous().view(self.torch.uint8).numpy().tobytes()) for x in self.out]

    def measure(self,calls):
        import torch
        import pv_features as cfg
        self.torch=torch
        assert set(calls)=={"zero","127"}
        self.calls=[]
        self.collecting=True
        calls["127"]()
        self.collecting=False
        assert self.calls==[(0,192,8),(192,96,8)],self.calls
        self.rows["waves"]=self.calls
        seq=self.order.cpu().tolist()
        assert seq==reference_sequence(self.idx)
        self.rows["sequence_hash"]=digest(json.dumps(seq).encode())
        self.rows["consumers"]=consumer_counts(seq)
        original=self.table.clone()
        real=list(cfg.layer_budget(self.idx%48))
        assert original.dtype==torch.float32 and tuple(original.shape)==(12,)
        assert original[8:].cpu().tolist()==real
        buf=torch.tensor(control_words(self.words,real,self.idx),device=original.device,dtype=original.dtype)
        sel=self.table[8:]
        standard=self.snapshot()
        calls["zero"]()
        zero=self.snapshot()
        calls["127"]()
        assert self.snapshot()==standard
        # Cross-check one nontrivial choice in a graph against a direct launch.
        widest=max(range(len(self.words)),key=lambda k:sum(w&63 for w in self.words[k]))
        sel.copy_(buf[widest])
        calls["127"]()
        exposed=self.snapshot()
        self.table.copy_(original)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            calls["127"]()
        for k,mark in ((-1,standard),(0,zero),(widest,exposed),(-1,standard)):
            if k<0:
                self.table.copy_(original)
            else:
                sel.copy_(buf[k])
            graph.replay()
            assert self.snapshot()==mark,(self.idx,k)
        self.rows["probes"]=[widest,exposed!=zero,standard==zero]
        ticks=[]
        last=-1
        begin=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        for rep,k in schedule(self.idx,len(self.words),self.rounds):
            if k==-1 and len(ticks)>4000 and rep!=last:
                print("BANK_PASS",self.idx,rep,"of",self.rounds,flush=True)
            last=rep
            sel.copy_(buf[max(k,0)])
            begin.record()
            graph.replay()
            end.record()
            end.synchronize()
            ns=round(begin.elapsed_time(end)*1.e6)
            assert 0<ns<100_000_000
            ticks.append(ns)
        self.table.copy_(original)
        graph.replay()
        assert self.snapshot()==standard
        # The surrounding measure_layer checks finite scratch, sentinels,
        # raw masses, peak, guard, full BF16 results before and after this sweep.
        return ticks


def execute(opt):
    import torch
    import saturate_bench as s
    from saturate_bench import setup, full, measure_layer, SdnnKernel, cfg
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernel=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    assert digest(kernel.blob)==BINARY
    assert cfg.POLICY==29 and cfg.P_TARGET==127. and cfg.COUNT==0
    payload=opt.plans.read_bytes()
    plans=json.loads(payload)
    assert plans["binary"]==BINARY and len(plans["bank"])==96
    assert not opt.out.exists() and not opt.out.is_symlink()
    opt.out.mkdir()
    begin=time.monotonic()
    board=digest(os.environ["P800_EXPECTED_UUID"].encode())[:12]
    assert len(opt.ids)==len(set(opt.ids))
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in opt.ids:
            slot=idx-96
            frame=opt.states/f"tail-layer-{idx}.pt"
            assert digest(frame.read_bytes())==plans["sources"][slot]
            selected=plans["bank"][slot]
            if opt.smoke:
                take=sorted({0,len(selected)//2,len(selected)-1,
                             selected.index(plans["active"][slot]) if plans["active"][slot] in selected else 0})
                selected=[selected[k] for k in take]
            bank=Bank(idx,selected,kernel,opt.rounds)
            default=s.measure
            s.measure=bank.measure
            try:
                row=measure_layer(idx,opt.states,{"127":bank},safe_capture=True)
            finally:
                s.measure=default
            assert all(z["invalid"]==[0,0,0] for z in (row["zero"],row["arms"]["127"]))
            assert row["arms"]["127"]["vs_capture"]==0
            doc=dict(index=idx,board=board,plans=digest(payload),binary=BINARY,rounds=opt.rounds,
                     smoke=opt.smoke,graph=bank.rows,record=row)
            (opt.out/f"slot-{idx}.json").write_bytes((json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode())
            print("BANK_DONE",idx,len(selected),len(row["timing"]),round(time.monotonic()-begin,1),flush=True)
    print("BANK_COMPLETE",len(opt.ids),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--plans",type=Path,default=Path("region_inputs.json"))
    p.add_argument("--states",type=Path,default=Path("/states"))
    p.add_argument("--ids",type=int,nargs="+",default=list(range(96,192)))
    p.add_argument("--rounds",type=int,choices=(5,9),default=9)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    assert __debug__ and all(96<=t<=191 for t in args.ids)
    execute(args)
