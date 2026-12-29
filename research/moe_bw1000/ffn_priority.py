"""M119. Change the issue schedule only, preserving both K64 matrix layouts.

Compare early vs delayed barriers, extra staging and K packing for the two
different reduction depths. The selected logical inputs are checked after
their producer. The small layouts are prepared outside every arm.
"""
import copy
import torch
from ffn_compare import probes
from ffn_width import _wide
from ffn_quarter_dw import _store4
from ffn_dw_live import pack_checked
from ffn_pitch_live import prepare


def study(paths,r,args,load,oracle,check):
    options={"default":{},"ds6":{"sched_latency":"mmac5-ds6"},
             "ds10":{"sched_latency":"mmac5-ds10"},
             "k2":{"kpack":2},"lds3":{"num_stages":3}}

    def case(what,d,pkt,c,s,record,name):
        opts=dict(num_warps=8,num_stages=2,enable_fp_fusion=False)
        opts.update(options[name])
        if what=="gate":
            y=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
            obj=_wide[(639*6,)](d["padded"],d["w"],d["xs"],d["ws"],d["order"],
                 pkt[2],y,True,False,64,True,0,**opts)
        else:
            y=c.new_empty((65536,2048),dtype=torch.bfloat16)
            obj=_store4[(639*8,)](c,d["packed"],s,d["dws"],pkt[2],y,16,64,**opts)
        if record is not None:
            record[what]=obj
        return y

    def inputs(path):
        d=load(path)
        d["padded"]=prepare(d,"pitch99",{})["x"]
        d["packed"]=pack_checked(d["dw"],60)
        assert torch.equal(d["padded"],d["x"])
        return d

    for what in ("gate","down"):
        series={name:(lambda d,m,c,s,h,k=name:case(what,d,m,c,s,h,k)) for name in options}
        row=copy.deepcopy(r)
        row.update(options=options,base_case="default" if what=="gate" else "ds10",
                   panel=[16,64],stride=2112)
        probes(paths,row,args,inputs,oracle,check,series,what=="gate","priority-"+what)
