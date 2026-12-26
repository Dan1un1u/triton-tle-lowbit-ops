"""Count the rows behind 128-row guards on disjoint calibration traces.

Constant offsets are hypothesis tests. This deliberately does NOT accept a
relaxed threshold, or turn masked timing into a model number.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import torch
from probe_history import setup, full, SYMBOL, NATIVE, STEM, cal, SdnnKernel, _mixed_launch
from pv_features import direct_heads, recent_layer, POLICY


def rows_bad(mass,peak,low,inv,flag):
    m=mass.reshape(512,512)
    assert peak.shape==(512,)
    outside=~((peak>=0)&(peak<64000))
    high=outside[:,None] & (m>=64000)
    under=~(m>=low)
    invalid=~((m>0)&(m<1.e20))
    def restore(x):
        return x.flatten()[inv.flatten()].view(16,4,8,8,64).transpose(2,3).reshape(16,32,4,128)
    plan=restore(under|high|invalid)
    packed=plan.any(3)
    real=(flag[:,:,None] & (16<<torch.arange(4)))!=0
    assert torch.equal(packed,real),(packed.sum(),real.sum(),int((packed!=real).sum()))
    return dict(high=int(high.sum()),low=int(under.sum()),invalid=int(invalid.sum()),
                nonfinite=int((~m.isfinite()).sum()),unique=int(plan.sum()),
                small=int(plan.reshape(-1,32).any(1).sum()),
                half=int(plan.reshape(-1,64).any(1).sum()),
                high128=int(restore(high).any(3).sum()),low128=int(restore(under).any(3).sum()),
                n=int(real.sum()),heads=real.sum((0,2)).tolist()),packed


def probe(file,index,op):
    state=torch.load(file,map_location='cpu',weights_only=True)
    q,k,v,qs,ks=(state[key].cuda() for key in ('q','k','v','qs','ks'))
    ctx=k.shape[1]
    assert ctx==(1+index//48)*8192 and ctx>=24576 and POLICY==29
    y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    layer=index%48
    cal.HEAD_ROWS=direct_heads(layer)
    original=full._native_kernel
    hook={}
    def select(symbol,device):
        if symbol!=NATIVE:
            return original(symbol,device)
        def call(*args,clusters,cores):
            assert args[12]==0
            hook['mass'],hook['peak']=args[7],args[9]
            op(*args,clusters=clusters,cores=cores)
        return _mixed_launch(call,device,ctx,224)
    full._native_kernel=select
    try:
        job=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,layer=layer,
                               certified_v_gain=True,refine_peak=recent_layer(layer,ctx))
    finally:
        full._native_kernel=original
    ready,core,guard,_,_=job.stages
    operands=ready(prepare=True)
    low=.05*2**(-job.p_shift)
    anchor=operands[2].clone()
    assert torch.isfinite(anchor).all()
    inv=operands[3].cpu().long()
    data={}
    for z in (0,-4,-2,2,4,6,8,0):
        operands[2].copy_(anchor+z*math.log(2.))
        flags.fill_(-1)
        core(operands)
        guard(operands)
        flag=flags.cpu()
        assert (flag>=0).all()
        r,windows=rows_bad(hook['mass'].cpu(),hook['peak'].cpu().view(-1),low,inv,flag)
        if not data:
            baseline=windows
        r['added']=int((windows&~baseline).sum())
        r['removed']=int((~windows&baseline).sum())
        if z==0 and data:
            assert r==data[0]
        data[z]=r
    print("SHIFT",index,data[0]['unique'],data[0]['n'],data[0]['high128'],data[0]['low128'],
          min((r['n'],s) for s,r in data.items()),flush=True)
    return data


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=int,default=144)
    p.add_argument('--ids',type=int,nargs='+')
    args=p.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    op=SdnnKernel(STEM,Path('long_variant')/(STEM+'.xpubin'))
    output=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=sha256(op.blob).hexdigest(),policy=POLICY,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (args.ids or range(args.start,192)):
            output['rows'][i]=probe(args.input/f'tail-layer-{i}.pt',i,op)
            args.out.write_text(json.dumps(output,allow_nan=False))
