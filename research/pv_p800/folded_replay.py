"""Direct K calibration, Q folding and stationary K coefficients on real 32K histories.

This is an alternative cache contract in a replay, never an assertion that
a live vLLM invocation used it. PV policy, V data, layouts and dtype are locked.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os


def emit(path):
    cfg=(path/"p800_pv_config.hpp").read_text()
    assert all(f"#define {k}\n" in cfg for k in ("PV_LOCAL 0","PV_POLICY 29","PV_EW_OP 0"))
    src=(path/"p800_history_640_depth3.xpu").read_text()
    def edit(x,y):
        nonlocal src
        assert src.count(x)==2
        src=src.replace(x,y)
    edit("dma_rect(load_engine,compact_scale_base+slot*compact_scale_bytes,",
         "if (tile==0) dma_rect(load_engine,compact_scale_base,")
    edit("expand_compact_k_scale(slot,key_length(tile,history_end,tail_live));",
         "if (tile==0) expand_compact_k_scale(0,keys);")
    edit("const int ks=k_scale_base+(PV_LOCAL && PV_DUAL_COST<4 ? 0 : (step/query_parts)%slots)*k_scale_bytes;",
         "const int ks=k_scale_base;")
    (path/"stationary.xpu").write_text(src)


def fold(folder,domain,layer,scales):
    import torch
    from direct_static import quant
    raw=folder/("original-"+domain)
    blocks=[torch.load(raw/f"chunk-{j*48+layer}.pt",map_location='cpu',weights_only=True)
            for j in range(4)]
    assert all(b['index']==i*48+layer for i,b in enumerate(blocks))
    k=torch.cat([b['k'] for b in blocks],0).transpose(0,1).contiguous().float()
    q=blocks[-1]['q'].transpose(0,1).contiguous().view(4,-1,128).float()
    assert k.shape==(4,32768,128) and q.shape==(4,65536,128)
    scale=scales[layer,:,None,:]
    q,step=quant(q*scale/(128**.5))
    step=step.view(32,8192)
    assert step.isfinite().all() and step.min()>0
    code=(k/scale).round().clamp(-127,127).to(torch.int8)
    return dict(k=code,q=q.view(32,8192,128).to(torch.int8),qs=step,ks=torch.ones(4,32768))


def replay(frame,layer,operators,reference=None):
    import torch
    from probe_history import full, SYMBOL, NATIVE, cal, measure, _mixed_launch
    from compact_live import _select_repairs_vectorized
    from pv_features import direct_heads,recent_layer,budget_matrix,POLICY
    from pv_repair import grouped
    from bank_replay import delta
    q,k,v,qs,ks=(frame[name].contiguous().cuda() for name in ('q','k','v','qs','ks'))
    assert q.dtype==k.dtype==torch.int8 and POLICY==29
    if 'stationary' in operators:
        assert torch.equal(ks.cpu(),torch.ones_like(frame['ks']))
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    cal.HEAD_ROWS=direct_heads(layer)
    original=full._native_kernel
    hook={'op':'pinned'}
    def select(symbol,device):
        if symbol!=NATIVE:
            return original(symbol,device)
        def call(*args,clusters,cores):
            assert args[12]==0
            hook['ctrl']=args[-1]
            hook['raw']=args[6],args[7],args[9]
            operators[hook['op']](*args,clusters=clusters,cores=cores)
        return _mixed_launch(call,device,32768,224)
    full._native_kernel=select
    try:
        work=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,layer=layer,
            certified_v_gain=True,refine_peak=recent_layer(layer,32768))
    finally:
        full._native_kernel=original
    ready,core,guard,_,finish=work.stages
    args=ready(prepare=True)
    core(args)
    ctrl=hook['ctrl'][8:]
    assert ctrl.cpu().tolist()==list(budget_matrix(29)[layer])
    budgets={'fp':torch.zeros_like(ctrl),'pv':ctrl.clone()}
    runs,results={},{}
    def launch(op,policy):
        hook['op']=op
        ctrl.copy_(budgets[policy])
        core(args)
    def process(op,policy,ref=None):
        for t in hook['raw']:
            t.view(torch.int32).fill_(0x7fc13579)
        flags.fill_(-1)
        y.view(torch.int16).fill_(0x7f85)
        launch(op,policy)
        guard(args)
        finish(args)
        f=flags.cpu()
        assert (f>=0).all()
        plan=_select_repairs_vectorized(f)
        writer=grouped(q,k,v,qs,ks,plan,y,bucketed=True) if plan else None
        if writer:
            writer()
        out=y.cpu()
        raw=tuple(t.cpu().contiguous().view(torch.int32) for t in hook['raw'])
        assert torch.isfinite(out).all() and all(not (t==0x7fc13579).any() for t in raw)
        snap=(out,f,*raw)
        if ref is not None:
            assert all(torch.equal(t,v) for t,v in zip(snap,ref))
        return snap,writer,sum(len(t) for _,t in plan)
    def with_guard(op,policy,writer):
        launch(op,policy)
        guard(args)
        finish(args)
        if writer:
            writer()
    archive={}
    for op in operators:
        for policy in budgets:
            name=op+'_'+policy
            snap,w,repairs=process(op,policy,archive.get(policy))
            if op=='pinned':
                archive[policy]=snap
            if name=='pinned_fp' and reference is None:
                reference=snap[0]
            results[name]=dict(repairs=repairs,vs_dynamic=delta(snap[0],reference),
                               vs_fp=delta(snap[0],archive['fp'][0]))
            runs[name+'_core']=lambda o=op,p=policy:launch(o,p)
            runs[name+'_repaired']=lambda o=op,p=policy,u=w:with_guard(o,p,u)
    keys=list(runs)
    j=layer%len(keys)
    timing=measure({k:runs[k] for k in keys[j:]+keys[:j]})
    for op in reversed(operators):
        for policy in budgets:
            process(op,policy,archive[policy])
    return dict(timing=timing,errors=results,exact=True),reference


def main(args):
    import torch
    from algorithm import KEY,table
    from probe_history import setup,full,SdnnKernel,STEM
    assert os.environ['XPU_ENABLE_PROFILER_TRACING']=='0'
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    tables=table("keyScale1/dev_k.json",KEY,"ranks","scale")
    paths={'pinned':Path('long_variant')/(STEM+'.xpubin'),'stationary':Path('stationary.xpubin')}
    ops={k:SdnnKernel(STEM,x) for k,x in paths.items()}
    assert len({o.function.value for o in ops.values()})==2
    data=dict(board=sha256(os.environ['P800_EXPECTED_UUID'].encode()).hexdigest()[:12],
              table=KEY,binaries={k:sha256(o.blob).hexdigest() for k,o in ops.items()},
              domain=args.domain,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in args.layers:
            index=144+layer
            f=args.input/('calibrate-'+args.domain)/f'tail-layer-{index}.pt'
            frame=torch.load(f,map_location='cpu',weights_only=True)
            assert frame['layer']==layer
            folded={**frame,**fold(args.input,args.domain,layer,tables)}
            a,ref=replay(frame,layer,{'pinned':ops['pinned']})
            b,_=replay(folded,layer,ops,ref)
            data['rows'][layer]=dict(original=a,folded=b)
            print('FOLD',layer,*[round(x['timing'][s+'_pv_repaired']['ms'],4)
                    for x,s in ((a,'pinned'),(b,'pinned'),(b,'stationary'))],flush=True)
            args.out.write_text(json.dumps(data,allow_nan=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument('--generate',type=Path)
    p.add_argument('--input',type=Path,default=Path('.'))
    p.add_argument('--layers',type=int,nargs='+',default=list(range(48)))
    p.add_argument('--domain',default="memo")
    p.add_argument('--out',type=Path,default=Path('folded.json'))
    args=p.parse_args()
    if args.generate:
        emit(args.generate)
    else:
        main(args)
