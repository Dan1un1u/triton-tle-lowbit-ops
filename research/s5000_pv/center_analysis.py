"""Recompute FP8 ablations. Frozen outputs advance every diagnostic layer."""
import argparse
import hashlib
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from audit import read
from layer_audit import summary, select_indices
from one_compare import compare
from stats import DRAWS, SEED, interval, STRATA, validate
from verify_stage import check_graph_samples

HERE=Path(__file__).parent
METHODS=["mean","zero","half","pow2","phase","fixed"]
MASK=[0,4,14,22,23,24,25,45]


def check_range(folder):
    report=json.loads((folder/'hr29.json').read_bytes())
    name=report['proof']['variant']
    assert name.startswith('e4-') and report['stress']>=10
    assert len(report['cases'])==6
    for item in report['cases']:
        check_graph_samples(item,31)
        assert list(item['details'])==['1','2','4','8','16','32']
    record=report['cases'][0]
    assert record['layer']==23 and record['context']==32768
    ref=json.loads((folder/'hr29.tensors'/(name+'.32heads.json')).read_bytes())
    assert ref['v_factor']==16 and ref['elements']==33554432
    assert ref['context']==32768 and ref['layer']==23 and ref['name']==name
    assert ref['output_sha256']==record['details']['16']['sha256']
    assert 0<=ref['pytorch_l2']<.01
    for kind,proof in [('pv',report['proof']),('fp',report['guard'])]:
        if (folder/'kernels').is_dir():
            for group,manifest in zip((proof['variant'],'epi14-g1x0' if kind=='pv' else 'fp14-g0x0'),proof['builds']):
                lib=folder/'kernels'/group/'candidate.so'
                assert hashlib.sha256(lib.read_bytes()).hexdigest()==manifest['candidate.so']
    return dict(elements=ref['elements'],pytorch_l2=ref['pytorch_l2'],layer=ref['layer'],
                digest=ref['output_sha256'])


def diagnose(path):
    h,rows=read(path)
    base=MASK[:-1]
    targets=[i for i in range(48) if i not in h['protected']]
    assert h['center_study'] and h['common_layers'] and h['layer_audit']
    sweep=h.get("range_study",False)
    methods=["mean","x4","x8","x16","x32","x64"] if sweep else METHODS
    if sweep:
        assert targets==MASK
    else:
        assert targets==base or h["protected"]==base
    assert h['indices']==[r['index'] for r in rows] and len(set(h['indices']))==48
    ids=(HERE/'request_ids.txt').read_text().splitlines()
    assert all(ids[r['index']]==r['input_hash'] for r in rows)
    assert Counter(r['domain'] for r in rows)=={'hotpot':24,'squad':12,'lookup':12}
    output={'indices':h['indices'],'gpu':h['gpu'],'targets':targets}
    if h['protected']==base:
        shared,_=compare(path)
        assert shared['repeated']['fp8']['different']==0
        output['repeated']=shared['repeated']
    points={method:[] for method in methods}
    for r in rows:
        p=r['worker']['pv']
        assert p['v_methods']==methods and set(p['v_err2'])=={'16384','24576','32768'}
        for ctx,mat in p['v_err2'].items():
            assert len(mat)==len(targets) and p['used'][ctx]==targets
            for layer,z in zip(p['used'][ctx],mat):
                norm,_,e,_,_,_,d,nf=p['observations'][ctx][layer]
                assert z[:2]==[e,d] and norm>0 and nf>0 and len(z)==12
                assert p['observations'][ctx][layer][5]==0
                for method,err,delta in zip(methods,z[::2],z[1::2]):
                    assert 0<=err<math.inf and 0<=delta<math.inf
                    points[method].append(dict(index=r['index'],domain=r['domain'],layer=layer,context=int(ctx),
                                               norm=norm,err=err,l2=math.sqrt(err/norm),delta=delta,nf=nf))
    for policy in (['range8'] if sweep else ['sensitive7'] if targets==base else ['all41','active40']):
        res=output[policy]={}
        for name,all_pts in points.items():
            pts=[p for p in all_pts if policy!='active40' or p['layer']!=45]
            assert len(pts)==48*3*(40 if policy=='active40' else len(targets))
            alt=[dict(p,err=p['delta'],norm=p['nf'],l2=math.sqrt(p['delta']/p['nf'])) for p in pts]
            by_layer={i:summary([p for p in pts if p['layer']==i])['global_l2'] for i in sorted({p['layer'] for p in pts})}
            by_input=[summary([p for p in pts if p['index']==i])['global_l2'] for i in h['indices']]
            res[name]=dict(vs_frozen=summary(pts),vs_matched=summary(alt),by_layer=by_layer,by_input=by_input,
                           hits_by_layer=dict(Counter(p['layer'] for p in pts if p['l2']>=.01)))
        for key,x in res.items():
            if sweep:
                x["peaks"]={i:max(t['l2'] for t in points[key] if t['layer']==i) for i in targets}
                continue
            x["beats_zero_inputs"]=sum(a<b for a,b in zip(x['by_input'],res['zero']['by_input']))
            x["beats_zero_layers"]=sum(v<res['zero']['by_layer'][k] for k,v in x['by_layer'].items())
    return output


def pair23(folder):
    verified=check_range(folder)
    reports=json.loads((folder/'hr29.json').read_bytes())
    rows=[]
    for slot,filename in enumerate(('centerpair29','centerpair29-guarded')):
        h,data=read(folder/(filename+'.jsonl.gz'))
        assert h['range_pair'] and h['guard_pair'] and h['guard_slot']==slot
        assert h['first']==0 and h['count']==len(data)==64 and h['warmup']==3
        assert h['protected']==(MASK if slot else [i for i in MASK if i!=23])
        assert h['dispatch']['pv']['builds']==reports['proof']['builds']
        assert h['dispatch']['pv']['guard']['builds']==reports['guard']['builds']
        if slot:
            assert h['gpu']==board and h['options']==options
        board,options=h['gpu'],h['options']
        ids=(HERE/'request_ids.txt').read_text().splitlines()
        for i,row in enumerate(data):
            assert row['input_hash']==ids[i] and row['index']==i and row['mode']=='candidate'
            assert row['pair_position']==slot^(i%2)
            pv=row['worker']['pv']
            assert pv['v_range16']==({} if slot else {str(k):[23] for k in (16384,24576,32768)})
            assert pv['calibrations']==41-slot
        rows.append(data)
    alt,base=rows
    assert [r["domain"] for r in base]==[r["domain"] for r in alt]
    groups=[np.array([i for i,r in enumerate(base) if r["domain"]==d]) for d in STRATA]
    assert list(map(len,groups))==list(STRATA.values())
    rng=np.random.default_rng(SEED)
    boot=np.hstack([rng.choice(g,(DRAWS,len(g))) for g in groups])
    out=dict(gpu=board,n=len(base),proof=verified)
    for key in ('prefill_s','decode_s','wall_s','correct'):
        a,b=[np.array([r[key] for r in data],dtype=float) for data in rows]
        delta=(a-b) if key=='correct' else 1000*(b-a)
        out[key]=dict(candidate=float(a.mean()),baseline=float(b.mean()),
                      change=float(delta.mean()),ci=interval(delta[boot].mean(axis=1)),
                      by_order=[float(delta[k::2].mean()) for k in (0,1)],
                      wins=int((delta>0).sum()),losses=int((delta<0).sum()))
    return out


def natural(folder,exclude):
    # As in the original paired experiment, resample prompts within each
    # domain and each 64-item shard. Also report the non-selection subset.
    arms={'bf16':'natbf','frozen':'natw','matched':'natmatched26','fast':'nat26','guarded':'natguard26','eight':'nat8r29'}
    loaded={k:validate(folder/(v+'.jsonl.gz'),{'fast':'pv','eight':'pv'}.get(k,k)) for k,v in arms.items()}
    h,rows=loaded['eight']
    assert h['protected']==MASK and not h.get('guard_pair')
    domains=[r['domain'] for r in rows]
    assert exclude==select_indices(domains)
    for k,(head,data) in loaded.items():
        assert all(head[key]==h[key] for key in ('gpu','torch','vllm'))
        assert [x['domain'] for x in data]==domains
        if k!='bf16':
            assert head['options']==h['options'] and head['triton']==h['triton']
        if k not in ('bf16','frozen'):
            # Independent rebuild and replay produced the same libraries.
            # Different verification timings imply distinct trial file hashes.
            def identity(record):
                return {key: identity(x) if key=='guard' else x for key,x in record.items()
                        if key not in ('graph_ms','trial_sha256')}
            assert identity(head['dispatch']['pv'])==identity(h['dispatch']['pv'])
    assert all(not r['worker']['pv']['used'] and r['worker']['pv']['matched'] for r in loaded['matched'][1])
    assert all(r['worker']['pv']['calibrations']==40 for r in rows)
    result={'gpu':h['gpu'],'bootstrap_draws':DRAWS,'seed':SEED}
    for tag,skip in [('all',set()),('outside48',set(exclude))]:
        rng=np.random.default_rng(SEED)
        sub={}
        draws={}
        for d,n in STRATA.items():
            groups=[np.array([i for i,v in enumerate(domains) if i//64==s and i not in skip and v==d]) for s in range(6)]
            assert all(len(g)==(n if not skip else n*7//8) for g in groups)
            sub[d]=np.concatenate(groups)
            draws[d]=np.hstack([rng.choice(g,(DRAWS,len(g))) for g in groups])
        sub['all']=np.concatenate(list(sub.values()))
        draws['all']=np.hstack(list(draws.values()))
        def vals(k,metric):
            return np.array([r.get(metric,np.nan) for r in loaded[k][1]],dtype=float)
        rpt=result[tag]=dict(n=len(sub['all']),arms={},vs={})
        def calc(a):
            m={d:float(a[sub[d]].mean()) for d in sub}
            m['macro']=sum(m[d] for d in STRATA)/3
            return m
        for k in arms:
            x=rpt['arms'][k]={}
            for metric in ('wall_s','prefill_s','decode_s'):
                x[metric]=float(vals(k,metric)[sub['all']].mean())
            x['hits']=int(vals(k,'correct')[sub['all']].sum())
            x['em']=calc(vals(k,'correct'))
            x['other']={d:float(vals(k,'fields' if d=='lookup' else 'token_f1')[sub[d]].mean()) for d in STRATA}
            if k=='eight':
                continue
            y=rpt['vs'][k]={}
            a,b=vals(k,'wall_s'),vals('eight','wall_s')
            ids=sub['all']
            idx=draws['all']
            y.update(ratio=float(a[ids].sum()/b[ids].sum()),ratio_ci=interval(a[idx].sum(1)/b[idx].sum(1)),
                     saved_ms=float(1000*(a-b)[ids].mean()),wins=int((a[ids]>b[ids]).sum()),
                     above_160=int((a[ids]/b[ids]>=1.6).sum()))
            em=vals('eight','correct')-vals(k,'correct')
            y['em_delta']=calc(em)
            y['macro_ci']=interval(sum(em[draws[d]].mean(1) for d in STRATA)/3)
            for d in STRATA:
                metric='fields' if d=='lookup' else 'token_f1'
                diff=vals('eight',metric)-vals(k,metric)
                y[d]=dict(delta=float(diff[sub[d]].mean()),ci=interval(diff[draws[d]].mean(1)),
                          em_ci=interval(em[draws[d]].mean(1)))
    return result


if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=("layers","natural","sensitive","range","check","pair"))
    p.add_argument('--folder',type=Path,default=HERE/'evidence')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.action=='pair':
        report=pair23(a.folder)
    elif a.action=='check':
        report=check_range(a.folder)
    elif a.action=='range':
        report=diagnose(a.folder/'range29.jsonl.gz')
    elif a.action=='sensitive':
        report=diagnose(a.folder/'sensitive29.jsonl.gz')
    elif a.action=='layers':
        report=diagnose(a.folder/'center29.jsonl.gz')
    else:
        report=natural(a.folder,json.loads((a.folder/'common26.json').read_bytes())['indices'])
    raw=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if a.out:
        a.out.write_bytes(raw.encode())
    else:
        print(raw,end='')
