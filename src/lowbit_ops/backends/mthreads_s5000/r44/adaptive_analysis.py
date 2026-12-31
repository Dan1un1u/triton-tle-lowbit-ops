"""CPU-only verification of the adaptive FP8 experiments and their paired intervals."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from audit import read

from stats import STRATA, DRAWS, SEED, interval, validate
from verify_stage import check_graph_samples


BASE=(0,4,14,22,23,24,25,45)
WIDE=(4,14,22,23,24,25)
HERE=Path(__file__).parent
IDS=(HERE/'request_ids.txt').read_text().splitlines()
CONTEXTS=('16384','24576','32768')


def payload(path):
    return json.loads(path.read_bytes())


def check_op(d):
    folder=d/'proofa30'
    op=payload(folder/'op.json')
    name=op['proof']['variant']
    cpu=payload(folder/(name+'.32heads.json'))
    assert cpu['name']==name and cpu['layer']==0 and cpu['zero_center']
    assert cpu['context']==32768 and cpu['elements']==33554432 and 0<=cpu['pytorch_l2']<.01
    assert op['cases'][-1]['records']['zero']['digest']==cpu['output_sha256']
    assert [i['context'] for i in op['cases']]==[16384,24576,32768]
    for t in op['cases']:
        check_graph_samples(t,31)
        assert t['records']['zero']['l2']<.01
    for k,tail in [('proof','epi14-g1x0'),('guard','fp14-g0x0')]:
        p=op[k]
        assert p['elements']==33554432 and p['pytorch_l2']<.01
        if (d/'kernels').is_dir():
            for n,m in zip((p['variant'],tail),p['builds']):
                assert hashlib.sha256((d/'kernels'/n/'candidate.so').read_bytes()).hexdigest()==m['candidate.so']
    hr=payload(d/'hr29.json')
    assert all(hr[k]['builds']==op[k]['builds'] for k in ('proof','guard'))
    from center_analysis import check_range
    return dict(zero_l2=cpu['pytorch_l2'],range23=check_range(d),cases=op['cases'][-1]['records'])


def check_header(h,d):
    p=h['dispatch']['pv']
    tested=payload(d/'proofa30/op.json')
    assert h['adaptive'] and p['builds']==tested['proof']['builds']
    assert p['guard']['builds']==tested['guard']['builds']
    assert p['runtime']==tested['proof']['runtime'] and p['variant']==tested['proof']['variant']


def check_calls(p,protect):
    assert p['protected']==list(protect)
    from pv_accuracy import check_window, window
    if window(p["variant"]):
        return check_window(p)
    x=[i for i in WIDE if i not in protect]
    assert p['v_range16']==({c:x for c in CONTEXTS} if x else {})
    assert p['zero_center']==({} if 0 in protect else {c:[0] for c in CONTEXTS})
    assert p['calibrations']==48-len(protect)
    assert all(p['used'][c]==[i for i in range(48) if i not in protect] for c in CONTEXTS)


def points(rows,mask):
    from pv_accuracy import protected_at, window

    errors=[]
    fp=[]
    for index,p in rows:
        check_calls(p,mask)
        early = window(p["variant"])
        assert set(p['scan']) == set(p['used']) == set(CONTEXTS)
        assert set(p['fp_scan']) == set(p['fp_used']) == {'8192', *CONTEXTS}
        for c in ('8192',*CONTEXTS):
            # The request mask only describes the permanent guards. The 16K
            # block can additionally delay layers 0–12 until the 24K block.
            expected = protected_at(mask, int(c), early)
            assert p['fp_used'][c] == expected and len(p['fp_scan'][c]) == len(expected)
            for layer,(e,n) in zip(expected,p['fp_scan'][c]):
                assert math.isfinite(e) and math.isfinite(n) and e>=0 and n>0
                fp.append((index,layer,int(c),e,n,math.sqrt(e/n)))
        for c in CONTEXTS:
            assert len(p['scan'][c])==len(p['used'][c])
            for layer,(e,n) in zip(p['used'][c],p['scan'][c]):
                assert math.isfinite(e) and math.isfinite(n) and e>=0 and n>0
                errors.append((index,layer,int(c),e,n,math.sqrt(e/n)))
    def brief(z):
        if not z:
            return None
        worst=max(z,key=lambda r:r[-1])
        return dict(n=len(z),l2=math.sqrt(sum(r[3] for r in z)/sum(r[4] for r in z)),
                    peak=worst[-1],worst=list(worst[:3]),at_least_1pct=sum(r[-1]>=.01 for r in z))
    assert len(errors)+len(fp)==192*len(rows)
    return dict(full=brief(errors+fp),floating=brief(fp),active=brief(errors),new=brief([r for r in errors if r[1] in BASE]),
                layers={i:brief([r for r in errors if r[1]==i]) for i in range(48) if i not in mask})


def scans(d,tag):
    h,rows=read(d/(tag+'.jsonl.gz'))
    check_header(h,d)
    mask=h['protected']
    if h.get('layer_audit'):
        previous=set(payload(d/'common26.json')['indices'])
        assert len(rows)==48 and len(set(h['indices'])-previous)==48
        assert [r['index'] for r in rows]==h['indices'] and all(r['mode']=='compare' for r in rows)
        assert all(r['input_hash']==IDS[r['index']] for r in rows)
        return points([(r['index'],r['worker']['pv']) for r in rows],mask)
    assert len(rows)==1 and rows[0]['mode']=='compare'
    with gzip.open(d/(tag+'-scan.jsonl.gz'),'rt') as f:
        probes=[json.loads(line) for line in f]
    assert len(probes)==12 and len(set(r['input_hash'] for r in probes)-set(IDS))==12
    assert all(r['pv']['hashes']==rows[0]['worker']['pv']['hashes'] for r in probes)
    return dict(original=points([(0,rows[0]['worker']['pv'])],mask),
                extra=points([(i,r['pv']) for i,r in enumerate(probes,248)],mask))


def verify_scans(d):
    output={}
    probe_ids=None
    for tag,probe,mask in [('audit30','extra30',[45]),('safeaudit30','safeprobe30',[4,14,45])]:
        h,obs=read(d/(tag+'.jsonl.gz'))
        hp,pr=read(d/(probe+'.jsonl.gz'))
        assert h['protected']==hp['protected']==mask
        assert h['dispatch']['pv']['builds']==hp['dispatch']['pv']['builds']
        with gzip.open(d/(probe+'-scan.jsonl.gz'),'rt') as f:
            more=[json.loads(line) for line in f]
        ids=[r['input_hash'] for r in obs+pr+more]
        assert len(set(ids))==61 and not (set(ids[48:]) & set(IDS))
        if probe_ids is not None:
            assert ids==probe_ids
        probe_ids=ids
        for key in (tag,probe):
            result=scans(d,key)
            if (d/(key+'-summary.json')).exists():
                assert json.loads(json.dumps(result))==payload(d/(key+'-summary.json'))
        data=[(r['index'],r['worker']['pv']) for r in obs]
        data.append(('stress',pr[0]['worker']['pv']))
        data.extend(('lookup-'+str(i),r['pv']) for i,r in enumerate(more,248))
        s=points(data,mask)
        assert s['full']['n']==61*48*4
        output[tag]={k:s[k] for k in ('full','active','new','floating')}
        output[tag]['released']={k:v for k,v in s['layers'].items() if k in BASE}
    sweep=payload(d/'sensitive30.json')
    assert sweep['proof']==payload(d/'proofa30/op.json')['proof']
    witness=read(d/'extra30.jsonl.gz')[1][0]['worker']['pv']
    results=sweep['cases']
    assert [(r['layer'],str(r['context'])) for r in results]==[(i,k) for i in (4,14,45) for k in CONTEXTS]
    bounds={}
    for r in results:
        l,c=r['layer'],str(r['context'])
        opts={(a,f):e for a,f,e in r['results']}
        assert len(opts)==25 and all(e>=0 and math.isfinite(e) for e in opts.values())
        assert {a for a,_ in opts}=={0,.25,.5,.75,1}
        assert {f for _,f in opts}=={1,16,16*2**.25,16*2**.5,16*2**.75}
        if l!=45:
            e,n=witness['scan'][c][witness['used'][c].index(l)]
            assert math.isclose(e,opts[(1.,16.)],rel_tol=1.e-5)
            assert math.isclose(n,r['norm'],rel_tol=1.e-5)
        bounds.setdefault(l,{})[c]=math.sqrt(min(opts.values())/r['norm'])
    output['best_of_25_per_chunk']=bounds
    return output


def score(rows,base,excluded=()):
    assert len(rows)==len(base) and len(rows)%64==0
    rng=np.random.default_rng(SEED)
    assert len(rows)==384 or not excluded
    result={'n':len(rows)-len(excluded)}
    keep=[i for i in range(len(rows)) if i not in excluded]
    buckets={}
    draws={}
    for k,n in STRATA.items():
        shards=[[i for i in range(j,j+64) if i in keep and rows[i]['domain']==k] for j in range(0,len(rows),64)]
        if excluded:
            assert len(excluded)==96
            n=n*3//4
        assert all(len(x)==n for x in shards)
        buckets[k]=np.concatenate(shards)
        draws[k]=np.hstack([rng.choice(s,(DRAWS,n)) for s in shards])
    boot=np.hstack(list(draws.values()))
    def values(key):
        return [np.array([r.get(key,np.nan) for r in data],dtype=float) for data in (rows,base)]
    for key in ('prefill_s','decode_s','wall_s'):
        a,b=values(key)
        delta=1000*(b-a)
        active=delta[keep]
        result[key]=dict(candidate=float(a[keep].mean()),base=float(b[keep].mean()),ratio=float(b[keep].sum()/a[keep].sum()),
                         wins=int((active>0).sum()),saved_ms=float(active.mean()),ci_ms=interval(delta[boot].mean(1)),
                         ratio_ci=interval(b[boot].sum(1)/a[boot].sum(1)),
                         order_ms=[float(delta[[j for j in keep if j%2==i]].mean()) for i in (0,1)])
    a,b=values('correct')
    exact_a,exact_b=a,b
    result['em']=dict(hits=int(a[keep].sum()),baseline_hits=int(b[keep].sum()),won=int((a[keep]>b[keep]).sum()),lost=int((a[keep]<b[keep]).sum()),
                      macro=float(np.mean([a[v].mean() for v in buckets.values()])),
                      base_macro=float(np.mean([b[v].mean() for v in buckets.values()])),
                      macro_ci=interval(sum((a-b)[z].mean(1) for z in draws.values())/3))
    for k,ids in buckets.items():
        a,b=values('fields' if k=='lookup' else 'token_f1')
        result[k]=dict(candidate=float(a[ids].mean()),base=float(b[ids].mean()),
                       correct=int(exact_a[ids].sum()),baseline_correct=int(exact_b[ids].sum()),
                       n=len(ids),em_delta_ci=interval((exact_a-exact_b)[draws[k]].mean(1)),
                       delta=float((a-b)[ids].mean()),ci=interval((a-b)[draws[k]].mean(1)))
    return result


def paired(d,tag):
    data=[]
    for slot,suffix in enumerate(('', '-guarded')):
        h,rows=read(d/(tag+suffix+'.jsonl.gz'))
        check_header(h,d)
        assert h['guard_pair'] and h['guard_slot']==slot and h['first']%64==0
        if slot==0:
            prior=h
        else:
            assert tuple(h['protected'])==BASE
            assert all(h[k]==prior[k] for k in ('gpu','options','dispatch','first','count'))
        for j,r in enumerate(rows):
            assert r['index']==j+h['first'] and r['input_hash']==IDS[r['index']]
            assert r['pair_position']==slot^(j%2) and r['mode']=='candidate'
            assert type(r['correct']) is bool and r['domain'] in STRATA
            assert 0<=r['fields' if r['domain']=='lookup' else 'token_f1']<=1
            assert 0<r['prefill_s']+r['decode_s']<=r['wall_s']+.001
            assert all(math.isfinite(r[k]) and r[k]>0 for k in ('prefill_s','decode_s','wall_s'))
            check_calls(r['worker']['pv'],h['protected'])
        data.append(rows)
    assert all(a['domain']==b['domain'] for a,b in zip(*data))
    return dict(gpu=h['gpu'],mask=prior['protected'],**score(*data))


def excluded_indices(d):
    a=set(payload(d/'common26.json')['indices'])
    h,_=read(d/'audit30.jsonl.gz')
    b=set(h['indices'])
    assert len(a)==len(b)==48 and not a.intersection(b)
    return a|b


def combine(d,tag):
    tags=tag.split(',')
    assert len(tags)==2
    parts=[paired(d,t) for t in tags]
    data=[]
    for suffix in ('','-guarded'):
        files=[read(d/(t+suffix+'.jsonl.gz')) for t in tags]
        h=files[0][0]
        assert all(all(i[k]==h[k] for k in ('options','torch','vllm','triton','protected','dispatch'))
                   and i['count']==len(rr)==192 for i,rr in files)
        rows=[r for _,rr in files for r in rr]
        assert [r['index'] for r in rows]==list(range(384))
        data.append(rows)
    assert all(item['mask']==[4,14,45] for item in parts)
    assert all(a['domain']==b['domain'] and a['input_hash']==b['input_hash'] for a,b in zip(*data))
    return dict(boards=[part['gpu'] for part in parts],mask=parts[0]['mask'],unscanned=score(*data,excluded=excluded_indices(d)),**score(*data))


def full(d,tag):
    h,rows=validate(d/(tag+'.jsonl.gz'),'pv')
    check_header(h,d)
    for r in rows:
        check_calls(r['worker']['pv'],h['protected'])
    result=dict(gpu=h['gpu'],mask=h['protected'])
    for k,name in [('bf16','natbf'),('frozen','natw'),('pv','nat8r29'),('matched','natmatched26')]:
        head,base=validate(d/(name+'.jsonl.gz'),k)
        assert all(head[key]==h[key] for key in ('gpu','torch','vllm'))
        if k!='bf16':
            assert head['options']==h['options'] and head['triton']==h['triton']
        if k=='pv':
            assert tuple(head['protected'])==BASE
            assert head['dispatch']['pv']['builds']==h['dispatch']['pv']['builds']
        if k=='pv':
            result['unscanned']=score(rows,base,excluded_indices(d))
        result['vs_'+('eight' if k=='pv' else k)]=score(rows,base)
    return result


if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['proof','scan','pair','full','combine','coverage'])
    p.add_argument('tag',nargs='?')
    p.add_argument('--folder',type=Path,default=HERE/'evidence')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.action in ('proof','coverage'):
        report={'proof':check_op,'coverage':verify_scans}[a.action](a.folder)
    else:
        report={'scan':scans,'pair':paired,'full':full,'combine':combine}[a.action](a.folder,a.tag)
    text=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if a.out:
        a.out.write_bytes(text.encode())
    else:
        print(text,end='')
