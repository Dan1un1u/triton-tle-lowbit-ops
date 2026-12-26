"""Summarize completed operand-matched K640 budget changes, separate from model timing.

All arms copy the same four-word control buffer. The control runs floating
PV in the same binary. Timing starts at control copy and ends after the
MAC pipeline (core) or after final normalization and repairs (repaired).
A request used to choose the budget is never counted as a held-out example.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import sqrt, isfinite, isclose
from pathlib import Path
from statistics import median

from stack_summary import tasks


def timings(row, name, phase):
    entry=row['timing']['tuned_'+name+'_'+phase]
    samples=entry['samples_ms']
    assert len(samples)==9 and all(isfinite(x) and x>0 for x in samples)
    assert entry['ms']==median(samples)
    return samples


def summarize(rows, name, ctx, timed):
    entries=[r['tuned_'+name] for r in rows]
    err=energy=peak=group_max=0.
    above=[]
    integer=0
    windows=0
    visible=(ctx-8192+4096.5)*32*8192
    weighted=sum(q for _,h,q,t in tasks(ctx) if h==0)
    assert weighted==8192*8
    for layer,v in enumerate(entries):
        assert len(v['windows_at'])==4 and [n for i,n in v['windows_at']]==v['caps']
        assert all(i>=1 and n>=0 and 640*(i+n)<=ctx-8192 for i,n in v['windows_at'])
        assert len(v['per_head'])==4
        er,en=v['pivot']
        assert all(isfinite(x) for x in (er,en)) and er>=0 and en>0
        assert isclose(sum(a for a,b in v['per_head']),er,rel_tol=2.e-3,abs_tol=1.e-8)
        assert isclose(sum(b for a,b in v['per_head']),en,rel_tol=2.e-3,abs_tol=1.e-8)
        diff=sqrt(er/en)
        if name=='fp':
            assert not sum(v['caps']) and not er
        if diff>=.01:
            above.append(layer)
        peak=max(peak,diff)
        group_max=max(group_max,*(sqrt(a/b) for a,b in v['per_head']))
        windows+=sum(n>0 for n in v['caps'])
        integer+=sum(v['caps'])
        err+=er
        energy+=en
    result=dict(banks=192,nonempty=windows,panels=integer,
                coverage_before_repairs=integer*weighted*640/(48*visible),
                layers_failing=above,worst_group_l2=group_max,worst_l2=peak,
                pooled_l2=sqrt(err/energy),repairs=sum(v["tiles"] for v in entries))
    if timed:
        for phase in ('core','repaired'):
            arm=[timings(row,name,phase) for row in rows]
            ref=[timings(row,'fp',phase) for row in rows]
            times=[sum(vals) for vals in zip(*arm)]
            diff=[sum(vals)-other for vals,other in zip(zip(*ref),times)]
            per=[median(v)-median(w) for v,w in zip(ref,arm)]
            result[phase]=dict(ms=sum(median(v) for v in arm),
                net_ms=sum(per),by_round_ms=diff,
                by_layer_ms=per,faster_layers=sum(x>0 for x in per))
    return result


def load(path, require_timing):
    data=json.loads(path.read_bytes())
    assert set(map(int,data['rows']))==set(range(96,192))
    rows=[data['rows'][str(i)] for i in range(96,192)]
    names=[key[6:] for key in rows[0] if key.startswith('tuned_')]
    assert 'fp' in names
    assert all(('timing' in r)==require_timing for r in rows)
    out=dict(binary=data['binary'],raw=sha256(path.read_bytes()).hexdigest(),
             n=96,controls=names,routes={})
    for k in names:
        out['routes'][k]={str(ctx):summarize(rows[off:off+48],k,ctx,require_timing)
                          for off,ctx in ((0,24576),(48,32768))}
    return out


def bundle(root,folder,domains):
    data={domain:load(root/folder/(domain+'.json'), domain=='matched') for domain in domains}
    assert len({r['binary'] for r in data.values()})==1
    print(folder,*domains)
    for name,both in data['matched']['routes'].items():
        print(name,*(round(sum(r[k]['net_ms'] for r in both.values()),3) for k in ('core','repaired')),
              *(('%.3f%%/%d'%(100*max(r['worst_l2'] for r in entry['routes'][name].values()),
                sum(len(r['layers_failing']) for r in entry['routes'][name].values()))) for entry in data.values()))
    return data


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--five-only',action='store_true')
    args=parser.parse_args()
    x=dict(five=bundle(args.root,'win16',['matched','tab','log']))
    if not args.five_only:
        x['seven']=bundle(args.root,'edge26',['matched','tables','logbook','columns','bilingual','dialogue'])
    args.out.write_bytes((json.dumps(x,allow_nan=False,separators=(',',':'))+'\n').encode())
