"""Aggregate per query/head errors by energy, with layer and head breakdowns."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def load(path):
    buckets = defaultdict(list)
    files = {}
    groups = set()
    done = 0
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.startswith('{"kind":'):
            continue
        r = json.loads(line)
        if r['kind'] == 'done':
            done = r['files']
        elif r['kind'] == 'input':
            files[r['file']] = r
        elif r['kind'] in ('group', 'cache'):
            f = files[r['file']]
            if r['kind'] == 'group':
                assert (r['file'],r['head0']) not in groups
                groups.add((r['file'],r['head0']))
            for k, v in r.get('results', {'cache': r}).items():
                assert len(v['err2']) == len(r['norm2']) == 8*len(f['rows'])
                for i, (e, n) in enumerate(zip(v['err2'], r['norm2'])):
                    head = r['head0'] + i%8 + 16*r['rank']
                    extra = (v['p_err2'][i], r['pnorm2'][i], v['lost'][i]) if 'lost' in v else ()
                    for layer, h in [(-1,-1),(r['layer'],-1),(r['layer'],head)]:
                        buckets[(f['chip'], layer, h, k)].append((e,n,*extra))
    assert len(files) == done > 0
    assert len(groups) == sum(2 if v['chip']=='910c' else 4 for v in files.values())
    return buckets


def stats(rows):
    def ratio(a,b):
        return 100*math.sqrt(sum(a)/sum(b))
    e,n,*p = zip(*rows)
    err = sorted(100*math.sqrt(a/b) for a,b in zip(e,n))
    tail = [ratio(p[0],p[1]), 100*sum(p[2])/len(e)] if p else ['','']
    return [len(e),ratio(e,n),err[math.ceil(.99*len(e))-1],err[-1],*tail]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('logs',nargs='+',type=Path)
    ap.add_argument('--out',default='metrics.csv')
    args = ap.parse_args()
    with open(args.out,'w',newline='',encoding='utf-8') as output:
        writer = csv.writer(output,lineterminator='\n')
        writer.writerow(['chip','layer','head','candidate','count','L2_pct','p99_pct','max_pct',
                         'prob_L2_pct','mean_zero_mass_pct'])
        for path in args.logs:
            for keys, rows in sorted(load(path).items()):
                writer.writerow([*keys,*[round(v,7) if isinstance(v,float) else v for v in stats(rows)]])
