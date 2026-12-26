"""Summarize K640 accumulator, mass and descriptor sensitivity (diagnostic only)."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
import json


def summarize(base):
    files={}
    def read(name):
        raw=(base/name).read_bytes()
        files[name]=sha256(raw).hexdigest()
        return json.loads(raw)
    order,width,mass,tiles=map(read,('massCap/order.json','massCap/width.json',
                                    'massCap/mass_reduce.json','width/tile_results.json'))
    assert order['board']==width['board']==mass['board']
    assert order['binary']==width['binaries']['pinned']
    def roll(data,flag,n):
        rows=data['rows']
        assert len(rows)==n
        tags=rows['144']['timing'].keys()
        total={}
        assert all(item[flag] and item['timing'].keys()==tags for item in rows.values())
        for name in tags:
            values=[]
            for row in rows.values():
                engine=row['timing'][name]
                assert engine['ms']==median(engine['samples_ms'])
                values.append(engine['ms'])
            deltas=[a['timing']['pinned']['ms']-t for a,t in zip(rows.values(),values)]
            total[name]=dict(total_ms=sum(values),med_delta_ms=median(deltas),
                             saved_ms=sum(deltas),wins=sum(v>0 for v in deltas),ms=values)
        return dict(indices=list(map(int,rows)),all_exact=True,by_name=total)
    pure={}
    for index in ('144','191'):
        pure[index]={k:tiles[index][k]['per_iter_clocks'][2]
                     for k in ('fp_ready','fp_no_mass','i8_ready','s8_no_mass')}
    mass_records=mass['results']
    for k,d in mass_records.items():
        if '-1-' in k:
            assert d['wide']['invalid']==0 and d['wide']['l2']<1.e-6
    return dict(order=roll(order,'exact_before_after',20),board=order['board'],
                width=roll(width,'exact_numerator_and_peak',8),width_scope=width['scope'],
                mass=mass_records,pure=pure,files=files,binaries=dict(
                    variants=width['binaries'],reduction=mass['binary'],tile=tiles['binary']))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    record=summarize(args.base)
    args.out.write_bytes((json.dumps(record,allow_nan=False,indent=2)+'\n').encode())
    for key in ('order','width'):
        print(key,{k:round(x["saved_ms"],5) for k,x in record[key]['by_name'].items()})
