"""Pressure control for transfer overlap. Use the same-board independent counter calibration."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summarize(folder, calibration):
    files = {}
    def read(name):
        data=(folder/(name+'.json')).read_bytes()
        files[name]=sha256(data).hexdigest()
        return json.loads(data)
    quiet,marked,counters,wave,detail=map(read,(
        'stressclock','stressmarked','stress-cache','sweep_wave','stresswaves'))
    assert not quiet['profile'] and marked['profile']
    assert quiet['board']==marked['board']==wave['board']==calibration['board']
    assert quiet['binaries']==marked['binaries']==wave['binaries']
    assert quiet['binaries']['pinned']==calibration['binaries']['pinned']
    n=marked['rep']
    seen=set()
    rows={}
    names=('pinned','V2','V3','V5')
    assert len(set(quiet['binaries'].values()))==len(names)
    for index,r in quiet['rows'].items():
        assert r['exact_before_after'] and set(r['timing'])==set(names)
        out=rows[index]={}
        for name in names:
            timing=r['timing'][name]
            samples=timing['samples_ms']
            assert len(samples)==quiet['rep'] and min(samples)>0
            out[name]=a=dict(ms=median(samples),low_ms=min(samples),high_ms=max(samples),
                             ratio=median(samples)/out['pinned']['ms'] if out else 1.)
            if index in marked['rows']:
                m=marked['rows'][index]
                assert m['exact_before_after']
                reads,writes=[],[]
                for rep in range(4):
                    tag=f'PV_K640_BW_{index}_{rep}_{name}'
                    seen.add(tag)
                    record=counters['marks'][tag]
                    duration=m['timing'][name]['marked_ms'][tag]
                    assert abs(record['duration_us']/(1000*duration)-1)<.1
                    for bucket,d in ((reads,'Rd'),(writes,'Wr')):
                        assert record[d]['n']>0 and record[d]['area']>0
                        bucket.append(calibration['bytes_per_counter_us']*record[d]['area']/n/1e6)
                a.update(read_MB=median(reads),write_MB=median(writes),
                         read_range_MB=[min(reads),max(reads)],read_GB_s=median(reads)/a['ms'])
    assert seen==set(counters['marks'])
    waves={}
    assert wave['info']['exact_before_after']
    for name in names:
        waves[name]={}
        for kind in ('paired','single'):
            q=detail[name+'_'+kind]
            u=q['traced_units']['0']
            assert q['launches']==u['rounds']==len(wave['order'][kind])
            waves[name][kind]=u['medians']
    return dict(board=marked['board'],binaries=marked['binaries'],rows=rows,marked_reps=n,
                quiet_reps=quiet['rep'],wave_index=wave['index'],unit=0,waves=waves,
                trace=counters['trace'],reports=files,
                note='Repeated DMA also repeats locks and barriers. These are operating points, not hardware limits.')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('calibration',type=Path)
    p.add_argument('output',type=Path)
    opt=p.parse_args()
    d=summarize(opt.folder,json.loads(opt.calibration.read_bytes()))
    opt.output.write_bytes((json.dumps(d,indent=2,allow_nan=False)+'\n').encode())
    for idx,arms in d['rows'].items():
        print(idx,' '.join('%0.0f MB/%0.4f ms'%(row.get('read_MB',0.),row['ms']) for row in arms.values()))
    for name,arms in d['waves'].items():
        for kind,v in arms.items():
            print(name,kind,*[round(v[f],2) for f in ('wall_us','mac','dmai','dmai_uncovered','dmai_alone')])
