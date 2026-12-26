"""Offline consistency check for the S5000 R28 *diagnostic* data, no device needed."""
import hashlib
import json
import math
from pathlib import Path

from audit import paired
from verify_stage import check_graph_samples
from one_compare import compare
from layer_audit import summary


def read(p):
    return json.loads(p.read_bytes())


def check(d):
    runs = {}
    for filename, n in [('formats28',35), ('squad28',41), ('tight28',37)]:
        cases = read(d/(filename+'.json'))['cases']
        for case in cases:
            check_graph_samples(case,n)
            assert all(math.isfinite(r['l2_vs_matched']) for r in case['details'].values())
    assert [(r['layer'],r['context']) for r in cases]==[(47,32768),(26,16384),(26,24576),(26,32768)]
    ids = list(cases[0]['details'])
    for r in cases:
        assert list(r['details'])==ids
        assert r['details'][ids[1]]['digest']==r['details'][ids[5]]['digest']
    builds = cases[0]['details']
    for k,inst in zip(ids,('fmma','e4m3','smma')):
        ir = read(d/'ir28'/(k+'.json'))
        assert ir['sha256']==builds[k]['builds'][0]['candidate.so']
        assert ir['ir_calls']['llvm.musa.sqmma.smma.m32n64k128.mma']>0
        assert ir['ir_calls']['llvm.musa.sqmma.'+inst+'.m32n128k64.mma']>0
    trial = read(d/'i28-proof.json')
    check_graph_samples(trial,41)
    cpu = d/'i28-out'/(ids[2]+'.32heads.json')
    ref = read(cpu)
    assert ref['elements']==8192*32*128 and ref['pytorch_l2']<.01
    for k in (ids[2],ids[2].replace('-vendor-','-')):
        t = trial['details'][k]
        assert t['output_sha256']==ref['output_sha256'] and t['stress']==256
        assert t['stable'] and t['replay_verified'] and t['stage']['code_mismatch']==0
    assert trial['details'][ids[2]]['builds']==builds[ids[2]]['builds']
    # trial.py starts with the fused writer's cached codes. compare_pv.py
    # independently requantizes the current 8K of post-RoPE BF16 QKV.
    post = read(d/'post28.json')['cases'][0]
    check_graph_samples(post,51)
    for name,item in post['details'].items():
        assert item['builds']==builds[name]['builds'] and item['digest']==builds[name]['digest']
    post_ref = read(d/'post28.tensors'/(ids[2]+'.32heads.json'))
    assert post_ref['qkv_ready'] and post_ref['projected']
    assert post_ref['pytorch_l2']<.01 and post_ref['elements']==8192*32*128
    assert builds[ids[2]]['digest']==post_ref['output_sha256']
    runs['post_int8_l2']=post_ref['pytorch_l2']
    for mode,k in [('mask28',ids[1]),('imask28',ids[2])]:
        data = paired(d/(mode+'.jsonl.gz'))
        hdr = data['header']
        proof = hdr['dispatch']['pv']
        assert hdr['protected']==[0,4,14,22,23,24,25,45]
        assert proof['variant']==k and proof['builds']==builds[k]['builds']
        assert proof['guard']['builds']==builds[ids[0]]['builds']
        assert proof['elements']==8192*32*128 and proof['pytorch_l2']<.01
        if k==ids[2]:
            assert proof['cpu_sha256']==hashlib.sha256(cpu.read_bytes()).hexdigest()
            assert proof['trial_sha256']==hashlib.sha256((d/'i28-proof.json').read_bytes()).hexdigest()
        if mode=="imask28":
            assert data['samples'][0]['input_hash']==first and hdr['gpu']==board
        first,board = data['samples'][0]['input_hash'],hdr['gpu']
        assert [r['mode'] for r in data['samples']]==['frozen','matched','candidate','candidate','matched','frozen']*6
        stats = data['modes']
        l2 = [x for z in data['layers'] for x in z['l2'].values()]
        assert len(l2)==120
        controls=[r for r in data['samples'] if r['mode']=='matched']
        mixed=[r for r in data['samples'] if r['mode']=='candidate']
        pairs=[(a['wall_s']-b['wall_s'])*1000 for a,b in zip(controls,mixed)]
        runs[mode]=dict(gpu=board, variant=k, pytorch_l2=proof['pytorch_l2'],
                        pair_wins=sum(v>0 for v in pairs),paired_range_ms=[min(pairs),max(pairs)],
                        active_scan_peak=max(l2), active_at_least_one_percent=sum(x>=.01 for x in l2),
                        scan_global={row['context']:row['overall'] for row in data['layers']},
                        saved_ms={m:round(1000*(stats['matched'][m]['median']-a['median']),4)
                                  for m,a in stats['candidate'].items()},modes=stats)
    # Post-hoc diagnostic only. Reuse common hidden states, never
    # interpret this as eight-layer task scoring or an independent test.
    _,points=compare(d/'common26.jsonl.gz')
    merged=[]
    for a,b in zip(points['pv'],points['guarded']):
        assert all(a[k]==b[k] for k in ('layer','context','index','norm'))
        merged.append(b if a['layer']==45 else a)
    assert len(merged)==9216 and sum(r['fp8'] for r in merged)==48*120
    runs['post_hoc_common8']=summary(merged)
    return runs


if __name__=='__main__':
    assert __debug__
    print(json.dumps(check(Path(__file__).resolve().parent/'evidence'),indent=2,allow_nan=False))
