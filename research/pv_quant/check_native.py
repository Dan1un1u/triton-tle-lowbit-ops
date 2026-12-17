"""Check group coverage in native.py logs and summarize relative errors."""
import json
import sys
from collections import defaultdict
from pathlib import Path

for name in sys.argv[1:]:
    events = [json.loads(x) for x in Path(name).read_text(encoding="utf-8-sig").splitlines()
              if x.startswith('{"kind":')]
    assert events[-1]['kind'] == 'done'
    c8 = events[-1]['files'] == 2
    groups = defaultdict(dict)
    for x in events:
        if x['kind'] not in ('match','folded'):
            continue
        key = (x['file'],x['head0'],x['start'])
        fmt = x.get('fmt','folded')
        assert key not in groups[fmt]
        assert 0 <= x['L2'] < .01
        if fmt == 'i8':
            assert x['partial_abs'] == 0
        groups[fmt][key] = x['L2']
    assert set(groups) == ({'i8'} if c8 else {'i8','e4','e5','folded'})
    files = (['rank0-layer2.pt','rank1-layer2.pt'] if c8 else
             [f'prefill-kv32768-layer{i}.pt' for i in (0,23,47)])
    for fmt, vals in groups.items():
        assert set(vals) == {(f,h,i) for f in files for h in range(0,16 if c8 else 32,8)
                             for i in range(0,65,8)}
        print('910c' if c8 else 's5000', fmt, len(vals), 'max_L2_pct', max(vals.values())*100)
