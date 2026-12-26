"""Locate clipping under the existing per-channel V codes. No device or activations exported."""
import json
from pathlib import Path
import sys

import torch

torch.set_num_threads(4)
out=[]
for layer in (23,26,47,0):
    h=torch.load(Path('/fixtures')/f'prefill-kv32768-layer{layer}.pt',map_location='cpu',weights_only=True)
    assert torch.equal(h['table'][0,:512],h['page_ids'])
    v=h['v'].float().reshape(32768,512)*h['v_scale'].reshape(32768,4,1).expand(-1,-1,128).reshape(32768,512)
    fit=v[256:8192]
    c=fit.mean(0)
    s=fit.abs().amax(0).clamp(min=1.e-5)/254
    rec={'layer':layer,'bins':{}}
    for a,b in ((64,256),(256,8192),(8192,16384),(16384,24576),(24576,32768)):
        raw=v[a:b]
        x=raw-c
        group={}
        for name,step in [('mean',s),('fixed',torch.full_like(s,1./16)),('phase',s*2.**.5),
                          ('pow2',torch.exp2(torch.log2(s).ceil()))]:
            code=x/step
            clipped=code.clamp(-448,448)
            restored=clipped.to(torch.float8_e4m3fn).float()*step
            overflow=code.abs()>448.
            group[name]=dict(outside=int(overflow.sum()),rows=int(overflow.any(1).sum()),
                            peak_ratio=float(code.abs().max()/448.),
                            v_l2=float((restored-x).norm()/raw.norm()),
                            clip_l2=float(((restored-x)*overflow).norm()/raw.norm()))
        rec['bins'][str(a)]=group
    out.append(rec)
    print(layer,[(a,b['mean']['outside'],round(b['mean']['peak_ratio'],2),b['fixed']['outside']) for a,b in rec['bins'].items()])
Path(sys.argv[1]).write_text(json.dumps(out,indent=2,allow_nan=False))
