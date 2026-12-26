"""Can past queries select low-impact keys for *all* users of a KV head?

Screen the same physical 64-row groups as the page experiment. Candidate
permutations are determined only by Q from the preceding prefill block and
K rows already visible to every one of those queries. Keep one permutation
per layer and KV head, with no future-token dependency. q0 is the earlier
control and bank_token is a deliberately non-implementable upper reference.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
from page_exposure import TILE, STOP, evaluate, order_by

COUNTS=tuple(range(1,25))
MODES=("original","q0_token","previous_mean","previous_max","previous_last",
       "previous_page","previous_slice","previous_dense","bank_token")


def order(prev,now,h):
    q,k,qs,ks=(prev[t]for t in ("q","k","qs","ks"))
    assert k.size(1)==24576 and q.size(1)==8192 and STOP<=24576-q.size(1)
    assert q.dtype==k.dtype==torch.int8
    assert torch.equal(k[h,:STOP],now["k"][h,:STOP])
    assert torch.equal(ks[h,:STOP],now["ks"][h,:STOP])
    past=k[h,TILE:STOP]
    kscale=ks[h,TILE:STOP].reshape(1,-1)
    def probability(pos):
        probe=q[h*8:h*8+8,pos].reshape(-1,128).contiguous()
        multiplier=qs.view(32,8192)[h*8:h*8+8,pos].reshape(-1,1)
        product=torch._int_mm(probe,past.T)
        assert product.dtype==torch.int32
        p=torch.softmax(product.float()*multiplier*kscale,dim=1)
        return p.mean(0),p.amax(0)
    mean,peak=probability(torch.arange(511,8192,512))
    last,_=probability(torch.arange(8176,8192))
    dense,_=probability(torch.arange(63,8192,64))
    # Small salience first. Whole-page and 32-token strips retain internal order.
    return dict(previous_mean=order_by(mean,1),previous_max=order_by(peak,1),
                previous_last=order_by(last,1),previous_page=order_by(mean,128),
                previous_slice=order_by(mean,32),previous_dense=order_by(dense,1))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("/states"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layers",nargs="+",type=int,default=list(range(144,192)))
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    cfg=dict(banks=12,modes=list(MODES),counts=list(COUNTS))
    doc=dict(**cfg,rows={})
    if args.out.exists():
        doc=json.loads(args.out.read_bytes())
        assert {k:doc[k] for k in cfg}==cfg
    for idx in args.layers:
        assert 144<=idx<192
        names=[args.input/f"tail-layer-{j}.pt" for j in (idx-48,idx)]
        source=[sha256(t.read_bytes()).hexdigest()for t in names]
        if str(idx) in doc["rows"]:
            assert doc["rows"][str(idx)]["source"]==source
            continue
        prior,current=[torch.load(t,map_location="cpu",weights_only=True) for t in names]
        assert prior["layer"]==current["layer"]==idx-144
        row=evaluate(current,idx,12,MODES,historical=lambda h:order(prior,current,h),
                     counts=COUNTS,by_head=True)
        doc["rows"][str(idx)]=dict(**row,source=source)
        temp=args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(doc,allow_nan=False))
        temp.replace(args.out)
        print("PREVIOUS",idx,row["rows"],[round((row["error"][k][7]/row["energy"])**.5,5)
                                        for k in MODES],flush=True)
