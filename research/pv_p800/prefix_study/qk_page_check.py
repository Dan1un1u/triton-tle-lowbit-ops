"""Stress page count selection without dynamic trip counts or masks.

Check each score, including empty physical page slots. After each replay,
change input in the same allocation, retaining code range [-127,127].
"""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import os
from qk_guard_check import make, torch, np, capture, qk_reuse_query_staged, use_kunlun_native_int8
from block_times import replay


def test(stride,repeats):
    assert use_kunlun_native_int8()
    q,k0,want=make()
    shape=k0.shape
    buf=torch.empty(260,stride,dtype=torch.int8,device="cuda")
    buf.fill_(-128)
    k=buf[:,0:65536].view(shape)
    k.copy_(k0)
    score=torch.empty((260,32,128),device="cuda",dtype=torch.float16)
    assert k.stride()==(stride,512,128,1)
    graphs={}
    for pages in (4,1,2,5,10):
        assert 260%pages==0
        graphs[str(pages)]=capture(lambda:qk_reuse_query_staged[(4,260//pages)](
            q,k,score,k.stride(0),pages,True,True,True,enable_fp_fusion=False,num_stages=2))
    errors={key:[] for key in graphs}
    tags={key:[] for key in graphs}
    rng=torch.Generator().manual_seed(22481)
    for step in range(repeats):
        i=step%2
        if i==0:
            q.fill_(125)
            order=torch.randperm(260,generator=rng)
            k.copy_(k0.index_select(0,order.cuda()))
            gold=want.reshape(260,4)[order.numpy()].reshape(1040,1)
        else:
            def randomize(t):
                t.copy_(torch.randint(-127,128,t.shape,dtype=t.dtype,generator=rng))
            randomize(q)
            randomize(k)
        for key,g in graphs.items():
            score.fill_(float("nan"))
            g.replay()
            x=score.cpu().numpy().reshape(1040,-1)
            if i==0:
                delta=int(np.count_nonzero(x!=gold))
                tags[key].append(delta)
            else:
                if key=="4":
                    assert np.isfinite(x).all()
                    ref=x.copy()
                delta=int(np.count_nonzero(x.view(np.uint16)!=ref.view(np.uint16)))
                errors[key].append(delta)
    ok={k:g for k,g in graphs.items() if not any(errors[k]) and not any(tags[k])}
    assert "4" in ok
    timing=replay(ok)
    print("PX_PAGE_CHECK",stride,{k:(max(tags[k]),max(errors[k])) for k in graphs},
          {k:round(x["ms"]*1e3,2) for k,x in timing.items()},flush=True)
    return dict(exact_labels=tags,random_diff=errors,timing=timing,words=score.numel())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert __debug__ and not a.out.exists()
    torch.set_num_threads(4)
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],repeats=32,results={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for s in (65536,67584,131072):
            doc["results"][s]=test(s,doc["repeats"])
            a.out.write_text(json.dumps(doc,allow_nan=False)+"\n")
