"""Sign-bit alias and causal-bound regressions for 1209. Never use 1208 in a model."""
import json
from pathlib import Path

import torch

from fixtures import encode
from operator_base import Fixture
from pv_op import Candidate
from pv_stage import Native


def validate_metadata(f, c):
    # Compare all 32-key norms and 64 history windows in logical order.
    _,_,_,scales,*_ = c.prepare(f.encode())
    n=f.keys
    k,s=encode(f.k)
    ks=((s.view(torch.int32)+2)&-4).view(torch.float32)
    sq=k.float().square().sum(-1)*ks*ks
    block=sq.view(-1,32,4).amax(1).T.contiguous()
    visible=torch.stack([sq[256:n-8192+128*(i+1)-256].amax(0) for i in range(64)],1)
    actual=scales.flatten()[4*n:]
    assert torch.equal(actual[:n//8].view_as(block),block)
    assert torch.equal(actual[n//8:].view_as(visible),visible)
    return dict(blocks=block.numel(),maxima=visible.numel(),equal=True)


@torch.no_grad()
def probe(api,dtype):
    f=Fixture(47,32768,dtype,vendor=False)
    c=Candidate(f,api,256,1209)
    meta=validate_metadata(f,c)
    graph = torch.cuda.CUDAGraph()
    st=torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        c()
        c()
        with torch.cuda.graph(graph, stream=st):
            answer=c()
    torch.cuda.current_stream().wait_stream(st)

    def replay():
        graph.replay()
        first=answer.clone()
        flags=c.flags.clone()
        graph.replay()
        assert torch.equal(first,answer) and torch.equal(flags,c.flags)
        assert torch.isfinite(first).all()
        return first, flags

    def check_single(mask,h,t):
        # Four consecutive positions share one wave flag (one bit per token).
        expected=torch.zeros_like(mask)
        expected[h,t//4*2]=1<<(t%4)
        assert torch.equal(mask,expected), (h,t,int(mask.count_nonzero()),int(mask.sum()))

    h,t,i=1,5133,777
    f.q.zero_()
    f.v.fill_(1)
    f.v[i,h,:]=-1
    f.k.zero_()
    f.k[i,h,:]=1
    f.extend(f.keys)
    base,flags=replay()
    assert not int(flags.count_nonzero())
    cases=[]
    for name,amp,alternating,target in (("negative_sign",-10.,False,1.),
                                       ("positive_alias",-16.,False,1.),
                                       ("zero_clamp",-30.,False,1.),
                                       ("orthogonal",16.,True,1.),
                                       ("high_saturation",16.,False,-1.)):
        f.q.zero_()
        f.q[t,8*h+2,:]=amp
        if alternating:
            f.q[t,8*h+2,::2]=-amp
        actual,mask=replay()
        check_single(mask,h,t)
        assert torch.equal(actual[:t],base[:t]) and torch.equal(actual[t+1:],base[t+1:])
        observed=actual[t,h*8+2].float()
        worst=float((observed-target).abs().amax())
        assert worst<.01, (name,worst)
        report=dict(case=name,repaired=1,unrelated_changes=0,max_abs=worst)
        if name=="positive_alias":
            # Diagnostic control. The unguarded shift can map -261 to
            # a large *positive* weight. Never benchmark it as a candidate.
            fast=Candidate(f,api,256,1208)
            raw=fast().clone()[t,h*8+2].float()
            report["unbounded_error"]=float((raw-target).abs().amax())
            report["unbounded_flags"]=int(fast.flags.count_nonzero())
            assert report["unbounded_error"]>1 and report["unbounded_flags"]==0
        cases.append(report)
    # A future key cannot influence the decision to replay earlier tokens.
    f.q.zero_()
    f.k.zero_()
    f.q[t,8*h+2,:]=-16.
    f.extend(f.keys)
    no_late,mask=replay()
    assert not int(mask.count_nonzero())
    f.k[f.keys-8192+t+1,h]=64
    late,mask=replay()
    assert torch.equal(no_late[:t+1],late[:t+1]) and not int(mask.count_nonzero())
    print(dtype,meta,cases,flush=True)
    return dict(metadata=meta,cases=cases,prior_changed=0)


if __name__ == "__main__":
    torch.set_num_threads(4)
    api=Native()
    trials={str(t):probe(api,t) for t in (torch.float16,torch.bfloat16)}
    result=dict(complete=True,binary=api.digest,stage=api.source,trials=trials)
    Path("bounds-test.json").write_text(json.dumps(result,allow_nan=False)+"\n")
