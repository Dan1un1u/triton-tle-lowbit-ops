"""Hoist only activation-independent work before the last SwiGLU slice.

The deterministic accumulator uses one binary gain shared by the eight
experts per token. Do not start the first Down tile with incomplete scales.
"""
import torch
import ordered_down as od

N=32768
K=8
D=2048


def launch(counts,prob,order,bm,clear,side=None):
    # Do not borrow any expert weight or modify the caller's inputs.
    assert prob.shape==(N,K) and prob.dtype==torch.bfloat16
    assert order.dtype==torch.int32 and order.numel()==K*N
    home=torch.npu.current_stream()
    buf=torch.empty((N,D),device=counts.device,dtype=torch.float32)
    def schedule():
        ones=torch.ones(N*K,device=order.device,dtype=torch.float32)
        return od.initialize(counts,prob,order,ones,bm,buf,clear,scale_rebase=128.0)
    if side is not None:
        side.wait_stream(home)
        with torch.npu.stream(side):
            factors,ids,plan=schedule()
        for x in (factors,ids,*plan):
            x.record_stream(home)
    else:
        factors,ids,plan=schedule()
    # A C8Pipeline using the same side stream will join before consuming
    # any of these tensors. The caller retains this ticket until that join.
    return (counts,prob,order,bm,clear,factors,ids,plan,buf)


def materialize(ticket,xs,verify=False):
    _,_,scales,_,counts,prob,order,bm,clear=xs
    saved,p,ix,b,c,factors,ids,plan,buf=ticket
    assert saved.data_ptr()==counts.data_ptr() and ix.data_ptr()==order.data_ptr()
    assert b==bm and c==clear
    # Only exact binary scaling was moved ahead of the new input.
    rows=factors*scales.view(-1)
    if verify:
        if p.data_ptr()!=prob.data_ptr():
            assert torch.equal(p.view(torch.int16),prob.view(torch.int16))
        gold=torch.empty_like(buf)
        a,i,t=od.initialize(counts,prob,order,scales,bm,gold,clear,scale_rebase=128.0)
        assert torch.equal(rows.view(torch.int32),a.view(torch.int32))
        assert torch.equal(ids,i) and torch.equal(plan[-1],t[-1])
        valid=int(t[-1])
        assert all(torch.equal(l[:valid],r[:valid]) for l,r in zip(plan[:-1],t[:-1]))
        assert torch.equal(buf,gold)
    return rows,ids,plan,buf


def project(ticket,xs,verify=False):
    rows,ids,plan,buf=materialize(ticket,xs,verify)
    x,packed,_,ws,_,_,order,_,_=xs
    return od.project("scaled",x,packed,rows,ws,plan,ids,order,buf)
