"""Assess the directions available to corrections of the unnormalised sum.

Give each row free signed coefficients on all integer partial sums, the
unchanged floating partial, and optionally one mean V vector per panel.
Numerator and denominator may be scaled independently. Constraint for the
numerical certificate: the sum of absolute coefficients on UNIT columns
is at most 1e6 (output vector units). No simplex or positivity needed.
"""
import torch

RADIUS=1.e6


def lower(target,directions):
    # [B,D,J]. A rank-deficient QR may enlarge the span. The projection
    # need not be exact: we check the dual witness in the original space.
    assert target.dtype==directions.dtype==torch.float64
    lengths=directions.norm(dim=1,keepdim=True)
    scaled=directions/lengths.clamp_min(1.e-80)
    q,_=torch.linalg.qr(scaled,mode="reduced")
    y=target[:,:,None]
    residual=y-q@(q.transpose(1,2)@y)
    ray=residual/residual.norm(dim=1,keepdim=True).clamp_min(1.e-80)
    projection=(ray*y).sum(1)
    error=(ray.transpose(1,2)@scaled).abs().amax(dim=2)
    padding=2048*torch.finfo(torch.float64).eps
    denom=ray.norm(dim=1).clamp_min(1.)+padding
    bound=(projection-(error+padding)*RADIUS-padding*y.abs().sum(1))/denom
    assert (bound<=target.norm(dim=1,keepdim=True)+1.e-12).all()
    return bound.clamp_min(0.).square().sum()


def unrestricted(outside,od,exact,ed,qt,qd,means):
    d=od+ed.sum(0)
    y=(outside+exact.sum(0))/d
    partial=torch.cat((outside[None],qt),0).permute(1,2,0)
    basis=means.T[None].expand(y.size(0),-1,-1)
    # Same unquantized P mass in the denominator for both variants.
    scalar=(outside+qt.sum(0))/d
    anchored=scalar+((ed-qd)*means[:,None,:]).sum(0)/d
    simple=lower(y,partial)
    extended=lower(y,torch.cat((partial,basis),2))
    # Free coefficients first, actual policies last. The realizable
    # examples must respect the l1 radius before checking the bounds.
    size=partial.norm(dim=1).sum(1,keepdim=True)+((ed-qd).abs()*means.norm(dim=1)[:,None,None]).sum(0)
    assert ((size/d)<RADIUS).all()
    e0=(y-scalar).square().sum()
    e1=(y-anchored).square().sum()
    assert simple<=e0+1.e-11 and extended<=torch.minimum(e0,e1)+1.e-11
    return torch.stack((simple,extended,e0,e1))


if __name__=="__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    spec=torch.zeros(15,128,5,dtype=torch.float64)
    spec[:,:5,:]=torch.eye(5)
    y=torch.randn((15,128),dtype=spec.dtype)
    exact=y[:,5:].square().sum()
    assert abs(float(lower(y,spec)-exact))<.0005
    assert lower((spec@torch.randn(15,5,1,dtype=spec.dtype)).squeeze(2),spec)==0
    spec[:,:,3]=0.
    assert lower(y,spec)<=exact+y[:,3].square().sum()
    print("PASS: independent directions, exact fit, and degenerate columns")
