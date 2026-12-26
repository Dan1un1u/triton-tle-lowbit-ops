"""Best possible positive per-panel restoration with fixed P and V codes.

For each individual row, grant the recovery rule knowledge of the target
and unrestricted non-negative weights over nonempty *integer* centroids
and the aggregate protected floating centroid. This enlarges all shared
scalar recovery rules in which each partial numerator and its denominator
are multiplied together. An explicit separating plane lower-bounds the
error, even if the finite optimizer does not find the nearest point.
"""
import torch


def certificate(vertices, initial, iterations):
    """Squared lower/upper distances to zero from sets of translated vertices.

    vertices [B,J,D] are FP64. A simplex iterate gives the upper bound,
    its supporting plane gives a lower bound. Take the best across directions.
    """
    assert vertices.dtype==torch.float64 and initial.dtype==torch.float64
    assert vertices.ndim==3 and initial.shape==vertices.shape[:2]
    assert (initial>=0).all() and torch.allclose(initial.sum(1),torch.ones_like(initial[:,0]))
    gram=torch.bmm(vertices,vertices.transpose(1,2))
    diag=torch.diagonal(gram,dim1=1,dim2=2)
    w=initial.clone()
    batch=torch.arange(w.size(0))
    champion=torch.zeros_like(w)
    best=torch.zeros_like(w[:,0])
    # Exact pairwise exchange. The limiting case of a degenerate segment
    # is a stationary point. Never divide by an unclamped zero.
    row=torch.bmm(w[:,None,:],gram).squeeze(1)
    for _ in range(iterations):
        lo,enter=row.min(1)
        hi,leave=row.masked_fill(w<=0.,-torch.inf).max(1)
        score=lo.clamp_min(0.).square()/(row*w).sum(1).clamp_min(1.e-100)
        champion=torch.where((score>best)[:,None],w,champion)
        best=torch.maximum(best,score)
        curvature=diag[batch,enter]+diag[batch,leave]-2.*gram[batch,enter,leave]
        step=torch.minimum(w[batch,leave], (hi-lo)/curvature.clamp_min(1.e-100))
        w[batch,leave]-=step
        w[batch,enter]+=step
        row+=(gram[batch,enter]-gram[batch,leave])*step[:,None]
    assert w.min()>=-1.e-14 and (w.sum(1)-1.).abs().max()<1.e-12
    w=w.clamp_min(0.)
    w/=w.sum(1,keepdims=True)
    # Recompute the actual certificate in the original space. Numerical
    # drift in Gram updates cannot itself create a positive lower bound.
    def residual(q):
        return torch.bmm(q[:,None,:],vertices).squeeze(1)
    def lower(q):
        ray=residual(q)
        norm=ray.norm(dim=1,keepdim=True)
        direction=ray/norm.clamp_min(1.e-100)
        floors=torch.bmm(vertices,direction[:,:,None]).squeeze(2).amin(1)
        eps=2048.*torch.finfo(torch.float64).eps*vertices.abs().amax((1,2))
        return (floors-eps).clamp_min(0.).square()
    floor=torch.maximum(lower(champion),lower(w))
    upper=residual(w).square().sum(1)
    assert (floor<=upper+1.e-14).all()
    return floor,upper


def row_bounds(outside,od,exact,ed,qt,qd,iters):
    # Inputs are [row,D], [row,1], [tile,row,D], [tile,row,1] etc.
    y=(outside+exact.sum(0))/(od+ed.sum(0))
    total=od+qd.sum(0)
    assert (total>0).all()
    base=(outside+qt.sum(0))/total
    def centroid(n,d):
        return torch.where(d>0,n/d.clamp_min(1.e-100),base)
    first=centroid(outside,od)
    lumped=centroid(qt.sum(0),qd.sum(0))
    direction=lumped-first
    t=((y-first)*direction).sum(1,keepdim=True)/direction.square().sum(1,keepdim=True).clamp_min(1.e-100)
    t=t.clamp(0.,1.)
    coeff=qd/qd.sum(0).clamp_min(1.e-100)
    initial=torch.cat((1.-t,(coeff*t).squeeze(2).T),1)
    # In the zero-coded-tail case the only attainable output is the
    # protected centroid. Co-located duplicate vertices are harmless.
    initial[:,0]+=1.-initial.sum(1)
    initial=initial.clamp_min(0.)
    z=torch.cat((first[:,None,:],centroid(qt,qd).transpose(0,1)),1)
    lo,hi=certificate(z-y[:,None,:],initial,iters)
    upper=(first+t*direction-y).square().sum(1)
    assert (hi<=upper+1.e-13).all()
    return torch.stack((lo.sum(),hi.sum()))
