"""CPU unit checks for the post-restoration lower bound. Run in the lab image."""
import torch
from centroid_hull import certificate,row_bounds
from mass_geometry import project


def check():
    torch.set_num_threads(2)
    torch.manual_seed(332)
    torch.set_default_dtype(torch.float64)
    # Interior, outside, nearest endpoint, coincident/vacuous segments.
    v=torch.tensor([[[-2.,0.],[1.,0.]],[[0.,2.],[1.,2.]],[[3.,4.],[6.,7.]],
                    [[3.,4.],[3.,4.]],[[0.,0.],[0.,0.]]])
    w=torch.full((5,2),.5)
    lo,hi=certificate(v,w,32)
    exact=torch.tensor([0.,4.,25.,25.,0.])
    assert ((lo<=exact+1.e-14)&(hi>=exact-1.e-14)).all()
    assert torch.allclose(lo,exact,atol=1e-10) and torch.allclose(hi,exact,atol=1e-10)
    a=torch.randn(96,2,128)
    x=a[:,0]
    d=a[:,1]-x
    best=-((x*d).sum(1)/d.square().sum(1))
    norm=(x+d*best.clamp(0.,1.)[:,None]).square().sum(1)
    l,u=certificate(a,torch.softmax(torch.randn(96,2),1),10)
    assert torch.allclose(l,norm) and torch.allclose(u,norm)
    # A zero-coded first row, a zero-outside second row, random nonzero rows.
    qm=torch.rand(4,22,1)
    em=torch.rand_like(qm)
    od=torch.rand(22,1)
    qm[:,0]=0.
    od[1]=0.
    ref=torch.randn(4,22,128)*em
    cod=torch.randn(4,22,128)*qm
    out=torch.randn(22,128)*od
    low,high=row_bounds(out,od,ref,em,cod,qm,32)
    z=project(out,od,ref.sum(0),em.sum(0),cod.sum(0),qm.sum(0))
    assert low<=high<=z[3]+1e-11 and z[6]==1
    print("PASS: exact line-segment distances, rays, empty and mixed panels")


if __name__=="__main__":
    check()
