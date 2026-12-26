"""Non-saturating batch scale invariant. Run on CPU in the lab image."""
import torch
from row_freedom import disjoint


def check():
    torch.manual_seed(2771)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    # A strict crossing forces the entire smaller part of one row to zero.
    x = torch.tensor([[1., 1./512], [1./512, 1.]])
    m = torch.tensor([[.3,.02],[.11,.25]])
    assert disjoint(x,m) == (1,.02)
    assert disjoint(x*torch.tensor([[.01,2.]]),m) == (1,.02)
    # Deliberately excludes the tie, where an RNE-only argument is possible.
    assert disjoint(torch.tensor([[254.,1.],[1.,254.]]),m)==(0,0.)
    # Opposite but structurally zero off-diagonal, hence no positive loss.
    assert disjoint(torch.eye(2),m)==(0,0.)
    tested=0
    for panels in (2,4,8,16,24):
        for n in (1,2,5,13,32,64):
            peak=(torch.rand(panels,n)*-14).exp()
            peak[torch.rand_like(peak)<.16] = 0
            probability=peak/peak.sum(0).clamp_min(1.e-12)
            low,minimum=disjoint(peak,probability)
            for _ in range(96):
                shifted=peak*(torch.randn(1,n)*5).exp()
                gain=127/shifted.amax(1,keepdim=True).clamp_min(1.e-30)
                factor=gain*torch.rand(panels,1)
                vanished=(peak>0)&((shifted*factor).round()==0)
                assert low<=int(vanished.sum())
                assert minimum<=float(probability[vanished].sum())+1.e-12
                tested+=1
    print("ROW_PAIR_CHECK",tested)


if __name__=="__main__":
    check()
