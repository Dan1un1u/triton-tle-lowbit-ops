"""Optional Down metadata path for the 48-tile stable direct dispatch."""
import torch
import triton
import triton.language as tl
from metadata_kernels import _tile_schedule
import ordered_down as od
import moe_bins

CACHED = {}
N, K, D, G, E = 32768, 8, 2048, 48, 128


@triton.jit
def _plan_clear(counts, starts, stops, owners, total, output,
                CAP:tl.constexpr, BM:tl.constexpr, TILE:tl.constexpr,
                SIZE:tl.constexpr, CLEAR:tl.constexpr):
    pid=tl.program_id(0)
    off=tl.arange(0,CLEAR)
    for block in range(pid,tl.cdiv(SIZE,CLEAR),tl.num_programs(0)):
        ix=block*CLEAR+off
        tl.store(output+ix,0.0,ix<SIZE)
    if pid<tl.cdiv(CAP,TILE):
        _tile_schedule(pid,counts,starts,stops,owners,total,128,CAP,TILE,BM)


def allocate(counts,bm,width=D):
    if width not in (512,D):
        raise ValueError('unsupported accumulator width')
    cap=triton.cdiv(N*K,bm)+E-1
    plan=tuple(torch.empty(n,device=counts.device,dtype=torch.int32) for n in (cap,cap,cap,()))
    acc=torch.empty((N,width),device=counts.device,dtype=torch.float32)
    return plan,acc


def launch(counts,bm,clear,plan,acc):
    cap=plan[0].numel()
    _plan_clear[(triton.cdiv(triton.cdiv(cap,32),48)*48,)](
        counts,*plan,acc,cap,bm,32,acc.numel(),clear,num_warps=4,multibuffer=False)
    return plan,acc


def plan_clear(xs,width=D):
    counts,bm,clear=xs[4],xs[7],xs[8]
    return launch(counts,bm,clear,*allocate(counts,bm,width))


def early(counts,bm,clear,side):
    # All allocations are on the home stream. The eight-band pipeline waits
    # for its side stream after the final activation. Retain every buffer up
    # to that join. The handoff consumes the same counts and tile settings.
    plan,acc=allocate(counts,bm)
    home=torch.npu.current_stream()
    side.wait_stream(home)
    with torch.npu.stream(side):
        launch(counts,bm,clear,plan,acc)
    return counts,bm,clear,plan,acc,home.npu_stream


def parameters(ws):
    addr=ws.data_ptr()
    if addr not in CACHED:
        if addr not in od.EXPONENTS:
            od.EXPONENTS[addr]=(ws,od.base_exponent(float(ws.float().abs().max())))
        q=od.EXPONENTS[addr][1]
        assert 2<=q<=40
        CACHED[addr]=(ws,torch.full((8,),q,dtype=torch.int32,device=ws.device))
    return CACHED[addr][1]


def fold(xs,hist):
    x,_,scales,ws,_,prob,order,_,_=xs
    assert hist.shape==(G,2,E) and hist.dtype==order.dtype==torch.int32
    assert order.numel()==N*K and scales.numel()==N*K and scales.dtype==torch.float32
    assert prob.shape==(N,K) and prob.dtype==torch.bfloat16
    assert all(t.is_contiguous() and t.device==x.device for t in (hist,prob,order,scales))
    rows=torch.empty_like(scales)
    ids=torch.empty((N*K,),device=x.device,dtype=torch.int32)
    inv=torch.empty((N,),device=x.device,dtype=torch.float32)
    moe_bins.invoke("moe_fold","moe_fold_tokens",G,hist,order,scales,prob,parameters(ws),rows,ids,inv)
    return rows,ids,inv


def prepare(xs,hist,ticket=None,*,width=D):
    if ticket is None:
        plan,acc=plan_clear(xs,width)
    elif width!=D:
        raise ValueError('an early ticket owns a full-width buffer')
    else:
        counts,bm,clear,plan,acc,home=ticket
        assert counts.data_ptr()==xs[4].data_ptr() and (bm,clear)==xs[-2:]
        assert home==torch.npu.current_stream().npu_stream
    rows,ids,inv=fold(xs,hist)
    return (xs[0],xs[1],rows,xs[3],plan,ids,acc),inv


def verify_reference(xs, data, inv):
    """Audit only, outside the timed requests. Check every populated lane."""
    from moe_columns import prepare as control
    expected,base_inv=control(xs)
    a,b=data[4],expected[4]
    n=int(b[3].item())
    assert int(a[3].item())==n and 0<n<=a[0].numel()
    for i in range(3):
        assert torch.equal(a[i][:n],b[i][:n]),("plan",i)
    for what,actual,wanted in (("tokens",data[5],expected[5]),("inverse",inv,base_inv),
                               ("coefficients",data[2],expected[2])):
        assert actual.shape==wanted.shape and actual.dtype==wanted.dtype,what
        assert torch.equal(actual.view(torch.int32),wanted.view(torch.int32)),what
    assert float(data[-1].abs().max())==0.
