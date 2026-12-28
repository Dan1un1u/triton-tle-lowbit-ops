"""D274. Compare nonlinear rounding on the exact BF16 gate grid, no model outputs."""
import ctypes as ct
from pathlib import Path
import torch
import triton
import triton.language as tl


@triton.jit
def _gate_reference(Gate,Up,Y):
    i=tl.program_id(0)*1024+tl.arange(0,1024)
    g=tl.load(Gate+i).to(tl.float32)
    u=tl.load(Up+i).to(tl.float32)
    tl.store(Y+i,(g*tl.sigmoid(g)*u).to(tl.bfloat16))


def check():
    fn=ct.CDLL(str(Path("down_tail.so").resolve(strict=True))).tail_grid
    fn.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_int,ct.c_void_p]
    fn.restype=ct.c_int
    grid=torch.arange(65536,device="cuda",dtype=torch.int32)
    gate=grid.to(torch.int16).view(torch.bfloat16)
    # Keep all finite BF16 gates within [-128,128], including signed zero.
    valid=torch.isfinite(gate.float())&(gate.float().abs()<=128)
    g=torch.where(valid,gate.float(),0.).bfloat16()
    report={}
    per_input=128
    for lo in (0,32,64,96):
        # All 128 positive significands with a unit exponent. This is a
        # grid screen, not a claim for pathological scale or product ranges.
        mant=(torch.arange(lo,lo+32,device="cuda",dtype=torch.int32)+0x3f80).to(torch.int16)
        u=mant.view(torch.bfloat16).expand(g.numel(),-1).contiguous()
        x=g[:,None].expand_as(u).contiguous()
        ref=torch.empty_like(u)
        _gate_reference[(x.numel()//1024,)](x,u,ref,num_warps=4,enable_fp_fusion=False)
        for mode in (0,2,3,5,6,7):
            actual=torch.empty_like(u)
            status=fn(x.data_ptr(),u.data_ptr(),actual.data_ptr(),u.numel(),mode,
                      torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"tail grid HIP error {status}")
            mismatch=(actual!=ref)&valid[:,None]
            assert torch.isfinite(actual).all()
            err=(actual.float()-ref.float()).abs()
            z=report.setdefault(str(mode),dict(count=0,max_delta=0.,nonzero_codes=0))
            z["count"]+=int(mismatch.sum())
            z["nonzero_codes"]+=int((mismatch&(ref.float().abs()>1.e-20)).sum())
            z["max_delta"]=max(z["max_delta"],float(err.max()))
    return dict(elements=int(valid.sum())*per_input,results=report,
                gate_magnitude_max=128,up_significands=per_input)
