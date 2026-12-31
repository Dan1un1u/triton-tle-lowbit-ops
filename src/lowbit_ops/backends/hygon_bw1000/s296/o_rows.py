"""BW1000 independent O input encoder, with preserved per-token scale.

Only BF16 O inputs enter the reciprocal path. The extremal-scale guard and
two fused corrections are shared with the Q/K/V producer. The lower-cost
one-multiply arm is a local negative control, never a deployment option.
"""
import torch
import triton
import triton.language as tl

from qkv_device import _correct, _encode
from portable.swiglu import _swiglu_round_codes
from quant_attention.tensors import QuantizedRows


@triton.jit
def _o_rows(x, codes, scales, RAW_PEAK: tl.constexpr, CHEAP: tl.constexpr):
    row = tl.program_id(0)
    i = row * 4096 + tl.arange(0, 4096)
    bf = tl.load(x+i)
    y = bf.to(tl.float32)
    if RAW_PEAK:
        # The absolute bit ordering of finite BF16 is monotone.
        code = bf.to(tl.uint16, bitcast=True) & 32767
        a = tl.max(code.to(tl.int32),0)
        maximum = (a << 16).to(tl.float32,bitcast=True)
    else:
        maximum = tl.max(tl.abs(y),0)
    s = tl.where(maximum == 0., 1., maximum * (1.0 / 127.0))
    if (s < 1.504632769052528e-36) | (s > 1.329227995784916e36):
        c = _encode(y, s, True)
    else:
        inv = tl.inline_asm_elementwise("v_rcp_f32 $0, $1", constraints="=v,v",
                                        args=[s], dtype=tl.float32, is_pure=True, pack=1)
        if CHEAP:
            c = _swiglu_round_codes(y*inv)
        else:
            c = _correct(y, s, inv)
    tl.store(codes+i,c)
    tl.store(scales+row,s)


def encode(x, raw_peak=False, warps=4, *, _diagnostic=False, _report=None):
    assert x.ndim==2 and x.shape[1]==4096 and x.dtype==torch.bfloat16
    assert x.is_contiguous() and x.device.type=="cuda" and x.shape[0]>0
    c=torch.empty_like(x,dtype=torch.int8)
    s=torch.empty(x.shape[0],device=x.device,dtype=torch.float32)
    handle=_o_rows[(x.shape[0],)](x,c,s,raw_peak,_diagnostic,num_warps=warps,enable_fp_fusion=False)
    if _report is not None:
        _report(handle)
    return QuantizedRows(c,s,4096,8)
