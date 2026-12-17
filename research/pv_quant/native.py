"""Spot-check physical PV matmuls; CPU prepares codes and merges device partials."""
import sys
from pathlib import Path
import torch
from screen import F8, run, emit, round_p, fp8, D, M, N

if sys.argv[1] == "910c":
    import torch_npu
else:
    import torch_musa
    import triton
    import triton.language as tl

    @triton.jit
    def page_mm(A, B, C, H: tl.constexpr, I: tl.constexpr):
        page = tl.program_id(0)
        i = tl.program_id(1)*64 + tl.arange(0,64)
        j = tl.arange(0,128)
        k = tl.arange(0,64)
        a = tl.load(A + (page*H+i[:,None])*64 + k[None,:])
        b = tl.load(B + (page*128+j[:,None])*64 + k[None,:])
        z = tl.dot(a,tl.trans(b),out_dtype=tl.int32 if I else tl.float32)
        tl.store(C + (page*H+i[:,None])*128 + j[None,:], z)


    @triton.jit
    def folded_pv(P, B, SV, C, H: tl.constexpr, WIDTH: tl.constexpr):
        page = tl.program_id(0)
        i = tl.program_id(1)*64 + tl.arange(0,64)
        j = tl.arange(0,128)
        k = tl.arange(0,64)
        p = tl.load(P + i[:,None]*WIDTH + page*64 + k[None,:])
        sv = tl.load(SV + page*64 + k)
        x = p * sv[None,:]
        peak = tl.max(x, axis=1)
        step = tl.where(peak > 0, peak/127., 1.)
        f = tl.minimum(x/step[:,None], 127.)
        low = tl.floor(f).to(tl.int32)
        frac = f - low.to(tl.float32)
        up = (frac > 0.5) | ((frac == 0.5) & ((low & 1) != 0))
        code = (low + up.to(tl.int32)).to(tl.int8)
        b = tl.load(B + (page*64+k[:,None])*128 + j[None,:])
        y = tl.dot(code,b,out_dtype=tl.int32)
        tl.store(C + (page*H+i[:,None])*128 + j[None,:],
                 y.to(tl.float32)*step[:,None])


def multiply(a, b, chip):
    if chip == '910c':
        scale = torch.ones(D, device='npu', dtype=torch.float32)
        return torch_npu.npu_quant_matmul(a.npu(), b.npu().transpose(1,2),
                                         scale, output_dtype=torch.int32).cpu()
    integer = a.dtype == torch.int8
    pages, h, k = a.shape
    assert k == 64 and h % 64 == 0
    out = torch.empty(pages,h,D,device='musa',dtype=torch.int32 if integer else torch.float32)
    obj = page_mm[(pages,h//64)](a.musa(),b.musa(),out,h,integer,num_warps=4)
    if not hasattr(multiply, str(a.dtype)):
        import re
        emit('ir', fmt=str(a.dtype), instr=sorted(set(re.findall(
            r'@llvm[.a-zA-Z0-9_]*mma[.a-zA-Z0-9_]*', obj.asm.get('llir','')))))
        setattr(multiply,str(a.dtype),True)
    return out.cpu()


def check(p, v, raw, tile, chip, meta, cache):
    vc, sv = cache
    base = p @ v
    for fmt in (['i8'] if chip == '910c' else ['i8','e4','e5']):
        w = p * sv.T if chip == 's5000' and fmt == 'i8' else p
        pages = N // tile
        t = w.view(len(w), pages, tile)
        cap = 127 if fmt == 'i8' else torch.finfo(F8[fmt]).max
        peak = t.amax(2,keepdim=True)
        step = torch.where(peak > 0, peak/cap, 1.0)
        if fmt == 'i8':
            a = (t / step).round().clamp(0,127).to(torch.int8)
            b = vc.to(torch.int8)
            factor = sv if chip == '910c' else 1.0
            oracle = round_p(w,tile,fmt) @ vc * factor
        else:
            a = (t / step).clamp(0,cap).to(F8[fmt])
            factor = v.abs().amax(0,keepdim=True)/cap
            factor = torch.where(factor > 0, factor, 1.)
            b = (v/factor).clamp(-cap,cap).to(F8[fmt])
            oracle = round_p(w,tile,fmt) @ fp8(v,0,F8[fmt])
        ax = a.transpose(0,1).contiguous()
        bx = b.view(pages,tile,D).transpose(1,2).contiguous()
        partial = multiply(ax,bx,chip).float()
        err = (partial - torch.bmm(ax.float(),bx.transpose(1,2).float())).abs().max().item()
        if fmt == 'i8':
            assert err == 0, err
        y = (partial * step.transpose(0,1)).sum(0) * factor
        l2 = float((y-oracle).norm()/oracle.norm())
        assert l2 < .01, l2
        if fmt == 'i8' and chip == 's5000':
            buf = torch.empty_like(partial,device='musa')
            obj = folded_pv[(pages, len(p)//64)](
                p.contiguous().musa(), b.contiguous().musa(), sv.contiguous().musa(), buf,
                len(p),N,num_warps=4)
            assert 'sqmma.smma' in obj.asm['llir']
            fused = buf.sum(0).cpu()
            fused_l2 = float((fused-oracle).norm()/oracle.norm())
            emit('folded', **meta, L2=fused_l2, vs_float=float((fused-base).norm()/base.norm()))
            assert fused_l2 < .01
        emit('match', **meta, fmt=fmt, L2=l2, partial_abs=err,
             vs_float=float((y-base).norm()/base.norm()))


if __name__ == '__main__':
    c = sys.argv[1]
    files = (['rank0-layer2.pt','rank1-layer2.pt'] if c == '910c' else
             [f'prefill-kv32768-layer{i}.pt' for i in (0,23,47)])
    rows = torch.cat([torch.arange(64)*(M//64),torch.tensor([M-1])])
    def batches(p,v,raw,tile,chip,meta,cache):
        for i in range(0,len(p),64):
            batch = p[i:i+64]
            # Last block uses the final eight rows. Zero padding has no PV contribution.
            batch = torch.nn.functional.pad(batch, (0,0,0,64-len(batch)))
            check(batch, v, raw, tile, chip, dict(meta, start=i//8), cache)
    with torch.inference_mode():
        for f in files:
            run(Path('/fixtures')/f,c,rows,batches)
    emit('done', files=len(files))
