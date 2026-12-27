"""C149. Time expert graph cuts and full chains on the same sorted routes."""
import torch
import triton
import triton.language as tl
from bench_five import paired
from moe_next import combine, expert, binary_id, routing
from moe_stream import _paired_stream, _tile_experts, expert_row_tiles, _encode_product
from portable.swiglu import _swiglu_round_codes


@triton.jit
def _codes(x, safe, inv):
    est = x * inv
    return _swiglu_round_codes(tl.fma(tl.fma(-est, safe, x), inv, est))


@triton.jit
def _three_panels(X, A, S, ROW: tl.constexpr):
    # Do not pay for 1024 columns when the model has exactly three
    # contiguous groups of 256. All groups share ONE row maximum.
    row = tl.program_id(0) * ROW + tl.arange(0, ROW)
    pos = row[:, None] * 768 + tl.arange(0, 256)[None, :]
    x = tl.load(X+pos).to(tl.float32)
    y = tl.load(X+pos+256).to(tl.float32)
    z = tl.load(X+pos+512).to(tl.float32)
    maximum = tl.max(tl.maximum(tl.abs(x), tl.maximum(tl.abs(y),tl.abs(z))),axis=1)
    step = maximum * (1.0/127.0)
    safe = tl.where(step>0.,step,1.)[:,None]
    inv = 1.0/safe
    tl.store(S+row, step)
    tl.store(A+pos, _codes(x,safe,inv))
    tl.store(A+pos+256, _codes(y,safe,inv))
    tl.store(A+pos+512, _codes(z,safe,inv))


def detail(d, args):
    # gate() is the square entry up to the temporary BF16 panel, including
    # its two tile-map launches. Do not move these costs out of the chain.
    def gate():
        tiles = 65536//128 + 127
        ends, tile_ends = expert_row_tiles(d["counts"],block_m=128)
        owner = torch.empty(tiles,device="cuda",dtype=torch.int32)
        _tile_experts[(triton.cdiv(tiles,16),)](tile_ends, owner,tiles,128,num_warps=4)
        temp = torch.empty((65536,768), device="cuda",dtype=torch.bfloat16)
        _paired_stream[(tiles*12,)](d["x"],d["w"],d["xs"],d["ws"],ends,tile_ends,owner,d["order"],temp,
                                    tiles,1,128,64,2,False,0,num_warps=4,num_stages=1,enable_fp_fusion=False)
        return temp

    def encode(temp,mode,handle=False):
        mid = torch.empty_like(temp,dtype=torch.int8)
        step = torch.empty(65536,device="cuda",dtype=torch.float32)
        opts = dict(num_warps=4,num_stages=1,enable_fp_fusion=False)
        if mode==0:
            kernel = _encode_product[(4096,)](temp,mid,step,65536,16,**opts)
        else:
            kernel = _three_panels[(65536//mode,)](temp,mid,step,mode,**opts)
        return binary_id(kernel) if handle else (mid,step)

    def down(mid,step):
        return expert.indexed_down(mid,d["dw"],step,d["dws"],d["counts"],
                                   tile_m=128,tile_n=128,tile_k=128,warps=8,stages=2)
    def mix(x,inv):
        return combine(x,d["weights"],inv,d["factor"],cols=256)
    def whole(mode):
        inv = torch.empty((65536,),device="cuda",dtype=torch.int32)
        routing._invert_routes[(128,)](d["order"],inv,65536,512,num_warps=4)
        return mix(down(*encode(gate(),mode)),inv)

    temp=gate()
    # 4 rows per 4-wave CTA versus the same 16-row CTA as the control.
    modes=(0,16,4)
    design={str(m):encode(temp,m,True) for m in modes}
    tests={"gate":gate,"down":lambda:down(d["mid"],d["scale"]),
           "merge":lambda:mix(d["down"],d["inverse"])}
    for m in modes:
        tests["encode"+str(m)]=lambda m=m:encode(temp,m)
    cuts,outs=paired(tests,rounds=args.rounds,burst=args.burst)
    assert torch.equal(outs["gate"],temp) and torch.equal(outs["down"],d["down"])
    assert torch.equal(outs["merge"],d["out"])
    for m in modes:
        a,s=outs["encode"+str(m)]
        assert torch.equal(a,d["mid"]) and torch.equal(s,d["scale"])
    whole_time,results=paired({str(m):lambda m=m:whole(m) for m in modes},
                              rounds=args.rounds,burst=args.burst)
    assert all(torch.equal(out,d["out"]) for out in results.values())
    print("expert cuts",cuts["median_us"],"whole",whole_time["median_us"],flush=True)
    return dict(cuts=cuts,full=whole_time,exact=True,binaries=design,step="per-route",bytes=65536*768*3)
