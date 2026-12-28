"""Three-operation boundary vs a joint QKV producer. Exercise real page strides and graph relocation."""

import argparse
import json
from pathlib import Path

import torch
from bench_five import paired
from moe_next import binary_id
from norm_rope_probe import reference_head
from qkv_device import BATCH, BY_LANE, CORRECT, LAYOUTS, RETAIN, TREES, produce
from quant_attention.cache import view_reserved_kv_page, quantize_token_heads
from backends.hygon_bw1000.qk_norm_rope import normalize_and_rotate_qk
from backends.hygon_bw1000.prefill_qkv import (
    MatrixKeyPages, MatrixValuePages, quantize_prefill_query, write_prefill_kv,
    slot_major_keys, slot_major_values,
)


def empty_cache(pages):
    raw, views = [], []
    for t in (MatrixKeyPages, MatrixValuePages):
        a = torch.zeros((pages, 64, 4, 128), dtype=torch.bfloat16, device="cuda")
        a.view(torch.uint8).fill_(87)
        q = view_reserved_kv_page(a, 8)
        views.append(t(q.codes, q.scales, 128, 8, page_strided=True))
        raw.append(a)
    return views, raw


def dispatch(data, kv, method):
    args, slots = data[:-1], data[-1]
    n = slots.numel()
    if method != "control":
        return produce(*data, *kv, method)
    q, k = normalize_and_rotate_qk(*args, head_tile=4, num_warps=2, round_products=True)
    v = args[0][:, -512:].view(n, 4, 128)
    write_prefill_kv(k.view(n, 4, 128), v, slots, *kv, row_tile=1 if n == 1 else 32,
                     num_warps=2 if n == 1 else 4, value_mmac_layout=True)
    qry = q.view(n, 32, 128)
    return (quantize_token_heads(qry) if n == 1 else quantize_prefill_query(qry, row_tile=32)), None


def reference(data):
    src, qw, kw, pos, cache, qe, ke, slots = data
    cos, sin = cache[pos.long()].float().unsqueeze(1).chunk(2, dim=-1)
    rows = len(slots)
    q = reference_head(src[:, :4096].view(rows, 32, 128), qw, qe, cos, sin, True).view(rows, 32, 128)
    k = reference_head(src[:, 4096:4608].view(rows, 4, 128), kw, ke, cos, sin, True).view(rows, 4, 128)
    v = src[:, 4608:].view(rows, 4, 128)
    def encode(x):
        peak = x.float().abs().amax(dim=-1)
        s = torch.where(peak > 0, peak * (1.0 / 127.0), 1.0)
        return (x.float() / s[..., None]).round().clamp(-127, 127) * s[..., None]
    return [encode(t) for t in (q, k, v)]


def check(data, view, query, ref):
    def l2(y, r):
        return float((y - r).norm().div(r.norm().clamp_min(1e-20)).item())
    def decode(x):
        return x.codes.float() * x.scales[..., None]
    values = [decode(query)] + [
        decode(f(x)).view(-1, 4, 128)[data[-1].long()]
        for f, x in zip((slot_major_keys, slot_major_values), view, strict=True)]
    return {k: l2(a, r) for k, a, r in zip("qkv", values, ref, strict=True)}


def make(n, pages, slot_type, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
    x, qw, kw = sample(n, 5120), sample(128) * .2 + 1, sample(128) * .2 + 1
    x[0, :128] = 0
    x[0, 4096:4224] = 0
    positions = torch.arange(32768 - n, 32768, device="cuda")
    # No need for remote weights in the synthetic screen. Use BF16 NeoX angles.
    theta = 10000000. ** (-torch.arange(64, device="cuda", dtype=torch.float32) / 64)
    angle = torch.arange(32896, device="cuda", dtype=torch.float32)[:, None] * theta
    table = torch.cat((angle.cos(), angle.sin()), dim=1).bfloat16()
    slots = torch.randperm(pages * 64, generator=gen, device="cuda")[:n].to(slot_type)
    return x, qw, kw, positions, table, 1e-6, 1e-6, slots


def isa(kernel):
    import re
    from collections import Counter
    name = next((s for s in ("amdgcn", "asm", "s") if s in kernel.asm), None)
    if name is None:
        return {}
    # Static sites only. Each Q, K or V workgroup runs just its own path.
    raw = kernel.asm[name]
    ops = re.findall(r'^\s*((?:v|s|ds|buffer|flat|global|scratch)_[a-z0-9_]+)\b', raw, re.M)
    return dict(Counter(ops))


def study(data, pages, rounds, batch=False):
    n = len(data[0])
    methods = ["control", "round", *BATCH] if batch else ["control", *LAYOUTS]
    if batch == "reciprocal":
        methods = ["control", "round", "q16_vec2", "q32", *(k for k in CORRECT if not k.startswith(("wide16","dpp16")))]
    if batch == "dpp16":
        methods=["control","round","q32_vec2_rcp","q32_rcp","dpp16","dpp16_register"]
    if batch == "wide16":
        methods = ["control", "round", "q32_vec2_rcp", "q32_rcp", *(k for k in CORRECT if k.startswith("wide16"))]
    if batch == "lanes":
        methods = ["control", "round", "q16_vec2", "q32", *BY_LANE]
    if batch == "trees":
        methods = ["control", "round", "q16_vec2", "q32", *TREES]
    if batch == "retain":
        methods = ["control", "round", "roles", "q32", *RETAIN]
    memories = {name: empty_cache(pages) for name in methods}
    refs = reference(data)
    audit = {}
    handles = {}
    for name in methods:
        views, raw = memories[name]
        q, kernel = dispatch(data, views, name)
        handles[name] = q
        a = check(data, views, q, refs)
        if kernel is not None:
            code = binary_id(kernel)
            if batch:
                code["isa"] = isa(kernel)
            match = all(torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                        for x, y in zip(raw, memories["control"][1], strict=True))
            exact = torch.equal(q.codes, handles["control"].codes) and torch.equal(q.scales, handles["control"].scales)
        else:
            code, match, exact = None, True, True
        audit[name] = dict(implementation_l2=a, query_exact=exact, all_page_bytes_exact=match, binary=code)
    def compute(name):
        q, _ = dispatch(data, memories[name][0], name)
        return q.codes, q.scales
    timing, outputs = paired({m: (lambda m=m: compute(m)) for m in methods},
                             burst=64 if n == 1 else 4, rounds=rounds)
    for m, out in outputs.items():
        assert torch.equal(out[0], handles[m].codes) and torch.equal(out[1], handles[m].scales)
    return dict(rows=n, slot_type=str(data[-1].dtype), pages=pages, times=timing, check=audit)


@torch.no_grad()
def quotient_test():
    from qkv_device import _check_codes
    diff, versus_torch, tried = 0, 0, 0
    # All normal BF16 maxima, both signs of the 1,280 magnitudes below
    # each maximum (including itself). More distant bins round to zero.
    offsets = torch.arange(1280, device="cuda", dtype=torch.int32)
    for section in range(1,255,8):
        peak=torch.arange(128*section,128*min(255,section+8),device="cuda",dtype=torch.int32)
        mag=(peak[:,None]-offsets).clamp_min_(0)
        x=torch.cat((mag,mag|32768),1).to(torch.int16).view(torch.bfloat16)
        step=peak.to(torch.int16).view(torch.bfloat16).float() * (1./127.)
        want=(x.float()/step[:,None]).round().clamp(-127,127).to(torch.int8)
        code=torch.empty_like(want)
        ref=torch.empty_like(want)
        for h in (4,32):
            ker=_check_codes[(len(peak)//h,20)](x,step,ref,code,h,num_warps=2,
                                               num_stages=1,enable_fp_fusion=False)
            tried += code.numel()
            diff += int((code!=ref).sum())
            versus_torch += int((code!=want).sum())
    return dict(elements=tried, changed=diff, pytorch_difference=versus_torch,
                grid=[1,254], codes=1280, widths=[4,32])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages", type=int, required=True, help="Actual physical cache page count")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--batch", action="store_true", help="Q plane grouping study, 8K Prefill only")
    p.add_argument("--retain", action="store_true", help="Preserve the original reduction order")
    p.add_argument("--trees", action="store_true", help="Retain two-element local sums in wider loads")
    p.add_argument("--reciprocal", action="store_true", help="Compare corrected reciprocal and division")
    p.add_argument("--dpp16", action="store_true", help="Keep the original reduction sequence with quad DPP")
    p.add_argument("--wide16", action="store_true", help="Use the linked 16-value thread layout")
    p.add_argument("--lanes", action="store_true", help="Pair-wise split of tile registers")
    p.add_argument("--code-test", action="store_true", help="Exhaust normal BF16 scaling ratios")
    args = p.parse_args()
    if args.code_test:
        grid = quotient_test()
        print("quotients",grid,flush=True)
        Path("code-test.json").write_text(json.dumps(grid,sort_keys=True)+"\n")
        return
    if args.dpp16:
        args.batch = "dpp16"
    if args.wide16:
        args.batch = "wide16"
    if args.lanes:
        args.batch = "lanes"
    if args.reciprocal:
        args.batch = "reciprocal"
    if args.trees:
        args.batch = "trees"
    if args.retain:
        args.batch = "retain"
    assert torch.cuda.device_count() == 1 and args.pages * 64 >= 32896
    torch.set_num_threads(4)
    result = dict(synthetic=True, complete=False, tests=[])
    path = Path("producer.json")
    for n in ((8192,) if args.batch else (1, 8192)):
        for dtype in (torch.int64, torch.int32):
            record = study(make(n, args.pages, dtype, n + 117), args.pages, args.rounds, args.batch)
            print(n, dtype, record["times"]["median_us"],
                  {k: (v["query_exact"], v["all_page_bytes_exact"]) for k, v in record["check"].items()},
                  flush=True)
            result["tests"].append(record)
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    result["complete"] = True
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
