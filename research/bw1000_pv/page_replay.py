"""Four live 32K traces with a replayed suffix in Decode geometry. No changing prompts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from bench_five import paired
from fixtures import encode, layout, request
from moe_next import binary_id
from page_device import CONTROL, issue, load, merge, storage
from qkv_replay import empty_cache
from quant_attention.cache import quantize_token_heads

KEYS = 32896
PLANS = {"baseline": (-1,0), "rebuilt": (0,0), "bank": (1,0), "bank_tail": (1,-1),
         "pack1": (2,1), "pack2": (2,2), "both1": (3,1), "both2": (3,2),
         "row": (2,9), "tail1": (2,11), "tail2": (2,12),
         "bound": (4,2), "broadcast": (5,2), "preload": (6,2), "together": (7,2),
         "bound_tail": (4,12), "broadcast_tail": (5,12),
         "preload_tail": (6,12), "together_tail": (7,12),
         "xor_kv": (8,12), "adjacent_kv": (9,12),
         "duplicate_q": (10,12), "stage_first": (11,12), "stage_first_two": (12,12),
         "adjacent_full": (13,12), "stage_unmasked": (14,12),
         "mask_v": (15,12), "mask_kv": (16,12), "mask_tail": (17,12),
         "triple_max": (18,12), "triple_two": (19,12), "triple_late": (20,12),
         "serial_fetch": (21,12), "serial_mask": (22,12),
         "serial": (23,12), "serial_fence": (24,12),
         "serial_one": (23,11), "contig1": (25,13), "contig2": (26,14),
         "contig_wide": (25,15),
         "serial_adjacent": (27,12), "serial_duo": (28,12),
         "serial_four": (29,12), "serial_rotate": (30,12),
         "serial_stride": (38,12), "serial_poly": (39,12), "serial_transpose": (40,12),
         "flip1": (41,12), "flip2": (42,12), "flip8": (43,12), "flip_xor": (44,12),
         "p127": (31,12), "p127x254": (32,12), "p127x128": (33,12),
         "late254": (34,12), "single256": (35,12), "late256": (36,12), "bias256": (37,12)}

DIGITS = {31:1, 32:254, 33:128, 34:254, 35:256, 36:256, 37:256}
DEFER = frozenset((34,36,37))


def delta(x, ref):
    return float((x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-20))


def reference(q, k, v, valid, mode=0):
    radix = DIGITS.get(mode,0)
    # All INT8 dot products are exact in FP32 for 128 components. Apply
    # token scales before each 64-element softmax, then cast weighted P to FP16.
    qc, qs = encode(q)
    kc, ks = encode(k)
    vc, vs = encode(v)
    raw = torch.bmm(qc.float().view(4,8,128), kc.float().permute(1,2,0))
    scores = raw * ((qs.reshape(4,8,1)*(math.log2(math.e)*128**-.5))*ks.T[:,None])
    scores[:, :, valid:] = -float("inf")
    scores = scores.view(4,8,-1,64).transpose(1,2)
    peak = scores.amax(-1)
    safe = torch.where(peak.isfinite(), peak, 0.)
    prob = torch.exp2(scores-safe[...,None])
    real = (prob * vs.T.reshape(4,-1,1,64))
    value = vc.float().transpose(0,1).reshape(4,-1,64,128)
    if radix:
        assert radix in DIGITS.values()
        # Match the two INT8 products separately. Both dot products fit
        # exactly in FP32. Join in INT32 before restoring the shared scale.
        scale = real.amax(-1,keepdim=True).clamp_min(1e-28)
        target = real * (127./scale)
        if radix==256:
            n = torch.round(real.double() * (127./scale).double() * radix).float()
            coarse = ((n+128) // 256)
            residual = n - 256*coarse
        else:
            coarse = torch.round(target)
            residual = torch.round((target-coarse)*radix) if radix>1 else torch.zeros_like(coarse)
        assert coarse.abs().max()<=127 and residual.max()<=127 and residual.min()>=-128
        first, second = (coarse @ value).int(), (residual @ value).int()
        step=scale * (1./(127*radix))
        if mode in DEFER:
            # Stack the two matrix results and fold page scales into the
            # pair rescaling factors before adding high and low lanes.
            num=torch.cat((first,second),dim=-1).float()
            factor=torch.cat((step*radix,step),dim=-1)
        else:
            num=(first*radix+second).float() * step
    else:
        num = real.half().float() @ value
    # Page-to-pair merge and final pair reduction stay in FP32.
    def combine(high, mass, y, groups, defer=False):
        z = high.view(4,groups,-1,8)
        largest = z.amax(2)
        offset = torch.where(largest.isfinite(), largest, 0.)
        ratio = torch.exp2(z - offset[:,:,None])
        if defer:
            scaled = factor.view(*z.shape,2)*ratio[...,None]
            terms = (y.view(*z.shape,2,128)*scaled[...,None]).sum(2)
            total = terms.sum(-2)
        else:
            total = (y.view(*z.shape,128)*ratio[...,None]).sum(2)
        return largest, (mass.view_as(z)*ratio).sum(2), total
    peak, mass, num = combine(peak,prob.sum(-1),num,257,mode in DEFER)
    _, mass, num = combine(peak,mass,num,1)
    return (num / mass[...,None].clamp_min(1.)).view(1,32,128).bfloat16()


def case(layer, valid, requested):
    q,k,v = request(layer,32768,torch.bfloat16)
    # Last 128 keys are copies of real rows, not generated-token projections.
    # Positions 32769, 32831, 32833 and 32895 cover both partially filled pages.
    k, v = (torch.cat([x,x[-128:]]) for x in (k,v))
    q = q[-1:]
    ref = {r:reference(q,k,v,valid,r) for r in requested}
    query = quantize_token_heads(q)
    (kc,vc), _ = empty_cache(520)
    table = torch.randperm(520, device="cuda", dtype=torch.int32)[None,:]
    ids = table[0,:514].long()
    for data, packed, is_key in [(k,kc,True),(v,vc,False)]:
        code, scale = encode(data)
        packed.codes.index_copy_(0, ids, layout(code,is_key).view(-1,64,4,128))
        packed.scales.index_copy_(0, ids, scale.reshape(-1,64,4))
    length = torch.tensor([valid],device="cuda",dtype=torch.int32)
    return (query,kc,vc,table,length,KEYS),ref


def canonical(buffers, mode):
    y, m, s = buffers
    if mode < 2:
        return buffers
    if mode in (25,26):
        packets = mode-24
        y = y.view(4,32//packets,257,packets,8,4).transpose(1,2).reshape_as(y)
    # [head,split,col,group,row,item] -> [query,split,col,item,group]
    a = y.view(4,257,8,4,8,4).permute(0,4,1,2,5,3).reshape_as(y)
    return (a, *(x.view(4,257,8).transpose(1,2).reshape_as(m) for x in (m,s)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=19)
    parser.add_argument("--burst", type=int, default=6)
    parser.add_argument("--arms", choices=list(PLANS), nargs="+", default=list(PLANS))
    parser.add_argument("--reduction",action="store_true")
    parser.add_argument("--stripe",action="store_true",help="D298 one-wave reduction over 257 fixed page pairs")
    parser.add_argument("--traffic",action="store_true",
                        help="Replay the same page reader with different V offsets and cache working sets")
    parser.add_argument("--order",action="store_true",
                        help="Pair issue-order variants under equal logical rows and different mappings")
    parser.add_argument("--predication", action="store_true",
                        help="Keep scale broadcasts outside the predicate on the same flip8 placement")
    parser.add_argument("--pipeline",action="store_true",
                        help="At fixed flip8 placement, vary the V lead distance and Q-row loads")
    parser.add_argument("--flip", action="store_true",
                        help="Stagger the physical first page inside a fixed pair")
    parser.add_argument("--footprint", action="store_true",
                        help="Study the contribution of a 64 KiB stride and consecutive physical pairs")
    opts = parser.parse_args()
    assert opts.arms[0] == "baseline" and Path("/cases/inputs.json").exists()
    torch.set_num_threads(4)
    torch.cuda.manual_seed(111)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref_lib, lib, sha = load("page_pair.so")
    requested={0} | {PLANS[name][0] for name in opts.arms if PLANS[name][0] in DIGITS}
    cases = [case(l,n,requested) for l,n in zip((0,1,23,47), (32769,32831,32833,32895), strict=True)]
    report = dict(bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"]), binary=sha, complete=False,
                  frozen=hashlib.sha256(Path(CONTROL).read_bytes()).hexdigest(),
                  layers=[0,1,23,47], lengths=[32769,32831,32833,32895],
                  real_prefix=True, replayed_suffix=True, tests={})
    if sum((opts.stripe,opts.reduction,opts.footprint,opts.flip,opts.order,opts.traffic,opts.pipeline,opts.predication))>1:
        raise ValueError("Select exactly one page experiment")
    if opts.stripe:
        import page_stripe
        assert opts.arms==["baseline","flip8"]
        return page_stripe.run(cases,lib,report,opts)
    if opts.reduction:
        import page_merge
        assert opts.arms==["baseline","flip8"]
        return page_merge.run(cases,lib,report,opts)
    if opts.footprint:
        from page_traffic import footprint
        assert not opts.order and not opts.traffic and opts.arms==["baseline","serial"]
        return footprint(cases,lib,report,opts)
    if opts.order or opts.flip or opts.pipeline or opts.predication:
        from page_traffic import compare_order
        assert not opts.traffic and opts.arms==["baseline","serial"]
        return compare_order(cases,lib,report,opts)
    if opts.traffic:
        from page_traffic import run
        assert opts.arms == ["baseline","serial"]
        return run(cases,lib,report,opts)
    # Allocate once, like a graph replay. The full interval includes both kernels.
    work = {m: [storage(KEYS,"cuda") for _ in cases] for m in {PLANS[t][0] for t in opts.arms}}
    outputs = {k: [torch.empty_like(ref[0]) for _,ref in cases] for k in opts.arms}
    def execute(tag, cut, capture_binary=False):
        mode, method = PLANS[tag]
        for j,(data,_) in enumerate(cases):
            buffers = work[mode][j]
            if cut != "merge":
                issue(ref_lib if mode==-1 else lib, mode, *data, buffers)
            if cut != "partial":
                handle = merge(method,buffers,outputs[tag][j])
        if capture_binary:
            return binary_id(handle)
        return tuple(outputs[tag]) if cut!="partial" else tuple(x for pack in work[mode] for x in pack)
    for tag in opts.arms:
        code = execute(tag,"full",True)
        mode, method = PLANS[tag]
        radix=DIGITS.get(mode,0)
        errors = [delta(out,ref[mode if radix else 0]) for out,(_,ref) in zip(outputs[tag],cases,strict=True)]
        same = [delta(y,x) for y,x in zip(outputs[tag],outputs["baseline"],strict=True)]
        partial_match = [all(torch.equal(a,b) for a,b in zip(canonical(buffers,mode),orig,strict=True))
                         for buffers,orig in zip(work[mode],work[-1],strict=True)]
        report["tests"][tag] = dict(mode=mode, merge=method, merge_code=code, exact_partial=partial_match,
                                    same_l2=errors, change_l2=same)
        print(tag, "partial", partial_match, "l2", max(errors), "delta", max(same), flush=True)
        if radix:
            # Numerical screens are never a deployment certificate.
            report["tests"][tag].update(radix=radix,diagnostic=True,
                head_l2=[((out.float()-base.float()).norm(dim=-1)/base.float().norm(
                    dim=-1).clamp_min(1e-20)).view(32).tolist() for out,base in
                    zip(outputs[tag],outputs["baseline"],strict=True)])
            assert all(math.isfinite(u) and u >= 0 for u in same)
            assert all(0 <= u < .01 for u in errors)
        else:
            assert all(0 <= u < .01 for u in errors+same)
    for cut in ("partial","merge","full"):
        unique = {}
        for name in opts.arms:
            mode, method = PLANS[name]
            k = mode if cut=="partial" else (method if cut=="merge" else name)
            unique.setdefault(k,name)
        t, _ = paired({t:(lambda t=t: execute(t,cut)) for t in unique.values()},
                      rounds=opts.rounds,burst=opts.burst)
        report[cut] = t
        print(cut,"us/layer",{k:round(x/len(cases),3) for k,x in t["median_us"].items()},flush=True)
    report["complete"] = True
    Path("page.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
