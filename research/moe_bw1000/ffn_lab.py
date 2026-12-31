"""AB/BA graph measurements from the S296 route fixtures. Never publish private tensors."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch

import gate_panel
import moe_replay
import moe_next
from bench_five import paired
import ffn_ops as ops
from ffn_recipe import EXACT,routing,validate_grid
from ffn_isa import inspect


def check(d,ref,got):
    c,s,y,z=got
    rc,rs,ry,rz=ref
    score=dict(code_diff=int((c!=d["mid"]).sum()),scale_diff=int((s!=d["scale"]).sum()),
               down_diff=int((y!=d["down"]).sum()),out_diff=int((z!=d["out"]).sum()),
               product_l2=moe_replay.l2(c.float()*s[:,None],rc.float()*rs[:,None]),
               down_l2=moe_replay.l2(y,ry),output_l2=moe_replay.l2(z,rz))
    score["exact"]=not any(score[n] for n in ("code_diff","scale_diff","down_diff","out_diff"))
    score["ok"]=all(0<=score[n]<.01 for n in ("product_l2","down_l2","output_l2"))
    return score


def benchmark(fns,n,burst):
    a,b=paired(fns,rounds=n,burst=burst)
    del b
    return a


def utilization(counts):
    n=counts.cpu().long()
    result={"distribution":dict(minimum=int(n.min()),maximum=int(n.max()),
                     median=int(n.median()),mean=float(n.float().mean()),
                     p95=float(n.float().quantile(.95)),max_expert_share=float(n.max())/65536)}
    for m in (32,64,128):
        rounded=(n+m-1)//m*m
        result[str(m)]=dict(util=float(n.sum()/rounded.sum()),rows=int(rounded.sum()),
                            empty=int((n==0).sum()),underfilled=int(((n%m)>0).sum()),
                            half_or_less=int((((n%m)>0)&(n%m<=m//2)).sum()))
    return result


def load(path):
    raw=torch.load(path,weights_only=True,map_location="cpu")
    d={k:t.cuda() if isinstance(t,torch.Tensor) else t for k,t in raw.items()}
    assert torch.equal(d["inverse"][d["order"]],torch.arange(65536,device="cuda",dtype=torch.int32))
    exp=torch.repeat_interleave(torch.arange(128,dtype=torch.int32,device="cuda"),d["counts"],
                                output_size=65536)
    d["ids"]=exp[d["inverse"].long()].view(8192,8)
    order,counts=ops.sorting(d["ids"])
    assert torch.equal(order,d["order"]) and torch.equal(counts,d["counts"])
    return d


def oracle(d):
    w=gate_panel.original(d["w"],(16,64))
    assert torch.equal(gate_panel.weight(w,(16,64)),d["w"])
    return moe_replay.oracle(dict(d,w=w))


def one(d,report,args):
    from ffn_recipe import PITCH,DW,COL_GATE,COL_DOWN
    name=d["call"]
    ref=oracle(d)
    stats=dict(site=name,load=utilization(d["counts"]),checks={},first_use_s={},
               tensors={k:dict(dtype=str(v.dtype),shape=list(v.shape),stride=list(v.stride()),
                               logical_bytes=v.numel()*v.element_size())
                        for k,v in d.items() if isinstance(v,torch.Tensor)})
    batches={arm:d for arm in report["arms"]}
    packed={}
    for arm in report["arms"]:
        kernels={}
        if arm in PITCH:
            from ffn_pitch_live import prepare
            batches[arm]=prepare(d,arm,kernels)
        if arm in DW:
            from ffn_dw_live import pack_checked
            mode=DW[arm]
            if mode not in packed:
                torch.cuda.synchronize()
                t=time.perf_counter()
                packed[mode]=pack_checked(d["dw"],mode)
                torch.cuda.synchronize()
                stats.setdefault("pack_check_s",{})[mode]=time.perf_counter()-t
            batches[arm]=dict(batches[arm],dw=packed[mode])
        torch.cuda.synchronize()
        t=time.perf_counter()
        if routing(arm) in ("bucket","bucket_maps"):
            from ffn_candidate import routed
            from ffn_native import bucket_call
            out=routed(batches[arm],arm,d["ids"],kernels,validate=True)
            report["libraries"]["ffn_route"]=bucket_call()[1]
        else:
            out=ops.forward(d,arm,kernels)
        torch.cuda.synchronize()
        stats["first_use_s"][arm]=time.perf_counter()-t
        hashes={k:moe_next.binary_id(h) for k,h in kernels.items()}
        if arm=="s296":
            assert hashes==report["reference"],(hashes,report["reference"])
        assert report["binaries"].setdefault(arm,hashes)==hashes
        if arm in COL_GATE or arm in COL_DOWN:
            part_key="gate" if arm in COL_GATE else "down"
            scheme,direct=(COL_GATE if arm in COL_GATE else COL_DOWN)[arm]
            cert=kernels[part_key].col_receipt
            assert cert["scheme"]==scheme
            assert cert["direct" if direct else "unchanged"]==hashes[part_key]["sha256"]
            assert report.setdefault("col_"+part_key,{}).setdefault(str(scheme),cert)==cert
        if arm=="p_duet":
            rec=kernels["down"].down_issue
            assert report.setdefault("down_issue",rec)==rec
            assert rec["after"]==hashes["down"]["sha256"]
            if args.encode_schedule:
                from ffn_encoder_live import validate
                validate(report)
        if arm in ("p_issue","p_duet"):
            cert=kernels["gate"].issue_record
            assert report.setdefault("gate_issue",cert)==cert
            assert cert["after"]==hashes["gate"]["sha256"]
        for tag,handle in kernels.items():
            digest=hashes[tag]["sha256"]
            if digest not in report["isa"]: report["isa"][digest]=inspect(handle)
        score=check(d,ref,out)
        stats["checks"][arm]=score
        print("verify",name,arm,score,flush=True)
        assert score["ok"] and score["exact"],score
        del out
    del ref
    meta=ops.maps(d["counts"])
    h=ops.gate(d,meta)
    part={
        "sort":lambda:ops.sorting(d["ids"]),
        "invert":lambda:ops.invert(d["order"]),
        "maps":lambda:ops.maps(d["counts"]),
        "gate_swiglu":lambda:ops.gate(d,meta),
        "encode":lambda:ops.encode(h),
        "down":lambda:ops.down(d["mid"],d["scale"],d["dw"],d["dws"],meta),
        "mix":lambda:ops.merge(d["down"],d["weights"],d["inverse"],d["factor"]),
    }
    for arm in report["arms"]:
        if arm in ("bucket","bucket_maps"):
            from ffn_native import bucket
            part[arm]=lambda a=arm:bucket(d["ids"],a=="bucket_maps")
        if arm in EXACT:
            from ffn_candidate import project,restore,mapped
            # Count every intermediate BF16 element, not only rounded codes.
            lm=mapped(meta,arm)
            trial_gate=project(batches[arm],lm,arm)
            assert torch.equal(trial_gate.view(torch.int16),h.view(torch.int16))
            assert torch.isfinite(trial_gate).all()
            stats["checks"][arm]["gate_bits"]=trial_gate.numel()
            del trial_gate
            part["gate_"+arm]=lambda a=arm,j=lm:project(batches[a],j,a)
            if arm=="p_duet" and args.encode_schedule:
                from ffn_encoder_live import encode as stored
                part["encode_p_duet"]=lambda:stored(h,"p_duet")
            part["down_"+arm]=lambda a=arm,j=lm:restore(d["mid"],d["scale"],batches[a]["dw"],d["dws"],j,a)
            from ffn_native import bucket
            from ffn_recipe import layout
            kind=layout(arm,True)
            part["bucket_"+str(kind)]=lambda k=kind:bucket(d["ids"],k)
    if args.parts:
        mem={}
        for k,fn in part.items():
            warm=fn()
            del warm
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            tmp=fn()
            torch.cuda.synchronize()
            mem[k]=dict(returned=torch.cuda.memory_allocated()-base,
                        peak=torch.cuda.max_memory_allocated()-base)
            del tmp
        stats["alloc_bytes"]=mem
        stats["parts"]=benchmark(part,report["rounds"],args.burst)
        print("parts",name,stats["parts"]["median_us"],flush=True)
    if args.vendor or args.vendor_solution:
        from ffn_vendor import compare
        stats["vendor"]=compare(d,report["rounds"],args.burst,report["arms"],args.vendor_solution,
                                args.materialized,batches,args.activation_cost,args.public_step,args.public_lanes,
                                args.pin_product,args.public_wave,args.external_restore)
    if args.boundary:
        from ffn_boundary import trial
        trial(d,report,stats,args)
    fns={arm:lambda a=arm:ops.forward(batches[a],a) for arm in report["arms"]}
    stats["experts"],outputs=paired(fns,rounds=report["rounds"],burst=args.burst)
    for arm,(c,s,_,z) in outputs.items():
        assert torch.equal(z,d["out"]) and torch.equal(c,d["mid"]) and torch.equal(s,d["scale"]),arm
    del outputs
    print("experts",name,stats["experts"]["median_us"],flush=True)
    with_sort={arm:lambda a=arm:ops.full(batches[a],a,d["ids"]) for arm in report["arms"]}
    stats["from_topk"],outputs=paired(with_sort,rounds=report["rounds"],burst=args.burst)
    for arm,z in outputs.items(): assert torch.equal(z,d["out"]),arm
    stats["timed_output_exact"]=True
    del outputs
    print("from_topk",name,stats["from_topk"]["median_us"],flush=True)
    if "p_top8" in batches:
        from ffn_selection import matched
        matched(d,report,stats,batches,args.burst)
    return stats


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burst",type=int,default=3)
    parser.add_argument("--parts",action="store_true")
    parser.add_argument("--boundary",action="store_true")
    parser.add_argument("--stagger",action="store_true")
    parser.add_argument("--locality",action="store_true",help="Diagnostic address permutations only")
    parser.add_argument("--residency",action="store_true",help="Limit workgroups using unused dynamic LDS")
    parser.add_argument("--bracket",help="Profile CTA time intervals and perturb the same-code LDS budget")
    parser.add_argument("--packets",action="store_true",help="Packed expert owner, base row and tail extent")
    parser.add_argument("--rounding",action="store_true",help="Evaluate finite BF16 and reciprocal lowering")
    parser.add_argument("--repair",action="store_true",help="Also validate subnormal reciprocals")
    parser.add_argument("--epilogue",action="store_true",help="Evaluate exact Down restoration and stores")
    parser.add_argument("--sink",action="store_true",help="Bound epilogue costs by controlled sinks")
    v=parser.add_mutually_exclusive_group()
    v.add_argument("--vendor",action="store_true",help="Unshuffled image default, diagnostic only")
    v.add_argument("--vendor-solution",choices=["13001+23001","13000+23001"],
                   help="AITER shuffled W16A16 kernels using the official image layout")
    parser.add_argument("--pmc",action="store_true")
    parser.add_argument("--full-rows",action="store_true",help="One 64-row owner for all six product sections")
    parser.add_argument("--edge-pmc",action="store_true",help="Post RMSNorm, full row quantization and next-norm join")
    parser.add_argument("--message-pmc",action="store_true",help="M168 counter replay for the full Down message")
    parser.add_argument("--bucket-pmc",action="store_true",help="Stable ordering, cold and hot buffer counters")
    parser.add_argument("--compiler-pair",action="store_true",help="Compile identical TTIR via project and image HCU plugins")
    parser.add_argument("--exchange-ir",action="store_true",help="Time all four HCU TTGIR producer and consumer combinations")
    parser.add_argument("--map-ir",action="store_true",help="Controlled HCU wave layout or shared-memory phase change")
    parser.add_argument("--cta-order",action="store_true",help="Change CTA order at identical code and work")
    parser.add_argument("--compiler-arm",choices=("pd16","p_u0","p_u1","p_u2"),default="pd16")
    parser.add_argument("--lead-ir",action="store_true",help="Advance reads in registers, holding LDS depth fixed")
    parser.add_argument("--stretch-ir",action="store_true",help="Repeat MMAC in the same projection, compensating static scales")
    parser.add_argument("--issue-ir",action="store_true",help="Shift the overlap of LDS traffic and the last 8 MMACs within the main K64 loop")
    parser.add_argument("--bank-ir",action="store_true",help="M178. Prefetch a second K64 panel with explicit register budgets")
    parser.add_argument("--publish-ir",action="store_true",help="M189. Separate DS read order from K64 lookahead and end-of-loop issue")
    parser.add_argument("--carry-ir",action="store_true",help="M193. Rotate register-only dots into next LDS read group")
    parser.add_argument("--depth-ir",action="store_true",help="M198. Separate issue distance from live registers and loop size")
    parser.add_argument("--slice-ir",action="store_true",help="M199. Alternate two X panels within unchanged 32 KiB LDS")
    parser.add_argument("--pages-ir",action="store_true",help="M204. Two 24 KiB LDS pages and a single steady-state barrier")
    parser.add_argument("--rotor-ir",action="store_true",help="M206. Rotate two 16 KiB regions through W, X+X, W")
    from ffn_hcu_map import STUDIES
    parser.add_argument("--lds-study",choices=STUDIES,help="Controlled changes to both complete projection loops")
    parser.add_argument("--flat-ir",action="store_true",help="M214. Separate loop overhead from activation and weight address updates")
    parser.add_argument("--prescale-ir",action="store_true",help="M207. Move scale loads while retaining the two-slot instruction stream")
    parser.add_argument("--roof",action="store_true")
    parser.add_argument("--decode",action="store_true")
    parser.add_argument("--rank-schedule",action="store_true")
    parser.add_argument("--decode-chain",action="store_true",help="Factorial Decode composition")
    parser.add_argument("--router",action="store_true",help="Interleave Router reads with residual and Norm")
    parser.add_argument("--tails",action="store_true")
    parser.add_argument("--tail-width",action="store_true")
    parser.add_argument("--code-layout",action="store_true")
    parser.add_argument("--gate-layout",action="store_true")
    parser.add_argument("--alignment",action="store_true",help="Probe equal-address Gate loads")
    parser.add_argument("--orientation",action="store_true")
    parser.add_argument("--priority",action="store_true",help="Same K64 inputs, matched vs changed issue schedule")
    parser.add_argument("--columns",action="store_true",help="Overlap a complete weighted prefix and the second Down column range")
    parser.add_argument("--stripe-out",action="store_true",help="Change only the 4 KiB Down output row mapping")
    parser.add_argument("--overlap",type=int,choices=(192,288,384),
                        help="Split by expert tile for a stream overlap diagnostic")
    parser.add_argument("--phase",action="store_true",help="Keep 64B alignment while staggering expert K reads")
    parser.add_argument("--window",type=int,choices=[0,60,61,62,63],
                        help="CTA grouping for row Gate (0) or a packed Down panel")
    parser.add_argument("--restore4",type=int,choices=[60,61,62,63])
    parser.add_argument("--tail-pmc",type=int,choices=(*range(60,80),164),
                        help="Add the selected packed Down mode to the same four DTK replay cases")
    parser.add_argument("--siblings",action="store_true")
    parser.add_argument("--radix",action="store_true",help="Diagnostic integer group accumulation")
    parser.add_argument("--delta",action="store_true",help="Exact INT8 handoff using 12-bit wires")
    parser.add_argument("--messages",action="store_true",help="Verify fixed and bounded local peaks")
    parser.add_argument("--peak-message",action="store_true",help="Include the cost of sending a local peak")
    parser.add_argument("--full-peak-message",action="store_true",help="Check the full completion domain too")
    parser.add_argument("--quarter-dw",action="store_true")
    parser.add_argument("--packet64",action="store_true")
    parser.add_argument("--compact-tail",action="store_true")
    parser.add_argument("--defer-routes",action="store_true",help="M176 publish a subset of the tree for the next hidden kernel")
    parser.add_argument("--scatter-tail",action="store_true")
    parser.add_argument("--phase-tail",action="store_true",help="Factorial address rotation on the Decode Down consumer")
    parser.add_argument("--balance-tail",action="store_true",help="Measure half, three-quarter and balanced Decode panels")
    parser.add_argument("--read-floor",action="store_true",help="Measure the same real expert selection with reads and checksums")
    parser.add_argument("--decode-capacity",action="store_true",help="Measure residency sensitivity of selected_mv and tail16")
    parser.add_argument("--schedule-tail",action="store_true",help="Move the routing probability read ahead of the DOT4 tree")
    parser.add_argument("--forward-product",action="store_true",help="Evaluate a BF16 SwiGLU product handoff between the selected experts")
    parser.add_argument("--device-choice",action="store_true",help="M195. Same-graph Gate/Tail control")
    parser.add_argument("--quad-tail",type=int,choices=range(60,64),
                        help="Ablate four-lane broadcast at fixed K64 panel layout")
    parser.add_argument("--after-moe",action="store_true",help="Decode residual and next hidden projection")
    parser.add_argument("--hidden-slots",action="store_true",help="Perturb one address within a hidden activation page")
    parser.add_argument("--sectors",action="store_true",help="Match tail lanes to a Prefill 128-byte panel")
    parser.add_argument("--cohort",action="store_true",help="Change owners between peak reduction and GEMV")
    parser.add_argument("--known-scale",action="store_true",help="Ineligible projection with a recorded future row scale")
    parser.add_argument("--consumer-quant",action="store_true",help="M205. Separate a Down-side quantizer from free-scale bounds")
    parser.add_argument("--distributed-encode",action="store_true",help="M210. Delayed whole-row consumers with bounded drain")
    parser.add_argument("--peak-carry",choices=("oracle","real","owner","residency"),
                        help="M217/218/221. Scale oracle, bounded carry or single-CTA packed BF16")
    parser.add_argument("--self-read",action="store_true",help="M212. Reuse local matrix fragments after publication")
    parser.add_argument("--lane-store",action="store_true",help="M213. Separate memory and LDS order for self reads")
    parser.add_argument("--coop",action="store_true",help="Numerical and speed probes only")
    parser.add_argument("--square",nargs="+",type=int,help="Isolate native MMAC variants")
    parser.add_argument("--side",nargs="+",help="Wave-private register and LDS operand experiments")
    parser.add_argument("--balance",action="store_true",help="Reorder expert descriptors with identical executable code")
    parser.add_argument("--partial",action="store_true",help="Compare inline and concurrent expert tail handling")
    parser.add_argument("--slices",action="store_true",help="Change encoded product layout before Down")
    parser.add_argument("--retire",action="store_true",help="Whole-row encode by last completing producer")
    parser.add_argument("--stages",action="store_true",help="Matched register, LDS and cache MMAC diagnostic")
    parser.add_argument("--width",action="store_true",help="Coalesce full rows without increasing padding")
    parser.add_argument("--xpanel",action="store_true",help="Token and K blocking on activation reads including re-layout")
    parser.add_argument("--dwpanel",action="store_true",help="Down lane and persistent weight layouts, measured with merge")
    parser.add_argument("--halves",action="store_true",help="Wide Down with independent staging width")
    parser.add_argument("--one-scale",action="store_true",help="Project all six pairs inside a CTA, then encode once")
    parser.add_argument("--pitch",action="store_true",help="RMSNorm with padded INT8 output for expert loads")
    parser.add_argument("--place",action="store_true",help="Physical layout between Down and next layer")
    parser.add_argument("--shared-dw",action="store_true",help="One physical Down panel for both phases")
    parser.add_argument("--interleave",action="store_true",help="Place INT8 producer and independent projection CTAs in one grid")
    parser.add_argument("--result-bits",action="store_true",help="Diagnostic Down storage format ablation, separate numeric contract")
    parser.add_argument("--fragments",action="store_true",help="Larger fragments for higher LDS arithmetic intensity")
    parser.add_argument("--sigmoid",action="store_true",help="Grid-verified power-of-two transformed sigmoid")
    parser.add_argument("--prefill-router",action="store_true",help="Exact BF16 Router on post-norm states including TopK")
    parser.add_argument("--post",action="store_true",help="Post-Attention through selection using the extra --trace-post capture")
    parser.add_argument("--materialized",action="store_true",help="With --vendor-solution, check FP16 endpoints for optimized independent ops")
    parser.add_argument("--activation-cost",action="store_true")
    parser.add_argument("--public-step",action="store_true")
    parser.add_argument("--public-wave",action="store_true",help="M244 wave-owned external rounded product")
    parser.add_argument("--external-restore",choices=("combined_four","direct_four","affine_mix_four","direct_mix_four"),
                        help="Compare one frozen FP16-wave endpoint with AITER and the historical Triton control")
    parser.add_argument("--pin-product",action="store_true",help="M228b audit final SwiGLU multiply precision")
    parser.add_argument("--public-lanes",action="store_true",help="Compare two read widths per lane on the restored FP16 endpoint")
    parser.add_argument("--top-eight",action="store_true",help="M141 exact TopK and stable histograms")
    parser.add_argument("--grid-budget",action="store_true",help="M142 Decode norm grid dependency probe")
    parser.add_argument("--fanout-cost",action="store_true",help="M145 same issued work, equal-content expert panels")
    parser.add_argument("--reduction-tree",action="store_true",help="M147 distinguish addressing from FP32 order")
    parser.add_argument("--return-screen",action="store_true",help="M159 Down-to-merge transport accuracy only")
    parser.add_argument("--transport",action="store_true",help="M160 actual Down publication and merge ablation")
    parser.add_argument("--escape",action="store_true",help="M175 lossless BF16 Down exponent escape bytes")
    parser.add_argument("--relative",action="store_true",help="M177 12-bit Down messages using the pre-existing activation scale")
    parser.add_argument("--continuous",action="store_true",help="M179 compare direct encoding with a rounded BF16 bridge")
    parser.add_argument("--e4m5",action="store_true",help="M181 read activation scales in the receiver, 10-bit messages")
    parser.add_argument("--distribute-tail",action="store_true",help="M250 increase the 13/164 workgroup grid or wave count")
    parser.add_argument("--step-tail",action="store_true",help="M225 shared bias in the actual 128-consumer Decode handoff")
    parser.add_argument("--column-owner",action="store_true",help="M229 four waves with unique weight ownership")
    parser.add_argument("--wave-area",action="store_true",help="M247 estimate the average number of waves in flight")
    parser.add_argument("--wave-pmc",type=int,choices=(0,60,120),help="M263 pair identical objects with different launch allocations")
    parser.add_argument("--wave-limit",action="store_true",help="M246 constrain the three row programs with the same ELF")
    parser.add_argument("--joint-read",action="store_true",help="M259 Down to joint residual and next normalization")
    parser.add_argument("--row-knee",action="store_true",help="M254 match LDS and arithmetic on post and joint")
    parser.add_argument("--norm-exit",action="store_true",help="M242 paired RMSNorm boundaries")
    parser.add_argument("--lane-packet",action="store_true",help="M256 compare 96-bit intra-lane and 192-bit paired messages")
    parser.add_argument("--packet-producer",action="store_true",help="M249 full 12 bit Gate handoff")
    parser.add_argument("--word-distance",action="store_true",help="M238 12-bit BF16-to-dynamic-INT8 consumer")
    parser.add_argument("--encode-depth",action="store_true",help="M236 same ELF and pointers, cap resident workgroups")
    parser.add_argument("--step-grid",action="store_true",help="M222 BF16 rows with the stored S296 scale")
    parser.add_argument("--ratio-grid",action="store_true",help="M163 verify integer codes over the BF16 exponent range")
    parser.add_argument("--row-receive",action="store_true",help="M161 unroll the return consumer only")
    parser.add_argument("--direct-peak",action="store_true",help="M164 bitwise quotient and direct ratio pairs")
    parser.add_argument("--lane-transport",action="store_true",help="M165 one four-way message per MMAC row owner")
    parser.add_argument("--fractional-steps",action="store_true",help="M166 three-bit significand scales for lane groups")
    parser.add_argument("--publish-width",action="store_true",help="M167 delay conversion to output layout")
    parser.add_argument("--stripe",action="store_true",help="Check gfx936 direct-to-LDS word order and red zones")
    parser.add_argument("--force-full",action="store_true",help="Identical executable with and without padded dots")
    parser.add_argument("--compress",action="store_true",help="Changed post-Down compression, diagnostic only")
    parser.add_argument("--pipeline",nargs="+",help="Hold 128x128 and test register lookahead and unrolling")
    parser.add_argument("--graph-ops",action="store_true",help="Check isolated reversible HIP graph kernel selection")
    parser.add_argument("--compiler",nargs="+",help="Compare compiler scheduling on frozen JIT sources")
    from ffn_issue_live import OPTIONS_BY_KEY as gate_schedules
    from ffn_duet_live import OPTIONS_BY_KEY as down_schedules
    parser.add_argument("--gate-schedule",choices=tuple(gate_schedules))
    parser.add_argument("--encode-schedule",choices=("guarded",))
    from ffn_budget import POLICIES
    parser.add_argument("--wave-budget",choices=POLICIES[1:])
    parser.add_argument("--down-schedule",choices=tuple(down_schedules),help="Audited p_duet Down schedule for this lab")
    args=parser.parse_args()
    if args.tail_pmc: assert args.decode and args.pmc
    if args.sectors: assert args.decode and args.shared_dw
    if args.cohort: assert args.decode and args.shared_dw and not args.sectors
    if args.compact_tail: assert args.decode and args.shared_dw and not (args.sectors or args.cohort)
    if args.quad_tail: assert args.compact_tail
    if args.scatter_tail: assert args.compact_tail and not args.quad_tail
    if args.phase_tail: assert args.compact_tail and not (args.quad_tail or args.scatter_tail)
    if args.balance_tail: assert args.compact_tail and not (args.quad_tail or args.scatter_tail or args.phase_tail)
    if args.read_floor: assert args.compact_tail and not (args.quad_tail or args.scatter_tail or args.phase_tail or args.balance_tail)
    if args.decode_capacity: assert args.compact_tail and not (args.quad_tail or args.scatter_tail or args.phase_tail or args.balance_tail or args.read_floor)
    if args.schedule_tail: assert args.compact_tail and not (args.quad_tail or args.scatter_tail or args.phase_tail or args.balance_tail or args.read_floor or args.decode_capacity)
    if args.forward_product: assert args.compact_tail and not (args.quad_tail or args.scatter_tail or args.phase_tail or args.balance_tail or args.read_floor or args.decode_capacity or args.schedule_tail)
    if args.defer_routes: assert args.compact_tail and not (args.quad_tail or args.scatter_tail or args.phase_tail or args.balance_tail or args.read_floor or args.decode_capacity or args.schedule_tail or args.forward_product)
    if args.compiler_arm!="pd16": assert args.compiler_pair
    if args.exchange_ir: assert args.compiler_pair
    if args.lead_ir: assert args.map_ir and args.compiler_pair
    if args.row_receive: assert args.transport
    if args.escape: assert args.transport and not (args.row_receive or args.lane_transport or args.direct_peak)
    if args.relative: assert args.transport and not (args.row_receive or args.lane_transport or args.direct_peak or args.escape)
    if args.continuous: assert args.transport and not (args.relative or args.row_receive or args.lane_transport or args.direct_peak or args.escape)
    if args.e4m5: assert args.transport and not (args.continuous or args.relative or args.row_receive or args.lane_transport or args.direct_peak or args.escape)
    if args.direct_peak: assert args.transport
    if args.lane_transport: assert args.transport and not args.direct_peak and not args.row_receive
    if args.fractional_steps: assert args.lane_transport
    if args.publish_width: assert args.fractional_steps
    if args.message_pmc: assert args.pmc and not (args.edge_pmc or args.transport or args.decode or args.map_ir)
    if args.stretch_ir: assert args.map_ir and args.compiler_pair and not args.lead_ir
    if args.issue_ir: assert args.map_ir and args.compiler_pair and not (args.lead_ir or args.stretch_ir)
    if args.bank_ir:
        assert args.map_ir and not (args.lead_ir or args.stretch_ir or args.issue_ir)
        assert args.compiler_pair or (args.pmc and any((args.depth_ir,args.slice_ir,args.pages_ir,
                                                      args.rotor_ir,args.prescale_ir,args.flat_ir,args.lds_study)) and not args.edge_pmc)
    if args.publish_ir: assert args.bank_ir
    if args.carry_ir: assert args.bank_ir and not args.publish_ir
    if args.depth_ir: assert args.bank_ir and not (args.publish_ir or args.carry_ir)
    if args.slice_ir: assert args.bank_ir and not (args.publish_ir or args.carry_ir or args.depth_ir)
    if args.pages_ir: assert args.bank_ir and not (args.publish_ir or args.carry_ir or args.depth_ir or args.slice_ir)
    if args.rotor_ir: assert args.bank_ir and not (args.publish_ir or args.carry_ir or args.depth_ir or args.slice_ir or args.pages_ir)
    if args.lds_study:
        assert args.bank_ir and not any((args.publish_ir,args.carry_ir,args.depth_ir,args.slice_ir,
                                         args.pages_ir,args.rotor_ir,args.prescale_ir,args.flat_ir))
    if args.flat_ir: assert args.bank_ir and not any((args.publish_ir,args.carry_ir,args.depth_ir,
                                                    args.slice_ir,args.pages_ir,args.rotor_ir,args.prescale_ir))
    if args.prescale_ir: assert args.bank_ir and not any((args.publish_ir,args.carry_ir,args.depth_ir,
                                                        args.slice_ir,args.pages_ir,args.rotor_ir))
    if args.distribute_tail:
        assert args.forward_product and not (args.pmc or args.device_choice or args.schedule_tail or args.step_tail)
    if args.step_tail: assert args.forward_product and not (args.pmc or args.device_choice or args.schedule_tail)
    if args.device_choice: assert args.forward_product and not args.schedule_tail
    if args.map_ir:
        assert args.compiler_pair!=args.pmc and not args.exchange_ir and not args.decode
        if args.compiler_pair: assert args.compiler_arm=="p_u1"
    if args.materialized: assert args.vendor_solution
    if args.activation_cost or args.public_step: assert args.materialized
    if args.public_lanes: assert args.public_step
    if args.pin_product: assert args.public_step and not args.public_lanes
    if args.public_wave: assert args.public_step and not (args.public_lanes or args.pin_product)
    if args.external_restore:assert args.materialized and args.vendor_solution and not args.public_step
    assert __debug__ and torch.cuda.device_count()==1
    torch.set_num_threads(4)
    plan=json.loads(Path("ffn-plan.json").read_bytes())
    assert plan["task"]=="lab" and plan["arms"][0]=="s296"
    if args.gate_schedule:
        import ffn_issue_live
        assert plan["arms"][-1] in ("p_issue","p_duet") and not args.decode
        ffn_issue_live.select(args.gate_schedule)
    if args.down_schedule:
        import ffn_duet_live
        assert plan["arms"][-1]=="p_duet" and not args.decode
        ffn_duet_live.select(args.down_schedule)
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in plan["overlay"].items())
    cases=Path("/cases")
    raw=(cases/"index.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==plan["index"]
    info=json.loads(raw)
    assert info["profile"]=="s296" and info["reference"]==plan["ref"]["source"]
    card=torch.cuda.get_device_properties(0)
    cap={k:getattr(card,k,None) for k in ("name","gcnArchName","multi_processor_count",
         "total_memory","warp_size","max_threads_per_multi_processor","L2_cache_size","shared_memory_per_block")}
    print("device",cap,flush=True)
    report=dict(verified=False,reference=info["stamps"],arms=plan["arms"],ref=info["reference"],
                contracts=plan["overlay"],device=cap,rounds=plan["rounds"],index=plan["index"],
                tests=[],isa={},binaries={},libraries={},study=plan["study"]["source"],
                bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"]))
    counts=torch.load(cases/"counts.pt",weights_only=True,map_location="cpu")
    report["model_load"]=utilization(counts)
    paths=sorted(cases.glob("block*-layer*.pt"))
    assert len(paths)==4 and plan["rounds"]>=3 and args.burst>=1
    if args.peak_message or args.full_peak_message:
        from ffn_peak_message import measure
        return measure(report["reference"]["encode"],full=args.full_peak_message)
    if args.messages:
        from ffn_deferred import measure
        return measure(report["reference"]["encode"])
    if args.full_rows:
        assert not (args.decode or args.pmc or args.transport)
        from ffn_rows_study import study
        return study(paths,report,args,load,oracle,check)
    if args.top_eight:
        from ffn_selection import study
        return study(paths,report,args,load)
    if args.grid_budget:
        from ffn_grid_study import study
        return study(report)
    if args.fanout_cost:
        from ffn_fanout import study
        return study(paths,report,args,load)
    if args.reduction_tree:
        from ffn_tree_device import study
        return study(paths,report,args,load)
    if args.return_screen:
        from ffn_return import study
        return study(paths,report,args,load)
    if args.transport:
        from ffn_return_test import study
        return study(paths,report,args,load)
    if args.column_owner:
        from ffn_column_owner import study
        return study(paths,report,args,load,oracle,check)
    if args.wave_area:
        assert args.wave_pmc is None
        from ffn_wave_area import study
        return study(paths,report,args,load,oracle,check)
    if args.wave_pmc is not None:
        from ffn_reduction_pmc import study
        return study(paths,report,args,load,oracle,check)
    if args.wave_limit:
        from ffn_occupancy import study
        return study(paths,report,args,load,oracle,check)
    if args.joint_read:
        from ffn_joint_device import study
        return study(paths,report,args,load)
    if args.row_knee:
        from ffn_knee import study
        return study(paths,report,args,load)
    if args.norm_exit:
        from ffn_norm_exit import study
        return study(paths,report,args,load)
    if args.packet_producer or args.lane_packet:
        assert args.packet_producer != args.lane_packet
        from ffn_producer_device import study
        return study(paths,report,args,load,oracle,check)
    if args.word_distance:
        from ffn_distance_device import study
        return study(paths,report,args,load)
    if args.encode_depth:
        from ffn_encode_depth import study
        return study(paths,report,args,load)
    if args.step_grid:
        from ffn_step_device import study
        return study(paths,report,args,load,oracle,check)
    if args.ratio_grid:
        from ffn_ratio_device import study
        return study(report)
    if any(arm in EXACT and EXACT[arm][0]>=0 for arm in report["arms"]):
        import ffn_round
        inv_table=ffn_round.exhaustive(report,range(12,17) if args.sigmoid else ())
        from ffn_issue_live import JOINT
        if args.lds_study in ("signed","blend","hints") or args.gate_schedule in JOINT:
            from ffn_signed_grid import audit
            report["signed_inverse"]=audit(inv_table)
        del inv_table
        if args.encode_schedule:
            assert not args.decode and not args.compiler_pair
            from ffn_encoder_live import lab as admit_guarded
            admit_guarded(report)
        if args.wave_budget:
            from ffn_budget import Session,expected
            assert args.encode_schedule=="guarded" and report["arms"][-1]=="p_duet"
            assert args.pmc or args.boundary
            budget=Session(expected(args.wave_budget),True)
        for name in report["arms"]: validate_grid(name,report)
    if args.bucket_pmc:
        from ffn_route_pmc import study
        study(paths,report,args,load)
        return
    if args.cta_order:
        from ffn_cta_order import study
        study(paths,report,args,load,oracle,check)
        return
    if args.compiler_pair:
        from ffn_compiler_ab import study
        study(paths,report,args,load,oracle,check)
        return
    if args.hidden_slots:
        from ffn_hidden_slots import study
        study(cases,report,args)
        return
    if args.after_moe:
        from ffn_after_moe import study
        study(cases,report,args)
        return
    if args.quarter_dw or args.packet64:
        from ffn_quarter_dw import study
        study(paths,report,args,load,oracle,check)
        return
    if args.delta:
        from ffn_delta import study
        study(paths,report,args,load,oracle,check)
        return
    if args.radix:
        from ffn_radix import study
        study(paths,report,args,load,oracle,check)
        return
    if args.siblings:
        from ffn_siblings import study
        study(paths,report,args,load,oracle,check)
        return
    if args.restore4 is not None:
        from ffn_restore4 import study
        study(paths,report,args,load,oracle,check)
        return
    if args.window is not None:
        from ffn_window import study
        study(paths,report,args,load,oracle,check)
        return
    if args.stripe_out:
        from ffn_output_stripe import study
        study(paths,report,args,load)
        return
    if args.columns:
        from ffn_columns import study
        study(paths,report,args,load)
        return
    if args.overlap:
        from ffn_overlap import study
        study(paths,report,args,load,oracle,check)
        return
    if args.priority:
        from ffn_priority import study
        study(paths,report,args,load,oracle,check)
        return
    if args.orientation or args.phase:
        from ffn_orientation import study
        study(paths,report,args,load,oracle,check)
        return
    if args.gate_layout or args.alignment:
        from ffn_gate_layout import study
        study(paths,report,args,load,oracle,check)
        return
    if args.peak_carry:
        assert not (args.decode or args.pmc or args.distributed_encode or args.compiler_pair
                    or args.known_scale or args.consumer_quant or args.self_read or args.lane_store)
        from ffn_peak_carry import study
        study(paths,report,args,load,oracle,check)
        return
    if args.self_read or args.lane_store:
        assert args.self_read!=args.lane_store
        assert not (args.decode or args.pmc or args.distributed_encode or args.compiler_pair)
        from ffn_self_read import study
        study(paths,report,args,load,oracle,check)
        return
    if args.distributed_encode:
        assert not (args.decode or args.pmc or args.known_scale or args.compiler_pair or args.consumer_quant)
        from ffn_distribute import study
        study(paths,report,args,load,oracle,check)
        return
    if args.consumer_quant:
        assert not (args.decode or args.pmc or args.known_scale or args.compiler_pair)
        from ffn_consumer_quant import study
        study(paths,report,args,load,oracle,check)
        return
    if args.known_scale:
        from ffn_oracle_scale import study
        study(paths,report,args,load,oracle,check)
        return
    if args.code_layout:
        from ffn_code_layout import study
        study(paths,report,args,load,oracle,check)
        return
    if args.stripe:
        from ffn_stripe import study
        study(report)
        return
    if args.result_bits:
        from ffn_bits import study
        study(paths,report,args,load)
        return
    if args.interleave:
        from ffn_interleave import study
        study(paths,report,args,load,oracle,check)
        return
    if args.shared_dw:
        import ffn_shared_dw
        if args.decode: ffn_shared_dw.decode(cases,paths,plan,report,args)
        else: ffn_shared_dw.prefill(paths,report,args,load,oracle,check)
        return
    if args.post:
        from ffn_post import study
        assert info["post"]
        study(paths,report,args,load)
        return
    if args.prefill_router:
        from ffn_prefill_router import study
        study(paths,report,args,load)
        return
    if args.sigmoid:
        from ffn_width import inverse_probe
        inverse_probe(paths,report,args,load,oracle,check)
        return
    if args.place:
        from ffn_place import study
        study(paths,report,args,load,oracle,check)
        return
    if args.pitch:
        from ffn_pitch import trial
        trial(paths,report,args,load,oracle,check)
        return
    if args.one_scale:
        from ffn_one_scale import study
        study(paths,report,args,load,oracle,check)
        return
    if args.fragments:
        from ffn_fragments import study
        study(paths,report,args,load,oracle,check)
        return
    if args.halves:
        from ffn_halves import study
        study(paths,report,args,load,oracle,check)
        return
    if args.dwpanel:
        from ffn_dwpanel import study
        study(paths,report,args,load)
        return
    if args.xpanel:
        from ffn_xpanel import study
        study(paths,report,args,load)
        return
    if args.width:
        from ffn_width import study
        study(paths,report,args,load)
        return
    if args.stages:
        from ffn_stages import study
        study(report,args)
        return
    if args.retire:
        from ffn_retire import study
        study(paths,report,args,load)
        return
    if args.pipeline:
        from ffn_pipeline import study
        study(paths,report,args,load)
        return
    if args.compress:
        from ffn_zip import study
        study(paths,report,args,load)
        return
    if args.slices:
        from ffn_slices import study
        study(paths,report,args,load)
        return
    if args.force_full:
        from ffn_force import study
        study(paths,report,args,load,counts)
        return
    if args.partial:
        from ffn_partial import trial
        trial(paths,report,args,load)
        return
    if args.balance:
        from ffn_balance import study
        study(paths,report,args,load)
        return
    if args.side:
        from ffn_side import trial
        trial(paths,report,args,load,oracle,check)
        return
    if args.sink:
        import ffn_sink
        ffn_sink.study(paths,report,args,load)
        return
    if args.roof:
        import ffn_roof
        ffn_roof.run(report,args)
        return
    if args.bracket:
        from ffn_observe import study
        study(paths,report,args,load)
        return
    if args.residency:
        import ffn_residency
        ffn_residency.trial(paths,report,args,load)
        return
    if args.packets:
        import ffn_packets
        ffn_packets.trial(paths,report,args,load,oracle,check)
        return
    if args.rounding or args.repair:
        import ffn_round
        ffn_round.trial(paths,report,args,load,oracle,check)
        return
    if args.epilogue:
        import ffn_output
        ffn_output.trial(paths,report,args,load,oracle,check)
        return
    if args.locality:
        import ffn_locality
        if args.decode: ffn_locality.decode(cases,paths,plan,report,args)
        else: ffn_locality.prefill(paths,report,args,load)
        return
    if args.decode:
        if args.pmc:
            from ffn_dec_pmc import study
        elif args.decode_chain:
            from ffn_dec_pair import study
        elif args.graph_ops:
            from ffn_replay import study
        elif args.router:
            from ffn_router import study
        elif args.tails or args.tail_width:
            from ffn_epilogue import study
        else:
            from ffn_decode import study
        study(cases,paths,plan,report,args)
        return
    if args.compiler:
        from ffn_schedules import study
        study(paths,report,args,load)
        return
    if args.pmc:
        from ffn_pmc import profile
        if args.map_ir: report["map_ir"]=True
        if args.depth_ir or args.slice_ir:
            report["map_schedule"]="depth" if args.depth_ir else "slice"
        if args.pages_ir: report["map_schedule"]="pages"
        if args.rotor_ir: report["map_schedule"]="rotor"
        if args.lds_study: report["map_schedule"]=args.lds_study
        if args.flat_ir: report["map_schedule"]="flat"
        if args.prescale_ir: report["map_schedule"]="prescale"
        if args.edge_pmc:
            assert not args.decode
            report["edge_pmc"]=True
        if args.message_pmc:report["message_pmc"]=True
        profile(load(paths[-2 if args.edge_pmc or args.message_pmc else -1]),report)
        return
    if args.stagger:
        from ffn_stagger import trial
        trial(paths,report,args,load,oracle,check)
        return
    if args.coop:
        from ffn_whole import trial
        trial(paths,report,args,load,oracle,check)
        return
    if args.square:
        from ffn_square import trial
        args.iterations=plan["rounds"]
        trial(paths,report,args,load,oracle,check)
        return
    for path in paths:
        torch.cuda.reset_peak_memory_stats()
        d=load(path)
        site=one(d,report,args)
        site["post_probe_peak_bytes"]=torch.cuda.max_memory_allocated()
        report["tests"].append(site)
        del d
        gc.collect()
        torch.cuda.empty_cache()
        Path("ffn-lab.json").write_text(json.dumps(report,allow_nan=False))
    assert [x["site"] for x in report["tests"]]==[0,60,120,191]
    if args.wave_budget: budget.finish(report)
    report["verified"]=True
    if "p_issue" in report["arms"]:
        validate_grid("p_issue",report)
    if "p_duet" in report["arms"]:
        validate_grid("p_duet",report)
    Path("ffn-lab.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    print("all four model sites and graphs verified",flush=True)


if __name__=="__main__":
    main()
