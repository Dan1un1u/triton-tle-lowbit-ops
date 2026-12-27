"""Select a build on the research checkout BEFORE running prepare."""
import argparse
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src/lowbit_ops/backends/kunlun_p800/native"
TARGET_POLICIES=runpy.run_path(str(SOURCE.parent/"prefill"/"pv_features.py"))["TARGET_POLICIES"]
PLANS = {"fp": 0, "arbitrary": 1, "serial": 2, "pipeline": 3,
         "no_pv": 10, "no_ew": 11, "no_pack_or_pv": 12}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=PLANS)
    p.add_argument("--dual-cost",type=int,choices=range(5),default=0,
                   help="Only in forced-S8 probes, cumulatively omit FP packing, FP reading, early V reservation and borrowing a K slot")
    p.add_argument("--grouped",action="store_true",help="Support a prefix cap per pair of Q heads, transposed causal stripes")
    p.add_argument("--local",type=int,choices=(0,1,2,3),default=0,
                   help="0 prefix, 1 bank threshold and dual V, 2 same SRAM plan with forced integer, 3 FP with tiny banks omitted")
    p.add_argument("--gate-max",type=float,default=2.**-14)
    p.add_argument("--gate-min",type=float,default=0.)
    p.add_argument("--burst-parts",type=int,choices=(1,2),default=1,
                   help="One or two 128-row groups per MAC lock. Two needs --burst 3")
    p.add_argument("--drain",choices=("ordinary","alias","stream"),default="ordinary",
                   help="Paired K640 only. Reuse final V storage and optionally emit each result on receipt.")
    p.add_argument("--mac-lead",type=int,choices=range(4),default=0,
                   help="Single issuer for QK and PV, fixed lead in 128-row steps. 0 keeps independent roles")
    p.add_argument("--burst",type=int,choices=range(4),default=0,
                   help="Batch 64+64 PV launches under one MAC lock. Bit 0 integer, bit 1 floating")
    p.add_argument("--paired-shuffle",type=int,choices=range(4),default=0,
                   help="Batch two 64-row moves to L1W under one DS lock, same bits as --burst")
    p.add_argument("--half-signal",type=int,choices=(0,1,2,3),default=0,
                   help="Split producer notification at 64 rows. 1 INT8, 2 float, 3 both")
    p.add_argument("--control-load",type=int,choices=(0,1,2,3),default=0,
                   help="Fetch the short gain, V multiplier and budget together. 2/3 skip unused roles")
    p.add_argument("--solo-slots",type=int,choices=(3,4),default=3,
                   help="Use extra QK buffers after single-stripe numerator only")
    p.add_argument("--prepare-scale",type=int,choices=(0,1,2),default=0,
                   help="0: original matrix lock, 1: before lock, 2: EW writes inverse to a shared ring")
    p.add_argument("--guard-overlap",action="store_true",help="Copy risk bits before final normalization and wait only for that copy")
    p.add_argument("--bind-rows",action="store_true",help="Use verified one-group launch templates for targeted repair")
    p.add_argument("--targeted",type=int,default=0,choices=(0,4,8,16,32),help="Minimum dense tiles for per-row fallback on K640")
    p.add_argument("--merge-repairs", action="store_true", help="fuse FP32 split reduction and final BF16 scatter on P800")
    p.add_argument("--ingress", type=int, choices=range(4), default=0,
                   help="bit 0: joint short K/V expansion, bit 1: long vector Q and token layout")
    p.add_argument("--decode-counts", action="store_true",help="Reuse the native page visit counter from the handoff")
    p.add_argument("--decode-live", type=int, choices=(0,1,2,3),default=0,
                   help="On-device active page scheduling, preserving the physical reduction order")
    p.add_argument("--prefix-sample",type=int,choices=(0,1,2),default=0,
                   help="Pipeline the same 64 sampled K rows for P1/P2. Mode 2 reads the token-major Q directly.")
    p.add_argument("--region-tasks",type=int,choices=(8,16,32,64,128),default=8,
                   help="Tasks sharing a TLE program in the segmented sort and first-stage guard")
    p.add_argument("--prefix-io",type=int,choices=range(8),default=0,
                   help="Prefill transfer bits: 1 permute Q scales, 2 reorder inside LM, 4 cache a half O row")
    p.add_argument("--pipeline-qpack",action="store_true",help="Overlap Q vector math with global input and output")
    p.add_argument("--prefix-flow",choices=("base","q","o","qo","qm","qom"),default="base")
    p.add_argument("--short-scatter",action="store_true",
                   help="Extend audited normalization + direct BF16 scatter to the first two chunks")
    p.add_argument("--return-scores",action="store_true",
                   help="Recycle the score buffer after DMAO, without waiting for a DS copy from disjoint bytes")
    p.add_argument("--early-release",action="store_true",help="Release P SRAM after DS, retaining separate V slot credits")
    p.add_argument("--inline-p",action="store_true",help="diagnostic: compress P into the retired input buffer")
    p.add_argument("--no-ew", action="store_true")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--suffix", type=int, default=0)
    p.add_argument("--p-gain", type=float, default=1024.)
    p.add_argument("--v-gain", type=float, default=32.)
    p.add_argument("--ew", type=int, choices=(1, 2), default=2)
    p.add_argument("--op", type=int, choices=range(7), default=0, help="EW control. Nonzero modes are diagnostic only")
    p.add_argument("--vs", type=int, choices=(1,2), default=1)
    p.add_argument("--ps", type=int, choices=(2,3,4,6), default=2)
    p.add_argument("--guard", action="store_true")
    p.add_argument("--group-repairs", action="store_true")
    p.add_argument("--bucket-repairs",action="store_true",
                   help="Batch all affected windows, use at most six group sizes")
    p.add_argument("--early", action="store_true", help="Use the half LUT also in K384")
    p.add_argument("--evs", type=int,choices=(1,2),default=1)
    p.add_argument("--eps", type=int,choices=(2,3,4),default=2)
    p.add_argument("--page-gain",action="store_true",help="Use four prefix programs in the existing page guard launch")
    p.add_argument("--ordered-layers",type=int,nargs="+",choices=range(48),
                   help="Keep peak bucketing in layers where direct head order increases fallback")
    p.add_argument("--head-rows",action="store_true",help="Use one Q head per bank, keeping the original 64-token stripes")
    p.add_argument("--recent",type=int,choices=(0,1,2),default=0,help="Add diagonal or local causal scores to calibration")
    p.add_argument("--recent-layers",type=int,nargs="+",choices=range(48),
                   help="Only refine high-risk layers selected on a separate calibration request")
    p.add_argument("--recent-bias",type=float,choices=(4.,6.,8.,10.,12.),default=8.)
    p.add_argument("--p-target",type=int,choices=(127,160,192,254),default=127,
                   help="Non-default targets intentionally saturate rare large P weights at 127")
    p.add_argument("--peak-mass",type=float,default=4.,choices=(1.,1.125,1.25,1.5,2.,4.,8.),
                   help="16K sample peak mass. 1 is the strict lower bound on softmax mass.")
    p.add_argument("--dynamic",action="store_true",help="Use the measured 64-row post-EW peak for P encoding")
    p.add_argument("--adaptive",action="store_true",help="Limit the integer span using the V gain of each KV head")
    p.add_argument("--fused-gain",action="store_true",help="Read original V once via a pair of reductions")
    p.add_argument("--head",action="store_true",help="Compute a scalar V gain from the first 8K prefix, per KV head")
    p.add_argument("--policy",type=int,choices=range(33),default=0,
                   help="Per-layer and KV head cap table. 0 off, 1/2/3 for 0.5/0.7/0.9 percent calibration limits, 4 all caps zero, 5/6/7 joint 24K and 32K, 8/9/10 multi-prompt calibration, 11/12 static pairs, 13/14/15 prune one-panel transitions from 9/12/8. 16-23 separate interval starts and limits, 24 clears both packed windows for an identical-binary control, 25-28 use the expanded calibration suite, 29-31 prune intervals, 32 refits them at target 192")
    p.add_argument("--count",type=int,default=0,help="Use at most this many K640 integer panels after --first. 0: no cap")
    args = p.parse_args()
    if args.dual_cost and args.local!=2:
        p.error("Do not remove a live FP16 V plane")
    if args.policy>=16 and (args.count or args.local or args.grouped or not args.early_release or
                             args.control_load or args.inline_p or args.burst!=3):
        p.error("window plans require paired PV, early release, no independent cap or local admission")
    if args.policy in (11,12,14) and (not args.grouped or args.count or not args.guard):
        p.error("head-pair tables need --grouped --guard and no extra cap")
    if args.grouped and (not args.policy or not args.head_rows or args.control_load or args.local or
                         args.mac_lead or args.burst_parts!=1 or args.burst!=3):
        p.error("grouped admission requires per-head policy, paired PV and a single V representation")
    if args.return_scores and (args.name!="pipeline" or args.local or args.inline_p or args.paired_shuffle):
        p.error("DMAO score return requires unconditional, out-of-place P coding and ordinary DS")
    if args.local and (not args.dynamic or not args.head or args.burst!=3 or args.burst_parts!=1 or
                       args.mac_lead or args.vs!=2 or not args.early_release or args.prepare_scale!=1 or
                       args.paired_shuffle or args.inline_p or not 0<=args.gate_min<args.gate_max<=65504):
        p.error("local admission requires dynamic bank scales, two V slots and 128-row paired PV")
    if args.recent_layers and not args.recent:
        p.error("--recent-layers requires a nonzero --recent")
    if args.half_signal and (args.no_ew or args.name not in ("fp","pipeline")):
        p.error("per-half notifications need a full EW producer")
    if (args.burst_parts>1 or args.mac_lead) and (args.burst!=3 or args.vs!=2 or args.paired_shuffle):
        p.error("mixed MAC experiments need both types batched, two V slots, unmodified DS")
    if args.burst_parts>1 and args.mac_lead:
        p.error("do not vary both MAC lead and number of parts")
    if (args.paired_shuffle or args.burst) and (args.ps<4 or args.name not in ("pipeline","fp") or args.inline_p):
        p.error("paired schedule requires pipeline or fp and at least four L1W slots")
    if args.control_load and not args.policy:
        p.error("--control-load requires a 12-entry policy table")
    if args.ordered_layers and not args.head_rows:
        p.error("--ordered-layers requires --head-rows")
    order_mask=sum(1<<i for i in set(args.ordered_layers or ()))
    recent_mask=sum(1<<i for i in set(args.recent_layers or ()))
    if args.inline_p and args.early_release:
        p.error("inline P and early release are mutually exclusive")
    if (args.inline_p or args.early_release or args.prepare_scale) and args.name!="pipeline":
        p.error("P staging experiments require the pipeline mode")
    if args.count < 0 or args.first < 1 or args.v_gain > 127:
        p.error("keep tile 0 protected and the auxiliary mass column within INT8 range")
    if (args.fused_gain or args.adaptive) and not args.head:
        p.error("adaptive coverage and gain fusion require --head")
    if args.page_gain and not (args.head and args.fused_gain):
        p.error('--page-gain requires --head and --fused-gain')
    if args.policy and (not args.dynamic or args.adaptive or not args.head or args.first!=1 or args.suffix):
        p.error("per-head coverage requires dynamic P, prefix V and a protected first panel")
    if args.guard_overlap and not args.bind_rows:
        p.error('--guard-overlap requires --bind-rows')
    if args.bind_rows and not args.targeted:
        p.error('--bind-rows requires --targeted')
    if args.targeted and not (args.merge_repairs and args.guard and args.policy in TARGET_POLICIES):
        p.error("--targeted requires --merge-repairs --guard and --policy 24, 29, or 32")
    if args.merge_repairs and not args.bucket_repairs:
        p.error("only enable merge on the verified bucketed fallback")
    if args.dynamic and args.name!="pipeline":
        p.error("--dynamic requires pipeline")
    if args.early and args.ew != 1:
        p.error("--early requires --ew 1")
    if args.p_target!=127 and not (args.name=="pipeline" and args.dynamic and args.policy in (29,32)):
        p.error("Peak saturation is an experiment for dynamic P with policy 29 or 32")
    if args.policy==32 and args.p_target!=192:
        p.error("Policy 32 was calibrated only with --p-target 192")
    if args.drain!="ordinary" and not (
            args.name=="pipeline" and not args.local and not args.inline_p and args.burst==3 and
            args.burst_parts==1 and not args.mac_lead and args.policy in TARGET_POLICIES):
        p.error("Streaming drain requires a production per-head pipeline, burst 3, one PV part and independent QK")
    path = SOURCE / "p800_pv_config.hpp"
    assert args.first >= 0 and args.suffix >= 0 and 0 < args.p_gain <= 1.e30 and 0 < args.v_gain <= 1.e30
    data = path.read_text()
    for symbol, value in dict(PV_DRAIN=("ordinary","alias","stream").index(args.drain),PV_P_TARGET=f"{args.p_target}.f",PV_BIND_ROWS=int(args.bind_rows),PV_GUARD_OVERLAP=int(args.guard_overlap),PV_TARGETED=args.targeted,PV_MERGE=int(args.merge_repairs),PV_INGRESS=args.ingress,PV_SHORT_SCATTER=int(args.short_scatter),PV_RETURN_SCORES=int(args.return_scores),PV_DUAL_COST=args.dual_cost,PV_GROUPED=int(args.grouped),PV_LOCAL=args.local,PV_LOCAL_MAX=f"{args.gate_max}f",PV_LOCAL_MIN=f"{args.gate_min}f",PV_MAC_LEAD=args.mac_lead,PV_BURST_PARTS=args.burst_parts,PV_BURST=args.burst,PV_PAIRED_SHUFFLE=args.paired_shuffle,PV_HALF_SIGNAL=args.half_signal,PV_CONTROL_LOAD=args.control_load,PV_SOLO_SLOTS=args.solo_slots,PV_ORDER_MASK=order_mask,PV_PAGE_GAIN=int(args.page_gain),PV_HEAD_ROWS=int(args.head_rows),PV_POLICY=args.policy,PV_EARLY_RELEASE=int(args.early_release),PV_PREP=args.prepare_scale,PV_INLINE_P=int(args.inline_p),PV_RECENT_MASK=recent_mask,PV_RECENT=args.recent,PV_RECENT_BIAS=f"{args.recent_bias}f",PV_PEAK_MASS=f"{args.peak_mass}f",PV_ADAPTIVE=int(args.adaptive),PV_FUSED_GAIN=int(args.fused_gain),PV_MODE=PLANS[args.name], PV_COUNT=args.count, PV_HEAD=int(args.head), PV_DYNAMIC=int(args.dynamic), PV_SHORT=int(args.early),
                              PV_EARLY_V_SLOTS=args.evs, PV_EARLY_P_SLOTS=args.eps, PV_FIRST=args.first, PV_SUFFIX=args.suffix,
                              PV_GAIN=f"{args.p_gain}f", V_GAIN=f"{args.v_gain}f", PV_TYPE=args.ew, PV_V_SLOTS=args.vs, PV_P_SLOTS=args.ps, PV_GUARD=int(args.guard), PV_REPAIRS=(2 if args.bucket_repairs else int(args.group_repairs)), PV_EW_OP=args.op, PV_NO_EW=int(args.no_ew or args.name=="no_ew")).items():
        data, count = re.subn(rf"^#define {symbol} .*$", f"#define {symbol} {value}", data, flags=re.M)
        assert count == 1, symbol
    if args.prefix_sample:
        assert args.early and args.ingress & 1
        assert data.count("#define PV_PREFIX_SAMPLE 0")==1
        data=data.replace("#define PV_PREFIX_SAMPLE 0",f"#define PV_PREFIX_SAMPLE {args.prefix_sample}")
    if args.decode_counts:
        assert data.count("#define PV_DECODE_COUNTS 0")==1
        data=data.replace("#define PV_DECODE_COUNTS 0","#define PV_DECODE_COUNTS 1")
    if args.decode_live:
        assert args.decode_counts
        assert args.prefix_sample==2 and args.early and args.ingress & 1
        assert data.count("#define PV_DECODE_LIVE 0")==1
        data=data.replace("#define PV_DECODE_LIVE 0",f"#define PV_DECODE_LIVE {args.decode_live}")
        import sys
        sys.path.insert(0,str(HERE/"prefix_study"))
        from build_sparse_bridge import extend
        bridge=SOURCE.parent/"decode_pair_fp16_bridge_variants.xpu"
        bridge.write_bytes(extend(bridge.read_text()).encode())
    if args.region_tasks!=8 or args.pipeline_qpack:
        import sys
        sys.path.insert(0,str(HERE/"prefix_study"))
        from edge_plan import materialize
        assert args.prefix_sample==2 and args.early
        materialize(SOURCE.parent,args.region_tasks,args.pipeline_qpack)
    if args.prefix_io:
        assert args.prefix_sample==2 and args.early and args.region_tasks==64
        assert args.pipeline_qpack and args.decode_live==3
        assert data.count("#define PV_PREFIX_IO 0")==1
        data=data.replace("#define PV_PREFIX_IO 0",f"#define PV_PREFIX_IO {args.prefix_io}")
    if args.prefix_flow!="base":
        assert args.early
        flow=runpy.run_path(str(HERE/"prefix_study"/"prefix_flow.py"))
        early=SOURCE/(flow["STEM"]+".xpu")
        early.write_bytes(flow["specialize"](early.read_text(),args.prefix_flow).encode())
    path.write_bytes(data.encode())
    print(data)


if __name__ == "__main__":
    main()
