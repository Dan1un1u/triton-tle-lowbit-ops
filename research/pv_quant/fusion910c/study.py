"""Pinned route A tables on route B's private graph and same-board timing harness."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PAGES = HERE.parent / "protected910c"
sys.path.insert(1, str(PAGES))

import live  # noqa: E402
import tables  # noqa: E402
import tasks  # noqa: E402


def slice_arg(text):
    name, block, start, count = text.split(":")
    if name not in tasks.MANIFESTS:
        raise ValueError(name)
    return [name, int(block), int(start), int(count)]


def configure(m, stage, args, cfg, study):
    bench = stage / "bench_c8_vllm_32k.py"
    assert cfg["outer_eight"] and cfg["thresholds"] == "orbit"
    assert cfg["no_expand"] and cfg["contexts"] == [16384,24576,32768]
    cfg["fusion"] = dict(parent="66a7823", donor="b78ae80",
                         source={p.name: m.digest(p) for p in sorted(HERE.glob("*.py"))},
                         calibration=study.kv, mid=study.mid_mode)
    if study.kv == "static":
        cfg["fixed_kv"] = tables.install(m, stage, bench, study.assets, bool(args.rounds))
    if study.part:
        assert not args.rounds and args.recall and args.natural
        cfg["task_pack"] = tasks.stage_files(study.assets, stage, study.part)
        assert cfg["task_pack"]["count"] == cfg["recall"][1]
        cfg["benchmark"] = "same-prompts-vs-native"
        cfg["qa_modes"] = ["frozen", "guard"] if study.arms == "both" else [study.arms]
        tasks.patch(m, bench)

    # The preflight shadow should test the same eight protected layers as the candidate.
    cfg["shadow_guard"] = True
    cfg["float_mid"] = study.mid_mode == "fp16"
    check = "(mode=='guard' and i in pv_cfg['float_layers'])"
    m.replace_once(bench, check,
                   "(mode in ('shadow','guard') and (i in pv_cfg['float_layers'] or "
                   "(c==16384 and pv_cfg['float_mid'])))")
    if cfg["float_mid"]:
        m.replace_once(stage / "live_probe.py",
                       'if MODE == "inner16" or (guard and layer in CFG["float_layers"]):',
                       'if MODE == "inner16" or (guard and (context == 16384 or layer in CFG["float_layers"])):')
    if study.parts_shadow:
        cfg["all_documents"] = True
        cfg["route_audit"] = True
        # This run uses the C8 continuation at each layer. Each candidate has the
        # exact same Q, K, V and KV scales as the baseline at that location.
        import shutil
        shutil.copyfile(PAGES / "document_proof.py", stage / "document_proof.py")
        tasks.shadow_patch(m, bench)
        if study.witness:
            import witness
            witness.patch(m, stage, bench, cfg)
    if study.variant or study.mid_variant or study.extra_fp or study.keep_orbit:
        import dispatch
        dispatch.install(m,stage,bench,args,cfg,study)
    # Validate the frozen overlay before binding the Decode writer.
    if study.value_writer:
        import value_patch
        value_patch.install(m,stage,bench,cfg,study)
    if study.token_writer:
        import token_patch
        token_patch.install(m,stage,bench,cfg,study)
    if study.decode_writer:
        import decode_capture
        decode_capture.install(m,stage,bench,cfg,study)
    if study.fia:
        import decode_binding
        decode_binding.install(m,stage,bench,study,cfg)
    if study.slots:
        import slot_patch
        slot_patch.install(m,stage,bench,cfg)
    if study.free:
        import natural
        natural.install(m,bench,cfg)
    if study.reduction:
        import route_live
        route_live.install(m,stage,bench,study,cfg)
    if study.gate_math:
        import gate_live
        gate_live.install(m,stage,bench,study,cfg)
    if study.gate_probe:
        import gate_patch
        gate_patch.install(m,stage,bench,study,cfg)
    if study.route_test:
        import route_patch
        route_patch.probe(m,stage,bench,study,cfg)
    if study.localize:
        import localize
        localize.install(m,stage,bench,study,cfg)
    if study.host_grid:
        import placement
        placement.install(m,stage,bench,cfg)
    if study.workload:
        import workload
        workload.candidate(stage, bench, study.assets, study.workload, cfg, study.large)
    if study.mass_panels:
        import mass_live
        mass_live.install(m,stage,bench,cfg,study)
    if study.verified_host:
        import bridge
        bridge.install(m,stage,bench,cfg,study)
    if study.trajectory:
        import trajectory
        trajectory.install(m,stage,bench,cfg)
    if study.projected:
        import scale_pair
        scale_pair.install(m,stage,bench,cfg,study)
    if study.io_pair:
        import writer_trial
        writer_trial.install(m,bench,cfg,study.io_pair)
    if study.trace_only:
        import model_trace
        model_trace.patch(m,stage,bench,cfg)
    for path in (bench, stage / "live_probe.py", stage / "c8_live_joint.py"):
        compile(path.read_text(), str(path), "exec")
    cfg["fusion"]["staged"] = {p.name:m.digest(p) for p in sorted(stage.glob("*.py"))}
    m.save(stage / "pv_config.json", cfg)


def direct_precheck(opt):
    """Only the exact direct-division gate may run alongside a writer/route probe."""
    if not (opt.gate_math and opt.gate_math[0]=="div" and opt.slots and
            opt.token_writer and opt.value_writer and opt.fp16_scores and opt.kv=="static"):
        return False
    if any((opt.reduction,opt.route_range,opt.projected,opt.mass_panels,opt.host_grid,
            opt.fia,opt.gate_probe,opt.localize,opt.io_pair,opt.parts_shadow,opt.workload,
            opt.trace_only,opt.witness,opt.observe_segments)):
        return False
    if opt.check_tokens:
        return (bool(opt.part) and opt.arms=="guard" and not opt.free and
                not opt.route_test and not opt.route_fast)
    return bool(opt.free and opt.route_test and opt.route_pinned and opt.route_fast and not opt.part)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--prepare-only", action="store_true",
                    help="Assemble and verify a private launcher without submitting a device job")
    ap.add_argument("--projected",type=Path,help="Validated probability-weighted V table")
    ap.add_argument("--table-pair",action="store_true",help="Compare both static V tables on each task")
    ap.add_argument("--kv", choices=("static", "original"), default="static")
    ap.add_argument("--mid-mode", choices=("mixed", "fp16"), default="mixed")
    ap.add_argument("--part", action="append", type=slice_arg, default=[])
    ap.add_argument("--arms", choices=("both", "frozen", "guard"), default="both")
    ap.add_argument("--parts-shadow", action="store_true")
    ap.add_argument("--board", required=True, type=int)
    ap.add_argument("--tail", required=True, type=Path)
    ap.add_argument("--mid", required=True, type=Path)
    ap.add_argument("--observe-segments", action="store_true")
    ap.add_argument("--witness", action="store_true")
    ap.add_argument("--trajectory",action="store_true",help="Untimed capture of the serving candidate with downstream propagation")
    ap.add_argument("--variant",nargs=2,metavar=("REPLAY_ROOT","VARIANT"))
    ap.add_argument("--mid-variant",nargs=2,metavar=("REPLAY_ROOT","VARIANT"))
    ap.add_argument("--extra-fp",nargs="+",type=int,default=[])
    ap.add_argument("--fp16-scores",nargs=2,type=Path,metavar=("REPLAY_24K","REPLAY_32K"))
    ap.add_argument("--keep-orbit",nargs="+",type=int,default=[])
    ap.add_argument("--trace-only",action="store_true")
    ap.add_argument("--decode-writer",type=Path,help="Passed isolated decode-writer report")
    ap.add_argument("--token-writer",type=Path)
    ap.add_argument("--check-tokens",action="store_true")
    ap.add_argument("--io-pair",choices=("vector","triton"))
    ap.add_argument("--value-writer",nargs=2,metavar=("PILOT_REPORT","VARIANT"))
    ap.add_argument("--slots",action="store_true")
    ap.add_argument("--reduction",nargs=3,metavar=("KIND","BIN_DIR","MEASUREMENTS"),
                    help="Candidate-only ordered Prefill reduction after real-board checks")
    ap.add_argument("--reduction-check",action="store_true",help="Recheck each layer on a QA request")
    ap.add_argument("--gate-math",nargs=3,metavar=("KIND","DIRECTORY","CONTROL"),
                    help="Apply the measured arithmetic to all pipe8 prefill arms")
    ap.add_argument("--gate-probe",type=Path,help="Isolated SwiGLU arithmetic controls on identical prefill activations")
    ap.add_argument("--route-range",action="store_true",help="Inspect every unrounded Down contribution")
    ap.add_argument("--route-pinned",action="store_true",help="Use the verified max/bank16/4 route subject to a fresh local check")
    ap.add_argument("--route-fast",type=Path,nargs=2,metavar=("BUILD","PARTS"),help="Verified restore and metadata on this board")
    ap.add_argument("--route-test",type=Path,help="Compare deterministic routing on the same operands")
    ap.add_argument("--localize",action="store_true",help="Inspect layer repeatability on private inputs")
    ap.add_argument("--mass-panels",nargs=3,type=Path,metavar=("AT16","AT24","AT32"),
                    help="Exact 52/68 replays for the verified wide threshold study")
    ap.add_argument("--verified-host",type=Path,nargs=2,metavar=("FORWARD","REVERSE"),
                    help="Use checked Decode update ABI after the two independent ordered comparisons")
    ap.add_argument("--mass-pair",action="store_true",help="Crossover the mass limit on the same graph")
    ap.add_argument("--host-grid",action="store_true",help="Topology crossover on worker main threads")
    ap.add_argument("--large",action="store_true",help="Use separate follow-up timing inputs")
    ap.add_argument("--workload", choices=("forward","reverse"), help="Time 64 diverse 32K inputs")
    ap.add_argument("--free",action="store_true",help="Append 6 unforced greedy requests per arm")
    ap.add_argument("--fia",type=Path)
    ap.add_argument("--fia-trial",action="store_true")
    ap.add_argument("--fia-stability",action="store_true",help="Independent diagnostic only, no promotion")
    ap.add_argument("--fia-documents",choices=("forward","reverse"),
                    help="Pair graph updates on 64 natural requests after the fixed comparison")
    opts = ap.parse_args()
    if opts.fp16_scores and (opts.variant or not opts.mid_variant or opts.mid_mode!="mixed"):
        ap.error("--fp16-scores requires a single 16K candidate and matching 24K/32K evidence")
    if opts.projected and (opts.kv!="static" or not opts.fp16_scores or opts.io_pair):
        ap.error("V ablation uses static scales and FP16 score handoff")
    if opts.table_pair and not (opts.projected and opts.part and opts.arms=="guard" and not opts.check_tokens):
        ap.error("Pair static tables in a dedicated non-timing run with --part and --arms guard")
    if opts.reduction_check and (not opts.reduction or not opts.part or opts.arms!="guard"):
        ap.error("Per-layer reduction checks require a dedicated candidate QA run")
    # One additional ABI-only crossover on the deterministic path. Passing
    # --fia by itself does not enable this combination in ordinary timings.
    exact_host = bool(opts.fia_trial and opts.fia_documents and opts.fia
                      and opts.reduction and opts.reduction[0]=="scaled" and opts.route_fast
                      and opts.gate_math and opts.gate_math[0]=="div"
                      and not (opts.mass_pair or opts.fia_stability or opts.projected or opts.host_grid))
    if opts.trajectory and not (opts.verified_host and opts.part and not opts.free and opts.arms=="guard" and
                                 len(opts.part)==1 and opts.part[0][-1]==1 and not opts.parts_shadow):
        ap.error("A flow capture requires exactly one verified guard request")
    if opts.verified_host:
        import bridge
        if not bridge.allowed(opts):
            ap.error("Typed submission needs the scored deterministic expanded policy")
        exact_host=True
    if opts.reduction and (opts.route_test or opts.localize or opts.io_pair or opts.kv!="static"
                           or (opts.fia and not exact_host) or opts.parts_shadow or (opts.trace_only and not opts.verified_host) or opts.observe_segments
                           or opts.table_pair or opts.check_tokens or not opts.value_writer
                           or not opts.token_writer or not opts.slots or not opts.fp16_scores
                           or not (exact_host or opts.free or (opts.part and opts.arms=="guard"))):
        ap.error("Ordered reduction requires both writers on wide scores and verified controls")
    # Isolate the nine-layer ablation on matched floating-PV states,
    # while keeping the externally propagated candidate in a separate arm.
    pair_direct = (opts.parts_shadow and opts.part and opts.arms=="both" and
                   opts.gate_math and opts.gate_math[0]=="div" and
                   not (opts.reduction or opts.projected or opts.verified_host or opts.mass_panels))
    gate_extra = (opts.route_test or opts.check_tokens) and not direct_precheck(opts)
    if opts.gate_math and (opts.gate_probe or opts.localize or gate_extra or opts.table_pair or
                           (opts.fia and not (opts.host_grid or exact_host)) or opts.io_pair or (opts.parts_shadow and not (opts.witness or pair_direct)) or
                           not opts.fp16_scores or not opts.token_writer or not opts.value_writer or
                           not opts.slots or opts.kv!="static" or
                           not (exact_host or opts.free or opts.trace_only or opts.witness or pair_direct or (opts.part and opts.arms=="guard"))):
        ap.error("Measured SwiGLU requires the wide plan with both writers and verified graph controls")
    if opts.gate_probe and (not opts.free or opts.part or not opts.slots or not opts.value_writer or
                            not opts.token_writer or opts.io_pair or opts.workload or opts.fia or opts.trace_only or
                            opts.localize or opts.route_test or opts.projected or not opts.fp16_scores or opts.reduction):
        ap.error("Arithmetic probe is isolated from QA, timing and routing trials")
    if opts.route_pinned and not opts.route_fast:
        ap.error("A pinned route requires a measured --route-fast proof")
    if opts.route_fast and not (opts.route_test or opts.reduction):
        ap.error("Use --route-fast only with an ordered or pilot request")
    if opts.route_range and not opts.route_test:
        ap.error("Use --route-range with --route-test")
    if opts.localize and opts.route_test:
        ap.error("Separate the two diagnostic requests")
    if (opts.localize or opts.route_test) and (not opts.free or not opts.token_writer or not opts.value_writer or
                          opts.io_pair or opts.workload or opts.fia or opts.projected or not opts.fp16_scores):
        ap.error("Repeatability requires the two writers, A table and wide hand-off")
    if opts.large and not (opts.mass_pair or (opts.verified_host and opts.workload)):
        ap.error("Use the second timing set only for matched policies or checked host submission")
    if opts.mass_pair and not (opts.workload and opts.mass_panels):
        ap.error("Mass crossover requires --workload and --mass-panels")
    if opts.mass_panels and (opts.host_grid or (opts.fia and not exact_host) or opts.projected or not opts.gate_math or
                            opts.gate_math[0]!="div" or not opts.fp16_scores or not opts.slots or
                            opts.observe_segments or opts.reduction_check or opts.io_pair or
                            not (opts.free or opts.part or opts.trace_only or exact_host)):
        ap.error("Use the wide FP16 score recipe and checked division before the mass study")
    if opts.host_grid and (not opts.free or not opts.gate_math or opts.gate_math[0]!="div" or
                           opts.workload or opts.reduction or opts.trace_only or opts.gate_probe or opts.fia_trial):
        ap.error("Host grid is a dedicated --free --gate-math div crossover")
    if opts.workload and (not opts.free or opts.io_pair or (opts.fia and not opts.verified_host) or opts.table_pair or not opts.fp16_scores):
        ap.error("Diverse workload requires --free, wide scores and one static plan")
    if opts.io_pair and not (opts.free and opts.value_writer and opts.token_writer and opts.slots and not opts.fia):
        ap.error("Writer trial needs --free, both writers and --slots without FIA overrides")
    if opts.check_tokens and not (opts.part and opts.token_writer):
        ap.error("Cache verification requires a dedicated task run")
    if opts.free and (opts.trace_only or opts.fia_trial or opts.part or opts.kv!="static" or opts.observe_segments):
        ap.error("--free only complements the uninstrumented full timing trial")
    if opts.fia_stability and not opts.fia_documents:
        ap.error("Stability diagnostic requires --fia-documents")
    if opts.fia_documents and not (opts.fia_trial and opts.fp16_scores and opts.value_writer and
                                   opts.token_writer and opts.slots and not opts.io_pair and
                                   not opts.check_tokens and opts.kv=="static"):
        ap.error("Host pair requires one verified static wide plan with both writers")
    if opts.fia_trial and (not opts.fia or opts.part or opts.trace_only or opts.observe_segments):
        ap.error("Use --fia-trial with --fia for a standalone crossover")
    if opts.trace_only and (opts.part or opts.observe_segments or opts.kv!="static"):
        ap.error("Trace is separate from timing and QA")
    if opts.witness and not opts.parts_shadow:
        ap.error("--witness requires --parts-shadow")
    if opts.parts_shadow and (not opts.part or opts.arms != "both"):
        ap.error("--parts-shadow requires --part and both arms")
    if opts.part and opts.observe_segments:
        ap.error("Cannot time the QA run")
    if not opts.part and opts.arms != "both":
        ap.error("--arms is for QA only")
    if opts.kv == "static":
        tables.check_files(opts.assets)
        if opts.projected:
            import scale_pair
            scale_pair.validate(opts.projected)
            live.METHODS += scale_pair.worker(opts.table_pair)
        else:
            live.METHODS += tables.WORKER
    base = live.patch

    def hook(m, stage, args, cfg):
        base(m, stage, args, cfg)
        configure(m, stage, args, cfg, opts)
        if opts.prepare_only:
            if opts.verified_host:
                from bridge import tag, ordered_tag, PAIRED
                from quality_matrix import signature
                signed = signature({"pv":cfg})
                assert tag(signed) == PAIRED[ordered_tag(signed)]
            print("CHECKED", stage, flush=True)
            raise SystemExit(0)

    live.patch = hook
    sys.argv = ["live.py", str(opts.tail), "--board", str(opts.board), "--mid", str(opts.mid),
                "--private", "--no-expand", "--four-way", "--outer-eight", "--thresholds", "orbit"]
    if opts.part:
        count = sum(x[3] for x in opts.part)
        if not 0 < count <= 216:
            ap.error("Choose 1 to 216 examples per batch")
        sys.argv += ["--recall", "0", str(count)]
    else:
        sys.argv += ["--rounds", "24"]
        if opts.observe_segments:
            sys.argv += ["--observe-segments"]
    live.main()


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    main()
