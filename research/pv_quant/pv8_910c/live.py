"""Stage a private, pinned C8 overlay. Only long-prefill PV may switch."""

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path("/data/flagos-qwen3-int8-2507")
SOURCE = PROJECT / "source/triton-tle-lowbit-ops"
REPLAY = "c8-paged-int8-pv-replay-v11"


def original(source):
    file = source / "benchmarks/ascend_910c/attention.py"
    spec = importlib.util.spec_from_file_location("attention_c8", file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"],
        cwd=m.PIPELINE,
        check=True,
    )
    assert m.digest(m.FROZEN / m.SHARED / "shared-s8.o") == m.BASELINE
    assert m.digest(m.FROZEN / m.SHARED / "shared-f16.o") == m.F16
    assert (
        subprocess.check_output(
            ["docker", "image", "inspect", m.IMAGE, "--format", "{{.Id}}"], text=True
        ).strip()
        == m.IMAGE_ID
    )
    return m


def stage_c8(m, board):
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True)
    m.check_board(mapping, board)
    root = m.new_run({m.MODEL, m.SHARED, "prefill-fixpipe", "swiglu-prefill-tile32"})
    out = root / m.MODEL / "w8a8"
    out.mkdir(parents=True)
    (root / m.SHARED).symlink_to(m.FROZEN / m.SHARED, target_is_directory=True)
    (root / m.MODEL / "trajectory").symlink_to(
        m.FROZEN / m.MODEL / "trajectory", target_is_directory=True
    )
    for name in ("prefill-fixpipe", "swiglu-prefill-tile32"):
        (root / name).mkdir()
    for obj in (m.PIPELINE / "kernels").glob("*.o"):
        folder = (
            "swiglu-prefill-tile32"
            if obj.name == "tile32-tree.o"
            else "prefill-fixpipe"
        )
        shutil.copyfile(obj, root / folder / obj.name)
    stage = root / m.MODEL / "w8a8-input"
    subprocess.run(
        [sys.executable, m.PIPELINE / "prepare_overlay.py", stage], check=True
    )
    devices = [2 * board, 2 * board + 1]
    m.replace_once(stage / "run.sh", "proc-mem -i 3 ", f"proc-mem -i {board} ")
    m.replace_once(
        stage / "run.sh",
        "ASCEND_VISIBLE_DEVICES=6,7 ",
        f"ASCEND_VISIBLE_DEVICES={devices[0]},{devices[1]} ",
    )
    m.replace_once(
        stage / "bench_c8_vllm_32k.py",
        "physical_devices=[6, 7], physical_board=3,",
        f"physical_devices={devices}, physical_board={board},",
    )
    # Queue only on the team's existing lock. Preserve idle checks and device masks.
    m.replace_once(stage / "run.sh", "flock -w 1600 9", "flock -w 3600 9")
    return root, stage, out


METHODS = """
    def flagos_select_pv(self, mode):
        import live_probe
        live_probe.select(mode)
        return self.rank

    def flagos_get_pv(self):
        import live_probe
        return live_probe.status(self.rank)

"""

DISPATCH = """
        import live_probe
        result,mode = live_probe.dispatch(shared,state,context,output,prepared,layer_id,runtime.rank,check)
"""

SHADOW = """
    pv_cfg = json.loads(Path('/mid-ab/pv_config.json').read_text())
    report['pv'] = pv_cfg
    report['prefill_swiglu_arms'] = ['pipe8']
    modes = (pv_cfg.get('control','frozen'),'int8')
    selected = {(i,c) for i in pv_cfg['layers'] for c in pv_cfg['contexts']}
    def validate(mode):
        proofs = sorted(get_workers(engine, 'flagos_get_pv'),key=lambda s:s['rank'])
        for s in proofs:
            assert mode == s['mode']
            target = set() if mode == 'frozen' else selected
            assert set((i,c) for i,c,_ in s['hits']) == target
            assert len(s['hits']) == len(target)
            assert all(h==pv_cfg['mid_sha' if c==16384 else 'sha'] for i,c,h in s['hits'])
        return proofs

    enable(engine, "flagos_prefill_swiglu_only", True)
    get_test_workers('arg_cache')
    enable(engine, 'flagos_select_pv','shadow')
    run(candidate,'pv-shadow')
    report['pv_shadow'] = validate('shadow')
    write(output,report)
    if not rounds:
        report['shadow_only'] = True
        write(output,report)
        print('PV_SHADOW_DONE',flush=True)
        return
"""

REPORT = """
        proofs = validate(mode)
        dispatch = [dict(rank=w['rank'], context_calls=w['context_calls'], last_binaries=w['context_binaries'], expanded_layers=w['shared_counts']['v_expand'])
                    for w in row['attention_workers']]
        return metrics(row) | {"pv_workers":proofs,"attention_dispatch":dispatch,"fixed_decode_workers": replaced,"""


TEACHER_METHODS = """
    def flagos_tv_begin(self, mode, iteration):
        import pv_teacher
        pv_teacher.begin(self.rank,mode,iteration)
        self.flagos_fixed_request.begin()
        return self.rank

    def flagos_tv_finish(self):
        import pv_teacher
        replaced=self.flagos_fixed_request.finish()
        return dict(replaced=replaced, **pv_teacher.finish(self.rank))

    def flagos_tv_summary(self):
        import pv_teacher
        return pv_teacher.summarize(self.rank)
"""

TASK_PHASE = """
        if pv_cfg.get("tasks") is not None:
            from tokenizers import Tokenizer
            from e2e_bench_common import token_hash
            from paired_tasks import workload,score,get_benchmark,long_pair,benchmark_score
            long_rows=get_benchmark() if pv_cfg.get("benchmark") else None
            tok=Tokenizer.from_file("/models/int8/tokenizer.json")
            suite=pv_cfg["tasks"]
            report["tasks"]=[]
            for index in range(pv_cfg["task_count"]):
                ids,case=long_pair(long_rows,index) if long_rows is not None else workload(tok,suite,index,INPUT_TOKENS)
                target=case.pop("answer")
                case.update(input_sha=token_hash(ids),suite=suite)
                offset=(index//4+index+suite)%2
                order=["frozen","int8"][::1-2*offset]
                case["order"]=order
                for name in order:
                    label=f"pv-{name}-task-{index}"
                    enable(engine,"flagos_select_pv",name)
                    start=get_test_workers("arg_cache")
                    entry=run(candidate,label)
                    workers=validate(name)
                    end=sorted(get_workers(engine,"flagos_host_decode_status"),key=lambda z:z["rank"])
                    calls=[]
                    for rn,(prev,now) in enumerate(zip(start,end,strict=True)):
                        assert rn==prev["rank"]==now["rank"] and now["active"]==prev["active"]
                        assert now["graph_fallbacks"]==prev["graph_fallbacks"]
                        calls.append(now["graph_calls"]-prev["graph_calls"])
                    assert calls==[127,127]
                    got=pv_ids.pop(label)
                    assert len(got)==OUTPUT_TOKENS and entry["output_token_sha256"]==token_hash(list(got))
                    metrics_task=(benchmark_score if long_rows is not None else score)(tok,got,target)
                    case[name]=dict(**metrics_task,replays=calls,elapsed_ms=[1000*entry[z] for z in ('prefill_s','decode_s','wall_s')],hits=[len(w["hits"]) for w in workers])
                if long_rows is not None:
                    # Third pass on every request, outside timing and scoring.
                    # Feed the frozen state to both arms at every layer.
                    label=f"pv-shadow-task-{index}"
                    enable(engine,"flagos_select_pv","shadow")
                    get_test_workers("arg_cache")
                    run(candidate,label)
                    pv_ids.pop(label)
                    workers=validate("shadow")
                    audited=[]
                    for worker in workers:
                        assert len(worker["checks"])==144
                        for check in worker["checks"]:
                            assert check["rejection_exact"]
                            if check["flag_diff"]:
                                proof = check["mask_proof"]
                                assert proof["both_match"] and proof["method"] == "forced_union_v1"
                                case.setdefault("guard_proofs", []).append([worker["rank"],check["layer"],check["context"],proof])
                            audited.append([worker["rank"],check["layer"],check["context"],
                                  check["sq_error"],check["sq_norm"],check["l2"],
                                  check["p99"],check["rejects"],check["flag_diff"]])
                    case["audit"]=audited
                report["tasks"].append(case)
                print("PV_TASK",suite,index,case["kind"],case["frozen"]["correct"],case["int8"]["correct"],flush=True)
                if index%4==3:
                    write(output,report)
"""

TEACHER_PHASE = """
        if pv_cfg.get("teacher"):
            # The reference continuation was generated naturally by this engine.
            # For every arm and repeat feed back that exact prefix, while reading
            # the logits before normal sampling. These requests are NEVER timed.
            from e2e_bench_common import token_hash
            trajectory = pv_ids["pv-frozen-repeat"]
            sha_teacher = token_hash(list(trajectory))
            enable(engine,"flagos_install_fixed_decode",list(trajectory))
            teacher_arms=["frozen","int8"]
            orders=[]
            for rep in range(max(4,len(teacher_arms))):
                i=rep%len(teacher_arms)
                order=teacher_arms[i:]+teacher_arms[:i]
                orders.append(order)
                for name in order:
                    label='pv-'+name+'-teacher-'+str(rep)
                    enable(engine,"flagos_select_pv",name)
                    enable(engine,"flagos_tv_begin",name,rep)
                    entry=run(candidate,label)
                    observed=sorted(get_workers(engine,'flagos_tv_finish'),key=lambda t:t['rank'])
                    assert [t['length'] for t in observed]==[128,0] and all(t['replaced']==128 for t in observed)
                    assert tuple(pv_ids[label]) == trajectory and entry['output_token_sha256']==sha_teacher
                    validate(name)
            final=sorted(get_workers(engine,'flagos_tv_summary'),key=lambda x:x['rank'])
            report["next_token"]=dict(continuation_sha=sha_teacher,orders=orders,**final[0])
"""


def add_gate_reference(m, stage):
    """Keep the archive guard and add a separate check for the actual Fixpipe rounding order."""
    gate = stage / "gate_half_vllm_overlay.py"
    m.replace_once(
        gate,
        "        self.scales = {}",
        "        self.sample_gain = {}\n        self.scales = {}",
    )
    m.replace_once(
        gate,
        "                    hidden = scaled_weight.float()",
        """                    packed, _ = self.fixpipe.packed_scales(x, weights_scale)
                    self.sample_gain[layer] = gain, packed.detach().cpu().contiguous()
                    hidden = scaled_weight.float()""",
    )
    m.replace_once(
        gate,
        "            assert torch.isfinite(actual).all().item() and error < 0.01",
        """            # Gate scales are a power of two. The FP16 rounding actually occurs
            # before token_scale is applied, with subsequently fused FP32 activation.
            gain, packed = self.sample_gain[layer]
            # Use the actual scale words supplied to Fixpipe, not its outputs.
            # Keep the archived test below, including its original limits.
            fp_scale=packed[expert].to(torch.int32).view(torch.float32)
            source_scale=channel_scale / gain
            scale_delta=float((fp_scale-source_scale).norm()/source_scale.norm().clamp_min(1e-12))
            assert scale_delta < .001, (self.rank,layer,scale_delta)
            fixed_half=(raw.float()*fp_scale).half().float()
            precise=fixed_half*(token_scale*gain)[:,None]
            projection_error=float((precise-delivered_half).norm()/delivered_half.norm().clamp_min(1e-12))
            pg,pu=precise.chunk(2,dim=-1)
            av=((pg*pu)*torch.reciprocal(torch.exp(-pg)+1.0)).half().float()
            peak=av.abs().amax(1)
            sc=peak*(1./127.)
            code=(av*(127.0/peak.clamp_min(2.**(-24)))[:,None]).round().clamp(-127,127)
            target=code*sc[:,None]
            pv_error=float((actual-target).norm()/target.norm().clamp_min(1e-12))
            print("PV_GATE_CHECK", self.rank, layer, error, half_error, pv_error, scale_delta, projection_error, flush=True)
            assert pv_error < .01, (self.rank,layer,pv_error)
            assert torch.isfinite(actual).all().item() and error < 0.01""",
    )
    m.replace_once(
        gate,
        "relative_l2=error, preact_l2=half_error,",
        "relative_l2=error, fixpipe_order_l2=pv_error, scale_delta=scale_delta, projection_error=projection_error, preact_l2=half_error,",
    )


def patch(m, stage, args, cfg):
    add_gate_reference(m, stage)
    d = stage / "c8_live_joint.py"
    m.replace_once(
        stage / "live_fused_rope.py",
        "            self.pending = state, (q.data_ptr(),",
        "            self.pv_raw = v\n            self.pending = state, (q.data_ptr(),",
    )
    b = stage / "bench_c8_vllm_32k.py"
    if args.heldout:
        # First validate pinned setup. Explicitly change the actual workload and its fingerprint.
        shutil.copyfile(HERE / "heldout.py", stage / "heldout.py")
        m.replace_once(
            b,
            "    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling",
            """    from heldout import tokens
    from e2e_bench_common import token_hash
    ids = tokens(INPUT_TOKENS)
    assert len(ids) == 32768 and token_hash(ids) != config["input_token_sha256"]
    config = dict(config, input_token_sha256=token_hash(ids), input_kind="synthetic-zh-weather-v1")
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling""",
        )
    if args.transfer:
        shutil.copyfile(HERE / "heldout.py", stage / "heldout.py")
        # Keep the archived calibration request. Switch only after it has
        # populated the static K and V scales, before the first real reference.
        key = (
            '    report["calibration"] = metrics(run("post_pack", "rope-calibration"))'
        )
        m.replace_once(
            b,
            key,
            key
            + """
    from heldout import code_prompt
    from e2e_bench_common import token_hash
    report["calibration_input_sha256"] = config["input_token_sha256"]
    ids = code_prompt(INPUT_TOKENS)
    assert len(ids)==INPUT_TOKENS and token_hash(ids)!=config["input_token_sha256"]
    config = dict(config, input_token_sha256=token_hash(ids), input_kind="synthetic-python-static-kv-v1")
    report["config"] = config""",
        )
    if args.shift:
        m.replace_once(
            b,
            "from heldout import code_prompt",
            "from heldout import shift_prompt as code_prompt",
        )
        m.replace_once(
            b, "synthetic-python-static-kv-v1", "synthetic-zh-catalog-shift-v1"
        )
    if args.float_qk:
        m.replace_once(
            stage / "live_fused_rope.py",
            "            self.pv_raw = v",
            """            import live_probe
            if live_probe.MODE == "shadow":
                shadow_pv = tuple(torch.empty_like(x) for x in (q, k, v))
                original(data, *shadow_pv, *args[4:], **kwargs)
                assert v.equal(shadow_pv[2])
                self.pv_ref = shadow_pv[:2]
            self.pv_raw = v""",
        )
    m.replace_once(
        d,
        '        root = Path("/result") / f"c8-joint-rank{runtime.rank}"',
        '        binaries["pv"] = Path("/mid-ab/pv.o")\n        root = Path("/result") / f"c8-joint-rank{runtime.rank}"',
    )
    if cfg.get("no_expand"):
        # In the mixed mode, every post-8K consumer reads private V8.
        # The fallback constructs its own sparse FP16 values from the cache.
        m.replace_once(
            d,
            "    stage_value = context == 2 * QUERY",
            "    stage_value = context == 2 * QUERY\n    expanded = stage_value",
        )
        m.replace_once(
            d,
            "        if stage_value:\n            shared.prepare_value(state.packed[1], state.scales[1])",
            "        import live_probe\n        expanded = stage_value and live_probe.MODE != 'int8'\n        if expanded:\n            shared.prepare_value(state.packed[1], state.scales[1])",
        )
        m.replace_once(
            d,
            'runtime.shared_counts["v_expand"] += int(stage_value)',
            'runtime.shared_counts["v_expand"] += int(expanded)',
        )
        m.replace_once(
            b,
            '(q_total, counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, LAYERS, LAYERS)',
            '(q_total, counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, 0 if label.startswith("pv-int8-") else LAYERS, LAYERS)',
        )
    if cfg.get("teacher"):
        shutil.copyfile(HERE / "pv_teacher.py", stage / "pv_teacher.py")
        m.replace_once(
            stage / "fixed_decode_tokens.py",
            "        result = self.original(logits, spec_decode_metadata)",
            "        if self.active:\n            import pv_teacher\n            pv_teacher.observe(logits)\n        result = self.original(logits, spec_decode_metadata)",
        )
    if cfg.get("mid_sha"):
        m.replace_once(
            d,
            '        binaries["pv"] = Path("/mid-ab/pv.o")',
            '        binaries["pv"] = Path("/mid-ab/pv.o")\n        binaries["pv16"] = Path("/mid-ab/pv16.o")',
        )
        m.replace_once(
            b,
            '"16384": state["shared_ids"]["f16"]',
            '"16384": state["shared_ids"]["pv16" if label.startswith("pv-int8-") else "f16"]',
        )
    m.replace_once(
        d,
        "        result = shared.attend(state.packed, state.scales, context, output, mode, prepared=prepared, observe=check)",
        DISPATCH,
    )
    m.replace_once(
        b,
        "    def flagos_prefill_swiglu_only(",
        METHODS
        + (TEACHER_METHODS if cfg.get("teacher") else "")
        + "    def flagos_prefill_swiglu_only(",
    )
    if args.heldout or args.natural:
        # A different prompt cannot use the pinned continuation. Finish the
        # untimed natural-generation check before constructing FixedRequestReplay.
        key = "    replay = FixedRequestReplay(engine, config)"
        # Keep temporary IDs in memory only. Persist just digests and agreement.
        m.replace_once(
            b, "    def request(label,", "    pv_ids = {}\n    def request(label,"
        )
        old = "        row, _ = one_request(engine, ids, sampler, arm, attention, moe, label, physical_sha=active_attention,down_sha=active_down)"
        m.replace_once(
            b,
            old,
            old.replace("row, _", "row, pv_tokens")
            + "\n        if label.startswith('pv-'):\n            pv_ids[label] = tuple(pv_tokens)",
        )
        alternate = SHADOW.replace(
            "    run(candidate,'pv-shadow')", "    held = run(candidate,'pv-shadow')"
        ).replace(
            "        report['shadow_only'] = True",
            """        report['shadow_only'] = True
        report['natural_frozen_sha'] = held['output_token_sha256']
        enable(engine,'flagos_select_pv','int8')
        free = run(candidate,'pv-int8-unforced')
        report['natural_int8_sha'] = free['output_token_sha256']
        report['natural_workers'] = validate('int8')
        def agreement(a,b):
            x,y = pv_ids[a], pv_ids[b]
            assert len(x) == len(y) == OUTPUT_TOKENS
            return dict(same_positions=sum(i==j for i,j in zip(x,y)),
                        same_prefix=next((i for i in range(len(x)) if x[i]!=y[i]),len(x)))
        enable(engine,'flagos_select_pv','frozen')
        again = run(candidate,'pv-frozen-repeat')
        validate('frozen')
        enable(engine,'flagos_select_pv','int8')
        twice = run(candidate,'pv-int8-repeat')
        validate('int8')
        report['natural_checks'] = dict(
            frozen_repeat=agreement('pv-shadow','pv-frozen-repeat'),
            int8_repeat=agreement('pv-int8-unforced','pv-int8-repeat'),
            frozen_int8=agreement('pv-frozen-repeat','pv-int8-repeat'))
""",
        )
        if cfg.get("tasks") is not None:
            shutil.copyfile(HERE / "paired_tasks.py", stage / "paired_tasks.py")
            alternate = alternate.replace(
                "        write(output,report)",
                TASK_PHASE + "        write(output,report)",
            )
            assert alternate.count('report["tasks"]=[]') == 1
        if cfg.get("teacher"):
            alternate = alternate.replace(
                "        write(output,report)",
                TEACHER_PHASE + "        write(output,report)",
            )
            assert alternate.count('report["next_token"]') == 1
        m.replace_once(b, key, alternate + key)
    else:
        m.replace_once(b, '    modes = ("serial", "pipe8")', SHADOW)
    m.replace_once(
        b,
        '        enable(engine, "flagos_prefill_swiglu_only", mode == "pipe8")',
        '        enable(engine,"flagos_select_pv",mode)\n        enable(engine,"flagos_prefill_swiglu_only",True)',
    )
    m.replace_once(
        b, 'return metrics(row) | {"fixed_decode_workers": replaced,', REPORT
    )
    m.replace_once(b, "    warmups, rounds =", "    import json\n    warmups, rounds =")
    control = '"s8"'
    for context in (24576, 32768):
        old = f'"{context}": state["shared_ids"]["s8"]'
        m.replace_once(
            b,
            old,
            f'"{context}": state["shared_ids"]["pv" if label.startswith("pv-int8-") and {context} in {cfg["contexts"]} and 47 in {cfg["layers"]} else {control}]',
        )
    x = b.read_text()
    assert x.count('mode == "pipe8"') == 3
    x = x.replace('mode == "pipe8"', "True").replace(
        'f"prefill-swiglu-audit-{mode}"', 'f"pv-{mode}-audit"'
    )
    x = x.replace('f"prefill-swiglu-{target}-{mode}-{i}"', 'f"pv-{mode}-{target}-{i}"')
    b.write_text(x)
    m.replace_once(
        stage / "run.sh", "FLAGOS_32K_ROUNDS=12", f"FLAGOS_32K_ROUNDS={args.rounds}"
    )
    for f in (b, d):
        compile(f.read_text(), str(f), "exec")


def main():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.set_defaults(name="pv8")
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--board", type=int, required=True)
    cli.add_argument("--rounds", type=int, default=0)
    cli.add_argument(
        "--mid",
        type=Path,
        required=True,
        help="16K companion build from run.py --context 16384",
    )
    cli.set_defaults(layers=list(range(48)))
    cli.set_defaults(contexts=[16384, 24576, 32768])
    cli.add_argument("--capture", action="store_true")
    cli.add_argument("--raw", action="store_true")
    cli.add_argument(
        "--heldout",
        action="store_true",
        help="Untimed independent input, never mixed with performance pairs",
    )
    cli.add_argument(
        "--float-qk",
        action="store_true",
        help="Untimed post-RoPE BF16 Q/K samples for FP32 attention reference",
    )
    cli.add_argument(
        "--all-q",
        action="store_true",
        help="Capture all BF16 query rows for exhaustive checks",
    )
    cli.add_argument(
        "--natural",
        action="store_true",
        help="Untimed natural generation with the frozen prompt, no forced decode",
    )
    cli.add_argument(
        "--no-expand",
        action="store_true",
        required=True,
        help="Skip the old whole-V expansion only when 16/24/32K all switch",
    )
    cli.add_argument(
        "--transfer",
        action="store_true",
        help="Untimed Python test prompt, reusing the frozen prompt's K and V calibration",
    )
    cli.add_argument(
        "--teacher",
        action="store_true",
        help="Untimed, identical-prefix distribution check against same-process controls",
    )
    cli.add_argument(
        "--shift",
        action="store_true",
        help="Untimed change of format after 8K. Use archived K/V calibration.",
    )
    cli.add_argument(
        "--tasks",
        type=int,
        choices=range(10),
        help="Run a fixed synthetic retrieval set without teacher forcing",
    )
    cli.add_argument("--task-count", type=int, default=32, choices=range(1, 33))
    cli.add_argument(
        "--longbench", type=Path, help="One prepared, fixed-length LongBench v2 block"
    )
    args = cli.parse_args()
    if args.longbench is not None:
        if args.tasks is not None or args.shift or set(args.layers) != set(range(48)):
            cli.error("Use --longbench separately on all 48 layers")
        args.tasks = 0
    if args.tasks is not None and (
        not args.natural
        or args.shift
        or args.teacher
        or args.heldout
        or args.transfer
        or args.rounds
        or args.capture
        or not args.mid
        or not args.no_expand
    ):
        cli.error("Use --tasks only with --rounds 0 --natural --mid ... --no-expand")
    if args.shift:
        if args.transfer:
            cli.error("--shift selects its own transfer prompt")
        args.transfer = True
    if args.transfer:
        if args.heldout or args.natural:
            cli.error("--transfer selects its own prompt")
        args.natural = True
    if args.teacher and (
        args.rounds or not args.no_expand or not (args.natural or args.heldout)
    ):
        cli.error(
            "--teacher requires --no-expand and --natural, --heldout or --transfer without timings"
        )
    if args.no_expand and not args.mid:
        cli.error("--no-expand requires --mid")
    if args.all_q:
        assert args.float_qk
    if args.heldout or args.natural:
        assert args.rounds == 0
    if args.float_qk:
        assert args.capture and args.raw and not args.rounds
    assert not args.raw or args.capture
    assert 0 <= args.rounds <= 32 and 0 <= args.board < 8
    assert set(args.layers) <= set(range(48))
    m = original(args.source)
    root, stage, out = stage_c8(m, args.board)
    center_sha = m.digest(HERE / "center_runtime.py")

    def validate_source(work, mid):
        source = work / REPLAY / "input"
        result = m.read(source.parent / "report.json")
        digest = m.digest(source / (args.name + ".o"))
        expected = m.F16 if mid else m.BASELINE
        assert result["completed"] and result["sha256"][args.name] == digest != expected
        assert result["sha256"]["f16" if mid else "s8"] == expected
        assert result["config"]["board"] == args.board and "ranks" in result
        assert (
            result["config"]["mid"] == mid
            and result["config"]["wide"] == mid
            and result["config"]["center_sha256"] == center_sha
        )
        for rank in ("0", "1"):
            record = result["ranks"][rank]
            for case in ("normal", "stress", "boundary"):
                trial = record[case][args.name]
                assert not trial["flag_diff"] and trial["rejection_exact"]
        return source, digest

    source, digest = validate_source(args.work, False)
    second, mid_sha = validate_source(args.mid, True)
    args.contexts = [16384, 24576, 32768]
    shutil.copyfile(second / (args.name + ".o"), stage / "pv16.o")
    cfg = {
        "sha": digest,
        "center_sha256": center_sha,
        "mid_sha": mid_sha,
        "no_expand": args.no_expand,
        "wide": m.read(args.work / REPLAY / "report.json")["config"].get("wide", False),
        "all_q": args.all_q,
        "name": args.name,
        "board": args.board,
        "contexts": args.contexts,
        "layers": args.layers,
        "capture": args.capture,
        "raw": args.raw,
        "float_qk": args.float_qk,
        "heldout": args.heldout,
        "natural": args.heldout or args.natural,
        "transfer": args.transfer,
        "baseline": m.BASELINE,
        "stage_sha": m.digest(stage / "bench_c8_vllm_32k.py"),
    }
    if args.longbench is not None:
        # Include a separate frozen-state audit for every long-text example.
        from paired_tasks import load_block

        block = load_block(args.longbench, stage)
        cfg["benchmark"] = block
        args.task_count = block["count"]
    if args.tasks is not None:
        cfg.update(
            tasks=args.tasks,
            task_count=args.task_count,
            task_sha=m.digest(HERE / "paired_tasks.py"),
        )
    if args.shift:
        cfg["shift"] = True
    if args.teacher:
        cfg["teacher"] = True
    m.save(stage / "pv_config.json", cfg)
    shutil.copyfile(source / (args.name + ".o"), stage / "pv.o")
    shutil.copyfile(
        source / "c8_paged_int8_pv_runtime.py", stage / "c8_paged_int8_pv_runtime.py"
    )
    for file in ("live_probe.py", "center_runtime.py"):
        shutil.copyfile(HERE / file, stage / file)
    patch(m, stage, args, cfg)
    if cfg.get("tasks") is not None:
        limit = 2800 if args.longbench is not None else 1600
        m.replace_once(
            stage / "run.sh", "20s 1000s docker run", f"20s {limit}s docker run"
        )
    print("PAIRED", out / "paired", flush=True)
    subprocess.run(["bash", stage / "run.sh", root], check=True)
    final = m.read(out / "paired/c8-result.json")
    assert final["pv"] == cfg and len(final["pv_shadow"]) == 2
    assert final.get("completed") if args.rounds else final.get("shadow_only")
    if args.teacher:
        assert final["next_token"]["positions"] == 128
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
