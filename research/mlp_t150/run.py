"""Frozen-model MLP driver. Exports pinned sources into an isolated job."""

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import statistics
import subprocess
import sys

import tp_modes

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "pv_quant"))
import handoff as hf  # noqa: E402
from handoff import save, digest, choose  # noqa: E402

BASELINE = "5faa5c074ade4ec0cee248952ef0b1055c0e46f0"
# Changes to shared consumers (RMS, Attention, dense GEMM) are not allowed.
SOURCES = (
    "qwen3_int8/t150_moe.py",
    "portable/swiglu.py",
    "qwen3_int8/int8_gemm.py",
    "qwen3_int8/vllm_t150_portable.py",
    "qwen3_int8/vllm_t150_ixformer.py",
)


def change(path, old, new, n=1):
    src = path.read_text()
    if src.count(old) != n:
        raise ValueError((path, src.count(old), old))
    path.write_text(src.replace(old, new))


def overlay(tree, args, job):
    # A diagnostic can load the exact timed code without changing either source tree.
    source_root = getattr(args, "memory_source", None) or BASE
    source_dir = source_root / "research/mlp_t150"
    m = tree / "qwen3_int8"
    variant = args.variant
    probe = variant == "probe"
    candidate = variant != "frozen"
    bench = m / "bench_vllm_graph_32k.py"
    moe = m / "t150_moe.py"
    runtime = m / "vllm_t150_portable.py"
    paths = list(SOURCES)
    srcs = {}
    if candidate:
        for rel in SOURCES:
            a, b = source_root / rel, tree / rel
            srcs[rel] = digest(a)
            if b == runtime:
                # Reapply only the editable MoE function over the PV-patched runtime.
                start, end = "def moe(", "\n\n@cache\ndef install("
                candidate_src = a.read_text()
                raw = subprocess.check_output(
                    ["git", "show", hf.PIN + ":" + rel], cwd=BASE
                ).decode()

                def cut(t):
                    left, r = t.index(start), t.index(end, t.index(start))
                    return t[:left], t[left:r], t[r:]

                p, func, q = cut(candidate_src)
                p0, _, q0 = cut(raw)
                if p != p0 or q != q0:
                    raise ValueError(
                        "edit the MoE body only, keep PV, RMS and dense frozen"
                    )
                p1, _, q1 = cut(b.read_text())
                b.write_text(p1 + func + q1)
            else:
                if rel.endswith(("vllm_t150_ixformer.py", "int8_gemm.py")) and digest(
                    b
                ) != digest(a):
                    raise ValueError(
                        "put MLP changes in mlp_kernels, keep shared projections frozen"
                    )
                shutil.copyfile(a, b)
    if probe:
        change(moe, "_expand_expert_input", "_probe_expand_expert_input", 2)
    shutil.copyfile(source_dir / "worker.py", m / "mlp_worker.py")
    paths.append("qwen3_int8/mlp_worker.py")
    change(
        bench,
        '    portable = os.environ.get("FLAGOS_T150_PORTABLE") == "1"\n    if portable:',
        '    import mlp_worker as _mw\n    _mw.install()\n    portable = os.environ.get("FLAGOS_T150_PORTABLE") == "1"\n    if portable:',
    )
    change(
        bench,
        "        pv_runtime.begin(arm)",
        "        pv_runtime.begin(arm)\n        _mw.begin(self.rank)",
    )
    change(
        bench,
        '            "rank": self.rank,',
        '            "rank": self.rank,\n            "mlp":_mw.finish(),',
    )
    # No MLP fallback is valid for either of these serving shapes.
    call = "        down = expert_products(layer, codes, scales, ids, ixf.moe_compute_token_index, output_dtype=x.dtype)"
    change(
        runtime,
        call,
        "        import mlp_worker as _audit\n"
        "        if rows == 8192:\n"
        "            _audit.entered(layer, codes, scales, ids, topk_weights, x)\n"
        "        elif rows == 1:\n"
        "            _audit.decode_capture(codes,scales,ids,topk_weights,x)\n"
        + call
        + '\n        if rows in (8192, 1) and down is None:\n            raise RuntimeError("unexpected MoE fallback")',
    )
    if variant not in ("frozen", "probe"):
        for path, module in (
            ("candidate.py", "mlp_candidate"),
            ("mlp_kernels.py", "mlp_kernels"),
        ):
            shutil.copyfile(source_dir / path, m / (module + ".py"))
            paths.append("qwen3_int8/" + module + ".py")
            srcs["research/mlp_t150/" + path] = digest(source_dir / path)
        change(
            runtime,
            call,
            "        if rows == 8192 and _audit.enabled():\n"
            "            down = _audit.products(layer, codes, scales, ids, ixf.moe_compute_token_index, x.dtype)\n"
            "        else:\n    " + call,
        )
    extras = []
    tp_codec = getattr(args, "tp_codec", "none")
    decode_packet = getattr(args, "decode_packet", False)
    if decode_packet:
        if (
            args.decode != "down"
            or (args.paired and not getattr(args, "pair_tp", False))
            or variant not in ("dual_square", "dual_plan")
        ):
            raise ValueError(
                "packet requires one fixed Decode graph and contracted Down"
            )
        extras.extend(["peer_combine.py", "decode_packet.py"])
        if getattr(args, "panel", False):
            extras.append("sum_contract.py")
        change(
            runtime,
            "        import mlp_worker as _audit",
            "        import mlp_worker as _audit\n        import tp_path as _packet\n        _packet.prepare_packet()",
        )
        original_reduce = "            return ixf.moe_output_reduce_sum("
        change(
            runtime,
            original_reduce,
            "            if rows==1 and torch.cuda.is_current_stream_capturing():\n                return _packet.packet(down, topk_weights, panel="
            + str(getattr(args, "panel", False))
            + ", profile="
            + str(args.profile)
            + ")\n"
            + original_reduce,
        )
    if tp_codec != "none" or decode_packet:
        extras.extend(["tp_codec.py", "tp_path.py", "tp_modes.py"])
        if tp_codec in tp_modes.SEQUENCE:
            if tp_codec in tp_modes.ROUTE and (
                not args.split_router
                or args.topk != "both"
                or getattr(args, "capture", False)
            ):
                raise ValueError(
                    "local routing requires matched split router, without full-size fixture capture"
                )
            if tp_codec in tp_modes.DEFERRED:
                extras.append("seq_joint.py")
            if tp_codec in tp_modes.PUSH:
                extras.append("seq_push.py")
                if tp_codec in tp_modes.PIPE:
                    extras.append("seq_interleave.py")
                    if (
                        tp_codec in tp_modes.WAVE - tp_modes.LINE
                        or tp_modes.control(tp_codec) in tp_modes.WAVE - tp_modes.LINE
                        and getattr(args, "pair_tp", False)
                    ):
                        extras.append("seq_uneven.py")
                    if tp_codec in tp_modes.WIRE:
                        extras.append("seq_stream.py")
                    if tp_codec in tp_modes.OWNER:
                        extras.append("owner_split.py")
                    if tp_codec in tp_modes.LINE:
                        extras.append("seq_contiguous.py")
                    if tp_codec in tp_modes.PROTECTED:
                        extras.append("seq_precision.py")
                    if tp_codec in tp_modes.STAGING and getattr(args, "panel", False):
                        extras.append("seq_guard_reference.py")
                if not decode_packet:
                    extras.append("peer_combine.py")
            assert variant == "dual_square"
            if getattr(args, "panel", False):
                extras.extend(["tp_reference.py", "seq_panel.py"])
                if getattr(args, "round_sweep", False):
                    extras.append("round_sweep.py")
            assert args.gate_silu == "boundary" and not getattr(
                args, "paired_reference", False
            )
            extras.extend(
                [
                    "tp_precision.py",
                    "tp_float.py",
                    "seq_path.py",
                    "seq_shard.py",
                    "seq_down.py",
                ]
            )
        if tp_codec in tp_modes.COLUMNS:
            assert variant == "dual_square" and args.gate_silu == "boundary"
            extras.extend(
                [
                    "tp_concurrent.py",
                    "seq_contiguous.py",
                    "seq_interleave.py",
                    "seq_joint.py",
                    "seq_down.py",
                    "seq_shard.py",
                    "seq_push.py",
                    "tp_float.py",
                    "tp_precision.py",
                ]
            )
            if "peer_combine.py" not in extras:
                extras.append("peer_combine.py")
            if getattr(args, "panel", False):
                extras.append("tp_reference.py")
        if tp_codec in (tp_modes.STRIPED, tp_modes.NINE):
            assert variant == "dual_square", "alternate layout requires dual_square"
            extras.extend(["tp_precision.py", "tp_float.py"])
            if tp_codec == tp_modes.STRIPED:
                extras.append("stripe.py")
                if getattr(args, "panel", False):
                    extras.append("tp_reference.py")
            else:
                extras.extend(["tp_nine.py", "tp_reference.py"])
        if tp_codec in tp_modes.BITPLANE or tp_codec in tp_modes.FLOAT:
            extras.append("tp_precision.py")
            if tp_codec in tp_modes.FLOAT:
                extras.append("tp_float.py")
            if getattr(args, "panel", False):
                extras.append("tp_reference.py")
        original_reduce = "            return ixf.moe_output_reduce_sum("
        change(
            runtime,
            original_reduce,
            '            if rows==8192 and _audit.enabled() and _audit.active_codec()!="none":\n                return _audit.tp_sum(down,topk_weights)\n'
            + original_reduce,
        )
    act = getattr(args, "act", "frozen")
    window = getattr(args, "window", False)
    if window:
        extras.append("top8.py")
    if act != "frozen" or getattr(args, "panel", False):
        extras.append("rounding.py")
    if variant in (
        "dual_fan",
        "dual_flow",
        "dual_plan",
        "dual_square",
        "dual_count",
        "dual_atomic",
    ):
        extras.append("fanout.py")
    if variant in (
        "dual_span",
        "dual_flow",
        "dual_plan",
        "dual_square",
        "dual_count",
        "dual_atomic",
    ):
        extras.append("down_store.py")
    if variant in ("dual_plan", "dual_square", "dual_count", "dual_atomic"):
        extras.append("order.py")
    for name in extras:
        shutil.copyfile(source_dir / name, m / name)
        paths.append("qwen3_int8/" + name)
        srcs["research/mlp_t150/" + name] = digest(source_dir / name)
    if args.split_router:
        name = "router_split.py"
        shutil.copyfile(source_dir / name, m / name)
        paths.append("qwen3_int8/" + name)
        srcs["research/mlp_t150/" + name] = digest(source_dir / name)
    if args.topk != "frozen":
        name = "decode_routing.py"
        shutil.copyfile(source_dir / name, m / name)
        paths.append("qwen3_int8/" + name)
        srcs["research/mlp_t150/" + name] = digest(source_dir / name)
    if args.decode != "frozen":
        name = "decode_kernels.py"
        shutil.copyfile(source_dir / name, m / name)
        paths.append("qwen3_int8/" + name)
        srcs["research/mlp_t150/" + name] = digest(source_dir / name)
    if args.paired:
        change(
            bench,
            "assert args.repeats==len(samples)",
            "assert args.repeats==len(samples)*2",
        )
        change(
            bench,
            'item = samples[index] if stage=="samples" else None',
            'item = samples[index//2] if stage=="samples" else None',
        )
    if args.profile:
        instrument(m, bench, runtime)
    panel = getattr(args, "panel", False)
    if panel:
        for name in ("panel", "reference"):
            dest = m / ("mlp_" + name + ".py")
            shutil.copyfile(source_dir / (name + ".py"), dest)
            paths.append("qwen3_int8/" + dest.name)
            srcs["research/mlp_t150/" + name + ".py"] = digest(
                source_dir / (name + ".py")
            )
        change(
            bench,
            "            replay(graph)",
            "            replay(graph)\n            import mlp_panel as _pa\n            _pa.record()",
        )
        where = "        hidden, row_scales = swiglu_int8(gate_up)"
        change(
            moe,
            where,
            where
            + "\n        import mlp_panel as _pa\n        _pa.hidden(gate_up,hidden,row_scales)",
        )
        where = "            _audit.decode_capture(codes,scales,ids,topk_weights,x)"
        change(
            runtime,
            where,
            where
            + "\n            import mlp_panel as _pa\n            _pa.remember(layer,codes,scales,ids,topk_weights)",
        )
        change(
            runtime,
            "            return ixf.moe_output_reduce_sum(",
            "            result=ixf.moe_output_reduce_sum(",
        )
        change(
            runtime,
            "            )\n\n    src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index",
            "            )\n            if rows==1:\n                _pa.ready(down,result)\n            return result\n\n    src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index",
        )
    if tp_codec in tp_modes.CALIBRATED:
        name = "warmcal.py"
        shutil.copyfile(source_dir / name, m / name)
        srcs["research/mlp_t150/" + name] = digest(source_dir / name)
        change(
            bench,
            "    tok, samples = inputs()",
            f"    tok, samples = inputs()\n    from warmcal import warmup_ids\n    ids = warmup_ids(tok, ids, text_only={tp_codec in tp_modes.TEXT_CAL})\n    report['placement_input_sha256'] = token_hash(ids)",
        )
    if getattr(args, "memory_probe", False):
        # Keep the timed worker and its module hashes unchanged for normal runs.
        name = "memory_probe.py"
        shutil.copyfile(HERE / name, m / name)
        paths.append("qwen3_int8/" + name)
        srcs["research/mlp_t150/" + name] = digest(HERE / name)
        change(
            m / "mlp_worker.py",
            "    N += 1\n",
            "    N += 1\n    import memory_probe\n    memory_probe.begin()\n",
        )
        change(
            m / "mlp_worker.py",
            "    return rec\n",
            '    import memory_probe\n    memory_probe.end(OUT, CONFIG["tp_codec"], RANK, N)\n    return rec\n',
        )
    hashes = {k: digest(tree / k) for k in paths}
    meta = dict(
        sources=hashes,
        worktree=srcs,
        variant=variant,
        decode=args.decode,
        topk=args.topk,
        split_router=args.split_router,
        profile=args.profile,
        panel=panel,
        round_sweep=getattr(args, "round_sweep", False),
        gate_silu=getattr(args, "gate_silu", "frozen"),
        act=act,
        window=window,
        tp_codec=tp_codec,
        decode_packet=decode_packet,
        capture=args.capture,
        placement_log=getattr(args, "placement_log", False),
        paired=args.paired,
        pair_tp=getattr(args, "pair_tp", False),
        paired_reference=getattr(args, "paired_reference", None),
        input_digest=digest(m / "stage_inputs.json"),
        driver=digest(bench),
    )
    if getattr(args, "memory_probe", False):
        meta["memory_probe"] = True
    meta["source_id"] = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()
    save(m / "mlp_config.json", meta)
    save(job / "mlp.json", meta)
    return meta


def instrument(m, bench, runtime):
    shutil.copyfile(HERE / "graph_scopes.py", m / "mlp_scopes.py")
    change(
        bench,
        "    _mw.install()",
        "    _mw.install()\n    import mlp_scopes as _dp\n    _dp.install()",
    )
    change(
        bench,
        "            replay(graph)",
        """            step=self.flagos_graph_replays+1
            _dp.before_replay(graph,step)
            replay(graph)
            _dp.record_replay(graph,step)""",
    )
    change(
        bench,
        "        _mw.begin(self.rank)",
        "        _mw.begin(self.rank)\n        _dp.begin_request()",
    )
    change(
        bench,
        '            "rank": self.rank,',
        '            "rank": self.rank,\n            "segments":_dp.finish_request(),',
    )
    change(
        bench,
        '        report["profiled_request"] = measure(engine, ids, output, sampler, args.repeats)',
        '        report["profiled_request"] = measure(engine, ids, output, sampler, args.repeats, "full_block127")\n'
        '        report["profiled_request"].pop("_tokens")',
    )
    change(
        m / "run_t150_portable.sh",
        "--model /models/int8",
        "--request-trace-after /reports/kernel.json --model /models/int8",
    )
    # Scope changes add observation nodes to a diagnostic graph only.
    mo = m / "t150_moe.py"
    change(
        mo,
        "        gate_up = route_gemv",
        '        from mlp_scopes import transition\n        transition("gate",True)\n        gate_up = route_gemv',
    )
    change(
        mo,
        "        hidden, row_scales = swiglu_int8(gate_up)",
        '        transition("gate",False)\n        transition("swiglu",True)\n        hidden, row_scales = swiglu_int8(gate_up)\n        transition("swiglu",False)',
    )
    change(
        mo,
        "        return route_gemv(hidden",
        '        transition("down",True)\n        proj = route_gemv(hidden',
    )
    change(
        mo,
        "                          broadcast_input=False)\n",
        '                          broadcast_input=False)\n        transition("down",False)\n        return proj\n',
    )
    change(
        runtime,
        "            return ixf.moe_output_reduce_sum(",
        '            from mlp_scopes import transition\n            transition("reduce",True)\n            result = ixf.moe_output_reduce_sum(',
    )
    change(
        runtime,
        "            )\n\n    src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index",
        '            )\n            transition("reduce",False)\n            return result\n\n    src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index',
    )


def check(job, runinfo, samples, save_file=True):
    folder = job.parent.parent / job.name
    report = json.loads((folder / "requests.json").read_bytes())
    compiled = {}
    policy = None
    runinfo = {"topk": "frozen", **runinfo}
    for rank in (0, 1):
        d = json.loads((folder / f"mlp-r{rank}.json").read_bytes())
        assert d["rank"] == rank and d["loaded"] == runinfo["sources"]
        counts = {}
        for obj in d["jit"]:
            k = obj["name"]
            counts[k] = counts.get(k, 0) + obj["first_warmup"]
        codec = runinfo.get("tp_codec", "none")
        assert codec in tp_modes.OPTIONS
        sequence = 4 * tp_modes.SEQUENCE.get(codec, 0)
        if sequence:
            memory = json.loads((folder / f"seq-r{rank}.json").read_bytes())
            assert (
                memory["rank"] == rank
                and memory["layers"] * 4 == sequence
                and memory["weight_bytes"]
                >= (
                    288
                    if runinfo.get("panel")
                    else sequence * (24 if codec in tp_modes.PARTIAL else 72)
                )
                * 1024**2
                and bool(memory.get("streamed_for_audit")) == bool(runinfo.get("panel"))
            ), memory
            if codec in tp_modes.PARTIAL:
                diag = bool(runinfo.get("panel") or runinfo.get("pair_tp"))
                budget = tp_modes.weight_budget(codec, diag)
                assert diag == memory["full_shape_for_diagnostics"]
                assert memory["executed_peer_rows"] == (
                    128 if runinfo.get("pair_tp") else tp_modes.PARTIAL[codec]
                )
                assert memory["weight_bytes"] == (
                    budget // 48 if runinfo.get("panel") else budget
                )
                assert memory["calibration"] == "first_warmup_chunk"
                layers = memory["peer_gate_experts"]
                assert len(layers) == 48 and all(
                    len(a) == tp_modes.PARTIAL[codec]
                    and a == sorted(set(a))
                    and min(a) >= 0
                    and max(a) < 128
                    for a in layers
                )
                if policy is None:
                    policy = layers
                assert policy == layers
            if codec in tp_modes.PROTECTED:
                assert len(memory["down_scale_peaks"]) == 48 and all(
                    0 <= a <= 1 / 32 for a in memory["down_scale_peaks"]
                )
            if codec in tp_modes.DEFERRED:
                assert memory["equal_weight_scale_layers"] == list(range(48))

        def expected_sequence(label, name):
            hits = 4 * tp_modes.SEQUENCE.get(label, 0)
            if name == "_guard384":
                return hits if label in tp_modes.PROTECTED else 0
            if name in tp_modes.LINE_KERNELS:
                return hits if label in tp_modes.LINE else 0
            if label in tp_modes.LINE and name in ("_wave", "_flush", "_inflate_one"):
                return 0
            if name in ("_overlap", "_last", "_read_plain"):
                return (
                    hits * (3 if name == "_overlap" else 1)
                    if label in tp_modes.WIRE
                    else 0
                )
            if label in tp_modes.WIRE and name in ("_inflate_one", "_weave", "_drain"):
                return 0
            if name in tp_modes.OWNER_KERNELS:
                return hits if label in tp_modes.OWNER else 0
            if label in tp_modes.OWNER and name == "_two_halves":
                return 0
            if name in ("_wave", "_flush"):
                return hits if label in tp_modes.WAVE else 0
            if name in ("_weave", "_drain") and label in tp_modes.WAVE:
                return 0
            if name in ("_piece", "_weave", "_drain"):
                return hits if label in tp_modes.PIPE else 0
            if label in tp_modes.PIPE and name in ("_joint_down", "_send"):
                return 0
            if name == "_joint_down" and label not in tp_modes.DEFERRED:
                return 0
            if name == "_pair_down" and label in tp_modes.DEFERRED:
                return 0
            if name in ("_send", "_inflate_one"):
                return hits if label in tp_modes.PUSH else 0
            if label in tp_modes.PUSH and name in ("_pair_reduce", "_inflate"):
                return 0
            if name == "_inflate" and label in tp_modes.PLAIN:
                return 0
            return hits

        sequence_names = (
            *tp_modes.OWNER_KERNELS,
            *tp_modes.LINE_KERNELS,
            "_guard384",
            "_overlap",
            "_last",
            "_read_plain",
            "_two_halves",
            "_pair_down",
            "_joint_down",
            "_pair_reduce",
            "_inflate",
            "_send",
            "_piece",
            "_weave",
            "_drain",
            "_wave",
            "_flush",
            "_inflate_one",
        )
        for k in sequence_names:
            assert counts.get(k, 0) == expected_sequence(codec, k), (k, counts)
        for sym in ("_compress", "_allreduce_decode"):
            assert counts.get(sym, 0) == (192 if codec in tp_modes.BASIC else 0), (
                sym,
                counts,
            )
        for sym in ("_merge_encode", "_sum_decode"):
            assert counts.get(sym, 0) == (192 if codec in tp_modes.BITPLANE else 0), (
                sym,
                counts,
            )
        for sym, active in {
            "_shrink": codec in tp_modes.FLOAT,
            "_combine": codec in tp_modes.FLOAT or codec == tp_modes.STRIPED,
            "_stripe_down": codec == tp_modes.STRIPED,
            "_stripe_shrink": codec == tp_modes.STRIPED,
            "_nine_send": codec == tp_modes.NINE,
            "_nine_sum": codec == tp_modes.NINE,
        }.items():
            if sequence and sym in ("_shrink", "_combine"):
                assert counts.get(sym, 0) == 192 - sequence, (sym, counts)
            else:
                assert counts.get(sym, 0) == (192 if active else 0), (sym, counts)
        dual = runinfo["variant"].startswith("dual")
        if dual:
            assert counts.get("_twin_gate", 0) + sequence == 192, counts
        span = runinfo["variant"] in (
            "dual_span",
            "dual_flow",
            "dual_plan",
            "dual_square",
            "dual_count",
            "dual_atomic",
        )
        fan = runinfo["variant"] in (
            "dual_fan",
            "dual_flow",
            "dual_plan",
            "dual_square",
            "dual_count",
            "dual_atomic",
        )
        assert counts.get("_expert_block_gemm", 0) == (
            0 if span else 192 if dual else 384
        ), counts
        for name in tp_modes.COLUMN_KERNELS:
            expected = (
                192 * (2 if name == "_tp_step" else 1)
                if codec in tp_modes.COLUMNS
                else 0
            )
            assert counts.get(name, 0) == expected, (name, counts)
        assert counts.get("_down_store", 0) == (
            192 - sequence
            if span and codec != tp_modes.STRIPED and codec not in tp_modes.COLUMNS
            else 0
        ), counts
        internal = runinfo["variant"] in (
            "dual_plan",
            "dual_square",
            "dual_atomic",
            "dual_count",
        )
        for k in ("_bins", "_carry", "_prefix", "_rewrite"):
            assert counts.get(k, 0) == (192 if internal else 0), (k, counts)
        if runinfo["variant"] in ("dual_plan", "dual_square", "dual_atomic"):
            assert (
                counts.get("_expert_ends", 0)
                == counts.get("_fill_tile_experts", 0)
                == 0
            ), counts
        assert counts.get("_finish_packed", 0) == (
            384 if codec in tp_modes.OWNER else 192 if dual else 0
        ), counts
        assert counts.get("_fanout", 0) == (
            192 if fan and codec not in tp_modes.OWNER else 0
        ), counts
        name = (
            "_probe" if runinfo["variant"] == "probe" else ""
        ) + "_expand_expert_input"
        if fan:
            assert counts.get(name, 0) == 0, counts
            name = "_own" if codec in tp_modes.OWNER else "_fanout"
        assert counts.get(name) == 192 and counts.get(
            "_swiglu_int8_width384_warp_rows", 0
        ) == (0 if dual else 192), counts
        capture = sum(
            o["graph_capture"] for o in d["jit"] if o["name"] == "_routed_contracted"
        )
        original = sum(
            o["graph_capture"] for o in d["jit"] if o["name"] == "_route_gemv_dot4"
        )
        assert (
            capture == {"frozen": 0, "down": 48, "both": 96}[runinfo["decode"]]
            and original + capture == 96
        ), (original, capture)
        sw = sum(o["graph_capture"] for o in d["jit"] if o["name"] == "_decode_act")
        assert sw == (48 if runinfo.get("act", "frozen") != "frozen" else 0)
        tc = sum(o["graph_capture"] for o in d["jit"] if o["name"] == "_top_matched")
        split = runinfo.get("split_router", False)
        window = runinfo.get("window", False)
        for sym in ("_splits", "_router_select", "_router_window"):
            n = sum(o["graph_capture"] for o in d["jit"] if o["name"] == sym)
            active = split and (sym == "_splits" or window == (sym == "_router_window"))
            assert n == (48 if active else 0), (sym, n, split, window)
        assert tc == (
            48 if runinfo["topk"] in ("decode", "both") and not split else 0
        ), tc
        assert counts.get("_top_matched", 0) == (
            192 if runinfo["topk"] in ("prefill", "both") else 0
        ), counts
        if runinfo.get("paired_reference"):
            assert runinfo["paired"] and runinfo["paired_reference"] in (
                "dual_flow",
                "dual_plan",
            )
            refs = {}
            for obj in d["jit"]:
                refs[obj["name"]] = refs.get(obj["name"], 0) + obj["reference_warmup"]
            for sym in ("_twin_gate", "_finish_packed", "_fanout", "_down_store"):
                assert refs.get(sym, 0) == 192, (sym, refs)
            if runinfo["paired_reference"] == "dual_flow":
                assert refs.get("_bins", 0) == 0 and refs.get("_expert_ends") == 384, (
                    refs
                )
            else:
                assert refs.get("_bins") == 192 and refs.get("_expert_ends", 0) == 0, (
                    refs
                )
                down_ops = [o for o in d["jit"] if o["name"] == "_down_store"]
                for when, size in (
                    ("first_warmup", 65536),
                    ("reference_warmup", 40960),
                ):
                    seen = [o for o in down_ops if o[when]]
                    assert (
                        len(seen) == 1
                        and seen[0][when] == 192
                        and seen[0]["smem"] == size
                    ), seen
                assert len({o["binary"] for o in down_ops}) >= 2, down_ops
        if runinfo.get("pair_tp"):
            assert runinfo["paired"] and codec != "none"
            refs = Counter()
            for o in d["jit"]:
                refs[o["name"]] += o["reference_warmup"]
            for k in (
                "_compress",
                "_allreduce_decode",
                "_merge_encode",
                "_sum_decode",
                "_shrink",
                "_combine",
                "_stripe_down",
                "_stripe_shrink",
                "_nine_sum",
                "_nine_send",
                *sequence_names,
                *tp_modes.COLUMN_KERNELS,
            ):
                expected = (
                    192
                    if tp_modes.control(codec) == "e2g32"
                    and k in ("_shrink", "_combine")
                    else 0
                )
                if k in sequence_names:
                    expected = expected_sequence(tp_modes.control(codec), k)
                assert refs[k] == expected, refs
            for k in (
                "_bins",
                "_carry",
                "_prefix",
                "_rewrite",
                "_twin_gate",
                "_finish_packed",
                "_fanout",
                "_down_store",
            ):
                expected = 192
                if tp_modes.control(codec) in tp_modes.OWNER:
                    if k == "_fanout":
                        expected = 0
                    elif k == "_finish_packed":
                        expected = 384
                if k in ("_twin_gate", "_down_store"):
                    expected -= 4 * tp_modes.SEQUENCE.get(tp_modes.control(codec), 0)
                assert refs[k] == expected, refs
        for symbol in ("_transmit", "_receive"):
            hits = sum(o["graph_capture"] for o in d["jit"] if o["name"] == symbol)
            assert hits == (48 if runinfo.get("decode_packet") else 0), (symbol, hits)
        print("DECODE", rank, runinfo["decode"], original, capture, "TOPK", tc)
        compiled[str(rank)] = d
        print("DISPATCH", rank, counts)
    if runinfo["tp_codec"] in tp_modes.CALIBRATED:
        calibration = report["placement_input_sha256"]
        assert all(t["input_token_sha256"] == calibration for t in report["warmup"])
        assert all(t["input_token_sha256"] != calibration for t in report["samples"])
    for i, s in enumerate(report["warmup"] + report["samples"]):
        dev = runinfo["variant"] not in ("frozen", "probe") and (
            not runinfo["paired"] or (i + i // 2) % 2 == 0
        )
        name = runinfo["variant"]
        if runinfo.get("paired_reference") and not dev:
            name = runinfo["paired_reference"]
            dev = True
        record = dict(
            calls=192,
            variant=name,
            source=runinfo["source_id"],
            custom=192 if dev or runinfo.get("pair_tp") else 0,
        )
        if runinfo.get("pair_tp"):
            record["transport"] = (
                runinfo["tp_codec"] if dev else tp_modes.control(runinfo["tp_codec"])
            )
        if runinfo.get("decode_packet"):
            record["packet"] = dict(captured=48, exchanges=127 * 48, timeouts=0)
        assert [w["mlp"] for w in s["workers"]] == [record] * 2
    assert len(report["samples"]) == samples
    if save_file:
        save(job / "dispatch.json", compiled)
    else:
        assert json.loads((job / "dispatch.json").read_bytes()) == compiled


def site(args):
    root = Path(
        os.getenv("FLAGOS_T150_ROOT", "/data1/flagos-qwen3-tiangai150")
    ).resolve()
    runtime = Path(
        os.getenv(
            "FLAGOS_T150_RUNTIME", root / "baselines/qwen3-30b-tiangai150-20261204"
        )
    ).resolve()
    if not args.assets:
        args.assets = root / "baselines/t150-block127-v1"
    devices = choose(args.board)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("PV_", "FLAGOS_", "VLLM_", "USE_FLAGGEMS", "PYTHONOPTIMIZE", "T150_")
        )
    }
    env.update(
        FLAGOS_T150_ROOT=str(root),
        FLAGOS_T150_DEVICES=devices,
        FLAGOS_T150_OVERLAY=str(runtime / "overlay/site"),
    )
    return root, runtime, devices, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        default="probe",
        choices=[
            "frozen",
            "probe",
            "wide",
            "square",
            "dual",
            "dual_wide",
            "dual_fan",
            "dual_span",
            "dual_flow",
            "dual_plan",
            "dual_square",
            "dual_count",
            "dual_atomic",
        ],
    )
    parser.add_argument(
        "--decode", default="frozen", choices=["frozen", "down", "both"]
    )
    parser.add_argument("--split-router", action="store_true")
    parser.add_argument("--window", action="store_true")
    parser.add_argument(
        "--gate-silu", choices=("frozen", "boundary", "accurate"), default="frozen"
    )
    parser.add_argument("--decode-packet", action="store_true")
    parser.add_argument("--tp-codec", choices=tp_modes.OPTIONS, default="none")
    parser.add_argument("--act", default="frozen", choices=["frozen", "exact", "table"])
    parser.add_argument(
        "--topk", default="frozen", choices=["frozen", "decode", "prefill", "both"]
    )
    parser.add_argument("--board", type=int)
    parser.add_argument("--shard", type=int, default=0, choices=range(6))
    parser.add_argument("--samples", type=int, default=3, choices=range(1, 65))
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--panel", action="store_true")
    parser.add_argument(
        "--round-sweep",
        action="store_true",
        help="diagnostic Down precision ladder on identical natural inputs",
    )
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument(
        "--pair-tp",
        action="store_true",
        help="alternate control and a codec with the same graph. e2g32s256, e2m6g32 and seq variants use e2g32 as control, otherwise none",
    )
    parser.add_argument("--paired-reference", choices=["dual_flow", "dual_plan"])
    parser.add_argument(
        "--placement-log",
        action="store_true",
        help="Record per-owner counts and decisions. Diagnostic, never a speed run.",
    )
    parser.add_argument(
        "--memory-probe",
        action="store_true",
        help="Untimed memory accounting for cols3/seq48wide.",
    )
    parser.add_argument(
        "--memory-source",
        type=Path,
        help="Kernel worktree root for a separate, untimed diagnostic replay.",
    )
    args = parser.parse_args()
    if args.memory_source is not None:
        if not args.memory_probe:
            parser.error("--memory-source requires --memory-probe")
        args.memory_source = args.memory_source.resolve(strict=True)
    if args.memory_probe and (
        args.tp_codec not in (*tp_modes.COLUMNS, "seq48wide")
        or args.placement_log
        or args.paired
        or args.panel
        or args.profile
        or args.capture
        or args.pair_tp
        or args.paired_reference
        or not args.decode_packet
        or args.variant != "dual_square"
    ):
        parser.error("memory diagnostics require an isolated cols3 or seq48wide replay")
    if args.placement_log and (
        args.tp_codec not in tp_modes.WIDE
        or args.paired
        or args.pair_tp
        or args.panel
        or args.capture
        or args.profile
        or args.paired_reference
    ):
        parser.error(
            "placement diagnostics require one single wide path in an isolated run"
        )
    if (
        args.tp_codec in (tp_modes.STRIPED, tp_modes.NINE)
        or args.tp_codec in tp_modes.COLUMNS
    ) and (args.variant != "dual_square" or args.paired_reference):
        parser.error(
            "wire experiment requires dual_square without changing projection variant"
        )
    if args.pair_tp:
        if args.tp_codec == "none" or args.paired_reference:
            parser.error("provide only one transport candidate")
        args.paired = True
    if args.paired_reference and (
        not args.paired
        or args.variant not in ("dual_plan", "dual_square", "dual_count", "dual_atomic")
    ):
        parser.error("pair only against another planned prefill backend")
    pair_square = args.paired_reference == "dual_plan" and args.variant == "dual_square"
    if args.paired_reference == "dual_plan" and not pair_square:
        parser.error("the matched dual_plan reference requires dual_square")
    if (args.topk != "frozen" or args.decode != "frozen") and (
        (args.paired and not args.paired_reference and not args.pair_tp)
        or args.variant == "probe"
    ):
        parser.error(
            "Decode variants require separate engines, use --variant frozen to isolate Decode"
        )
    if args.paired and (
        args.variant in ("frozen", "probe")
        or args.capture
        or args.profile
        or args.samples == 32
    ):
        parser.error(
            "paired mode requires an isolated Prefill candidate and no diagnostic options, use 24 or 64 instead of 32"
        )
    if args.split_router and args.topk not in ("decode", "both"):
        parser.error("the split router includes the ordered top-eight kernel")
    if args.tp_codec != "none" and (
        (args.paired and not args.pair_tp and not pair_square)
        or args.variant not in ("dual_plan", "dual_square")
        or args.capture
    ):
        parser.error("isolate the experimental TP projection behind dual_plan")
    if args.gate_silu != "frozen" and (
        not args.variant.startswith("dual")
        or (args.paired and not args.pair_tp and not pair_square)
    ):
        parser.error("use a distinct fused projection candidate")
    if args.window and not args.split_router:
        parser.error("the bounded key needs the split router")
    if args.act != "frozen" and (
        args.decode == "frozen"
        or (args.paired and not args.pair_tp and not pair_square)
    ):
        parser.error("compare small activation variants in independent graphs")
    if args.round_sweep and (
        not args.panel or args.tp_codec not in {"seq48wire", "seq48wave"}
    ):
        parser.error("use --round-sweep only with --panel and a wave or wire candidate")
    if args.panel and (
        args.paired
        or args.profile
        or args.capture
        or args.samples != 1
        or not args.variant.startswith("dual")
        or not args.split_router
        or args.topk != "both"
        or args.decode != "down"
    ):
        parser.error("audit the full split-router candidate separately on one sample")
    args.only = "model"
    if not __debug__:
        raise RuntimeError("assertions required")
    root, runtime, devices, env = site(args)
    work = root / "reports" / ("mlp-" + secrets.token_hex(6))
    work.mkdir(mode=0o700)
    print("RUN_DIR", work, "DIES", devices, flush=True)
    manifest = dict(
        variant=args.variant,
        decode=args.decode,
        topk=args.topk,
        split_router=args.split_router,
        base=BASELINE,
        snapshot=hf.PIN,
        devices=devices,
        head=os.getenv("T150_DEVELOPMENT_SHA")
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE, text=True
        ).strip(),
        shard=args.shard,
        samples=args.samples,
        profile=args.profile,
        capture=args.capture,
        placement_log=getattr(args, "placement_log", False),
        panel=args.panel,
        round_sweep=args.round_sweep,
        gate_silu=args.gate_silu,
        act=args.act,
        window=args.window,
        tp_codec=args.tp_codec,
        decode_packet=args.decode_packet,
    )
    if args.memory_probe:
        manifest["memory_probe"] = True
    save(work / "manifest.json", manifest)
    job = work / f"{work.name}-{args.shard}-block-dev"
    job.mkdir()
    tree, meta = hf.build(job, "block", env, args)
    info = overlay(tree, args, job)
    subprocess.run(
        [
            sys.executable,
            tree / "backends/tiangai150/tools/verify-runtime.py",
            env["FLAGOS_T150_BENCH_DATA"],
            runtime,
            root,
        ],
        check=True,
    )
    opts = copy.copy(args)
    if args.paired:
        opts.samples *= 2
    rows = hf.model(tree, env, opts, job, "candidate", meta, [])
    check(job, info, opts.samples)
    approved = {
        r["values"]["block"]["input_hash"]: r["values"]["block"]["domain"]
        for r in json.loads((HERE.parent / "pv_quant/stage_pairs.json").read_bytes())
        if r["board"] == args.shard
    }
    assert all(approved[r["input_hash"]] == r["domain"] for r in rows)
    if args.paired:
        base_name = (
            tp_modes.control(args.tp_codec)
            if args.pair_tp
            else args.paired_reference or "frozen"
        )
        trial = args.tp_codec if args.pair_tp else args.variant
        results = {base_name: [], trial: []}
        for i in range(0, len(rows), 2):
            pair = rows[i : i + 2]
            if i // 2 % 2:
                pair = pair[::-1]
            a, b = pair
            assert a["input_hash"] == b["input_hash"]
            results[base_name].append(a)
            results[trial].append(b)
        save(work / "rows.json", results)
        print(
            "MATCH",
            sum(
                a["output_hash"] == b["output_hash"] for a, b in zip(*results.values())
            ),
            args.samples,
        )
        for k, v in results.items():
            print("MEAN", k, [statistics.mean(x[j] for x in v) for j in hf.audit.TIMES])
        return
    label = args.variant + ("" if args.decode == "frozen" else "_d_" + args.decode)
    if args.topk != "frozen":
        label += "_r_" + args.topk
    if args.split_router:
        label += "_split"
    if args.window:
        label += "_window"
    if args.act != "frozen":
        label += "_" + args.act
    if args.gate_silu != "frozen":
        label += "_" + args.gate_silu
    if args.tp_codec != "none":
        label += "_" + args.tp_codec
    if args.decode_packet:
        label += "_packet"
    if args.memory_probe:
        root = Path(str(work) + f"-{args.shard}-block-dev")
        samples = []
        for rank in (0, 1):
            for i in range(2 + args.samples):
                entry = json.loads((root / f"memory-{rank}-{i}.json").read_bytes())
                assert (entry["rank"], entry["request"], entry["codec"]) == (
                    rank,
                    i,
                    args.tp_codec,
                )
                samples.append(entry)
        save(
            work / "memory.json",
            dict(
                manifest=manifest, runs=samples, inputs=[r["input_hash"] for r in rows]
            ),
        )
        return
    if args.placement_log:
        for rank in (0, 1):
            root = Path(str(work) + f"-{args.shard}-block-dev")
            assert all(
                (root / f"placement-{rank}-{i}.json").is_file()
                for i in range(2 + args.samples)
            )
    save(
        work / ("diagnostic_rows.json" if args.placement_log else "rows.json"),
        {label: rows},
    )
    print(
        "DIAGNOSTIC ONLY"
        if args.capture or args.profile or args.panel or args.placement_log
        else "MEDIANS",
        args.variant,
        [statistics.median(x[k] for x in rows) for k in hf.audit.TIMES],
    )


if __name__ == "__main__":
    main()
