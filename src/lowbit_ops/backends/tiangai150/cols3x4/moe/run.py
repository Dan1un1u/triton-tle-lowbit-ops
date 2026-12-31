"""Frozen-model MLP driver. Exports pinned sources into an isolated job."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from collections import Counter
import sys

import tp_modes

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "pv_quant"))
import handoff as hf  # noqa: E402,F401
from handoff import save, digest, choose  # noqa: E402

BASELINE = "5faa5c074ade4ec0cee248952ef0b1055c0e46f0"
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
    assert variant == "dual_square"
    bench = m / "bench_vllm_graph_32k.py"
    moe = m / "t150_moe.py"
    runtime = m / "vllm_t150_portable.py"
    paths = list(SOURCES)
    srcs = {}
    # The owner stages live runtime files before the PV injector patches the export.
    srcs.update({path: digest(source_root / path) for path in SOURCES})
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
    for ext in sorted((source_dir / "extensions").glob("*.py")):
        if not ext.stem.isidentifier() or (m / ext.name).exists():
            raise ValueError("Use a unique Python module name: " + ext.name)
        shutil.copyfile(ext, m / ext.name)
        srcs["research/mlp_t150/extensions/" + ext.name] = digest(ext)
    hashes = {k: digest(tree / k) for k in paths}
    meta = dict(
        sources=hashes,
        extensions={
            "qwen3_int8/" + Path(k).name: v
            for k, v in srcs.items()
            if "/extensions/" in k
        },
        columns=args.columns,
        tx_group=args.tx_group,
        drain=args.drain,
        gate_warps=args.gate_warps,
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
        json.dumps(
            [
                hashes,
                meta["extensions"],
                args.tp_codec,
                args.columns,
                args.tx_group,
                args.drain,
                args.gate_warps,
            ],
            sort_keys=True,
        ).encode()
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
    for rank in (0, 1):
        d = json.loads((folder / f"mlp-r{rank}.json").read_bytes())
        assert d["rank"] == rank
        allowed = {**runinfo["sources"], **runinfo["extensions"]}
        assert {"qwen3_int8/mlp_worker.py", "qwen3_int8/mlp_candidate.py"} <= d[
            "loaded"
        ].keys()
        assert all(allowed[k] == v for k, v in d["loaded"].items())
        if d.get("unloaded"):
            print("UNUSED", rank, d["unloaded"])
        counts = Counter()
        for j in d["jit"]:
            counts[j["name"]] += j["first_warmup"]
        if not any(counts.values()) or not any(j["graph_capture"] for j in d["jit"]):
            raise ValueError("Missing Prefill or Decode dispatch evidence")
        compiled[str(rank)] = d
        print("DISPATCH", rank, {k: v for k, v in counts.items() if v})
    for sample in report["warmup"] + report["samples"]:
        for w in sample["workers"]:
            rec = w["mlp"]
            expected = sum(w["pv_trial"]["calls"].values())
            assert (
                rec["source"] == runinfo["source_id"]
                and rec["variant"] == runinfo["variant"]
            )
            assert rec["calls"] == rec["custom"] == expected > 0
            if runinfo["decode_packet"]:
                task = rec["packet"]
                assert task["captured"] > 0 and not task["timeouts"]
                assert task["exchanges"] == task["captured"] * w["graph_replays"]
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
