"""Rank-local audit. The JIT hook is removed before timed requests."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch
from triton.runtime.jit import JITFunction
from signed_elf import sections

WORK = Path(__file__).resolve().parents[1]
CONFIG = json.loads(Path(__file__).with_name("mlp_config.json").read_bytes())
OUT = Path("/reports")
N = -1
RANK = None
calls = 0
custom = 0
objects = {}
launches = Counter()
reference_launches = Counter()
captures = Counter()
loads = []
decode_values = []
decode_gates = []
original = JITFunction.run


def fingerprint(obj):
    elf = obj.asm["cubin"]
    return dict(
        binary=hashlib.sha256(elf).hexdigest(),
        sections=sections(elf),
        regs=obj.n_regs,
        spills=obj.n_spills,
        smem=obj.metadata.shared,
        warps=obj.metadata.num_warps,
        int8_mma="matrix.mad.i32" in obj.asm.get("llir", ""),
    )


def tapped(self, *args, **kw):
    obj = original(self, *args, **kw)
    if obj is not None and hasattr(self, "fn"):
        module = self.fn.__module__
        if module.endswith(
            (
                "t150_moe",
                "mlp_kernels",
                "swiglu",
                "int8_gemm",
                "mlp_candidate",
                "decode_kernels",
                "decode_routing",
                "router_split",
                "down_store",
                "fanout",
                "order",
                "rounding",
                "top8",
                "tp_codec",
                "tp_precision",
                "tp_float",
                "stripe",
                "tp_nine",
                "tp_concurrent",
                "decode_packet",
                "seq_shard",
                "seq_down",
                "seq_joint",
                "seq_push",
                "seq_interleave",
                "seq_uneven",
                "seq_stream",
                "seq_contiguous",
                "seq_precision",
                "owner_split",
            )
        ):
            name = self.fn.__name__
            if "dense" in name or name.startswith("_scaled"):
                return obj
            key = (name, id(obj))
            if N < 0 and torch.cuda.is_current_stream_capturing():
                captures[str(key)] += 1
            if N == 0:
                launches[str(key)] += 1
            elif N == 1 and (CONFIG.get("paired_reference") or CONFIG.get("pair_tp")):
                reference_launches[str(key)] += 1
            if key not in objects:
                objects[key] = dict(name=name, module=module, **fingerprint(obj))
    return obj


def install():
    JITFunction.run = tapped
    if CONFIG.get("tp_codec", "none") != "none" or CONFIG.get("decode_packet"):
        import tp_path

        if CONFIG.get("panel") and "qwen3_int8/tp_reference.py" in CONFIG["sources"]:
            # Include the delayed full-sample reference in the first warmup audit.
            import tp_reference

            assert callable(tp_reference.reference)
            if CONFIG.get("tp_codec", "").startswith("seq"):
                import seq_panel

                assert callable(seq_panel.pre)
                if "qwen3_int8/seq_guard_reference.py" in CONFIG["sources"]:
                    import seq_guard_reference

                    assert callable(seq_guard_reference.merge)
                if CONFIG.get("round_sweep"):
                    import round_sweep

                    seq_panel.SWEEP = round_sweep.Partitions
        if CONFIG.get("pair_tp") and "qwen3_int8/seq_uneven.py" in CONFIG["sources"]:
            # Audit the paired reference before the first candidate sample.
            import seq_uneven

            assert callable(seq_uneven.best)
        tp_path.install()
    if CONFIG["decode"] != "frozen":
        import decode_kernels

        decode_kernels.install(CONFIG["decode"])
    if CONFIG["topk"] != "frozen":
        import decode_routing

        decode_routing.install(CONFIG["topk"])
    if CONFIG["split_router"]:
        import router_split

        if CONFIG.get("tp_codec", "").startswith("seq"):
            import tp_modes

            def route_rank():
                return RANK if enabled() and active_codec() in tp_modes.ROUTE else None

            router_split.install(
                window=CONFIG.get("window", False),
                local_rank=route_rank if CONFIG["tp_codec"] in tp_modes.ROUTE else None,
            )
        else:
            router_split.install(window=CONFIG.get("window", False))
    if CONFIG.get("panel"):
        import mlp_panel

        if CONFIG.get("decode_packet"):
            import sum_contract

            assert callable(sum_contract.host_sums)
        mlp_panel.install()
    if CONFIG.get("act", "frozen") != "frozen":
        import rounding

        rounding.install(CONFIG["act"])
    if CONFIG["capture"]:
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock

        original_init = Qwen3MoeSparseMoeBlock.__init__

        def gate_hook(mod, args, out):
            if args[0].size(0) == 1 and torch.cuda.is_current_stream_capturing():
                result = out[0] if isinstance(out, tuple) else out
                decode_gates.append((result.detach().clone(), mod.weight))

        def install_gate(self, *a, **k):
            original_init(self, *a, **k)
            self.gate.register_forward_hook(gate_hook)

        Qwen3MoeSparseMoeBlock.__init__ = install_gate


def enabled():
    if N < 0 or CONFIG["variant"] in ("frozen", "probe"):
        return False
    # C/A, A/C, C/A ... . Both arms are warmed before the first sample.
    return (
        bool(CONFIG.get("paired_reference") or CONFIG.get("pair_tp"))
        or not CONFIG["paired"]
        or (N + N // 2) % 2 == 0
    )


def active_variant():
    other = CONFIG.get("paired_reference")
    if other and (N + N // 2) % 2:
        return other
    return CONFIG["variant"]


def products(*args):
    global custom
    from mlp_candidate import products as compute

    mode = {"frozen": 0, "accurate": 1, "boundary": 2}[
        CONFIG.get("gate_silu", "frozen")
    ]
    if layer_codec().startswith("seq"):
        import seq_path

        assert mode == 2
        stream = CONFIG.get("panel", False)
        verify = (args, panel_weights, calls - 1) if stream and N == 2 else None
        custom += 1
        return seq_path.products(
            *args[:4],
            (calls - 1) % 48,
            stream,
            verify,
            layer_codec(),
            bool(CONFIG.get("pair_tp")),
        )
    if active_codec().startswith("cols"):
        verify = CONFIG.get("panel") and N == 2
        values = compute(
            *args, active_variant(), debug=verify, gate_mode=mode, columns=True
        )
        custom += 1
        if verify:
            values[-1].proof = (args, values[:-1], panel_weights, calls - 1)
            return values[-1]
        return values
    striped = active_codec() == "e2g32s256"
    if CONFIG.get("panel") and N == 2:
        import mlp_panel

        outputs = compute(
            *args, active_variant(), debug=True, gate_mode=mode, striped=striped
        )
        out = outputs[-1]
        if striped:
            import stripe

            outputs = (*outputs[:-1], stripe.restore(out, None, 256, 6))
        mlp_panel.pre(args, outputs, panel_weights, calls - 1)
    else:
        out = compute(*args, active_variant(), gate_mode=mode, striped=striped)
    custom += 1
    return out


def active_codec():
    if CONFIG.get("pair_tp") and (N + N // 2) % 2:
        import tp_modes

        return tp_modes.control(CONFIG["tp_codec"])
    return CONFIG.get("tp_codec", "none")


def layer_codec():
    mode = active_codec()
    if mode.startswith("seq"):
        import tp_modes

        if (calls - 1) % 48 >= tp_modes.SEQUENCE[mode]:
            return "e2g32"
    return mode


def tp_sum(down, weights):
    import tp_path

    return tp_path.fused(down, weights, layer_codec(), CONFIG.get("panel") and N == 2)


def begin(rank):
    global N, RANK, calls, custom
    if CONFIG["split_router"]:
        import router_split

        router_split.require_empty()
    custom = 0
    if CONFIG.get("tp_codec", "none") != "none" or CONFIG.get("decode_packet"):
        import tp_path

        tp_path.begin()
        if CONFIG.get("decode_packet"):
            tp_path.begin_packet()
    RANK = rank
    N += 1
    if CONFIG.get("placement_log"):
        import owner_split

        assert owner_split.recorded_plans is None
        owner_split.recorded_plans = []
    if CONFIG.get("panel"):
        import mlp_panel

        mlp_panel.begin(rank, N)
    calls = 0
    if N == (2 if CONFIG.get("paired_reference") or CONFIG.get("pair_tp") else 1):
        JITFunction.run = original


def decode_capture(codes, scales, ids, weights, x):
    if CONFIG["capture"] and torch.cuda.is_current_stream_capturing():
        decode_values.append(
            {
                k: v.detach().clone()
                for k, v in dict(
                    codes=codes, scales=scales, ids=ids, weights=weights, x=x
                ).items()
            }
        )


def entered(layer, codes, scales, ids, weights, x):
    global calls
    if N < 0 or codes.shape[0] != 8192:
        return
    if CONFIG.get("tp_codec", "").startswith("seq"):
        import tp_modes

        n = 4096 if active_codec() in tp_modes.ROUTE else 8192
        assert ids.shape == weights.shape == (n, 8)
    chunk, index = divmod(calls, 48)
    calls += 1
    if CONFIG.get("panel") and N == 2:
        global panel_weights
        panel_weights = weights
    if CONFIG["capture"] and N == 2:
        # First real natural request only, explicitly excluded from speed comparisons.
        # Route IDs are already computed. No extra ixf index launches in the worker.
        loads.append(ids.detach().clone())
        if index == (0, 12, 24, 47)[chunk]:
            data = dict(codes=codes, scales=scales, ids=ids, weights=weights, x=x)
            for key in (
                "w13_weight",
                "w13_weight_scale",
                "w2_weight",
                "w2_weight_scale",
            ):
                data[key] = getattr(layer, key)
            data = {
                k: v.detach().contiguous().to("cpu", copy=True) for k, v in data.items()
            }
            data.update(
                rank=RANK,
                layer=index,
                chunk=chunk,
                name=str(getattr(layer, "prefix", "")),
            )
            torch.save(data, OUT / f"input-r{RANK}-c{chunk}-l{index}.pt")


def finish():
    assert calls == 192, (RANK, calls)
    if CONFIG.get("placement_log"):
        import owner_split

        plans = owner_split.recorded_plans
        assert plans is not None and len(plans) == 192
        # Capture only populations and plan prefixes. Do not export token IDs.
        z = torch.stack(plans).cpu()
        owner_split.recorded_plans = None
        assert tuple(z.shape) == (192, 7, 128) and (z[:, 2].sum(1) == 32768).all()
        out = z[:, [2, 3, 5, 6], :].tolist()
        (OUT / f"placement-{RANK}-{N}.json").write_text(
            json.dumps(out, separators=(",", ":"))
        )
    if CONFIG.get("tp_codec", "none") != "none" or CONFIG.get("decode_packet"):
        import tp_path

        tp_path.done(192 if active_codec() != "none" else 0)
        if CONFIG.get("tp_codec", "").startswith("seq"):
            import tp_modes
            import seq_path

            seq_path.finish(
                RANK,
                N,
                4 * tp_modes.SEQUENCE.get(active_codec(), 0),
                CONFIG.get("panel", False),
            )
    if CONFIG.get("panel"):
        import mlp_panel

        mlp_panel.finish()
    if N == 0 or (N == 1 and (CONFIG.get("paired_reference") or CONFIG.get("pair_tp"))):
        files = {}
        expected = CONFIG["sources"]
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if not path or not str(path).startswith("/work/"):
                continue
            path = Path(path).resolve()
            rel = str(path.relative_to(WORK))
            if rel in expected:
                files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert all(files.get(k) == v for k, v in expected.items()), (files, expected)
        data = dict(
            rank=RANK,
            loaded=files,
            paths=[str(WORK / k) for k in files],
            jit=[
                dict(
                    **rec,
                    first_warmup=launches[str(key)],
                    reference_warmup=reference_launches[str(key)],
                    graph_capture=captures[str(key)],
                )
                for key, rec in objects.items()
            ],
        )
        (OUT / f"mlp-r{RANK}.json").write_text(json.dumps(data, indent=2))
    if CONFIG["capture"] and N == 2:
        assert len(decode_values) == len(decode_gates) == 48, (
            len(decode_values),
            len(decode_gates),
        )
        data = []
        for layer, (sample, (scores, gate_weight)) in enumerate(
            zip(decode_values, decode_gates)
        ):
            d = {k: v.cpu() for k, v in dict(sample, logits=scores).items()}
            d["layer"] = layer
            d["rank"] = RANK
            if layer in (0, 12, 24, 47):
                d["router_weight"] = gate_weight.detach().cpu()
            data.append(d)
        torch.save(data, OUT / f"decode-r{RANK}.pt")
        ids = torch.stack(loads).cpu().long()
        assert ids.shape == (192, 8192, 8)
        counts = [torch.bincount(x.flatten(), minlength=128).tolist() for x in ids]
        (OUT / f"load-r{RANK}.json").write_text(json.dumps(counts))
        loads.clear()
    assert custom == (192 if enabled() else 0), (N, custom)
    rec = dict(
        calls=calls, variant=active_variant(), source=CONFIG["source_id"], custom=custom
    )
    if CONFIG.get("decode_packet"):
        rec["packet"] = tp_path.finish_packet()
    if CONFIG["split_router"]:
        import router_split

        router_split.require_empty()
    if CONFIG.get("pair_tp"):
        rec["transport"] = active_codec()
    return rec
