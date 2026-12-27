"""Compare live production outputs against independent PyTorch. Never time this probe.

Invoked via runner.py --probe-source <clean 1017 worktree> ... sensitive.
Only this observer and the fallback oracle are overlaid. All numerical and
runtime code, including pv_ref, comes from the pinned implementation.
"""

import argparse
import json
import math
from pathlib import Path

SIZES = (8192, 16384, 24576, 32768)
DEFAULT = {(n, l) for n in SIZES for l in (0, 45)} | {(8192, 21)}
VAR = 1017


def compare(raw, output, flags, marks, variant=VAR):
    import torch
    from fixtures import encode
    from operator_base import distance
    from pv_ref import reference
    from pv_stage import (
        FRONT,
        aligned_v,
        centered_fit,
        edge_width,
        exp_mode,
        fp_control,
        k_correction,
        p_levels,
        policy,
        range_factor,
        refit,
        shift_limits,
    )
    from repair_math import positions, stable
    from survey import score_block

    n = len(raw[1])
    expected = []
    ref, _, physical, mixed, new, _ = reference(
        raw,
        policy(variant)[2],
        256,
        edge_width(variant),
        k_correction(variant),
        exp_mode(variant),
        p_levels(variant),
        centered_fit(variant),
        refit(variant),
        fp_control(variant),
        shift_limits(variant, n),
        expected,
        aligned_v(variant),
        FRONT[variant] if n == 8192 else 0,
        range_factor(variant, n),
        **({"variant": variant} if variant >= 1143 else {}),
    )
    assert expected == marks, (n, expected, marks)
    assert output.shape == ref.shape == (8192, 32, 128) and output.dtype == ref.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    repaired = positions(flags)
    if repaired:
        q, qs = encode(raw[0])
        k, ks = encode(raw[1])
        v, vs = encode(raw[2])
        values = v.float() * vs[..., None]
        for token, h in repaired:
            logits = score_block(q, qs, k, ks, torch.tensor([token], device=q.device))[h]
            length = ((n - 8192 + token) // 64 + 1) * 64
            answer = stable(logits[:, :length], values[:length, h])
            sl = slice(h * 8, h * 8 + 8)
            ref[token, sl] = answer
    # Only the effective BF16 oracle is repaired. Keep the unrepaired FP32
    # P127 counterfactual for the separate algorithm-error measurement.
    row = dict(
        elements=output.numel(),
        same_l2=distance(output, ref),
        pv_only_l2=distance(new, mixed),
        algorithm_l2=distance(new, physical),
        actual_l2=distance(output, physical),
        repairs=len(repaired),
        waves=int(flags.count_nonzero()),
        shifts=sum(m < n for m in marks),
    )
    assert all(math.isfinite(v) and v >= 0 for v in row.values())
    row["cuts"] = [int(z) // 128 for z in marks if z < n]
    return row


def extension():
    import torch
    from pv_worker import EXPECTED, pipeline
    from pv_worker import Audit as Parent

    class Probe(Parent):
        def install_pressure(self, version):
            # A tuple of ints in a host set does not survive the vLLM RPC
            # codec unchanged. Form the tuple keys inside the worker.
            from pressure import POSITIONS

            selected = set(POSITIONS)
            assert DEFAULT <= selected and selected <= set(EXPECTED)
            return self.install_sensitive(True, version, selected)

        def install_sensitive(self, grid=False, version=1099, only=None):
            op = self._pv
            if only is not None and version not in (1099, *range(1111, 1125)):
                from risk import FRONT

                assert grid and version in FRONT and DEFAULT <= set(only)
            else:
                assert version in (1099, *range(1111, 1125))
            assert op.variant == (version if grid else VAR) and not op.active and len(op.mixed) == 192
            self._every_output = False
            self._allow_grid = grid
            forward = op.forward
            write = pipeline.shared.write_paged_kv
            attend = op.attend
            self._checks = {}
            self._history = {}
            self._pending = None

            def watch_q(impl, layer, query, key, value, cache, meta, *args, **kwargs):
                if meta is not None and meta.max_query_len == 8192:
                    assert self._pending is None and query.shape == (8192, 32, 128)
                    assert query.dtype == torch.bfloat16
                    assert op.current == EXPECTED[len(op.hits)] and len(self._history) == len(op.hits) + 1
                    assert op.current in self._history
                    self._pending = (op.current, query.contiguous().clone())
                return forward(impl, layer, query, key, value, cache, meta, *args, **kwargs)

            def watch_kv(k, v, *rest, **kw):
                if k.shape[0] == 8192:
                    assert k.shape == v.shape == (8192, 4, 128) and k.dtype == v.dtype == torch.bfloat16
                    # vLLM calls _observe_kv_update before FlashAttentionImpl.forward.
                    # There is no Q (or op.current) at write time. Pair the write
                    # with the next actual layer rather than an earlier query.
                    assert self._pending is None and len(self._history) == len(op.hits)
                    pos = EXPECTED[len(self._history)]
                    self._history[pos] = (k.contiguous().clone(), v.contiguous().clone())
                return write(k, v, *rest, **kw)

            def observe(*args, **kwargs):
                pos, q = self._pending
                assert op.current == pos == EXPECTED[len(op.hits)] and pos in self._history
                out = attend(*args, **kwargs)
                n, lid = pos
                marks = op.meta[lid][1028:1032].tolist()
                flags = op.buffer[len(op.hits) - 1]
                if self._every_output:
                    # Keep only one request. BF16 Q and output require 24 GiB
                    # together. Stage them in volatile system RAM, not VRAM.
                    assert q.dtype == out.dtype == torch.bfloat16 and out.numel() == q.numel()
                    self._checks[pos] = (
                        q.cpu(),
                        out.reshape(8192, 32, 128).contiguous().cpu(),
                        flags.clone(),
                        marks,
                    )
                elif (
                    (pos in DEFAULT or min(marks) < n or bool(flags.any())) if only is None else pos in only
                ):
                    self._checks[pos] = (
                        q,
                        out.reshape(8192, 32, 128).contiguous().clone(),
                        flags.clone(),
                        marks,
                    )
                self._pending = None
                return out

            op.forward = watch_q
            pipeline.shared.write_paged_kv = watch_kv
            op.attend = observe
            return True

        def watch_every_output(self):
            assert self._allow_grid and not self._checks and not self._history and self._pending is None
            self._every_output = True
            return True

        @torch.inference_mode()
        def compare_live(self):
            assert self._pending is None and len(self._history) == 192
            assert DEFAULT <= self._checks.keys()
            if self._every_output:
                assert list(self._checks) == EXPECTED and self._allow_grid
            if self._allow_grid:
                # Do not change precision flags while vLLM executes.
                precision = torch.get_float32_matmul_precision()
                torch.set_float32_matmul_precision("highest")
                assert torch.get_float32_matmul_precision() == "highest"
            rows = []
            for (n, lid), (q, out, flags, marks) in self._checks.items():
                pairs = [self._history[(b, lid)] for b in SIZES if b <= n]
                if self._every_output:
                    assert q.device.type == out.device.type == "cpu"
                    q = q.to(flags.device)
                    out = out.to(flags.device)
                raw = (q, *(torch.cat(t, dim=0) for t in zip(*pairs, strict=True)))
                assert len(raw[1]) == len(raw[2]) == n
                rows.append(dict(keys=n, layer=lid, **compare(raw, out, flags, marks, self._pv.variant)))
            if self._allow_grid:
                torch.set_float32_matmul_precision(precision)
            self._checks.clear()
            self._history.clear()
            return rows

    return Probe


if __name__ == "sensitive":
    Audit = extension()


def main():
    from bw1000_official_aiter_graph import publish
    from pv_common import (
        BASE,
        CASE_HASH,
        inputs,
        install,
        natural_request,
        read_inputs,
        rpc,
        sampler,
    )
    from vllm import LLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, nargs="+", choices=range(6), required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    assert __debug__ and a.limit >= 0
    proof = json.loads(Path("proof.json").read_bytes())
    run = json.loads(Path("run.json").read_bytes())
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="sensitive.Audit",
    )
    engine = LLM(**options)
    report = install(engine, True, True)
    report.update(rpc(engine, "arm_pv", VAR, list(SIZES), 256))
    assert proof["binary"] == report["binary"]
    assert rpc(engine, "install_sensitive")
    assert rpc(engine, "select_pv", True)
    cases, _ = read_inputs(a.shards, a.limit)
    params = sampler(True)
    report.update(
        arm="1017_live_check",
        case_set=CASE_HASH,
        shards=a.shards,
        limit=a.limit,
        probe=run["probe"],
        source=run["pinned"],
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
    )
    out = Path("sensitive.json")
    publish(out, report)
    for i in range(-1, len(cases)):
        if i < 0:
            shard, index, example = -1, -1, ("warmup", inputs()[0])
        else:
            shard, index, example = cases[i]
        rec, _ = natural_request(engine, params, example[1])
        audit = rec["audit"]
        obs = audit["pv"]
        assert obs["calls"] == obs["fit_calls"] == 192 and obs["checked_heads"] == 768
        (rows,) = engine.collective_rpc("compare_live", timeout=480, args=())
        tiles = sum((r["keys"] - 256) // 128 - cut for r in rows for cut in r["cuts"])
        assert tiles == obs["shifted_tiles"]
        assert sum(r["shifts"] for r in rows) == sum(obs["shifted_heads"].values())
        assert sum(r["waves"] for r in rows) == obs["rescue_waves"]
        sample = dict(
            shard=shard,
            index=index,
            domain=example[0],
            input_hash=rec["input_hash"],
            output_hash=rec["output_hash"],
            calls=obs["calls"],
            graphs=audit["graph_replays"],
            forced=audit["frozen_output_steps"],
            shifts=obs["shifted_heads"],
            waves=obs["rescue_waves"],
            tiles=tiles,
            checked=rows,
        )
        report["samples" if i >= 0 else "warmup"].append(sample)
        publish(out, report)
        print(
            "checked",
            shard,
            index,
            len(rows),
            *(round(100 * max(r[k] for r in rows), 5) for k in ("same_l2", "pv_only_l2", "actual_l2")),
            flush=True,
        )
    report["complete"] = True
    publish(out, report)


if __name__ == "__main__":
    main()
