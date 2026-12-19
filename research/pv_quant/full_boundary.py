"""Full-boundary, paired graph tests using the handoff FP16 inputs and paged operator."""

import json
import math
import os
import sys
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import pv_runtime
import torch
from head import once
from pv_policy import PLANS, POLICY, resolve
from verify_online import reference

from quant_attention.benchmark import (
    check_attention,
    make_attention_inputs,
    make_paged_candidate,
)
from qwen3_int8 import t150_prefill_attention as base


def reference_layout(qkv, context):
    # The PyTorch reference starts from the independently quantized original tensors.
    q, k, v = qkv

    def query(x):
        return x[0].reshape(2, 8, 8192, *x.shape[3:]).transpose(1, 2).contiguous()

    def pages(x):
        return x[0].unflatten(1, (-1, 128)).transpose(0, 1).contiguous()

    d = {
        "full_q": query(q.codes),
        "full_qs": query(q.scales),
        "k": pages(k.codes),
        "ks": pages(k.scales),
        "v": pages(v.codes).transpose(-1, -2).contiguous(),
        "vs": pages(v.scales),
    }
    return SimpleNamespace(
        n=context, p=context // 128, scale=math.log2(math.e) / math.sqrt(128), d=d
    )


def rel(x, y):
    z = float((x.float() - y.float()).norm() / y.float().norm())
    assert math.isfinite(z)
    return z


def measure(arms, stress, context=32768):
    # A policy can dispatch different kernels across layers. Capture one graph
    # per concrete path, then replay them in layer order on the same fixture.
    physical = {"fast": "fixed", "bfp": "guarded"}
    groups = {}
    for name in arms:
        if name in POLICY and name not in physical.values():
            order = [resolve(name, layer, context) for layer in range(48)]
            groups[name] = [physical.get(t, t) for t in order]
    arms = list(dict.fromkeys(arm for name in arms for arm in groups.get(name, [name])))
    os.environ["FLAGOS_PREFILL_SOFTMAX_TRIAL"] = "checkedbf"
    os.environ["FLAGOS_PREFILL_GUARD_STRESS"] = str(int(stress))
    args = SimpleNamespace(
        device="cuda:0",
        batch=1,
        heads=16,
        kv_heads=2,
        dim=128,
        queries=8192,
        keys=context,
        bits=8,
        paged=True,
        native_paged_flash=True,
        t150_prefill=True,
        t150_dequantize_value=True,
        t150_stage_kv=True,
        t150_grouped_kv_write=True,
        t150_query_load="grouped",
        include_kv_update=True,
        page_size=128,
        block_queries=512,
        block_keys=128,
        keys_per_split=32768,
        fp16_pv=True,
        full_reference=True,
        log2=False,
    )

    def inputs():
        rng = torch.Generator().manual_seed(20261128)
        fp, qkv, _ = make_attention_inputs(args, rng)
        return rng, fp, qkv

    rng, fp, qkv = inputs()
    fixture = reference_layout(qkv, context)
    cpu_rng = rng.get_state()
    f, ix = make_paged_candidate(args, rng, fp)

    def capture(fn):
        for _ in range(3):
            fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            output = fn()
        g.replay()
        return g, output

    cases = {"ixformer": capture(ix), "frozen": capture(f)}
    # Graph output tensors are owned by distinct page caches.
    keep = [ix, f]
    guards = {"frozen": f.kernel_resources["tile_domain_check"]}
    for arm in arms:
        rng.set_state(cpu_rng)
        fn, _ = make_paged_candidate(args, rng, fp, vendor_baseline=False)
        keep.append(fn)
        pv_runtime.begin(arm)
        trial = "fp16_online" if arm == "fixed" else "checkedbf"
        # Pure online FP16 has no fixed-shift guard or retry buffer.
        with (
            patch.object(base, "prefill_attention", pv_runtime.dispatch),
            patch.dict(os.environ, FLAGOS_PREFILL_SOFTMAX_TRIAL=trial),
        ):
            cases[arm] = capture(fn)
        guards[arm] = fn.kernel_resources["tile_domain_check"]
    checks = check_attention(args, fp, qkv, cases["ixformer"][1], cases["frozen"][1])
    assert (
        checks["fp16_baseline_matches_reference"]
        and checks["low_bit_full_relative_l2"] < 0.01
    )
    assert all(
        g == {"tiles": 256, "rerun_tiles": 256 if stress and k != "fixed" else 0}
        for k, g in guards.items()
    ), guards
    metrics = {k: {"events": []} for k in cases}
    # Rotate the leading arm and alternate order after each complete cycle.
    for i in range(5 + 17):
        names = list(cases)
        start = i % len(names)
        names = names[start:] + names[:start]
        if i // len(names) % 2:
            names.reverse()
        for key in names:
            ms = once(cases[key][0])
            if i >= 5:
                metrics[key]["events"].append(ms)
    for key, data in metrics.items():
        data["ms"] = median(data["events"])
    baseline = cases["frozen"][1]
    for arm in arms:
        y = cases[arm][1]
        metrics[arm]["vs_bf"] = rel(y, baseline)
        if stress and arm != "fixed":
            assert torch.equal(y, baseline)
            metrics[arm]["impl"] = checks["low_bit_full_relative_l2"]
        else:
            tier = resolve(arm, 0, context)
            ref, ideal = reference(
                fixture, tier if tier in physical else PLANS[tier], output_dtype=y.dtype
            )
            metrics[arm]["impl"] = rel(y, ref)
            metrics[arm]["vs_fp32"] = rel(y, ideal)
            metrics["frozen"]["vs_fp32"] = rel(baseline, ideal)
        assert metrics[arm]["impl"] < 0.01, metrics[arm]
    measured = {}
    if groups and not stress:
        for name in ("ixformer", "frozen"):
            groups[name] = [name] * 48

        # Same synthetic input in all layers. The end-to-end test, separately,
        # exercises different real Q/K/V tensors in actual model order.
        class Replay:
            def __init__(self, names):
                self.graphs = [cases[name][0] for name in names]

            def replay(self):
                for g in self.graphs:
                    g.replay()

        chain = {k: Replay(order) for k, order in groups.items()}
        for k, replay in chain.items():
            counts = {name: groups[k].count(name) for name in dict.fromkeys(groups[k])}
            measured[k] = {"hits": counts, "runs_48_ms": []}
            replay.replay()
        torch.cuda.synchronize()
        for i in range(7):
            members = list(chain)
            start = i % len(members)
            members = members[start:] + members[:start]
            if i % 2:
                members.reverse()
            for k in members:
                measured[k]["runs_48_ms"].append(once(chain[k]))
        for k, m in measured.items():
            m["per_call_ms"] = median(m["runs_48_ms"]) / 48
        for k, m in measured.items():
            m["vs_ixformer"] = measured["ixformer"]["per_call_ms"] / m["per_call_ms"]
            m["vs_frozen"] = measured["frozen"]["per_call_ms"] / m["per_call_ms"]
    print(
        json.dumps(
            {
                "context": context,
                "stress": stress,
                "guards": guards,
                "checks": checks,
                "metrics": metrics,
                "hashes": pv_runtime.OBJECTS,
                "policy_replay": measured,
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    with torch.cuda.stream(torch.cuda.Stream()):
        for s in (False, True):
            measure(sys.argv[1].split(","), s)
