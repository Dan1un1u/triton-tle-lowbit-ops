"""Single-S5000 replay utilities. Keep the real paged layout and causal tail."""
import ctypes
import json
import math
import os
import statistics
from pathlib import Path

import torch
import torch_musa

from history_build import digest, manifest
from quant_attention.benchmark import capture_graph
from quant_attention.cache import view_reserved_kv_page
from quant_attention.tensors import QuantizedRows

B = Path("/repo/backends/mthreads_s5000")
HISTORY = B / "w8a8-prefill-history-cached-anchor.so"
TAIL = B / "w8a8-prefill-tail-shared-boundary.so"
LOCK = json.loads((B / "baselines/qwen3-30b-20261206/runtime-lock.json").read_text())
os.environ.update(LOCK["runs"]["w8a8"]["env"])
from backends.mthreads_s5000 import native_prefill_experiment as native  # noqa: E402


def read(context=32768, layer=47):
    torch.musa.set_device(0)
    torch.set_num_threads(8)
    f = Path(f"/fixtures/prefill-kv{context}-layer{layer}.pt")
    h = torch.load(f, map_location="cpu", weights_only=True)
    device = "musa:0"
    raw = torch.zeros((2, h["page_capacity"], 64, 4, 128), dtype=torch.bfloat16, device=device)
    k = view_reserved_kv_page(raw[0], 8, head_major=True)
    v = view_reserved_kv_page(raw[1], 8, transpose=True)
    for x, key in ((k, "k"), (v, "v")):
        ids = h["page_ids"].to(device)
        x.codes.index_copy_(0, ids, h[key].to(device))
        x.scales.index_copy_(0, ids, h[key + "_scale"].to(device))
    q = QuantizedRows(h["q"][-8192:].to(device), h["q_scale"][-8192:].to(device), 128, 8)
    table, lengths, offsets = (h[key].to(device) for key in ("table", "lengths", "offsets"))
    assert lengths.item() == context and tuple(q.codes.shape) == (8192, 32, 128)
    return q, k, v, table, lengths, offsets, context, h["softmax_scale"]


def time_graphs(ops, repeats=15, warmup=3):
    graphs = {}
    for name, op in ops.items():
        op()
        graphs[name], _ = capture_graph(torch.musa, op)
    def replay(i):
        names = list(graphs)
        start = i // 2 % len(names)
        names = names[start:] + names[:start]
        return names if i % 2 == 0 else names[::-1]
    samples = {k: [] for k in ops}
    for i in range(warmup):
        for name in replay(i):
            graphs[name].replay()
    torch.musa.synchronize()
    for i in range(repeats):
        for name in replay(i):
            a, b = (torch.musa.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[name].replay()
            b.record()
            b.synchronize()
            samples[name].append(a.elapsed_time(b))
    return dict(median_ms={k: statistics.median(v) for k, v in samples.items()}, raw_ms=samples)


def parts(path):
    libs, size = native._history_entries(False, True, True, True, str(path))
    hashes = [digest(Path(lib._name)) for lib, _ in libs]
    assert hashes == [digest(path), digest(TAIL)]
    info = (ctypes.c_int * 5)()
    kernel = libs[0][0]
    assert kernel.flagos_native_resources(info) == 0
    occ = ctypes.c_int()
    status = kernel.flagos_native_occupancy(ctypes.byref(occ))
    return [fn for _, fn in libs], size, dict(sha256=hashes, resources=list(info),
                                              occupancy=occ.value if not status else None)


class Split:
    """Capture exactly the staging, history and tail launches over persistent tensors."""

    def __init__(self, fixture):
        self.fixture = fixture
        q, k, v, table, lengths, offsets, ctx, scale = fixture
        pages = ctx // 64
        self.pages = pages
        self.out = torch.empty_like(q.codes, dtype=torch.bfloat16)
        self.lse = torch.empty((32, 8192), device=q.codes.device, dtype=torch.float32)
        self.key = torch.empty((pages, 64, 4, 128), device=q.codes.device, dtype=torch.int8)
        self.value = torch.empty_like(self.key, dtype=torch.float16)
        self.ks = torch.empty((pages, 4, 64), device=q.codes.device, dtype=torch.float32)
        self.ids = torch.arange(pages, device=q.codes.device, dtype=torch.int32)[None, :]
        count = 32 * 256 * parts(HISTORY)[1]
        self.state = torch.zeros(count + 32*272*4*16, device=q.codes.device, dtype=torch.float32)
        self.ticks = self.state[count:].view(32, 272, 4, 16)

    def stage(self):
        q, k, v, table, lengths, offsets, ctx, scale = self.fixture
        native._musa_prefill_pack_paged_kv[(ctx // 4,)](
            k.codes, v.codes, k.scales, v.scales, table, self.key, self.value, self.ks,
            ctx * 4, k.codes.size(0), 4, 128, k.codes.stride(0), v.codes.stride(0),
            k.scales.stride(0), v.scales.stride(0), 16,
            PACK_TILE=64, LOG2_SCALE=scale * math.log2(math.e), K_HEAD_MAJOR=True, num_warps=4)
        torch.arange(self.pages, device=q.codes.device, dtype=torch.int32, out=self.ids[0])

    def call(self, fn, value=None, ks=None, span=64, key=None):
        q, k, v, table, lengths, offsets, ctx, scale = self.fixture
        value = self.value if value is None else value
        ks = self.ks if ks is None else ks
        ctrl = [q.codes, self.key if key is None else key, value, q.scales, ks, self.ids, lengths, self.out, self.lse, self.state]
        status = fn(*[x.data_ptr() for x in ctrl], 8192, ctx, ctx//span, ctx//span, span*512, span*4,
                    span*512, scale, torch.musa.current_stream().musa_stream)
        if status:
            raise RuntimeError(f"MUSA status {status}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--layer", type=int, default=47)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=15)
    a = parser.parse_args()
    x = Split(read(a.context, a.layer))
    x.stage()
    (frozen, tail), n, info = parts(HISTORY)
    x.call(frozen)
    x.call(tail)
    original = x.out.clone()
    q, k, v, table, lens, offsets, ctx, scale = x.fixture
    full = lambda: native.prefill_paged_attention(q, k, v, table, lens, offsets, x.out, ctx, scale)
    assert full() and torch.equal(original, x.out), "split != deployed path"
    ops = dict(stage=x.stage, tail=lambda: x.call(tail), deployed=full, history=lambda: x.call(frozen))
    # Diagnostic only. For INT8 history the raw storage below stands in for an
    # equally sized INT8 input. Q/K, exponents, addresses and waits are real.
    meta = {"history": info}
    ks128 = x.ks.view(-1, 2, 4, 64).transpose(1, 2).contiguous()
    packed = {k:x.key.permute(*v).contiguous() for k,v in (("hm",(0,2,1,3)),("stream",(2,0,1,3)))}
    for variant in a.variants:
        folder = a.root / variant
        assert manifest(folder) == json.loads((folder / "build.json").read_text())
        (fn, _), ne, meta[variant] = parts(folder / "candidate.so")
        assert n == ne
        layout = next((k for k in packed if k in variant.split("-")), None)
        if layout:
            ops[variant] = lambda fn=fn, k=packed[layout]: x.call(fn, key=k)
        elif "p128" in variant.split("-"):
            ops[variant] = lambda fn=fn: x.call(fn, ks=ks128, span=128)
        else:
            ops[variant] = lambda fn=fn: x.call(fn)
    times = time_graphs(ops, a.repeats)
    for variant in a.variants:
        if variant.endswith("clock"):
            from instrument import LABELS
            x.ticks.zero_()
            ops[variant]()
            ticks = x.ticks.cpu().view(-1, 16)
            active = ticks[ticks[:, 11] > 0]
            m = active.double().sum(0)
            if not len(active) or m[:11].sum() == 0:
                raise RuntimeError("Empty clock trace")
            aggregate = {key: round(float(z / m[11]), 2) for key, z in zip(LABELS, m)}
            if variant.endswith("jointclock"):
                aggregate["qk_vwait_pv_joinqk"] = aggregate.pop("join_qk")
                for key in ("qk_issue", "wait_value", "pv_issue"):
                    del aggregate[key]
            meta[variant].update(warps=len(active), ticks_per_page=aggregate)
            print(variant, aggregate)
    print(times["median_ms"])
    print({k: (v["resources"], v["occupancy"]) for k, v in meta.items()})
    a.output.write_text(json.dumps(dict(diagnostic_only=True, gpu=os.environ["PV_GPU"], layer=a.layer,
                                       context=ctx, meta=meta, **times), indent=2))


if __name__ == "__main__":
    main()
