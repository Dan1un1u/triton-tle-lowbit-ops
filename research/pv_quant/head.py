"""T150 head-major ablation and grouped INT8 replay on captured quantized Q/K/V."""

import importlib.util
import json
import math
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from screen import ROOT, tensors

from qwen3_int8 import t150_prefill_attention as base


def head_module(width):
    # Preserve the checked BF16 fast path and its fallback, only change row order
    # and extend the causal mask across all intersected pages for width > 128.
    assert base.SOURCE_SHA256 == "fc8c0c4a87b249b765bc86150ae16e4d14edaf24b30c662dbe849b568788aa6d"
    src = Path(base.__file__).read_text()
    a = src.index("        first_query =", src.index("def _prefill("))
    b = src.index("        rows =", a)
    src = (
        src[:a]
        + """        head = query_tile % 8
        first_query = (query_tile // 8) * BLOCK_Q
        query_tile = head * (8192 // BLOCK_Q) + query_tile // 8
"""
        + src[b:]
    )
    src = src.replace("query_token = first_query + rows // 8", "query_token = first_query + rows")
    src = src.replace("group * 8 + rows % 8", "group * 8 + head")
    src = src.replace(
        "relative_query = query_token % KEY_TILE",
        "relative_query = query_token - (first_query // KEY_TILE) * KEY_TILE",
    )
    a = src.index(
        "        if LAST_SPLIT:\n            maximum, denominator, numerator = _page_step(",
        src.index("def _prefill("),
    )
    b = src.index("        if CHECK_MODE == 1:", a)
    tail = (
        src[a:b]
        .replace("if LAST_SPLIT:", f"for tail in range(0, {max(1, width // 128)}):")
        .replace(
            "table, causal_page, group, relative_query,",
            "table, causal_page + tail, group, relative_query - tail * KEY_TILE,",
        )
    )
    src = src[:a] + tail + src[b:]
    path = Path(f"/tmp/head{width}.py")
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


class Replay:
    def __init__(self, n, rank, layer):
        self.d = d = torch.load(ROOT / f"pv-{n}-{rank}-{layer:02d}.pt", map_location="cpu", weights_only=True)
        assert n in (8192, 16384, 24576, 32768) and (n, rank, layer) == (d["context"], d["rank"], d["layer"])
        self.n = n
        self.p = n // 128
        self.scale = d["scale"] * math.log2(math.e)
        self.q, self.qs, k, ks, v, vs = [
            d[x].cuda().contiguous() for x in ["full_q", "full_qs", "k", "ks", "v", "vs"]
        ]
        # Recreate the transposed V cache in physical page order. Same mapping on both sides.
        self.table256 = torch.arange(256, device="cuda", dtype=torch.int32)
        self.table = torch.arange(self.p, dtype=torch.int32, device="cuda")
        self.raw = (
            k.transpose(1, 2).contiguous(),
            v,
            ks.transpose(1, 2).contiguous(),
            vs.transpose(1, 2).contiguous(),
        )
        self.qh = torch.empty_like(self.q)
        self.sh = torch.empty_like(self.qs)
        self.k, self.ks, self.v, self.vs = [torch.empty_like(x) for x in (k, ks, v, vs)]
        self.vb = torch.empty_like(v, dtype=torch.bfloat16)
        self.gate = torch.empty(3, device="cuda")
        self.staged(False)
        self.staged(True)
        assert (
            torch.equal(self.k, k)
            and torch.equal(self.v, v)
            and torch.equal(self.ks, ks)
            and torch.equal(self.vs, vs)
        )

    def stage_cache(self, fp):
        k, v, ks, vs = self.raw
        base._stage_kv_tiles[(16, 2, self.p)](
            k,
            v,
            ks,
            vs,
            self.table,
            self.k,
            self.vb if fp else self.v,
            self.ks,
            self.vs,
            self.p,
            *[x.stride(0) for x in self.raw],
            128,
            fp,
            True,
            num_warps=4,
        )
        bound = (
            base._norm_bound(self.q, self.qs, False) * base._norm_bound(self.k, self.ks, True)
        ).sqrt() * self.d["scale"]
        self.gate.copy_(torch.stack((self.vs.amax(), self.ks.amin(), bound)))

    def transpose(self):
        for raw, dst in [(self.q, self.qh), (self.qs, self.sh)]:
            dst.view(2, 8, 8192, -1).copy_(raw.view(2, 8192, 8, -1).transpose(1, 2))

    def staged(self, fp):
        self.stage_cache(fp)
        self.transpose()

    def bf(self, width, head, mod, y, bits, mode):
        q, qs = (self.qh, self.sh) if head else (self.q, self.qs)
        return mod._prefill[(65536 // width, 2, 1)](
            q,
            self.k,
            self.vb,
            qs,
            self.ks,
            self.vs,
            self.vb,
            self.table,
            y,
            y,
            y,
            self.gate,
            bits,
            self.p,
            32768,
            32768,
            256,
            256,
            1,
            self.p - 64,
            256,
            self.scale,
            width,
            True,
            False,
            3,
            True,
            True,
            128,
            mode,
            num_warps=max(4, width // 32),
            num_stages=1,
        )

    def make(self, name, mod):
        width = int(name[1:].split("_")[0])
        head = name[0] != "b"
        y = torch.empty((8192, 16, 128), device="cuda", dtype=torch.bfloat16)
        bits = torch.empty((131072 // width,), device="cuda", dtype=torch.int8)

        def stages():
            return self.stage_cache(True)

        def main():
            obj = self.bf(width, head, mod, y, bits, 1)
            self.bf(width, head, mod, y, bits, 2)
            return obj

        steps = {"stage": stages}
        if head:
            steps["transpose"] = self.transpose
        if name.startswith("g"):
            steps = group_steps(self, name, width, mod, y, bits)
        else:
            steps["attention"] = main

        def all_ops():
            for fn in steps.values():
                obj = fn()
            return obj

        obj = all_ops()
        rec = {
            "regs": obj.n_regs,
            "spills": obj.n_spills,
            "shared": obj.metadata.shared,
            "dots": [
                line.strip()[:260] for line in obj.asm.get("ttgir", "").splitlines() if "tt.dot " in line
            ][:4],
        }
        all_ops()
        graphs = {}
        for label, fn in [("total", all_ops), *steps.items()]:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                fn()
            graphs[label] = g
        return graphs, rec, y, bits, steps


def once(g):
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def run(mods, n, r, l, repeats):
    obj = Replay(n, r, l)
    cases = {k: obj.make(k, m) for k, m in mods.items()}
    results = {}
    for i in range(4 + repeats):
        for name in list(cases) if not i % 2 else list(reversed(cases)):
            g, rec, y, bits, _ = cases[name]
            ms = once(g["total"])
            if i >= 4:
                rec.setdefault("ms", []).append(ms)
    for name, (graphs, rec, y, bits, keep) in cases.items():
        graphs["total"].replay()
        ref = cases["b512"][2]
        idx = list(obj.d["positions"])
        assert torch.equal(ref[idx].cpu(), obj.d["observed"])
        err = float((y.float() - ref.float()).square().sum())
        norm = float(ref.float().square().sum())
        rec.update(
            median_ms=median(rec["ms"]),
            error_sq=err,
            ref_sq=norm,
            full_vs_bf=math.sqrt(err / norm),
            reruns=int(bits.sum()),
        )
        assert rec["reruns"] == 0 and math.isfinite(err)
        if name.startswith("g"):
            validate(obj, name, y, rec, keep)
        else:
            assert rec["full_vs_bf"] < 0.001
        parts = {}
        for label, graph in graphs.items():
            if label != "total":
                graph.replay()
                parts[label] = median(once(graph) for _ in range(5))
        rec["stages_ms"] = parts
        results[name] = rec
    print(json.dumps({"context": n, "rank": r, "layer": l, "metrics": results}, allow_nan=False), flush=True)


from quant_attention.attention import _load_page_tile


@triton.jit
def _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols):
    offset = page * 2 + kv
    k = _load_page_tile(kp, offset * 16384, 0, 128, 128, 128, 128, False)
    ks = tl.load(ksp + offset * 128 + cols)
    vs = tl.load(vsp + offset * 128 + cols)
    logits = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (qs[:, None] * ks[None, :])
    score = tl.where(page * 128 + cols[None, :] <= first + rows[:, None], logits, -float("inf"))
    w = tl.exp2(score)
    return w, w * vs[None, :]


@triton.jit
def _scan(
    qp,
    qsp,
    kp,
    ksp,
    vsp,
    peaks,
    masses,
    scale: tl.constexpr,
    pages: tl.constexpr,
    B: tl.constexpr,
    CHUNK: tl.constexpr,
    SHARE: tl.constexpr,
    FAST: tl.constexpr,
):
    tid = tl.program_id(0)
    chunk = tl.program_id(1)
    kv = tid // (65536 // B)
    first = (pages - 64) * 128 + tid * B % 8192
    rows = tl.arange(0, B)
    cols = tl.arange(0, 128)
    q = _load_page_tile(qp, 0, tid * B, 131072, 128, 128, B, False)
    qs = tl.load(qsp + tid * B + rows) * scale
    for page in range(chunk * CHUNK, (chunk + 1) * CHUNK):
        peak = tl.zeros((B,), tl.float32)
        mass = tl.zeros((B,), tl.float32)
        if page * 128 < first + B:
            if FAST == 2:
                offset = page * 2 + kv
                k = _load_page_tile(kp, offset * 16384, 0, 128, 128, 128, 128, False)
                ks = tl.load(ksp + offset * 128 + cols)
                vs = tl.load(vsp + offset * 128 + cols)
                logits = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (
                    qs[:, None] * ks[None, :]
                )
                score = tl.where(
                    page * 128 + cols[None, :] <= first + rows[:, None],
                    logits + tl.log2(vs)[None, :],
                    -float("inf"),
                )
                peak = tl.exp2(tl.max(score, axis=1))
            else:
                w, t = _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols)
                peak = tl.max(t, axis=1)
                if not FAST:
                    mass = tl.sum(w, axis=1)
        off = ((tid * B // SHARE + rows // SHARE) * 256 + page) * SHARE + rows % SHARE
        tl.store(peaks + off, peak)
        if not FAST:
            tl.store(masses + off, mass)


@triton.jit
def _reduce(peaks, masses, importance, denom, pages: tl.constexpr, B: tl.constexpr, FAST: tl.constexpr):
    tid = tl.program_id(0)
    idx = tl.arange(0, 256)
    rows = tl.arange(0, B)
    off = (tid * 256 + idx[:, None]) * B + rows[None, :]
    scores = tl.load(peaks + off)
    norm = tl.maximum(tl.max(scores, axis=0), 1.0e-30)
    mx = tl.max(scores / norm[None, :], axis=1)
    stop = pages - 64 + (tid * B % 8192 + B + 127) // 128
    tl.store(importance + tid * 256 + idx, tl.where(idx < stop, mx, -1.0))
    if not FAST:
        tl.store(denom + tid * B + rows, tl.sum(tl.load(masses + off), axis=0))


@triton.jit
def _rank(importance, order):
    tid = tl.program_id(0)
    keys = tl.arange(0, 256)
    i = tl.program_id(1) * 16 + tl.arange(0, 16)
    values = tl.load(importance + tid * 256 + keys)
    val = tl.load(importance + tid * 256 + i)
    before = (values[None, :] > val[:, None]) | (
        (values[None, :] == val[:, None]) & (keys[None, :] < i[:, None])
    )
    rank = tl.sum(before.to(tl.int32), axis=1)
    tl.store(order + tid * 256 + rank, i)


@triton.jit
def _vsum(vp, sums):
    tid = tl.program_id(0)
    rows = tid * 32 + tl.arange(0, 32)
    x = tl.load(vp + rows[:, None] * 128 + tl.arange(0, 128)[None, :])
    tl.store(sums + rows, tl.sum(x.to(tl.int32), axis=1) * 128)


@triton.jit
def _ordered(
    qp,
    qsp,
    kp,
    ksp,
    vp,
    vsp,
    sums,
    peaks,
    denom,
    order,
    gate,
    bits,
    output,
    scale: tl.constexpr,
    pages: tl.constexpr,
    B: tl.constexpr,
    TOP: tl.constexpr,
    G: tl.constexpr,
    FAST: tl.constexpr,
):
    # Outer index follows head-major BF16 fallback, programs visit long prefixes first.
    rev = 65536 // B - 1 - tl.program_id(0)
    kv = tl.program_id(1)
    head = rev % 8
    start = (rev // 8) * B
    first = (pages - 64) * 128 + start
    tid = (kv * 8 + head) * (8192 // B) + rev // 8
    end = (first + B + 127) // 128
    rows = tl.arange(0, B)
    cols = tl.arange(0, 128)
    q = _load_page_tile(qp, 0, tid * B, 131072, 128, 128, B, False)
    qs = tl.load(qsp + tid * B + rows) * scale
    total = tl.zeros((B, 128), tl.float32)
    rolling_sum = tl.zeros((B,), tl.float32)
    # The tile shares page IDs, while each individual row gets its own group maximum.
    # Only one integer tile is live. Merge it into the FP32 accumulator at group exit.
    for g in range(TOP + (end - TOP + G - 1) // G):
        lo = tl.where(g < TOP, g, TOP + (g - TOP) * G)
        hi = tl.minimum(end, tl.where(g < TOP, lo + 1, lo + G))
        loc = lo + tl.arange(0, G)
        ids = tl.load(order + tid * 256 + loc, loc < hi, other=0)
        values = tl.load(peaks + (tid * 256 + ids[:, None]) * B + rows[None, :], loc[:, None] < hi, other=0.0)
        peak = tl.maximum(tl.max(values, axis=0), 1.0e-30)
        gain = 255.0 / peak
        dot = tl.zeros((B, 128), tl.int32)
        correction = tl.zeros((128,), tl.int32)
        for j in range(lo, hi):
            page = tl.load(order + tid * 256 + j)
            offset = page * 2 + kv
            v = _load_page_tile(vp, offset * 16384, 0, 128, 128, 1, 128, True)
            w, t = _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols)
            if FAST:
                rolling_sum += tl.sum(w, axis=1)
            # FP32 spacing is one around 1.5*2^23 - 128. Low byte = RN(t*gain)-128.
            code = tl.fma(t, gain[:, None], 12582784.0).to(tl.int32, bitcast=True).to(tl.int8)
            ci = tl.reshape(tl.permute(tl.reshape(code, (B // 16, 4, 4, 128)), (0, 2, 1, 3)), (B, 128))
            dot = tl.dot(ci, v, dot, out_dtype=tl.int32)
            correction += tl.load(sums + offset * 128 + cols)
        step = tl.reshape(tl.permute(tl.reshape(peak, (B // 16, 4, 4)), (0, 2, 1)), (B,)) * (1.0 / 255.0)
        total = tl.fma((dot + correction[None, :]).to(tl.float32), step[:, None], total)
    ri = rows // 16 * 16 + rows % 4 * 4 + rows // 4 % 4
    dst = (start + ri) * 16 + kv * 8 + head
    if FAST:
        mass = tl.reshape(tl.permute(tl.reshape(rolling_sum, (B // 16, 4, 4)), (0, 2, 1)), (B,))
    else:
        mass = tl.load(denom + tid * B + ri)
    valid = (mass >= 8.470329472543003e-22) & (mass <= 1.2089258196146292e24)
    ok = (tl.load(gate) <= 65504.0 / 127.0) & (tl.load(gate + 1) >= 0.0) & (tl.load(gate + 2) <= 1024.0)
    bad = (tl.min(valid.to(tl.int32), axis=0) == 0) | (~ok)
    tl.store(bits + tl.program_id(0) * 2 + kv, bad.to(tl.int8))
    tl.store(output + dst[:, None] * 128 + cols[None, :], total / mass[:, None])


def group_steps(obj, name, b, mod, y, bits):
    _, top, span, *extra = name.split("_")
    chunk = int(extra[0]) if extra else 1
    natural = "id" in extra
    fast = 2 if "log" in extra else int("max" in extra)
    scan_b = 512 if "wide" in extra else b
    scan_nw = 8 if "w8" in extra else max(4, scan_b // 32)
    nw = max(4, b // 32) if "few" in extra else max(4, b // 16)
    top, span = int(top), int(span)
    m = 131072 // b
    device = "cuda"
    peaks = torch.empty((m, 256, b), device=device)
    masses = torch.empty_like(peaks) if not fast else torch.empty(1, device=device)
    denom = torch.empty((m, b), device=device)
    importance = torch.empty((m, 256), device=device)
    order = torch.empty((m, 256), dtype=torch.int32, device=device)
    sums = torch.empty((obj.p, 2, 128), device=device, dtype=torch.int32)

    def stage():
        obj.stage_cache(False)
        # Prepare the protected BF16 rerun branch too. Include both writes.
        k, v, ks, vs = obj.raw
        base._stage_kv_tiles[(16, 2, obj.p)](
            k,
            v,
            ks,
            vs,
            obj.table,
            obj.k,
            obj.vb,
            obj.ks,
            obj.vs,
            obj.p,
            *[x.stride(0) for x in obj.raw],
            128,
            True,
            True,
            num_warps=4,
        )
        _vsum[(obj.p * 8,)](obj.v, sums, num_warps=4)

    def scan():
        return _scan[(131072 // scan_b, 256 // chunk)](
            obj.qh,
            obj.sh,
            obj.k,
            obj.ks,
            obj.vs,
            peaks,
            masses,
            obj.scale,
            obj.p,
            scan_b,
            chunk,
            b,
            fast,
            num_warps=scan_nw,
            num_stages=1,
        )

    def rank():
        _reduce[(m,)](peaks, masses, importance, denom, obj.p, b, fast, num_warps=max(4, b // 16))
        if natural:
            order.copy_(obj.table256)
        else:
            _rank[(m, 16)](importance, order, num_warps=4)

    def main():
        h = _ordered[(65536 // b, 2)](
            obj.qh,
            obj.sh,
            obj.k,
            obj.ks,
            obj.v,
            obj.vs,
            sums,
            peaks,
            denom,
            order,
            obj.gate,
            bits,
            y,
            obj.scale,
            obj.p,
            b,
            top,
            span,
            fast,
            num_warps=nw,
            num_stages=1,
        )
        obj.bf(b, True, mod, y, bits, 2)
        return h

    main.ids = order
    main.natural = natural
    main.scores = importance
    return {"stage": stage, "transpose": obj.transpose, "peak_scan": scan, "rank": rank, "attention": main}


def validate(obj, name, y, rec, steps):
    b, top, span = map(int, name[1:].split("_")[:3])
    estimate = name[0] in "st"
    probes = 1 if name[0] == "s" else 4
    margin = 4.0 if probes == 1 else 2.0

    def predicted(peak, rank):
        if not estimate:
            return peak
        return torch.where(rank < top, peak, torch.where((rank - top) % span < probes, peak * margin, 0.0))

    ids = steps["attention"].ids.cpu().long()
    scores = steps["attention"].scores.cpu()
    expected_ids = (
        torch.arange(256).expand_as(ids)
        if steps["attention"].natural
        else scores.argsort(dim=-1, descending=True, stable=True)
    )
    assert torch.equal(ids, expected_ids)
    s, _, vc, vsc, _, _, _ = tensors(obj.d, slice(None))
    w = s.exp2()
    t = (w * vsc).unflatten(-1, (-1, 128))
    rows = torch.tensor(obj.d["positions"]).repeat_interleave(8)
    heads = torch.arange(16).view(2, 8).repeat(1, len(obj.d["positions"]))
    ti = heads * (8192 // b) + rows[None, :] // b
    rank = ids.argsort(-1)[ti][..., : obj.p]
    g = torch.where(rank < top, rank, top + (rank - top) // span)
    peak = t.amax(-1)
    caps = torch.zeros((*peak.shape[:-1], 256)).scatter_reduce_(-1, g, predicted(peak, rank), "amax")
    step = caps.gather(-1, g).clamp_min(1.0e-30) / 255.0
    est = (((t / step[..., None]).round().clamp(0, 255) * step[..., None]).flatten(-2) @ vc) / w.sum(
        -1, keepdim=True
    )
    actual = (
        y[list(obj.d["positions"])]
        .cpu()
        .reshape(-1, 2, 8, 128)
        .permute(1, 0, 2, 3)
        .reshape(2, -1, 128)
        .float()
    )
    rec["impl"] = float((actual - est.bfloat16().float()).norm() / est.bfloat16().float().norm())
    assert rec["impl"] < 0.01, rec["impl"]
    # Recompute a whole shared tile per KV head independently from input codes.
    # Different local heads and offsets, including the final causal page.
    positions = [(0, 8192 - b), (5, (4096 // b) * b)]
    ref_errors = []
    mismatches = []
    for h, start in positions:
        q = obj.d["full_q"].reshape(2, 8192, 8, 128)[:, start : start + b, h].float()
        qs = obj.d["full_qs"].reshape(2, 8192, 8, 1)[:, start : start + b, h].float()
        k = obj.d["k"].transpose(0, 1).reshape(2, obj.n, 128).float()
        ks = obj.d["ks"].transpose(0, 1).reshape(2, 1, obj.n)
        end = obj.n - 8192 + torch.arange(start, start + b)
        mask = torch.arange(obj.n)[None, :] > end[:, None]
        w = ((q @ k.mT) * ((qs * obj.scale) * ks)).masked_fill(mask[None], -torch.inf).exp2()
        x = (w * vsc).unflatten(-1, (-1, 128))
        peaks = x.amax(-1)
        subset = peaks[:, 15::16] if estimate else peaks
        relevance = (subset / subset.amax(-1, keepdim=True).clamp_min(1e-30)).amax(1)
        stop = int(end[-1] // 128 + 1)
        relevance[:, stop:] = -1.0
        if getattr(steps["attention"], "causal_first", False):
            relevance[:, stop - 4 : stop] += 2.0
        pages = relevance.argsort(dim=-1, descending=True, stable=True)
        if steps["attention"].natural:
            pages = torch.arange(obj.p).expand(2, -1)
        tids = (torch.arange(2) * 8 + h) * (8192 // b) + start // b
        gpu_order = ids[tids, : obj.p]
        mismatches.append(int((pages != gpu_order).sum()))
        rank = pages.argsort(-1)[:, None].expand(-1, b, -1)
        tag = torch.where(rank < top, rank, top + (rank - top) // span)
        caps = torch.zeros_like(peaks).scatter_reduce_(-1, tag, predicted(peaks, rank), "amax")
        step = caps.gather(-1, tag).clamp_min(1e-30) / 255.0
        rounded = (x / step[..., None]).round().clamp(0, 255)
        expect = (((rounded * step[..., None]).flatten(-2) @ vc) / w.sum(-1, keepdim=True)).bfloat16().float()
        got = y[start : start + b, h::8].transpose(0, 1).cpu().float()
        ref_errors.append(float((got - expect).norm() / expect.norm()))
    rec["independent_impl"] = max(ref_errors)
    rec["different_page_ids"] = sum(mismatches)
    assert rec["independent_impl"] < 0.01, (name, ref_errors, mismatches)


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert base._is_t150(torch.device("cuda"))
    suites = {
        "check": [
            "b512",
            "h256",
            "g256_16_8_32_wide_max",
            "g256_16_8_32_wide_max_id",
            "g128_64_2_32_wide_max",
        ],
        "speed": [
            "b512",
            "g256_16_8_32_wide_max",
            "g256_16_8_32_wide_log",
            "g128_16_8_32_wide_max",
            "g256_32_4_32_wide_log",
            "g128_64_2_32_wide_log",
        ],
        "wide": [
            "b512",
            "g128_16_8_32_wide",
            "g128_16_8_256_wide",
            "g128_16_8_32_w8",
            "g64_32_4_32_wide",
            "g256_16_8_32_wide",
        ],
        "scan": ["b512", "g128_16_8_8", "g128_16_8_256", "g128_16_8_256_id", "g128_16_8_256_few"],
        "probe": ["b512", "h128", "g128_16_8"],
        "bf": ["b512", "h512", "b128", "h128", "h64"],
    }
    mods = {
        name: base if name[0] == "b" else head_module(int(name[1:].split("_")[0]))
        for name in suites[sys.argv[1]]
    }
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for case in sys.argv[2:]:
            run(mods, *map(int, case.split(",")), 12)
