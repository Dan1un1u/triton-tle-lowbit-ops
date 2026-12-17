"""Same-die staged-input graph replay. Never imports the old experimental kernels."""

import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

import torch
from group_kernel import build, expected_group
from screen import ROOT, normal, tensors, units

from qwen3_int8 import t150_prefill_attention as base

GROUPED = ("one", "dual", "two", "pow", "add", "split2", "split4", "packed", "k64", "rolling", "halfbin")

RN = """
@tl.core.extern
def _nearest_p(value, _semantic=None):
    return tl.core.extern_elementwise("", "", [value], {(tl.float32,): ("llvm.nvvm.f2i.rn", tl.int32)},
                                        is_pure=True, _semantic=_semantic)

"""
BODY = """    peak = tl.maximum(tl.max(weighted, axis=1), 1.0e-30)
    norm = weighted * (LEVELS / peak)[:, None]
    codes = (_nearest_p(norm) - ZERO).to(tl.int8)
    product = tl.dot(codes, v, out_dtype=tl.int32)
    if ZERO != 0:
        value_sum = tl.load(v_sum_ptr + (safe_page * 2 + kv_head) * 128 + columns)
        product += value_sum[None, :] * ZERO
    numerator = tl.fma(product.to(tl.float32), (peak * (1.0 / LEVELS))[:, None], numerator)
"""


def compile_variant(name):
    if name == "bf":
        return base
    if name in GROUPED:
        return build(base, name)
    text = Path(base.__file__).read_text()
    assert text.count("@triton.jit\ndef _page_step(") == 1
    text = text.replace("@triton.jit\ndef _page_step(", RN + "@triton.jit\ndef _page_step(")
    a = text.index("    if PV_INT8:", text.index("def _page_step("))
    b = text.index("    return next_max, next_sum, numerator", a)
    body = BODY.replace("LEVELS", "255.0" if name.startswith("u8") else "127.0").replace(
        "ZERO", "128" if name.startswith("u8") else "0"
    )
    if name == "peak":
        body = """    next_max = tl.maximum(row_max, tl.max(weighted, axis=1))
"""
    if name.startswith("oracle"):
        body = """    norm = weighted * row_max[:, None]
    codes = (_nearest_p(norm) - 128).to(tl.int8)
    numerator = tl.dot(codes, v, numerator, out_dtype=tl.int32)
"""
    # 1.5 * 2**23 - 128. At this magnitude the FP32 spacing is one.
    # For [0,255] the low byte of the FMA result holds RN(x) - 128.
    if "magic" in name:
        body = body.replace(
            "norm = weighted * (255.0 / peak)[:, None]",
            "norm = tl.fma(weighted, (255.0 / peak)[:, None], 12582784.0)",
        )
        body = body.replace("(_nearest_p(norm) - 128)", "norm.to(tl.int32, bitcast=True)")
        body = body.replace(
            "norm = weighted * row_max[:, None]", "norm = tl.fma(weighted, row_max[:, None], 12582784.0)"
        )
    text = text[:a] + body + text[b:]
    if name == "peak":
        text = (
            text[
                : text.index(
                    "        if CHECK_MODE == 1:", text.index("        for page in range(begin, end):")
                )
            ]
            + """
        tl.store(maxima + output_row, tl.maximum(maximum, 1.0e-30))
"""
        )
    if name.startswith("oracle"):
        text = text.replace(
            'maximum = tl.full((BLOCK_Q,), -float("inf"), tl.float32)',
            "maximum = 255.0 / tl.load(maxima + output_row)",
        )
        text = text.replace(
            "numerator = tl.zeros((BLOCK_Q, 128), tl.float32)",
            "numerator = tl.zeros((BLOCK_Q, 128), tl.int32)",
        )
        text = text.replace(
            "numerator /= divisor[:, None]",
            """correction = tl.load(v_sum_ptr + (causal_page * 2 + group) * 128 + cols)
            final = (numerator + 128 * correction[None, :]).to(tl.float32)
            result = final * ((1.0 / maximum) / divisor)[:, None]""",
        )
        text = text.replace("cols[None, :], numerator)", "cols[None, :], result)")
    if name.endswith("late"):
        a = text.index("    if FIXED_SHIFT:\n        v = _load_page_tile")
        b = text.index("    score *=", a)
        load = text[a:b].replace("    if FIXED_SHIFT:\n        v =", "    v =")
        text = text[:a] + text[b:]
        text = text.replace("    product = tl.dot(codes, v,", load + "    product = tl.dot(codes, v,")
    if "perm" in name:
        text = text.replace(
            "    product = tl.dot(codes, v,",
            """    codes = tl.reshape(tl.permute(tl.reshape(codes, (32, 4, 4, 128)), (0, 2, 1, 3)), (512, 128))
    peak = tl.reshape(tl.permute(tl.reshape(peak, (32, 4, 4)), (0, 2, 1)), (512,))
    product = tl.dot(codes, v,""",
        )
        text = text.replace(
            "    numerator = tl.dot(codes, v,",
            """    codes = tl.reshape(tl.permute(tl.reshape(codes, (32, 4, 4, 128)), (0, 2, 1, 3)), (512, 128))
    numerator = tl.dot(codes, v,""",
        )
        text = text.replace(
            "        data_row = output_row * SPLITS + split",
            """        restored = (rows // 16) * 16 + (rows % 4) * 4 + ((rows // 4) % 4)
        output_row = (first_query + restored // 8) * 16 + group * 8 + restored % 8
        denominator = tl.reshape(tl.permute(tl.reshape(denominator, (32, 4, 4)), (0, 2, 1)), (512,))
        maximum = tl.reshape(tl.permute(tl.reshape(maximum, (32, 4, 4)), (0, 2, 1)), (512,))
        data_row = output_row * SPLITS + split""",
        )
    if "bias" in name:
        a = text.index("    product = tl.dot(codes, v,")
        b = text.index("    numerator = tl.fma(product", a)
        text = (
            text[:a]
            + """    bias = tl.load(v_sum_ptr + (safe_page * 2 + kv_head) * 128 + columns)
    initial = tl.broadcast_to(bias[None, :], (512, 128))
    product = tl.dot(codes, v, initial, out_dtype=tl.int32)
"""
            + text[b:]
        )
    file = Path("/tmp") / f"fold_{name}.py"
    file.write_text(text)
    spec = importlib.util.spec_from_file_location(file.stem, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[file.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def run(context, rank, layer, mods, repeats):
    d = torch.load(ROOT / f"pv-{context}-{rank}-{layer:02d}.pt", map_location="cpu", weights_only=True)
    q, qs, k, ks, v, vs = [d[key].contiguous().cuda() for key in ["full_q", "full_qs", "k", "ks", "v", "vs"]]
    vb = (v.float() * vs[:, :, None, :]).bfloat16()
    sums = v.sum(-1, dtype=torch.int32)
    bias = sums * 128
    if "packed" in mods:
        # Bias centers exact 128-term products at a float bit pattern with unit spacing.
        packed = bias + 0x4B400000
    if "k64" in mods:
        k64 = k.reshape(-1, 2, 2, 64, 128).transpose(1, 2).reshape(-1, 2, 64, 128).contiguous()
        v64 = v.reshape(-1, 2, 128, 2, 64).permute(0, 3, 1, 2, 4).reshape(-1, 2, 128, 64).contiguous()
        ks64 = ks.reshape(-1, 2, 2, 64).transpose(1, 2).reshape(-1, 2, 64).contiguous()
        vs64 = vs.reshape(-1, 2, 2, 64).transpose(1, 2).reshape(-1, 2, 64).contiguous()
        bias64 = v64.sum(-1, dtype=torch.int32) * 128
    prefix = sums.cumsum(0, dtype=torch.int32)
    peaks = torch.empty((131072,), device="cuda", dtype=torch.float32)
    bound = (base._norm_bound(q, qs, False) * base._norm_bound(k, ks, True)).sqrt() * d["scale"]
    gate = torch.stack((vs.amax(), ks.amin(), bound))
    table = torch.arange(context // 128, dtype=torch.int32, device="cuda")
    out = {}
    bits = {}
    graphs = {}
    record = {}

    def launch(name, mode):
        key = "bf" if mode == 2 else name
        val = vb if key == "bf" else v
        aux = sums if key.startswith("u8") else val
        if "bias" in key or key in GROUPED:
            aux = bias
        if key.startswith("oracle"):
            aux = prefix
        y = out[name] if name != "peak" else out["bf"]
        bq = 256 if "256" in name else 512
        kb = 64 if key == "k64" else 128
        keydata, keyscale, valscale = k, ks, vs
        if kb == 64:
            keydata, keyscale, val, valscale, aux = k64, ks64, v64, vs64, bias64
        if key == "packed":
            aux = packed
        return mods[key]._prefill[(65536 // bq, 2, 1)](
            q,
            keydata,
            val,
            qs,
            keyscale,
            valscale,
            aux,
            table,
            y,
            peaks if key in ("peak", "one", "two", "dual") or key.startswith("oracle") else y,
            y,
            gate,
            bits["bf" if name == "peak" else name],
            context // kb,
            keydata.stride(0),
            val.stride(0),
            keyscale.stride(0),
            valscale.stride(0),
            1,
            (context - 8192) // kb,
            256,
            d["scale"] * math.log2(math.e),
            bq,
            True,
            False,
            3,
            key == "bf",
            True,
            kb,
            mode,
            num_warps=16,
            num_stages=1,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name in mods:
            if name == "peak":
                launch("peak", 1)
                continue
            out[name] = torch.empty((8192, 16, 128), device="cuda", dtype=torch.bfloat16)
            bits[name] = torch.empty((512 if "256" in name else 256,), device="cuda", dtype=torch.int8)
            obj = launch(name, 1)
            launch(name, 2)
            record[name] = {"regs": obj.n_regs, "spill": obj.n_spills, "ms": []}
            ir = obj.asm.get("ttgir", "")
            record[name]["dot_ir"] = [l.strip()[:200] for l in ir.splitlines() if "tt.dot " in l][:4]
            graphs[name] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[name], stream=stream):
                launch(name, 1)
                launch(name, 2)
        for i in range(4 + repeats):
            for name in list(graphs) if i % 2 == 0 else list(reversed(graphs)):
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                graphs[name].replay()
                b.record()
                b.synchronize()
                if i >= 4:
                    record[name]["ms"].append(a.elapsed_time(b))
    torch.cuda.synchronize()
    idx = list(d["positions"])
    assert torch.equal(out["bf"][idx].cpu(), d["observed"]), rel(out["bf"][idx].cpu(), d["observed"])
    assert all(int(v.sum()) == 0 for v in bits.values()), "sample reference excludes fallback"
    s, _, vc, vsc, val, _, _ = tensors(d, slice(None))
    w = (s - s.amax(-1, keepdim=True)).exp2()
    for name, x in record.items():
        z = out[name][idx].cpu().view(-1, 2, 8, 128).permute(1, 0, 2, 3).reshape(2, -1, 128)
        x.update(
            error_sq=float((out[name].float() - out["bf"].float()).square().sum()),
            ref_sq=float(out["bf"].float().square().sum()),
            median_ms=statistics.median(x["ms"]),
            rerun=int(bits[name].sum()),
            full_vs_bf=rel(out[name], out["bf"]),
            sample_vs_float=rel(z, normal(w) @ val),
        )
        if name in GROUPED:
            expected = expected_group(name, s, vc, vsc)
            x["sample_impl"] = rel(z, expected.bfloat16())
            assert x["sample_impl"] < 0.01, (name, context, rank, layer, x["sample_impl"])
        elif name != "bf":
            wp = units(w * vsc, context if name.startswith("oracle") else 128, 127 if name == "i8" else 255)
            expected = (wp @ vc) / w.sum(-1, keepdim=True)
            x["sample_impl"] = rel(z, expected.bfloat16())
    print(
        json.dumps(
            {"context": context, "rank": rank, "layer": layer, "gate": gate.tolist(), "metrics": record}
        ),
        flush=True,
    )


if __name__ == "__main__":
    assert base._is_t150(torch.device("cuda"))
    suites = {
        "final": ("bf", "u8magicpermbias", "add", "halfbin"),
        "rolling": ("bf", "add", "rolling"),
        "layout": ("bf", "add", "packed", "k64"),
        "split": ("bf", "add", "split2", "split4"),
        "group": ("bf", "peak", "two", "one", "dual", "pow", "add", "u8magicpermbias"),
        "online": ("bf", "pow", "add", "u8magicpermbias"),
        "graph": ("bf", "i8", "u8"),
        "tiles": ("bf", "i8", "u8", "u8late", "u8256", "u8256late"),
        "oracle": ("bf", "peak", "oracle", "u8late", "u8magiclate"),
        "perm": (
            "bf",
            "peak",
            "oraclemagic",
            "oraclemagicperm",
            "u8magiclate",
            "u8magicperm",
            "u8magicpermlate",
        ),
        "verify": ("bf", "u8magicperm", "u8magicpermbias"),
    }
    mods = {name: compile_variant(name) for name in suites[sys.argv[1]]}
    for arg in sys.argv[2:]:
        run(*map(int, arg.split(",")), mods, 16)
