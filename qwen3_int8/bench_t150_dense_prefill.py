import json
from pathlib import Path

import torch
import triton
from ixformer.inference import functions as ixf

from qwen3_int8.bench_t150_moe import graph_run
from qwen3_int8.int8_gemm import _scaled_gemm, scaled_int8_gemm
from qwen3_int8.t150_prefill_attention import _matrix_load_resources
from quant_attention.benchmark import time_pair
from quant_attention.reference import relative_l2


def compare(n):
    m, k = 8192, 2048
    dtype = torch.bfloat16
    x = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    w = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((m, 1), device="cuda") * 0.004 + 0.001
    sw = torch.rand((n, 1), device="cuda") * 0.01 + 0.001
    points = torch.linspace(0, m - 1, 40, device="cpu").long().cuda()
    expected = ((x[points].cpu().int() @ w.cpu().int().T).float() * sa[points].cpu() * sw.cpu().T).to(dtype)

    def vendor():
        return ixf.w8a8(x, w, sa, sw, bias=None, out_dtype=dtype, format="TN")

    def shared():
        return scaled_int8_gemm(x, w, sa, sw, output_dtype=dtype)

    base, base_graph, _ = graph_run(shared, 23)
    native, vendor_graph, _ = graph_run(vendor, 23)
    old = time_pair(torch.cuda, vendor_graph.replay, base_graph.replay, 5, 23)
    result = {
        "baseline_us": old["low_bit"] * 1000,
        "vendor_us": old["fp16"] * 1000,
        "baseline_reference_l2": relative_l2(base[points].cpu(), expected),
        "vendor_reference_l2": relative_l2(native[points].cpu(), expected),
        "variants": {},
    }
    for bm, bn, bk, whole in ((128, 128, 128, False), (128, 128, 128, True),
                              (128, 128, 64, True), (64, 256, 64, True)):
        resources = {}
        tag = f"{bm}x{bn}x{bk}-whole{int(whole)}"

        def trial():
            out = torch.empty((m, n), device="cuda", dtype=dtype)
            kernel = _scaled_gemm[(triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, 1)](
                x, w, sa, sw, out, m, n, k, *x.stride(), *w.stride(), *out.stride(),
                bm, bn, bk, False, whole, num_stages=1,
            )
            if not resources:
                resources.update(_matrix_load_resources(kernel))
            return out

        try:
            y, graph, _ = graph_run(trial, 23)
        except Exception as exc:
            if not whole or (type(exc).__name__ not in ("CompilationError", "OutOfResources")
                             and str(exc) != "PassManager::run failed"):
                raise
            result["variants"][tag] = {"compiler_error": str(exc)}
            continue
        sample_error = relative_l2(y[points].cpu(), expected)
        complete_error = 0.0 if torch.equal(y, base) else relative_l2(y, base)
        values = {"sample_reference_l2": sample_error, "full_relative_l2_vs_baseline": complete_error,
                  "resources": resources}
        if sample_error < 0.01 and complete_error < 0.01:
            latency = time_pair(torch.cuda, base_graph.replay, graph.replay, 5, 23)
            values.update(current_us=latency["fp16"] * 1000, candidate_us=latency["low_bit"] * 1000)
        result["variants"][tag] = values
    return result


torch.cuda.set_device(0)
torch.set_num_threads(4)
torch.manual_seed(20261203)
report = {}
for n in (2048, 2560):
    report[str(n)] = compare(n)
    Path("/reports/dense_prefill.json").write_text(json.dumps(report, indent=2))
    print(n, {k: v for k,v in report[str(n)].items() if k != "variants"}, flush=True)
