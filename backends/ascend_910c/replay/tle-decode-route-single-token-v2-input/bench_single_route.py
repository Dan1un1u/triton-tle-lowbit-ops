"""Benchmark native and fixed top-8 one-token dispatch with independent CPU PyTorch."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import torch
from vllm_ascend.utils import enable_custom_op

import bench_gemm_profile as graph_bench
from bench_decode_down import trace
from bench_projection import capture, ratio, reference_quant, save
from prior_route import EXPERTS, SLOTS, WIDTH, stock_route
from decode_single_route import split_route


ROUNDS = 48


def fixtures():
    rng = torch.Generator().manual_seed(20261130)
    cases = [(torch.randn((1, WIDTH), generator=rng).bfloat16(),
              torch.randperm(EXPERTS, generator=rng, dtype=torch.int32)[:SLOTS].reshape(1, -1))
             for _ in range(29)]
    ids = torch.tensor([[127, 0, 2, 25, 10, 29, 1, 126]], dtype=torch.int32)
    extreme = torch.zeros((1, WIDTH), dtype=torch.bfloat16)
    ties = (torch.arange(WIDTH).float().remainder(254) - 126.5).view(1, -1).bfloat16()
    ties[0, 0], ties[0, 1] = -127, 127
    return cases + [(ties, ids), (extreme, ids.flip(-1)), (cases[0][0] * 1e-6, ids.roll(2, -1))]


def reference(x, ids):
    codes, scale = reference_quant(x)
    experts = ids.flatten().to(torch.int64)
    order = torch.argsort(experts).argsort().to(torch.int32)
    prefix = experts.bincount(minlength=EXPERTS).cumsum(0)
    return codes.repeat(SLOTS, 1), order, prefix, scale.repeat(SLOTS)


def check(output, expected):
    q, order, prefix, scale = [v.cpu() for v in output]
    y, idx, groups, scales = expected
    assert all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip((q, order, prefix, scale), expected))
    return dict(relative_l2=ratio(q.float() * scale[:, None], y.float() * scales[:, None]),
                scale_relative_l2=ratio(scale, scales), rows_exact=order.equal(idx),
                prefix_exact=prefix.equal(groups), zeros_match=(scale == 0).equal(scales == 0),
                codes_exact=int((q == y).sum()))


def run(output):
    torch.npu.set_device(0)
    assert enable_custom_op()
    host = fixtures()
    cases = [tuple(x.npu() for x in args) for args in host]
    refs = [reference(*case) for case in host]
    report = dict(completed=False, cases=len(cases), rounds=ROUNDS, checks={}, failures={}, profiles={})
    arms = {"stock": stock_route,
            "separate": lambda x, ids: split_route(x, ids, separate_launch=True),
            "parallel4": split_route,
            "parallel8": lambda x, ids: split_route(x, ids, 8)}
    graphs = {}
    stock_results = None
    for arm, fn in arms.items():
        try:
            g, outputs = capture(fn, cases)
            record = [check(result, expected) for result, expected in zip(outputs, refs)]
            if stock_results is None:
                stock_results = [tuple(v.cpu().clone() for v in row) for row in outputs]
            else:
                for row, result, expected in zip(record, outputs, stock_results):
                    comparison = check(result, expected)
                    row["stock_relative_l2"] = comparison["relative_l2"]
                    row["stock_exact_codes"] = comparison["codes_exact"]
            assert all(x["rows_exact"] and x["prefix_exact"] and x["zeros_match"]
                       and max(x["relative_l2"], x["scale_relative_l2"]) < 0.01 for x in record), record
            report["checks"][arm] = record
            graphs[arm] = g, outputs
            print("FLAGOS_ROUTE_CHECK", arm, max(x["relative_l2"] for x in record),
                  sum(x["codes_exact"] for x in record), flush=True)
        except Exception as exc:
            if arm == "stock":
                raise
            report["failures"][arm] = str(exc).splitlines()[-14:]
            print("FLAGOS_ROUTE_FAILURE", arm, report["failures"][arm], flush=True)
        save(output, report)
    graph_bench.CALLS_PER_GRAPH = len(cases)
    graph_bench.ROUNDS = ROUNDS
    samples = graph_bench.interleaved(graphs)
    report["samples_us"] = samples
    report["median_us"] = {mode: median(x) for mode, x in samples.items()}
    print("FLAGOS_ROUTE_TIMES", report["median_us"], flush=True)
    names = [name for name in graphs if name != "stock"]
    if names:
        best = min(names, key=report["median_us"].get)
        cases[0][0].copy_(cases[1][0])
        cases[0][1].copy_(cases[1][1])
        updated = {}
        for name in ("stock", best):
            graph, outputs = graphs[name]
            graph.replay()
            torch.npu.synchronize()
            updated[name] = check(outputs[0], refs[1])
            info = updated[name]
            assert info["rows_exact"] and info["prefix_exact"] and info["relative_l2"] < 0.01
        cases[0][0].copy_(host[0][0])
        cases[0][1].copy_(host[0][1])
        report["graph_updated"] = updated
        for name in dict.fromkeys(("stock", best, "separate")):
            if name not in graphs:
                continue
            graph, _ = graphs[name]
            for metric in ("PipeUtilization", "MemoryAccess"):
                label = f"{name}-{metric}"
                report["profiles"][label] = trace(output.parent / label, graph, metric, len(cases))
                save(output, report)
    report["completed"] = True
    save(output, report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.inference_mode():
        run(args.output)
