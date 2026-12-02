"""Locate residual and cast boundaries, then time verified graph replays per device."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import torch.multiprocessing as mp
import torch_npu

from vllm_ascend.utils import enable_custom_op
from qkv_rmsnorm_quant_block_stride import rmsnorm_quant
from qkv_native_vector_runtime import prepare as vector
from bench_qkv_norm_quant import EPSILON, HIDDEN, LAYERS, SEED, error, project_weights
from bench_oproj_hccl_mode import profile
from bench_oproj_reduce_32k import INDEX_SHA, graph_bench


def quantize(value):
    scale = value.abs().amax(-1) / 127
    code = (value / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return code, scale


def project_cpu(code, scale, weight, column_scale):
    accum = code.int() @ weight.T.contiguous().int()
    return (accum.float() * scale[:, None] * column_scale.float()).bfloat16()


def compare_quant(code, scale, value):
    expected_code, expected_scale = quantize(value)
    return dict(codes_differ=int(code.ne(expected_code).sum().item()),
                scale_l2=error(scale, expected_scale),
                reconstructed_l2=error(code.float() * scale[:, None],
                                       expected_code.float() * expected_scale[:, None]))


def test(rows, layer, rank, weight_cpu, scale_cpu, gamma_cpu, weight, output):
    rng = torch.Generator().manual_seed(SEED + layer * 13 + rank)
    x_cpu = torch.randn((rows, HIDDEN), generator=rng).bfloat16()
    r_cpu = (2 * torch.randn((rows, HIDDEN), generator=rng)).bfloat16()
    rows_cpu = torch.unique(torch.tensor([0, rows // 3, rows * 2 // 3, rows - 1]))
    x, residual, gamma, column_scale = x_cpu.npu(), r_cpu.npu(), gamma_cpu.npu(), scale_cpu.npu()
    rows_npu = rows_cpu.npu()
    x_sum = x_cpu[rows_cpu].float() + r_cpu[rows_cpu].float()
    residue = x_sum.bfloat16()

    def formulas(x_sum):
        rsqrt = torch.rsqrt(x_sum.square().mean(-1, keepdim=True) + EPSILON)
        unit = x_sum * rsqrt
        return unit * gamma_cpu.float(), unit.bfloat16().float() * gamma_cpu.float()

    out_f32, gamma_rounded = formulas(x_sum)
    sum_rounded, sum_and_gamma_rounded = formulas(residue.float())
    bf16 = {"f32_add": out_f32.bfloat16().float(),
            "bf16_add": sum_rounded.bfloat16().float(),
            "bf16_unit": gamma_rounded.bfloat16().float(),
            "bf16_add_and_unit": sum_and_gamma_rounded.bfloat16().float()}

    def separate():
        normalized, _, r = torch.ops._C_ascend.npu_add_rms_norm_bias(x, residual, gamma, None, EPSILON)
        q, scale = torch_npu.npu_dynamic_quant(normalized)
        return q, scale, r

    def fused():
        q, _, r, scale, _ = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
            x, residual, gamma, epsilon=EPSILON, output_mask=[True, False])
        return q, scale, r

    def project(q, scale):
        return torch_npu.npu_quant_matmul(q, weight, column_scale, pertoken_scale=scale,
                                         output_dtype=torch.bfloat16)

    normalized = torch.ops._C_ascend.npu_add_rms_norm_bias(x, residual, gamma, None, EPSILON)[0].index_select(0, rows_npu).cpu().float()
    checks = {"separate_rmsnorm_l2": {key: error(normalized, target) for key, target in bf16.items()},
              "separate_rmsnorm_differing_elements":
                  {key: int(normalized.ne(target).sum().item()) for key, target in bf16.items()}}
    quant_inputs = dict(bf16, observed_normalized=normalized, f32_without_rounding=out_f32,
                        f32_after_bf16_add=sum_rounded)
    graph_bench.CALLS_PER_GRAPH = 64 if rows == 1 else 4
    graph_bench.ROUNDS = 32
    graphs = {}
    contract = "bf16_add_and_unit" if rows == 1 else "bf16_unit"
    assert error(normalized, bf16[contract]) < 0.01
    tiles = (32,)
    for name, prep in [
        ("separate", separate),
        ("cann_fused", fused),
        ("native4", partial(vector, x, residual, gamma)),
        *[(f"tle{tile}", partial(rmsnorm_quant, x, residual, gamma, tile)) for tile in tiles],
    ]:
        try:
            q, scale, r = prep()
            assert q.dtype == torch.int8 and q.shape == x.shape
            assert scale.shape == (rows,) and scale.dtype == torch.float32
            assert r.index_select(0, rows_npu).cpu().equal(residue)
            direct = project(q, scale).index_select(0, rows_npu).cpu()
            code = q.index_select(0, rows_npu).cpu()
            scales = scale.index_select(0, rows_npu).cpu()
            data = {"quant_formula": {key: compare_quant(code, scales, value) for key, value in quant_inputs.items()},
                    "gemm_from_same_codes_l2": error(direct, project_cpu(code, scales, weight_cpu, scale_cpu)),
                    "independent_projected_l2": {},
                    "residual_exact": True}
            for key, value in quant_inputs.items():
                independent_code, independent_scale = quantize(value)
                expected = project_cpu(independent_code, independent_scale, weight_cpu, scale_cpu)
                data["independent_projected_l2"][key] = error(direct, expected)
            assert data["gemm_from_same_codes_l2"] < 0.01, (rank, layer, rows, name, data)
            data["same_contract_l2"] = data["independent_projected_l2"][contract]
            data["same_contract_q_l2"] = data["quant_formula"][contract]["reconstructed_l2"]
            data["passes_same_contract"] = max(data["same_contract_l2"], data["same_contract_q_l2"]) < 0.01
            if name != "cann_fused":
                assert data["passes_same_contract"], data
            checks[name] = data

            def boundary():
                code, row_scale, _ = prep()
                return project(code, row_scale)

            graph, y = graph_bench.capture(boundary)
            graph.replay()
            torch.npu.synchronize()
            assert y.index_select(0, rows_npu).cpu().equal(direct), (rank, layer, rows, name)
            x[0].neg_()
            graph.replay()
            torch.npu.synchronize()
            changed = y[0].cpu()
            assert not changed.equal(direct[0]) and changed.equal(boundary()[0].cpu())
            x[0].neg_()
            graphs[name] = graph, y

        except Exception as exc:
            if name == "separate":
                raise
            checks[name] = dict(rejected=str(exc)[-1000:], failure_type=type(exc).__name__)
            print("FLAGOS_TLE_RMS_QKV_REJECTED", rank, rows, name, checks[name], flush=True)
    samples = graph_bench.interleaved(graphs)
    medians = {name: median(series) for name, series in samples.items()}
    print("FLAGOS_QKV_NORM_DIAGNOSTIC", rank, rows, layer, checks, medians, flush=True)
    profiles = {}
    if rows == 32768:
        for name, (graph, _) in graphs.items():
            profiles[name] = profile(graph, output / f"rank{rank}-layer{layer}-{name}")
    return dict(checks=checks, median_us=medians, samples_us=samples, profiles=profiles)


@torch.inference_mode()
def worker(rank, checkpoint, result):
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    assert torch.npu.device_count() == 2 and torch.npu.current_device() == rank
    assert enable_custom_op()
    layer = LAYERS[rank]
    w, s, gamma = project_weights(checkpoint, layer, rank)
    torch.npu.config.allow_internal_format = True
    packed = torch_npu.npu_format_cast(w.T.contiguous().npu(), 29)
    torch.npu.config.allow_internal_format = False
    assert torch_npu.get_npu_format(packed) == 29
    cases = {}
    for rows in (32768,):
        cases[str(rows)] = test(rows, layer, rank, w, s, gamma, packed, result)
    (result / f"rank{rank}.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")


def main(destination, checkpoint):
    mp.spawn(worker, args=(checkpoint, destination.parent), nprocs=2, join=True)
    cases = {str(rank): json.loads((destination.parent / f"rank{rank}.json").read_bytes()) for rank in range(2)}
    out = dict(completed=True, physical_devices=[2, 3], layers=LAYERS, rng_seed=SEED, checks_include_input_mutation=True,
               checkpoint_index_sha256=INDEX_SHA, input_scope="seeded BF16 hidden/residual and checkpoint QKV shards and RMSNorm weight", cases=cases)
    destination.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.checkpoint)
