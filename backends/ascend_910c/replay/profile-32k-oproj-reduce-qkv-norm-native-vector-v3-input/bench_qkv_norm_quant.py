"""Check residual RMSNorm plus W8A8 QKV projection with the pinned Qwen shards."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch
import torch_npu

from bench_oproj_hccl_mode import profile
from bench_oproj_reduce_32k import INDEX_SHA, graph_bench


EPSILON = 1e-6
LAYERS = (1, 47)
HIDDEN = 2048
SEED = 20261201


def project_weights(checkpoint, layer, rank):
    raw = (checkpoint / "model.safetensors.index.json").read_bytes()
    assert sha256(raw).hexdigest() == INDEX_SHA
    mapping = json.loads(raw)["weight_map"]

    def load(suffix):
        name = f"model.layers.{layer}.{suffix}"
        with safe_open(checkpoint / mapping[name], framework="pt", device="cpu") as source:
            return source.get_tensor(name)

    assert json.loads((checkpoint / "config.json").read_bytes()).get("rms_norm_eps") == EPSILON
    shards, scales = [], []
    for projection, size in (("q", 2048), ("k", 256), ("v", 256)):
        start = rank * size
        name = f"self_attn.{projection}_proj"
        w = load(name + ".weight")
        s = load(name + ".weight_scale").flatten()
        assert w.shape == (size * 2, HIDDEN) and w.dtype == torch.int8 and s.shape == (size * 2,)
        shards.append(w[start:start + size])
        scales.append(s[start:start + size].bfloat16())
    gamma = load("input_layernorm.weight").bfloat16()
    assert gamma.shape == (HIDDEN,)
    return torch.cat(shards), torch.cat(scales), gamma


def reference(x, residual, gamma, weight, weight_scale):
    total = x.float() + residual.float()
    normalized = (total * torch.rsqrt(total.square().mean(-1, keepdim=True) + EPSILON)
                  * gamma.float()).bfloat16().float()
    scale = normalized.abs().amax(-1) / 127
    quantized = (normalized / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    accum = quantized.int() @ weight.T.contiguous().int()
    output = (accum.float() * scale[:, None] * weight_scale.float()).bfloat16()
    return quantized.float() * scale[:, None], total.bfloat16(), output


def error(value, baseline):
    value, baseline = value.float(), baseline.float()
    assert value.shape == baseline.shape and torch.isfinite(value).all().item()
    return ((value - baseline).norm() / baseline.norm().clamp_min(1e-12)).item()


def trial(rows, layer, rank, host_weight, weight, host_scale, host_gamma, directory):
    rng = torch.Generator().manual_seed(SEED + layer * 13 + rank)
    host_x = torch.randn((rows, HIDDEN), generator=rng).bfloat16()
    host_residual = (2 * torch.randn((rows, HIDDEN), generator=rng)).bfloat16()
    indices = torch.unique(torch.tensor([0, rows // 3, rows * 2 // 3, rows - 1]))
    expected = reference(host_x[indices], host_residual[indices], host_gamma, host_weight, host_scale)
    x, residual, gamma = host_x.npu(), host_residual.npu(), host_gamma.npu()
    weight_scale = host_scale.npu()
    sample = indices.npu()

    def separate():
        y, _, updated = torch_npu.npu_add_rms_norm(x, residual, gamma, EPSILON)
        q, scale = torch_npu.npu_dynamic_quant(y)
        return q, scale, updated

    def fused():
        q, _, updated, scale, _ = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
            x, residual, gamma, epsilon=EPSILON, output_mask=[True, False]
        )
        return q, scale, updated

    def matmul(q, scale):
        return torch_npu.npu_quant_matmul(q, weight, weight_scale, pertoken_scale=scale,
                                         output_dtype=torch.bfloat16)

    measurements, graphs = {}, {}
    graph_bench.CALLS_PER_GRAPH = 64 if rows == 1 else 4
    graph_bench.ROUNDS = 40
    for name, quantize in (("separate", separate), ("fused", fused)):
        try:
            q, scale, updated = quantize()
            assert q.dtype == torch.int8 and q.shape == x.shape
            assert scale.shape == (rows,) and scale.dtype == torch.float32
            q_cpu = q.index_select(0, sample).cpu()
            scale_cpu = scale.index_select(0, sample).cpu()
            reconstructed = q_cpu.float() * scale_cpu[:, None]
            projection = matmul(q, scale).index_select(0, sample).cpu()
            proof = {
                "activation_l2": error(reconstructed, expected[0]),
                "residual_bitwise": updated.index_select(0, sample).cpu().equal(expected[1]),
                "qkv_l2": error(projection, expected[2]),
            }
            proof["passes"] = proof["residual_bitwise"] and max(proof["activation_l2"], proof["qkv_l2"]) < 0.01
            measurements[name] = proof
            if name == "separate":
                assert proof["passes"], (rows, layer, rank, proof)
            def boundary():
                codes, scales, _ = quantize()
                return matmul(codes, scales)
            graphs[name] = graph_bench.capture(boundary)
        except (AssertionError, RuntimeError, ValueError, TypeError) as exc:
            if name == "separate":
                raise
            measurements[name] = {"passes": False, "exception": str(exc)[-2400:]}
    if "fused" in graphs:
        samples = graph_bench.interleaved(graphs)
        for name, times in samples.items():
            measurements[name].update(median_us=median(times), samples_us=times)
        if rows == 1 and rank == 0:
            for name, (graph, _) in graphs.items():
                entry = directory / f"layer{layer}-{name}"
                measurements[name]["profile"] = profile(graph, entry)
    print("FLAGOS_QKV_NORM_QUANT", rank, rows, layer,
          {name: {k:v for k,v in value.items() if k not in ("profile", "samples_us")}
           for name, value in measurements.items()}, flush=True)
    return measurements


@torch.inference_mode()
def main(output, checkpoint):
    torch.set_num_threads(1)
    assert torch.npu.device_count() == 2
    cases = {}
    for rank, layer in enumerate(LAYERS):
        torch.npu.set_device(rank)
        host_weight, host_scale, gamma = project_weights(checkpoint, layer, rank)
        torch.npu.config.allow_internal_format = True
        weight = torch_npu.npu_format_cast(host_weight.T.contiguous().npu(), 29)
        torch.npu.config.allow_internal_format = False
        assert torch_npu.get_npu_format(weight) == 29
        cases[str(rank)] = {str(rows): trial(rows, layer, rank, host_weight, weight, host_scale, gamma,
                                            output.parent)
                            for rows in (1, 16384)}
    report = dict(completed=True, physical_devices=[2, 3], layers=LAYERS, rng_seed=SEED,
                  input_scope="seeded BF16 hidden/residual, real sharded INT8 QKV weights and BF16 gamma",
                  checkpoint_index_sha256=INDEX_SHA, cases=cases)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    opts = parser.parse_args()
    main(opts.output, opts.checkpoint)
