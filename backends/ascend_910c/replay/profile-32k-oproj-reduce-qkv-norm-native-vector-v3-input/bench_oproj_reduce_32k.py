"""Test the W8A8 Qwen3 O projection with its TP2 reduction, on the same two ranks."""
import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from safetensors import safe_open

import bench_gemm_profile as graph_bench


K = N = 2048
INDEX_SHA = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"


def weights(checkpoint):
    index_file = checkpoint / "model.safetensors.index.json"
    raw = index_file.read_bytes()
    assert sha256(raw).hexdigest() == INDEX_SHA
    mapping = json.loads(raw)["weight_map"]

    def get(suffix):
        name = "model.layers.0.self_attn.o_proj." + suffix
        with safe_open(checkpoint / mapping[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name)

    weight, scale = get("weight"), get("weight_scale").reshape(-1).bfloat16()
    assert weight.shape == (N, 2 * K) and weight.dtype == torch.int8 and scale.shape == (N,)
    return weight, scale


def source(m, rank):
    generator = torch.Generator().manual_seed(20261130 + rank)
    return torch.randn((m, K), generator=generator).bfloat16().contiguous()


def reference(m, rows, w, sw):
    partial = []
    for rank in (0, 1):
        x = source(m, rank).index_select(0, rows).float()
        scale = x.abs().amax(dim=1) / 127.0
        codes = (x / scale[:, None]).round().clamp(-127, 127).int()
        accum = codes @ w[:, rank * K:(rank + 1) * K].T.contiguous().int()
        partial.append((accum.float() * scale[:, None] * sw.float()).bfloat16())
    return (partial[0].float() + partial[1].float()).bfloat16()


def test_shape(rank, m, weight, scale, hcomm, packed):
    rows = torch.unique(torch.tensor([0, m // 3, (2 * m) // 3, m - 1])).to(torch.long)
    expected = reference(m, rows, weight, scale)
    x = source(m, rank).npu()
    ws = scale.npu()
    sample_rows = rows.npu()

    def baseline():
        q, s = torch_npu.npu_dynamic_quant(x)
        out = torch_npu.npu_quant_matmul(q, packed, ws, pertoken_scale=s, output_dtype=torch.bfloat16)
        dist.all_reduce(out)
        return out

    def fused():
        q, s = torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_mm_all_reduce_base(
            q, packed, hcomm, reduce_op="sum", dequant_scale=ws, pertoken_scale=s
        )

    records, graphs = {}, {}
    graph_bench.CALLS_PER_GRAPH = 32 if m == 1 else 4
    graph_bench.ROUNDS = 24
    for arm, fn in (("separate", baseline), ("fused", fused)):
        dist.barrier()
        try:
            graph, out = graph_bench.capture(fn)
            graph.replay()
            torch.npu.synchronize()
            y = out.index_select(0, sample_rows).cpu().float()
            want = expected.float()
            l2 = ((y - want).norm() / want.norm()).item()
            assert y.shape == want.shape and torch.isfinite(y).all().item() and l2 < 0.01, (m, arm, l2)
            graphs[arm] = graph, out
            records[arm] = dict(relative_l2=l2, exact_outputs=int(y.eq(want).sum()), sample_count=want.numel())
        except (AssertionError, RuntimeError, TypeError, ValueError) as exc:
            if arm == "separate":
                raise
            records[arm] = dict(failure=str(exc)[-3800:])
        print("FLAGOS_OPROJ_COLLECTIVE_CHECK", rank, m, arm, records[arm], flush=True)
    assert graphs
    supported = torch.tensor([int("fused" in graphs)], device="npu")
    dist.all_reduce(supported, op=dist.ReduceOp.MIN)
    if not supported.item():
        graphs.pop("fused", None)
    dist.barrier()
    for arm, times in graph_bench.interleaved(graphs).items():
        records[arm].update(samples_us=times, median_us=median(times))
    print("FLAGOS_OPROJ_COLLECTIVE_TIMES", rank, m,
          {arm: case.get("median_us") for arm, case in records.items()}, flush=True)
    return records


def worker(rank, output, checkpoint):
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    assert torch.npu.device_count() == 2
    dist.init_process_group("hccl", init_method="tcp://127.0.0.1:29608", rank=rank, world_size=2,
                            timeout=timedelta(seconds=100))
    w, ws = weights(checkpoint)
    torch.npu.config.allow_internal_format = True
    shard = w[:, rank * K:(rank + 1) * K].T.contiguous().npu()
    packed = torch_npu.npu_format_cast(shard, 29)
    assert torch_npu.get_npu_format(packed) == 29
    torch.npu.config.allow_internal_format = False
    hcomm = dist.group.WORLD._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    result = dict(rank=rank, layout="NZ", checkpoint_index_sha256=INDEX_SHA, cases={})
    for m in (1, 8192):
        result["cases"][str(m)] = test_shape(rank, m, w, ws, hcomm, packed)
    (output / f"rank{rank}.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    dist.destroy_process_group()


def main(output, checkpoint):
    mp.spawn(worker, args=(output.parent, checkpoint), nprocs=2, join=True)
    parts = [json.loads((output.parent / f"rank{i}.json").read_bytes()) for i in (0, 1)]
    assert [part["rank"] for part in parts] == [0, 1]
    report = dict(completed=True, boundary="BF16 inputs to BF16 TP2 output, with token quantization and reduction",
                  physical_devices=[2, 3], workers=parts)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    opts = parser.parse_args()
    main(opts.output, opts.checkpoint)
