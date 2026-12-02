"""Compare the indexed TLE gate/up with the in-use graph over the complete decode MoE."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
import torch_npu
from triton.compiler.errors import MLIRCompilationError

import bench_gemm_profile as graph_bench
from bench_decode_down import error, load_layer, reference, trace
from bench_decode_gate_up import check, fixture, read_gate_up, write
from bench_decode_gmm_groups_32k import Case as Gate
from decode_down import project, tail
from decode_gate_up import active_rows, epilogue, EXPERTS, GATE_UP, INPUT, ROWS
from gate_native_cube_runner import NativeCube
from tle_indexed_decode_gate import dot, native_nz_c0, pack


LAYERS = (0, 12, 24, 47)
ROUTES = 4
ROUNDS = 32
CHECKPOINT = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"
TILE = {"tile128_128": (128, 128, False), "tile256_256": (256, 256, False),
        "tile256_512": (256, 512, False), "tile256_256_buf": (256, 256, True)}


@dataclass
class Block:
    gate: Gate
    packed: dict
    expert_ids: torch.Tensor
    down_weight: torch.Tensor
    down_scales: torch.Tensor
    order: torch.Tensor
    probability: torch.Tensor
    expected: torch.Tensor
    storage_c0: int
    native_weight: torch.Tensor
    cube: NativeCube

    def raw(self, method):
        if method == "cann":
            return self.gate.dot("prefix")
        if method.startswith("cube_"):
            return self.cube(method.removeprefix("cube_"), self.gate.x, self.native_weight, self.expert_ids)
        if method.startswith("nz_"):
            _, bn, bk = method.split("_")
            return dot(self.gate.x, self.native_weight, self.expert_ids, int(bn), int(bk), False, self.storage_c0)
        tile = method.removesuffix("_inline")
        indices = self.expert_ids
        if method.endswith("_inline"):
            indices = active_rows(self.gate.prefix)[:, 0].int().contiguous()
        return dot(self.gate.x, self.packed[tile], indices, *TILE[tile])

    def run(self, method, full):
        gate = self.gate
        codes, scales = epilogue(self.raw(method), gate.prefix, gate.scale, gate.channel)
        if not full:
            return codes, scales
        raw = project(codes, self.down_weight, gate.prefix, scales, self.down_scales, raw=True)
        return tail(raw, gate.prefix, self.order, scales, self.down_scales, self.probability,
                    raw=True, expert_ids=self.expert_ids, tile=256)


def build(checkpoint, weight_map):
    rng = torch.Generator().manual_seed(20261130)
    work = []
    c0 = native_nz_c0()
    cube = NativeCube(Path('/result'))
    print("FLAGOS_NATIVE_NZ_C0", c0, flush=True)
    for layer in LAYERS:
        weight, channel = read_gate_up(checkpoint, 0, layer)
        wd, sd = load_layer(checkpoint, weight_map, layer)
        packed = {"tile256_512": pack(weight, 256, 512).npu()}
        torch.npu.config.allow_internal_format = True
        wc = torch_npu.npu_format_cast(weight.npu(), 29)
        down = torch_npu.npu_format_cast(wd.npu(), 29)
        torch.npu.config.allow_internal_format = False
        channel, down_scale = channel.npu(), sd.npu()
        choices = torch.randperm(EXPERTS, generator=rng)[:ROUTES * ROWS].reshape(ROUTES, ROWS)
        for ids in choices:
            ids = ids.sort().values
            (x, scale, prefix), gate_reference = fixture(rng, ids, weight, channel.cpu())
            order = torch.arange(ROWS, dtype=torch.int32)
            prob = torch.rand((1, ROWS), generator=rng)
            prob = (prob / prob.sum()).bfloat16()
            _, expected = reference(gate_reference[1], order, gate_reference[2], prob, wd, sd, ids)
            gate = Gate(wc, channel, x.npu(), scale.npu(), prefix.npu(), None, gate_reference)
            indices = ids.int().npu()
            assert torch.equal(active_rows(gate.prefix)[:, 0].cpu().int(), ids.int())
            work.append(Block(gate, packed, indices, down, down_scale, order.npu(), prob.npu(), expected, c0, wc, cube))
        print("FLAGOS_INDEXED_TLE_LAYER", layer, flush=True)
    return work


def capture(cases, method, full):
    cases[0].run(method, full)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = [case.run(method, full) for case in cases]
    graph.replay()
    torch.npu.synchronize()
    return graph, out


@torch.inference_mode()
def run(output, checkpoint):
    import json

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    manifest = (checkpoint / "model.safetensors.index.json").read_bytes()
    assert sha256(manifest).hexdigest() == CHECKPOINT
    cases = build(checkpoint, json.loads(manifest)["weight_map"])
    graph_bench.CALLS_PER_GRAPH = len(cases)
    graph_bench.ROUNDS = ROUNDS
    doc = dict(completed=False, layer_ids=LAYERS, cases=len(cases), rounds=ROUNDS,
               checkpoint_index_sha256=CHECKPOINT, rank=0, shape=[ROWS, INPUT, GATE_UP],
               inputs="original W8A8 weights, seeded single-token activations and distinct expert IDs",
               native_nz_c0=cases[0].storage_c0, correct={}, failures={}, metrics={}, profiles={})
    selected = {}
    for method in ("cann", "tile256_512", "cube_kn", "cube_pipe"):
        try:
            for case in cases:
                accum = case.raw(method).cpu()
                assert accum.equal(case.gate.expected[0]), (method, "int32 accumulation", (accum != case.gate.expected[0]).sum().item())
            gate, codes = capture(cases, method, False)
            full, values = capture(cases, method, True)
            gate_l2 = max(check(method, value, case.gate.expected, case.gate.expected[1:])["relative_l2"]
                          for case, value in zip(cases, codes, strict=True))
            full_l2 = max(error(value, case.expected)["relative_l2"] for case, value in zip(cases, values, strict=True))
            assert max(gate_l2, full_l2) < 0.01
            doc["correct"][method] = dict(gate_l2=gate_l2, full_l2=full_l2, raw_int32_equal=True)
            selected[method] = gate, full
        except (AssertionError, RuntimeError, ValueError, TypeError, MLIRCompilationError) as exc:
            if method == "cann":
                raise
            doc["failures"][method] = str(exc)[-3800:]
        print("FLAGOS_INDEXED_TLE_CHECK", method, doc["correct"].get(method, doc["failures"].get(method)), flush=True)
        write(output, doc)
    for i, label in enumerate(("gate", "full")):
        graphs = {method: (graph[i], None) for method, graph in selected.items()}
        times = graph_bench.interleaved(graphs)
        doc["metrics"][label] = {method: dict(median_us=median(samples), samples_us=samples) for method, samples in times.items()}
        print("FLAGOS_INDEXED_TLE_TIMING", label, {m: round(median(t), 3) for m,t in times.items()}, flush=True)
    candidates = [name for name in selected if name.startswith("cube_")]
    picked = min(candidates, key=lambda m: doc["metrics"]["full"][m]["median_us"], default="cann")
    for method in dict.fromkeys(("cann", picked)):
        doc["profiles"][method] = trace(output.parent / method, selected[method][1], "PipeUtilization", len(cases))
        write(output, doc)
    doc["completed"] = True
    write(output, doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.checkpoint)

