"""Replay the pinned C8 routes with serial and overlapping Cube/Vector bands."""

from bisect import bisect_right
import csv
from decimal import Decimal
import os
from contextlib import contextmanager
import ctypes as c
from hashlib import file_digest
from itertools import permutations
import json
from math import ceil, log2
from pathlib import Path
from statistics import median

import torch
import torch_npu
from bench_decode_gate_up import read_gate_up
from bench_swiglu_fp16_quant import grouped_fp16
from swiglu_quant_native_runtime import NativeSwiGLU
from triton.backends.ascend.driver import NPUUtils

MODEL = Path("/model")
CAPTURE = Path("/capture")
RESULT = Path("/result")
ROWS = 262144
WIDTH = 384
INPUT_WIDTH = 2048
REPEATS = 24
C8_SHA256 = "e98bd923f8f5b3d35f8430e81ca64884242ba904e2134a1343ae33cd7359d6bf"
INDEX_SHA256 = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"


class CubeArguments(c.Structure):
    _fields_ = [(name, c.c_void_p) for name in ("x", "weight", "scale", "groups", "output")]


class TailArguments(c.Structure):
    _fields_ = [
        ("x", c.c_void_p), ("row_scale", c.c_void_p), ("codes", c.c_void_p),
        ("output_scale", c.c_void_p), ("rows", c.c_int32), ("inverse_gain", c.c_float),
    ]


class NativeKernel:
    def __init__(self, name, binary, kind, blocks):
        self.blocks = blocks
        self.binary = binary.read_bytes()
        self.runtime = c.CDLL("libruntime.so")
        pointer = c.c_void_p
        self.runtime.rtKernelLaunch.argtypes = [pointer, c.c_uint32, pointer, c.c_uint32, pointer, pointer]
        self.runtime.rtKernelLaunch.restype = c.c_int
        self.module, self.function, *_ = NPUUtils().load_binary(
            name, self.binary, 0, torch.npu.current_device(), kind
        )
        assert self.module and self.function

    def __call__(self, args):
        stream = torch.npu.current_stream().npu_stream
        rc = self.runtime.rtKernelLaunch(self.function, self.blocks, c.byref(args), c.sizeof(args), None, stream)
        assert rc == 0, rc


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write_report(value):
    temp = RESULT / "report.tmp"
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(RESULT / "report.json")


@contextmanager
def allow_internal_format():
    torch.npu.config.allow_internal_format = True
    try:
        yield
    finally:
        torch.npu.config.allow_internal_format = False


def capture(call):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = call()
    torch.npu.synchronize()
    return graph, output


def all_outputs_l2(hidden, outputs):
    errors = {arm: 0.0 for arm in outputs}
    invalid_codes = {arm: 0 for arm in outputs}
    invalid_scales = {arm: 0 for arm in outputs}
    norm = 0.0
    for start in range(0, ROWS, 8192):
        stop = min(start + 8192, ROWS)
        gate, up = hidden[start:stop].cpu().float().chunk(2, dim=-1)
        activation = (torch.nn.functional.silu(gate) * up).half().float()
        ref_scale = activation.abs().amax(dim=1) / 127.0
        denominator = torch.where(ref_scale > 0, ref_scale, 1.0)
        ref_codes = (activation / denominator[:, None]).round().clamp(-127, 127).to(torch.int8)
        reference = (ref_codes.float() * ref_scale[:, None]).double()
        norm += reference.square().sum().item()
        for arm, (codes, scales) in outputs.items():
            actual_codes = codes[start:stop].cpu()
            actual_scale = scales[start:stop].cpu()
            invalid_codes[arm] += int((actual_codes < -127).sum())
            invalid_scales[arm] += int((~torch.isfinite(actual_scale) | (actual_scale < 0)).sum())
            restored = (actual_codes.float() * actual_scale[:, None]).double()
            errors[arm] += (restored - reference).square().sum().item()
    assert norm > 0
    return {
        arm: dict(
            relative_l2=(errors[arm] / norm) ** 0.5,
            invalid_codes=invalid_codes[arm],
            invalid_scales=invalid_scales[arm],
            elements=ROWS * WIDTH,
        )
        for arm in outputs
    }


def time_graphs(graphs):
    orders = list(permutations(graphs))
    samples = []
    for _, (graph, _) in graphs.items():
        for _ in range(3):
            graph.replay()
    torch.npu.synchronize()
    for rep in range(REPEATS):
        order = orders[rep % len(orders)]
        pair = {"order": order}
        for arm in order:
            before = torch.npu.Event(enable_timing=True)
            after = torch.npu.Event(enable_timing=True)
            before.record()
            graphs[arm][0].replay()
            after.record()
            after.synchronize()
            pair[arm] = before.elapsed_time(after) * 1000.0
        samples.append(pair)
    return samples


def torch_gate_projection(sample, weights, channel_scale, inverse_gain):
    """Compute the same INT32 dot products with exact CPU FP32 half-K sums."""
    int32_hidden = torch.empty((ROWS, 2 * WIDTH), dtype=torch.float16)
    keep_half = os.environ.get("FLAGOS_KEEP_PREACT_HALF", "1") == "1"
    fixpipe_hidden = torch.empty((ROWS, 2 * WIDTH), dtype=torch.float16 if keep_half else torch.float32)
    begin = 0
    for expert, stop in enumerate(sample["ends"].tolist()):
        if stop > begin:
            activation = sample["x"][begin:stop].float()
            weight = weights[expert].float()
            # Every 1024-term sum of signed INT8 products is an integer within 2**24.
            # Cast each exact subtotal to INT32 before joining the two K halves.
            half_k = INPUT_WIDTH // 2
            integer = (activation[:, :half_k] @ weight[:half_k]).int()
            integer += (activation[:, half_k:] @ weight[half_k:]).int()
            token_scale = sample["token_scale"][begin:stop, None]
            scaled = integer.float() * channel_scale[expert]
            int32_hidden[begin:stop] = (scaled * token_scale).half()
            fixpipe_scaled = (integer.float() * (channel_scale[expert] / inverse_gain)).half().float()
            fixpipe_hidden[begin:stop] = fixpipe_scaled * (token_scale * inverse_gain)
        begin = stop
    assert begin == ROWS
    return {"int32": int32_hidden, "fp16": fixpipe_hidden}



def check_fp16_transfer(sample, weights, channels, inverse_gain, delivered):
    ends = sample["ends"].tolist()
    rows = set(range(0, ROWS, ROWS // 16)) | {ROWS - 1}
    for end in ends[::8]:
        rows.update(row for row in (end - 1, end, end + 1) if 0 <= row < ROWS)
    indices = sorted(rows)
    assert len(indices) > 40
    expected = []
    for row in indices:
        expert = bisect_right(ends, row)
        dot = sample["x"][row:row + 1].int() @ weights[expert].int()
        expected.append((dot.float() * (channels[expert] / inverse_gain)).half())
    ref = torch.cat(expected).float()
    actual = delivered.index_select(0, torch.tensor(indices, dtype=torch.int64).npu()).cpu().float()
    assert torch.isfinite(actual).all(), "Cube emitted invalid or untouched FP16 values"
    error = float((actual - ref).norm() / ref.norm())
    if error >= .01:
        position = (actual - ref).abs().flatten().argmax().item()
        row, column = divmod(position, 2 * WIDTH)
        print("TRUE_FIXPIPE_TRANSFER_MISMATCH", indices[row], column,
              actual[row, column].item(), ref[row, column].item(), error, flush=True)
        raise RuntimeError("FP16 transfer is outside its PyTorch reference tolerance")
    return dict(
        rows=len(indices), relative_l2=error,
        actual_abs_max=float(actual.abs().amax()), reference_abs_max=float(ref.abs().amax()),
    )




CUBE_BAND = "flagos_c8_fixpipe_band"
VECTOR_BAND = "flagos_swiglu_band_32"
FULL_CUBE = "flagos_c8_fast_fixpipe"
FULL_VECTOR = "flagos_swiglu_scaled_32"
GROUPS = 128
SPECS = {"c8": (1, False), "serial": (1, False), "serial4": (4, False),
         "pipe2": (2, True), "pipe4": (4, True), "pipe8": (8, True)}
PROFILE_RUNS = 3


class CubeBandArguments(c.Structure):
    _fields_ = CubeArguments._fields_ + [("first_expert", c.c_uint32), ("last_expert", c.c_uint32)]


class VectorBandArguments(c.Structure):
    _fields_ = TailArguments._fields_ + [("groups", c.c_void_p), ("first_expert", c.c_uint32),
                                       ("last_expert", c.c_uint32)]


def time_rounds(graphs):
    arms = list(graphs)
    samples = []
    for graph, *_ in graphs.values():
        for _ in range(3):
            graph.replay()
    torch.npu.synchronize()
    clocks = {arm: (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
              for arm in arms}
    for n in range(REPEATS):
        shift = (n // 2) % len(arms)
        order = arms[shift:] + arms[:shift]
        if n % 2:
            order = order[::-1]
        row = dict(order=order)
        for arm in order:
            first, last = clocks[arm]
            first.record()
            graphs[arm][0].replay()
            last.record()
            last.synchronize()
            row[arm] = float(first.elapsed_time(last) * 1000.0)
        samples.append(row)
    return samples


def read_timeline(events, count, parallel):
    def to_interval(row):
        start = Decimal(row["Start Time(us)"].strip())
        end = start + Decimal(row["Duration(us)"])
        return start, end

    cube_rows = [r for r in events if r["Accelerator Core"] in ("AI_CORE", "MIX_AIC")]
    vector_rows = [r for r in events if r["Accelerator Core"] == "AI_VECTOR_CORE"]
    assert len(cube_rows) == len(vector_rows) == count, [(r["Name"], r["Accelerator Core"]) for r in events]
    cube = [to_interval(r) for r in cube_rows]
    vector = [to_interval(r) for r in vector_rows]
    assert all(v[0] >= c_[1] - Decimal(".1") for c_, v in zip(cube, vector, strict=True)), (cube, vector)
    overlap = sum(max(0, min(c_[1], v[1]) - max(c_[0], v[0])) for c_ in cube for v in vector)
    first = cube[0][0]
    cross_stream = cube_rows[0]["Stream ID"] != vector_rows[0]["Stream ID"]
    if not parallel:
        assert overlap <= Decimal(".1"), overlap
    return dict(
        overlap_us=float(overlap), wall_us=float(vector[-1][1] - first),
        cube_busy_us=float(sum(b - a for a, b in cube)),
        vector_busy_us=float(sum(b - a for a, b in vector)),
        cross_stream=cross_stream,
        cube_intervals_us=[[float(a - first), float(b - first)] for a, b in cube],
        vector_intervals_us=[[float(a - first), float(b - first)] for a, b in vector],
    )


def profile_all(graphs, case):
    from torch_npu import profiler as npu_profiler

    trace = RESULT / "traces" / case
    trace.mkdir(parents=True)
    configuration = npu_profiler._ExperimentalConfig(
        profiler_level=npu_profiler.ProfilerLevel.Level1, data_simplification=False
    )
    arms = list(graphs)
    sequence = [arm for step in range(PROFILE_RUNS) for arm in (arms if step % 2 == 0 else arms[::-1])]
    with npu_profiler.profile(
        activities=[npu_profiler.ProfilerActivity.CPU, npu_profiler.ProfilerActivity.NPU],
        experimental_config=configuration,
        on_trace_ready=npu_profiler.tensorboard_trace_handler(str(trace)),
    ) as profiler:
        for arm in sequence:
            graphs[arm][0].replay()
            torch.npu.synchronize()
            profiler.step()
    evidence, = trace.rglob("kernel_details.csv")
    with evidence.open(encoding="utf-8-sig", newline="") as file:
        events = [r for r in csv.DictReader(file) if r["Name"].startswith((
            "aclnnGroupedMatmulWeightNz", "flagos_swiglu_quant_16",
            FULL_CUBE, FULL_VECTOR, CUBE_BAND, VECTOR_BAND,
        ))]
    events.sort(key=lambda row: Decimal(row["Start Time(us)"].strip()))
    assert len(events) == sum(SPECS[arm][0] * 2 for arm in sequence), len(events)
    cursor = 0
    samples = {arm: [] for arm in graphs}
    for arm in sequence:
        bands, parallel = SPECS[arm]
        samples[arm].append(read_timeline(events[cursor:cursor + 2 * bands], bands, parallel))
        cursor += 2 * bands
    fields = ("overlap_us", "wall_us", "cube_busy_us", "vector_busy_us")
    medians = {arm: {field: median(x[field] for x in records) for field in fields}
               for arm, records in samples.items()}
    return dict(trace=str(evidence.relative_to(RESULT)), sha256=digest(evidence),
                medians=medians, samples=samples)


def compare(rank, layer, expected_sha, kernels, current_tail, report):
    case = f"rank{rank}-layer{layer}"
    path = CAPTURE / "paired" / "gate-input" / f"{case}.pt"
    assert digest(path) == expected_sha
    data = torch.load(path, map_location="cpu", weights_only=True)
    weights, channels = read_gate_up(MODEL, rank, layer)
    assert weights.shape == (128, INPUT_WIDTH, 2 * WIDTH) and weights.dtype == torch.int8
    assert torch.equal(channels, data["weight_scale"])
    assert data["x"].shape == (ROWS, INPUT_WIDTH) and data["x"].dtype == torch.int8
    assert data["token_scale"].shape == (ROWS,) and data["token_scale"].dtype == torch.float32
    ends = data["ends"]
    assert ends.shape == (GROUPS,) and ends.dtype == torch.int64
    assert int(ends[-1]) == ROWS and (ends[1:] >= ends[:-1]).all()
    inverse_gain = float(2 ** max(0, ceil(log2(max(
        1.0, 128.0 * float((weights.int().abs().sum(1, dtype=torch.int32) * channels).max())
    ) / 32768.0))))
    x, token, groups = (data[name].npu().contiguous() for name in ("x", "token_scale", "ends"))
    with allow_internal_format():
        weight = torch_npu.npu_format_cast(weights.npu(), 29)
    assert torch_npu.get_npu_format(weight) == 29
    scales = channels.npu().contiguous()
    packed = torch_npu.npu_trans_quant_param((scales / inverse_gain).flatten()).reshape(scales.shape)

    def stock():
        return current_tail(grouped_fp16(x, weight, scales, token, groups))

    def new_buffers():
        return (torch.empty((ROWS, 2 * WIDTH), device=x.device, dtype=torch.float16),
                torch.empty((ROWS, WIDTH), device=x.device, dtype=torch.int8),
                torch.empty((ROWS,), device=x.device, dtype=torch.float32))

    def serial(hidden, q, s):
        kernels["full_cube"](CubeArguments(x.data_ptr(), weight.data_ptr(), packed.data_ptr(),
                                           groups.data_ptr(), hidden.data_ptr()))
        kernels["full_vector"](TailArguments(hidden.data_ptr(), token.data_ptr(), q.data_ptr(), s.data_ptr(),
                                              ROWS, inverse_gain))
        return q, s

    vec = torch.npu.Stream(device=x.device)

    def make_banded(hidden, q, s, bands, parallel):
        step = GROUPS // bands
        ready = [torch.npu.Event() for _ in range(bands)]
        done = torch.npu.Event()
        cube_args = [
            CubeBandArguments(x.data_ptr(), weight.data_ptr(), packed.data_ptr(), groups.data_ptr(),
                              hidden.data_ptr(), i * step, (i + 1) * step)
            for i in range(bands)]
        vec_args = [
            VectorBandArguments(hidden.data_ptr(), token.data_ptr(), q.data_ptr(), s.data_ptr(), ROWS,
                                inverse_gain, groups.data_ptr(), i * step, (i + 1) * step)
            for i in range(bands)]

        def run():
            home = torch.npu.current_stream()
            for i in range(bands):
                kernels["cube_band"](cube_args[i])
                if parallel:
                    ready[i].record(home)
                    with torch.npu.stream(vec):
                        vec.wait_event(ready[i])
                        kernels["vector_band"](vec_args[i])
                else:
                    kernels["vector_band"](vec_args[i])
            if parallel:
                done.record(vec)
                home.wait_event(done)
            return q, s
        return run

    state = {}
    for name, (bands, parallel) in SPECS.items():
        if name == "c8":
            state[name] = (stock, None)
        else:
            buffers = new_buffers()
            call = (lambda buffers=buffers: serial(*buffers)) if bands == 1 else make_banded(*buffers, bands, parallel)
            state[name] = (call, buffers)

    row = dict(rank=rank, layer=layer, snapshot_sha256=expected_sha, inverse_gain=inverse_gain,
               expert_ranges={name: [[int(ends[lo - 1]) if lo else 0, int(ends[hi - 1])]
                                      for lo, hi in zip(range(0, GROUPS, GROUPS // bands),
                                                        range(GROUPS // bands, GROUPS + 1, GROUPS // bands))]
                              for name, (bands, _) in SPECS.items() if bands > 1})
    report["cases"].append(row)
    print("C8_PIPE_CASE", case, row["expert_ranges"], flush=True)
    for call, buffers in state.values():
        if buffers is not None:
            buffers[0].fill_(float("nan"))
            buffers[1].fill_(-128)
            buffers[2].fill_(float("nan"))
        call()
        torch.npu.synchronize()
    for name, (_, buffers) in state.items():
        if buffers is None or name == "serial":
            continue
        expected = state["serial"][1]
        for i, (candidate, ref) in enumerate(zip(buffers, expected, strict=True)):
            assert torch.equal(candidate, ref), (case, name, ["FP16", "codes", "scales"][i])
    row["bitwise_identical_to_serial"] = [name for name in SPECS if SPECS[name][0] > 1]
    print("C8_PIPE_EXACT", case, row["bitwise_identical_to_serial"], flush=True)

    graphs = {name: capture(call) for name, (call, _) in state.items()}
    samples = time_rounds(graphs)
    row["samples"] = samples
    row["p50_us"] = {arm: median(x[arm] for x in samples) for arm in graphs}
    row["vs_serial"] = {
        arm: dict(paired_saved_us=median(x["serial"] - x[arm] for x in samples),
                  wins=sum(x["serial"] > x[arm] for x in samples))
        for arm in graphs if arm != "serial"
    }
    print("C8_PIPE_TIMES", case, row["p50_us"], row["vs_serial"], flush=True)
    write_report(report)
    row["timeline"] = profile_all(graphs, case)
    print("C8_PIPE_TIMELINE", case, row["timeline"]["medians"], flush=True)
    write_report(report)

    # All banded outputs are checked bitwise. Recompute the full original
    # PyTorch contract on the same input to certify the common result.
    torch.set_num_threads(6)
    reference = torch_gate_projection(data, weights, channels, inverse_gain)
    selected = {name: graphs[name][1] for name in ("c8", "serial")}
    row["shared_contract"] = all_outputs_l2(reference["int32"], selected)
    for stats in row["shared_contract"].values():
        assert stats["relative_l2"] < 0.01 and stats["invalid_codes"] == stats["invalid_scales"] == 0, stats
    torch.set_num_threads(1)
    print("C8_PIPE_L2", case, row["shared_contract"], flush=True)
    write_report(report)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.npu.set_device(0)
    assert digest(MODEL / "model.safetensors.index.json") == INDEX_SHA256
    capture_index = json.loads((CAPTURE / "report.json").read_text())
    assert capture_index["completed"] and capture_index["config"]["checkpoint_index_sha256"] == INDEX_SHA256
    prior = json.loads((RESULT / "serial-reference.json").read_text())
    assert prior["completed"] and prior["passes_operator_gate"]
    tile32 = Path("/candidate/tile32-tree.o")
    assert digest(tile32) == C8_SHA256 == prior["c8_tail_sha256"]
    paths = dict(full_cube=(FULL_CUBE, "c8_fast_fixpipe.o", "aic", 24),
                 full_vector=(FULL_VECTOR, "swiglu_row_scale.o", "aiv", 48),
                 cube_band=(CUBE_BAND, "c8_fixpipe_band.o", "aic", 24),
                 vector_band=(VECTOR_BAND, "swiglu_band.o", "aiv", 48))
    kernels = {arm: NativeKernel(sym, RESULT / file, core, count)
               for arm, (sym, file, core, count) in paths.items()}
    hashes = {file: digest(RESULT / file) for sym, file, core, count in paths.values()}
    assert hashes["c8_fast_fixpipe.o"] == prior["cube_sha256"]
    assert hashes["swiglu_row_scale.o"] == prior["tail_sha256"]
    current_tail = NativeSwiGLU(tile32, tile_rows=32)
    report = dict(completed=False, device=os.environ["ASCEND_VISIBLE_DEVICES"], rows=ROWS, repeats=REPEATS,
                  capture="c8-gate-pipeline-capture-v1", c8_tiling_key=34628239874,
                  l0_tile_mnk=[128, 256, 128], l0_a_b_c=[2, 2, 1], c8_tail_sha256=C8_SHA256,
                  binaries=hashes, specs=SPECS, cases=[])
    write_report(report)
    for rank, layer in ((0, 0), (0, 47), (1, 0), (1, 47)):
        name = f"rank{rank}-layer{layer}.pt"
        compare(rank, layer, capture_index["snapshots"][name], kernels, current_tail, report)
        torch.npu.empty_cache()
    report["completed"] = True
    write_report(report)
    print("C8_PIPE_DONE", flush=True)


if __name__ == "__main__":
    main()

