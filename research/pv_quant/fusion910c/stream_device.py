"""Device side of stream_probe.py. Use the frozen graph capture and timer."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUUtils

import route_fast as fast
from bench_c8_paged_int8_pv import capture, graph_samples, profile_graph

HERE = Path(__file__).resolve().parent
N, D, ROUNDS = 32768, 2048, 120


def check(call, target, reference):
    call()
    torch.npu.synchronize()
    result = target.cpu()
    # Match all bits, including the sign of zero on the cast path.
    dtype = torch.int32 if result.dtype == torch.float32 else torch.int16
    mismatch = int((result.view(dtype) != reference.view(dtype)).sum())
    assert mismatch == 0, mismatch
    return mismatch


def compare(names, tensors, refill, clear, profile_root, obj):
    _, _, output = tensors
    oracle = refill(132)
    fast.cce(names[0], *tensors)
    _, runtime = fast.LAUNCH[names[0]]
    torch.npu.synchronize()
    for name in names[1:]:
        assert name not in fast.LAUNCH
        handle = NPUUtils().load_binary(name, obj, 0, torch.npu.current_device(), "aiv")
        assert handle[0] and handle[1]
        fast.LAUNCH[name] = handle, runtime

    def invoke(name):
        if clear:
            output.zero_()
        fast.cce(name, *tensors)

    graphs = {}
    for name in names:
        output.fill_(7)
        check(lambda: invoke(name), output, oracle)
        graphs[name] = capture(lambda name=name: invoke(name))

    def validate(target):
        checks = {}
        for name in names:
            # Detect stale data when a graph or the final partial AIV does no work.
            output.fill_(-3)
            checks[name] = check(graphs[name], output, target)
        return checks

    checks = [validate(oracle)]
    second = refill(231)
    assert not torch.equal(oracle, second)
    checks.append(validate(second))
    for _ in range(5):
        for graph in graphs.values():
            graph()
    torch.npu.synchronize()
    durations = graph_samples(graphs, ROUNDS)
    checks.append(validate(second))
    # Counter collection must be outside the timing loop.
    profiles = {}
    for name in names:
        (info,) = profile_graph(graphs[name], profile_root / name, "PipeUtilization")
        (layer,) = [v for k, v in info["kernels"].items() if k.startswith(name)]
        assert layer["count"] == 3
        profiles[name] = dict(layer, source=info["sha256"])
        print("PROFILED", name, layer["count"], flush=True)
    return dict(ms=durations, checks=checks, profiles=profiles)


@torch.inference_mode()
def main(dst):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(2)
    assert torch.npu.device_count() == 1
    config = json.loads((HERE / "stream-input.json").read_bytes())
    obj = (HERE / "route_stream.o").read_bytes()
    assert sha256(obj).hexdigest() == config["candidate"]
    assert config["reference"] == fast.BIN
    record = dict(
        board=json.loads((HERE / "sweep.json").read_bytes())["board"],
        device_count=1,
        rows=N,
        hidden=D,
        rounds=ROUNDS,
        synthetic=True,
        source={
            file: sha256((HERE / file).read_bytes()).hexdigest()
            for file in config["source"]
        },
        binary=config["candidate"],
        original=fast.BIN,
        groups={},
        completed=False,
    )
    assert record["source"] == config["source"]
    rows = torch.zeros(N * 8, dtype=torch.float32, device="npu")
    ids = torch.zeros(N * 8, dtype=torch.int32, device="npu")
    peak = torch.zeros_like(rows)

    def scatter(seed):
        g = torch.Generator().manual_seed(seed)
        order = torch.argsort(torch.randint(0, 128, (8 * N,), generator=g), stable=True)
        raw = torch.randn((N, 8), generator=g)
        raw *= torch.exp2(torch.randint(-17, 10, raw.shape, generator=g).float())
        raw[0].zero_()
        raw[1].fill_(-1)
        raw[-1, -1] = 2.0**12
        rows.copy_(raw.flatten()[order])
        ids.copy_((order // 8).int())
        return raw.abs().amax(1, keepdim=True).expand(-1, 8).contiguous().flatten()

    folder = dst.parent / "pipeline-profiles"
    record["groups"]["peak"] = compare(
        config["peak"], (rows, ids, peak), scatter, True, folder, obj
    )
    dst.write_text(json.dumps(record, allow_nan=False))

    src = torch.zeros((N, D), dtype=torch.int32, device="npu")
    inv = torch.empty(N, device="npu", dtype=torch.float32)
    output = torch.empty_like(src, dtype=torch.bfloat16)

    def convert(seed):
        g = torch.Generator().manual_seed(seed)
        raw = torch.randint(-(2**31), 2**31 - 1, (N, D), dtype=torch.int32, generator=g)
        raw[:3] = torch.arange(-1024, 1024, dtype=torch.int32)
        raw[-1, 0] = 2**31 - 1
        raw[-1, 1] = -(2**31)
        scalar = torch.exp2(torch.randint(-28, 6, (N,), generator=g).float())
        src.copy_(raw)
        inv.copy_(scalar)
        return (raw.float() * scalar[:, None]).bfloat16()

    record["groups"]["restore"] = compare(
        config["restore"], (src, inv, output), convert, False, folder, obj
    )
    record["completed"] = True
    dst.write_text(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
