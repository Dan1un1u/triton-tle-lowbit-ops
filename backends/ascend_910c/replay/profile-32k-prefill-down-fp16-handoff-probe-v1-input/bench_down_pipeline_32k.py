"""Profile current 32K MoE Down with the real rank-0 route histogram and weights."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from bench_decode_down import load_layer
from dma_runtime import BINARIES, launch, link_atomic, schedule
from live_route_kernels import BK, BN

TOKEN_COUNT, TOP, K, N, E = 32768, 8, 384, 2048, 128
ARMS = ("resident", "half")
MODES = ("PipeUtilization", "MemoryAccess")
CHECKPOINT = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"


def profile(directory, arm, kernel, clear):
    api = torch_npu.profiler
    torch.npu.synchronize()
    details = {}
    for metric in MODES:
        path = directory/metric
        config = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level2,
                                         aic_metrics=getattr(api.AiCMetrics, metric),
                                         data_simplification=False)
        with api.profile(activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
                         schedule=api.schedule(wait=0,warmup=0,active=4,repeat=1),
                         on_trace_ready=api.tensorboard_trace_handler(str(path)),
                         experimental_config=config) as profiler:
            for _ in range(4):
                clear()
                kernel(arm)
                torch.npu.synchronize()
                profiler.step()
        file, = path.rglob("kernel_details.csv")
        with file.open(newline="",encoding="utf-8-sig") as stream:
            rows = [row for row in csv.DictReader(stream) if "grouped_live" in row["Name"].casefold()]
        assert len(rows) == 4, (path, len(rows))
        fields = {}
        for k in rows[0]:
            if k == "Duration(us)" or k.startswith(("aic_", "aiv_")):
                try:
                    fields[k] = median(float(row[k]) for row in rows)
                except (ValueError,TypeError):
                    continue
        assert len(fields) > 1, (path, list(rows[0]))
        details[metric] = dict(csv_sha256=sha256(file.read_bytes()).hexdigest(),counts=len(rows),medians=fields)
    return details


def reference(tokens, code, ids, scales, weights, channels, counts, *, half=False):
    ends = torch.tensor(counts).cumsum(0)
    answer = []
    for t in tokens:
        rows = torch.where(ids == t)[0]
        assert rows.numel() == TOP
        expert = torch.searchsorted(ends, rows, right=True)
        assert expert.unique().numel() == TOP
        prod = []
        for row, e in zip(rows.tolist(),expert.tolist(),strict=True):
            dot = (code[row].int() @ weights[e].int()).float()
            if half:
                dot = (dot / 128.0).half().float() * 128.0
            prod.append(dot * scales[row] * channels[e].float())
        answer.append(torch.stack(prod).sum(0))
    return torch.stack(answer)


def one(out, checkpoint, mapping, case):
    layer = case["ordinal"]
    counts = case["counts"]
    assert len(counts) == E and 0 <= min(counts) <= max(counts) <= TOKEN_COUNT
    rows = TOKEN_COUNT * TOP
    assert sum(counts) == rows
    rng = torch.Generator().manual_seed(20261201+layer)
    w, channels = load_layer(checkpoint,mapping,layer)
    assert w.shape == (E,K,N) and channels.shape == (E,N)
    code = torch.randint(-127,128,(rows,K),dtype=torch.int8,generator=rng)
    ids = torch.randperm(TOKEN_COUNT,generator=rng).int().repeat(TOP)
    activation_scale = torch.rand(rows,generator=rng) * 0.0005 + 0.00025
    selected = torch.tensor([0,1,63,128,4095,10240,24576,32767])
    exact = reference(selected,code,ids,activation_scale,w,channels,counts)
    narrowed = reference(selected,code,ids,activation_scale,w,channels,counts,half=True)
    targets = {"resident":exact,"half":narrowed}
    x, route, rs, ws = (t.npu() for t in (code,ids,activation_scale,channels))
    weights = w.view(E,K//BK,BK,N//BN,BN).permute(0,3,1,4,2).contiguous().npu()
    dest = torch.empty((TOKEN_COUNT,N),dtype=torch.float32,device="npu")
    plan = schedule(torch.tensor(counts,dtype=torch.int64,device="npu"),rows,"resident")
    row_scale = {"resident":rs,"half":rs * 128.0}
    linked = {a:link_atomic(out,x,weights,row_scale[a],ws,plan,route,dest,arm=a) for a in ARMS}

    def kernel(arm):
        launch(linked,arm,x,weights,row_scale[arm],ws,plan,route,dest)

    errors, original_errors = {}, {}
    for name in ARMS:
        dest.zero_()
        kernel(name)
        got = dest.index_select(0,selected.npu()).cpu()
        assert torch.isfinite(got).all()
        target = targets[name]
        errors[name] = float((got-target).norm() / target.norm().clamp_min(1e-12))
        original_errors[name] = float((got-exact).norm() / exact.norm().clamp_min(1e-12))
        assert max(errors[name],original_errors[name]) < .01, (layer,name,errors,original_errors)

    def timed(name):
        dest.zero_()
        a,b = (torch.npu.Event(enable_timing=True) for _ in range(2))
        a.record()
        kernel(name)
        b.record()
        b.synchronize()
        return 1000*a.elapsed_time(b)

    for _ in range(4):
        for name in ARMS:
            dest.zero_()
            kernel(name)
    torch.npu.synchronize()
    pairs = [{arm:timed(arm) for arm in (ARMS if i%2==0 else ARMS[::-1])} for i in range(16)]
    times = {name:median(p[name] for p in pairs) for name in ARMS}
    print("FLAGOS_DOWN_PIPE",layer,times,errors,original_errors,flush=True)
    profiles = {name:profile(out/f"layer{layer}"/name,name,kernel,dest.zero_) for name in ARMS}
    return dict(ordinal=layer,counts=counts,reference_relative_l2=errors,original_accumulator_relative_l2=original_errors,
                timings_us=times,paired_us=pairs,profiles=profiles)


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    torch.npu.config.allow_internal_format=False
    base = Path("/model")
    byte = (base/"model.safetensors.index.json").read_bytes()
    assert sha256(byte).hexdigest() == CHECKPOINT
    cases = json.loads(Path("/variant/cases.json").read_text())
    result = dict(completed=False,physical_device=4,shape=[TOKEN_COUNT*TOP,K,N],
                  binaries={n:BINARIES[n] for n in ARMS},checkpoint_sha256=CHECKPOINT,
                  route_source_sha256=cases["source_sha256"],
                  boundary="MoE Down with folded row scales and token atomic combine; input and routing plan ready",
                  fixture_scope="real rank-0 expert counts and quantized weights, deterministic activations and destinations",
                  handoff=dict(resident="int32",half="float16 RNE of accumulator / 128"),samples=[])
    for case in cases["samples"]:
        result["samples"].append(one(Path("/result"),base,json.loads(byte)["weight_map"],case))
        Path("/result/report.json").write_text(json.dumps(result,indent=2)+"\n")
    result["completed"] = True
    Path("/result/report.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
