"""Check the INT8 score handoff in the full 32K paged Attention launch."""
from functools import partial
import inspect
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu

from replay_fallback import Replay, capture, digest, graph_samples, LinkedPrefix, ResidentPoolSource
from replay_guard import error, independent, reference_attention
from resident_value import ResidentValue
from test_writeback import packed_reference, profile

BINS = {
    "f16": (Path("/padded/probability_nz.o"), "07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1"),
    "s8": (Path("/events/probability_nz.o"), "4f0a482bdf26edcb3d68d21439ee0b5b24f5774b04190bde2e15a065cdfb0030"),
}
FIXTURES = (
    "3a5b851a19be067af571a50c0fc7eae3ba33cb54590a033bbc64c0c37e9f1cee",
    "c8176ace23abed1a751e6c26f647652a5430ad3e7a2fa9e4c8603613c6840ae4",
)
ROUNDS = 32


def s8_reference():
    text = inspect.getsource(reference_attention)
    sections = [
        ("math.exp(40.0)", "math.exp(52.0)"),
        ("fast_output = pv.sum(1) *", "fast_output = pv.sum(1).bfloat16().float() *"),
        ("truncated_scale = (ks / 64)", "truncated_scale = (ks / 128)"),
        ("scores = (raw_scores * truncated_scale[:, None, :extent]).half()",
         "scores = (raw_scores * truncated_scale[:, None, :extent]).round().clamp(-128, 127).half()"),
        ("scores = scores * (q_scale * 64).half()", "scores = scores * (q_scale * 128).half()"),
    ]
    for old, new in sections:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    namespace = {}
    exec(compile(text, "<torch-qk-int8-score-reference>", "exec"), reference_attention.__globals__, namespace)
    return namespace["reference"]


def packed_s8(scales):
    words = scales.cpu().contiguous().view(torch.int64)
    sf = (words & 0xffffffff).int().view(torch.float32)
    values = ((sf / 2).contiguous().view(torch.int32).long() & 0xffffe000) | (1 << 46)
    return values.view(torch.float32).view_as(scales).to(scales.device)


class Link:
    def __init__(self, linked, original=None, narrow=None):
        self.linked = linked
        self.original = original
        self.narrow = narrow

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            assert grid == (128, 8, 1)
            scales = args[4]
            assert isinstance(scales, torch.Tensor) and scales.dtype == torch.float32
            if self.original is None:
                self.original = scales
            assert scales.data_ptr() == self.original.data_ptr()
            if self.narrow is not None:
                args = args[:4] + (self.narrow,) + args[5:]
            self.linked[grid](*args, **kwargs)
        return run


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def trial(rank, out, report):
    root = out.parent / f"handoff-rank{rank}"
    root.mkdir()
    replay = Replay(Path("/real-fixtures"), rank, out.parent)
    assert replay.sha == FIXTURES[rank]
    info = report["ranks"][str(rank)] = dict(fixture_sha256=replay.sha, checks={}, profiles={})
    resident = ResidentValue(replay, replay.slots[-8192:])
    resident.pack(replay.shadow_v)
    outputs = {name: torch.empty_like(replay.q) for name in BINS}
    links = {}
    for name, (binary, _) in BINS.items():
        directory = root / name
        directory.mkdir()
        links[name] = Link(LinkedPrefix(ResidentPoolSource(), binary, directory))

    def launch(name):
        replay.linked = links[name]
        resident.run("ready", outputs[name], "packed_pv")

    launch("f16")
    original = links["f16"].original
    links["s8"].original = original
    links["s8"].narrow = packed_s8(original)
    expected, variant = packed_reference(), s8_reference()
    print("FLAGOS_VREQ_HANDOFF_REFERENCE", rank, flush=True)
    graphs = {name: capture(partial(launch, name)) for name in BINS}
    for graph in graphs.values():
        graph()
    torch.npu.synchronize()
    for name, ref in (("f16", expected), ("s8", variant)):
        result, rejected = independent(replay, ref)
        checks = error(outputs[name], result)
        info["checks"][name] = dict(checks, rejected_groups=rejected)
        print("FLAGOS_VREQ_HANDOFF_CHECK", rank, name, checks, rejected, flush=True)
        save(out, report)
        assert checks["finite"] and checks["complete"] < 0.01, (name, checks)
    info["quantized_path_change"] = error(outputs["s8"], outputs["f16"])
    samples = graph_samples(graphs, ROUNDS)
    timings = {name: median(data) for name, data in samples.items()}
    savings = [a - b for a, b in zip(samples["f16"], samples["s8"])]
    info.update(medians_ms=timings, samples_ms=samples, paired_ms=median(savings), wins=sum(x > 0 for x in savings))
    print("FLAGOS_VREQ_HANDOFF_TIMING", rank, timings, info["paired_ms"], info["wins"], flush=True)
    save(out, report)
    if rank == 1:
        for name in BINS:
            for metric in ("PipeUtilization", "MemoryAccess"):
                label = f"{name}-{metric}"
                info["profiles"][label] = profile(graphs[name], root / label, metric)
                save(out, report)


@torch.inference_mode()
def run():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    for binary, pin in BINS.values():
        assert digest(binary) == pin
    report = dict(completed=False, physical_device=4, shape=[8192, 32768, 64, 128], rounds=ROUNDS,
                  scope="ready boundary; INT8 K scale words are precomputed outside the timed graph",
                  binaries={name: pin for name, (_, pin) in BINS.items()}, ranks={})
    for rank in (0, 1):
        trial(rank, out, report)
    report["completed"] = True
    save(out, report)


if __name__ == "__main__":
    run()
