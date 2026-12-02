"""Compare the physical and logical V layouts on the two pinned vLLM captures."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from paired_value import PairedResidentValue
from replay_fallback import Replay, Q, capture, digest, graph_samples, LinkedPrefix, ResidentPoolSource
from replay_guard import error, independent, set_scenario
from resident_value import ResidentValue
from test_writeback import cann_calls, packed_reference, profile


ROUNDS = 48
CONTROL = Path("/packed-physical/wide-bf16.o")
CANDIDATE = Path("/paired/wide-bf16.o")
FIXTURES = {
    0: "3a5b851a19be067af571a50c0fc7eae3ba33cb54590a033bbc64c0c37e9f1cee",
    1: "c8176ace23abed1a751e6c26f647652a5430ad3e7a2fa9e4c8603613c6840ae4",
}


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def trial(rank, root, record, output):
    replay = Replay(Path("/real-fixtures"), rank, root)
    assert replay.sha == FIXTURES[rank]
    work = root / f"v-layout-rank{rank}"
    work.mkdir()
    layouts = {}
    links = {}
    for name, cls, binary in (("physical", ResidentValue, CONTROL), ("paired", PairedResidentValue, CANDIDATE)):
        layout = cls(replay, replay.slots[-Q:])
        layout.pack(replay.shadow_v)
        layout.verify()
        workspace = work / name
        workspace.mkdir()
        layouts[name] = layout
        links[name] = LinkedPrefix(ResidentPoolSource(), binary, workspace)

    def run(name, boundary, out):
        replay.linked = links[name]
        return layouts[name].run(boundary, out, "packed_pv")

    _, vendor_update = cann_calls(replay)
    graphs = {"cann_fp16_update": capture(vendor_update)}
    outputs = {}
    for boundary in ("ready", "runtime_update"):
        for name in layouts:
            arm = f"{name}_{boundary}"
            outputs[arm] = torch.empty_like(replay.q)
            print("FLAGOS_PAIR_V_CAPTURE", rank, arm, flush=True)
            graphs[arm] = capture(partial(run, name, boundary, outputs[arm]))

    table = replay.device_table.clone()
    reference = packed_reference()
    record.update(fixture_sha256=replay.sha, checks={}, profiles={},
                  cache_bytes={name: x.physical.nbytes for name, x in layouts.items()}, pages_updated=Q // 128)

    def check(scenario):
        replay.device_table.copy_(table)
        set_scenario(replay, scenario)
        if scenario == "reordered":
            replay.device_table[0, :4].copy_(table[0, :4].flip(0))
        elif scenario == "missing":
            replay.device_table[0, 0] = -1
            replay.device_table[0, 3] = layouts["physical"].pages
        # Rebuild the prefix outside the timed graph when the fixture changes,
        # as would happen on a new request or after the block table is replaced.
        for layout in layouts.values():
            layout.pack(replay.shadow_v)
        for name, layout in layouts.items():
            graphs[name + "_runtime_update"]()
            torch.npu.synchronize()
            layout.verify()
            graphs[name + "_ready"]()
        torch.npu.synchronize()
        baseline = outputs["physical_runtime_update"]
        assert all(torch.equal(x, baseline) for x in outputs.values()), (rank, scenario)
        expected, rejected = independent(replay, reference)
        accuracy = error(baseline, expected)
        assert accuracy["finite"] and accuracy["complete"] < 0.01, (rank, scenario, accuracy)
        if scenario == "amplified_q":
            assert rejected == 128, rejected
        record["checks"][scenario] = dict(accuracy, bitwise_all_arms=True, rejected=rejected)
        print("FLAGOS_PAIR_V_CHECK", rank, scenario, accuracy["complete"], rejected, flush=True)

    # The actual case is run last so timing uses the restored real input.
    scenarios = ["modified_q_v"]
    if rank == 1:
        scenarios += ["reordered", "missing", "amplified_q"]
    for scenario in scenarios + ["actual"]:
        check(scenario)

    samples = graph_samples(graphs, ROUNDS)
    medians = {name: median(series) for name, series in samples.items()}
    record.update(samples_ms=samples, medians_ms=medians,
                  delta_ms={boundary: medians["physical_" + boundary] - medians["paired_" + boundary]
                            for boundary in ("ready", "runtime_update")})
    save(output[0], output[1])
    print("FLAGOS_PAIR_V_TIMING", rank, medians, flush=True)
    if rank == 1:
        for name in layouts:
            arm = name + "_runtime_update"
            for metric in ("PipeUtilization", "MemoryAccess"):
                label = f"{arm}-{metric}"
                record["profiles"][label] = profile(graphs[arm], work / label, metric)
                save(output[0], output[1])


@torch.inference_mode()
def run(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    rollup = dict(completed=False, rounds=ROUNDS, input_shape=[8192, 32768, 64, 128], ranks={},
                  binary_sha256={"physical": digest(CONTROL), "paired": digest(CANDIDATE)})
    assert rollup["binary_sha256"]["physical"] == "64e007f7f6eee51cc9726e2909c75cde75ba500634dd7e6f99b2ca528587bbd4"
    assert rollup["binary_sha256"]["paired"] == "1c6fd91dc306449d19b018072b06264718c36552a7b3540539b92070d6a73556"
    for rank in (0, 1):
        detail = rollup["ranks"][str(rank)] = {}
        trial(rank, out.parent, detail, (out, rollup))
    rollup["completed"] = True
    save(out, rollup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
