"""Compare P handoff placement on the two pinned vLLM captures."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from replay_fallback import Replay, Q, capture, digest, graph_samples, LinkedPrefix, ResidentPoolSource
from replay_guard import error, independent, set_scenario
from resident_value import ResidentValue
from test_writeback import cann_calls, packed_reference, profile


ROUNDS = 48
CONTROL = Path("/padded/probability_nz.o")
CANDIDATE = Path("/events/probability_nz.o")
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
    for name, cls, binary in (("physical", ResidentValue, CONTROL), ("scheduled", ResidentValue, CANDIDATE)):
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
            print("FLAGOS_SCORE_ND_SHARED_SCALE_MATCHED_CAPTURE", rank, arm, flush=True)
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
        expected, rejected = independent(replay, reference)
        accuracy_by_layout = {}
        for name in layouts:
            actual = outputs[name + "_runtime_update"]
            assert torch.equal(outputs[name + "_ready"], actual), (rank, scenario, name)
            detail = error(actual, expected)
            assert detail["finite"] and detail["complete"] < 0.01, (rank, scenario, name, detail)
            accuracy_by_layout[name] = detail
        if scenario == "amplified_q":
            assert rejected == 128, rejected
        accuracy = accuracy_by_layout["scheduled"]
        baseline = outputs["physical_runtime_update"]
        candidate = outputs["scheduled_runtime_update"]
        record["checks"][scenario] = dict(
            accuracy, baseline_l2=accuracy_by_layout["physical"]["complete"],
            candidate_vs_baseline_l2=error(candidate, baseline)["complete"],
            bitwise_all_arms=torch.equal(candidate, baseline), rejected=rejected)
        print("FLAGOS_SCORE_ND_SHARED_SCALE_MATCHED_CHECK", rank, scenario, accuracy["complete"], rejected, flush=True)

    # The actual case is run last so timing uses the restored real input.
    scenarios = ["modified_q_v"]
    if rank == 1:
        scenarios += ["reordered", "missing", "amplified_q"]
    for scenario in scenarios + ["actual"]:
        check(scenario)

    samples = graph_samples(graphs, ROUNDS)
    medians = {name: median(series) for name, series in samples.items()}
    record.update(samples_ms=samples, medians_ms=medians,
                  delta_ms={boundary: medians["physical_" + boundary] - medians["scheduled_" + boundary]
                            for boundary in ("ready", "runtime_update")})
    save(output[0], output[1])
    print("FLAGOS_SCORE_ND_SHARED_SCALE_MATCHED_TIMING", rank, medians, flush=True)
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
    rollup = dict(completed=False, physical_device=4, rounds=ROUNDS, input_shape=[8192, 32768, 64, 128], ranks={},
                  binary_sha256={"physical": digest(CONTROL), "scheduled": digest(CANDIDATE)})
    assert rollup["binary_sha256"]["physical"] == "18fe380537f9bf961d719ae76de747ff01f1df498c4582f7962555728db69020"
    assert rollup["binary_sha256"]["scheduled"] != rollup["binary_sha256"]["physical"]
    for rank in (0, 1):
        detail = rollup["ranks"][str(rank)] = {}
        trial(rank, out.parent, detail, (out, rollup))
    rollup["completed"] = True
    save(out, rollup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
