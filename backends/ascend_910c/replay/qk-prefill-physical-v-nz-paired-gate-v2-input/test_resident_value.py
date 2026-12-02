"""Paired physical-V versus logical gather test on the exact two frozen 32K inputs."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from replay_fallback import Replay, N, Q, capture, digest, graph_samples, LinkedPrefix, ResidentPoolSource
from replay_guard import BIN, error, independent, reference_52, set_scenario
from resident_value import ResidentValue
from test_writeback import cann_calls, packed_reference


PHYSICAL = Path("/physical/wide-bf16.o")
PACKED_PHYSICAL = Path("/packed-physical/wide-bf16.o")


def trial(rank, root, reference, packed_ref):
    replay = Replay(Path("/real-fixtures"), rank, root)
    work = root / f"physical-rank{rank}"
    work.mkdir()
    layout = ResidentValue(replay, replay.slots[N-Q:])
    layout.pack(replay.shadow_v)
    layout.verify()
    links = {}
    for name, path in (("guard52", BIN), ("packed_pv", PACKED_PHYSICAL)):
        workspace = work / name
        workspace.mkdir()
        links[name] = LinkedPrefix(ResidentPoolSource(), path, workspace)

    def run(name, boundary, output):
        replay.linked = links[name]
        if name == "guard52":
            return replay.run(32, boundary, output)
        return layout.run(boundary, output, name)

    ready, update = cann_calls(replay)
    graphs = {"cann_ready": capture(ready), "cann_update": capture(update)}
    outputs = {}
    for name in links:
        for label, boundary in (("ready", "ready"), ("update", "operator_update")):
            arm = f"{name}_{label}"
            outputs[arm] = torch.empty_like(replay.q)
            graphs[arm] = capture(partial(run, name, boundary, outputs[arm]))

    checks, original = {}, {}
    table = replay.device_table.clone()
    cases = ["actual", "modified_q_v", "reordered", "missing"]
    if rank == 1:
        cases.append("amplified_q")
    for scenario in cases:
        replay.device_table.copy_(table)
        set_scenario(replay, scenario)
        if scenario == "reordered":
            replay.device_table[0,:2].copy_(table[0,:2].flip(0))
        elif scenario == "missing":
            replay.device_table[0,0] = -1
            replay.device_table[0,3] = layout.pages
        expected, expected_rejected = independent(replay, reference)
        packed_expected, packed_rejected = independent(replay, packed_ref)
        assert packed_rejected == expected_rejected
        # The existing cache writer has already received the changed input. Replay the
        # candidate update before the candidate ready graph to prove no stale snapshot
        # packing was used by the timed update.
        for name in links:
            graphs[name + "_update"]()
            torch.npu.synchronize()
            if name != "guard52":
                layout.verify()
            graphs[name + "_ready"]()
        torch.npu.synchronize()
        checks[scenario] = {"rejected": expected_rejected}
        for arm, output in outputs.items():
            result = error(output, expected)
            assert result["finite"] and result["complete"] < 0.01, (rank, scenario, arm, result)
            if arm.startswith("packed_pv"):
                packed_result = error(output, packed_expected)
                assert packed_result["finite"] and packed_result["complete"] < 0.01, (rank, scenario, arm, packed_result)
                if scenario == "amplified_q":
                    assert torch.equal(output[:, 2:4], outputs["guard52_ready"][:, 2:4])
                result["same_packed_contract"] = packed_result["complete"]
            else:
                assert torch.equal(output, outputs["guard52_ready"]), (rank, scenario, arm)
            checks[scenario][arm] = result
            if scenario == "actual":
                original[arm] = output.clone()
        if scenario == "amplified_q":
            assert expected_rejected == 128
        print("FLAGOS_V_CHECK", rank, scenario, expected_rejected,
              checks[scenario]["packed_pv_update"]["complete"], flush=True)

    replay.device_table.copy_(table)
    set_scenario(replay, "actual")
    for name in links:
        graphs[name + "_update"]()
        graphs[name + "_ready"]()
    torch.npu.synchronize()
    assert all(torch.equal(output, original[arm]) for arm,output in outputs.items())
    repeats = {}
    for repeat in range(2):
        repeats[str(repeat)] = {}
        boundaries = ("ready", "update") if repeat == 0 else ("update", "ready")
        for boundary in boundaries:
            names = [f"cann_{boundary}", f"packed_pv_{boundary}"]
            if repeat:
                names.reverse()
            samples = graph_samples({name: graphs[name] for name in names}, 48)
            medians = {name: median(sample) for name,sample in samples.items()}
            ratio = medians[f"packed_pv_{boundary}"] / medians[f"cann_{boundary}"]
            paired = [a/b for a,b in zip(samples[f"packed_pv_{boundary}"], samples[f"cann_{boundary}"])]
            repeats[str(repeat)][boundary] = {
                "samples_ms": samples, "medians_ms": medians, "ratio": ratio,
                "under_83_percent": ratio <= 0.83,
                "paired_ratio_median": median(paired), "rounds_under_83_percent": sum(v <= 0.83 for v in paired),
            }
            print("FLAGOS_V_PAIRED_GATE", rank, repeat, boundary, medians, ratio, flush=True)
    return {
        "fixture_sha256": replay.sha, "graph_restored_bitwise": True,
        "cache_bytes": layout.physical.numel() * layout.physical.element_size(),
        "checks": checks, "repeats": repeats,
        "accepted": all(item["under_83_percent"] for rep in repeats.values() for item in rep.values()),
    }


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    result = {"completed": False, "rounds": 48, "shape": [8192, 32768, 64, 128],
              "binary_sha256": {"guard52": digest(BIN), "resident": digest(PHYSICAL), "packed_resident": digest(PACKED_PHYSICAL)}, "ranks": {}}
    reference = reference_52()
    for rank in (1, 0):
        result["ranks"][str(rank)] = trial(rank, out.parent, reference, packed_reference())
        out.with_suffix(".partial.json").write_text(json.dumps(result, indent=2) + "\n")
    result["completed"] = True
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
