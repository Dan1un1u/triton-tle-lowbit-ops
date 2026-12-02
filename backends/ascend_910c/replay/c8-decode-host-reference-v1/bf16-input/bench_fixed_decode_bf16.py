"""Measure the pinned BF16 setup around the shared-KV comparison."""

from functools import partial
import os
from pathlib import Path
import sys

from decode_telemetry import TelemetryWorker
from e2e_bench_common import medians, request, setup, write
from fixed_decode_verify import FixedRequestReplay, FixedRequestWorker, save_trajectory


class FixedBF16Worker(FixedRequestWorker, TelemetryWorker):
    pass


def run(output, phase):
    assert phase in ("before", "after") and os.environ["FLAGOS_DECODE_ARM"] == "bf16"
    engine, ids, sampler, config = setup(
        "bf16",
        worker_cls="bench_fixed_decode_bf16.FixedBF16Worker",
        scheduler_cls="decode_telemetry.TimedAsyncScheduler",
    )
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling
    assert not config["decode_prefix"]
    arm = f"bf16-{phase}"
    if phase == "before":
        _, output_ids = request(engine, ids, sampler, arm, "seed")
        save_trajectory(output_ids, config)
    replay = FixedRequestReplay(engine, config)
    report = dict(completed=False, setup=config, physical_devices=[2, 3], trajectory_sha256=replay.sha256,
                  fixed=[], natural=[])
    for i in range(2):
        replay.call(partial(request, engine, ids, sampler, arm, f"warm-{i}"))
    for i in range(12):
        row, _ = replay.call(partial(request, engine, ids, sampler, arm, f"fixed-{i}"))
        report["fixed"].append(row)
        write(output, report)
    for i in range(6):
        row, _ = request(engine, ids, sampler, arm, f"natural-{i}")
        report["natural"].append(row)
        write(output, report)
    for field in ("fixed", "natural"):
        report[f"{field}_median"] = medians(report[field])
    report["completed"] = True
    write(output, report)
    print("FLAGOS_FIXED_BF16", phase, report["fixed_median"], report["natural_median"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
