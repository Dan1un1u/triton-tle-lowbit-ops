"""Run the unmodified vLLM-Ascend checkpoints through the common 32K request."""
import argparse
from pathlib import Path

from e2e_bench_common import medians, request, setup, write


def run(args):
    engine, ids, sampler, config = setup(args.model)
    report = {"setup": config, "mode": args.model, "samples": [], "rounds": args.rounds}
    report["warmup"], _ = request(engine, ids, sampler, args.model, "warmup")
    for trial in range(1, args.rounds + 1):
        row, _ = request(engine, ids, sampler, args.model, trial)
        report["samples"].append(row)
        write(args.output.with_suffix(".partial.json"), report)
    report["medians"] = medians(report["samples"])
    report["completed"] = True
    write(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("bf16", "w8a8"), required=True)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    assert args.rounds >= 3
    run(args)
