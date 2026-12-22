"""Compact, same-board timing evidence from independent baseline and crossover runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median

from quality_matrix import signature
from score import check_cfg, pointer, read
from timing import audit, medians, timing


def summary(observations, reference, n=5000):
    """Resample requests within each of the fixed processes, never across machines."""
    cand = sum(observations, [])
    base = sum(reference, [])
    assert cand and base
    m = medians(cand)
    speed = [b / c for b, c in zip(medians(base), m)]
    rng = random.Random(8412)

    def draws(groups):
        runs = [[r[-1] for r in rows] for rows in groups]
        return [median([x for run in runs for x in rng.choices(run, k=len(run))]) for _ in range(n)]
    ratios = sorted(b / c for b, c in zip(draws(reference), draws(observations)))
    return dict(n=len(cand), times_ms=m, speed_vs_bf16=speed,
                process_ms=[medians(rows) for rows in observations],
                wall_ratio_ci=[ratios[int(.025*n)], ratios[int(.975*n)-1]],
                headroom_ms=medians(base)[-1] / 1.5 - m[-1])


def release(args):
    results = audit(args)
    out = dict(board=args.board, sources=results["sources"], runs={}, native={})
    controls = [read(pointer(args.output, name)) for name in args.baselines]
    first = controls[0]
    for c in controls:
        for t in c["fixed"]:
            assert sorted((w["rank"], w["replaced"]) for w in t["fixed_decode_workers"]) == [(0, 128), (1, 128)]
        assert all(not t.get("fixed_decode_workers") and t["output_token_sha256"] for t in c["natural"])
    out["prompt"] = first["setup"]["input_token_sha256"]
    out["fixed_tokens"] = first["trajectory_sha256"]
    ref = [[timing(t) for t in c["fixed"]] for c in controls]
    free = [[timing(t) for t in c["natural"]] for c in controls]
    out["bf16"] = dict(fixed=medians(sum(ref, [])), free=medians(sum(free, [])),
                       per_run_fixed=[medians(x) for x in ref], per_run_free=[medians(x) for x in free],
                       labels=args.baselines, n_fixed=len(sum(ref, [])), n_free=len(sum(free, [])))
    configs = set()
    native = []
    for label in args.native:
        path = pointer(getattr(args, 'native_output', None) or args.output, label)
        stock = read(path)
        configs.add(check_cfg(stock, args.board, True))
        assert stock["trajectory_sha256"] == out["fixed_tokens"]
        for k in ("input_tokens", "input_token_sha256", "output_tokens", "prefill_chunk", "graph"):
            assert stock["config"][k] == first["setup"][k]
        assert len(stock["samples"]) == 16
        for i, t in enumerate(stock["samples"], 2):
            assert t["round"] == f"fixed-{i}" and t["replays"] == [127, 127]
            assert t["output_token_sha256"] == out["fixed_tokens"]
            assert sorted((r["rank"], r["replaced"]) for r in t["fixed_decode_workers"]) == [(0, 128), (1, 128)]
        native.append([timing(t) for t in stock["samples"]])
        out["sources"][label] = sha256(path.read_bytes()).hexdigest()
    if native:
        out["native"] = summary(native, ref)
    per_kind = {}
    for label, trial in results["experiments"].items():
        src = read(pointer(args.output, label))
        configs.add(src["config"]["model_config_sha256"])
        for pair in src["samples"]:
            for which in pair["order"]:
                row = pair[which]
                assert sorted((r["rank"], r["replaced"]) for r in row["fixed_decode_workers"]) == [(0, 128), (1, 128)]
        sig = signature(src)
        for key, rep in sig["variants"].items():
            assert len(rep[0]) == 64 and key in ("16384", "24576", "32768")
        key = sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]
        entry = per_kind.setdefault(key, dict(labels=[], config=sig, samples=[], free=[]))
        entry["labels"].append(label)
        entry["samples"].append(trial["ms"]["guard"])
        observation = summary([trial["ms"]["guard"]], ref)
        if "free_output" in trial:
            values = trial["free_output"]["ms"]["guard"]
            observation["free"] = summary([values], free)
            entry["free"].append(values)
        observation.update(signature=key, route=trial["per_rank_calls"]["guard"],
                           within_process=trial["times_ms"],
                           differences=trial["guard_vs"])
        out["runs"][label] = observation
    assert len(configs) == 1 and len(set(out["sources"].values())) == len(out["sources"])
    out["model"] = configs.pop()
    for entry in per_kind.values():
        entry["fixed"] = summary(entry.pop("samples"), ref)
        recordings = entry.pop("free")
        if recordings:
            entry["natural"] = summary(recordings, free)
    out["groups"] = per_kind
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--board", type=int, required=True)
    cli.add_argument("--baselines", nargs="+", required=True)
    cli.add_argument("--native", nargs="*", default=[])
    cli.add_argument("--native-output", type=Path, help="Separate task directory on the same board")
    cli.add_argument("--runs", nargs="+", required=True)
    cli.add_argument("--save", type=Path, required=True)
    opts = cli.parse_args()
    opts.save.write_text(json.dumps(release(opts), sort_keys=True, indent=2, allow_nan=False) + "\n")
