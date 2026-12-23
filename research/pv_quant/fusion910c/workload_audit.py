"""Pair 64 natural-generation latencies by input, with a reversed second pass."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from statistics import fmean, median

import scale_pair
from quality_matrix import signature
from score import check_cfg, pointer, read
from tables import KEY, VALUE
from timing import proof, timing
import workload as w


def mean_times(samples):
    assert samples and all(
        len(r) == 3 and all(x > 0 and isfinite(x) for x in r) for r in samples
    )
    return [fmean(c) for c in zip(*samples)]


def speed(first, second):
    assert len(first) == len(second) > 0
    x, y = map(mean_times, [first, second])
    ratios = [b[-1] / c[-1] for b, c in zip(first, second)]
    return dict(
        n=len(first),
        mean_ms=y,
        baseline_mean_ms=x,
        ratio=[a / b for a, b in zip(x, y)],
        wall_median_ratio=median(ratios),
        requests_at_least_1_5=sum(v >= 1.5 for v in ratios),
        wall_margins_ms=[a[-1] / 1.5 - b[-1] for a, b in zip(first, second)],
    )


def compare(pairs, resamples=5000, *, large=False):
    """Use each input only once. Stratify by task. Each process is fixed."""
    inputs = sorted(pairs)
    _, count, _ = w.population(large)
    assert len(inputs) == len(w.SETS) * count
    all_rows = speed(*zip(*(pairs[i] for i in inputs)))
    strata = {}
    groups = []
    for ds in w.SETS:
        rows = [pairs[k] for k in inputs if k[0] == ds]
        assert len(rows) == count
        item = strata[ds] = speed(*zip(*rows))
        item.pop("wall_margins_ms")
        groups.append([(a[-1], b[-1]) for a, b in rows])
    rng = random.Random(90211)
    samples = []
    for _ in range(resamples):
        draw = [item for group in groups for item in rng.choices(group, k=count)]
        a, b = zip(*draw)
        samples.append(sum(a) / sum(b))
    samples.sort()
    all_rows["wall_ci"] = [
        samples[int(0.025 * resamples)],
        samples[int(0.975 * resamples) - 1],
    ]
    all_rows["tasks"] = strata
    return all_rows


def check_run(data, board, expected, arm, *, large=False):
    _, count, pins = w.population(large)
    assert data["completed"] and data["physical_devices"] == [2 * board, 2 * board + 1]
    spec = data["workload"]
    direction = spec["direction"]
    assert spec["common"] == w.COMMON and spec["sha"] == pins[direction]
    assert spec["per_task"] == count
    order = w.ordered(expected, direction, large)
    assert len(data["multi"]) == len(order) and order == list(map(tuple, spec["order"]))
    route = None
    sig = None
    if arm == "bf16":
        setup = data["setup"]
        assert (
            setup["graph"] == "FULL_DECODE_ONLY"
            and setup["input_tokens"] == setup["prefill_chunk"] == 32768
        )
        assert setup["output_tokens"] == 128 and not setup["decode_prefix"]
        cfg = setup["config"]
        assert cfg["tensor_parallel_size"] == 2 and cfg["max_num_seqs"] == 1
        assert not cfg["enforce_eager"] and not cfg["enable_prefix_caching"]
        assert not data.get("pv") and not data.get("fixed")
    else:
        check_cfg(data, board)
        pv = data["pv"]
        assert data["host_modes"] == ["arg_cache"] and data["prefill_swiglu_arms"] == [
            "pipe8"
        ]
        assert (
            not data["samples"]
            and not data.get("free_output")
            and not data.get("retrieval")
        )
        assert pv["workload"] == spec and not any(
            pv.get(k)
            for k in (
                "trace_only",
                "observe_segments",
                "task_pack",
                "io_pair",
                "decode_writer",
            )
        )
        assert not pv["token_writer"].get("debug")
        assert not pv.get("projected", {}).get("paired")
        if arm == "bound":
            import bridge

            bridge.check_report(data)
        else:
            assert not pv.get("verified_host") and not pv.get("fia")
        sig = signature(data)
        assert sig["token"] and sig["value"] and sig["fp16"]
        assert sig["scales"] == [
            KEY,
            scale_pair.PROJECTED if arm == "projected" else VALUE,
        ]
        assert ("reduction" in sig) == (arm in ("ordered", "bound"))
        if arm == "ordered":
            assert sig["reduction"][-1] is False
    times = {}
    for key, row in zip(order, data["multi"]):
        assert (row["task"], row["input_sha"]) == key and key not in times
        metrics = row["metrics"]
        token = metrics["output_token_sha256"]
        assert len(token) == 64 and not metrics.get("fixed_decode_workers")
        if arm == "bf16":
            assert row["replays"] == [127, 127]
        else:
            found = proof(metrics, pv, "guard", token)
            if route is None:
                route = found
            assert found == route
        times[key] = timing(metrics)
    return direction, times, sig, route


def agreement(outputs):
    assert set(outputs) == {"forward", "reverse"}
    a, b = outputs["forward"], outputs["reverse"]
    assert set(a) == set(b) and a
    delta = {k: a[k] != b[k] for k in a}
    return dict(
        total=len(a),
        different=sum(delta.values()),
        different_by_task={
            d: sum(v for k, v in delta.items() if k[0] == d)
            for d in sorted({k[0] for k in a})
        },
    )


def audit(opts):
    board = opts.board
    large = getattr(opts, "large", False)
    bound = getattr(opts, "bound", None)
    _, n, pins = w.population(large)
    assert not large or bound
    result = dict(board=board, sources={}, arms={}, prompts=pins, per_task=n)
    subsets = {}
    models = set()
    used = set()

    def read_run(path, label):
        digest = sha256(path.read_bytes()).hexdigest()
        assert label not in result["sources"] and digest not in used
        used.add(digest)
        result["sources"][label] = digest
        return read(path)

    for ds, (_, _, sizes, _) in w.SETS.items():
        tag = "n-" + ds
        baseline = read_run(pointer(opts.native_root, tag), tag)
        models.add(check_cfg(baseline, board, True))
        bucket = subsets[ds] = {r["input_sha"]: True for r in baseline["tasks"]}
        assert len(bucket) == len(baseline["tasks"]) == sum(sizes)
        assert all(t["replays"] == [127, 127] for t in baseline["tasks"])
    assert bool(opts.fused) != bool(bound)
    assert not bound or not (opts.projected or getattr(opts, "ordered", None))
    sets = {"bf16": opts.bf16}
    if bound:
        sets["bound"] = bound
    else:
        sets["fused"] = opts.fused
    if opts.projected:
        sets["projected"] = opts.projected
    if getattr(opts, "ordered", None):
        sets["ordered"] = opts.ordered
    averaged = {}
    canonical = None
    for arm, labels in sets.items():
        launches = {}
        outputs = {}
        report = result["arms"][arm] = dict(loads={})
        for tag in labels:
            data = read_run(pointer(opts.output, tag), tag)
            direction, times, sig, route = check_run(
                data, board, subsets, arm, large=large
            )
            assert direction not in launches
            launches[direction] = times
            outputs[direction] = {
                (x["task"], x["input_sha"]): x["metrics"]["output_token_sha256"]
                for x in data["multi"]
            }
            if sig:
                models.add(data["config"]["model_config_sha256"])
                base = dict(sig, scales=[KEY, VALUE])
                if arm == "ordered":
                    del base["reduction"]
                if canonical is None:
                    canonical = base
                assert base == canonical
                assert sig == report.setdefault("config", sig)
                assert route == report.setdefault("layers", route)
            report["loads"][direction] = dict(
                label=tag, mean_ms=mean_times(list(times.values()))
            )
        assert set(launches) == set(w.DIRECTIONS)
        keys = w.ordered(subsets, "forward", large)
        report["repeat_128"] = agreement(outputs)
        combined = averaged[arm] = {
            k: mean_times([run[k] for run in launches.values()]) for k in keys
        }
        report["per_input_ms"] = [combined[k] for k in keys]
        if arm != "bf16":
            report["vs_bf16"] = compare(
                {k: (averaged["bf16"][k], combined[k]) for k in combined}, large=large
            )
    assert len(models) == 1
    result["model"] = models.pop()
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--board", type=int, required=True, choices=range(8))
    cli.add_argument("--native-root", type=Path, required=True)
    cli.add_argument("--bf16", nargs=2, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fused", nargs=2)
    mode.add_argument("--bound", nargs=2)
    cli.add_argument("--large", action="store_true")
    cli.add_argument("--projected", nargs=2)
    cli.add_argument("--ordered", nargs=2)
    cli.add_argument("--save", type=Path, required=True)
    args = cli.parse_args()
    summary = audit(args)
    args.save.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
