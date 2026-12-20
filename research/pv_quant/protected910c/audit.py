"""Check experiment provenance and report paired changes, without device dependencies.

Usage on a host with the saved result JSONs:
python audit.py --model c8-result.json --tail tail.json --mid mid.json
python audit.py --panel report.json extra-1.json --torch rows/all.json
python audit.py --recall bf16.json c8-recall.json
"""

import argparse
import json
import math
import random
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import mean, median

import guard_policy

S8 = "828a642e8f52487415fe196eacc39ed24cd6bb79b826332adadab46d13f27bef"
F16 = "efb43bf981c9331a3416bc588b3d02e092245e9adf778327cb57303fa87afa51"
BASE = {"16384": F16, "24576": S8, "32768": S8}
SITES = {(layer, int(c)) for c in BASE for layer in range(48)}


def load(file):
    return json.loads(Path(file).read_bytes())


def paired(xs, ys, samples=5000, stat=median):
    """Resample pairs, not independent requests, layers, or individual answers."""
    assert len(xs) == len(ys) > 1
    differences = [x - ys[i] for i, x in enumerate(xs)]
    assert all(math.isfinite(x) for x in differences)
    rng = random.Random(1641048)
    n = len(xs)
    boot = sorted(stat(rng.choices(differences, k=n)) for _ in range(samples))
    return {
        "n": n,
        "left": stat(xs),
        "right": stat(ys),
        "delta": stat(differences),
        "ci95": [boot[int(0.025 * samples)], boot[int(0.975 * samples)]],
        "positive": sum(x > 0 for x in differences),
        "negative": sum(x < 0 for x in differences),
    }


def latency(a, b):
    # Numbers in milliseconds. Speedup is a ratio of per-arm medians.
    result = paired(a, b)
    assert min(a) > 0 and min(b) > 0
    result["speedup"] = result["left"] / result["right"]
    return result


def aggregate(indexed):
    # Each element is an entire 8192 x 16 x 128 BF16 output, never just one row.
    assert indexed
    seen = set()
    for idx, v in indexed:
        assert idx not in seen
        seen.add(idx)
        assert v["sq_norm"] > 0 and math.isfinite(v["l2"])
        assert math.isclose(
            v["l2"], math.sqrt(v["sq_error"] / v["sq_norm"]), rel_tol=2e-5, abs_tol=1e-7
        )
    worst = max(indexed, key=lambda item: item[1]["l2"])
    return {
        "n": len(indexed),
        "global_pct": 100
        * math.sqrt(
            sum(v["sq_error"] for _, v in indexed)
            / sum(v["sq_norm"] for _, v in indexed)
        ),
        "worst_pct": 100 * worst[1]["l2"],
        "worst_rank_layer": list(worst[0]),
        "over_budget": sum(v["l2"] >= 0.01 for _, v in indexed),
    }


def setup_check(cfg):
    assert (
        cfg["graph"] == "FULL_DECODE_ONLY"
        and cfg["input_tokens"] == 32768
        and cfg["output_tokens"] == 128
    )
    assert cfg["prefill_chunk"] == 32768 and cfg["config"]["tensor_parallel_size"] == 2
    assert cfg["versions"]["vllm"] == "0.20.2"
    assert cfg["config"]["dtype"] == "bfloat16"
    assert cfg["config"]["block_size"] == 128 and cfg["config"]["max_num_seqs"] == 1
    assert cfg["config"]["enable_chunked_prefill"]
    assert cfg["config"]["max_num_batched_tokens"] == 32768
    assert cfg["config"]["compilation_config"] == {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1],
    }
    assert (
        not cfg["config"]["enforce_eager"]
        and not cfg["config"]["enable_prefix_caching"]
    )


def op(d):
    c = d["config"]
    mid = c["mid"]
    base = "f16" if mid else "s8"
    assert (
        not c.get("diagnose")
        and d["completed"]
        and not c.get("panel")
        and c["names"] == ["pv8"]
    )
    assert d["sha256"][base] == (F16 if mid else S8)
    ans = {}
    for rank in ["0", "1"]:
        x = d["ranks"][rank]
        y = x["stats"]["pv8"]
        assert y["repeat"] and y["rejects"] == 0 and y["l2"] < 0.01
        for scenario in ("normal", "stress", "boundary"):
            trial = x[scenario]["pv8"]
            assert trial["rejection_exact"] and not trial["flag_diff"]
        assert len(x["times"]["pv8"]) == c["rounds"]
        ans[rank] = {
            "full": latency(x["times"][base], x["times"]["pv8"]),
            "ready": latency(x["ready"][base], x["ready"]["pv8"]),
            "l2_vs_C8_pct": 100 * y["l2"],
        }
        if "cann" in x["times"]:
            ans[rank]["fp16_full"] = latency(x["times"]["cann"], x["times"]["pv8"])
    return ans


def model(d, tail=None, mid=None):
    assert d["completed"] and d["pv"]["no_expand"]
    setup_check(d["config"])
    assert d["physical_devices"] == [
        d["physical_board"] * 2,
        d["physical_board"] * 2 + 1,
    ]
    candidate = {
        "16384": d["pv"]["mid_sha"],
        "24576": d["pv"]["sha"],
        "32768": d["pv"]["sha"],
    }
    assert d["prefill_swiglu_arms"] == ["pipe8"]
    assert d["pv"]["contexts"] == sorted(map(int, BASE)) and d["pv"]["layers"] == list(
        range(48)
    )
    assert not d["pv"]["wide"] and not d["pv"]["natural"]
    assert len(d["warmups"]) == 2 and d["page_size"] == 512
    assert d["pv"]["baseline"] == S8
    assert sorted(w["rank"] for w in d["pv_shadow"]) == [0, 1]
    for c, x in (("32768", tail), ("16384", mid)):
        if x is None:
            continue
        assert x["sha256"]["pv8"] == candidate[c]
        assert (
            x["config"]["board"] == d["physical_board"]
            and x["config"]["center_sha256"] == d["pv"]["center_sha256"]
        )
    samples = d["samples"]
    names = ["frozen", "int8"]
    assert len(samples) >= 2
    arms = {"frozen": BASE, "int8": candidate}
    if "inner_sha" in d["pv"]:
        names = ["frozen", "inner16", "int8"]
        arms["inner16"] = {
            "16384": d["pv"]["inner_mid_sha"],
            "24576": d["pv"]["inner_sha"],
            "32768": d["pv"]["inner_sha"],
        }
        assert len(samples) % 6 == 0 and tail and mid
        for ctx, op in (("16384", mid), ("32768", tail)):
            assert arms["inner16"][ctx] == op["sha256"]["inner16"] != candidate[ctx]
    sensitive = d["pv"].get("float_layers", [])
    if sensitive:
        assert (
            "inner16" in names
            and sensitive == guard_policy.checked(d["pv"])
            and len(samples) == 24
        )
        names.append("guard")
        arms["guard"] = (
            candidate  # Per-layer checks select the FP16 exception separately.
        )
    if d["pv"].get("score_grid"):
        assert (
            names == ["frozen", "int8"]
            and d["pv"]["control_sha"] == F16
            and len(samples) == 24
        )
        names = ["frozen", "matched", "int8", "wide"]
        arms["matched"] = dict.fromkeys(BASE, F16)
        arms["wide"] = dict.fromkeys(BASE, candidate["16384"])
    grid = d["pv"].get("guard_grid", False)
    if grid:
        assert (
            names == ["frozen", "inner16", "int8", "guard"] and d["pv"]["outer_eight"]
        )
        assert d["pv"]["frozen_mid_sha"] == F16
        names = list(guard_policy.GRID)

    trial = d["pv"].get("vector_trial")
    if trial:
        import vector_pair

        assert not grid and d["pv"]["outer_eight"] and sensitive
        assert names == ["frozen", "inner16", "int8", "guard"]
        assert vector_pair.check_pair(d["pv"], d["pv_shadow"]) == 240
        names = list(vector_pair.ARMS)
        arms["trial"] = {
            ctx: trial["phase16" if ctx == "16384" else "phase"]["sha"] for ctx in BASE
        }
        assert all(arms["trial"][k] != arms["guard"][k] for k in BASE)

    def expected(n, layer):
        # Derive independently of the worker grid dispatch.
        if grid:
            if n == "frozen" or (n == "keep2" and layer == 2):
                return BASE
            exceptions = {0, 1, 42, 43} if n == "guard4" else {0, 1, *range(42, 48)}
            return arms["inner16" if layer in exceptions else "int8"]
        return arms["inner16" if n in ("guard", "trial") and layer in sensitive else n]

    orders = [list(p) for p in permutations(names)]
    previous = None
    previous_gate = None
    gates = set()
    for i, s in enumerate(samples):
        assert s["order"] == orders[i % len(orders)]
        for n in s["order"]:
            row = s[n]
            assert (
                row["decode_graph_replays"] == 127
                and row["output_token_sha256"] == d["trajectory_sha256"]
            )
            assert sorted(
                (w["rank"], w["replaced"]) for w in row["fixed_decode_workers"]
            ) == [(0, 128), (1, 128)]
            workers = sorted(row["host_workers"], key=lambda w: w["rank"])
            assert [w["rank"] for w in workers] == [0, 1]
            assert all(not w["graph_fallbacks"] for w in workers)
            if previous is not None:
                assert all(
                    w["graph_calls"] - previous[idx]["graph_calls"] == 127
                    for idx, w in enumerate(workers)
                )
            previous = workers
            for field in (
                "pv_workers",
                "attention_dispatch",
                "c8_workers",
                "gate_half_workers",
                "qkv_workers",
            ):
                assert sorted(w["rank"] for w in row[field]) == [0, 1]
            for w in row["c8_workers"]:
                assert w["layers"] == w["calibrated"] == 48 and w["page_size"] == 512
                assert w["conversions"] == [1] * 48
            for w in row["qkv_workers"]:
                assert (
                    w["mode"] == "native"
                    and w["binary_sha256"] == d["qkv_binary_sha256"]
                )
            gate_rows = sorted(row["gate_half_workers"], key=lambda w: w["rank"])
            for j, w in enumerate(gate_rows):
                assert w["fused"] and w["prefill_candidate"] and not w["unmatched"]
                assert w["candidate_fallbacks"] == 0 and w["calls"] == w["fused_calls"]
                gates.add((w["implementation_sha256"], w["candidate_sha256"]))
                if previous_gate is not None:
                    assert (
                        w["candidate_calls"] - previous_gate[j]["candidate_calls"] == 48
                    )
            previous_gate = gate_rows
            for worker in row["pv_workers"]:
                assert worker["mode"] == n
                target = set() if n == "frozen" else SITES
                assert len(worker["hits"]) == len(target)
                assert {(l, c) for l, c, _ in worker["hits"]} == target
                assert all(
                    binary == expected(n, i)[str(c)] for i, c, binary in worker["hits"]
                )
            for w in row["attention_dispatch"]:
                assert w["context_calls"] == dict.fromkeys(BASE, 48)
                assert w["last_binaries"] == expected(n, 47)
                assert w["expanded_layers"] == (
                    48 if n in ("frozen", "matched") else 1 if n == "keep2" else 0
                )
    assert len(gates) == 1
    errors = defaultdict(list)
    for w in d["pv_shadow"]:
        assert len(w["checks"]) == len(SITES)
        assert {(v["layer"], v["context"]) for v in w["checks"]} == SITES
        for v in w["checks"]:
            assert v["rejection_exact"] and v["flag_diff"] == 0
            errors[v["context"]].append(((w["rank"], v["layer"]), v))

    def compare(left, right):
        return {
            k: latency(*([x[n][k] * 1e3 for x in samples] for n in (left, right)))
            for k in ["prefill_s", "decode_s", "wall_s"]
        }

    extra = {}
    if grid:
        extra["arms"] = names
        extra["layers"] = sensitive
        extra["saved_four_ms"] = compare("frozen", "guard4")
        extra["saved_eight_ms"] = compare("frozen", "guard")
        extra["extra_four_cost_ms"] = compare("guard", "guard4")
        extra["keep2_cost_ms"] = compare("keep2", "guard")
        extra["per_quad_ms"] = [
            [
                round(row[a][k] * 1e3, 5)
                for a in names
                for k in ("prefill_s", "decode_s", "wall_s")
            ]
            for row in samples
        ]
    if "wide" in names:
        extra["same_wide_ms"] = compare("matched", "wide")
        extra["wide_vs_frozen_ms"] = compare("frozen", "wide")
        extra["score_only_frozen_ms"] = compare("frozen", "matched")
        extra["score_only_mixed_ms"] = compare("int8", "wide")
        extra["per_score_quad_ms"] = [
            [
                round(row[a][k] * 1e3, 5)
                for a in names
                for k in ("prefill_s", "decode_s", "wall_s")
            ]
            for row in samples
        ]
    if trial:
        extra["arms"] = names
        extra["trial_binaries"] = arms["trial"]
        extra["guarded_layers"] = sensitive
        extra["repeats_of_each_order"] = len(samples) // len(orders)
        extra["guard_vs_trial_ms"] = compare("guard", "trial")
        extra["switch_ms"] = compare("frozen", "inner16")
        extra["guard_ms"] = compare("frozen", "guard")
        extra["guard_vs_inner_ms"] = compare("inner16", "guard")
        extra["trial_vs_inner_ms"] = compare("inner16", "trial")
        extra["per_quad_ms"] = [
            [
                round(row[a][k] * 1e3, 5)
                for a in names
                for k in ("prefill_s", "decode_s", "wall_s")
            ]
            for row in samples
        ]
    elif "inner16" in names:
        extra["inner_ms"] = compare("inner16", "int8")
        extra["switch_ms"] = compare("frozen", "inner16")
        extra["control_sha"] = arms["inner16"]
        extra["repeats_of_each_order"] = len(samples) // len(orders)
        if sensitive:
            extra["guard_ms"] = compare("frozen", "guard")
            extra["guard_vs_inner_ms"] = compare("inner16", "guard")
            extra["guard_cost_ms"] = compare("guard", "int8")
            extra["guarded_layers"] = sensitive
        extra["per_quad_ms" if sensitive else "per_triple_ms"] = [
            [
                round(row[a][k] * 1e3, 5)
                for a in names
                for k in ("prefill_s", "decode_s", "wall_s")
            ]
            for row in samples
        ]
    return {
        **extra,
        "timing_ms": compare(
            "frozen", "keep2" if grid else "trial" if trial else "int8"
        ),
        "frozen_input_shadow": {c: aggregate(e) for c, e in errors.items()},
        "swiglu_checks": swiglu_checks(d["full_tail_reference"], names),
        "gate_impl_and_candidate": list(next(iter(gates))),
        "qkv": d["qkv_binary_sha256"],
        "trajectory": d["trajectory_sha256"],
        "input_tokens": d["config"]["input_token_sha256"],
        "sha": candidate,
        "board": d["physical_board"],
    }


def swiglu_checks(ref, arms=("frozen", "int8")):
    """Keep the frozen Gate/Up audit, including both orders of scale and cast."""
    assert set(ref) == set(arms)
    summary = {}
    for arm, workers in ref.items():
        assert sorted(w["rank"] for w in workers) == [0, 1]
        for w in workers:
            assert w["fused"] and w["prefill_candidate"] and w["zero_rows"] == 32
            assert sorted(s["layer"] for s in w["checks"]) == [0, 2, 47]
            assert sorted(s["layer"] for s in w["full_checks"]) == [0, 47]
            for row in w["full_checks"]:
                assert row["rows"] == 262144 and row["values"] == 262144 * 384
                assert 0 <= row["relative_l2"] < 0.01
            assert all(0 <= row["preact_l2"] < 0.001 for row in w["checks"])

        def maximum(field, key, workers=workers):
            return 100 * max(row[key] for w in workers for row in w[field])

        summary[arm] = {
            "max_full_pct": maximum("full_checks", "relative_l2"),
            "max_sample_original_pct": maximum("checks", "relative_l2"),
            "max_sample_fixpipe_pct": maximum("checks", "fixpipe_order_l2"),
        }
        assert max(summary[arm].values()) < 1
    return summary


def panel(d):
    assert d["completed"]
    rows = d["records"]
    conf = d["config"]
    out = {}
    for ctx in conf["contexts"]:
        matches = [x for x in rows if x["context"] == ctx]
        assert {(x["rank"], x["layer"]) for x in matches} == {
            (k, l) for k in (0, 1) for l in range(48)
        }
        assert len(matches) == 96 and all(x["bitwise"] for x in matches)
        metrics = [((x["rank"], x["layer"]), x["metrics"]["pv8"]) for x in matches]
        assert all(y["common_fallback_exact"] for _, y in metrics)
        item = aggregate(metrics)
        item.update(
            fallback_tiles=sum(y["rejects"] for _, y in metrics),
            different_tile_routes=sum(y["route_diff"] for _, y in metrics) // 128,
            different_mask_bits=sum(y["flag_diff"] for _, y in metrics),
        )
        out[ctx] = item
    return out


def reference(rows):
    assert all(x["rows"] == 8192 and x["heads"] == 16 for x in rows)
    assert len({x["binary"] for x in rows}) == 1
    res = {}
    for c in sorted({x["context"] for x in rows}):
        batch = [x for x in rows if x["context"] == c]
        assert len(batch) == 96
        assert {(x["rank"], x["layer"]) for x in batch} == {
            (r, l) for r in range(2) for l in range(48)
        }
        res[c] = {
            k: aggregate([((x["rank"], x["layer"]), x[k]) for x in batch])
            for k in ("contract", "vs_c8", "row255_vs_c8", "fixed", "matched_fixed")
        }
    return res


def scoring_grid(runs):
    """Bind all sampled schedules to the original binary set before computing quality."""
    enabled = bool(runs[0]["pv"].get("guard_grid"))
    for run in runs:
        cfg = run["pv"]
        assert bool(cfg.get("guard_grid")) == enabled
        if enabled:
            assert not cfg.get("score_grid") and cfg["outer_eight"]
            assert guard_policy.checked(cfg) == list(guard_policy.OUTER_EIGHT)
            assert cfg["baseline"] == S8 and cfg["frozen_mid_sha"] == F16
            assert (
                len(
                    {
                        cfg[k]
                        for k in (
                            "baseline",
                            "frozen_mid_sha",
                            "sha",
                            "mid_sha",
                            "inner_sha",
                            "inner_mid_sha",
                        )
                    }
                )
                == 6
            )
    return enabled


def trial_arms(runs):
    """All natural generations in one comparison must share the same policy."""
    spec = runs[0]["pv"].get("vector_trial")
    for run in runs:
        cfg = run["pv"]
        assert spec == cfg.get("vector_trial")
        if spec:
            assert not cfg.get("guard_grid") and not cfg.get("score_grid")
            assert cfg["outer_eight"] and cfg["thresholds"] == "orbit"
            assert guard_policy.checked(cfg) == list(guard_policy.OUTER_EIGHT)
            for tag, base in (("phase", "sha"), ("phase16", "mid_sha")):
                assert spec[tag]["sha"] not in (cfg[base], cfg["inner_" + base])
    if spec:
        import vector_pair

        return list(vector_pair.ARMS)
    return None


def check_protection(sample, name, layers, grid):
    """Report exact C8 reuses separately from new FP16-PV calls on both ranks."""
    if grid:
        assert name in guard_policy.GRID
        assert layers == list(guard_policy.OUTER_EIGHT)
        fp = {"frozen": 0, "guard4": 12, "guard": 24, "keep2": 24}[name]
        original = 3 if name == "keep2" else 0
        assert sample["frozen_calls"] == [original, original]
    else:
        fp = {
            "frozen": 0,
            "inner16": 144,
            "int8": 0,
            "guard": 3 * len(layers),
            "trial": 3 * len(layers),
        }[name]
    assert sample["floating_calls"] == [fp, fp]


def retrieval(bf, runs, expected=216):
    """Check exact prompts, case order, all answer positions and graph use."""
    setup_check(bf["setup"])
    assert bf["completed"] and all(run["retrieval_completed"] for run in runs)
    for run in runs:
        setup_check(run["config"])
        assert run["physical_devices"] == bf["physical_devices"]
        assert run["pv"]["no_expand"] and not run["samples"]
    assert len({(run["pv"]["sha"], run["pv"]["mid_sha"]) for run in runs}) == 1
    reference_cases = bf["retrieval"]
    candidates = [case for run in runs for case in run["retrieval"]]
    assert len(reference_cases) == len(candidates) == expected
    ids = {c["case"] for c in candidates}
    assert ids == {c["case"] for c in reference_cases} == set(range(expected))
    by_case = {row["case"]: row for row in reference_cases}
    data = {}
    guard = "float_layers" in runs[0]["pv"]
    modes = (
        ["bf16", "frozen", "inner16", "int8", "guard"]
        if guard
        else ["bf16", "frozen", "int8"]
    )
    layers_grid = scoring_grid(runs)
    if layers_grid:
        assert guard
        modes = ["bf16", *guard_policy.GRID]
    if trial := trial_arms(runs):
        modes = ["bf16", *trial]
    orders = list(permutations(modes[1:]))
    for run in runs:
        assert run["pv"]["benchmark"] == "retrieval"
        if guard:
            assert guard_policy.checked(run["pv"]) == guard_policy.checked(
                runs[0]["pv"]
            )
        else:
            assert "inner_sha" not in run["pv"]
    for entry in candidates:
        index = entry["case"]
        base = by_case[index]
        assert entry["input_token_sha256"] == base["input_token_sha256"]
        rec = {"bf16": base["bf16"], **{k: entry[k] for k in modes[1:]}}
        if guard:
            assert tuple(entry["order"]) == orders[index % len(orders)]
        for name, case in rec.items():
            if name != "bf16":
                assert case["graph_replays"] == 127 and case["calls"] == (
                    [0, 0] if name == "frozen" else [144, 144]
                )
                if guard:
                    check_protection(
                        case, name, runs[0]["pv"]["float_layers"], layers_grid
                    )
            assert (
                case["gold"] == base["bf16"]["gold"]
                and case["positions"] == base["bf16"]["positions"]
            )
            assert sorted(p // 4096 for p in case["positions"]) == list(range(8))
            assert len(set(case["gold"])) == 8 and len(case["gold"]) == 8
            pred = case["predicted"]
            order = [i < len(pred) and t == pred[i] for i, t in enumerate(case["gold"])]
            assert order == case["ordered"] and sum(order) == case["correct"]
            assert case["exact"] == (pred == case["gold"])
            assert case["retrieved"] == len(set(pred) & set(case["gold"]))
        data[index] = rec
    assert len({c["input_token_sha256"] for c in reference_cases}) == expected
    result = {"n": expected, "items": 8 * expected, "comparisons": {}}
    for name in modes:
        correct = sum(v[name]["correct"] for v in data.values())
        result[name] = {
            "correct": correct,
            "pct": 100 * correct / (8 * expected),
            "exact": sum(v[name]["exact"] for v in data.values()),
            "unordered": sum(v[name]["retrieved"] for v in data.values()),
            "by_template": [
                sum(v[name]["correct"] for k, v in data.items() if k % 3 == fmt)
                for fmt in range(3)
            ],
            "by_band": [
                sum(
                    v[name]["ordered"][
                        next(
                            i
                            for i, p in enumerate(v[name]["positions"])
                            if p // 4096 == band
                        )
                    ]
                    for v in data.values()
                )
                for band in range(8)
            ],
        }
    for j, name in enumerate(modes[2:], start=2):
        for base in modes[:j]:
            a = [data[i][name]["correct"] * 12.5 for i in range(expected)]
            b = [data[i][base]["correct"] * 12.5 for i in range(expected)]
            result["comparisons"][name + "_minus_" + base + "_pp"] = paired(
                a, b, stat=mean
            )
    return result


def clocks(d):
    assert d["config"]["diagnose"]
    fields = [
        "score_load",
        "unpack",
        "causal_or_edge",
        "maximum",
        "row_coeff",
        "affine",
        "exp",
        "sum_partial",
        "phase",
        "sum_finish",
        "encode_store_issue",
        "mass_cast",
        "mass_acc",
        "merge_previous",
        "tick_pair",
    ]
    result = {}
    for rank, rec in d["ranks"].items():
        times = rec["ticks"]
        assert len(times) == 24 and len(times[0]) == 2
        # Ignore the prologue, first and current pages. The last mark is
        # a back-to-back sample of probe overhead on the same vector core.
        rows = [ticks for site in times for sub in site for ticks in sub[4:-1]]
        durations = [[t[i + 1] - t[i] for t in rows] for i in range(15)]
        assert all(min(times) >= 0 for times in durations)
        empty = median(durations[-1])
        result[rank] = {
            "interior_pages": len(rows),
            "median_ticks": {n: median(durations[i]) for i, n in enumerate(fields)},
            "net_ticks_estimate": {
                n: max(0, median(durations[i]) - empty) for i, n in enumerate(fields)
            },
        }
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", type=Path)
    cli.add_argument("--tail", type=Path)
    cli.add_argument("--mid", type=Path)
    cli.add_argument("--panel", type=Path, nargs="+", default=[])
    cli.add_argument("--torch", type=Path, nargs="+", default=[])
    cli.add_argument("--recall", type=Path, nargs="+", default=[])
    cli.add_argument("--clocks", type=Path)
    cli.add_argument("--qa", type=Path, nargs="+", default=[])
    args = cli.parse_args()
    out = {}
    t = load(args.tail) if args.tail else None
    m = load(args.mid) if args.mid else None
    if t:
        out["tail"] = op(t)
    if m:
        out["mid"] = op(m)
    if args.model:
        out["model"] = model(load(args.model), t, m)
    if args.panel:
        out["panels"] = [panel(load(p)) for p in args.panel]
    if args.torch:
        out["torch"] = [reference(load(p)) for p in args.torch]
    if args.recall:
        if len(args.recall) < 2:
            cli.error("Supply BF16 followed by the paired W8A8 result(s)")
        out["recall"] = retrieval(
            load(args.recall[0]), [load(p) for p in args.recall[1:]]
        )
    if args.qa:
        if len(args.qa) < 3:
            cli.error(
                "--qa expects manifest followed by BF16 and paired response JSONs"
            )
        out["longbench_v2_32k"] = qa_results(
            load(args.qa[1]), [load(k) for k in args.qa[2:]], load(args.qa[0])
        )
    if args.clocks:
        out["clock_diagnostic"] = clocks(load(args.clocks))
    if not out:
        cli.error("Supply saved JSONs to audit")
    print(json.dumps(out, allow_nan=False, indent=2))


def qa_comparison(old, new):
    """Separate parsed-answer changes from losses of a parseable response."""
    assert len(old) == len(new) and len(old) > 1
    equal = 0
    missing = {"loss": 0, "gain": 0, "loss_at_limit": 0, "gain_at_limit": 0}
    both = {"loss": 0, "gain": 0}
    for x, y in zip(old, new):
        assert x["uid"] == y["uid"] and x["gold"] == y["gold"]
        equal += x["output_token_sha256"] == y["output_token_sha256"]
        if x["correct"] == y["correct"]:
            continue
        key = "loss" if x["correct"] else "gain"
        wrong = y if x["correct"] else x
        if wrong["predicted"] is None:
            missing[key] += 1
            missing[key + "_at_limit"] += wrong["tokens_before_eos"] == 128
        else:
            both[key] += 1
    a = [row["correct"] * 100.0 for row in new]
    b = [row["correct"] * 100.0 for row in old]
    delta = paired(a, b, stat=mean)
    assert delta["positive"] == both["gain"] + missing["gain"]
    assert delta["negative"] == both["loss"] + missing["loss"]
    delta["different_choice"] = sum(
        x["predicted"] != y["predicted"] for x, y in zip(old, new)
    )
    delta["identical_128_tokens"] = equal
    delta["one_unparsed"] = missing
    delta["both_parsed"] = both
    return delta


def qa_results(bf, runs, manifest):
    """Pair the whole eligible set before computing multiple-choice accuracy."""
    setup_check(bf["setup"])
    assert bf["completed"] and all(run["retrieval_completed"] for run in runs)
    for run in runs:
        setup_check(run["config"])
        assert run["physical_devices"] == bf["physical_devices"]
        assert run["pv"]["no_expand"] and not run["samples"]
        assert run["pv"]["benchmark"] == "longbench_v2_32k"
    assert len({(run["pv"]["sha"], run["pv"]["mid_sha"]) for run in runs}) == 1
    from longbench import DATA, TEMPLATE

    assert manifest["data"] == DATA and manifest["template"] == TEMPLATE
    n = len(manifest["rows"])
    assert n == 387 and len({x["uid"] for x in manifest["rows"]}) == n
    by_index = {x["case"]: x for x in bf["retrieval"]}
    comparisons = [x for run in runs for x in run["retrieval"]]
    assert len(bf["retrieval"]) == len(by_index) == len(comparisons) == n
    assert set(by_index) == {x["case"] for x in comparisons} == set(range(n))
    assert all(item["tokens"] >= 32768 for item in manifest["rows"])
    assert len({row["sha256"] for row in manifest["rows"]}) == n
    has_control = "inner_sha" in runs[0]["pv"]
    layers = runs[0]["pv"].get("float_layers", [])
    assert all(
        ("inner_sha" in t["pv"]) == has_control
        and t["pv"].get("float_layers", []) == layers
        for t in runs
    )
    arms = ["frozen", "int8"]
    if has_control:
        arms.insert(1, "inner16")
    if layers:
        assert has_control and all(
            layers == guard_policy.checked(r["pv"]) for r in runs
        )
        arms.append("guard")
    grid = runs[0]["pv"].get("score_grid", False)
    assert all(t["pv"].get("score_grid", False) == grid for t in runs)
    if grid:
        assert not (has_control or layers) and all(
            t["pv"]["control_sha"] == F16 for t in runs
        )
        arms = ["frozen", "matched", "int8", "wide"]
    layers_grid = scoring_grid(runs)
    if layers_grid:
        arms = list(guard_policy.GRID)
    arms = trial_arms(runs) or arms
    orders = list(permutations(arms))
    rows = []
    for rec in sorted(comparisons, key=lambda x: x["case"]):
        i = rec["case"]
        ref = by_index[i]
        key = manifest["rows"][i]
        assert ref["input_token_sha256"] == rec["input_token_sha256"] == key["sha256"]
        if has_control or grid:
            assert tuple(rec["order"]) == orders[i % len(orders)]
        item = {"bf16": ref["bf16"], **{name: rec[name] for name in arms}}
        for name, pred in item.items():
            if name != "bf16":
                assert pred["graph_replays"] == 127 and pred["calls"] == (
                    [0, 0] if name == "frozen" else [144, 144]
                )
                if grid:
                    schedule = {
                        "frozen": [0, 0, 0],
                        "matched": [144, 0, 0],
                        "int8": [0, 96, 48],
                        "wide": [0, 0, 144],
                    }[name]
                    assert pred["handoffs"] == [schedule, schedule]
                if layers:
                    check_protection(pred, name, layers, layers_grid)
            for field in ["domain", "difficulty", "length", "uid", "gold"]:
                assert pred[field] == key[field]
            assert pred["predicted"] in {None, "A", "B", "C", "D"}
            assert pred["correct"] == int(pred["predicted"] == pred["gold"])
        rows.append(item)

    def summarize(batch):
        ans = {"n": len(batch)}
        for name in ("bf16", *arms):
            k = sum(rec[name]["correct"] for rec in batch)
            ans[name] = {
                "correct": k,
                "pct": k * 100 / len(batch),
                "unparsed": sum(rec[name]["predicted"] is None for rec in batch),
            }
        return ans

    out = summarize(rows)
    for group in ("length", "difficulty", "domain"):
        out[group] = {
            g: summarize([rec for rec in rows if rec["bf16"][group] == g])
            for g in sorted({rec["bf16"][group] for rec in rows})
        }
    names = ["bf16"] + arms
    for j, name in enumerate(names):
        for ref in names[:j]:
            out[f"{name}_minus_{ref}_pp"] = qa_comparison(
                [x[ref] for x in rows], [x[name] for x in rows]
            )
    common = [x for x in rows if all(x[k]["predicted"] for k in names)]
    out["all_parsed_diagnostic"] = summarize(common) if common else {"n": 0}
    return out


def text_results(bf, d, metadata):
    """Score exactly one independent 128-token tail after every distinct 32K context."""
    from statistics import fmean

    from continuation import FORMAT, PROMPT, TAIL
    from longbench import DATA

    setup_check(bf["setup"])
    setup_check(d["config"])
    assert bf["completed"] and d["retrieval_completed"] and not d["samples"]
    assert d["physical_devices"] == bf["physical_devices"]
    assert d["pv"]["benchmark"] == metadata["format"] == FORMAT
    assert metadata["data"] == DATA
    docs = metadata["rows"]
    n = len(docs)
    assert n > 1 and n + sum(metadata["skipped"].values()) == 503
    assert all(row["tokens"] >= PROMPT + TAIL for row in docs)
    assert (
        n
        == len({row["prompt"] for row in docs})
        == len(bf["retrieval"])
        == len(d["retrieval"])
    )
    assert d["pv"]["recall"] == [0, n]
    grid = d["pv"].get("score_grid", False)
    if grid:
        arms = ["frozen", "matched", "int8", "wide"]
        assert d["pv"]["control_sha"] == F16 and "float_layers" not in d["pv"]
    else:
        arms = ["frozen", "inner16", "int8", "guard"]
        layers = d["pv"]["float_layers"]
        assert layers == guard_policy.checked(d["pv"])
    layers_grid = scoring_grid([d])
    if layers_grid:
        arms = list(guard_policy.GRID)
    arms = trial_arms([d]) or arms
    orders = list(permutations(arms))
    scored = {k: [] for k in ["bf16"] + arms}
    for i, key in enumerate(docs):
        x = bf["retrieval"][i]
        y = d["retrieval"][i]
        assert x["case"] == y["case"] == i
        assert x["input_token_sha256"] == y["input_token_sha256"] == key["prompt"]
        assert tuple(y["order"]) == orders[i % len(orders)]
        for name, out in scored.items():
            result = (x if name == "bf16" else y)[name]
            assert result["replaced"] == [TAIL, TAIL]
            assert result["n"] == TAIL and 0 <= result["correct"] <= TAIL
            assert key["target"] == result["output_token_sha256"]
            assert len(result["nll_by_32"]) == 4
            assert min(result["nll_by_32"]) >= -1e-9
            assert math.isclose(fmean(result["nll_by_32"]), result["nll"], abs_tol=1e-8)
            if name != "bf16":
                assert result["graph_replays"] == TAIL - 1
                assert (
                    result["calls"] == [0, 0]
                    if name == "frozen"
                    else result["calls"] == [144, 144]
                )
                if grid:
                    counts = {
                        "frozen": [0, 0, 0],
                        "matched": [144, 0, 0],
                        "int8": [0, 96, 48],
                        "wide": [0, 0, 144],
                    }[name]
                    assert result["handoffs"] == [counts, counts]
                else:
                    check_protection(result, name, layers, layers_grid)
            out.append(result)
    report = {"n": n, "tokens": n * TAIL, "skipped": metadata["skipped"]}
    for name, rows in scored.items():
        loss = fmean(row["nll"] for row in rows)
        matches = sum(row["correct"] for row in rows)
        report[name] = {
            "nll": loss,
            "perplexity": math.exp(loss),
            "correct": matches,
            "accuracy_pct": 100 * matches / (n * TAIL),
            "nll_by_32": [fmean(row["nll_by_32"][i] for row in rows) for i in range(4)],
        }
    pairs = [
        ("int8", "frozen"),
        ("guard", "frozen"),
        ("inner16", "frozen"),
        ("frozen", "bf16"),
        ("int8", "bf16"),
        ("guard", "bf16"),
        ("int8", "inner16"),
        ("guard", "int8"),
    ]
    if grid:
        pairs = [
            ("frozen", "bf16"),
            ("matched", "bf16"),
            ("int8", "bf16"),
            ("wide", "bf16"),
            ("matched", "frozen"),
            ("int8", "frozen"),
            ("wide", "int8"),
            ("wide", "matched"),
        ]
    if layers_grid or "trial" in arms:
        all_arms = ["bf16", *arms]
        pairs = [(a, b) for i, a in enumerate(all_arms) for b in all_arms[:i]]
    for left, right in pairs:
        a, b = scored[left], scored[right]
        delta = paired([x["nll"] for x in a], [x["nll"] for x in b], stat=fmean)
        ac = paired(
            [100 * x["correct"] / TAIL for x in a],
            [100 * x["correct"] / TAIL for x in b],
            stat=fmean,
        )
        report[left + "_minus_" + right] = {
            "nll": delta,
            "perplexity_change_pct": 100 * math.expm1(delta["delta"]),
            "perplexity_change_ci95_pct": [100 * math.expm1(v) for v in delta["ci95"]],
            "accuracy_pp": ac,
        }
    return report


if __name__ == "__main__":
    main()
