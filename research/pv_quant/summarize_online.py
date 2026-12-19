"""Validate T150 PV runs from JSON-lines or requests.json, without accelerator libraries."""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

if __package__:
    from .holdout import ADDITIONAL, CODE_NAMES
    from .pv_policy import CONTEXTS, LONG_RISK, MID_RISK, PLANS, POLICY, resolve
else:
    from holdout import ADDITIONAL, CODE_NAMES
    from pv_policy import CONTEXTS, LONG_RISK, MID_RISK, PLANS, POLICY, resolve

REF_SHA = "fc8c0c4a87b249b765bc86150ae16e4d14edaf24b30c662dbe849b568788aa6d"
FIRST = {(8192, k, l) for k in range(2) for l in range(48)}
MID = {(16384, k, l) for k in range(2) for l in range(48)}
GRID = {(n, k, l) for n in (24576, 32768) for k in range(2) for l in range(48)}
METRICS = ("prefill_s", "decode_s", "wall_s")


def read(path):
    text = path.read_text(encoding="utf-8-sig").strip()
    try:
        rows = [json.loads(text)]
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in text.splitlines() if l.startswith("{")]
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


def pct(x):
    return round(100 * x, 7)


def med(seq):
    return round(st.median(seq), 7)


def grid(rows, keys):
    d = {tuple(x[k] for k in keys): x for x in rows}
    assert len(rows) == len(d) and set(d) in (
        FIRST,
        GRID,
        MID,
        FIRST | MID,
        GRID | MID,
        GRID | MID | FIRST,
    )
    return d


def pooled(a, b):
    return pct(math.sqrt(sum(a) / sum(b)))


def replay(rows):
    grid(rows, ("context", "rank", "layer"))
    out = {}
    names = list(rows[0]["metrics"])
    assert "bf" in names
    for n in sorted({x["context"] for x in rows}):
        data = [x["metrics"] for x in rows if x["context"] == n]
        assert all(list(d) == names for d in data)
        table = {}
        for name in names:
            sub = [d[name] for d in data]
            times = [v["median_ms"] for v in sub]
            assert all(
                t > 0 and math.isclose(t, st.median(v["ms"])) and v["reruns"] == 0
                for t, v in zip(times, sub)
            )
            assert all(v.get("mismatch", 0) == 0 for v in sub)
            assert all(
                math.isclose(v["full_vs_bf"], math.sqrt(v["error_sq"] / v["ref_sq"]))
                for v in sub
            )
            speeds = [d["bf"]["median_ms"] / t for t, d in zip(times, data)]
            reg = sorted({v["regs"] for v in sub})
            spill = sorted({v["spills"] for v in sub})
            layer_ms = {
                layer: st.mean(
                    x["metrics"][name]["median_ms"]
                    for x in rows
                    if x["context"] == n and x["layer"] == layer
                )
                for layer in range(48)
            }
            per_layer = [round(layer_ms[i], 6) for i in range(48)]
            (shared,) = {v["shared"] for v in sub}
            (nrep,) = {len(v["ms"]) for v in sub}
            hashes = sorted({v["cubin_sha256"] for v in sub})
            table[name] = {
                "n": len(sub),
                "repetitions": nrep,
                "ms": med(times),
                "mean_ms": round(st.mean(times), 7),
                "early_mean_ms": round(st.mean(per_layer[:42]), 7),
                "late_mean_ms": round(st.mean(per_layer[42:]), 7),
                "early_vs_late_cut": 42,
                "ratio_of_summed_times": round(
                    sum(x["bf"]["median_ms"] for x in data) / sum(times), 7
                ),
                "faster_fixtures": sum(r > 1.0 for r in speeds),
                "ms_by_layer_average_rank": per_layer,
                "main_ms": med(v["main"] for v in sub),
                "prep_ms": med(v["prep"] for v in sub),
                "speedup": med(speeds),
                "min_speedup": round(min(speeds), 6),
                "n_regs": reg,
                "spills": spill,
                "shared_bytes": shared,
                "reruns": 0,
                "drift_bf_pct_median": pct(st.median(v["full_vs_bf"] for v in sub)),
                "drift_bf_pct_max": pct(max(v["full_vs_bf"] for v in sub)),
                "drift_bf_pct_pooled": pooled(
                    [v["error_sq"] for v in sub], [v["ref_sq"] for v in sub]
                ),
                "bitwise_check": "pass" if "mismatch" in sub[0] else None,
                "cubin_sha256": hashes,
            }
        out[n] = table
    return out


def verify(rows):
    grid(rows, ("n", "r", "l"))
    (arm,) = {x["arm"] for x in rows}
    assert all(x["all_impl"][0] < 0.01 for x in rows)
    if any("live_hash_matched" in x for x in rows):
        assert all(x.get("live_hash_matched") is True for x in rows)

    def stats(a):
        result = {
            "count": len(a),
            "bitwise_equal_to_frozen": sum(x["vs_bf"][1] == 0 for x in a),
            "lower_error_than_frozen": sum(
                x["all_float"][0] < x["bf_float"][0] for x in a
            ),
        }
        for name in ("all_impl", "vs_bf", "all_float", "bf_float"):
            v = [x[name][0] for x in a]
            assert all(
                math.isclose(z, math.sqrt(x[name][1] / x[name][2]))
                for z, x in zip(v, a)
            )
            worst = a[v.index(max(v))]
            result[name] = {
                "error_sq": sum(x[name][1] for x in a),
                "reference_sq": sum(x[name][2] for x in a),
                "median_pct": pct(st.median(v)),
                "max_pct": pct(max(v)),
                "worst": [worst[k] for k in ("n", "r", "l")],
                "pooled_pct": pooled([x[name][1] for x in a], [x[name][2] for x in a]),
            }
        return result

    return {
        "arm": arm,
        "live_output_hash_matches": sum(bool(x.get("live_hash_matched")) for x in rows),
        "overall": stats(rows),
        "by_context": {
            n: stats([x for x in rows if x["n"] == n])
            for n in sorted({x["n"] for x in rows})
        },
        "first_42_by_context": {
            n: stats([x for x in rows if x["n"] == n and x["l"] < 42])
            for n in sorted({x["n"] for x in rows})
        },
        "last_6_by_context": {
            n: stats([x for x in rows if x["n"] == n and x["l"] >= 42])
            for n in sorted({x["n"] for x in rows})
        },
        "cubin_sha256": sorted({x["cubin_sha256"] for x in rows}),
    }


def ablation(rows):
    idx = {(x["n"], x["r"], x["l"]) for x in rows}
    assert idx == {v for v in GRID if v[0] == 32768} and len(rows) == 96
    keys = set(rows[0]["sse"])
    assert keys == {
        "output_only",
        "bf16_p",
        "bf16_v",
        "bf16_both",
        "fp16_pages",
        "edge_only",
        "edge_bf16",
        "nearest",
        "shifted",
        "compensated",
    }
    for x in rows:
        assert x["suffix"] == (2 if x["l"] < 42 else 16) and x["norm"] > 0
        assert set(x["sse"]) == keys and all(
            len(e) == 2 and min(e) >= 0 for e in x["sse"].values()
        )
        assert x["sse"]["output_only"][0] == 0

    def group(data):
        return {
            "count": len(data),
            "cases": {
                key: {
                    name: pooled(
                        [x["sse"][key][i] for x in data], [x["norm"] for x in data]
                    )
                    for i, name in enumerate(
                        ("before_write_pct", "after_bf16_write_pct")
                    )
                }
                for key in sorted(keys)
            },
        }

    return {
        "overall": group(rows),
        "first42": group([x for x in rows if x["l"] < 42]),
        "last6": group([x for x in rows if x["l"] >= 42]),
        "layer45": group([x for x in rows if x["l"] == 45]),
    }


def boundary(rows):
    assert len(rows) == 2 and {d["stress"] for d in rows} == {False, True}
    for d in rows:
        assert d["context"] == 32768
        assert (
            d["checks"]["fp16_baseline_matches_reference"]
            and d["checks"]["low_bit_full_relative_l2"] < 0.01
        )
        for k, g in d["guards"].items():
            assert g == {
                "tiles": 256,
                "rerun_tiles": 256 if d["stress"] and k != "fixed" else 0,
            }
            if k != "frozen":
                assert d["metrics"][k]["impl"] < 0.01
                if d["stress"] and k != "fixed":
                    assert d["metrics"][k]["vs_bf"] == 0
        chain = d.get("policy_replay", {})
        for m in chain.values():
            assert not d["stress"] and sum(m["hits"].values()) == 48
            assert set(m["hits"]) <= d["metrics"].keys()
            assert len(m["runs_48_ms"]) == 7 and min(m["runs_48_ms"]) > 0
            assert math.isclose(m["per_call_ms"], st.median(m["runs_48_ms"]) / 48)
            for ref in ("ixformer", "frozen"):
                assert math.isclose(
                    m[f"vs_{ref}"], chain[ref]["per_call_ms"] / m["per_call_ms"]
                )
        for v in d["metrics"].values():
            assert len(v["events"]) == 17 and st.median(v["events"]) == v["ms"]
    return rows


def layout(rows):
    index = {(x["arm"], x["context"], x["rank"], x["layer"]) for x in rows}
    assert len(rows) == len(index)
    for a in {x["arm"] for x in rows}:
        assert {x["context"] for x in rows if x["arm"] == a} == {
            8192,
            16384,
            24576,
            32768,
        }
    for x in rows:
        assert len(x["layouts"]) == 3
        assert {z["layout"] for z in x["layouts"]} == {
            "compact",
            "first_high",
            "last_high",
        }
        for z in x["layouts"]:
            assert z["max_id"] == (
                x["context"] // 128 - 1 if z["layout"] == "compact" else 257
            )
            assert z["mismatches"] == 0
    return rows


def causal(rows):
    for x in rows:
        assert x["permutation_exact"]
        assert {row["cut"] for row in x["cuts"]} == {128, 4107}
        assert all(
            row["prefix_mismatches"] == 0 and row["suffix_changes"] > 0
            for row in x["cuts"]
        )
    assert len({(x["arm"], x["context"], x["rank"], x["layer"]) for x in rows}) == len(
        rows
    )
    return rows


def range_checks(rows):
    seen = set()
    for rec in rows:
        q = (rec["arm"], rec["layer"], rec["rank"], rec["context"])
        assert q not in seen
        seen.add(q)
        assert rec["tier"] == resolve(q[0], q[1], q[3])
        assert rec["flagged"] == [21, 252] and rec["hole_fallback"] == 256
        assert rec["clean_restored"] and 0 <= rec["uniform_l2"] < 0.01
    return rows


def validate_model(d):
    assert d["completed"] and not d["profiler"]
    assert d["input_tokens"] == 32768 and d["output_tokens"] == 128
    assert d["effective_graph"] == "FULL_DECODE_ONLY"
    settings = {
        "dtype": "bfloat16",
        "max_num_batched_tokens": 8192,
        "block_size": 128,
        "tensor_parallel_size": 2,
        "max_num_seqs": 1,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "enforce_eager": False,
    }
    assert all(d["options"][k] == v for k, v in settings.items())
    assert d["effective_kv_blocks"] == 258
    binaries = {}
    assert d["attention"] == ("prefill-decode" if d["arm"] == "bf16" else "triton")
    for s in d["samples"]:
        assert sorted(w["rank"] for w in s["workers"]) == [0, 1]
        for w in s["workers"]:
            count = "observed" if d.get("forced_tokens") == 0 else "replaced"
            assert w["graph_replays"] == 127 and w[count] == 128
            if d["arm"] == "bf16":
                assert "pv_trial" not in w
                continue
            assert w["prefill_source_sha256"] == REF_SHA
            guard = w["prefill_domain_guard"]
            pv = w["pv_trial"]
            assert pv["arm"] == s["arm"]
            expected_contexts = {"24576", "32768"}
            if s["arm"] in ("frozen", "repeat"):
                assert not pv["calls"] and not pv["kernels"]
                needed = {n: 48 for n in expected_contexts}
            else:
                if s["arm"].startswith("full_"):
                    expected_contexts.add("8192")
                if s["arm"].startswith(("from16_", "full_")):
                    expected_contexts.add("16384")
                assert pv["calls"] == dict.fromkeys(expected_contexts, 48)
                if "verified_layer_names" in pv:
                    assert pv["verified_layer_names"] == pv["calls"]
                core = s["arm"].removeprefix("from16_").removeprefix("full_")
                needed = dict.fromkeys(expected_contexts, 48)
                expected_hits = defaultdict(int)
                expected_binaries = set()
                for n in expected_contexts:
                    for layer in range(48):
                        tier = resolve(core, layer, int(n))
                        expected_hits[f"{tier}_{n}"] += 1
                        suffix = "_" + tier if core in POLICY else ""
                        expected_binaries.add(
                            s["arm"] + "_" + n + "_torch.bfloat16" + suffix
                        )
                assert pv["physical"] == dict(expected_hits)
                assert set(pv["kernels"]) == expected_binaries
                trial_id = (s["arm"], w["rank"])
                assert binaries.setdefault(trial_id, pv["kernels"]) == pv["kernels"]
                for stats in pv["kernels"].values():
                    assert stats["n_regs"] > 0 and stats["shared"] == 65536
                    assert len(stats["hash"]) == 64
            assert guard == {
                n: {"calls": v, "tiles": v * 256, "rerun_tiles": 0}
                for n, v in needed.items()
            }


def model(rows):
    (d,) = rows
    validate_model(d)
    assert not d.get("diagnostic_only")
    samples = defaultdict(list)
    arms = list(d.get("arm_medians", {"bf16": d["median"]}))
    assert len(d["warmup"]) == len(arms)
    for i, s in enumerate(d["samples"]):
        if d.get("order_design") == "williams4":
            assert len(arms) == 4 and len(d["samples"]) % 16 == 0
            order = [arms[(j + i // 4) % 4] for j in (0, 1, 3, 2)]
        else:
            assert "order_design" not in d
            order = arms if (i // len(arms)) % 2 == 0 else arms[::-1]
        a = s.get("arm", "bf16")
        assert a == order[i % len(arms)] and s["round"] == i
        assert s["output_token_sha256"] == d["output_token_sha256"]
        samples[a].append([s[k] for k in METRICS])
    out = {}
    first = arms[0]
    for a, t in samples.items():
        assert len(t) == len(samples[first]) >= 4
        m = [st.median(x) for x in zip(*t)]
        expected = d["arm_medians"][a] if "arm_medians" in d else d["median"]
        assert all(x == expected[k] for k, x in zip(METRICS, m))
        entry = {"median_s": dict(zip(METRICS, m)), "samples_s": t}
        if a != first:
            implementation = next(
                s["workers"][0]["pv_trial"] for s in d["samples"] if s["arm"] == a
            )
            per_rank = next(s["workers"] for s in d["samples"] if s["arm"] == a)
            entry["kernel_hashes_by_rank"] = {
                w["rank"]: {
                    key: x["hash"] for key, x in w["pv_trial"]["kernels"].items()
                }
                for w in per_rank
            }
            entry["calls_per_rank"] = implementation["calls"]
            entry["verified_layer_names_per_rank"] = implementation.get(
                "verified_layer_names"
            )
            entry["physical_calls_per_rank"] = implementation.get("physical")
            pairs = [
                [1000 * (x - y) for x, y in zip(b, c)]
                for b, c in zip(samples[first], t)
            ]
            entry["median_paired_saving_ms"] = [med(g) for g in zip(*pairs)]
            entry["faster_pairs"] = [sum(n > 0 for n in g) for g in zip(*pairs)]
            entry["kernels"] = next(
                s["workers"][0]["pv_trial"]["kernels"]
                for s in d["samples"]
                if s.get("arm") == a
            )
        out[a] = entry
    return {
        "order_design": d.get("order_design", "alternating"),
        "input_token_sha256": d["input_token_sha256"],
        "output_token_sha256": d["output_token_sha256"],
        "vllm": d["vllm"],
        "graph": d["effective_graph"],
        "settings": d["options"],
        "attention": d["attention"],
        "quantized_backend": d["quantized_backend"],
        "graph_replays_per_rank": 127,
        "rank_count": 2,
        "effective_kv_blocks": d["effective_kv_blocks"],
        "fixed_output_tokens": 128,
        "input_tokens": 32768,
        "metrics": METRICS,
        "arms": out,
    }


def diagnostic(rows):
    (d,) = rows
    validate_model(d)
    assert d["diagnostic_only"]
    records = defaultdict(dict)
    for s in d["samples"]:
        name = s["prompt"]
        a = s["arm"]
        assert a not in records[name]
        v, w = (x["distances"] for x in s["workers"])
        assert v == w and v["steps"] == 128
        if a == "teacher" or (
            a in ("frozen", "repeat") and d.get("quality_reference") != "bf16"
        ):
            assert v["top1_agree"] == 128 and v["tv_max"] == 0
        records[name][a] = v
        assert all(
            len({x[k] for x in d["samples"] if x["prompt"] == name}) == 1
            for k in ("input_token_sha256", "output_token_sha256")
        )
    assert set(records) in (
        {"archive", "records", "sql"},
        {"archive", "records", "sql", "source"},
        set(ADDITIONAL),
        set(CODE_NAMES),
    )
    arms = next(iter(records.values()))
    assert all(set(x) == set(arms) for x in records.values())
    if "repeat" in arms:
        assert all(x["frozen"] == x["repeat"] for x in records.values())
    for a, b in (("full_long", "full_pilot"), ("full_early45", "full_pilot45")):
        if a in arms and b in arms:
            assert all(x[a] == x[b] for x in records.values())
    summary = {}
    for a in arms:
        t = [x[a] for x in records.values()]
        summary[a] = {
            "steps": sum(x["steps"] for x in t),
            "top1_agree": sum(x["top1_agree"] for x in t),
            "mean_kl": st.mean(x["kl_mean"] for x in t),
            "mean_tv": st.mean(x["tv_mean"] for x in t),
        }
        if set(records) == set(CODE_NAMES):
            assert all(
                v["nll_sum"] >= 0
                and v["nll_sum"] + 1e-3 >= (v["steps"] - v["target_top1"]) * math.log(2)
                and math.isfinite(v["nll_sum"])
                and 0 <= v["target_top1"] <= 128
                for v in t
            )
            nll = sum(v["nll_sum"] for v in t) / summary[a]["steps"]
            summary[a].update(
                nll_per_token=nll,
                ppl=math.exp(nll),
                target_top1=sum(v["target_top1"] for v in t),
            )
    return {
        "reference": d.get("quality_reference", "frozen"),
        "prompts": records,
        "summary": summary,
        "token_hashes": {
            s["prompt"]: [s["input_token_sha256"], s["output_token_sha256"]]
            for s in d["samples"]
        },
    }


def grouped_verify(data):
    """Pool squared errors by reference energy. Never average layer percentages."""
    complete = defaultdict(dict)
    names = {"archive", "records", "sql", "source"}
    for k, v in data.items():
        name = k.rsplit("_", 1)[-1]
        if name in names and v["overall"]["count"] == 384:
            assert name not in complete[v["arm"]]
            complete[v["arm"]][name] = v

    def join(values):
        out = {"count": sum(v["count"] for v in values)}
        for key in ("bitwise_equal_to_frozen", "lower_error_than_frozen"):
            out[key] = sum(v[key] for v in values)
        for key in ("all_impl", "vs_bf", "bf_float", "all_float"):
            out[key] = {
                "pooled_pct": pooled(
                    [v[key]["error_sq"] for v in values],
                    [v[key]["reference_sq"] for v in values],
                ),
                "max_pct": max(v[key]["max_pct"] for v in values),
            }
        return out

    groups = {}
    for k, a in complete.items():
        if set(a) != names:
            continue
        groups[k] = {"overall": join([v["overall"] for v in a.values()])}
        for section in ("by_context", "first_42_by_context", "last_6_by_context"):
            groups[k][section] = {
                n: join([v[section][n] for v in a.values()]) for n in CONTEXTS
            }
    return groups


def weighted_coverage(arm):
    # Count Q512 x K128 matrix tiles, including the masked last page of each row.
    rows = {}
    for n, tiers in zip(CONTEXTS, POLICY[arm], strict=True):
        stops = range(n // 128 - 64, n // 128)
        mixed = sum(t in PLANS and not PLANS[t].float_interior for t in tiers)
        low = sum(
            max(0, j + 1 - PLANS[t].prefix - PLANS[t].suffix)
            for t in tiers
            if t in PLANS and not PLANS[t].float_interior
            for j in stops
        )
        total = sum(j + 1 for j in stops) * 48
        # Two 64-token query CTAs per 128-token page.
        low *= 2
        total *= 2
        rows[n] = {
            "mixed_layers": mixed,
            "tile_fraction_pct": pct(low / total),
            "int8_tiles_per_kv_head": low,
            "total_tiles_per_kv_head": total,
        }
    return {
        "by_context": rows,
        "calls_per_rank": sum(z["mixed_layers"] for z in rows.values()),
        "int8_pct": pct(
            sum(z["int8_tiles_per_kv_head"] for z in rows.values())
            / sum(z["total_tiles_per_kv_head"] for z in rows.values())
        ),
    }


def paired_distribution(a, b):
    """Uncertainty for paired *prompts*. A token never counts as an independent trial."""
    import random

    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Invalid paired sequence")
    d = [x - y for x, y in zip(a, b, strict=True)]
    count = len(d)
    rng = random.Random(6014902)
    # Use the same bootstrap indices per column for equal-sized blocks.
    diffs = sorted(
        math.fsum(d[rng.randrange(count)] for _ in d) / count for _ in range(5000)
    )
    return {
        "n": count,
        "mean_delta": math.fsum(d) / count,
        "smaller": sum(x < 0 for x in d),
        "larger": sum(x > 0 for x in d),
        "equal": sum(x == 0 for x in d),
        "prompt_bootstrap_95": [diffs[124], diffs[4874]],
    }


def cpu_spot(rows):
    grid(rows, ("n", "r", "l"))
    (arm,) = {x["arm"] for x in rows}
    assert all(x["q"] == 18 and resolve(arm, x["l"], x["n"]) == x["tier"] for x in rows)
    assert all(x["impl"][0] < 0.01 for x in rows)

    def stats(data):
        out = {"count": len(data), "positions": len(data) * 18}
        for k in ("impl", "vs_ideal", "simulated_frozen"):
            assert all(
                math.isclose(t[k][0], math.sqrt(t[k][1] / t[k][2])) for t in data
            )
            out[k] = {
                "pooled_pct": pooled([t[k][1] for t in data], [t[k][2] for t in data]),
                "max_pct": pct(max(t[k][0] for t in data)),
            }
        return out

    return {
        "arm": arm,
        "overall": stats(rows),
        "by_context": {n: stats([x for x in rows if x["n"] == n]) for n in CONTEXTS},
    }


def cpu_audit(rows):
    (entry,) = rows
    assert entry["samples"] == 24 and entry["token_count"] == 3072
    assert entry["max_nll_sum_delta"] < 1.0e-5
    assert math.isclose(math.exp(entry["nll_per_token"]), entry["ppl"])
    return entry


def teacher_variation(rows):
    assert len(rows) == 24 and {x["prompt"] for x in rows} == set(range(24))
    assert all(x["steps"] == 128 and 0 <= x["top1_agree"] <= 128 for x in rows)
    return {
        "steps": 3072,
        "top1_agree": sum(x["top1_agree"] for x in rows),
        "mean_kl": st.mean(x["kl_mean"] for x in rows),
        "mean_tv": st.mean(x["tv_mean"] for x in rows),
        "mean_nll_delta": st.mean(x["nll_diff"] for x in rows),
        "pairs": rows,
    }


def paired_performance(a, first):
    assert len(a) == len(first)
    out = {}
    for i, k in enumerate(METRICS):
        delta = [(x[i] - y[i]) * 1000 for x, y in zip(first, a, strict=True)]
        out[k] = {
            "median_saved_ms": med(delta),
            "min_saved_ms": min(delta),
            "max_saved_ms": max(delta),
            "wins": sum(x > 0 for x in delta),
            "n": len(delta),
        }
    return out


def enrich(result):
    for item in result.get("model", {}).values():
        arms = item["arms"]
        for a in arms:
            if a.startswith("full_"):
                arms[a]["pairwise_savings"] = {
                    ref: paired_performance(
                        arms[a]["samples_s"], arms[ref]["samples_s"]
                    )
                    for ref in (
                        "frozen",
                        "full_guarded",
                        "full_edges",
                        "full_windowbf",
                        "full_fixed",
                        "full_pilot",
                        "full_wide",
                    )
                    + (("full_wide45",) if a in ("full_select", "full_reserve") else ())
                    if ref in arms and ref != a
                }
    for entry in result.get("diagnostic", {}).values():
        if "frozen" not in entry["summary"]:
            continue
        for a, v in entry["summary"].items():
            if a in ("frozen", "repeat"):
                continue
            vals = {}
            for metric in (
                "kl_mean",
                "tv_mean",
                "nll_sum",
                "target_top1",
                "top1_agree",
            ):
                x = list(entry["prompts"].values())
                if metric not in x[0][a]:
                    continue
                divisor = (
                    128 if metric in ("nll_sum", "target_top1", "top1_agree") else 1
                )
                vals[metric] = paired_distribution(
                    [t[a][metric] / divisor for t in x],
                    [t["frozen"][metric] / divisor for t in x],
                )
            v["vs_frozen_by_prompt"] = vals
    if result.get("cpu_audit") and result.get("diagnostic"):
        for entry in result["diagnostic"].values():
            if (
                "teacher" not in entry["summary"]
                or "nll_per_token" not in entry["summary"]["teacher"]
            ):
                continue
            t = entry["summary"]["teacher"]
            assert any(
                math.isclose(t["nll_per_token"], a["nll_per_token"])
                and t["target_top1"] == a["target_top1"]
                for a in result["cpu_audit"].values()
            )


def recall(rows):
    """Natural next tokens on deterministic retrieval prompts. Never a timing arm."""
    (d,) = rows
    assert d["forced_tokens"] == 0 and d["diagnostic_only"].startswith(
        "Greedy retrieval"
    )
    validate_model(d)
    groups = defaultdict(dict)
    inputs = {}
    for s in d["samples"]:
        index = s["case"]
        k = s["arm"]
        score = s["retrieval"]
        pred, gold, pos = (score[n] for n in ("predicted", "gold", "positions"))
        assert index not in groups[k] and not set(METRICS).intersection(s)
        assert len(gold) == len(set(gold)) == 8
        assert all(
            isinstance(v, str) and len(v) == 6 and v.isdigit() for v in pred + gold
        )
        assert sorted(p // 4096 for p in pos) == list(range(8))
        ordered = [i < len(pred) and x == pred[i] for i, x in enumerate(gold)]
        assert ordered == score["ordered"] and score["correct"] == sum(ordered)
        assert score["exact"] == (pred == gold) and score["retrieved"] == len(
            set(gold) & set(pred)
        )
        assert 0 <= score["tokens_before_eos"] <= 128
        meta = [s["input_token_sha256"], gold, pos]
        assert inputs.setdefault(index, meta) == meta
        groups[k][index] = {**score, "token_hash": s["output_token_sha256"]}
    start = d.get("recall_start", 0)
    assert start in (0, 24, 56, 88, 120, 152, 184)
    n = 24 if start == 0 else 32
    assert all(set(g) == set(range(n)) for g in groups.values())
    assert len({v[0] for v in inputs.values()}) == n
    out = {}
    for k, g in groups.items():
        bins = [0] * 8
        for x in g.values():
            for p, correct in zip(x["positions"], x["ordered"], strict=True):
                bins[p // 4096] += int(correct)
        out[k] = {
            "requests": len(g),
            "expected_values": 8 * len(g),
            "ordered_hits": sum(bins),
            "any_order_hits": sum(x["retrieved"] for x in g.values()),
            "all_eight_rows": sum(x["exact"] for x in g.values()),
            "counts_by_4096": bins,
            "same_as_frozen": sum(
                x["token_hash"] == groups["frozen"][i]["token_hash"]
                for i, x in g.items()
            )
            if "frozen" in groups
            else None,
        }
        if k not in ("bf16", "frozen", "repeat"):
            out[k]["ordered_difference"] = paired_distribution(
                [v["correct"] / 8 for v in g.values()],
                [groups["frozen"][i]["correct"] / 8 for i in g],
            )
    return {"start": start, "summary": out, "inputs": inputs, "generations": groups}


def pool_recall(runs):
    """Keep the first 24 separate. Pair by observed input checksum and suite."""
    grouped = defaultdict(dict)
    specs = {}
    for x in runs.values():
        start = x["start"]
        assert specs.setdefault(start, x["inputs"]) == x["inputs"]
        for arm, results in x["generations"].items():
            if arm in grouped[start]:
                raise ValueError(f"Duplicate retrieval group {start}, {arm}")
            grouped[start][arm] = results
    checksums = [vals[0] for bundle in specs.values() for vals in bundle.values()]
    assert len(checksums) == len(set(checksums))
    out = {}
    for key, starts in (
        ("independent", [24, 56, 88]),
        ("all", [0, 24, 56, 88]),
        ("window_test", [120, 152, 184]),
        ("combined_independent", [24, 56, 88, 120, 152, 184]),
    ):
        if not all(s in specs for s in starts):
            continue
        arms = set.intersection(*(set(grouped[s]) for s in starts))
        if not {"frozen", "full_wide45"}.issubset(arms):
            continue

        def join(arm, starts=starts):
            return [grouped[s][arm][i] for s in starts for i in sorted(specs[s])]

        def summarize_arm(pairs):
            return {
                "n": len(pairs),
                "targets": 8 * len(pairs),
                "ordered": sum(x["correct"] for x in pairs),
                "unordered": sum(x["retrieved"] for x in pairs),
                "exact": sum(x["exact"] for x in pairs),
                "no_six_digit_number": sum(not x["predicted"] for x in pairs),
                "count_by_position": [
                    sum(
                        hit
                        for x in pairs
                        for h, hit in zip(x["positions"], x["ordered"], strict=True)
                        if h // 4096 == k
                    )
                    for k in range(8)
                ],
            }

        row = {a: summarize_arm(join(a)) for a in sorted(arms)}
        indices = [(s + i) for s in starts for i in sorted(specs[s])]
        row["by_template"] = {}
        for idx, title in enumerate(("table", "zh", "xml")):
            row["by_template"][title] = {
                a: summarize_arm(
                    [x for i, x in zip(indices, join(a), strict=True) if i % 3 == idx]
                )
                for a in sorted(arms)
            }

        def compare(trial, ref, join=join, indices=indices):
            x, y = join(trial), join(ref)
            before = [z["correct"] / 8 for z in y]
            after = [z["correct"] / 8 for z in x]
            return {
                "ordered_delta": paired_distribution(after, before),
                "exact_delta": paired_distribution(
                    [int(z["exact"]) for z in x], [int(z["exact"]) for z in y]
                ),
                "changed_indices": [
                    i for i, v, w in zip(indices, after, before, strict=True) if v != w
                ],
                "improved_values": sum(
                    q and not p
                    for a, b in zip(x, y, strict=True)
                    for q, p in zip(a["ordered"], b["ordered"], strict=True)
                ),
                "lost_values": sum(
                    p and not q
                    for a, b in zip(x, y, strict=True)
                    for q, p in zip(a["ordered"], b["ordered"], strict=True)
                ),
            }

        if key in ("independent", "all"):
            row["paired"] = {
                ref: compare("full_wide45", ref)
                for ref in ("frozen", "bf16")
                if ref in arms
            }
        else:
            row["contrasts"] = {
                trial: {
                    ref: compare(trial, ref)
                    for ref in ("frozen", "bf16", "full_wide45")
                    if trial != ref and ref in arms
                }
                for trial in ("full_wide45", "full_select", "full_reserve")
                if trial in arms
            }
        out[key] = row
    return out


def distribution_audit(groups):
    """Report energy sensitivity next to the pooled headline. No layer is excluded by default."""

    def errors(v):
        def full(k):
            return pooled([x[k][1] for x in v], [x[k][2] for x in v])

        return {
            "n": len(v),
            **{
                label: {
                    "pooled_pct": full(key),
                    "mean_pct": pct(st.mean(x[key][0] for x in v)),
                    "median_pct": pct(st.median(x[key][0] for x in v)),
                    "max_pct": pct(max(x[key][0] for x in v)),
                }
                for key, label in (("bf_float", "frozen"), ("all_float", "candidate"))
            },
            "lower": sum(x["all_float"][0] < x["bf_float"][0] for x in v),
            "unchanged": sum(x["all_float"][0] == x["bf_float"][0] for x in v),
        }

    final = {}
    for arm, by_sample in groups.items():
        if set(by_sample) != {"archive", "records", "sql", "source"}:
            continue
        rows = [item for values in by_sample.values() for item in values]
        assert len(rows) == 1536
        summary = {}
        for n in (*CONTEXTS, None):
            sample = [x for x in rows if n is None or x["n"] == n]
            summary[str(n) if n else "all"] = {
                "all_layers": errors(sample),
                "layer47_energy_pct": pct(
                    sum(x["all_float"][2] for x in sample if x["l"] == 47)
                    / sum(x["all_float"][2] for x in sample)
                ),
                "without_47": errors([x for x in sample if x["l"] != 47]),
                "by_input": {
                    k: errors([x for x in values if n is None or x["n"] == n])
                    for k, values in by_sample.items()
                },
            }
        final[arm] = summary
    return final


def retrieval_repeat(old, repeat):
    """Validate the old request set on a fresh engine without double-counting.

    Historical scores and the first 96 new probes are always preserved.
    The primary frozen comparison here uses the *same engine* as select.
    """
    index = {}
    controls = {}
    historic = {}
    for row in old.values():
        start = row["start"]
        for i, signature in row["inputs"].items():
            k = start + i
            assert index.setdefault(k, signature) == signature
            rec = historic.setdefault(k, {})
            for arm, values in row["generations"].items():
                assert arm not in rec
                rec[arm] = values[i]
    for row in repeat.values():
        assert set(row["generations"]) == {"full_select", "frozen"}
        for i, signature in row["inputs"].items():
            k = row["start"] + i
            assert k < 120 and index[k] == signature and k not in controls
            controls[k] = {arm: seq[i] for arm, seq in row["generations"].items()}
    if set(controls) != set(range(120)) or set(index) != set(range(216)):
        return {}
    assert len({s[0] for s in index.values()}) == 216
    primary = ("bf16", "frozen", "full_wide45", "full_select")
    current = []
    for k in range(216):
        merged = dict(historic[k])
        if k < 120:
            assert "full_select" not in merged
            merged.update(controls[k])
        assert set(primary).issubset(merged)
        current.append(merged)
    ret = {
        "unique_requests": len(index),
        "identical_frozen_output": sum(
            historic[i]["frozen"]["token_hash"] == controls[i]["frozen"]["token_hash"]
            for i in controls
        ),
        "identical_frozen_score": sum(
            historic[i]["frozen"]["ordered"] == controls[i]["frozen"]["ordered"]
            for i in controls
        ),
        "frozen_changed_cases": [
            i
            for i in sorted(controls)
            if historic[i]["frozen"]["token_hash"]
            != controls[i]["frozen"]["token_hash"]
        ],
        "groups": {},
    }
    for label, lo, hi in (
        ("first24", 0, 24),
        ("first96", 24, 120),
        ("earlier120", 0, 120),
        ("new96", 120, 216),
        ("both96", 24, 216),
        ("unique216", 0, 216),
    ):
        samples = current[lo:hi]
        row = {"n": len(samples), "targets": 8 * len(samples)}
        for arm in primary:
            s = [x[arm] for x in samples]
            row[arm] = {
                "ordered": sum(x["correct"] for x in s),
                "unordered": sum(x["retrieved"] for x in s),
                "exact": sum(int(x["exact"]) for x in s),
                "by_format": [
                    sum(z["correct"] for i, z in enumerate(s, lo) if i % 3 == k)
                    for k in range(3)
                ],
                "by_position": [
                    sum(
                        hit
                        for v in s
                        for place, hit in zip(v["positions"], v["ordered"], strict=True)
                        if place // 4096 == j
                    )
                    for j in range(8)
                ],
            }
        row["paired"] = {}
        a = [x["full_select"] for x in samples]
        for ref in ("frozen", "full_wide45", "bf16"):
            b = [x[ref] for x in samples]
            improvement = sum(
                w and not z
                for x, y in zip(a, b, strict=True)
                for w, z in zip(x["ordered"], y["ordered"], strict=True)
            )
            lost = sum(
                z and not w
                for x, y in zip(a, b, strict=True)
                for w, z in zip(x["ordered"], y["ordered"], strict=True)
            )
            assert (
                improvement - lost
                == row["full_select"]["ordered"] - row[ref]["ordered"]
            )
            row["paired"][ref] = {
                "ordered_delta": paired_distribution(
                    [x["correct"] / 8 for x in a], [x["correct"] / 8 for x in b]
                ),
                "recovered": improvement,
                "lost": lost,
                "exact_improved": sum(
                    x["exact"] and not y["exact"] for x, y in zip(a, b, strict=True)
                ),
                "exact_decreased": sum(
                    not x["exact"] and y["exact"] for x, y in zip(a, b, strict=True)
                ),
            }
        ret["groups"][label] = row
    return ret


def retrieval_window_controls(historical, rechecked, controlled):
    """Compare free generation at fixed page boundaries without duplicating prompts.

    Frozen is repeated on every engine. The fixed historical prompt set was
    already scored before these checks; separate the first 120 and newer 96
    and never treat repeated generations as independent samples.
    """
    inputs, prior, new = {}, {}, {}
    for run in historical.values():
        for i, signature in run["inputs"].items():
            k = run["start"] + i
            assert inputs.setdefault(k, signature) == signature
            entry = prior.setdefault(k, {})
            for arm, rows in run["generations"].items():
                assert arm not in entry
                entry[arm] = rows[i]
    # Reuse exactly the same select / frozen pair used in retrieval_repeat.
    for run in rechecked.values():
        assert set(run["generations"]) == {"full_select", "frozen"}
        for i, signature in run["inputs"].items():
            k = run["start"] + i
            assert k < 120 and inputs[k] == signature
            assert "full_select" not in prior[k]
            prior[k].update({a: rows[i] for a, rows in run["generations"].items()})

    for run in controlled.values():
        arms = {"frozen", "full_windowbf"}
        if run["start"] < 120:
            arms.add("full_reserve")
        assert set(run["generations"]) == arms
        for i, signature in run["inputs"].items():
            k = run["start"] + i
            assert k not in new and inputs[k] == signature
            new[k] = {a: rows[i] for a, rows in run["generations"].items()}
    if set(new) != set(range(216)):
        return {"complete": False, "captured": len(new)}
    assert set(prior) == set(new)
    assert len({v[0] for v in inputs.values()}) == 216
    keys = (
        "bf16",
        "frozen",
        "full_windowbf",
        "full_select",
        "full_reserve",
        "full_wide45",
    )
    matched = []
    diff_output, diff_score = [], []
    for k in range(216):
        old, ctrl = prior[k], new[k]
        if old["frozen"]["token_hash"] != ctrl["frozen"]["token_hash"]:
            diff_output.append(k)
        if old["frozen"]["ordered"] != ctrl["frozen"]["ordered"]:
            diff_score.append(k)
        assert k < 120 or "full_reserve" not in ctrl
        combined = {**old, **ctrl}
        matched.append({a: combined[a] for a in keys})

    def compare(group, arm, ref):
        lhs = [x[arm] for x in group]
        rhs = [x[ref] for x in group]
        sides = [
            (m, n)
            for x, y in zip(lhs, rhs, strict=True)
            for m, n in zip(x["ordered"], y["ordered"], strict=True)
        ]
        return {
            "recovered": sum(a and not b for a, b in sides),
            "lost": sum(b and not a for a, b in sides),
            "earlier_termination": sum(
                x["tokens_before_eos"] < y["tokens_before_eos"]
                for x, y in zip(lhs, rhs, strict=True)
            ),
            "identical_128_token_sequence": sum(
                x["token_hash"] == y["token_hash"]
                for x, y in zip(lhs, rhs, strict=True)
            ),
            "ordered_delta": paired_distribution(
                [v["correct"] / 8 for v in lhs], [v["correct"] / 8 for v in rhs]
            ),
        }

    def summarize(lo, hi):
        group = matched[lo:hi]
        per_arm = {}
        for arm in keys:
            entries = [x[arm] for x in group]
            per_arm[arm] = {
                "ordered": sum(x["correct"] for x in entries),
                "unordered": sum(x["retrieved"] for x in entries),
                "exact": sum(int(x["exact"]) for x in entries),
                "by_format": [
                    sum(x["correct"] for i, x in enumerate(entries, lo) if i % 3 == fmt)
                    for fmt in range(3)
                ],
                "by_position": [
                    sum(
                        hit
                        for x in entries
                        for loc, hit in zip(x["positions"], x["ordered"], strict=True)
                        if loc // 4096 == band
                    )
                    for band in range(8)
                ],
                "answer_count_not_eight": sum(
                    len(x["predicted"]) != 8 for x in entries
                ),
            }
        comparisons = {}
        for left, right in (
            ("full_windowbf", "frozen"),
            ("full_select", "full_windowbf"),
            ("full_reserve", "frozen"),
            ("full_reserve", "full_select"),
            ("full_select", "frozen"),
        ):
            v = compare(group, left, right)
            assert (
                v["recovered"] - v["lost"]
                == per_arm[left]["ordered"] - per_arm[right]["ordered"]
            )
            comparisons[left + "_vs_" + right] = v
        # One bit per correct answer, in order frozen / windowbf / select.
        transitions = {f"{i:03b}": 0 for i in range(8)}
        for row in group:
            for hit in zip(
                *(
                    row[k]["ordered"]
                    for k in ("frozen", "full_windowbf", "full_select")
                ),
                strict=True,
            ):
                transitions["".join(str(int(b)) for b in hit)] += 1
        assert sum(transitions.values()) == 8 * len(group)
        return {
            "requests": len(group),
            "targets": 8 * len(group),
            "arms": per_arm,
            "contrasts": comparisons,
            "hit_patterns": transitions,
        }

    return {
        "complete": True,
        "captured": 216,
        "changed_frozen_output": diff_output,
        "changed_frozen_score": diff_score,
        "groups": {
            name: summarize(lo, hi)
            for name, lo, hi in (
                ("earlier120", 0, 120),
                ("new96", 120, 216),
                ("unique216", 0, 216),
            )
        },
    }


def sensitivity_screen(rows):
    """Pilot on two real inputs. Not a complete tensor grid."""
    wanted = {
        (n, rank, layer)
        for n in (16384, 24576, 32768)
        for layer in (MID_RISK if n == 16384 else (*LONG_RISK, 44))
        for rank in (0, 1)
    }
    assert len(rows) == len(wanted) == 44
    assert {(x["n"], x["r"], x["l"]) for x in rows} == wanted
    assert all(x["arm"] == "relay16" and 0 <= x["all_impl"][0] < 0.01 for x in rows)
    return {
        "arm": "relay16",
        "outputs": len(rows),
        "max_impl_pct": pct(max(x["all_impl"][0] for x in rows)),
        "relative_l2_pct_by_layer": {
            str(n): {
                str(layer): pooled(
                    [
                        v["all_float"][1]
                        for v in rows
                        if v["n"] == n and v["l"] == layer
                    ],
                    [
                        v["all_float"][2]
                        for v in rows
                        if v["n"] == n and v["l"] == layer
                    ],
                )
                for layer in sorted({v["l"] for v in rows if v["n"] == n})
            }
            for n in (16384, 24576, 32768)
        },
    }


def scheduling_screen(rows):
    """Exploratory graph checks. Keep every paired event for each actual layer."""
    assert len(rows) == 4
    checks = {}
    for sample in rows:
        data = sample["metrics"]
        group = f"{sample['context']}/{sample['rank']}/{sample['layer']}"
        assert group not in checks and len(data) >= 3
        out = {}
        for k, m in data.items():
            shared = 32768 if k == "bf" and sample["context"] == 16384 else 65536
            assert m["reruns"] == 0 and m["spills"] == 0 and m["shared"] == shared
            assert min(m["ms"]) > 0 and st.median(m["ms"]) == m["median_ms"]
            if k.startswith(("next", "turn")):
                sfx = k.removeprefix("next")
                old = "relay" if k.startswith("turn") or sfx == "2" else "relay" + sfx
                base = data[old]
                assert m["mismatch"] == 0
                assert (
                    m["error_sq"] == base["error_sq"] and m["ref_sq"] == base["ref_sq"]
                )
                assert m["cubin_sha256"] != base["cubin_sha256"]
                assert len(m["ms"]) == len(base["ms"])
                out[k] = {
                    "base": old,
                    "baseline_ms": base["median_ms"],
                    "trial_ms": m["median_ms"],
                    "savings_ms": base["median_ms"] - m["median_ms"],
                    "repetitions": len(m["ms"]),
                }
        assert len(out) in (3, 5)
        checks[group] = out
    return checks


def matched_window_audit(checks):
    """Compare interior precision using the same real projected and quantized input."""
    traces = ("archive", "records", "source", "sql")
    if not all(
        trace in checks.get(arm, {})
        for trace in traces
        for arm in ("select", "windowbf")
    ):
        return {}
    rows = []
    for trace in traces:
        x = grid(checks["select"][trace], ("n", "r", "l"))
        y = grid(checks["windowbf"][trace], ("n", "r", "l"))
        assert x.keys() == y.keys() and len(x) == 384
        for key, a in x.items():
            n, _, layer = key
            b = y[key]
            assert a["bf_float"] == b["bf_float"], (trace, key)
            assert a["all_float"][2] == b["all_float"][2]
            first = resolve("select", layer, n)
            second = resolve("windowbf", layer, n)
            if first == second:
                assert first == "fast"
                assert all(a[k] == b[k] for k in ("all_float", "all_impl", "vs_bf"))
            else:
                i, f = PLANS[first], PLANS[second]
                assert not i.float_interior and f.float_interior
                assert (i.prefix, i.suffix) == (f.prefix, f.suffix)
            rows.append((n, a, b, first != second))
    result = {}
    for ctx in (*CONTEXTS, None):
        part = [item for item in rows if ctx is None or item[0] == ctx]
        values = {}
        for label, idx in [("select", 1), ("windowbf", 2)]:
            values[label] = pooled(
                [r[idx]["all_float"][1] for r in part],
                [r[idx]["all_float"][2] for r in part],
            )
        result[str(ctx) if ctx else "all"] = {
            "total": len(part),
            "changed": sum(a[3] for a in part),
            "better": sum(a[1]["all_float"][0] < a[2]["all_float"][0] for a in part),
            "worse": sum(a[1]["all_float"][0] > a[2]["all_float"][0] for a in part),
            "pooled_pct": values,
        }
    return result


def selection_audit(checks):
    """Trace-level controls. Match original layer, TP rank and context exactly."""
    if "wide45" not in checks:
        return {}
    out = {}
    sets = ("archive", "source", "records", "sql")
    for arm in ("select", "reserve"):
        if arm not in checks or not all(
            s in checks[arm] and s in checks["wide45"] for s in sets
        ):
            continue
        result = {}
        for kind, traces in (
            ("calibration", sets[:2]),
            ("holdout", sets[2:]),
            ("combined", sets),
        ):
            part = {}
            for ctx in (*CONTEXTS, None):
                rows = []
                for trace in traces:
                    before = grid(checks["wide45"][trace], ("n", "r", "l"))
                    after = grid(checks[arm][trace], ("n", "r", "l"))
                    assert before.keys() == after.keys() and len(after) == 384
                    for key, a in before.items():
                        n, _, l = key
                        if ctx and n != ctx:
                            continue
                        b = after[key]
                        changed = resolve("wide45", l, n) != resolve(arm, l, n)
                        if not changed:
                            # Identical mathematical paths, irrespective of JIT hash.
                            for metric in (
                                "bf_float",
                                "all_float",
                                "all_impl",
                                "vs_bf",
                            ):
                                assert a[metric] == b[metric], (arm, trace, key, metric)
                        else:
                            # Online FP16 normalizes by a running maximum, leading
                            # to small differences in the FP32 reduction order.
                            assert math.isclose(
                                a["bf_float"][2], b["bf_float"][2], rel_tol=2e-5
                            )
                            if arm == "select" or n >= 24576:
                                assert a["bf_float"] == b["bf_float"]
                        rows.append((a, b, changed))

                def rel(j, k, rows=rows):
                    return pooled(
                        [row[j][k][1] for row in rows], [row[j][k][2] for row in rows]
                    )

                part[str(ctx) if ctx else "all"] = {
                    "n": len(rows),
                    "frozen_pct": rel(0, "bf_float"),
                    "wide45_pct": rel(0, "all_float"),
                    "candidate_pct": rel(1, "all_float"),
                    "impl_max_pct": pct(max(b["all_impl"][0] for _, b, _ in rows)),
                    "changed_paths": sum(c for _, _, c in rows),
                    "fewer_errors": sum(
                        b["all_float"][0] < a["all_float"][0] for a, b, _ in rows
                    ),
                    "more_errors": sum(
                        b["all_float"][0] > a["all_float"][0] for a, b, _ in rows
                    ),
                    "max_pct": pct(max(b["all_float"][0] for _, b, _ in rows)),
                }
            result[kind] = part
        out[arm] = result
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for evidence validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compact", action="store_true", help="Write a single-line artifact"
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="kind:name=path, e.g. model:ab01=ab01.txt. Join disjoint grids with +",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = defaultdict(dict)
    methods = {
        "recall": recall,
        "repeat_recall": recall,
        "matched_recall": recall,
        "sensitivity": sensitivity_screen,
        "scheduling": scheduling_screen,
        "replay": replay,
        "ablate": ablation,
        "model": model,
        "diagnostic": diagnostic,
        "boundary": boundary,
        "causal": causal,
        "range": range_checks,
        "cpu_audit": cpu_audit,
        "cpu_spot": cpu_spot,
        "teacher_variation": teacher_variation,
        "layout": layout,
        "verify": verify,
    }
    checks = defaultdict(dict)
    for spec in args.runs:
        key, raw = spec.split("=", 1)
        kind, name = key.split(":", 1)
        assert name not in result[kind]
        data = [x for source in raw.split("+") for x in read(Path(source))]
        result[kind][name] = methods[kind](data)
        sample = name.rsplit("_", 1)[-1]
        if (
            kind == "verify"
            and sample in {"archive", "records", "source", "sql"}
            and len(data) == 384
        ):
            arm = data[0]["arm"]
            assert sample not in checks[arm]
            checks[arm][sample] = data
    for field in ("input_token_sha256", "output_token_sha256"):
        assert len({x[field] for x in result.get("model", {}).values()}) <= 1
    diagnostics = result.get("diagnostic", {})
    teachers = [d for d in diagnostics.values() if set(d["summary"]) == {"teacher"}]
    for original in teachers:
        assert original["reference"] == "bf16"
    if teachers:
        for row in diagnostics.values():
            if row["reference"] == "bf16":
                assert any(t["token_hashes"] == row["token_hashes"] for t in teachers)
    if result.get("verify"):
        result["pooled"] = grouped_verify(result["verify"])
        result["distribution_audit"] = distribution_audit(checks)
        direct = matched_window_audit(checks)
        if direct:
            result["paired_interior"] = direct
        windows = selection_audit(checks)
        if windows:
            result["selection_audit"] = windows
    if result.get("model"):
        arms = {
            k.removeprefix("full_")
            for m in result["model"].values()
            for k in m["arms"]
            if k.startswith("full_")
        }
        result["pv_tile_coverage"] = {
            name: weighted_coverage(name) for name in sorted(arms)
        }
    if result.get("recall"):
        result["retrieval_summary"] = pool_recall(result["recall"])
        if result.get("repeat_recall"):
            result["retrieval_recheck"] = retrieval_repeat(
                result["recall"], result["repeat_recall"]
            )
    if result.get("matched_recall"):
        result["retrieval_control"] = retrieval_window_controls(
            result["recall"], result["repeat_recall"], result["matched_recall"]
        )
    enrich(result)
    args.out.write_text(
        json.dumps(
            result,
            indent=None if args.compact else 2,
            separators=(",", ":") if args.compact else None,
            allow_nan=False,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
