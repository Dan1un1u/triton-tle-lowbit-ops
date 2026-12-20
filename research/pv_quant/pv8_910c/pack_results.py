"""Reduce raw reports to portable tables. This script never reads prompts or tensors."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median

from summarize import F16, S8, accuracy, dispatch_id, model, panel, standalone

CTX = (16384, 24576, 32768)
METRICS = (
    "contract",
    "vs_c8",
    "fixed",
    "full",
    "archive_full",
    "qk_only",
    "vs_ideal_mixed",
)
KEYS = {(r, l, c) for r in range(2) for l in range(48) for c in CTX}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(folder, name, items):
    with (folder / name).open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def key(v):
    return v["rank"], v["layer"], v["context"]


def bins(d):
    return {16384: d["pv"]["mid_sha"], 24576: d["pv"]["sha"], 32768: d["pv"]["sha"]}


def graph(a, files, out):
    table = []
    future = []
    for ctx, f, ref in [(16384, a.mid, a.mid_check), (32768, a.tail, a.tail_check)]:
        d = read(f)
        src = d["sha256"]
        base = "f16" if ctx == 16384 else "s8"
        assert src[base] == (F16 if ctx == 16384 else S8)
        assert src["pv8"] == files[ctx]
        assert d["config"]["board"] == out["board"]
        assert d["config"]["mid"] == (ctx == 16384)
        assert d["config"]["center_sha256"] == out["center_sha256"]
        verified = standalone(d)
        by_rank = {t["rank"]: t for t in read(ref)}
        assert len(by_rank) == 2
        for rank in range(2):
            data = d["ranks"][str(rank)]
            meta = verified["ranks"][str(rank)]
            oracle = by_rank[rank]
            assert (
                oracle["ctx"] == ctx
                and len(oracle["heads"]) == 16
                and oracle["rows"] == 8192
            )
            assert (
                abs(oracle["metrics"][f"pv8/{base}"]["l2"] - data["stats"]["pv8"]["l2"])
                < 1e-6
            )
            assert data["recovered"]
            for entry in data["future"]:
                future.append(dict(context=ctx, rank=rank, **entry))
            out["op"].append(
                {
                    "rank": rank,
                    "context": ctx,
                    "qkv_sha256": meta["qkv_sha256"],
                    "guard_rejections": meta["guard_rejections"],
                    "l2_c8": data["stats"]["pv8"]["l2"],
                    "l2_oracle": oracle["metrics"]["pv8/contract"]["l2"],
                    "measures": {k: v["l2"] for k, v in oracle["metrics"].items()},
                    "qcode_mismatches": oracle["qcode_mismatches"],
                    "profiles": meta.get("profiles", {}),
                }
            )
            for b in ("times", "ready"):
                groups = data[b]
                for i, (frozen, candidate) in enumerate(
                    zip(groups[base], groups["pv8"])
                ):
                    table.append(
                        {
                            "context": ctx,
                            "rank": rank,
                            "boundary": "update" if b == "times" else "ready",
                            "sample": i,
                            "c8_ms": frozen,
                            "pv8_ms": candidate,
                            "cann_ms": groups["cann"][i] if "cann" in groups else "",
                        }
                    )
    save(a.out, "graph.csv", table)
    save(a.out, "causal.csv", future)


def full_model(d, a):
    result = model(d)
    assert result["control"] == "frozen" and result["skip_v_expand"]
    assert d["config"]["prefill_chunk"] == 32768
    assert result["contexts"] == list(CTX)
    assert d["prefill_swiglu_arms"] == ["pipe8"] and d["host_modes"] == ["arg_cache"]
    samples = []
    for i, s in enumerate(d["samples"]):
        for position, name in enumerate(s["order"]):
            e = s[name]
            h = sorted(e["host_workers"], key=lambda v: v["rank"])
            hit = sorted(e["pv_workers"], key=lambda v: v["rank"])
            for rnk, w in enumerate(hit):
                assert rnk == w["rank"]
                expected = (
                    {(l, c, dispatch_id(d["pv"], l, c)) for c in CTX for l in range(48)}
                    if name == "int8"
                    else set()
                )
                assert set(map(tuple, w["hits"])) == expected
            samples.append(
                {
                    "sample": i,
                    "position": position,
                    "mode": name,
                    "prefill_ms": 1000 * e["prefill_s"],
                    "decode_ms": 1000 * e["decode_s"],
                    "wall_ms": 1000 * e["wall_s"],
                    "hits0": len(hit[0]["hits"]),
                    "hits1": len(hit[1]["hits"]),
                    "replays0": h[0]["verified_layers"] // 48,
                    "replays1": h[1]["verified_layers"] // 48,
                }
            )
    save(a.out, "model.csv", samples)
    cfg = d["config"]
    return {
        "board": d["physical_board"],
        "dies": d["physical_devices"],
        "model": "Qwen3-30B-A3B-Instruct-2507 W8A8",
        "vllm": result["vllm"],
        "graph": result["cudagraph_mode"],
        "warmups": len(d["warmups"]),
        "outer": cfg["prefill_chunk"],
        "inner_query": 8192,
        "output_tokens": cfg["output_tokens"],
        "tp": 2,
        "host": d["host_modes"][0],
        "swiglu": d["prefill_swiglu_arms"][0],
        "input_sha256": result["input_sha256"],
        "checkpoint_index_sha256": cfg["checkpoint_index_sha256"],
        "trajectory_sha256": d["trajectory_sha256"],
        "center_sha256": result["center_sha256"],
        "binaries": {
            "c8_s8": S8,
            "c8_f16": F16,
            "pv8_16": bins(d)[16384],
            "pv8_32": bins(d)[32768],
        },
        "op": [],
    }


def aligned(a, out, files, prefix=""):
    natural = read(a.natural)
    n = model(natural)
    assert (
        n["control"] == "frozen"
        and n["skip_v_expand"]
        and n["center_sha256"] == out["center_sha256"]
    )
    assert bins(natural) == files and n["input_sha256"] == out["input_sha256"]
    assert n["physical_board"] == out["board"]
    test = read(a.link)
    assert not test["mismatches"] and test["cases"] == {str(c): 96 for c in CTX}
    assert test["input_sha256"] == out["input_sha256"]
    assert test["mid_binary"] == files[16384] and test["long_binary"] == files[32768]
    out["link"] = test
    out["natural"] = {
        "tokens": natural["natural_checks"],
        "hashes": n["natural_output_sha256"],
    }
    if "next_token" in n:
        tv = n["next_token"]
        out["natural"]["teacher"] = {
            "positions": tv["positions"],
            "rounds": tv["rounds"],
            "values": {
                name: {k: row[k] for k in ("tv", "top1", "pairs")}
                for name, row in tv["values"].items()
            },
        }
    cases = {
        (w["rank"], z["layer"], z["context"]): z
        for w in natural["pv_shadow"]
        for z in w["checks"]
    }
    assert set(cases) == KEYS
    table = []
    subpanels = [
        (a.panel_mid, a.ref_mid, True, False),
        (a.panel_tail, a.ref_tail, False, False),
    ]
    mixed = "depth_policy" in out
    assert natural["pv"].get("depth_policy") == out.get("depth_policy")
    if mixed:
        subpanels.append((a.panel_three, a.ref_three, False, True))
        assert test["selections"] == {"mid": 96, "three": 144, "tail": 48}
        assert test["binary_map"]["three"] == natural["pv"]["three_sha"]
    for path, ref, mid, short in subpanels:
        doc = read(path)
        info = panel(doc)
        assert info["full_queries"] and doc["config"]["board"] == out["board"]
        assert doc["config"]["center_sha256"] == (
            natural["pv"]["three_center"] if short else out["center_sha256"]
        )
        assert doc["config"]["mid"] == mid
        truth = read(ref)
        accuracy(truth)
        by_key = {key(x): x for x in truth}
        for row in doc["records"]:
            rank, layer, ctx = loc = key(row)
            ref = by_key.pop(loc)
            assert (
                ref["binary"]
                == doc["sha256"]["pv8"]
                == (natural["pv"]["three_sha"] if short else files[ctx])
            )
            if ref["binary"] != dispatch_id(natural["pv"], layer, ctx):
                assert mixed
                continue
            shadow = cases.pop(loc)
            assert ref["rows"] == 8192 and ref["heads"] == 16
            live = row["metrics"]["pv8"]
            assert (
                row["bitwise"]
                and live["common_fallback_exact"]
                and shadow["rejection_exact"]
            )
            assert live["flag_diff"] == shadow["flag_diff"] == ref["route_diff"] == 0
            assert (
                abs(ref["vs_c8"]["l2"] - live["l2"]) < 1e-6
                and abs(shadow["l2"] - live["l2"]) < 1e-6
            )
            m = row["panel_ms"]
            record = {
                "rank": rank,
                "layer": layer,
                "context": ctx,
                "rows": ref["rows"],
                "heads": ref["heads"],
                "first_mass": ref["first_mass"],
                "recent_mass": ref["recent_mass"],
                "fallback_rows": ref["fallback_rows"],
                "flags": live["flag_diff"],
                "panel_c8_ms": median(m["f16" if mid else "s8"]),
                "panel_pv8_ms": median(m["pv8"]),
                "panel_repeats": len(m["pv8"]),
                "live_l2": shadow["l2"],
                "p99": live["p99"],
                "max_row": live["max_row"],
                "max_head": max(live["heads"]),
            }
            if mixed:
                record["depth"] = 6 if not mid and not short else 3
            for metric in METRICS:
                for stat in ("sq_error", "sq_norm", "l2"):
                    record[metric + "_" + stat] = ref[metric][stat]
            table.append(record)
        assert not by_key
    assert not cases and len(table) == len(KEYS)
    save(a.out, prefix + "layers.csv", sorted(table, key=key))


def ablation(a, out, prefix=""):
    data = read(a.ablation)
    assert len(data) == 96 and set(map(key, data)) == {
        item for item in KEYS if item[2] == 32768
    }
    measurements = []
    for row in data:
        assert row["rows"] == 192
        table = {
            "rank": row["rank"],
            "layer": row["layer"],
            "context": row["context"],
            "queries": row["rows"],
            "p0": row["weights"][0],
            "p1": row["weights"][1],
            "p_near": row["weights"][2],
        }
        for metric, values in row["metrics"].items():
            for col in ("sq_error", "sq_norm", "l2"):
                table[metric + "_" + col] = values[col]
        measurements.append(table)
    save(a.out, prefix + "ablation.csv", measurements)
    if a.previous:
        trial = read(a.previous)["repeat"]
        assert (trial["context"], trial["query"]) == (32768, 8192)
        assert trial["binary_sha256"]["s8"] == S8
        out["historical"] = []
        for r, case in trial["ranks"].items():
            (v,) = [
                k for k in out["op"] if k["context"] == 32768 and k["rank"] == int(r)
            ]
            assert case["fixture_sha256"] == v["qkv_sha256"]
            out["historical"].append(
                {
                    "rank": int(r),
                    "die": trial["hardware"]["logical_die"],
                    "candidate": trial["binary_sha256"]["paged_int8_pv"],
                    "c8_ms": case["medians_ms"]["complete_s8"],
                    "pv_ms": case["medians_ms"]["complete_paged_int8_pv"],
                    "l2": case["checks"]["normal"]["full_vs_c8"]["complete"],
                }
            )


def float_control(a, out):
    f = read(a.bf16)
    assert f["completed"] and f["board"] == out["board"]
    assert len(f["samples"]) == 16
    cfg = f["config"]
    assert cfg["graph"] == out["graph"] and cfg["prefill_chunk"] == out["outer"]
    assert cfg["versions"]["vllm"] == out["vllm"]
    assert (
        cfg["input_token_sha256"] == out["input_sha256"]
        and f["trajectory_sha256"] == out["trajectory_sha256"]
    )
    assert (
        not cfg["decode_prefix"] and cfg["config"]["tensor_parallel_size"] == out["tp"]
    )
    assert cfg["config"]["model"] == "/models/float"
    assert cfg["input_tokens"] == 32768 and cfg["output_tokens"] == 128
    for row in f["samples"]:
        assert row["output_token_sha256"] == f["trajectory_sha256"]
        assert row["replays"] == [127, 127]
    out["bf16"] = {
        "checkpoint_index_sha256": cfg["checkpoint_index_sha256"],
        "warmups": 2,
        "trajectory_sha256": f["trajectory_sha256"],
        "samples_ms": [
            [s[k] * 1000 for k in ("prefill_s", "decode_s", "wall_s")]
            for s in f["samples"]
        ],
    }
    assert f["batches"] == read(a.manifest)["batches"]
    assert len(f["tasks"]) == len({q["id"] for q in f["tasks"]})
    return {q["id"]: q for q in f["tasks"]}


def tasks(a, out, files, *, repeat=False):
    from prepare_longbench import DATA, TEMPLATE, VERSION

    manifest = read(a.manifest)
    assert (
        manifest["version"] == VERSION
        and manifest["data_sha256"] == DATA
        and manifest["template_sha256"] == TEMPLATE
    )
    bf = float_control(a, out)
    by_id = {v["id"]: v for v in manifest["samples"] if v["eligible"]}
    assert len(by_id) == manifest["eligible"]
    selected = list(by_id)
    by_hash = {b["sha256"]: b for b in manifest["batches"]}
    assert len(by_hash) == len(a.tasks)
    answers = []
    stats = []
    for path in a.tasks:
        run = read(path)
        cfg = run["pv"]
        status = model(run)
        assert cfg.get("depth_policy") == out.get("depth_policy")
        assert status["input_sha256"] == out["input_sha256"]
        assert status["physical_board"] == out["board"]
        assert bins(run) == files and status["center_sha256"] == out["center_sha256"]
        assert (
            status["control"] == "frozen" and status["skip_v_expand"] and cfg["natural"]
        )
        assert (
            run["shadow_only"]
            and not cfg.get("teacher")
            and run["config"]["prefill_chunk"] == 32768
        )
        block = cfg["benchmark"]
        assert by_hash.pop(block["sha256"]) == block
        assert block["count"] == len(run["tasks"]) == cfg["task_count"]
        for i, row in enumerate(run["tasks"]):
            assert i == row["index"]
            info = by_id.pop(row["id"])
            k = row["kind"]
            assert info["domain"] == k and info["tokens"] == row["tokens"] >= 32768
            assert row["input_sha"] == info["request_sha256"]
            short = hashlib.sha256(row["id"].encode()).hexdigest()[:16]
            b, v = row["frozen"], row["int8"]
            control = bf.pop(row["id"])
            assert control["replays"] == [127, 127]
            assert (
                control["input_sha"] == row["input_sha"]
                and control["block"] == block["file"]
            )
            assert control["choice"] in (None, "A", "B", "C", "D")
            assert control["choice"] or not control["correct"]
            for name, arm in [("frozen", b), ("int8", v)]:
                assert arm["replays"] == [127, 127] and arm["hits"] == (
                    [144, 144] if name == "int8" else [0, 0]
                )
                assert arm["choice"] in (None, "A", "B", "C", "D")
                assert arm["choice"] or not arm["correct"]
            assert (
                row["order"]
                == ["frozen", "int8"][
                    :: 1 - 2 * ((i // 4 + i + row["suite"] + int(repeat)) % 2)
                ]
            )
            assert row["suite"] == 0 and bool(row.get("repeat_reversed")) == repeat
            if repeat:
                assert "audit" not in row
            else:
                assert len(row.get("audit", [])) == len(KEYS)
            answers.append(
                {
                    "item": short,
                    "block": block["file"],
                    "index": i,
                    "domain": k,
                    "origin_tokens": row["tokens"],
                    "length": info["length_bin"],
                    "difficulty": info["difficulty"],
                    "first": row["order"][0],
                    "bf16": int(control["correct"]),
                    "bf16_no_choice": int(control["choice"] is None),
                    "bf16_n": control["response_tokens"],
                    "same_choice_bf16": int(control["choice"] == v["choice"]),
                    "c8": int(b["correct"]),
                    "pv8": int(v["correct"]),
                    "same_choice": int(b["choice"] == v["choice"]),
                    "c8_no_choice": int(b["choice"] is None),
                    "pv8_no_choice": int(v["choice"] is None),
                    "c8_n": b["response_tokens"],
                    "pv8_n": v["response_tokens"],
                    "audited": int(bool(row.get("audit"))),
                    **{
                        arm + "_" + phase + "_ms": meas["elapsed_ms"][j]
                        for arm, meas in (("bf16", control), ("c8", b), ("pv8", v))
                        for j, phase in enumerate(("prefill", "decode", "wall"))
                    },
                }
            )
            proofs = {(r, l, c): v for r, l, c, v in row.get("guard_proofs", [])}
            assert len(proofs) == len(row.get("guard_proofs", []))
            for rank, l, c, e, n, l2, p99, rejects, flags in row.get("audit", []):
                proof = proofs.pop((rank, l, c), None)
                assert bool(flags) == (proof is not None)
                if proof:
                    assert (
                        proof["method"] == "forced_union_v1"
                        and proof["both_match"] is True
                    )
                    assert len(proof["halves"]) == flags
                stats.append(
                    {
                        "item": short,
                        "rank": rank,
                        "layer": l,
                        "context": c,
                        "sq_error": e,
                        "sq_norm": n,
                        "l2": l2,
                        "p99": p99,
                        "rejects": rejects,
                        "flags": flags,
                        "guard_proof": json.dumps(
                            proof, sort_keys=True, allow_nan=False
                        )
                        if proof
                        else "",
                    }
                )
            assert not proofs
    assert not by_hash and not by_id and not bf
    assert [v["item"] for v in answers] == [
        hashlib.sha256(i.encode()).hexdigest()[:16] for i in selected
    ]
    out["benchmark"] = {k: v for k, v in manifest.items() if k != "samples"}
    if repeat:
        assert not stats
        save(a.out, "repeat.csv", answers)
        return
    save(a.out, "downstream.csv", answers)
    with (
        (a.out / "downstream_layers.csv.gz").open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6
        ) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)


def prose(a, out, files):
    """Validate an independent natural-text fixture against the same PV binaries."""
    fields = (
        "natural",
        "panel_mid",
        "panel_tail",
        "ref_mid",
        "ref_tail",
        "link",
        "ablation",
    )
    spec = argparse.Namespace(**dict(zip(fields, a.prose)), previous=None, out=a.out)
    rec = model(read(spec.natural))
    assert rec["input_sha256"] != out["input_sha256"]
    meta = {k: out[k] for k in ("center_sha256", "board")}
    meta["input_sha256"] = rec["input_sha256"]
    meta["fixture"] = "development.py articles"
    aligned(spec, meta, files, "articles.")
    ablation(spec, meta, "articles.")
    out["articles"] = meta


def pilot(a, out):
    """Record the early failure, without mixing its alternative binary into the run."""
    import math

    earlier = read(a.pilot)
    block = earlier["pv"]["benchmark"]
    assert block["file"] == "block06.json" and block["count"] == 3
    (current,) = [d for d in map(read, a.tasks) if d["pv"]["benchmark"] == block]
    x, y = model(earlier), model(current)
    for field in (
        "control",
        "physical_board",
        "input_sha256",
        "vllm",
        "cudagraph_mode",
        "contexts",
    ):
        assert x[field] == y[field]
    assert (
        earlier["config"]["checkpoint_index_sha256"]
        == current["config"]["checkpoint_index_sha256"]
    )
    assert x["long_binary"] != y["long_binary"]
    assert len(current["tasks"]) == len(earlier["tasks"]) == 3
    result = []
    for u, v in zip(earlier["tasks"], current["tasks"]):
        assert u["input_sha"] == v["input_sha"] and u["id"] == v["id"]
        assert u["int8"]["replays"] == [127, 127] and u["int8"]["hits"] == [144, 144]
        z = u["audit"]
        assert len(z) == len(KEYS) and {tuple(i[:3]) for i in z} == KEYS
        for line in z:
            assert math.isclose(line[5], math.sqrt(line[3] / line[4]), rel_tol=2e-6)
        result.append(
            {
                "item": hashlib.sha256(u["id"].encode()).hexdigest()[:16],
                "input_sha256": u["input_sha"],
                "candidate_errors": [[i[0], i[1], i[2], i[5], i[7], i[8]] for i in z],
            }
        )
    out["pilot"] = {
        "long": x["long_binary"],
        "mid": x["mid_binary"],
        "center": x["center_sha256"],
        "records": result,
    }


def main():
    if not __debug__:
        raise RuntimeError("Evidence checks require Python assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ablation",
        "bf16",
        "tail",
        "mid",
        "tail-check",
        "mid-check",
        "timing",
        "natural",
        "panel-mid",
        "panel-tail",
        "ref-mid",
        "ref-tail",
        "link",
        "manifest",
        "out",
    ):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument(
        "--previous",
        type=Path,
        help="Optional path to throughput_results.json for a separate historical control",
    )
    ap.add_argument(
        "--prose",
        type=Path,
        nargs=7,
        metavar=("LIVE", "MID", "LONG", "CPU_MID", "CPU_LONG", "LINK", "ABLATION"),
        help="Optional excluded development fixture from development.py articles",
    )
    ap.add_argument(
        "--pilot",
        type=Path,
        help="Optional older development run for matched-input checks on the three-item pilot",
    )
    ap.add_argument("--repeat-bf16", type=Path)
    ap.add_argument("--repeat-tasks", nargs="+", type=Path)
    ap.add_argument("--tasks", required=True, nargs="+", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    timing = read(a.timing)
    files = bins(timing)
    out = full_model(timing, a)
    graph(a, files, out)
    aligned(a, out, files)
    ablation(a, out)
    tasks(a, out, files)
    if a.repeat_bf16 or a.repeat_tasks:
        assert a.repeat_bf16 and a.repeat_tasks and a.repeat_bf16 != a.bf16
        assert not (set(a.tasks) & set(a.repeat_tasks))
        repeat = argparse.Namespace(**vars(a))
        repeat.bf16, repeat.tasks = a.repeat_bf16, a.repeat_tasks
        meta = dict(out)
        tasks(repeat, meta, files, repeat=True)
        assert (
            meta["bf16"]["checkpoint_index_sha256"]
            == out["bf16"]["checkpoint_index_sha256"]
        )
        assert meta["benchmark"] == out["benchmark"]
        out["bf16_repeat"] = meta["bf16"]
    if a.prose:
        prose(a, out, files)
    if a.pilot:
        pilot(a, out)
    out["tables"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(a.out.glob("*.csv*"))
    }
    (a.out / "run.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
