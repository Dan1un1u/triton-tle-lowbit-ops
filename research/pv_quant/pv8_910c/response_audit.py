"""Verify length sensitivity and the ABCD diagnostic. No text or labels exported."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median

from audit import rows, score
from pack_results import bins, read, save
from prepare_longbench import DATA, TEMPLATE, VERSION

HERE = Path(__file__).resolve().parent
CUTS = (128, 256, 512)
ARMS = ("bf16", "c8", "pv8")
TRACE = [[r, 48 * 8 * 511, 511] for r in range(2)]


def verify_config(run, base):
    assert run["length_diagnostic"] == list(CUTS)
    cfg = run["config"]
    assert cfg["config"]["max_model_len"] == 32768 + 512
    assert base["config"]["config"]["max_model_len"] == 32768 + 128
    # The calibration in each engine still generates 128 tokens.
    assert (
        cfg["input_tokens"] == cfg["prefill_chunk"] == 32768
        and cfg["graph"] == "FULL_DECODE_ONLY"
    )
    assert cfg["config"]["tensor_parallel_size"] == 2
    assert not cfg["config"]["enforce_eager"]
    want = dict(
        base["config"], config=dict(base["config"]["config"], max_model_len=33280)
    )
    assert cfg == want, [k for k in cfg if cfg[k] != want.get(k)]


def one_block(kind, run, native, timed_run, timed_native, manifest):
    if kind == "length":
        verify_config(run, timed_run)
        verify_config(native, timed_native)
    else:
        assert kind == "choice"
        assert (
            run["config"] == timed_run["config"]
            and native["config"] == timed_native["config"]
        )
        for s in (run, native):
            assert (
                s["stem_check"] == [5, 6] and s["config"]["graph"] == "FULL_DECODE_ONLY"
            )
            assert not s["config"]["config"]["enforce_eager"]
    assert (
        run["physical_board"]
        == timed_run["physical_board"]
        == native["board"]
        == timed_native["board"]
    )
    assert run["physical_devices"] == timed_run["physical_devices"]
    assert run["shadow_only"] and run["pv"]["natural"] and run["decode_qk_heads"]
    assert run["host_modes"] == ["arg_cache"] and run["prefill_swiglu_arms"] == [
        "pipe8"
    ]
    assert bins(run) == bins(timed_run)
    for k in ("baseline", "center_sha256", "no_expand", "layers", "contexts"):
        assert run["pv"][k] == timed_run["pv"][k]
    assert (
        native["completed"]
        and native["trajectory_sha256"] == timed_native["trajectory_sha256"]
    )
    block = run["pv"]["benchmark"]
    assert native["batches"] == [block] and block in manifest["batches"]
    assert len(run["tasks"]) == len(native["tasks"]) == block["count"]
    assert (
        manifest["data_sha256"] == DATA
        and manifest["template_sha256"] == TEMPLATE
        and manifest["version"] == VERSION
    )
    selected = {u["id"]: u for u in manifest["samples"] if u["eligible"]}
    contents = []
    for idx, (w, b) in enumerate(zip(run["tasks"], native["tasks"], strict=True)):
        assert w["id"] == b["id"] and w["index"] == b["index"] == idx
        meta = selected[w["id"]]
        assert meta["request_sha256"] == w["input_sha"] == b["input_sha"]
        assert w["kind"] == b["kind"] == meta["domain"]
        assert w["tokens"] == b["tokens"] == meta["tokens"] >= 32768
        assert sorted(w["order"]) == ["frozen", "int8"] and "audit" not in w
        record = {
            "item": hashlib.sha256(w["id"].encode()).hexdigest()[:16],
            "block": block["file"],
            "index": idx,
            "first": w["order"][0],
        }
        if kind == "length":
            length_row(record, w, b)
        else:
            choice_row(record, w, b)
        contents.append(record)
    return contents


def length_row(record, w, b):
    for k, arm in zip(ARMS, (b, w["frozen"], w["int8"]), strict=True):
        assert arm["replays"] == [511, 511]
        if k != "bf16":
            assert arm["hits"] == ([0, 0] if k == "c8" else [144, 144])
            assert arm["trace"] == TRACE
        assert set(arm["cuts"]) == set(map(str, CUTS))
        assert all(arm[key] == v for key, v in arm["cuts"]["512"].items())
        prev = None
        for n in CUTS:
            v = arm["cuts"][str(n)]
            assert v["choice"] in (None, "A", "B", "C", "D") and (
                v["choice"] or not v["correct"]
            )
            m = v["response_tokens"]
            assert 0 <= m <= n
            if prev is not None:
                if prev["response_tokens"] < n // 2:
                    assert prev == v
                else:
                    assert m >= n // 2
            prev = v
            p = k + str(n)
            record[p] = int(v["correct"])
            record[p + "_missing"] = int(v["choice"] is None)
            record[p + "_n"] = m
            if k != "pv8":
                record[p + "_same"] = int(
                    v["choice"] == w["int8"]["cuts"][str(n)]["choice"]
                )


def choice_row(record, w, b):
    target = {0, 1, 2, 3}
    for k, arm in zip(ARMS, (b, w["frozen"], w["int8"]), strict=True):
        assert arm["replays"] == [5, 5]
        if k != "bf16":
            assert arm["hits"] == ([0, 0] if k == "c8" else [144, 144])
        assert len(arm["match"]) == 2 and any(arm["match"])
        z = arm["probs"]
        assert len(z) == 4 and all(0 <= v <= 1 for v in z) and abs(sum(z) - 1) < 1e-10
        assert 0 < arm["mass"] <= 1 + 1e-10 and 0 < arm["target_p"] <= 1
        i = z.index(max(z))
        assert arm["choice"] == "ABCD"[i] and arm["tie"] == (z.count(max(z)) > 1)
        target &= {
            j
            for j in range(4)
            if z[j] == arm["target_p"] and (j == i) == arm["correct"]
        }
        record[k] = int(arm["correct"])
        record[k + "_no_choice"] = 0
        record[k + "_mass"] = arm["mass"]
        record[k + "_top_letter"] = int(arm["top_is_letter"])
        record[k + "_tied"] = int(arm["tie"])
        record[k + "_tie_credit"] = (
            (1.0 / z.count(max(z))) if arm["target_p"] == max(z) else 0.0
        )
        record[k + "_target_p"] = arm["target_p"]
        record[k + "_margin"] = max(z) - sorted(z)[-2]
        if k != "pv8":
            record["same_choice" + ("_bf16" if k == "bf16" else "")] = int(
                arm["choice"] == w["int8"]["choice"]
            )
            record[k + "_tv"] = (
                sum(abs(v - u) for v, u in zip(z, w["int8"]["probs"])) / 2
            )
    assert target, "Every arm must score the same target"


def length_summary(table):
    expect = {}
    assert len(table) == len({r["item"] for r in table}) > 0
    out = {}
    for n in CUTS:
        t = []
        info = {}
        for k in ARMS:
            p = k + str(n)
            good = [int(r[p]) for r in table]
            length = [int(r[p + "_n"]) for r in table]
            missing = [int(r[p + "_missing"]) for r in table]
            assert (
                set(good + missing) <= {0, 1} and min(length) >= 0 and max(length) <= n
            )
            assert all(not (a and b) for a, b in zip(good, missing))
            if k in expect:
                scores, lens, miss = expect[k]
                for i, v in enumerate(lens):
                    assert min(length[i], n // 2) == v
                    if v < n // 2:
                        assert (good[i], missing[i]) == (scores[i], miss[i])
            expect[k] = good, length, missing
            m0 = [int(r[k + "128_missing"]) for r in table]
            z0 = [int(r[k + "128"]) for r in table]
            info[k] = {
                "total": len(table),
                "correct": sum(good),
                "missing": sum(missing),
                "truncated_missing": sum(
                    int(y == n and z) for y, z in zip(length, missing)
                ),
                "recovered_choice": sum(int(y and not z) for y, z in zip(m0, missing)),
                "recovered_correct": sum(y * z for y, z in zip(m0, good)),
                "gains": sum(x > y for x, y in zip(good, z0)),
                "losses": sum(x < y for x, y in zip(good, z0)),
            }
        for r in table:
            row = {}
            for k in ARMS:
                p = k + str(n)
                row[k] = r[p]
                row[k + "_no_choice"] = r[p + "_missing"]
                if k != "pv8":
                    row["same_choice" + ("_bf16" if k == "bf16" else "")] = r[
                        p + "_same"
                    ]
            t.append(row)
        out[str(n)] = {"arms": info, **{k: score(t, k) for k in ("c8", "bf16")}}
    return out


def interval(x):
    rng = Random(910)
    means = sorted(sum(rng.choices(x, k=len(x))) / len(x) for _ in range(5000))
    return {"delta": mean(x), "bootstrap95": [means[125], means[4874]]}


def choice_summary(t):
    n = len(t)
    assert n == len({v["item"] for v in t}) > 0
    data = {}
    for k in ARMS:
        tp = [float(v[k + "_target_p"]) for v in t]
        mass = [float(v[k + "_mass"]) for v in t]
        credit = [float(v[k + "_tie_credit"]) for v in t]
        assert all(c in (0.0, 1.0, 0.5, 1 / 3, 0.25) for c in credit)
        assert all(c == int(v[k]) for c, v in zip(credit, t) if not int(v[k + "_tied"]))
        assert all(0 < v <= 1 for v in tp)
        assert all(0 < x <= 1 + 1e-10 for x in mass)
        data[k] = {
            "n": n,
            "correct": sum(int(v[k]) for v in t),
            "top_letter": sum(int(v[k + "_top_letter"]) for v in t),
            "tied": sum(int(v[k + "_tied"]) for v in t),
            "mean_letter_mass": mean(mass),
            "tie_adjusted_rate": mean(credit),
            "mean_p": mean(tp),
            "nll": -mean(math.log(x) for x in tp),
        }
    out = {"arms": data}
    for k in ARMS[:2]:
        ev = score(t, k)
        tv = [float(v[k + "_tv"]) for v in t]
        assert all(0 <= x <= 1 for x in tv)
        margin = [float(v[k + "_margin"]) for v in t if v[k] != v["pv8"]]
        out[k] = {
            **ev,
            "median_changed_margin": median(margin) if margin else None,
            "tie_adjusted_gap": interval(
                [float(v["pv8_tie_credit"]) - float(v[k + "_tie_credit"]) for v in t]
            ),
            "p_difference": interval(
                [float(v["pv8_target_p"]) - float(v[k + "_target_p"]) for v in t]
            ),
            "mean_tv": mean(tv),
            "median_tv": median(tv),
        }
    return out


SUMMARIES = {"choice": choice_summary, "length": length_summary}
NAMES = {"choice": "choices.csv", "length": "cuts.csv"}
TRACES = {"choice": [5, 5], "length": TRACE}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(kind, folder, primary):
    manifest = read(folder / "trace.json")
    assert manifest["worker"] == sha(HERE / (kind + "_study.py"))
    assert manifest["result_sha256"] == sha(folder / NAMES[kind])
    assert manifest["data"] == DATA and manifest["template"] == TEMPLATE
    assert manifest["device_trace_per_call"] == TRACES[kind]
    run = read(primary / "run.json")
    assert manifest["board"] == run["board"] and manifest["dies"] == run["dies"]
    assert manifest["pv8"] == [run["binaries"]["pv8_16"], run["binaries"]["pv8_32"]]
    ref = rows(primary / "downstream.csv")
    table = rows(folder / NAMES[kind])
    assert len(table) == len(ref) == 387
    for u, v in zip(ref, table, strict=True):
        assert all(u[k] == v[k] for k in ("item", "block", "index", "first"))
    assert len(manifest["runs"]) == 7
    return SUMMARIES[kind](table)


def build(a):
    kind = a.kind
    timed, control, manifest = map(read, (a.timing, a.native, a.manifest))
    assert not a.out.exists()
    table = []
    proof = []
    for i, (u, v) in enumerate(zip(a.w8, a.bf16, strict=True)):
        w, b = read(u), read(v)
        assert w["pv"]["benchmark"]["file"] == f"block{i:02}.json"
        table.extend(one_block(kind, w, b, timed, control, manifest))
        proof.append(
            {"block": w["pv"]["benchmark"]["file"], "w8a8": sha(u), "bf16": sha(v)}
        )
    assert len(table) == 387 and len(proof) == 7
    assert [r["item"] for r in table] == [
        hashlib.sha256(q["id"].encode()).hexdigest()[:16]
        for q in manifest["samples"]
        if q["eligible"]
    ]
    hashes = bins(timed)
    a.out.mkdir(parents=True)
    save(a.out, NAMES[kind], table)
    source = {
        "worker": sha(HERE / (kind + "_study.py")),
        "runs": proof,
        "device_trace_per_call": TRACES[kind],
        "data": DATA,
        "template": TEMPLATE,
        "board": timed["physical_board"],
        "dies": timed["physical_devices"],
        "pv8": [hashes[16384], hashes[32768]],
        "result_sha256": sha(a.out / NAMES[kind]),
    }
    (a.out / "trace.json").write_text(
        json.dumps(source, indent=2) + "\n", encoding="utf8"
    )
    return audit(kind, a.out, a.evidence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=HERE / "evidence")
    p.add_argument("kind", choices=list(NAMES))
    p.add_argument("--out", type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--w8", type=Path, nargs=7)
    p.add_argument("--bf16", type=Path, nargs=7)
    a = p.parse_args()
    a.out = a.out or HERE / "diagnostics" / a.kind
    items = (a.timing, a.native, a.manifest, a.w8, a.bf16)
    if any(items) and not all(items):
        p.error("Supply all input paths for packing or none for offline checking.")
    data = build(a) if all(items) else audit(a.kind, a.out, a.evidence)
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
