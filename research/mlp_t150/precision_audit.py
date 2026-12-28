"""Audit the no-mirror precision alternatives. No request/answer text is read."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics as st
import numpy as np

import squad_complement as extra
from analysis import assemble, bounds
from panel_report import analyze
from pooled import exact_mcnemar
from robustness import board_info, check_compiled, cluster
from seq_audit import symbols, arm_checks
from tp_modes import COLUMN_EXP, column_words

HERE = Path(__file__).resolve().parent
ROOT = HERE / "evidence"
OLD, THREE, FOUR, BF, EXACT, WIDE = (
    "cols3",
    "cols3e3",
    "cols3e4",
    "cols3bf",
    "cols3x4",
    "seq48wide",
)
LOCK = "b5f38f1abc6f1eff41fc289b63e83a5f6afce948"
EXACT_LOCK = "12b86885eb3f2e8513ed855423f6781e1204a6cb"
HELD_LOCK = "872f1f19519b6432d98988ffe45347ae18d12fb3"
SOURCES = {}


def read(name):
    file = ROOT / (name + ".json")
    data = file.read_bytes()
    SOURCES[name] = sha256(data).hexdigest()
    return json.loads(data)


def micro():
    out = {}
    for prefix, n in (("precB", 4), ("precC", 20), ("spillA", 4), ("spillC", 20)):
        ranks = [read(prefix + str(i)) for i in range(2)]
        layout = {
            (c, k)
            for c in range(4)
            for k in (
                ["real"] if n == 4 else ["uniform", "skew", "tail", "zero", "extreme"]
            )
        }
        for r, pack in enumerate(ranks):
            assert len(pack) == n
            assert all(row["rank"] == r and row["fma_reference"] for row in pack)
            assert {(v["chunk"], v["scenario"]) for v in pack} == layout
        for a, b in zip(*ranks):
            assert (a["chunk"], a["scenario"], a["layer"]) == (
                b["chunk"],
                b["scenario"],
                b["layer"],
            )
        measurements = [row for rank in ranks for row in rank]
        modes = {}
        for name in ranks[0][0]["accuracy"]:
            accuracy = [r["accuracy"][name] for r in measurements]
            assert all(
                s["implementation"]["mismatch"] == 0 and s["implementation"]["l2"] == 0
                for s in accuracy
            )
            worst = max(q["algorithm"]["max_token"] for q in accuracy)
            assert worst < 0.01
            if name in (EXACT, BF, "cols3x3"):
                assert all(s["algorithm"]["mismatch"] == 0 for s in accuracy)
            mode = modes[name] = dict(
                slow_rank_ms=st.mean(
                    max(row["bench"][name]["ms"] for row in each)
                    for each in zip(*ranks)
                ),
                max_token_l2=worst,
                max_algorithm_l2=max(s["algorithm"]["l2"] for s in accuracy),
                implementation_mismatches=0,
                max_changed=max(s["algorithm"]["mismatch"] for s in accuracy),
            )
            width = COLUMN_EXP[name]
            if width < 0:
                escapes = [r["escapes"][name] for r in measurements]
                assert all(
                    r["bytes_sent"] == column_words(-width) * 2 + r["values"]
                    and r["reserved_bytes"] == column_words(width) * 4
                    for r in escapes
                )
                mode.update(
                    escape_values_mean=st.mean(r["values"] for r in escapes),
                    active_payload_mean_mib=st.mean(r["bytes_sent"] for r in escapes)
                    / 2**20,
                    reserved_mib=column_words(width) * 4 / 2**20,
                )
        out[prefix] = modes
    return out


def panels():
    out = {}
    for name, prefix in [
        (OLD, "colsP"),
        (THREE, "u3P"),
        (FOUR, "u4P"),
        (BF, "ubP"),
        (EXACT, "uxP"),
    ]:
        ranks = [read(prefix + str(i)) for i in (0, 1)]
        report = analyze(ranks)
        assert report["strict_screen"]
        assert report["tp"]["torch_local"]["changed_one_rank"] == 0
        if name in (BF, EXACT):
            assert report["tp"]["uncompressed_candidate"]["changed_one_rank"] == 0
        out[name] = report
    return out


def paired(rows, method, peer, rng, articles=None, draws=20000):
    a, b = rows[method], rows[peer]
    assert len(a) == len(b) and all(
        (p["domain"], p["input_hash"]) == (q["domain"], q["input_hash"])
        for p, q in zip(a, b)
    )
    diff = np.asarray([int(p["correct"]) - int(q["correct"]) for p, q in zip(a, b)])
    won, lost = (int((diff == i).sum()) for i in (1, -1))
    disagreement = defaultdict(int)
    for p, q in zip(a, b):
        if p.get("answer_sha") is not None:
            disagreement["changed_short_answer"] += p["answer_sha"] != q["answer_sha"]
        if p["correct"] != q["correct"]:
            for x in [p, q]:
                if "response_tokens" in x:
                    disagreement["truncated_among_discordant"] += int(
                        x["response_tokens"] >= 128
                    )
    result = dict(
        delta_pp=float(100 * diff.mean()),
        won=won,
        lost=lost,
        paired_p=exact_mcnemar(won, lost),
        identical_full_outputs=sum(
            p["output_hash"] == q["output_hash"] for p, q in zip(a, b)
        ),
        **disagreement,
    )
    for field in ("token_f1", "fields"):
        if all(field in p and field in q for p, q in zip(a, b)):
            delta = np.array([p[field] - q[field] for p, q in zip(a, b)])
            assert np.isfinite(delta).all() and np.max(np.abs(delta)) <= 1
            values, counts = np.unique(delta, return_counts=True)
            samples = np.random.default_rng(20261229).multinomial(
                len(delta), counts / len(delta), size=draws
            )
            result[field] = dict(
                delta_pp=float(100 * delta.mean()),
                ci_pp=bounds(100 * (samples * values).sum(1) / len(delta)),
            )
    if articles is not None:
        assert len(articles) == len(diff)
        labels, keys = np.unique(articles, return_inverse=True)
        counts = np.bincount(keys)
        totals = np.bincount(keys, weights=diff)
        selected = rng.integers(len(labels), size=(draws, len(labels)))
        result["article_count"] = len(labels)
        result["article_ci_pp"] = bounds(
            100 * totals[selected].sum(1) / counts[selected].sum(1)
        )
    # Equivalent to resampling paired questions with replacement.
    trials = rng.multinomial(
        len(diff), np.array([won, lost, len(diff) - won - lost]) / len(diff), size=draws
    )
    result["ci_pp"] = bounds(100 * (trials[:, 0] - trials[:, 1]) / len(diff))
    for key in ("prefill_s", "decode_s", "wall_s"):
        cost = np.array([p[key] - q[key] for p, q in zip(a, b)]) * 1000
        assert np.isfinite(cost).all()
        result[key] = dict(
            added_ms=float(cost.mean()),
            p50_ms=float(np.median(cost)),
            faster=int((cost < 0).sum()),
            speed=st.mean(p[key] for p in b) / st.mean(p[key] for p in a),
        )
    return result


def describe(rows, pairs, articles=None):
    n = len(next(iter(rows.values())))
    results = {}
    for name, data in rows.items():
        assert len(data) == n == len({p["input_hash"] for p in data})
        vals = dict(
            hits=sum(p["correct"] for p in data),
            fallback_tiles=sum(p["reruns"] for p in data),
        )
        for key in ("prefill_s", "decode_s", "wall_s", "token_f1", "fields"):
            if all(key in p for p in data):
                vals[key] = st.mean(p[key] for p in data)
        vals["p95_s"] = float(np.quantile([p["wall_s"] for p in data], 0.95))
        results[name] = vals
    rng = np.random.default_rng(20261228)
    paired_results = {
        a + "_vs_" + b: paired(rows, a, b, rng, articles) for a, b in pairs
    }
    # Net hit deltas alone cannot tell whether we repaired the particular
    # questions on which the earlier version lost to the native run.
    migration = {}
    for peer in ("native", "native_m95"):
        if not {peer, OLD, EXACT}.issubset(rows):
            continue
        counts = defaultdict(int)
        for samples in zip(rows[peer], rows[OLD], rows[EXACT]):
            assert len({(x["domain"], x["input_hash"]) for x in samples}) == 1
            flags = "".join(str(int(x["correct"])) for x in samples)
            counts[flags] += 1
        assert sum(counts.values()) == n
        migration[peer] = dict(
            native_old_x4={
                format(i, "03b"): counts[format(i, "03b")] for i in range(8)
            },
            old_misses_on_native_hits=counts["100"] + counts["101"],
            fixed_among_old_misses_on_native_hits=counts["101"],
            new_misses_on_previously_shared_hits=counts["110"],
        )
    return dict(n=n, arms=results, paired=paired_results, transitions=migration)


def checked(rows, m, head, git):
    check = arm_checks(rows, m)
    assert check["timed_replays_each_rank"] == 127 * sum(
        r["manifest"]["samples"] for r in rows
    )
    audit = check_compiled(rows, m, git, head, m, symbols(m))
    assert audit["rank_manifests"] == 2 * len(rows)
    assert all(
        r["manifest"]["base"] == "5faa5c074ade4ec0cee248952ef0b1055c0e46f0"
        for r in rows
    )
    return dict(
        verification=audit,
        replays_each_rank=check["timed_replays_each_rank"],
        head=head,
    )


def per_task(rows, domain):
    return {
        name: [v for v in seq if v["domain"] in domain] for name, seq in rows.items()
    }


def board_summary(dims, core, studies):
    modes = ("bf16", "native", "block", OLD, THREE, EXACT)
    clocks = defaultdict(dict)
    for group in studies:
        for r in group:
            shard = r["manifest"]["shard"]
            if "separate_prefill_rope" in r["manifest"]:
                continue
            for key, measure in board_info(r).items():
                if key in modes:
                    assert key not in clocks[shard]
                    clocks[shard][key] = measure
    out = []
    for shard in range(6):
        indices = [j for j, (_, s, _) in enumerate(dims) if s == shard]
        dev = {dims[j][0] for j in indices}
        assert len(dev) == 1 and len(indices) == 64 and set(clocks[shard]) == set(modes)
        ms = {
            key: st.mean(core[key][i]["wall_s"] for i in indices) * 1000
            for key in modes
        }
        free = {
            key: sum(
                v["wall_s"] for j, v in enumerate(core[key]) if dims[j][1] != shard
            )
            for key in modes
        }
        out.append(
            dict(
                shard=shard,
                board=next(iter(dev)),
                wall_ms=ms,
                x4_added_ms=ms[EXACT] - ms[OLD],
                speed=ms["bf16"] / ms[EXACT],
                speed_excluding_this_board=free["bf16"] / free[EXACT],
                clocks=clocks[shard],
            )
        )
    return out


def stages(git):
    result = {}
    proofs = {}
    all_records = defaultdict(list)
    by_variant = defaultdict(list)
    old_rows = {}
    for kind, n in (("rep", 384), ("qa", 704), ("hold", 64), ("retr", 288)):
        suffix = kind + str(n)
        sources = ["isolated"]
        if kind == "rep":
            sources += ["uo", "twinwide"]
        else:
            sources += ["columns", "twinwide" if kind == "hold" else "stage"]
            if kind != "hold":
                sources += ["final" if kind == "qa" else ""]
        datasets = [read(p + suffix) for p in sources]
        arms = [("u3", THREE), ("ux", EXACT)]
        if kind == "qa":
            arms += [("ub", BF), ("u4", FOUR)]
        for key, name in arms:
            group = read(key + suffix)
            by_variant[name] += group
            datasets.append(group)
        dims, rows = assemble(datasets, kind != "rep")
        assert len(dims) == n
        if kind == "rep":
            # M95 used another native run over the same 384 inputs. Keep
            # that frozen reference visible alongside the new matched A/B.
            old_dims, old_rows = assemble([read("columnsrep384")])
            assert old_dims == dims
            before = {x["input_hash"]: x["output_hash"] for x in old_rows[OLD]}
            proofs["old_rep_same"] = sum(
                before[p["input_hash"]] == p["output_hash"] for p in rows[OLD]
            )
            proofs["rep_control"] = checked(datasets[1], OLD, LOCK, git)
        if kind == "qa":
            controls = {
                k: rows[k]
                for k in (
                    "bf16",
                    "native",
                    "native_sep",
                    "block",
                    OLD,
                    THREE,
                    FOUR,
                    BF,
                    EXACT,
                    WIDE,
                )
            }
            tests = [(i, OLD) for i in (THREE, FOUR, BF, EXACT)] + [
                (EXACT, BF),
                (FOUR, BF),
                (THREE, BF),
                (THREE, EXACT),
            ]
            for domain in (["squad"], ["hotpot"], ["squad", "hotpot"]):
                key = "qa_ablation_" + "_".join(domain)
                result[key] = describe(per_task(controls, domain), tests)
        kept = ("bf16", "native", "native_sep", "block", OLD, THREE, EXACT, WIDE)
        core = {name: rows[name] for name in kept}
        all_records["native_m95"] += (
            old_rows["native"] if kind == "rep" else rows["native"]
        )
        for name in kept:
            all_records[name] += rows[name]
        pairs = [
            (a, b)
            for a in (THREE, EXACT)
            for b in ("native", "native_sep", "bf16", "block", OLD, WIDE)
        ] + [(THREE, EXACT), (OLD, "native")]
        result[kind] = describe(core, pairs)
        if kind == "rep":
            result[kind]["board_detail"] = board_summary(dims, core, datasets)
            result[kind]["board_ci"] = {
                name: cluster(dims, core, name, ("bf16", "native", "block", OLD))
                for name in (THREE, EXACT)
            }
    for method, group in by_variant.items():
        proofs[method] = checked(
            group, method, EXACT_LOCK if method == EXACT else LOCK, git
        )
    pairs = pairs + [(v, "native_m95") for v in (EXACT, OLD, "native")]
    for key, tasks in (
        ("qa_total", ["hotpot", "squad"]),
        ("hotpot", ["hotpot"]),
        ("squad", ["squad"]),
        ("lookup", ["lookup"]),
    ):
        result[key] = describe(per_task(all_records, tasks), pairs)
    assert {
        k: result[k]["n"] for k in ["qa_total", "hotpot", "squad", "lookup"]
    } == dict(qa_total=1024, hotpot=512, squad=512, lookup=416)
    ids = {r["input_hash"] for r in all_records[THREE]}
    assert len(ids) == 1440
    return result, proofs, ids, per_task(all_records, ["squad"])


def blind(git, prior):
    read("extra_squad_index")
    info = extra.index(ROOT / "extra_squad_index.json")
    rows = defaultdict(list)
    proofs = {}
    common = {}
    fingerprints = {}
    articles = []
    for prefix, method, head in (
        ("en", "native", HELD_LOCK),
        ("eo", OLD, HELD_LOCK),
        ("e3", THREE, HELD_LOCK),
        ("ex", EXACT, EXACT_LOCK),
    ):
        series = read(prefix + "extra692")
        assert [v["manifest"]["shard"] for v in series] == list(range(6))
        if method != "native":
            proofs[method] = checked(series, method, head, git)
        for record in series:
            manifest = record["manifest"]
            assert manifest["extra_squad"] == extra.INDEX and manifest["head"] == head
            assert manifest["base"] == "5faa5c074ade4ec0cee248952ef0b1055c0e46f0"
            sh = manifest["shard"]
            board = manifest["devices"]
            first, second = map(int, board.split(","))
            assert first % 2 == 0 and second == first + 1
            n = manifest["samples"]
            assert n == extra.count(sh)
            assert common.setdefault(sh, board) == board
            assert set(record["arms"]) == set(record["rows"]) == {method}
            arm = record["arms"][method]
            assert arm["natural"] and arm["graph"] == "FULL_DECODE_ONLY"
            assert arm["replays_by_rank"] == {"0": 127 * n, "1": 127 * n}
            if method == "native":
                assert "out_of_place" not in arm
                articles.extend(info[str(sh)]["topics"])
            else:
                assert (
                    fingerprints.setdefault(sh, arm["pv_sources"]) == arm["pv_sources"]
                )
            data = record["rows"][method]
            extra.check(data, sh, manifest["input_sha256"], info)
            for row in data:
                assert row["input_hash"] not in prior
            rows[method].extend(data)
    assert len(common) == 6
    assert len(articles) == 692 and len(set(articles)) == 35
    pairs = [(x, y) for x in (THREE, EXACT) for y in ("native", OLD)] + [
        (THREE, EXACT),
        (OLD, "native"),
    ]
    return describe(rows, pairs, articles), proofs, rows, articles


def verify_dispatch(prefix, method, proof):
    rankset = read(prefix + "_dispatch")
    assert set(rankset) == {"0", "1"}
    actual = defaultdict(set)
    for rank, d in rankset.items():
        assert str(d["rank"]) == rank
        for k in d["jit"]:
            if k["name"] in proof["binary_hashes"] and (
                k["first_warmup"] or k["graph_capture"]
            ):
                actual[k["name"]].add(k["binary"])
    assert {k: sorted(v) for k, v in actual.items()} == proof["binary_hashes"], (
        prefix,
        method,
        sorted(actual),
    )
    return len(actual)


def mem(proofs):
    stats = {}
    inputs = None
    for key, name in (("u3", THREE), ("ux", EXACT)):
        spec = read(key + "mem")
        settings = spec["manifest"]
        assert (
            settings["tp_codec"] == name
            and settings["memory_probe"]
            and settings["samples"] == 4
        )
        assert not any(
            settings[k] for k in ("profile", "panel", "capture", "placement_log")
        )
        if inputs is None:
            inputs = spec["inputs"]
        assert spec["inputs"] == inputs and len(inputs) == 4
        runs = spec["runs"]
        assert len(runs) == 12 and {(r["rank"], r["request"]) for r in runs} == {
            (i, j) for i in range(2) for j in range(6)
        }
        assert all(
            r["peer_weight_layers"] == r["peer_weight_bytes"] == 0
            and r["prefill_ipc_bytes"] == 4 * column_words(COLUMN_EXP[name])
            for r in runs
        )
        views = [r["after"] for r in runs if r["request"] >= 2]
        stats[name] = dict(
            peak_allocated_gib=max(r["peak_allocated"] for r in views) / 2**30,
            peak_reserved_gib=max(r["peak_reserved"] for r in views) / 2**30,
            free_after_gib=min(r["device_free"] for r in views) / 2**30,
            ipc_mib=runs[0]["prefill_ipc_bytes"] / 2**20,
            peer_weight_bytes=0,
            matched_binary_groups=verify_dispatch(
                key + "mem", name, proofs[name]["verification"]
            ),
        )
    return stats


def run(git):
    cores, audits, previous, original_squad = stages(git)
    other, checks, extra_rows, extra_topics = blind(git, previous)
    topics = read("squad_prior_topics")
    assert (
        SOURCES["squad_prior_topics"]
        == "5663dd25b1e54e20d9548f02d47d106e9bb540207baf2b4258cb47d265c3ac7c"
    )
    assert set(topics) == {p["input_hash"] for p in original_squad[OLD]}
    article_ids = [topics[p["input_hash"]] for p in original_squad[OLD]]
    common = ["native", OLD, THREE, EXACT]
    full = {k: original_squad[k] + extra_rows[k] for k in common}
    assert len(set(row["input_hash"] for row in full[OLD])) == 1204
    assert set(article_ids) == set(extra_topics)
    pairs = [(x, y) for x in (THREE, EXACT) for y in (OLD, "native")] + [
        (THREE, EXACT),
        (OLD, "native"),
    ]
    extended = describe(full, pairs, article_ids + extra_topics)
    cores["squad"] = describe(
        original_squad,
        [
            (a, b)
            for a in (THREE, EXACT)
            for b in ("native", "native_sep", "bf16", "block", OLD, WIDE)
        ]
        + [(THREE, EXACT), (OLD, "native")]
        + [(v, "native_m95") for v in (EXACT, OLD, "native")],
        article_ids,
    )
    assert (
        cores["qa_ablation_squad_hotpot"]["paired"][EXACT + "_vs_" + BF][
            "identical_full_outputs"
        ]
        == 704
    )
    assert all(read("uxP" + r) == read("ubP" + r) for r in "01")
    assert audits["old_rep_same"] == 384
    for name, prefix in [(THREE, "u3P"), (FOUR, "u4P"), (BF, "ubP"), (EXACT, "uxP")]:
        audits[name]["panel_matching_groups"] = verify_dispatch(
            prefix, name, audits[name]["verification"]
        )
    for name in (OLD, THREE, EXACT):
        reference = audits["rep_control" if name == OLD else name]
        assert (
            checks[name]["verification"]["binary_hashes"]
            == reference["verification"]["binary_hashes"]
        )
    output = dict(
        subgraph=micro(),
        whole_layer=panels(),
        memory=mem(audits),
        original=cores,
        extra=other,
        combined_squad=extended,
        proofs=audits,
        extra_proofs=checks,
        inputs=SOURCES,
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks must stay enabled")
    data = run(args.git)
    args.output.write_bytes(
        (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf8")
    )
    for k in ["rep", "squad", "hotpot", "qa_total", "lookup", "extra"]:
        row = data["extra"] if k == "extra" else data["original"][k]
        print(k, {name: v["hits"] for name, v in row["arms"].items()}, row["n"])
