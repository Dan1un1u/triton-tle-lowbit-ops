"""Secondary checks, distinct from the fixed-panel stratified confidence intervals.

The physical board is paired within a shard, not necessarily across studies.
Do not conceptualize six board/shard clusters as six independent models.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import random
import subprocess
from statistics import mean
import numpy as np
from analysis import assemble, bounds, load
from tp_modes import expected as expected_visits

LOCK = "8992e53d6a65dd46dd11f521ced5c5bc87c88631"
CAND = "ep2"
PREFILL = {
    "_top_matched",
    "_bins",
    "_carry",
    "_prefix",
    "_rewrite",
    "_fanout",
    "_twin_gate",
    "_finish_packed",
    "_down_store",
    "_shrink",
    "_combine",
}
DECODE = {
    "_transmit",
    "_receive",
    "_splits",
    "_router_window",
    "_route_gemv_dot4",
    "_decode_act",
    "_routed_contracted",
}


def verify_tracked(sources, lock=LOCK):
    # Compare the pre-overlay source set with Git objects, not mutable checkout bytes.
    compare = {}
    root = Path(__file__).resolve().parents[2]
    for rel, expected in sources.items():
        assert rel.endswith(".py") and not rel.startswith("/") and ".." not in rel
        content = subprocess.check_output(["git", "show", lock + ":" + rel], cwd=root)
        assert sha256(content).hexdigest() == expected, rel
        compare[rel] = expected
    return compare


def check_compiled(
    rows, candidate=CAND, git=False, lock=LOCK, codec=None, prefill=None
):
    names = defaultdict(set)
    source = set()
    records = 0
    tracked = {}
    drivers = set()
    if codec is None:
        assert candidate in (CAND, "safe") and lock == LOCK
        codec = "e2g32" if candidate == CAND else "none"
        prefill = PREFILL if candidate == CAND else PREFILL - {"_shrink", "_combine"}
    assert len(lock) == 40 and all(c in "0123456789abcdef" for c in lock)
    assert prefill
    for r in rows:
        arm = r["arms"][candidate]
        assert r["manifest"]["head"] == lock
        m = arm["mlp"]
        assert all(m[k] for k in ("window", "split_router", "decode_packet"))
        assert not any(m[k] for k in ("panel", "capture", "profile", "paired"))
        assert [m[k] for k in ("variant", "gate_silu", "act", "tp_codec")] == [
            "dual_square",
            "boundary",
            "exact",
            codec,
        ]
        assert (
            m["source_id"]
            == sha256(json.dumps(m["sources"], sort_keys=True).encode()).hexdigest()
        )
        assert m["input_digest"] == r["manifest"]["input_sha256"]
        for path, digest in m["worktree"].items():
            assert tracked.setdefault(path, digest) == digest
        drivers.add(m["driver"])
        source.add(m["source_id"])
        assert set(arm["dispatch"]) == {"0", "1"}
        for rank, v in arm["dispatch"].items():
            assert v["rank"] == int(rank) and v["loaded"] == m["sources"]
            for phase, keys, count in (
                (
                    "first_warmup",
                    prefill,
                    192,
                ),
                ("graph_capture", DECODE, 48),
            ):
                active = Counter()
                for o in v["jit"]:
                    if o[phase]:
                        active[o["name"]] += o[phase]
                        assert len(o["binary"]) == 64
                        names[o["name"]].add(o["binary"])
                assert active == (
                    expected_visits(codec, keys)
                    if phase == "first_warmup"
                    else dict.fromkeys(keys, count)
                ), (phase, active)
            records += 1
    assert len(source) == 1, source
    return dict(
        rank_manifests=records,
        drivers=sorted(drivers),
        tracked=verify_tracked(tracked, lock) if git else len(tracked),
        source=next(iter(source)),
        binary_hashes={n: sorted(s) for n, s in sorted(names.items())},
    )


def board_info(run):
    result = {}
    for arm, v in run["arms"].items():
        tele = v["telemetry"]
        pt = tele["points"]
        valid = [p for p in pt if p["completed"] > 0]
        if not valid:
            result[arm] = dict(samples=0, failures=tele["sensor_errors"])
            continue
        devices = [d for p in valid for d in p["devices"].values()]
        clock = Counter(int(d["clocks.sm"]) for d in devices)
        temp = max(d["temperature.gpu"] for d in devices)
        limit = min(d["temperature.slowdown"] for d in devices)
        watts = [next(iter(p["devices"].values()))["board.power.draw"] for p in valid]
        result[arm] = dict(
            samples=len(valid),
            failures=tele["sensor_errors"],
            core_mhz=clock,
            mem_mhz=sorted({d["clocks.mem"] for d in devices}),
            max_temp=temp,
            slowdown_temp=limit,
            mean_board_w=mean(watts),
        )
    return result


def vector(cols, key):
    return np.array([x[key] for x in cols], dtype=float)


def cluster(dims, cols, candidate=CAND, refs=("bf16", "native", "block")):
    # Additional sensitivity analysis by resampling WHOLE shard/board pairs.
    # Repeats of the same question are never pooled as fresh observations.
    shards = np.array([d[1] for d in dims])
    order = sorted(set(shards))
    assert len(order) == 6
    sizes = np.array([(shards == i).sum() for i in order])
    rng = np.random.default_rng(180326)
    indices = rng.integers(0, len(order), size=(30000, len(order)))
    out = {}
    for name in refs:
        by = {}
        for k in ("prefill_s", "decode_s", "wall_s"):

            def means(x):
                v = vector(cols[x], k)
                return np.array([v[shards == i].mean() for i in order])

            a = means(name)
            b = means(candidate)
            if sizes.min() != sizes.max():
                # Resample complete boards, retaining their actual request counts.
                def weighted(x, idx):
                    return (x[idx] * sizes[idx]).sum(1) / sizes[idx].sum(1)

                wa, wb = weighted(a, indices), weighted(b, indices)
                by[k] = dict(
                    ratio=np.average(a, weights=sizes) / np.average(b, weights=sizes),
                    common_shard_ratio=(a / b).tolist(),
                    ci=bounds(wa / wb),
                    saved_ms_ci=bounds((wa - wb) * 1000),
                )
                continue
            by[k] = dict(
                ratio=a.mean() / b.mean(),
                common_shard_ratio=(a / b).tolist(),
                ci=bounds(a[indices].mean(1) / b[indices].mean(1)),
                saved_ms_ci=bounds((a - b)[indices].mean(1) * 1000),
            )
        out[name] = by
    return out


def raw(study, name):
    entries = {}
    for shard in study:
        for row in shard["rows"][name]:
            k = row["input_hash"]
            entries[k] = (shard["manifest"]["devices"], row)
    return entries


def repeat(primary, initial):
    result = {}
    for n in ("bf16", "native", "block", CAND):
        a = raw(primary, n)
        b = (
            raw(initial[0], n)
            if n != CAND
            else raw(initial[1], next(iter(initial[1][0]["rows"])))
        )
        assert a.keys() == b.keys()
        assert all(a[k][0] == b[k][0] for k in a)
        pairs = [(a[k][1], b[k][1]) for k in a]
        count = sum(x["output_hash"] == y["output_hash"] for x, y in pairs)
        result[n] = dict(
            outputs_match=count, questions=len(pairs), delta_ms={}, by_shard=[]
        )
        for key in ("prefill_s", "decode_s", "wall_s"):
            changes = np.array([1000 * (x[key] - y[key]) for x, y in pairs])
            result[n]["delta_ms"][key] = dict(
                mean=float(changes.mean()),
                sd=float(changes.std(ddof=1)),
                median_abs=float(np.median(abs(changes))),
            )
        for d in sorted({row[0] for row in a.values()}):
            rows = [k for k in a if a[k][0] == d]
            result[n]["by_shard"].append(
                dict(
                    devices=d,
                    delta_ms=mean(
                        1000 * (a[k][1]["wall_s"] - b[k][1]["wall_s"]) for k in rows
                    ),
                )
            )
    return result


def subgroups(study):
    # No prompts needed. Verify exact shuffled lookup selector before using its order.
    arms = sorted(study[0]["rows"])
    buckets = defaultdict(dict)
    for r in study:
        meta = r["manifest"]
        sh = meta["shard"]
        keys = [["lookup", i, None] for i in range(408 + 48 * sh, 456 + 48 * sh)]
        random.Random(811733 + sh).shuffle(keys)
        assert meta["input_sha256"] == sha256(json.dumps(keys).encode()).hexdigest()
        for j, (_, i, _) in enumerate(keys):
            fmt = ("english", "chinese", "xml")[i % 3]
            buckets[fmt].setdefault(sh, []).append(
                {arm: r["rows"][arm][j] for arm in arms}
            )
    answer = {}
    rng = np.random.default_rng(18473)
    for fmt, strata in buckets.items():
        assert all(len(x) == 16 for x in strata.values())
        entries = [p for group in strata.values() for p in group]
        ix = (np.arange(6) * 16)[None, :, None] + rng.integers(0, 16, (20000, 6, 16))
        answer[fmt] = dict(n=len(entries), arms={}, paired_native={})
        for arm in arms:
            q = [p[arm] for p in entries]
            answer[fmt]["arms"][arm] = {
                k: mean(p[k] for p in q) for k in ("correct", "fields")
            }
        for metric in ("correct", "fields"):
            delta = np.array(
                [float(p[CAND][metric]) - p["native"][metric] for p in entries]
            )
            answer[fmt]["paired_native"][metric] = dict(
                delta=float(delta.mean()), ci=bounds(delta[ix].mean(axis=(1, 2)))
            )
    return answer


def check_set(rows, held):
    dims, cols = assemble([rows], held)
    assert set(cols) == {"bf16", "native", "block", CAND}
    out = dict(
        n=len(dims),
        compiled=check_compiled(rows),
        telemetry=[],
        replays_per_arm_per_rank=127 * len(dims),
    )
    for r in rows:
        meta = r["manifest"]
        out["telemetry"].append(
            dict(
                shard=meta["shard"],
                devices=meta["devices"],
                order=meta["order"],
                summary=board_info(r),
            )
        )
    if len(rows) == 6:
        out["shard_bootstrap"] = cluster(dims, cols)
    if rows[0]["manifest"].get("retrieval"):
        out["by_format"] = subgroups(rows)
    return out, set(raw(rows, CAND))


def audit(d, hold, retr, git=False, safe=False):
    main = load(d / "rep384.json")
    primary, ids = check_set(main, False)
    out = dict(
        main=primary,
        repeated=repeat(main, [load(d / "baseline384.json"), load(d / "ep384.json")]),
    )
    all_rows = list(main)
    supplemental = []
    if safe:
        first = load(d / "saferep384.json")
        assemble([main, first], False)
        supplemental.extend(first)
    for key, fn, use in [("held", "hold64", hold), ("retrieval", "retr288", retr)]:
        if use:
            rows = load(d / (fn + ".json"))
            out[key], extra = check_set(rows, True)
            assert ids.isdisjoint(extra)
            ids.update(extra)
            all_rows.extend(rows)
            if safe:
                extra_rows = load(d / ("safe" + fn + ".json"))
                assemble([rows, extra_rows], True)
                supplemental.extend(extra_rows)
    out["unique_inputs"] = len(ids)
    out["compiled"] = check_compiled(all_rows, git=git)
    if safe:
        out["no_compression"] = check_compiled(supplemental, "safe", git=git)
        out["no_compression"]["same_arithmetic"] = {}
        one = out["compiled"]["binary_hashes"]
        alt = out["no_compression"]["binary_hashes"]
        for k, v in alt.items():
            out["no_compression"]["same_arithmetic"][k] = one[k] == v
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=Path(__file__).parent / "evidence")
    cli.add_argument("--held", action="store_true")
    cli.add_argument("--retrieval", action="store_true")
    cli.add_argument(
        "--git",
        action="store_true",
        help="compare each recorded worktree source with the locked git object",
    )
    cli.add_argument(
        "--safe",
        action="store_true",
        help="verify the additional conventional Prefill exchange",
    )
    args = cli.parse_args()
    if not __debug__:
        raise ValueError("enable assertions")
    out = audit(args.dir, args.held, args.retrieval, args.git, args.safe)
    print(
        "n",
        out["unique_inputs"],
        "binary versions",
        {k: len(v) for k, v in out["compiled"]["binary_hashes"].items()},
    )
    print("retest output", {k: v["outputs_match"] for k, v in out["repeated"].items()})
    print("BF16 sensitivity", out["main"]["shard_bootstrap"]["bf16"]["wall_s"])
    (args.dir / "robustness.json").write_text(
        json.dumps(out, indent=1, allow_nan=False) + "\n"
    )
