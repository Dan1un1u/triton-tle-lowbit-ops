"""Compare the two FP32 normalization limits on the same 64 or 256 natural prompts."""

import argparse
import collections
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from quality_matrix import signature
import workload as w
from score import check_cfg, read, tensor_rows, pointer
from timing import compare as differences
from workload_audit import check_run, compare, agreement, mean_times


def old_copy(data, large=False):
    _, count, _ = w.population(large)
    pair = data["matched_mass"]
    assert len(pair) == len(data["multi"]) == count * 4
    old = deepcopy(data["pv"])
    switch = old["mass_limits"]
    assert (
        switch["paired"]
        and switch["legacy"]["limit"] == 52
        and switch["wide"]["limit"] == 68
    )
    assert switch["wide"]["sha"] != switch["legacy"]["sha"]
    for obj in old["fusion_policy"]["series"].values():
        assert obj["sha"] == switch["wide"]["sha"]
        obj.update(binary=switch["legacy"]["binary"], sha=switch["legacy"]["sha"])
    before = []
    for i, (x, y) in enumerate(zip(pair, data["multi"])):
        order = ["legacy", "wide"]
        if (i // 4 + i % 4 + int(data["workload"]["direction"] == "reverse")) % 2:
            order.reverse()
        assert x["order"] == order
        assert (x["task"], x["input_sha"]) == (y["task"], y["input_sha"])
        assert x["wide"] == y["metrics"]
        before.append(dict(y, metrics=x["legacy"]))
    return dict(data, pv=old, multi=before)


def batches(opt):
    board = opt.board
    large = opt.large
    _, count, _ = w.population(large)
    output = dict(board=board, sources={}, arms={}, ordered=opt.ordered)

    def get(name, src):
        p = pointer(src, name)
        key = sha256(p.read_bytes()).hexdigest()
        assert name not in output["sources"] and key not in output["sources"].values()
        output["sources"][name] = key
        return read(p)

    expected = {}
    checkpoints = set()
    for ds, (_, _, counts, _) in w.SETS.items():
        bench = get("n-" + ds, opt.native)
        checkpoints.add(check_cfg(bench, board, True))
        expected[ds] = {r["input_sha"] for r in bench["tasks"]}
        assert len(expected[ds]) == sum(counts) == len(bench["tasks"])
        assert all(t["replays"] == [127, 127] for t in bench["tasks"])
    reference = get(opt.ctl, opt.dir)
    checkpoints.add(check_cfg(reference, board))
    ctl = signature(reference)
    assert reference["completed"] and not reference["pv"].get("mass_limits")
    assert ("reduction" in ctl) == opt.ordered
    stats = {k: {} for k in ("bf16", "legacy", "wide")}
    ids = {k: {} for k in stats}
    labels = collections.defaultdict(dict)
    for lab in opt.bf16:
        b = get(lab, opt.dir)
        d, t, _, _ = check_run(b, board, expected, "bf16", large=large)
        assert d not in stats["bf16"]
        stats["bf16"][d] = t
        labels["bf16"][d] = lab
        ids["bf16"][d] = {
            (r["task"], r["input_sha"]): r["metrics"]["output_token_sha256"]
            for r in b["multi"]
        }
    paired = {}
    for lab in opt.cases:
        case = get(lab, opt.dir)
        assert case["kv_install"] == case["kv_after"]
        checkpoints.add(check_cfg(case, board))
        for name, z in (("legacy", old_copy(case, large)), ("wide", case)):
            d, t, sig, route = check_run(
                z, board, expected, "ordered" if opt.ordered else "fused", large=large
            )
            if name == "legacy":
                assert sig == ctl
            else:
                assert (
                    dict(sig, variants=ctl["variants"]) == ctl
                    and sig["variants"] != ctl["variants"]
                )
            assert sig == output.setdefault(name + "_config", sig)
            key = "mixPrev16" if name == "legacy" else "mix16"
            assert route == {"control16": 24, key: 108, "pv16": 12}
            assert route == output.setdefault(name + "_calls", route)
            assert d not in stats[name]
            stats[name][d] = t
            labels[name][d] = lab
            ids[name][d] = {
                (r["task"], r["input_sha"]): r["metrics"]["output_token_sha256"]
                for r in z["multi"]
            }
        for k, v in zip(case["matched_mass"], case["multi"]):
            key = (v["task"], v["input_sha"])
            paired.setdefault(key, []).append(k["order"][0])
    assert len(checkpoints) == 1
    assert len(paired) == count * 4 and all(
        sorted(v) == ["legacy", "wide"] for v in paired.values()
    )
    output["model"] = checkpoints.pop()
    keys = w.ordered(expected, "forward", large)
    if large:
        assert not set(keys).intersection(w.ordered(expected, "forward"))
    output["selection"] = dict(first_per_task=16 if large else 0, count_per_task=count)
    means = {}
    for name, loads in stats.items():
        assert set(loads) == {"forward", "reverse"}
        means[name] = {k: mean_times([a[k] for a in loads.values()]) for k in keys}
        result = output["arms"][name] = dict(
            per_input_ms=[means[name][k] for k in keys],
            per_launch={
                labels[name][d]: mean_times(list(t.values())) for d, t in loads.items()
            },
            repeat_128=agreement(ids[name]),
        )
        if name != "bf16":
            result["vs_bf16"] = compare(
                {k: (means["bf16"][k], means[name][k]) for k in keys}, large=large
            )
    output["paired"] = compare(
        {k: (means["legacy"][k], means["wide"][k]) for k in keys}, large=large
    )
    output["ms"] = differences(
        *[[means[v][k] for k in keys] for v in ("legacy", "wide")]
    )
    output["same_output_by_arm"] = {
        d: sum(ids["legacy"][d][k] == ids["wide"][d][k] for k in keys)
        for d in w.DIRECTIONS
    }
    return output


def histogram(folder, prefix):
    from campaign import parts

    by_location = collections.Counter()
    rank_stats = {}
    seen = set()
    values = collections.defaultdict(list)
    for name, j, _ in parts():
        p = pointer(folder, f"{prefix}-{name}{j}")
        data = read(p)
        assert data["retrieval_completed"] and data["pv"]["all_documents"]
        check_cfg(data, data["physical_board"])
        assert data["pv"]["fusion_policy"]["fp16_scores"]
        rank_stats[f"{name}{j}"] = sha256(p.read_bytes()).hexdigest()
        for z in data["retrieval"]:
            h = z["input_token_sha256"]
            assert h not in seen
            seen.add(h)
            n = 0
            for r in tensor_rows(p.parent, z):
                if r["rejects"]:
                    by_location[(r["rank"], r["layer"], r["context"])] += r["rejects"]
                    n += r["rejects"]
            values[name].append(n)
    assert len(seen) == 1627
    return dict(
        sources=rank_stats,
        by_location=[
            dict(rank=r, layer=lid, context=c, rejected=v)
            for (r, lid, c), v in sorted(by_location.items())
        ],
        by_task={
            k: dict(
                n=len(v),
                any=sum(bool(z) for z in v),
                total=sum(v),
                median=median(v),
                peak=max(v),
            )
            for k, v in values.items()
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep Python assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", required=True, type=Path)
    cli.add_argument("--board", type=int)
    cli.add_argument("--native", type=Path)
    cli.add_argument("--bf16", nargs=2)
    cli.add_argument("--cases", nargs=2)
    cli.add_argument("--ordered", action="store_true")
    cli.add_argument("--ctl")
    cli.add_argument("--large", action="store_true")
    cli.add_argument("--histogram")
    cli.add_argument("--save", required=True, type=Path)
    a = cli.parse_args()
    result = histogram(a.dir, a.histogram) if a.histogram else batches(a)
    with a.save.open("x") as h:
        print(json.dumps(result, indent=2, allow_nan=False), file=h)
