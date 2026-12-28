"""Analyze verified shards. Prompt-paired resampling by physical board & domain."""

import argparse
import qa_extra
from collections import Counter
from pathlib import Path
import json
import numpy as np


def load(path):
    return json.loads(path.read_bytes())


def assemble(studies, held=False):
    retrieval = bool(studies[0][0]["manifest"].get("retrieval"))
    qa = bool(studies[0][0]["manifest"].get("qa704"))
    assert not (qa and retrieval)
    assert held or not (retrieval or qa)
    n = 2 if held and not (retrieval or qa) else 6
    ncase = (48 if retrieval else 32) if held else 64
    dims = {}
    cols = {}
    physical = {}
    domains = (
        ({"lookup": 48} if retrieval else {"squad": 16, "lookup": 16})
        if held
        else {"hotpot": 32, "squad": 16, "lookup": 16}
    )
    frozen = load(Path(__file__).parent.parent / "pv_quant/stage_pairs.json")
    fixed = {r["values"]["block"]["input_hash"] for r in frozen}
    source = {}
    for study in studies:
        assert len(study) == n
        assert {int(x["manifest"]["shard"]) for x in study} == set(range(n))
        current = set(study[0]["rows"])
        for rec in study:
            meta = rec["manifest"]
            assert bool(meta.get("heldout")) == held
            assert bool(meta.get("retrieval")) == retrieval
            a, b = map(int, meta["devices"].split(","))
            assert a % 2 == 0 and b == a + 1
            board = a // 2
            j = meta["shard"]
            assert physical.setdefault(j, board) == board
            assert bool(meta.get("qa704")) == qa
            if qa:
                domains = qa_extra.counts(j)
                ncase = sum(domains.values())
            assert meta["samples"] == ncase and set(rec["rows"]) == current
            for name, data in rec["rows"].items():
                run = rec["arms"][name]
                assert run["natural"] and run["replays_by_rank"] == {
                    "0": ncase * 127,
                    "1": ncase * 127,
                }
                assert run["graph"] == "FULL_DECODE_ONLY"
                if "pv_sources" in run:
                    assert (
                        source.setdefault("pv", run["pv_sources"]) == run["pv_sources"]
                    )
                if "mlp" in run:
                    # Pin the arithmetic files. Different wrapper-only instrumentation is reported.
                    for path, h in run["mlp"]["sources"].items():
                        if path.endswith(
                            (
                                "kernels.py",
                                "routing.py",
                                "mlp_candidate.py",
                                "t150_moe.py",
                                "swiglu.py",
                                "router_split.py",
                                "fanout.py",
                                "down_store.py",
                                "order.py",
                                "rounding.py",
                                "top8.py",
                                "tp_codec.py",
                                "tp_path.py",
                                "peer_combine.py",
                                "decode_packet.py",
                                "tp_precision.py",
                                "tp_modes.py",
                                "tp_float.py",
                                "stripe.py",
                                "tp_nine.py",
                                "seq_path.py",
                                "seq_down.py",
                                "seq_joint.py",
                                "seq_shard.py",
                                "seq_interleave.py",
                                "seq_uneven.py",
                                "seq_stream.py",
                                "seq_contiguous.py",
                                "seq_precision.py",
                                "owner_split.py",
                                "seq_push.py",
                            )
                        ):
                            assert source.setdefault((name, path), h) == h
                if qa:
                    qa_extra.check(data, j, meta["input_sha256"])
                assert len(data) == ncase
                assert Counter(x["domain"] for x in data) == domains
                label = name
                if "separate_prefill_rope" in meta:
                    assert (
                        name in ("native", "bf16")
                        and run["out_of_place"] == [[192] * (ncase + 2)] * 2
                    )
                    label = name + "_sep"
                d = cols.setdefault(label, {})
                for row in data:
                    h = row["input_hash"]
                    assert (h in fixed) != held
                    assert h not in d
                    assert dims.setdefault(h, (board, j, row["domain"])) == (
                        board,
                        j,
                        row["domain"],
                    )
                    d[h] = row
                    for metric in ("prefill_s", "decode_s", "wall_s"):
                        assert np.isfinite(row[metric]) and row[metric] > 0
                    assert (
                        row["wall_s"] >= row["prefill_s"] + row["decode_s"] - 0.000001
                    )
    assert len(dims) == (704 if qa else n * ncase) and all(
        set(d) == set(dims) for d in cols.values()
    )
    assert {"bf16", "native", "block"} <= set(cols)
    ids = sorted(dims)
    return [dims[i] for i in ids], {
        name: [d[i] for i in ids] for name, d in cols.items()
    }


def bounds(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def analyze(dims, cols, seed=261228, rounds=20000):
    m = len(dims)
    boards = np.array([x[0] for x in dims])
    domain = np.array([x[2] for x in dims])
    types = sorted(set(domain))
    index = {}
    rng = np.random.default_rng(seed)
    for d in types:
        groups = [
            np.flatnonzero((domain == d) & (boards == b)) for b in np.unique(boards)
        ]
        index[d] = np.hstack([rng.choice(g, (rounds, len(g))) for g in groups]).astype(
            np.int32
        )
    index["all"] = np.hstack(list(index.values()))
    metrics = ["prefill_s", "decode_s", "wall_s"]

    def vec(name, key):
        return np.array([float(row.get(key, np.nan)) for row in cols[name]])

    def mask(d):
        return np.ones(m, dtype=bool) if d == "all" else domain == d

    def scores(d):
        return ["correct"] + (
            [] if d == "all" else ["fields" if d == "lookup" else "token_f1"]
        )

    report = dict(
        n=m,
        method=dict(rounds=rounds, seed=seed, strata="board x domain; paired inputs"),
        arms={},
        paired={},
    )
    for name in cols:
        summary = report["arms"][name] = dict(
            speed={}, quality={}, boards={}, reruns=int(vec(name, "reruns").sum())
        )
        for k in metrics + ["tpot_ms"]:
            v = vec(name, k)
            summary["speed"][k] = dict(
                mean=float(v.mean()),
                median=float(np.median(v)),
                p95=float(np.quantile(v, 0.95)),
                std=float(v.std(ddof=1)),
            )
        for b in np.unique(boards):
            summary["boards"][str(b)] = {
                k: float(vec(name, k)[boards == b].mean()) for k in metrics
            }
        for d in index:
            sub = mask(d)
            summary["quality"][d] = dict(
                n=int(sub.sum()),
                hits=int(vec(name, "correct")[sub].sum()),
                **{k: float(vec(name, k)[sub].mean()) for k in scores(d)},
            )
        summary["macro_em"] = float(
            np.mean([summary["quality"][d]["correct"] for d in types])
        )
    for name in cols:
        refs = ["bf16", "native", "block"]
        if name in refs:
            refs = refs[: refs.index(name)]
        else:
            for arm in (
                "dual_wide",
                "dual_wide_d_down_r_both",
                "dual_wide_d_down_r_both_split",
                "dual_flow_d_down_r_both_split",
                "dual_plan_d_down_r_both_split",
                "dual_plan_d_down_r_both_split_window",
                "dual_plan_d_down_r_both_split_window_exact",
                "dual_plan_d_down_r_both_split_window_exact_boundary",
                "dual_plan_d_down_r_both_split_window_exact_boundary_e2g32",
                "dual_square_d_down_r_both_split_window_exact_boundary_e2g32",
                "dual_square_d_down_r_both_split_window_exact_boundary_e2g32_packet",
            ):
                if arm == name:
                    break
                if arm in cols:
                    refs.append(arm)
        if name in ("ep2", "safe", "block") or name.startswith("seq"):
            refs.extend(n for n in ("native_sep", "bf16_sep") if n in cols)
        if name.startswith("seq"):
            refs.extend(n for n in ("ep2", "safe") if n in cols)
        if name.startswith("seq"):
            refs.extend(
                n for n in ("seq48", "seq48late", "seq48bf") if n in cols and n != name
            )
        if name == "ep2" and "safe" in cols:
            refs.append("safe")
        for base in refs:
            match = sum(
                a["output_hash"] == b["output_hash"]
                for a, b in zip(cols[name], cols[base])
            )
            p = report["paired"][name + "_vs_" + base] = dict(
                same_outputs=match, speed={}, quality={}
            )
            for k in metrics:
                a, b = vec(base, k), vec(name, k)
                sa = a[index["all"]].mean(1)
                sb = b[index["all"]].mean(1)
                per = {
                    str(v): float(a[boards == v].mean() / b[boards == v].mean())
                    for v in np.unique(boards)
                }
                omit = (
                    [
                        float(a[boards != v].mean() / b[boards != v].mean())
                        for v in np.unique(boards)
                    ]
                    if len(per) > 1
                    else []
                )
                p["speed"][k] = dict(
                    ratio=float(a.mean() / b.mean()),
                    ci=bounds(sa / sb),
                    saved_ms=float(1000 * (a - b).mean()),
                    saved_ci_ms=bounds((sa - sb) * 1000.0),
                    faster=int((a > b).sum()),
                    by_board=per,
                    omit_one_board=omit,
                )
            for d, ix in index.items():
                delta = vec(name, "correct") - vec(base, "correct")
                q = p["quality"][d] = dict(
                    won=int((delta[mask(d)] > 0).sum()),
                    lost=int((delta[mask(d)] < 0).sum()),
                )
                for k in scores(d):
                    x = vec(name, k) - vec(base, k)
                    q[k] = dict(
                        delta=float(x[mask(d)].mean()), ci=bounds(x[ix].mean(1))
                    )
            q = vec(name, "correct") - vec(base, "correct")
            p["macro_em"] = dict(
                delta=report["arms"][name]["macro_em"]
                - report["arms"][base]["macro_em"],
                ci=bounds(np.mean([q[index[d]].mean(1) for d in types], axis=0)),
            )
    b = report["arms"]["bf16"]["speed"]["wall_s"]["mean"]
    report["goals"] = {
        str(k): dict(
            budget_s=b / k,
            remaining_ms={
                name: 1000 * (v["speed"]["wall_s"]["mean"] - b / k)
                for name, v in report["arms"].items()
            },
        )
        for k in (1.65, 1.67, 1.70, 1.71, 1.72, 1.75, 1.80)
    }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path, nargs="+")
    cli.add_argument("--held", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not __debug__:
        raise ValueError("assertions required")
    r = analyze(*assemble([load(f) for f in args.runs], args.held))
    args.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    for label, arm in r["arms"].items():
        print(
            label,
            *[
                round(arm["speed"][k]["mean"], 5)
                for k in ("prefill_s", "decode_s", "wall_s")
            ],
            "hits",
            arm["quality"]["all"]["hits"],
            "reruns",
            arm["reruns"],
        )
    for key, val in r["paired"].items():
        print(
            key,
            round(val["speed"]["wall_s"]["ratio"], 5),
            val["speed"]["wall_s"]["ci"],
            val["same_outputs"],
        )
