"""Immutable source audit plus paired long-context outcome and speed summaries.

The primary 384 panel is always separate. New QA, mixed holdout and lookup
cohorts remain visible; pooled QA and lookup counts are descriptive. They are
not an extra independent test. Bootstraps condition on shard, domain and panel.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
import json
import math
import numpy as np
from analysis import assemble, load, bounds
from robustness import check_compiled, cluster, DECODE
from seq_audit import arm_checks, symbols, SETS

HERE = Path(__file__).resolve().parent
LOCK = "eb3b0b088855a72f3f18bf880d9d18b4d862c415"
CAND = "seq48late"
TIME = ("wall_s", "prefill_s", "decode_s")
PEERS = ("bf16", "native", "block", "native_sep")


def primary_controls(studies, names, prefix, kind):
    """Use all three concurrent controls from one designated preregistered run."""
    suffix = kind + str(SETS[kind])
    assert kind in ("rep", "hold")
    key = prefix + suffix
    assert key in names and prefix and prefix != "final"
    pos = names.index(key)
    required = {"native", "block", "bf16"}
    for rec in studies[pos]:
        assert set(rec["rows"]) >= required
    # Validate the earlier arms on their own first; repeated measurements
    # cannot go into one keyed column per configuration in assemble().
    before = names.index("finalrep384" if kind == "rep" else "hold64")
    for c in (before, pos):
        assemble([studies[c]], kind != "rep")
    out = []
    for j, panel in enumerate(studies):
        if j != before:
            out.append(panel)
            continue
        if kind == "hold":
            assert all(set(rec["rows"]) == required | {"ep2"} for rec in panel)
            continue
        slim = []
        for rec in panel:
            assert set(rec["rows"]) == required | {CAND}
            slim.append(
                {
                    **rec,
                    "arms": {CAND: rec["arms"][CAND]},
                    "rows": {CAND: rec["rows"][CAND]},
                }
            )
        out.append(slim)
    return out


def cohort_sources(specs, selectors):
    """Bind each cohort to one real measurement per method, with the same commit."""
    base = {name: prefix for name, prefix, _ in specs}
    assert len(base) == len(specs)
    per_kind = {kind: base.copy() for kind in SETS}
    seen = set()
    for method, kind, prefix in selectors:
        if (
            method not in base
            or method == CAND
            or kind not in SETS
            or (kind, method) in seen
            or not prefix.replace("_", "").isalnum()
        ):
            raise ValueError((method, kind, prefix))
        per_kind[kind][method] = prefix
        seen.add((kind, method))
    for kind, sources in per_kind.items():
        if len(set(sources.values())) != len(sources) or "isolated" in sources.values():
            raise ValueError(("repeated measurement source", kind))
    return per_kind


def assemble_all(
    folder, specs, git, controls_rep=None, controls_hold=None, selectors=()
):
    records = []
    inputs = set()
    provenance = {}
    data = defaultdict(list)
    audits = {}
    per_kind = cohort_sources(specs, selectors)
    for kind, n in SETS.items():
        suffix = f"{kind}{n}"
        prefixes = per_kind[kind]
        names = ["final" + suffix, "isolated" + suffix]
        if kind in ("retr", "hold"):
            names.insert(0, suffix)
        names.extend(prefixes[method] + suffix for method, _, _ in specs[1:])
        studies = []
        for name in names:
            path = folder / (name + ".json")
            provenance[name] = sha256(path.read_bytes()).hexdigest()
            current = load(path)
            studies.append(current)
            for method, _, _ in specs:
                if method in current[0]["rows"]:
                    assert name == prefixes[method] + suffix
                    data[method].extend(current)
                    audits.setdefault(method, {})[kind] = arm_checks(current, method)
        refresh = {"rep": controls_rep, "hold": controls_hold}.get(kind)
        if refresh:
            studies = primary_controls(studies, names, refresh, kind)
        dims, cols = assemble(studies, kind != "rep")
        assert len(dims) == n
        labels = set(PEERS) | {method for method, _, _ in specs}
        assert labels <= set(cols)
        for i, (board, shard, domain) in enumerate(dims):
            rows = {key: cols[key][i] for key in sorted(labels)}
            key = rows[CAND]["input_hash"]
            assert key not in inputs and all(
                t["input_hash"] == key and t["domain"] == domain for t in rows.values()
            )
            inputs.add(key)
            records.append((kind, domain, board, shard, rows))
    assert len(inputs) == sum(SETS.values()) == 1440
    assert Counter(r[1] for r in records) == {
        "squad": 512,
        "hotpot": 512,
        "lookup": 416,
    }
    for method, _, lock in specs:
        assert len(data[method]) == 20
        audit = check_compiled(data[method], method, git, lock, method, symbols(method))
        assert set(audit["binary_hashes"]) == symbols(method) | DECODE
        assert audit["rank_manifests"] == 40
        audits[method]["compiled"] = audit
        audits[method]["head"] = lock
        assert (
            sum(
                x["timed_replays_each_rank"]
                for k, x in audits[method].items()
                if k in SETS
            )
            == 1440 * 127
        )
    return provenance, records, audits


def sample_indices(group, rng, rounds):
    blocks = defaultdict(list)
    for j, r in enumerate(group):
        blocks[tuple(r[:4])].append(j)
    return np.concatenate(
        [
            rng.choice(items, (rounds, len(items))).astype(np.int32)
            for items in blocks.values()
        ],
        axis=1,
    )


def exact_mcnemar(won, lost):
    k = won + lost
    return min(
        1.0, math.ldexp(sum(math.comb(k, i) for i in range(min(won, lost) + 1)), 1 - k)
    )


def stats(group, candidates, draws, seed):
    rng = np.random.default_rng(seed)
    variants = list(PEERS) + candidates
    order = dict(sorted(Counter((r[0], r[1]) for r in group).items()))
    secondary = {"fields" if k[1] == "lookup" else "token_f1" for k in order}
    quality = ["correct"] + (sorted(secondary) if len(secondary) == 1 else [])
    columns = quality + list(TIME)

    def get(name, key):
        return np.array([float(r[-1][name][key]) for r in group])

    metrics = {n: {k: get(n, k) for k in columns} for n in variants}
    n = len(group)
    out = dict(
        n=n, strata={f"{a}/{b}": v for (a, b), v in order.items()}, arms={}, paired={}
    )
    for name, m in metrics.items():
        assert all(np.isfinite(t).all() for t in m.values())
        out["arms"][name] = dict(
            hits=int(m["correct"].sum()),
            means={k: float(x.mean()) for k, x in m.items()},
            p95={k: float(np.quantile(m[k], 0.95)) for k in TIME},
            fallback_tiles=int(get(name, "reruns").sum()),
        )
    comparisons = [
        (a, b) for i, a in enumerate(candidates) for b in list(PEERS) + candidates[:i]
    ] + [("native_sep", "native")]
    # Sample paired differences directly. Never subtract two unrelated bootstrap intervals.
    sums = {n: np.zeros((draws, len(columns))) for n in variants}
    for st in range(0, draws, 256):
        ix = sample_indices(group, rng, min(draws - st, 256))
        for name, m in metrics.items():
            for j, k in enumerate(columns):
                sums[name][st : st + len(ix), j] = m[k][ix].mean(1)
    for a, b in comparisons:
        ma, mb = metrics[a], metrics[b]
        delta = ma["correct"] - mb["correct"]
        won = int((delta > 0).sum())
        lost = int((delta < 0).sum())
        row = dict(
            won=won,
            lost=lost,
            paired_exact_p=exact_mcnemar(won, lost),
            same_outputs=sum(
                r[-1][a]["output_hash"] == r[-1][b]["output_hash"] for r in group
            ),
        )
        for j, k in enumerate(columns):
            da, db = sums[a][:, j], sums[b][:, j]
            if k in TIME:
                row[k] = dict(
                    ratio=float(mb[k].mean() / ma[k].mean()),
                    ci=bounds(db / da),
                    saved_ms=float((mb[k] - ma[k]).mean() * 1000),
                    saved_ci_ms=bounds((db - da) * 1000),
                )
            else:
                row[k] = dict(delta=float((ma[k] - mb[k]).mean()), ci=bounds(da - db))
        out["paired"][a + "_vs_" + b] = row
    return out


def summarize(records, candidates, draws, seed):
    panels = {k: [r for r in records if r[0] == k] for k in SETS}
    panels.update(
        hotpot=[r for r in records if r[1] == "hotpot"],
        squad=[r for r in records if r[1] == "squad"],
        qa_total=[r for r in records if r[1] != "lookup"],
        lookup=[r for r in records if r[1] == "lookup"],
        prereg_hotpot=[r for r in records if r[:2] == ("qa", "hotpot")],
        prereg_squad=[r for r in records if r[:2] == ("qa", "squad")],
    )
    for panel in ("rep", "hold"):
        for subject in ("squad", "hotpot", "lookup"):
            subset = [r for r in panels[panel] if r[1] == subject]
            if subset:
                panels[panel + "_" + subject] = subset
    out = {}
    for j, (key, group) in enumerate(panels.items()):
        v = stats(group, candidates, draws, seed + j)
        if key in ("rep", "qa", "retr"):
            dims = [(b, s, d) for _, d, b, s, _ in group]
            cols = {name: [r[-1][name] for r in group] for name in v["arms"]}
            v["board_bootstrap"] = {
                name: cluster(dims, cols, name) for name in candidates
            }
            v["shard_boards"] = [
                next(b for b, z, _ in dims if z == i) for i in range(6)
            ]
        out[key] = v
        a = candidates[-1]
        q = v["paired"][a + "_vs_native"]["correct"]
        print(
            key,
            v["n"],
            {k: r["hits"] for k, r in v["arms"].items()},
            "dEM pp",
            round(100 * q["delta"], 3),
            [round(100 * t, 3) for t in q["ci"]],
            "speed",
            round(v["paired"][a + "_vs_bf16"]["wall_s"]["ratio"], 4),
            flush=True,
        )
    return out


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=HERE / "evidence")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--add", nargs=3, action="append", metavar=("METHOD", "PREFIX", "GIT_SHA")
    )
    p.add_argument(
        "--controls-rep",
        help="Use the named 384-input repetition for all three primary controls.",
    )
    p.add_argument(
        "--controls-hold", help="Prefix of the four-configuration 64-input repetition."
    )
    p.add_argument(
        "--cohort-source",
        nargs=3,
        action="append",
        default=[],
        metavar=("METHOD", "COHORT", "PREFIX"),
        help="Use another measured cohort for the same immutable candidate. Never duplicate rows.",
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--seed", type=int, default=261228)
    p.add_argument("--draws", type=int, default=20000)
    a = p.parse_args()
    specs = [(CAND, "final", LOCK)] + (a.add or [])
    names = [name for name, _, _ in specs]
    assert len(set(names)) == len(specs)
    files, rows, audits = assemble_all(
        a.dir, specs, a.git, a.controls_rep, a.controls_hold, a.cohort_source
    )
    out = dict(
        inputs=len(rows),
        methods=names,
        source_verified=a.git,
        audits=audits,
        files=files,
        definition="Seed + cohort index. Paired, stratified by cohort x domain x board x shard. Exact p-values are descriptive, not evidence of equivalence.",
        draws=a.draws,
        seed=a.seed,
        results=summarize(rows, names, a.draws, a.seed),
    )
    if a.cohort_source:
        out["cohort_sources"] = cohort_sources(specs, a.cohort_source)
    if a.controls_rep:
        out["primary_controls"] = a.controls_rep + "rep384"
    if a.controls_hold:
        out["hold_controls"] = a.controls_hold + "hold64"
    a.output.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
