"""Does the same input vary within one mode? Diagnostic only. No admission."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean, median

import host_pair
from quality_matrix import signature
from score import check_cfg, read
from timing import proof, compare, timing
from workload import SETS, PROMPTS, COMMON

START = """
    # Keep the fixed path assertions. This separate diagnostic quantifies
    # natural output variability only, and cannot produce release timing.
    from itertools import combinations
    report["host_modes"]=["arg_cache","typed"]
    report["diagnostic"]="host_stability"
    for host in report["host_modes"]:
        call("guard","pv-guard-audit-"+host,audit=True,host=host)
    patterns=list(combinations(range(4),2))
    def quartet(tag, ordinal):
        slots=patterns[ordinal%len(patterns)]
        rec={"arg_cache":[],"typed":[],"order":[]}
        for slot in range(4):
            host="arg_cache" if slot in slots else "typed"
            rec["order"].append(host)
            x=call("guard",f"pv-guard-replicate-{tag}-{slot}",host=host,free=True)
            assert not x["fixed_decode_workers"] and x["decode_graph_replays"]==127
            rec[host].append(x)
        return rec
    report["repeated_input"]=[quartet(f"anchor-{i}",i) for i in range(6)]
    write(output,report)
"""
DOCUMENTS = """
    for i, (ds, key, ids) in enumerate(prompts):
        assert token_hash(ids)==key
        case=quartet(f"doc-{i}",i//4+i%4)
        report["multi"].append(dict(task=ds,input_sha=key,**case))
        if (i+1)%8==0:
            print("REPLICATES",i+1,flush=True)
            write(output,report)
"""


def counts(left, right):
    assert len(left) == len(right) == 2
    return {
        "arg_disagreement": int(left[0] != left[1]),
        "typed_disagreement": int(right[0] != right[1]),
        "cross_disagreement": sum(a != b for a in left for b in right) / 4,
        "stable_but_disjoint": int(
            left[0] == left[1] and right[0] == right[1] and left[0] != right[0]
        ),
        "all_equal": int(len(set(left + right)) == 1),
    }


def block(group, cfg):
    times = {m: [] for m in host_pair.MODES}
    routes = []
    diffs = []
    for case in group:
        hashes = []
        for host in host_pair.MODES:
            assert case["order"].count(host) == 2 and len(case[host]) == 2
            hashes.append([r["output_token_sha256"] for r in case[host]])
            for row in case[host]:
                assert not row["fixed_decode_workers"]
                routes.append(proof(row, cfg, "guard", row["output_token_sha256"]))
            times[host].append([fmean(v) for v in zip(*map(timing, case[host]))])
        diffs.append(counts(*hashes))
    assert len(routes) == 4 * len(group) and all(r == routes[0] for r in routes)
    return dict(
        groups=len(group),
        requests=4 * len(group),
        route=routes[0],
        counts={k: sum(z[k] for z in diffs) for k in diffs[0]},
        rates={k: fmean(z[k] for z in diffs) for k in diffs[0]},
        wall_ms={k: median(x[-1] for x in v) for k, v in times.items()},
        saved_ms=compare(times["arg_cache"], times["typed"]),
    )


def audit(path, board, original):
    d = read(path)
    model = check_cfg(d, board)
    assert (
        d["completed"]
        and d["diagnostic"] == d["pv"]["fia"]["diagnostic"] == "host_stability"
    )
    assert not d["samples"] and not d.get("free_output") and "host_natural" not in d
    assert len(d["repeated_input"]) == 6
    spec = d["workload"]
    assert spec == d["pv"]["fia"]["workload"] and spec["common"] == COMMON
    assert spec["sha"] == PROMPTS[spec["direction"]]
    rows = d["multi"]
    assert len(rows) == len({r["input_sha"] for r in rows}) == 64
    assert [[z["task"], z["input_sha"]] for z in rows] == spec["order"]
    assert all(sum(z["task"] == k for z in rows) == 16 for k in SETS)
    expected = list(combinations(range(4), 2))
    for i, z in enumerate(rows):
        assert (
            tuple(j for j, key in enumerate(z["order"]) if key == "arg_cache")
            == expected[(i // 4 + i % 4) % 6]
        )
    cfg = d["pv"]
    report = dict(
        board=board,
        model=model,
        config=signature(d),
        diagnostic=d["diagnostic"],
        source=sha256(path.read_bytes()).hexdigest(),
        binding=cfg["fia"]["so"],
        anchor=block(d["repeated_input"], cfg),
        documents=block(rows, cfg),
    )
    if original:
        prior = read(original)
        # Preserve the initial failure and compare it against the repeats.
        assert not prior["completed"] and signature(prior) == signature(d)
        assert (
            prior["physical_board"] == board
            and prior["pv"]["fia"]["so"] == cfg["fia"]["so"]
        )
        modes = host_pair.MODES
        codes = [prior["host_natural"][k]["output_token_sha256"] for k in modes]
        assert codes[0] != codes[1]
        unique = {
            k: {v["output_token_sha256"] for r in d["repeated_input"] for v in r[k]}
            for k in modes
        }
        report["failed_preflight"] = dict(
            source=sha256(original.read_bytes()).hexdigest(),
            generated_equal=False,
            distinct_per_arm={k: len(unique[k]) for k in modes},
            initial_seen={k: [z in unique[k] for z in codes] for k in modes},
        )
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--board", type=int, required=True)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--failed-input", type=Path)
    cli.add_argument("--save", type=Path, required=True)
    a = cli.parse_args()
    a.save.write_text(
        json.dumps(audit(a.input, a.board, a.failed_input), indent=2, sort_keys=True)
        + "\n"
    )
