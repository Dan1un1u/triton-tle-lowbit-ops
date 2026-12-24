"""Check per-request evidence and export only aggregate measurements and per-case counts."""

import json
import sys
from pathlib import Path
from statistics import mean

from direct_summary import BLOCK_ARMS as ARMS
from direct_summary import read
from pv_policy import CONTEXTS, resolve
from signed_summary import lines, quality, report, verify_kernel


def weighted(rows):
    by_n = {}
    for n in CONTEXTS[1:]:
        subset = [t["metrics"] for t in rows if t["n"] == n]
        groups = {}
        for method in subset[0]:
            v = list(map(sum, zip(*(r[method] for r in subset))))
            groups[method] = [
                100 * (v[i] / v[j]) ** 0.5 for i, j in [(0, 1), (2, 3), (4, 1)]
            ]
        by_n[n] = {"groups": len(subset), "percent": groups}
    return by_n


def replay(paths):
    rows = []
    target = {
        (n, r, l)
        for n in CONTEXTS[1:]
        for r in (0, 1)
        for l in range(48)
        if resolve("select", l, n) != "fast"
    }
    for p in paths["screen"]:
        group = lines(p)
        assert len(group) == len(target)
        assert {(x["n"], x["rank"], x["layer"]) for x in group} == target
        rows.extend(group)
    checks = [v for f in paths["checks"] for v in lines(f)]
    assert len(checks) == 40
    assert {(x["arm"], x["layer"], x["rank"]) for x in checks} == {
        (a, l, r) for a in ARMS for l in [16, 24, 36, 47] for r in (0, 1)
    }
    assert all(0 <= v["contract"] < 0.01 and 0 <= v["decode_l2"] < 0.01 for v in checks)
    return {"checks": checks, "screen": weighted(rows), "bench": verify_kernel(paths)}


def profile(p):
    q = read(p, False, True, block=True, graph_probe=True)
    totals = {a: [] for a in ARMS}
    for row in report(p)["samples"]:
        a = row["arm"]
        for t in sorted(row["workers"], key=lambda w: w["rank"]):
            seg = t["segments"]
            assert [s["step"] for s in seg] == [1, 19, 37, 55, 73, 91, 109, 127]
            for s in seg:
                assert all(
                    s["calls"][k] == 48
                    for k in (
                        "attn_pages",
                        "attn_merge",
                        "kv_store",
                        "qkv",
                        "o_proj",
                        "moe",
                        "attention_kv",
                    )
                )
                assert abs(sum(s["exclusive_ms"].values()) - s["graph_ms"]) < 0.0001
            totals[a].append(
                {
                    k: 127 * mean(s["exclusive_ms"][k] for s in seg)
                    for k in seg[0]["exclusive_ms"]
                }
            )
    return {
        "ms_per_rank_request": totals,
        "mean_ms": {
            a: {k: mean(t[k] for t in v) for k in v[0]} for a, v in totals.items()
        },
        "trajectory": q["trajectory"],
    }


def outer(p, trajectory):
    r = report(p)
    assert r["completed"] and r["effective_graph"] == "FULL_DECODE_ONLY"
    assert [r["input_token_sha256"], r["output_token_sha256"]] == trajectory
    assert len(r["samples"]) == 18
    names = ["full_select", "full_center127", "full_block127"]
    data = {a: [] for a in names}
    for i, row in enumerate(r["samples"]):
        a = row["arm"]
        order = [names[(j + i // 3) % 3] for j in range(3)]
        assert a == (order if i < 9 else order[::-1])[i % 3]
        assert row["output_token_sha256"] == trajectory[1]
        streams = []
        for t in sorted(row["workers"], key=lambda w: w["rank"]):
            vals = t["replay_ms"]
            assert len(vals) == t["graph_replays"] == 127 and min(vals) > 0
            assert t["pv_trial"]["arm"] == a
            assert t["pv_trial"]["verified_layer_names"] == {
                str(n): 48 for n in CONTEXTS
            }
            assert all(
                z["rerun_tiles"] == 0 for z in t["prefill_domain_guard"].values()
            )
            streams.append(vals)
        assert len(streams) == 2
        ms = row["decode_s"] * 1000
        per_rank = list(map(sum, streams))
        data[a].append(
            {
                "decode_ms": ms,
                "by_rank": per_rank,
                "mean_graph_ms": mean(per_rank),
                "rest_ms": ms - mean(per_rank),
            }
        )
    return data


if __name__ == "__main__":
    paths = json.loads(Path(sys.argv[1]).read_text())
    result = replay(paths)
    result["profile"] = profile(paths["profile"])
    if "--probe" not in sys.argv:
        time = result["timing"] = read(paths["timing"], False, True, block=True)
        assert time["trajectory"] == result["profile"]["trajectory"]
        if "--timing" not in sys.argv:
            result.update(quality(paths, ARMS, block=True))
            for f in paths["ixlogs"]:
                log = Path(f).read_text(errors="replace")
                assert "FLAGOS_T150_IXFORMER W8A8" in log
                for rank in (0, 1):
                    for phase in ("prefill", "decode"):
                        assert any(
                            f"Worker_TP{rank} " in s
                            and f"FLAGOS_T150_PAGED {phase} ixFormer torch.bfloat16"
                            in s
                            for s in log.splitlines()
                        )
            result["outer"] = outer(paths["outer"], time["trajectory"])
    print(json.dumps(result, allow_nan=False))
