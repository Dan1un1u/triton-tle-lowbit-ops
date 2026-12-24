"""Audit the balanced five-arm trial, matched native inputs and graph replay."""

import json
import sys
from pathlib import Path

from direct_summary import SIGNED_ARMS as ARMS
from direct_summary import combine, read
from pv_policy import CONTEXTS, resolve


def lines(path):
    return [
        json.loads(s) for s in Path(path).read_text().splitlines() if s.startswith("{")
    ]


def report(directory):
    return json.loads((Path(directory) / "requests.json").read_text())


def offline(paths):
    groups = {}
    target = {
        (n, r, l)
        for n in CONTEXTS[1:]
        for r in range(2)
        for l in range(48)
        if resolve("select", l, n) != "fast"
    }
    pool = []
    for path in paths["screen"]:
        rows = lines(path)
        assert len(rows) == len(target)
        assert {(t["n"], t["rank"], t["layer"]) for t in rows} == target
        groups[Path(path).name] = combine(rows, "ABCFEX")
        pool.extend(rows)
    groups["pooled"] = combine(pool, "ABCFEX")
    for n, v in groups["pooled"].items():
        v["signed_center_wins"] = sum(
            t["metrics"]["E"][2] < t["metrics"]["F"][2] for t in pool if t["n"] == n
        )
    checks = []
    for path in paths["checks"]:
        c = lines(path)
        assert len(c) == 20
        assert all(0 <= t["contract"] < 0.01 and 0 <= t["decode_l2"] < 0.01 for t in c)
        checks.extend(c)
    assert {(x["arm"], x["rank"], x["layer"]) for x in checks} == {
        (a, r, l) for a in ARMS for r in range(2) for l in (16, 24, 36, 47)
    }
    return {"screen": groups, "checks": checks}


def verify_kernel(paths):
    measured = lines(paths["bench"])
    assert len(measured) == 4 and {t["layer"] for t in measured} == {16, 24, 36, 47}
    elf = json.loads(Path(paths["elf"]).read_text())
    for row in report(paths["timing"])["samples"]:
        a = row["arm"]
        for worker in row["workers"]:
            binaries = worker["pv_trial"]["kernels"]
            for replay in measured:
                tier = resolve(a[5:], replay["layer"], 32768)
                obj = binaries[f"{a}_32768_torch.bfloat16_{tier}"]
                local = replay["kernels"][a]
                assert all(obj[k] == local[k] for k in ("n_regs", "spills", "shared"))
                assert local["sections"] == elf[obj["hash"]]
                assert local.setdefault("timed_hash", obj["hash"]) == obj["hash"]
    return measured


def quality(paths, arms=ARMS, block=False):
    codes = {}
    results = {a: [] for a in (*arms, "w8a8")}
    for d in paths["native"]:
        native = read(d, True, False)
        for j, x in enumerate(report(d)["samples"]):
            codes[j + native["start"]] = x["input_token_sha256"], x["retrieval"]["gold"]
        results["w8a8"].extend(native["rows"]["w8a8"])
    assert set(codes) == set(range(216, 280))
    assert len({s[0] for s in codes.values()}) == 64
    for i, d in enumerate(paths["parts"]):
        local = read(d, False, False, signed=True, block=block)
        assert local["start"] == 216 + 16 * i
        for x in report(d)["samples"]:
            assert codes[local["start"] + x["case"]] == (
                x["input_token_sha256"],
                x["retrieval"]["gold"],
            )
        for a in arms:
            results[a].extend(local["rows"][a])
    assert all(len(v) == 64 for v in results.values())
    return {
        "cases": results,
        "totals": {a: list(map(sum, zip(*v))) for a, v in results.items()},
    }


if __name__ == "__main__":
    paths = json.loads(Path(sys.argv[1]).read_text())
    result = offline(paths)
    result["bench"] = verify_kernel(paths)
    result["timing"] = read(paths["timing"], False, True, signed=True)
    if "--timing-only" not in sys.argv:
        result.update(quality(paths))
    print(json.dumps(result, allow_nan=False))
