"""Full 32K FP16 tail across 48 layers on three independently captured prompts.

Bind timings to the actual compiled operator, input manifests and driver.
Keep inputs private. Summarize layer medians without resampling layers as if
they were independent natural-generation requests.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from receipt import origin, read, sha

CASES = ("base", "squad96", "lookup277")
ERR = ("same_l2", "pv_only_l2", "actual_l2", "missing_l2")
MODES = ("ready", "full")


def collect(directory):
    info = origin(directory)
    args = read(directory / "run.json")["args"]
    capture = Path(args[args.index("--inputs") + 1]) / "inputs.json"
    assert read(capture)["complete"]
    data = read(directory / "op.json")
    assert data["stage"] == info["source"]["pv_stage.py"]
    assert data["binary"] == sha(directory / "pv_wave.so")
    return {
        "board": info["pci"],
        "image": info["image"],
        "source": info["scaffold"],
        "files": {
            k: info["source"][k]
            for k in ("fixtures.py", "operator_base.py", "pv_op.py", "pv_ref.py", "pv_wave.hip")
        },
        "manifest": sha(capture),
        "op": sha(directory / "op.json"),
    }


def samples(test, v, rounds):
    assert test["dtype"] == "fp16" and (test["keys"], test["tail"]) == (32768, 256)
    assert test["cache"] == {"q": [0, 0], "k": [0, 0], "v": [0, 0]}
    a = test["accuracy"][str(v)]
    assert a["full_matches_ready"] and a["elements"] == 8192 * 32 * 128
    assert a["missing_waves"] == 8192 and 0 <= a["rescued_waves"] <= 8192
    assert all(math.isfinite(a[k]) and a[k] >= 0 for k in ERR)
    assert a["same_l2"] < 0.01 and a["missing_l2"] < 0.01
    tt = test["time"]
    assert tt["graph_batch"] == 2 and tt["graph_replay_verified"]
    assert tt["variants"][str(v)]["full_matches_ready"]
    t = tt["median_us"]
    assert set(t) == set(tt["samples_us"])
    for label, seq in tt["samples_us"].items():
        assert len(seq) == rounds and all(math.isfinite(x) and x > 0 for x in seq)
        assert t[label] == median(seq)
    result = {m: tuple(t[key + "_" + m] for key in ("vendor", "frozen", "pv" + str(v))) for m in MODES}
    return dict(layer=test["layer"], accuracy=a, **result)


def summary(rows):
    result = {"n": len(rows), "rescues": sum(t["accuracy"]["rescued_waves"] for t in rows)}
    for k in ERR:
        worst = max(rows, key=lambda t: t["accuracy"][k])
        result[k] = dict(
            maximum=worst["accuracy"][k],
            layer=worst["layer"],
            case=worst["case"],
            exceed=sum(x["accuracy"][k] >= 0.01 for x in rows),
        )
    for m in MODES:
        a, b, c = zip(*(t[m] for t in rows), strict=True)
        result[m] = dict(
            vendor_ms=mean(a) / 1e3,
            frozen_ms=mean(b) / 1e3,
            candidate_ms=mean(c) / 1e3,
            vs_vendor=sum(a) / sum(c),
            vs_frozen=sum(b) / sum(c),
            slowest_vs_vendor=min(x / z for x, z in zip(a, c, strict=True)),
            slowest_vs_frozen=min(x / z for x, z in zip(b, c, strict=True)),
            n_faster=sum(x > z for x, z in zip(b, c, strict=True)),
        )
    return result


def analyze(files, binding, capture, proof):
    assert set(binding) == set(files) == set(CASES)
    assert len({x["board"] for x in binding.values()}) == 1
    v = proof["variant"]
    rows = []
    parts = {}
    for case in CASES:
        mark = binding[case]
        assert mark["manifest"] == capture["probes"][case]["frozen"]["digest"]
        assert mark["image"] == proof["image"] and mark["source"] == proof["scaffold"]
        assert mark["files"]["pv_wave.hip"] == proof["kernel_source"]["pv_wave.hip"]
        assert all(mark["files"][k] == proof["op_source"][k] for k in mark["files"] if k != "pv_wave.hip")
        assert sha(files[case]) == mark["op"]
        data = read(files[case])
        assert data["verified"] and data["args"]["verify"] and data["args"]["variants"] == [v]
        assert (data["binary"], data["stage"]) == (proof["proof"]["binary"], proof["proof"]["stage"])
        assert [x["layer"] for x in data["tests"]] == list(range(48))
        rounds = data["args"]["rounds"]
        assert rounds >= 11
        this = [dict(case=case, **samples(t, v, rounds)) for t in data["tests"]]
        rows.extend(this)
        parts[case] = summary(this)
    return dict(variant=v, board=binding["base"]["board"], groups=parts, combined=summary(rows))


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=3, type=Path, metavar=("BASE", "SQUAD", "LOOKUP"))
    p.add_argument("--release", help="Evidence prefix, e.g. b74g")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "evidence")
    a = p.parse_args()
    if a.collect:
        out = {k: collect(d) for k, d in zip(CASES, a.collect, strict=True)}
    else:
        if not a.release:
            p.error("Provide --release or --collect")
        path = lambda name: a.root / (a.release + "-" + name + ".json")
        out = analyze(
            {k: path("span-" + k) for k in CASES},
            read(path("span-receipt")),
            read(path("capture")),
            read(path("receipt")),
        )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
