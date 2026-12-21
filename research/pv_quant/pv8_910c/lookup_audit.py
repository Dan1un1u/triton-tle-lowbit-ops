"""Verify the frozen development scales and retained lookup scores per item."""

import argparse
import json
import math

import numpy as np
from pathlib import Path

import calibrated_audit as panel
import native_audit as native
import record_audit as record
import static_audit
from run import digest


OUT = panel.BASE / "diagnostics" / "lookup_kv"


def source(x, file):
    assert x["pv"]["fixed_kv"]["lookup_driver"] == digest(panel.BASE / "lookup_calibration.py")
    assert x["shadow_only"] and not x["completed"] and not x["pv"]["capture"]
    assert not x["warmups"] and not x["samples"]
    assert x["host_modes"] == ["arg_cache"] and x["prefill_swiglu_arms"] == ["pipe8"]
    ranks = sorted(x["arg_reference"], key=lambda v: v["rank"])
    shadow = sorted(x["pv_shadow"], key=lambda v: v["rank"])
    assert [z["rank"] for z in ranks] == [z["rank"] for z in shadow] == [0, 1]
    assert all(w["verified_layers"] == 127 * 48 and w["graph_fallbacks"] == {} for w in ranks)
    assert all(w["mode"] == "shadow" for w in shadow)
    return {
        "physical": [x["physical_board"], *x["physical_devices"]],
        "replays": [w["graph_calls"] for w in ranks],
        "shadow": [len(w["checks"]) for w in shadow],
        "peak": max(a["l2"] for w in shadow for a in w["checks"]),
        "sha": digest(file), "details": x["pv"]["fixed_kv"],
        "before": x["kv_install"], "after": x["kv_after"],
    }


def collect(i, item, bf16):
    raw = panel.read(item)
    spec = record.plan(record.HERE / "manifest.json")
    rows, tensors = record.check(i, raw, panel.read(bf16), spec)
    return dict(batch=i, spec=raw["pv"]["benchmark"], source=source(raw, item),
                bf16=digest(bf16), records=rows, tensors=tensors)


def check(x, info, table):
    i = x["batch"]
    assert 2 <= i <= 5
    assert x["spec"] == info["batches"][i]
    assert x["source"]["details"]["lookup_driver"] == digest(panel.BASE / "lookup_calibration.py")
    static_audit.inspect(x["source"], table)
    ref = panel.read(record.HERE / "study.json")
    assert x["bf16"] == ref["runs"][i][1]
    assert x["source"]["sha"] != ref["runs"][i][0]
    pos = sum(record.inputs.COUNTS[:i])
    assert len(x["records"]) == 54
    cells = iter(dict(zip(record.fw.HEADER, map(str, t), strict=True)) for t in x["tensors"])
    g = record.fw.new()
    for row, original in zip(x["records"], ref["scores"][pos:pos+54], strict=True):
        assert all(row[k] == original[k] for k in ("item", "domain", "bf16"))
        for arm in ("bf16", "c8", "pv"):
            flag, mask, recovered = row[arm]
            assert type(flag) is bool and len(mask) == 8 and set(mask) <= {0, 1}
            assert sum(mask) <= recovered <= 8 and (not flag or sum(mask) == 8)
        if row["same"]:
            assert row["c8"] == row["pv"]
        record.numeric([g], row["item"], cells, panel.PLAN)
    assert next(cells, None) is None and g["n"] == 54 * 288
    g["affected"] = len(g.pop("fail", []))
    return g


def fmt(x):
    flag, mask, recovered = x
    return [int(flag), sum(mask) / 8, recovered / 8]


def verify(folder, info, table):
    controls = panel.read(native.OUT / "lookup.json")
    native.verify(controls)
    record.verify(record.HERE)
    refs = {w["item"]: w for w in controls["matches"]}
    orig = {w["item"]: w for w in panel.read(record.HERE / "study.json")["scores"][96:]}
    stats, new, change = [], [], []
    for i in range(2, 6):
        doc = panel.load(folder / ("block%02d.json.gz" % i))
        assert i == doc["batch"]
        stats.append(check(doc, info, table))
        for j, row in enumerate(doc["records"]):
            key = row["item"]
            n, stock = refs.pop(key), orig.pop(key)
            assert n["block"] == doc["spec"]["file"] and n["index"] == j
            assert n["bf16"] == fmt(row["bf16"])
            values = [n["bf16"], n["native"], fmt(row["c8"]), fmt(row["pv"])]
            new.append((row["domain"], key, values))
            diff = np.array(values[3], dtype=float) - fmt(stock["pv"])
            change.append((row["domain"], diff))
    assert not refs and not orig and len(new) == 216
    summary = {k: sum(x[k] for x in stats) for k in ("n", "affected", "over", "flags", "rejects")}
    assert summary["n"] == 62208
    summary["peak"] = max(x["peak"] for x in stats)
    summary["global"] = math.sqrt(sum(x["error"] for x in stats) / sum(x["norm"] for x in stats))
    rng = np.random.default_rng(261221)
    draws = []
    for domain in ("chinese", "english", "xml"):
        diffs = np.stack([v for name, v in change if name == domain])
        assert diffs.shape == (72, 3)
        weights = rng.multinomial(72, np.ones(72) / 72, size=5000)
        draws.append((weights @ diffs) / 72)
    delta = {
        "difference": np.mean([v for _, v in change], axis=0).tolist(),
        "interval": np.quantile(np.mean(draws, axis=0), [.025, .975], axis=0).tolist(),
    }
    return {"layers": summary, "calibrated": native.stats(new),
            "calibrated_mixed_vs_stock_mixed": delta}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--fixed", type=Path, default=panel.HOME / "fixed.json")
    p.add_argument("--block", type=int, choices=range(2, 6))
    p.add_argument("--candidate", type=Path)
    p.add_argument("--bf16", type=Path)
    a = p.parse_args()
    info = record.plan(record.HERE / "manifest.json")
    table = panel.scale_ids(panel.read(a.fixed))["dev_pv"]
    if a.block is None:
        result = verify(a.out, info, table)
    else:
        dest = a.out / ("block%02d.json.gz" % a.block)
        if a.candidate:
            x = collect(a.block, a.candidate, a.bf16)
            check(x, info, table)
            panel.save(dest, x)
        doc = panel.load(dest)
        assert doc["batch"] == a.block
        result = {"outputs": check(doc, info, table), "scores": record.compare(doc["records"])}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep checks enabled")
    main()
