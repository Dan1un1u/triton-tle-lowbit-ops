"""Audit the locked disjoint panel, using only the redacted exports and lock.

Never use diagnostic and confirmation answers as one pooled test. All clocks
in the output are measured times, not estimates from counting layers.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from analyse import as_rows, matrix, scores, times
from decision import describe
from decompose import aligned, load

HERE = Path(__file__).resolve().parent
ARMS = "ABEF"


def read(path):
    return json.loads(path.read_bytes())


def check_inputs(diagnostic, validation):
    a = load(diagnostic)
    b = load(validation)
    lead, _, _ = aligned(a, ARMS)
    idx, tasks, _ = aligned(b, ARMS)
    assert set(b) in (set(ARMS),set(ARMS+"U"),set(ARMS+"ZU"))
    matched, _, _ = aligned(b, sorted(b))
    assert matched == idx
    assert lead == list(range(384)) and idx == list(range(576))
    assert all(sorted(b[k]) == idx for k in b)
    assert Counter(tasks) == dict(hotpot=240, squad=84, lookup=252)
    hashes = {a["A"][i]["input_sha256"] for i in lead}
    fresh = {b["A"][i]["input_sha256"] for i in idx}
    assert len(hashes) == 384 and len(fresh) == 576 and hashes.isdisjoint(fresh)
    return b


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(lockfile):
    lock = read(lockfile)
    for script, expected in lock["instrumentation"].items():
        assert digest(HERE / script) == expected, script
    return lock


def check_runs(diagnostic, validation, lockfile):
    lock = preflight(lockfile)
    d, v = [read(x / "runs.json") for x in (diagnostic, validation)]
    assert d["same_physical_device"] and v["same_physical_device"]
    prior = {r["config"]["arms"]: r for r in d["runs"].values()}
    if "U" in lock["runs"] and "U" not in prior:
        prior["U"] = prior["ZU"]
    assert all(prior[k]["config"]["dataset"] == lock["preheat_manifest"] for k in lock["runs"])
    assert sorted(lock["runs"]) == sorted(r["config"]["arms"] for r in v["runs"].values())
    preheats = set()
    for run in v["runs"].values():
        cfg = run["config"]
        arms = cfg["arms"]
        assert cfg["panel"] == "unseen" and cfg["dataset"] == lock["manifest"]
        assert not cfg["repeat"] and not cfg["rotate"] and cfg["pages"]
        assert cfg["indices"] == list(range(576)) and run["n"] == 576 * len(arms)
        assert run["vllm"] == prior[arms]["vllm"] and run["graph"] == "FULL_DECODE_ONLY"
        assert cfg["engine"] == prior[arms]["config"]["engine"]
        assert run["methods"] == prior[arms]["methods"]
        assert len(run["preheat"]) == 8
        preheats.add(cfg["preheat"])
        for name, sig in cfg["drivers"].items():
            assert sig == (digest(lockfile) if name == "lock.json" else lock["instrumentation"][name])
        if arms in ("U","ZU"):
            assert cfg["aligned_norm"] == prior[arms]["config"]["aligned_norm"]
            assert run["binaries"] == prior["EF"]["binaries"]
        if arms in ("EF","ZU","U"):
            assert run["audited_layers"] == 48
            assert run["binaries"] == prior[arms]["binaries"] and run["binaries"]["binary"]
            assert run["signatures"] == prior[arms]["signatures"] and len(run["signatures"]) == 2
    assert len(preheats) == 1
    raw = as_rows(validation / "requests.csv")
    names="".join(lock["runs"])
    assert set(names)=={r["arm"] for r in raw}
    assert len(raw) == 576 * len(names)
    assert all(r["phase"] == "main" and int(r["replays"]) == 127 for r in raw)
    for slot in range(4):
        pages = {r["page"] for r in raw if int(r["slot"]) == slot}
        assert len(pages) == 1 and len(next(iter(pages))) == 64
    assert len({r["page"] for r in raw}) == 4


def summarize(diagnostic, validation):
    assert __debug__, "assertions must be enabled"
    check_runs(diagnostic, validation, HERE / "lock.json")
    b = check_inputs(diagnostic, validation)
    result = describe(validation)
    result["no_reused_input_digest"] = True
    result["runs"] = {}
    for arm in sorted(b):
        rows = [b[arm][i] for i in range(576)]
        m = matrix(rows)
        assert np.isfinite(m).all() and np.min(m) > 0
        assert np.min(m[:,2] - m[:,0] - m[:,1]) > -0.1
        if arm == "A":
            base = m.mean(axis=0)
        result["runs"][arm] = dict(scores=scores(rows), time_ms=times(rows),
                                 ratio_of_means_vs_A=(base/m.mean(axis=0)).tolist(),
                                 ordered_batch_means_ms=m.reshape(6,96,3).mean(axis=1).tolist())
    reference = describe(diagnostic)["contrasts"]["EF"]
    result["diagnostic_F_minus_E"] = dict(change=reference["change"],ci=reference["ci"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    out = summarize(args.diagnostic, args.validation)
    (args.validation / "confirm.json").write_bytes((json.dumps(out, indent=2, allow_nan=False)+"\n").encode())
    for k, row in out["runs"].items():
        print(k, round(100*row["scores"]["macro"], 4),
              [round(x, 4) for x in row["ratio_of_means_vs_A"]])
