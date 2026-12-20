"""Assemble and check the block-reduction microstudy from four real graph runs."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import summarize as sm

import reduction

HOME = Path(__file__).resolve().parent
BASE = HOME / "diagnostics" / "reduction" / "results.json"
ARMS = ("D6", "M", "S", "MS")
TAGS = ("normal", "stress", "boundary")
POS = (1, 3, 4, 63, 64, 65, 255, 508, 511, 512, 513, 1023, 2043, 4096, 4341, 8187, 8191)
INPUTS = (
    "3a5b851a19be067af571a50c0fc7eae3ba33cb54590a033bbc64c0c37e9f1cee",
    "c8176ace23abed1a751e6c26f647652a5430ad3e7a2fa9e4c8603613c6840ae4",
)


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def vector(name):
    vec = (HOME / "kernels" / "c8_paged_int8_pv_vector.cce").read_text(encoding="utf8")
    if name != "D6":
        vec = reduction.rewrite(vec, name)
    return sha256(vec.encode()).hexdigest()


def build(args):
    proof = read(args.comparison)
    data = {"comparison": proof, "runs": {}}
    for name, file, cpu in zip(ARMS, args.graph, args.reference, strict=True):
        report = read(file)
        summary = sm.standalone(report)
        checks = read(cpu)
        assert sorted(z["rank"] for z in checks) == [0, 1]
        rows = []
        for i in range(2):
            r = report["ranks"][str(i)]
            c = next(x for x in checks if x["rank"] == i)
            assert c["rows"] == 8192 and c["ctx"] == 32768
            assert len(c["heads"]) == 16
            assert all(h["pv8/contract"]["count"] == 8192 for h in c["heads"].values())
            rows.append(
                {
                    "input": r["sha256"],
                    "update": r["times"],
                    "ready": r["ready"],
                    "future": r["future"],
                    "recovered": r["recovered"],
                    "repeats": r["stats"]["pv8"]["repeat"],
                    "cases": {k: r[k]["pv8"] for k in TAGS},
                    "profile": summary["ranks"][str(i)].get("profiles"),
                    "q_changes": c["qcode_mismatches"],
                    "checks": c["metrics"],
                }
            )
        data["runs"][name] = {
            "vector": vector(name),
            "binaries": report["sha256"],
            "config": report["config"],
            "report": digest(file),
            "rank": rows,
        }
    return data


def validate(d):
    ref = read(HOME / "evidence" / "run.json")
    runs = d["runs"]
    proof = d["comparison"]
    assert set(runs) == set(ARMS) == set(proof["artifacts"])
    assert len({x["binaries"]["pv8"] for x in runs.values()}) == 4
    assert runs["D6"]["binaries"]["pv8"] == ref["binaries"]["pv8_32"]
    assert len(proof["ranks"]) == 2
    checks = {}
    for name in ARMS:
        x = runs[name]
        assert x["vector"] == vector(name) and x["binaries"] == proof["artifacts"][name]
        assert x["binaries"]["s8"] == sm.S8 and len(x["report"]) == 64
        c = x["config"]
        assert c == runs["D6"]["config"]
        assert c["board"] == ref["board"] and c["center_sha256"] == ref["center_sha256"]
        assert c["profile"] == ["s8", "pv8"] and c["fine_pages"] == 6
        assert (
            c["guard_test"]
            and c["future_check"]
            and c["rounds"] == 60
            and not c["wide"]
        )
        assert len(x["rank"]) == 2
        result = []
        for idx, r in enumerate(x["rank"]):
            p = proof["ranks"][idx]["results"]
            assert p["D6"]["changed"] == 0 and p["D6"]["l2"] == 0
            assert (
                len(p[name]["output"]) == 64
                and 0 <= p[name]["changed"] <= 8192 * 16 * 128
            )
            assert (p[name]["changed"] == 0) == (p[name]["output"] == p["D6"]["output"])
            assert r["input"] == INPUTS[idx] and r["repeats"] and r["recovered"]
            assert [z["cut"] for z in r["future"]] == list(POS)
            for z in r["future"]:
                assert (
                    z["checked"] == z["cut"] * 16 * 128
                    and z["visible_changes"] == 0
                    and z["later_changes"] > 0
                )
            for tag, count in zip(TAGS, (0, 128, 64), strict=True):
                t = r["cases"][tag]
                assert (
                    t["reference"] == "s8"
                    and t["rejects"] == count
                    and t["rejection_exact"]
                    and not t["flag_diff"]
                )
                assert 0 <= t["error"]["l2"] < 1
            m = r["checks"]
            assert all(row["count"] == 131072 for row in m.values())
            assert math.isclose(
                m["pv8/s8"]["l2"], r["cases"]["normal"]["error"]["l2"], rel_tol=1e-5
            )
            kept = {}
            for key in ("update", "ready"):
                timed = r[key]
                assert all(len(t) == 60 for t in timed.values())
                kept[key] = sm.pair(timed["s8"], timed["pv8"])
            kept.update(
                changed=p[name]["changed"],
                delta=p[name]["l2"],
                contract=m["pv8/contract"]["l2"],
                c8=m["pv8/s8"]["l2"],
                same_scores=m["pv8/float_pv"]["l2"],
            )
            if idx == 0:
                p = r["profile"]["pv8"]["direct"]
                kept.update(
                    vector=p["aiv_vec_time(us)"] * 0.001,
                    scalar=p["aiv_scalar_time(us)"] * 0.001,
                    cube=p["aic_mac_time(us)"] * 0.001,
                    core=p["Duration(us)"] * 0.001,
                )
            result.append(kept)
        checks[name] = result
    return checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=BASE)
    cli.add_argument("--graph", type=Path, nargs=4)
    cli.add_argument("--reference", type=Path, nargs=4)
    cli.add_argument("--comparison", type=Path)
    a = cli.parse_args()
    if any([a.graph, a.reference, a.comparison]):
        if not all([a.graph, a.reference, a.comparison]):
            cli.error("Provide graph, reference and comparison together")
        d = build(a)
        validate(d)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(json.dumps(validate(read(a.out)), indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
