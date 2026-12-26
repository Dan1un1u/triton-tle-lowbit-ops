"""Relate the tested single operator, the captured graph and the executed library."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import fixed
import stage


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def origin(path):
    info = read(path / "run.json")
    pci = (path / "device.txt").read_text().split()[0]
    assert re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci)
    render = (path / "device.txt").read_text().split()[1]
    assert render == info["args"][info["args"].index("--gpu") + 1]
    image = (path / "image.txt").read_text().strip()
    assert re.fullmatch("sha256:[0-9a-f]{64}", image)
    for key, h in info["source"].items():
        assert Path(key).name == key and sha(path / key) == h, key
    return dict(
        pci=pci, image=image, scaffold=(path / "commit.txt").read_text().strip(), source=info["source"]
    )


def op_check(path, variant, tail):
    proof = read(path / "op.json")
    assert proof["verified"] and proof["args"]["verify"]
    assert proof["binary"] == sha(path / "pv_wave.so")
    assert proof["stage"] == sha(path / "pv_stage.py")
    assert proof["args"]["tail"] == tail and variant in proof["args"]["variants"]
    cases = []
    for x in proof["tests"]:
        evidence = x["accuracy"][str(variant)]
        assert evidence["elements"] == 33554432
        assert evidence["full_matches_ready"]
        assert evidence["same_l2"] < 0.01 and evidence["missing_l2"] < 0.01
        cases.append((x["dtype"], x["keys"], x["layer"], x["tail"]))
    assert len(set(cases)) == len(cases) and {d for d, n, l, t in cases if n == 32768} == {"bf16", "fp16"}
    return dict(sha256=sha(path / "op.json"), cases=cases, binary=proof["binary"], stage=proof["stage"])


def record(compiled, op, run, *, extra_recall=False):
    a = origin(op)
    b = origin(run)
    assert a["pci"] == b["pci"] and a["image"] == b["image"]
    build = read(compiled / "run.json")
    for file in ("build.sh", "pv_wave.hip"):
        assert sha(compiled / file) == a["source"][file] == b["source"][file] == build["source"][file]
    assert a["source"]["pv_stage.py"] == b["source"]["pv_stage.py"]
    assert a["source"]["risk.py"] == b["source"]["risk.py"]
    assert (
        build["binary"] == sha(compiled / "pv_wave.so") == sha(op / "pv_wave.so") == sha(run / "pv_wave.so")
    )
    assert sha(op / "op.json") == sha(run / "proof.json")
    paired = (run / "paired.json").exists()
    case = run / ("paired.json" if paired else "requests.json")
    d = read(case)
    if paired:
        assert not extra_recall
        checks = fixed.audit(d)
        count = checks["rounds"]
    else:
        (stage.verify_recall if extra_recall else stage.verify)(d)
        count = len(d["samples"])
        assert d["arm"] == "pv"
    assert int(a["pci"][5:7], 16) == d["dispatch"]["pci_bus_id"]
    proof = op_check(op, d["variant"], read(run / "proof.json")["args"]["tail"])
    assert proof["binary"] == d["binary"] and proof["stage"] == d["stage"]
    assert d["coverage"]["32768"]
    if d["variant"] >= 928:
        assert all(
            not ids or any(dt == "bf16" and n == int(key) for dt, n, _, _ in proof["cases"])
            for key, ids in d["coverage"].items()
        )
    for key, layers in d["coverage"].items():
        assert int(key) in (8192, 16384, 24576, 32768)
        assert all(str(l) in set(map(str, range(48))) for l in layers)
    for dtype, n, layer, t in proof["cases"]:
        bucket = d["coverage"].get(str(n), {})
        if str(layer) in bucket:
            assert bucket[str(layer)] == t
    flags = [a for a in build["args"] if a.startswith("-D")]
    assert len(flags) == 1 and re.fullmatch(r"-DPV_FAMILY=[0-9]+", flags[0])
    return dict(
        compile_flags=flags,
        proof=proof,
        pair="fixed" if paired else ("recall" if extra_recall else "natural"),
        policy=d["policy"],
        n=count,
        chunk=d["chunk"],
        variant=d["variant"],
        graph=d["graph_mode"],
        graph_replays=127,
        hits={k: len(v) for k, v in d["coverage"].items()},
        model_evidence=sha(case),
        pci=a["pci"],
        image=a["image"],
        scaffold=b["scaffold"],
        kernel_source=build["source"],
        op_source={
            k: a["source"][k]
            for k in ("pv_op.py", "pv_ref.py", "operator_base.py", "fixtures.py", "pv_stage.py", "risk.py")
        },
        integration_source={
            k: b["source"][k]
            for k in ("pv_model.py", "pv_worker.py", "pv_common.py", "pv_stage.py", "risk.py")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compiled", type=Path)
    p.add_argument("op", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not __debug__ or args.out.exists():
        raise RuntimeError("Use assertions and a new receipt name")
    result = record(args.compiled, args.op, args.run)
    print(result["policy"], result["proof"]["binary"], result["hits"], result["pair"], result["n"])
    args.out.write_text(json.dumps(result, indent=2) + "\n")
