"""Short, untimed development regression on prior V clipping failures.

Selected from 1099 after seeing its worst tensors. This is not a random sample,
a downstream score, or a substitute for the independent full-panel checks.
The reference and numerical implementation are both the caller's checked-out
source. Never install a prior benchmark library in place of the developer's.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

# (shard, question, total KV, layer), all zero-based, from grid-1099.
SITES = (
    (0, 57, 24576, 19),
    (2, 24, 24576, 25),
    (4, 16, 16384, 19),
    (5, 3, 24576, 19),
    (5, 23, 24576, 19),
)
KEYS = (8192, 16384, 24576, 32768)
METRICS = ("same_l2", "pv_only_l2", "algorithm_l2", "actual_l2")
POSITIONS = sorted(
    {(n, l) for n in KEYS for l in (0, 45)} | {(8192, 21)} | {(n, l) for _, _, n, l in SITES}
)
CASES = sorted({site[:2] for site in SITES})


def evidence(verified, files):
    """Check all four replayed chunks before paying to load the model."""
    import receipt

    info = receipt.origin(verified)
    op = receipt.read(verified / "op.json")
    # Files affecting measurement and inference must be the same tree.
    for key in (
        "pv_worker.py",
        "pv_common.py",
        "pv_ref.py",
        "pv_stage.py",
        "risk.py",
        "pv_wave.hip",
        "pressure.py",
        "sensitive.py",
        "repair_math.py",
    ):
        assert info["source"][key] == receipt.sha(files / key), key
    versions = op["args"]["variants"]
    assert versions and len(set(versions)) == len(versions)
    proof = receipt.op_check(verified, versions[0], 256)
    assert all(receipt.op_check(verified, v, 256) == proof for v in versions[1:])
    assert all(("bf16", n, 47, 256) in proof["cases"] for n in KEYS)
    return dict(pci=info["pci"], image=info["image"], replay=proof["sha256"], variants=versions)


def validate(data):
    assert data["complete"] and data["natural"] and data["purpose"] == "selected_development_regression"
    assert data["graph_mode"] == "FULL_DECODE_ONLY" and data["chunk"] == 8192
    assert data["input_tokens"] == 32768 and data["output_tokens"] == 128 and data["pages"] == 520
    assert data["sampling"] == [0, 0, 128, True]
    assert data["variant"] in data["tested"]["variants"]
    assert data["dispatch"]["visible_devices"] == 1
    assert data["dispatch"]["pci_bus_id"] == int(data["tested"]["pci"][5:7], 16)
    assert data["policy"] == f"P127-{data['variant']}-8192-16384-24576-32768-tail256"
    assert data["coverage"] == {str(n): {str(i): 256 for i in range(48)} for n in KEYS}
    assert [(r["shard"], r["index"]) for r in data["samples"]] == CASES
    assert len(data["warmup"]) == 1 and len({r["input_hash"] for r in data["samples"]}) == len(CASES)
    values = []
    for r in data["warmup"] + data["samples"]:
        assert r["graphs"] == 127 and r["forced"] == 0 and r["hits"] == [48] * 4
        assert all(re.fullmatch(r"[a-f0-9]{64}", r[k]) for k in ("input_hash", "output_hash"))
        assert [(x["keys"], x["layer"]) for x in r["checked"]] == POSITIONS
        for x in r["checked"]:
            assert x["elements"] == 33554432
            assert all(math.isfinite(x[k]) and x[k] >= 0 for k in METRICS)
            assert x["shifts"] == len(x["cuts"]) <= 4
        if r["domain"] == "warmup":
            assert r is data["warmup"][0]
        else:
            assert r["domain"] in ("hotpot", "squad", "lookup")
            values.extend(r["checked"])
    assert len(values) == len(CASES) * len(POSITIONS)
    return dict(
        variant=data["variant"],
        cases=len(CASES),
        tensors=len(values),
        largest={k: max(r[k] for r in values) for k in METRICS},
        at_least_one_percent={k: sum(r[k] >= 0.01 for r in values) for k in METRICS},
    )


def check_run(root):
    import receipt

    data = receipt.read(root / "pressure.json")
    run = receipt.read(root / "run.json")
    meta = receipt.origin(root)
    assert data["tested"] == run["pressure"]
    assert meta["pci"] == data["tested"]["pci"] and meta["image"] == data["tested"]["image"]
    assert receipt.sha(root / "proof.json") == data["tested"]["replay"]
    assert data["binary"] == receipt.sha(root / "pv_wave.so")
    assert data["stage"] == receipt.sha(root / "pv_stage.py")
    return validate(data)


def execute(variant):
    from bw1000_official_aiter_graph import publish
    from pv_common import (
        BASE,
        CASE_HASH,
        inputs,
        install,
        natural_request,
        read_inputs,
        rpc,
        sampler,
    )
    from risk import FRONT
    from vllm import LLM

    assert variant in FRONT
    tested = json.loads(Path("run.json").read_bytes())["pressure"]
    assert variant in tested["variants"]
    assert hashlib.sha256(Path("proof.json").read_bytes()).hexdigest() == tested["replay"]
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="sensitive.Audit",
    )
    engine = LLM(**options)
    report = install(engine, True, True)
    report.update(rpc(engine, "arm_pv", variant, list(KEYS), 256))
    assert report["dispatch"]["pci_bus_id"] == int(tested["pci"][5:7], 16)
    assert rpc(engine, "install_sensitive", True, variant, set(POSITIONS))
    assert rpc(engine, "select_pv", True)
    examples, _ = read_inputs(sorted({a for a, b in CASES}), 0)
    records = [(s, i, e) for s, i, e in examples if (s, i) in CASES]
    assert [(s, i) for s, i, _ in records] == CASES
    params = sampler(True)
    report.update(
        purpose="selected_development_regression",
        tested=tested,
        case_set=CASE_HASH,
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
    )
    out = Path("pressure.json")
    publish(out, report)
    for shard, idx, example in [(-1, -1, ("warmup", inputs()[0])), *records]:
        rec, _ = natural_request(engine, params, example[1])
        audit = rec["audit"]
        obs = audit["pv"]
        assert obs["variant"] == variant and obs["calls"] == obs["fit_calls"] == 192
        assert obs["checked_heads"] == 768
        (rows,) = engine.collective_rpc("compare_live", timeout=300, args=())
        assert [(r["keys"], r["layer"]) for r in rows] == POSITIONS
        hits = {int(n): v for n, v in obs["by_keys"].items()}
        entry = dict(
            shard=shard,
            index=idx,
            domain=example[0],
            input_hash=rec["input_hash"],
            output_hash=rec["output_hash"],
            forced=audit["frozen_output_steps"],
            graphs=audit["graph_replays"],
            hits=[hits[n] for n in KEYS],
            checked=rows,
        )
        report["samples" if shard >= 0 else "warmup"].append(entry)
        publish(out, report)
    report["complete"] = True
    summary = validate(report)
    publish(out, report)
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", type=int)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = check_run(args.check) if args.check else execute(args.variant)
    print(json.dumps(result, allow_nan=False))
    if result["at_least_one_percent"]["same_l2"]:
        raise SystemExit("Mismatch with same-contract PyTorch reference")
