"""Confirm 240 new lookups after freezing the rule. Never pool with the 384 stage rows."""

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import receipt
import stage

KEYS = (8192, 16384, 24576, 32768)
ARMS = ("bf16", "native", "frozen", "old", "new")
HERE = Path(__file__).resolve().parent
BASE = "5e4aae417ac07b5e6039e8bf8ace708cf924fc9ec99dc4cb2608a4e0eec36714"
DATA = hashlib.sha256(f"{BASE}/lookup/0:240".encode()).hexdigest()


def plan(args):
    out = args.out.resolve()
    if out.is_relative_to(HERE.parents[1]):
        raise ValueError("Keep raw model data outside this worktree")
    if args.variant <= 1099:
        raise ValueError("Use the chosen replacement, with 1099 as the control")
    for arm in ARMS:
        call = [
            sys.executable,
            "-B",
            HERE / "runner.py",
            "--gpu",
            args.gpu,
            "--inputs",
            args.inputs,
            "--out",
            out / arm,
        ]
        if arm in ("old", "new"):
            version, op = (1099, args.control) if arm == "old" else (args.variant, args.chosen)
            call.extend(["--verified", op, "stage", "--variant", version, "--keys", *KEYS])
        else:
            call.extend([arm, "--natural"])
        call.append("--extra-recall")
        yield [str(a) for a in call]


def pack(args):
    logs = {}
    rows = []
    for arm in ARMS:
        root = args.out / arm
        raw = root / "requests.json"
        run = receipt.read(raw)
        stage.verify_recall(run)
        assert run["arm"] == (arm if arm in stage.ARMS[:3] else "pv")
        device = receipt.origin(root)
        assert int(device["pci"][5:7], 16) == run["dispatch"]["pci_bus_id"]
        x = logs[arm] = {
            "sha": receipt.sha(raw),
            "pci": device["pci"],
            "image": device["image"],
            "case_set": run["case_set"],
            "warmup": len(run["warmup"]),
            "common": device["source"]["pv_common.py"],
            "mode": run["graph_mode"],
            "replays": sum(r["audit"]["graph_replays"] for r in run["samples"]),
            "forced": sum(r["audit"]["frozen_output_steps"] for r in run["samples"]),
        }
        if arm == "bf16":
            x.update(aiter_prefill=run["aiter_prefill"], aiter_graph=run["aiter_graph"])
        elif arm == "native":
            x["moe"] = run["dispatch"]["quant_methods"]["CompressedTensorsW8A8Int8MarlinMoEMethod"]
        else:
            x["packed_k_decode"] = run["capture"]["packed_k_decode"]
        if arm in ("old", "new"):
            op = args.control if arm == "old" else args.chosen
            x["receipt"] = receipt.record(args.build, op, root, extra_recall=True)
        for i, z in enumerate(run["samples"]):
            if arm == "bf16":
                rows.append(dict(seed=i, input_hash=z["input_hash"], values={}))
            assert rows[i]["input_hash"] == z["input_hash"]
            q = rows[i]["values"][arm] = {k: z[k] for k in ("output_hash", *stage.TIMES)}
            q.update(
                correct=int(z["score"]["correct"]),
                fields=round(z["score"]["fields"] * 8),
                length=z["score"]["response_tokens"],
            )
            if arm in ("old", "new"):
                u = z["audit"]["pv"]
                q.update(
                    calls=u["calls"],
                    waves=u["rescue_waves"],
                    heads=sum(u["shifted_heads"].values()),
                    tiles=u["shifted_tiles"],
                )
    return dict(variant=args.variant, receipts=logs, rows=rows)


def verify(x, stage_hashes):
    z = x["receipts"]
    assert len(stage_hashes) == 384 and len(x["rows"]) == 240 and set(z) == set(ARMS)
    seen = set()
    for k in ("pci", "image", "common"):
        assert len({r[k] for r in z.values()}) == 1
    assert all(
        s["case_set"] == DATA
        and s["warmup"] > 0
        and s["mode"] == "FULL_DECODE_ONLY"
        and s["replays"] == 240 * 127
        and s["forced"] == 0
        for s in z.values()
    )
    assert z["bf16"]["aiter_prefill"] == 192 and max(z["bf16"]["aiter_graph"].values()) >= 48
    assert z["native"]["moe"] == 48 and x["variant"] > 1099
    assert all(z[arm]["packed_k_decode"] == 48 for arm in ("old", "new", "frozen"))
    for arm, v in [("old", 1099), ("new", x["variant"])]:
        log = z[arm]
        r = log["receipt"]
        assert r["pci"] == log["pci"] and r["image"] == log["image"]
        assert r["pair"] == "recall" and r["n"] == 240 and r["variant"] == v
        assert (
            r["model_evidence"] == log["sha"] and r["integration_source"]["pv_common.py"] == log["common"]
        )
        assert r["hits"] == {str(k): 48 for k in KEYS} and r["graph_replays"] == 127
        assert {k for dt, k, l, t in r["proof"]["cases"] if dt == "bf16"} == set(KEYS)
    for k in ("binary", "stage"):
        assert z["old"]["receipt"]["proof"][k] == z["new"]["receipt"]["proof"][k]
    for i, row in enumerate(x["rows"]):
        h = row["input_hash"]
        assert (
            row["seed"] == i and h not in stage_hashes and h not in seen and re.fullmatch("[0-9a-f]{64}", h)
        )
        seen.add(h)
        assert set(row["values"]) == set(ARMS)
        for arm, p in row["values"].items():
            assert re.fullmatch("[0-9a-f]{64}", p["output_hash"])
            assert p["correct"] in (0, 1) and p["fields"] in range(9) and p["length"] in range(129)
            assert not p["correct"] or p["fields"] == 8
            assert all(math.isfinite(p[k]) and p[k] > 0 for k in stage.TIMES)
            if arm in ("old", "new"):
                assert p["calls"] == 192 and p["waves"] >= 0
                assert 0 <= p["heads"] <= 768 and p["heads"] <= p["tiles"] <= 64 * p["heads"]


def analyze(x, stage_hashes):
    import numpy as np

    verify(x, stage_hashes)
    # Resample full prompts within format. Never treat fields as independent queries.
    rng = np.random.default_rng(921074)
    idx = (
        3 * rng.integers(0, 80, (stage.N, 80, 3), dtype=np.int16) + np.arange(3, dtype=np.int16)
    ).reshape(stage.N, 240)
    out = {"variant": x["variant"], "n": len(x["rows"]), "arms": {}, "vs": {}}
    rows = [r["values"] for r in x["rows"]]
    for arm in ARMS:
        cur = [r[arm] for r in rows]
        out["arms"][arm] = dict(
            hits=sum(p["correct"] for p in cur),
            fields=sum(p["fields"] for p in cur),
            formats=[sum(p["correct"] for p in cur[j::3]) for j in range(3)],
            field_formats=[sum(p["fields"] for p in cur[j::3]) for j in range(3)],
            times={k: statistics.mean(p[k] for p in cur) for k in stage.TIMES},
        )
        if arm == "new":
            continue
        hit = np.array([p["new"]["correct"] - p[arm]["correct"] for p in rows])
        field = np.array([p["new"]["fields"] - p[arm]["fields"] for p in rows])

        def interval(a, div):
            v = 100 * a / div
            return [float(v.mean()), *np.quantile(v[idx].mean(axis=1), [0.025, 0.975]).tolist()]

        out["vs"][arm] = dict(
            exact_pp=interval(hit, 1),
            field_pp=interval(field, 8),
            gains=int((hit > 0).sum()),
            losses=int((hit < 0).sum()),
            same_sequence=sum(p["new"]["output_hash"] == p[arm]["output_hash"] for p in rows),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("run", "plan", "pack"))
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument(
        "--control", required=True, type=Path, help="Verified 1099 replay using the same build"
    )
    parser.add_argument(
        "--chosen", required=True, type=Path, help="Verified new replay using the same build"
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    if a.step == "plan":
        import shlex

        for call in plan(a):
            print(shlex.join(call))
        return
    if a.step == "run":
        a.out.mkdir(parents=True, exist_ok=False)
        for call in plan(a):
            subprocess.run(call, check=True)
    x = pack(a)
    meta = receipt.read(a.inputs / "source.json")
    assert hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest() == BASE
    verify(x, set(meta["inputs"]))
    with (a.out / "recall.json").open("x", encoding="utf8") as file:
        json.dump(x, file, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    print("Verified", len(x["rows"]), x["variant"])


if __name__ == "__main__":
    main()
