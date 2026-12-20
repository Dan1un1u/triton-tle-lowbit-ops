"""Recompute the paired late-score diagnostic. Do not conflate with the main policy."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

import pack_results as pack
import short_audit as qa
from matched_fast import D3_CENTER
from score_control import ARMS, ORDERS, SIG

BASE = Path(__file__).resolve().parent
OUT = BASE / "diagnostics" / "score"
TRIALS = (0, 7, 8, 15)


def digest(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def checked(i, v, b, pilot=False):
    common = pack.read(BASE / "evidence" / "run.json")
    original = pack.read(BASE / "evidence_3" / "run.json")
    qa.original(b, b["batches"][0], common)
    assert v["diagnostic_only"] and v["shadow_only"]
    info = v["pv"]
    pair = info["score_control"]
    assert info["benchmark"] == b["batches"][0] and info["benchmark"]["file"] == f"block{i:02}.json"
    assert info["benchmark"]["count"] == 64
    assert info["task_sha"] == qa.adapter_digest()
    assert v["physical_board"] == common["board"] and v["physical_devices"] == common["dies"]
    assert v["config"]["checkpoint_index_sha256"] == common["checkpoint_index_sha256"]
    assert v["config"]["graph"] == common["graph"] == "FULL_DECODE_ONLY"
    assert v["config"]["prefill_chunk"] == common["outer"] == 32768
    assert info["no_expand"] and info["natural"] and info["layers"] == list(range(48))
    assert info["contexts"] == list(qa.CTX) and not info["capture"]
    assert not info.get("teacher") and not info.get("depth_policy")
    assert info["mid_sha"] == original["binaries"]["pv8_16"]
    assert info["sha"] == original["binaries"]["pv8_32"]
    assert info["center_sha256"] == D3_CENTER
    assert (
        SIG
        == pair["binaries"]
        == {
            "s8": common["binaries"]["c8_s8"],
            "f16": common["binaries"]["c8_f16"],
            "pv": info["sha"],
            "pv16": info["mid_sha"],
        }
    )
    assert pair["source"] == digest(BASE / "score_control.py")
    assert pair["orders"] == ORDERS and len(pair["probe"]) == len(pair["host"]) == 64
    assert pair["length"] == len(v["tasks"]) == (4 if pilot else 64)
    result = []
    for j, t in enumerate(v["tasks"]):
        ref = b["tasks"][j]
        assert t["input_sha"] == ref["input_sha"] and t["index"] == ref["index"] == j
        assert ref["kind"] == t["kind"] == ("hotpot" if i >= 8 else "squad")
        assert t["id"] == ref["id"] and t["order"] == ORDERS[j % 4]
        rid = sha256((t["id"] + "/" + t["input_sha"]).encode()).hexdigest()[:20]
        row = {
            "item": rid,
            "domain": t["kind"],
            "cluster": ref["length_bin"][:16],
            "batch": i,
            "index": j,
            "order": t["order"],
        }
        for key in ("bf16", *ARMS):
            a = ref if key == "bf16" else t[key]
            if key != "bf16":
                p8 = key.endswith("p8")
                mid, late = ("pv16", "pv") if p8 else ("f16", "s8")
                expected = {
                    str(c): SIG[mid if c == 16384 or key.startswith("wide") else late]
                    for c in qa.CTX
                }
                assert a["paths"] == [{"by_context": expected, "count": 144}] * 2
            assert a["replays"] == [127, 127]
            assert len(a["elapsed_ms"]) == 3 and all(0 < x < 1e6 for x in a["elapsed_ms"])
            assert type(a["correct"]) is bool and 0 <= a["token_f1"] <= 1
            assert 0 <= a["response_tokens"] <= 128
            row[key] = [int(a["correct"]), a["token_f1"], a["response_tokens"], a["elapsed_ms"]]
        result.append(row)
    return result


def build(target, manifest, pv, bf, blocks):
    bm = qa.data_plan(pack.read(manifest))
    payload = {"blocks": blocks, "orders": ORDERS, "signals": SIG, "raw": [], "items": []}
    for i, file, ref in zip(blocks, pv, bf, strict=True):
        x, y = pack.read(file), pack.read(ref)
        assert x["pv"]["benchmark"] == bm[i]
        payload["raw"].append(
            {"input": digest(file), "bf": digest(ref), "control": x["pv"]["score_control"]}
        )
        payload["items"].extend(checked(i, x, y))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="ascii", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def summary(data):
    import numpy as np

    result = {}
    for name in ("bf16", *ARMS):
        cases = [x[name] for x in data]
        result[name] = {
            "n": len(cases),
            "em": sum(z[0] for z in cases),
            "f1": sum(z[1] for z in cases) / len(cases),
            "prefill_ms": median(z[3][0] for z in cases),
            "limit": sum(z[2] == 128 for z in cases),
        }
    # SQuAD is grouped by source article. Hotpot is grouped by question.
    rng = np.random.default_rng(204910)
    paired = {}
    for c, a in (
        ("c8", "wide"),
        ("c8_p8", "wide_p8"),
        ("c8", "c8_p8"),
        ("wide", "wide_p8"),
        ("bf16", "wide_p8"),
        ("bf16", "c8"),
    ):
        d = np.asarray([[row[a][j] - row[c][j] for j in (0, 1)] for row in data])
        groups = []
        for k in ("squad", "hotpot"):
            by = {}
            for i, row in enumerate(data):
                if row["domain"] == k:
                    by.setdefault(row["cluster"], []).append(i)
            if not by:
                continue
            samples = [d[v].sum(axis=0) for v in by.values()]
            m = np.asarray([len(v) for v in by.values()])
            ids = rng.integers(0, len(samples), (5000, len(samples)))
            groups.append(np.array(samples)[ids].sum(axis=1) / m[ids].sum(axis=1)[:, None])
        paired[a + "-" + c] = {
            "delta": d.mean(axis=0).tolist(),
            "paired95": np.quantile(np.mean(groups, axis=0), [0.025, 0.975], axis=0).tolist(),
            "gained": int((d[:, 0] > 0).sum()),
            "lost": int((d[:, 0] < 0).sum()),
        }
    return {"arms": result, "delta": paired}


def verify(target):
    x = pack.read(target)
    blocks = tuple(x["blocks"])
    assert blocks in (TRIALS, tuple(range(16)))
    assert x["orders"] == ORDERS and x["signals"] == SIG
    assert len({tuple(order) for order in ORDERS}) == 4
    assert len({p for order in ORDERS for p in zip(order, order[1:], strict=False)}) == 12
    assert len(x["raw"]) == len(blocks)
    for raw in x["raw"]:
        cfg = raw["control"]
        assert len(raw["input"]) == len(raw["bf"]) == 64
        assert cfg["binaries"] == SIG and cfg["orders"] == ORDERS
        assert cfg["length"] == 64 and cfg["source"] == digest(BASE / "score_control.py")
    rows = x["items"]
    assert len({z["item"] for z in rows}) == len(rows) == len(blocks) * 64
    assert Counter(z["batch"] for z in rows) == dict.fromkeys(blocks, 64)
    for n, row in enumerate(rows):
        assert row["batch"] == blocks[n // 64] and row["index"] == n % 64
        assert row["domain"] == ("squad" if row["batch"] < 8 else "hotpot")
        assert row["order"] == ORDERS[n % 4]
        for k in ("bf16", *ARMS):
            exact, f1, count, times = row[k]
            assert exact in (0, 1) and 0 <= f1 <= 1 and 0 <= count <= 128
            assert not exact or math.isclose(f1, 1.0)
            assert all(0 < t < 1e6 for t in times) and len(times) == 3
    return {
        k: summary([z for z in rows if k in ("all", z["domain"])])
        for k in ("all", "squad", "hotpot")
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep checks on")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT / "factorial.json")
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--pv", type=Path, nargs="+")
    cli.add_argument("--bf", type=Path, nargs="+")
    cli.add_argument("--all", action="store_true")
    args = cli.parse_args()
    if any([args.manifest, args.pv, args.bf]):
        blocks = tuple(range(16)) if args.all else TRIALS
        build(args.out, args.manifest, args.pv, args.bf, blocks)
    print(json.dumps(verify(args.out), allow_nan=False))
