"""Check four-arm Qwen3-30B natural runs and calculate paired 32K results."""

import argparse
import json
from pathlib import Path

ARMS = ("bf16", "native", "frozen", "pv")
COUNTS = {"hotpot": 32, "squad": 16, "lookup": 16}
TIMES = ("prefill_s", "decode_s", "wall_s")
N = 20000


def verify(run):
    assert run["complete"] and run["natural"]
    assert run["sampling"] == dict(temperature=0.0, min_tokens=0, max_tokens=128, ignore_eos=True)
    assert run["graph_mode"] == "FULL_DECODE_ONLY" and (run["pages"], run["chunk"]) == (520, 8192)
    assert run["dispatch"]["visible_devices"] == 1
    arm = run["arm"]
    if arm == "bf16":
        assert run["aiter_prefill"] == 192 and max(run["aiter_graph"].values()) >= 48
    if arm == "native":
        assert run["dispatch"]["quant_methods"]["CompressedTensorsW8A8Int8MarlinMoEMethod"] == 48
    if arm in ("pv", "frozen"):
        assert run["capture"]["packed_k_decode"] == 48
    assert len(run["samples"]) == len(run["shards"]) * 64
    assert run["warmup"]
    for x in run["warmup"] + run["samples"]:
        a = x["audit"]
        assert a["graph_replays"] == 127 and a["frozen_output_steps"] == 0
        assert [v for v in a["scheduled_items"] if v > 1] == [8192] * 4
        if arm in ("pv", "frozen"):
            assert a["attention_kv_lengths"] == {str(k * 8192): 48 for k in range(1, 5)}
            if arm == "frozen":
                assert a["feature_dispatch"]["wave_fragment_schedule"] == 48
                assert a["feature_dispatch"]["wave_token_query"] == 144
            else:
                coverage = run["coverage"]
                n_expected = {k: len(t) for k, t in coverage.items() if t}
                pv = a["pv"]
                assert pv["by_keys"] == n_expected and pv["calls"] == sum(n_expected.values())
                assert pv["variant"] == run["variant"] and len(run["binary"]) == len(run["stage"]) == 64
                assert 0 <= pv["rescue_waves"] <= pv["calls"] * pv["waves_per_launch"]
                assert pv["fit_layers"] == len(set().union(*(set(t) for t in coverage.values())))
                assert a["feature_dispatch"].get("wave_fragment_schedule", 0) == 48 - len(coverage["32768"])
                assert a["feature_dispatch"].get("wave_token_query", 0) == 144 - sum(
                    len(coverage[k]) for k in ("16384", "24576")
                )


def pair(paths):
    rows = {}
    receipt = []
    for file in paths:
        run = json.loads(file.read_bytes())
        verify(run)
        arm = run["arm"]
        assert arm in ARMS
        receipt.append(
            dict(
                arm=arm,
                shards=run["shards"],
                board=run["dispatch"]["pci_bus_id"],
                binary=run.get("binary"),
                n=len(run["samples"]),
                solution=run.get("solution"),
                graph=run.get("aiter_graph"),
                policy=run.get("policy"),
            )
        )
        for x in run["samples"]:
            slot = (x["shard"], x["index"])
            meta = dict(
                domain=x["domain"],
                input_hash=x["input_hash"],
                shard=slot[0],
                index=slot[1],
                board=run["dispatch"]["pci_bus_id"],
                cases=run["case_set"],
            )
            entry = rows.setdefault(slot, dict(meta=meta, values={}))
            assert entry["meta"] == meta and arm not in entry["values"]
            entry["values"][arm] = dict(
                output_hash=x["output_hash"],
                **{k: x[k] for k in TIMES},
                **{k: v for k, v in x["score"].items() if k != "answer_sha"},
            )
    ordered = [rows[i, j] for i in range(6) for j in range(64)]
    assert len(rows) == len(ordered) == len({r["meta"]["input_hash"] for r in ordered})
    assert len({x["meta"]["cases"] for x in ordered}) == 1
    assert all(set(x["values"]) == set(ARMS) for x in ordered)
    assert len({(x["binary"], x["policy"]) for x in receipt if x["arm"] == "pv"}) == 1
    return dict(receipts=receipt, rows=ordered)


def analyze(data):
    import numpy as np

    def interval(seq):
        return np.percentile(seq, [2.5, 97.5]).tolist()

    rows = data["rows"]
    assert len(rows) == len({x["meta"]["input_hash"] for x in rows}) == 384

    def vec(arm, key):
        return np.array([x["values"][arm].get(key, np.nan) for x in rows], dtype=float)

    rng = np.random.default_rng(261226)
    dom = np.array([x["meta"]["domain"] for x in rows])
    shard = np.array([x["meta"]["shard"] for x in rows])
    boot = {}
    for d, n in COUNTS.items():
        groups = [np.flatnonzero((dom == d) & (shard == s)) for s in range(6)]
        assert all(len(g) == n for g in groups)
        boot[d] = np.hstack([rng.choice(g, (N, n)).astype(np.int16) for g in groups])
    boot["all"] = np.hstack(list(boot.values()))
    out = dict(n=len(rows), speed={}, quality={}, paired={})
    for a in ARMS:
        sp = out["speed"][a] = {}
        for k in TIMES:
            z = vec(a, k)
            assert (np.isfinite(z) & (z > 0)).all()
            sp[k] = dict(mean=float(z.mean()), p50=float(np.median(z)), p95=float(np.percentile(z, 95)))
        qa = out["quality"][a] = {}
        for d in boot:
            mask = dom == d if d != "all" else np.ones(len(rows), dtype=bool)
            hit = vec(a, "correct")[mask]
            assert set(hit) <= {0.0, 1.0}
            qa[d] = dict(
                n=len(hit),
                hits=int(hit.sum()),
                em=float(hit.mean()),
                no_eos=int((vec(a, "response_tokens")[mask] == 128).sum()),
            )
            if d != "all":
                k = "fields" if d == "lookup" else "token_f1"
                y = vec(a, k)[mask]
                assert ((y >= 0) & (y <= 1)).all()
                qa[d][k] = float(y.mean())
        qa["macro_em"] = sum(qa[d]["em"] for d in COUNTS) / 3
    for a, b in (
        ("native", "bf16"),
        ("frozen", "bf16"),
        ("pv", "bf16"),
        ("pv", "native"),
        ("pv", "frozen"),
    ):
        pair = out["paired"][a + "_vs_" + b] = {"speed": {}, "quality": {}}
        for k in TIMES:
            x, y = vec(b, k), vec(a, k)
            idx = boot["all"]
            pair["speed"][k] = dict(
                ratio=float(x.sum() / y.sum()),
                saved_ms=float((x - y).mean() * 1000),
                ci=interval(x[idx].sum(1) / y[idx].sum(1)),
                wins=int((x > y).sum()),
            )
        diff = vec(a, "correct") - vec(b, "correct")
        for d, idx in boot.items():
            delta = diff if d == "all" else diff[dom == d]
            pair["quality"][d] = dict(
                delta=float(delta.mean()),
                ci=interval(diff[idx].mean(1)),
                won=int((delta > 0).sum()),
                lost=int((delta < 0).sum()),
            )
            if d != "all":
                k = "fields" if d == "lookup" else "token_f1"
                dv = vec(a, k) - vec(b, k)
                pair["quality"][d][k] = dict(delta=float(dv[dom == d].mean()), ci=interval(dv[idx].mean(1)))
        pair["quality"]["macro_em"] = dict(
            delta=out["quality"][a]["macro_em"] - out["quality"][b]["macro_em"],
            ci=interval(np.mean([diff[boot[d]].mean(1) for d in COUNTS], axis=0)),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pair", "summarize"))
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    a = parser.parse_args()
    if a.action == "pair":
        payload = pair(a.inputs)
        a.out.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    else:
        (src,) = a.inputs
        a.out.write_text(
            json.dumps(analyze(json.loads(src.read_bytes())), indent=2, allow_nan=False) + "\n"
        )
