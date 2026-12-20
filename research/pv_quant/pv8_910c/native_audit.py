"""Audit the independent vLLM-Ascend W8A8 reference and pair scores by exact prompt.

No generated answers or model inputs in the exported summary. The native
baseline is separate from the C8-to-PV ablation. Only the latter holds the
full prefix, KV quantization and runtime machinery fixed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

import record_audit
import stage_native
import stage_records
import stage_short_qa

BASE = Path(__file__).resolve().parent
TABLES = BASE / "diagnostics"
OUT = TABLES / "native"
META = BASE / "evidence" / "run.json"
CONFIG = "4bd22a3903da056f715dd1b57624c120050e10fc17ba993c939090af0e3cd8b4"
BACKEND = "2b39ed5cf22b41640c4182129873613c4be7701e8084fcb8ed6077361b82704d"
TELEMETRY = "c90e1d1da9f105e88ca1610e8537919ab5f921acfd1b714f1cb7a19eb8018ca5"
PREFIX = "1d749c4a4d89344ac6078ecfd45759ab6f379ed5f85c8937645eb478f45de459"
ARMS = ("bf16", "native", "c8", "mixed")
NAMES = ("prefill_s", "decode_s", "wall_s")
EXPECTED = {"long": 387, "short": 1024, "lookup": 216}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def worker(mode):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        runner = root / "adapt"
        if mode == "short":
            stage_short_qa.stage(runner)
        elif mode == "lookup":
            stage_records.stage(runner)
        else:
            assert mode == "long"
            runner = BASE
        return stage_native.stage(runner, root / "generated", mode)


def check_identity(ident, kind):
    assert ident["method"] == "compressed-tensors"
    assert ident["scorer"] == stage_native.PINS[kind][2]
    assert ident["worker"] == worker(kind)
    assert ident["telemetry"] == TELEMETRY and ident["prefix"] == PREFIX
    assert len(ident["backend"]) == 2
    for rank, info in enumerate(ident["backend"]):
        assert info["rank"] == rank and info["count"] == 48
        assert info["attn_file"] == BACKEND
        assert info["attention"].endswith(".AscendAttentionBackendImpl")
        assert info["cache"] == {"torch.bfloat16": 96}
        groups = {"qkv": set(), "moe": set()}
        for path, (methods, weights) in info["projection"].items():
            n = int(path.split(".layers.")[1].split(".")[0])
            key = "qkv" if path.endswith("qkv_proj") else "moe"
            assert n not in groups[key]
            if key == "qkv":
                assert path == f"model.layers.{n}.self_attn.qkv_proj"
                assert methods[0] == "vllm_ascend.ops.linear.AscendQKVParallelLinear"
                assert methods[1] == "vllm_ascend.quantization.method_adapters.AscendLinearMethod"
                assert [w["shape"] for w in weights] == [[2048, 2560]]
            else:
                assert path == f"model.layers.{n}.mlp.experts"
                assert methods[0] == "vllm_ascend.ops.fused_moe.fused_moe.AscendFusedMoE"
                assert methods[1] == "vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod"
                assert [w["shape"] for w in weights] == [[128, 2048, 768], [128, 384, 2048]]
            groups[key].add(n)
            assert len(weights) == (1 if key == "qkv" else 2)
            assert all(w["dtype"] == "torch.int8" for w in weights)
        assert all(ids == set(range(48)) for ids in groups.values())


def timing(t):
    assert len(t) == 3 and all(math.isfinite(x) and 0 < x < 1e6 for x in t)
    assert t[0] + t[1] <= t[2] + 1


def check_config(r, mode):
    m = read(META)
    assert r["board"] == m["board"] and r["trajectory_sha256"] == m["trajectory_sha256"]
    check_identity(r["identity"], mode)
    cfg = r["config"]
    assert cfg["graph"] == m["graph"] == "FULL_DECODE_ONLY"
    assert cfg["model_config_sha256"] == CONFIG
    assert cfg["checkpoint_index_sha256"] == m["checkpoint_index_sha256"]
    assert cfg["input_token_sha256"] == m["input_sha256"]
    assert cfg["input_tokens"] == cfg["prefill_chunk"] == 32768
    assert cfg["output_tokens"] == 128 and not cfg["decode_prefix"]
    assert cfg["versions"]["vllm"] == m["vllm"]
    opts = cfg["config"]
    assert opts["model"] == "/models/int8" and opts["dtype"] == "bfloat16"
    assert opts["worker_cls"] == "native_w8.Counted" and "worker_extension_cls" not in opts
    assert opts["scheduler_cls"] == "decode_telemetry.TimedAsyncScheduler"
    assert opts["tensor_parallel_size"] == 2 and opts["tokenizer"] == "/models/float"
    assert opts["max_num_seqs"] == 1 and opts["max_num_batched_tokens"] == 32768
    assert not opts["enable_prefix_caching"] and not opts["enforce_eager"]
    assert len(r["samples"]) == 16
    for j, a in enumerate(r["samples"]):
        assert a["round"] == "fixed-" + str(j + 2) and a["replays"] == [127, 127]
        assert a["output_token_sha256"] == m["trajectory_sha256"]
        workers = a["fixed_decode_workers"]
        assert sorted(w["rank"] for w in workers) == [0, 1]
        replaced = {w["replaced"] for w in workers}
        assert 128 in replaced and replaced <= {0, 128}
        timing([1000 * a[k] for k in NAMES])


def check_work(x, mode):
    assert x["completed"] and len(x["tasks"]) == sum(b["count"] for b in x["batches"])
    check_config(x, mode)
    index = 0
    for b in x["batches"]:
        for j in range(b["count"]):
            a = x["tasks"][index]
            assert a["block"] == b["file"] and a["index"] == j
            assert type(a["correct"]) is bool and 0 <= a["response_tokens"] <= 128
            assert len(a["input_sha"]) == 64 and a["replays"] == [127, 127]
            timing(a["elapsed_ms"])
            index += 1
    return [median(z[k] for z in x["samples"]) * 1000 for k in NAMES]


def key(t):
    return t["block"], t["index"]


def item_id(t, mode):
    raw = t["id"]
    if mode == "lookup":
        return raw
    if mode == "short":
        raw += "/" + t["input_sha"]
    return hashlib.sha256(raw.encode()).hexdigest()[: 20 if mode == "short" else 16]


def metrics(t, mode):
    if mode == "lookup":
        exact, fields, hits = record_audit.score(t, True)
        return [int(exact), sum(fields) / 8, hits / 8]
    exact = int(t["correct"])
    if mode == "short":
        return [exact, t["token_f1"]]
    return [exact, int(t["choice"] not in ("A", "B", "C", "D"))]


def build(mode, inputs, refs, out):
    records, counter, blocks, ref_blocks = [], {}, [], []
    for file in refs:
        r = read(file)
        meta = read(META)
        assert r["board"] == meta["board"] and r["completed"]
        assert r["config"]["checkpoint_index_sha256"] == meta["bf16"]["checkpoint_index_sha256"]
        ref_blocks.extend(r["batches"])
        for f in r["tasks"]:
            assert key(f) not in counter
            counter[key(f)] = f
    assert len(counter) == EXPECTED[mode]
    samples = []
    for file in inputs:
        x = read(file)
        check_work(x, mode)
        block = {
            k: x[k]
            for k in ("identity", "config", "board", "trajectory_sha256", "samples", "batches")
        }
        block["source"] = stage_native.digest(file)
        records.append(block)
        blocks.extend(x["batches"])
        for row in x["tasks"]:
            f = counter.pop(key(row))
            for k in ("input_sha", "id", "tokens", "kind", "difficulty", "length_bin"):
                assert row[k] == f[k], k
            samples.append(
                {
                    "item": item_id(row, mode),
                    "block": row["block"],
                    "index": row["index"],
                    "bf16": metrics(f, mode),
                    "native": metrics(row, mode),
                    "replays": row["replays"],
                    "tokens": row["response_tokens"],
                }
            )
    assert not counter and blocks == ref_blocks
    result = {
        "mode": mode,
        "runs": records,
        "matches": samples,
        "refs": [stage_native.digest(f) for f in refs],
    }
    out.mkdir(parents=True, exist_ok=True)
    verify(result)
    with (out / (mode + ".json")).open("x", encoding="ascii", newline="\n") as f:
        json.dump(result, f, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return result


def reference(mode):
    if mode == "long":
        folder = TABLES / "mixed"
        # Use the first pass for every method. Long-document repeats are separate.
        for v in rows(folder / "downstream.csv"):

            def cols(row, name):
                return [int(row[name]), int(row[name + "_no_choice"])]

            yield v["item"], "long", v["item"], cols(v, "bf16"), cols(v, "c8"), cols(v, "pv8")
    elif mode == "short":
        folder = TABLES / "layerqa"
        for row in rows(folder / "score.csv"):

            def val(name, row=row):
                return [int(row[name + "_em"]), float(row[name + "_f1"])]

            yield row["item"], row["domain"], row["cluster"], val("bf16"), val("c8"), val("pv")
    else:
        table = read(TABLES / "records" / "study.json")
        for row in table["scores"][96:]:

            def val(name, row=row):
                exact, bits, recalled = row[name]
                return [int(exact), sum(bits) / 8, recalled / 8]

            yield row["item"], row["domain"], row["item"], val("bf16"), val("c8"), val("pv")


def plans(mode):
    if mode == "long":
        return read(META)["benchmark"]["batches"]
    if mode == "short":
        return read(TABLES / "layerqa" / "protocol.json")["bench"]["batches"]
    return record_audit.plan(TABLES / "records" / "manifest.json")["batches"][2:]


def stats(examples):
    # Same random draws for all contrasts. Group repeated SQuAD articles
    # together, and resample the two equally sized short-answer sets separately.
    rng = np.random.default_rng(261221)
    scores = np.array([e[2] for e in examples], dtype=np.float64)
    contrasts = [(0, 1), (1, 2), (2, 3), (1, 3), (0, 3)]
    d = np.stack([scores[:, b] - scores[:, a] for a, b in contrasts], axis=1)
    draws = []
    for domain in sorted({x[0] for x in examples}):
        groups = {}
        for i, (dom, cluster, _v) in enumerate(examples):
            if domain == dom:
                groups.setdefault(cluster, []).append(i)
        matrix = np.stack([d[g].sum(axis=0) for g in groups.values()])
        n = np.array([len(group) for group in groups.values()])
        # Use counts to avoid a large [replicates, items, arms, metrics] array.
        m = len(groups)
        w = rng.multinomial(m, np.ones(m) / m, size=5000)
        draws.append(np.einsum("ij,jkm->ikm", w, matrix) / (w @ n)[:, None, None])
    intervals = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
    return {
        "n": len(examples),
        "means": dict(zip(ARMS, scores.mean(axis=0).tolist(), strict=True)),
        "pairs": {
            ARMS[b] + "-" + ARMS[a]: {
                "delta": d[:, k].mean(axis=0).tolist(),
                "interval": intervals[:, k].tolist(),
                "gains": int((d[:, k, 0] > 0).sum()),
                "losses": int((d[:, k, 0] < 0).sum()),
            }
            for k, (a, b) in enumerate(contrasts)
        },
    }


def changes(cases):
    """Separate unparsed answers and wrong choices, without dropping either."""
    result = {}
    for i, j in ((0, 1), (1, 2), (2, 3), (1, 3), (0, 3)):
        # Matrix order is correct, wrong, no choice. Rows are the reference.
        counts = np.zeros((3, 3), dtype=int)
        for _, _, metrics in cases:
            labels = []
            for k in (i, j):
                right, empty = metrics[k]
                assert right in (0, 1) and empty in (0, 1) and right + empty <= 1
                labels.append(0 if right else 2 if empty else 1)
            counts[tuple(labels)] += 1
        parsed = int(counts[1, 0] - counts[0, 1])
        no_choice = int(counts[2, 0] - counts[0, 2])
        assert parsed + no_choice == counts[:, 0].sum() - counts[0].sum()
        result[ARMS[j] + "-" + ARMS[i]] = {
            "counts": counts.tolist(),
            "both_parsed_net": parsed,
            "one_unparsed_net": no_choice,
        }
    return result


def verify(data):
    mode = data["mode"]
    blocks = []
    times = []
    for run in data["runs"]:
        check_config(run, mode)
        assert len(run["source"]) == 64
        blocks.extend(run["batches"])
        times.append([median(s[k] for s in run["samples"]) * 1000 for k in NAMES])
    assert blocks == plans(mode)
    assert (
        len({f for f in data["refs"] if len(f) == 64})
        == {"long": 1, "short": 16, "lookup": 4}[mode]
    )
    if mode == "short":
        table = read(TABLES / "layerqa" / "protocol.json")
        assert data["refs"] == [e["bf"] for e in table["sources"]]
    if mode == "lookup":
        table = read(TABLES / "records" / "study.json")
        assert data["refs"] == [e[1] for e in table["runs"][2:]]
    same = data["runs"][0]["identity"]
    assert all(r["identity"] == same for r in data["runs"])
    order = [(b["file"], j) for b in blocks for j in range(b["count"])]
    assert order == list(map(key, data["matches"]))
    assert len({row["item"] for row in data["matches"]}) == EXPECTED[mode]
    cases = []
    for t, ref in zip(data["matches"], reference(mode), strict=True):
        item, domain, cluster, bf, c8, pv = ref
        assert t["item"] == item and t["bf16"] == bf
        assert t["replays"] == [127, 127] and 0 <= t["tokens"] <= 128
        native = t["native"]
        assert len(native) == len(bf) and native[0] in (0, 1)
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in native)
        cases.append((domain, cluster, [bf, native, c8, pv]))
    summary = {"runs_ms": times, "all": stats(cases)}
    if mode == "long":
        summary["transitions"] = changes(cases)
    if mode != "long":
        for domain in sorted({c[0] for c in cases}):
            summary[domain] = stats([c for c in cases if c[0] == domain])
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=EXPECTED)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--native", type=Path, nargs="+")
    p.add_argument("--bf16", type=Path, nargs="+")
    a = p.parse_args()
    if a.native or a.bf16:
        if not (a.native and a.bf16):
            p.error("Supply both the reference and native files")
        build(a.mode, a.native, a.bf16, a.out)
    print(json.dumps(verify(read(a.out / (a.mode + ".json"))), indent=2, allow_nan=False))
