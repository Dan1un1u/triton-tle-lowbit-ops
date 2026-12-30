"""Validate same-board three-way natural evaluation. Save no texts, token IDs or weights."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

ARMS = ("bf16", "native", "block")
COUNTS = {"hotpot": 32, "squad": 16, "lookup": 16}
HITS = {
    "fast_8192": 48,
    "s127_16384": 34,
    "s127w16_16384": 8,
    "fast_16384": 6,
    "s127_24576": 36,
    "s127w8_24576": 6,
    "s127w16_24576": 5,
    "fast_24576": 1,
    "s127_32768": 36,
    "s127w8_32768": 6,
    "s127w16_32768": 5,
    "fast_32768": 1,
}
CHUNKS = dict.fromkeys(("8192", "16384", "24576", "32768"), 48)
TIMES = ("prefill_s", "decode_s", "wall_s", "tpot_ms")


def validate(row, arm, hits=HITS, fits=47):
    assert sorted(w["rank"] for w in row["workers"]) == [0, 1]
    assert {w["observed"] for w in row["workers"]} in ({0, 128}, {128})
    assert all(w["graph_replays"] == 127 for w in row["workers"])
    assert all(math.isfinite(row[k]) and row[k] > 0 for k in TIMES)
    assert abs(row["tpot_ms"] * 127 / 1000 - row["decode_s"]) < 1e-6
    rerun = 0
    for w in row["workers"]:
        if arm != "block":
            assert "pv_trial" not in w and "portable_coverage" not in w
            continue
        p = w["pv_trial"]
        assert p["arm"] == row["arm"] == "full_block127"
        assert p["verified_layer_names"] == p["calls"] == CHUNKS
        assert p["block_fits"] == fits and p["physical"] == hits
        guards = w["prefill_domain_guard"]
        assert {k: g["calls"] for k, g in guards.items()} == CHUNKS
        for g in guards.values():
            assert g["tiles"] == 48 * 256
            rerun += g["rerun_tiles"]
    return rerun


def audit(folder, shard, arm, suffix="", count=64, hits=HITS, fits=47):
    tag = f"{folder.name}-{shard}-{arm}{suffix}"
    job = folder / tag
    path = folder.parent / tag / "requests.json"
    d = json.loads(path.read_bytes())
    assert d["arm"] == ("bf16" if arm == "bf16" else "w8a8")
    assert d["completed"] and not d["profiler"] and d["forced_tokens"] == 0
    assert d["portable"] == (arm == "block") and d["vllm"] == "0.24.0"
    assert (
        d["effective_graph"] == "FULL_DECODE_ONLY" and d["effective_kv_blocks"] == 258
    )
    assert d["input_tokens"] == 32768 and d["output_tokens"] == 128
    o = d["options"]
    assert o["tensor_parallel_size"] == 2 and o["max_num_seqs"] == 1
    assert not o["enable_prefix_caching"] and o["max_num_batched_tokens"] == 8192
    assert o["enable_chunked_prefill"] and o["async_scheduling"]
    assert len(d["warmup"]) == 2 and len(d["samples"]) == count
    log = (job / "run.log").read_text(errors="replace")
    if arm != "block":
        for phase in ("prefill", "decode"):
            assert log.count(f"FLAGOS_T150_PAGED {phase} ixFormer torch.bfloat16") >= 2
            if arm == "bf16":
                assert (
                    log.count(f"FLAGOS_T150_FLOAT_MOE {phase} ixFormer torch.bfloat16")
                    >= 2
                )
    if arm != "bf16":
        assert log.count("FLAGOS_T150_IXFORMER W8A8 dense") >= 2
    if arm == "block":
        for w in d["warmup"][0]["workers"]:
            c = w["portable_coverage"]
            assert c["t150_specialized_prefill"] == CHUNKS
            assert c["decode_capture"]["t150_specialized_decode"] == 48
    if count == 64:
        assert Counter(r["domain"] for r in d["samples"]) == COUNTS
    out = []
    for j, r in enumerate(d["samples"]):
        assert r["round"] == j
        reruns = validate(r, arm, hits, fits)
        s = r["score"]
        assert isinstance(s["correct"], bool)
        assert 0 <= s["fields" if r["domain"] == "lookup" else "token_f1"] <= 1
        out.append(
            dict(
                domain=r["domain"],
                input_hash=r["input_token_sha256"],
                output_hash=r["output_token_sha256"],
                reruns=reruns,
                **s,
                **{k: r[k] for k in TIMES},
            )
        )
    return out


def collect(folder):
    data = []
    seen = set()
    for shard in range(6):
        log = (folder / f"shard{shard}.log").read_text()
        updates = [
            l.split()
            for l in log.splitlines()
            if f" {shard} {folder.name}-{shard}-" in l
        ]
        orders = [u[-1].split("-")[-1] for u in updates]
        assert sorted(orders) == sorted(ARMS)
        byarm = {a: audit(folder, shard, a) for a in ARMS}
        for i in range(64):
            one = {a: byarm[a][i] for a in ARMS}
            assert len({r["domain"] for r in one.values()}) == 1
            assert len({r["input_hash"] for r in one.values()}) == 1
            h = one["block"]["input_hash"]
            assert h not in seen
            seen.add(h)
            data.append({"board": shard, "index": i, "order": orders, "values": one})
    assert len(seen) == 384 and len({tuple(r["order"]) for r in data}) == 6
    return data


def combine(folders):
    """One fresh, complete reproduce run per shard. Boards may be reused."""
    assert len(folders) == 6
    expected = json.loads(Path(__file__).with_name("stage_pairs.json").read_bytes())
    result = {}
    for folder in folders:
        m = json.loads((folder / "manifest.json").read_bytes())
        shard = m["shard"]
        assert shard in range(6) and shard not in result and m["mode"] == "reproduce"
        assert m["samples"] == 64 and m["only"] in ("model", "both")
        assert sorted(m["order"]) == sorted(ARMS)
        first, second = map(int, m["devices"].split(","))
        assert first % 2 == 0 and second == first + 1
        saved = json.loads((folder / "rows.json").read_bytes())
        assert saved == {arm: audit(folder, shard, arm) for arm in ARMS}
        result[shard] = []
        for i in range(64):
            values = {a: saved[a][i] for a in ARMS}
            frozen = expected[64 * shard + i]["values"]["block"]
            assert all(
                (r["input_hash"], r["domain"])
                == (frozen["input_hash"], frozen["domain"])
                for r in values.values()
            )
            result[shard].append(
                {
                    "board": first // 2,
                    "shard": shard,
                    "index": i,
                    "order": m["order"],
                    "values": values,
                }
            )
    assert len({tuple(g[0]["order"]) for g in result.values()}) == 6
    return [r for s in range(6) for r in result[s]]


if __name__ == "__main__":
    assert __debug__
    folders = [Path(p).resolve() for p in sys.argv[1:]]
    if len(folders) not in (1, 6):
        raise SystemExit("Pass six RUN_DIRs or the single original archive")
    print(
        json.dumps(
            collect(folders[0]) if len(folders) == 1 else combine(folders),
            separators=(",", ":"),
        )
    )
