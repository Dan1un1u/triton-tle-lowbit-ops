"""Check equality of both complete production paths on identical in-flight pages.

Store only identifiers, counters and digests. This diagnostic is untimed.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evidence"
KEYS = (8192, 16384, 24576, 32768)
FIELDS = ("codes", "meta", "flags", "invalid", "waves")
CELLS = 8192 * 32 * 128


def read(path):
    return json.loads(path.read_bytes())


def sample(r):
    # Decode and token generation are not repeated for the peer.
    assert r["graph_replays"] == 127 and r["forced"] == 0 and r["checked"] == 192
    assert [c["keys"] for c in r["chunks"]] == list(KEYS)
    chunks = []
    for c in r["chunks"]:
        assert c["layers"] == 48 and c["elements"] == 48 * CELLS
        assert len(c["totals"]) == len(FIELDS)
        diff = {}
        for layer, *z in c["details"]:
            assert len(z) == len(FIELDS) and layer in range(48) and layer not in diff
            assert all(type(x) is int and x >= 0 for x in z) and any(z)
            diff[layer] = z
        assert [sum(t[i] for t in diff.values()) for i in range(len(FIELDS))] == c["totals"]
        assert c["totals"][:4] == [0, 0, 0, 0]
        chunks.append([c["keys"], c["layers"], c["elements"], *c["totals"]])
    assert sum(t[-1] for t in chunks) == r["waves"]
    heads = [r["shifts"].get(str(k), 0) for k in KEYS]
    assert sum(heads) == sum(r["shifts"].values()) and all(0 <= n <= 192 for n in heads)
    return dict(
        key=[r["shard"], r["index"]],
        domain=r["domain"],
        input_hash=r["input_hash"],
        output_hash=r["output_hash"],
        hits=r["checked"],
        graphs=r["graph_replays"],
        forced=r["forced"],
        guards=[*heads, r["tiles"], r["waves"]],
        chunks=chunks,
    )


def pack(path):
    x = read(path)
    assert x["complete"] and x["arm"] == "PV-1099-dual-1017" and x["variant"] == 1099
    assert x["natural"] and x["sampling"] == [0, 0, 128, True]
    assert x["graph_mode"] == "FULL_DECODE_ONLY" and x["dispatch"]["visible_devices"] == 1
    assert (x["pages"], x["input_tokens"], x["chunk"], x["output_tokens"]) == (520, 32768, 8192, 128)
    assert all(
        x["capture"][k] == 48 for k in ("matrix_key_decode", "matrix_value_decode", "packed_k_decode")
    )
    assert all(x["coverage"][str(n)] == {str(j): 256 for j in range(48)} for n in KEYS)
    assert tuple(x["fields"]) == FIELDS and len(x["warmup"]) == 1
    peer, loaded = x["peer"], x["peer_loaded"]
    assert int(peer["pci"][5:7], 16) == x["dispatch"]["pci_bus_id"]
    assert loaded == dict(library=peer["proof"]["binary"], stage=peer["proof"]["stage"], front=2048)
    assert (x["binary"], x["stage"]) == (peer["primary"]["binary"], peer["primary"]["stage"])
    libs = {}
    for name, src, info in (
        ("1099", x["source"], peer["primary"]),
        ("1017", peer["source"], peer["proof"]),
    ):
        assert all(["bf16", n, 47, 256] in info["cases"] for n in KEYS)
        libs[name] = dict(source=src, binary=info["binary"], stage=info["stage"], op=info["sha256"])
    return dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        probe=x["probe"],
        libraries=libs,
        board=x["dispatch"]["pci_bus_id"],
        image=peer["image"],
        cases=x["case_set"],
        shards=x["shards"],
        limit=x["limit"],
        fields=["keys", "layers", "elements", *FIELDS],
        warmup=sample(x["warmup"][0]),
        rows=[sample(row) for row in x["samples"]],
    )


def analyze(data, partial=False, peer_only=False):
    assert data["fields"] == ["keys", "layers", "elements", *FIELDS]
    assert set(data["probe"]) == {"dual.py", "runner.py"}
    assert data["libraries"]["1099"]["binary"] != data["libraries"]["1017"]["binary"]
    seen = set()
    hashes = set()
    domains = Counter()
    for v, p in [("1017", "b74g"), ("1099", "b80h")]:
        pin = read(ROOT / (p + "-release.json"))
        lib = data["libraries"][v]
        assert lib["binary"] == pin["binary"] and lib["source"] == pin["source"]
    if not partial:
        assert data["limit"] == 0 and sorted(data["shards"]) == list(range(6))
    assert data["warmup"]["key"] == [-1, -1] and data["warmup"]["domain"] == "warmup"
    for r in [data["warmup"], *data["rows"]]:
        assert r["hits"] == 192 and r["graphs"] == 127 and r["forced"] == 0
        assert len(r["guards"]) == 6 and all(type(x) is int and x >= 0 for x in r["guards"])
        assert len(r["chunks"]) == 4
        for n, c in zip(KEYS, r["chunks"], strict=True):
            assert c[:-1] == [n, 48, 48 * CELLS, 0, 0, 0, 0] and c[-1] >= 0
        assert sum(c[-1] for c in r["chunks"]) == r["guards"][-1]
    for r in data["rows"]:
        key = tuple(r["key"])
        assert key[0] in data["shards"] and key not in seen and r["input_hash"] not in hashes
        seen.add(key)
        hashes.add(r["input_hash"])
        domains[r["domain"]] += 1
    assert seen
    matches = {}
    for v in ["1017"] if peer_only else ["1017", "1099"]:
        p = read(ROOT / f"natural-{v}-pairs.json")
        g = read(ROOT / f"natural-{v}-guards.json")
        m = next(m for m in p["receipts"] if m["arm"] == "pv")
        lib = data["libraries"][v]
        assert m["cases"] == data["cases"] and m["binary"] == lib["binary"] == g["binary"]
        assert m["stage"] == lib["stage"] and m["trace_digest"] == g["sha256"]
        rows = {(r["meta"]["shard"], r["meta"]["index"]): r for r in p["rows"]}
        events = {tuple(t[:2]): t[2:] for t in g["events"]}
        assert rows.keys() == events.keys() and len(rows) == 384
        out = guards = 0
        for r in data["rows"]:
            key = tuple(r["key"])
            old = rows[key]
            assert all(old["meta"][k] == r[k] for k in ["domain", "input_hash"])
            out += int(old["values"]["pv"]["output_hash"] == r["output_hash"])
            guards += int(events[key] == r["guards"])
        matches[v] = dict(output_matches=out, guard_matches=guards)
        if not partial:
            assert seen == rows.keys() and domains == dict(hotpot=192, squad=96, lookup=96)
    count = sum(x["hits"] for x in data["rows"])
    return dict(
        prompts=len(seen),
        domains=dict(domains),
        board=data["board"],
        launch_pairs=count,
        elements=count * CELLS,
        metadata=count * 1032,
        flags=count * 4 * 4096,
        decode_replays=sum(r["graphs"] for r in data["rows"]),
        different_bf16=0,
        different_metadata=0,
        different_flags=0,
        nonfinite=0,
        rescue_waves=sum(x["guards"][-1] for x in data["rows"]),
        warmup_waves=data["warmup"]["guards"][-1],
        versus_timed=matches,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--from-raw", type=Path)
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--peer-only", action="store_true", help="Cross-check only the archived 1017 timing panel"
    )
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    data = pack(a.from_raw) if a.from_raw else read(a.record)
    out = analyze(data, a.partial, a.peer_only)
    if a.from_raw:
        with a.record.open("x", encoding="utf8") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
