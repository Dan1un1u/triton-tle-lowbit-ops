"""Compare actual owner plans to alternatives on identical activation counts.

On the diagnostic host. Only counts and predicted bytes are used, never fixed
expert decisions from an evaluation input. This is not a wall-clock timer.
"""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import mean

from gate_ownership import top, wide_tails


def read(path):
    return json.loads(path.read_bytes())


def decision(a, b, hot):
    if hot:
        return wide_tails(a, b, "wide4")
    return a, b


def blocks(n):
    return (n + 255) // 256


def lane(n):
    return (n + 127) // 128 * 128


def spot(a, b, p, q):
    # Own partition handles the local population and the inbound suffix.
    # Mirrored partition handles only the prefix staying on this die.
    return (lane(a + q) + lane(a - p), blocks(a + q) + blocks(a - p), q, p)


def validate(x, y, selected):
    ca, cb = x[0], y[0]
    assert len(ca) == len(cb) == 128 and sum(ca) == sum(cb) == 32768
    assert all(0 <= t <= 4096 for t in ca + cb)
    totals = [0, 0]
    for i, (a, b) in enumerate(zip(ca, cb)):
        p, q = decision(a, b, i in selected)
        for j, (item, local, peer, left, right) in enumerate(
            ((x, a, b, p, q), (y, b, a, q, p))
        ):
            assert item[1][i] == local - left and item[2][i] == right
            totals[j] += spot(local, peer, left, right)[1]
            assert item[3][i] == totals[j]
    assert max(totals) <= 640


def counterfactual(ca, cb, keep):
    total = [[0] * 4 for _ in (0, 1)]
    misses = 0
    for i, (a, b) in enumerate(zip(ca, cb)):
        hot = i in keep
        if not hot:
            misses += a + b
        p, q = decision(a, b, hot)
        for v, vec in zip(total, (spot(a, b, p, q), spot(b, a, q, p))):
            for j, t in enumerate(vec):
                v[j] += t
    # A CTA handles one of three 128-column Gate/Up pairs, even for the tail.
    return dict(
        missed=misses,
        remote=total[0][2] + total[1][2],
        peak_send=max(t[2] for t in total),
        worst_m=max(t[0] for t in total),
        busy_cta=3 * max(t[1] for t in total),
    )


def inputs(folder):
    info = read(folder / "manifest.json")
    job = folder.parent / (folder.name + "-" + str(info["shard"]) + "-block-dev")
    cfg = [read(job / f"seq-r{j}.json") for j in (0, 1)]
    assert cfg[0]["peer_gate_experts"] == cfg[1]["peer_gate_experts"]
    keep = [set(xs) for xs in cfg[0]["peer_gate_experts"]]
    if not keep:
        keep = [set(range(128))] * 48
    assert len(keep) == 48 and all(len(x) == cfg[0]["executed_peer_rows"] for x in keep)
    return info, job, keep


def metrics(rows):
    def avg(key):
        return mean(x[key] for x in rows)

    return dict(
        observations=len(rows),
        miss_frac=avg("missed") / 65536,
        both_directions_mib=avg("remote") * 768 / 2**20,
        peak_send_mib=avg("peak_send") * 768 / 2**20,
        p95_peak_send_mib=sorted(t["peak_send"] for t in rows)[
            ceil(len(rows) * 0.95) - 1
        ]
        * 768
        / 2**20,
        busiest_padded_rows=avg("worst_m"),
        busiest_cta=avg("busy_cta"),
    )


def study(folder, others):
    meta, job, active = inputs(folder)
    assert meta["placement_log"]
    (rows,) = read(folder / "diagnostic_rows.json").values()
    assert len(rows) == meta["samples"] and len(
        set(t["input_hash"] for t in rows)
    ) == len(rows)
    keys = {meta["tp_codec"]: active, "full": [set(range(128))] * 48}
    for f in others:
        i, _, deploy = inputs(f)
        key = i["tp_codec"]
        assert key not in keys and i["base"] == meta["base"]
        keys[key] = deploy
    for size in {48, 64, 80, 96}:
        keys["oracle" + str(size)] = size
    keys = dict(sorted(keys.items()))
    sums = {k: {} for k in keys}
    source = sha256()
    all_chunks = []
    # Drop both unmeasured warmups, but verify the actual cache was chosen by
    # the first 8192 tokens. No timed result or answer is used for calibration.
    for t, item in enumerate([None, None] + rows):
        owners = []
        for rank in (0, 1):
            raw = (job / f"placement-{rank}-{t}.json").read_bytes()
            source.update(raw)
            owners.append(json.loads(raw))
        assert len(owners[0]) == len(owners[1]) == 192
        for index, (x, y) in enumerate(zip(*owners)):
            layer = index % 48
            validate(x, y, active[layer])
            weights = [a + b for a, b in zip(x[0], y[0])]
            if t == 0 and index < 48:
                assert top(weights, len(active[layer])) == active[layer]
            if item is None:
                continue
            for label, table in keys.items():
                keep = top(weights, table) if isinstance(table, int) else table[layer]
                measurement = counterfactual(x[0], y[0], keep)
                bucket = sums[label]
                for k in ("all", item["domain"], "chunk" + str(index // 48)):
                    bucket.setdefault(k, []).append(measurement)
            all_chunks.append((item["input_hash"], index))
    assert len(set(all_chunks)) == 192 * len(rows)
    return dict(
        mode=meta["tp_codec"],
        devices=meta["devices"],
        head=meta["head"],
        diagnostic_only=True,
        n=len(rows),
        plan_sha256=source.hexdigest(),
        inputs=[(x["input_hash"], x["output_hash"], x["domain"]) for x in rows],
        decisions={
            k: {section: metrics(v) for section, v in grp.items()}
            for k, grp in sums.items()
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("diagnostic", type=Path)
    p.add_argument("--other", type=Path, nargs="*", default=[])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    r = study(args.diagnostic, args.other)
    args.output.write_text(json.dumps(r, allow_nan=False, indent=1) + "\n")
    for label, v in r["decisions"].items():
        print(
            label,
            round(v["all"]["miss_frac"], 4),
            round(v["all"]["peak_send_mib"], 3),
            round(v["all"]["busiest_cta"], 1),
        )
