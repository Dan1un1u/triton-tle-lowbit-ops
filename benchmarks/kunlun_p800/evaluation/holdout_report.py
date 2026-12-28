"""Validate every greedy request before releasing aggregate or paired results."""
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean
import sys

from holdout_prepare import EACH, PROTOCOL

PIN = Path(__file__).with_name("holdout.sha256")
ARMS = ("bf16", "w8a8", "portable")


def validate(data, arm):
    def require(condition, msg):
        if not condition:
            raise ValueError(f"{arm}: {msg}")

    require(arm in ARMS and data["arm"] == arm and data["completed"] is True, "wrong or incomplete arm")
    require(data["protocol"] == PROTOCOL and data["manifest"] == PIN.read_text().strip(), "wrong panel")
    require(data["sampler"] == "natural-greedy-128-before-eos" and data["graph"] == "FULL_DECODE_ONLY"
            and data["device_uuid"], "graph, device or sampler mismatch")
    if arm == "portable":
        require(all(len(data["binaries"][k]) == 64 for k in ("binary", "early", "sampler")),
                "missing custom binaries")
    rows = data["samples"]
    require(len(rows) == len({r["input_hash"] for r in rows}) == 384, "missing or repeated inputs")
    for offset in range(0, 384, 64):
        require(Counter(r["domain"] for r in rows[offset:offset + 64]) == EACH, "unbalanced shard")
    for r in rows:
        s = r["score"]
        require(type(s["correct"]) is bool and 0 <= s["response_tokens"] <= 128
                and 0 <= s[metric(r["domain"])] <= 1 and r["graph_replays"] == 127, "invalid request")


def metric(domain):
    return "fields" if domain == "lookup" else "token_f1"


def paired(candidate, reference):
    pairs = [(a["domain"], int(a["score"]["correct"]), int(b["score"]["correct"]))
             for a, b in zip(candidate, reference)]
    by_domain = [[a - b for d, a, b in pairs if d == name] for name in EACH]
    rng = random.Random(5693)
    diffs = sorted(sum(sum(rng.choices(group, k=len(group))) for group in by_domain)
                   for _ in range(10000))
    return dict(gained=sum(a > b for _, a, b in pairs), lost=sum(a < b for _, a, b in pairs),
                delta_pp=100 * sum(a - b for _, a, b in pairs) / len(pairs),
                bootstrap95_pp=[100 * diffs[i] / len(pairs) for i in (249, 9749)])


def compare(results):
    devices = set()
    ordering = None
    scores = {}
    for arm in ARMS:
        data = results[arm]
        validate(data, arm)
        devices.add(data["device_uuid"])
        rows = data["samples"]
        keys = [(r["domain"], r["input_hash"]) for r in rows]
        if ordering is not None and ordering != keys:
            raise ValueError(f"Different input or order: {arm}")
        ordering = keys
        groups = {}
        for name in EACH:
            marks = [r["score"] for r in rows if r["domain"] == name]
            groups[name] = dict(n=len(marks), exact=sum(s["correct"] for s in marks),
                                **{metric(name): mean(s[metric(name)] for s in marks)})
        scores[arm] = dict(groups=groups, exact=sum(r["score"]["correct"] for r in rows),
                           by_item="".join("1" if r["score"]["correct"] else "0" for r in rows))
    if len(devices) != 1:
        raise ValueError("Different physical cards")
    return dict(protocol=PROTOCOL, manifest=PIN.read_text().strip(), n=384,
                sampler=results["portable"]["sampler"], graph="FULL_DECODE_ONLY",
                graph_replays_each=127, same_device=True, scores=scores,
                binaries=results["portable"]["binaries"],
                custom_minus={k: paired(results["portable"]["samples"], results[k]["samples"])
                              for k in ("w8a8", "bf16")})


if __name__ == "__main__":
    method, *paths = sys.argv[1:]
    if method == "check" and len(paths) == 2:
        validate(json.loads(Path(paths[0]).read_bytes()), paths[1])
        print("Validated 384 natural samples for", paths[1])
    elif method == "compare" and len(paths) == 3:
        print(json.dumps(compare({k: json.loads(Path(p).read_bytes()) for k, p in zip(ARMS, paths)}),
                         indent=2))
    else:
        raise SystemExit("check FILE ARM | compare BF16_JSON W8A8_JSON CUSTOM_JSON")
