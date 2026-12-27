"""Static, auditable dispatch of BW1000 numerical contracts, only for Prefill."""
import hashlib
import json
import re
from collections import Counter

KEYS = (8192, 16384, 24576, 32768)
ELIGIBLE = frozenset((1175, 1176, 1184, 1201, 1202, 1203, 1204, 1205, 1209,
                      1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220,
                      1221, 1222, 1223, 1224, 1225, 1226, 1227, 1228, 1229, *range(1230,1239), *range(1245,1250), *range(1260,1265),*range(1266,1274)))
DEFAULT = 1153


def _layers(text):
    if text == "all":
        return list(range(48))
    chosen = set()
    for token in text.split(","):
        if not re.fullmatch(r"\d+(?:-\d+)?", token):
            raise ValueError("Expected zero-based layer numbers or inclusive ranges")
        lo, hi = int(token.split("-")[0]), int(token.split("-")[-1])
        if not 0 <= lo <= hi < 48 or chosen.intersection(range(lo,hi+1)):
            raise ValueError("Overlapping or invalid layer range")
        chosen.update(range(lo,hi+1))
    return sorted(chosen)


def plan(tokens):
    """Parse e.g. 1184/8192,16384/1,33 or 1209/all/10-15."""
    table = [[DEFAULT]*48 for n in KEYS]
    for spec in tokens:
        version, slots, targets = spec.split("/")
        v = int(version)
        keys = KEYS if slots == "all" else tuple(map(int, slots.split(",")))
        if v not in ELIGIBLE or not keys or not set(keys) <= set(KEYS):
            raise ValueError(f"Invalid Prefill dispatch rule {spec}")
        for n in keys:
            for layer in _layers(targets):
                row = table[KEYS.index(n)]
                if row[layer] != DEFAULT:
                    raise ValueError(f"Two policies for layer {layer}, keys={n}")
                row[layer]=v
    flat = [v for row in table for v in row]
    if not tokens or flat.count(DEFAULT) in (0,len(flat)):
        raise ValueError("Selective scheduling must retain some control calls")
    raw = json.dumps(flat,separators=(",", ":")).encode()
    return dict(format=2, default=DEFAULT, specs=list(tokens),
                sha256=hashlib.sha256(raw).hexdigest(),
                counts={str(k):v for k,v in sorted(Counter(flat).items())}), flat


def validated(record, proof=None):
    reconstructed, flat = plan(record["specs"])
    if record != reconstructed:
        raise ValueError("Recipe digest or counts do not match")
    route = {(n,layer):flat[i*48+layer] for i,n in enumerate(KEYS) for layer in range(48)}
    if proof is not None:
        if not proof["verified"] or proof["args"]["tail"] != 256:
            raise ValueError("Missing full operation proof")
        valid = set()
        for test in proof["tests"]:
            for v in proof["args"]["variants"]:
                row=test["accuracy"][str(v)]
                if (test["tail"] == 256 and row["full_matches_ready"]
                        and row["elements"] == 8192*32*128 and 0 <= row["same_l2"] < .01):
                    valid.add((test["keys"],test["dtype"],v))
        missing = {(n,dt,v) for (n,_),v in route.items()
                   for dt in ("bf16","fp16")} - valid
        if missing:
            raise ValueError(f"Missing same-contract proof {sorted(missing)}")
    return route
