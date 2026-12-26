"""Aggregate *sampled*, fixed-input sensitivity independently of model quality."""

import json
import math
import sys


def target(layer, keys):
    if layer == 45 or (keys == 16384 and layer >= 42):
        return 0
    if layer >= 42 or (keys == 16384 and layer in (27, 34, 36, 37, 38, 39, 40, 41)):
        return 2048
    if keys >= 24576 and layer in (22, 27, 34, 36, 37, 39):
        return 1024
    return 256


def report(data):
    results = {"positions_per_head": data["count_per_head"], "chunks": {}}
    for n in (16384, 24576, 32768):
        rows = [data["scores"][f"{l}-{n}"] for l in range(48)]
        info = results["chunks"][str(n)] = {
            "sampled_peak_min": min(r["peak_min"] for r in rows),
            "sampled_peak_max": max(r["peak_max"] for r in rows),
            "max_mass_log2": max(r["mass_max_log2"] for r in rows),
            "largest_per_layer_saturation": max(r["v_saturated"] for r in rows),
            "max_mass_layer": max(range(48), key=lambda i: rows[i]["mass_max_log2"]),
            "window": {},
        }
        for window in (32, 128, 512, n):
            tails = (0, 256, 1024, 2048, "T150") if window in (32, 128) else (256,)
            for tail in tails:
                valid = [
                    (l, target(l, n) if tail == "T150" else tail)
                    for l in range(48)
                    if tail != "T150" or target(l, n)
                ]
                values = {l: rows[l]["per_window"][f"{window}-{t}"] for l, t in valid}
                den = sum(rows[l]["den"] for l, t in valid)
                info["window"][f"{window}-{tail}"] = {
                    "mixed": len(values),
                    "l2": math.sqrt(sum(v["error2"] for v in values.values()) / den),
                    "max": max(v["l2"] for v in values.values()),
                    "exceed": [l for l, v in values.items() if v["l2"] >= 0.01],
                    "l2_by_layer": {l: v["l2"] for l, v in values.items()},
                }
    return results


if __name__ == "__main__":
    print(json.dumps(report(json.load(open(sys.argv[1]))), indent=2))
