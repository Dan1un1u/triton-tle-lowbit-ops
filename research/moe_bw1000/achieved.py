"""Read-only calibration of released kernels against separately timed device probes.

These ratios are measurements relative to a workload. They are neither fractions
of a hardware peak nor additive components of a kernel's duration. The optional
clock bracket is collected with a *different*, instrumented program.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median


def calibration(probe):
    """Admit the preselected dependent MMAC, reducing read and bulk copy only."""
    data = probe["rates"]
    rows = probe["timing"]["timings"]
    assert rows["sites"] == 1 and min(rows["rounds"]) >= 20
    assert probe["fragments"]["23"]["interleaved"] == 0
    assert probe["fragments"]["24"]["contiguous"] == 0
    stats = {}
    for code, size in (("31", 1280 * 128 * 128), ("32", 1280 * 128),
                       ("21", 1 << 24), ("22", 1 << 27)):
        obs = probe["checks"][code]
        assert obs["size"] == size and obs["eager"] == 0 and obs["graph"] == [0] * 3
        elapsed, = rows["entries"][code]["median_us"]
        assert math.isfinite(elapsed) and elapsed > 0
        item = data[code]
        if code in ("31", "32"):
            assert item["isa"]["static"]["v_mmac_i32_16x16x32_i8"] >= 32
            assert item["ops"] == 1280 * 2 * 128 * 128 * 64 * 128
            value = item["ops"] / elapsed / 1e6
            assert math.isclose(item["TOPs"], value)
        else:
            assert item["bytes"] == 4 * ((1 << 27) + size)
            value = item["bytes"] / elapsed / 1e3
            assert math.isclose(item["GBs"], value)
        stats[code] = value
    return dict(repeat_store_TOPs=stats["31"], repeat_reduce_TOPs=stats["32"],
                reduce_read_GBs=stats["21"], copy_GBs=stats["22"])


def rates(accounting, probe):
    assert accounting["bus"] == probe["bus"]
    scale = calibration(probe)
    result = {}
    for phase, entries in (("prefill", accounting["prefill_lab"]["on_device"]),
                           ("decode", accounting["decode_lab"])):
        table = result[phase] = {}
        for key, info in entries.items():
            us = info["us"]
            assert us > 0 and math.isfinite(us)
            gb = (info["read_MiB"] + info["write_MiB"]) * 2**20 / (us * 1e3)
            assert math.isclose(info["device_GBs" if phase == "prefill" else "effective_GBs"], gb)
            row = table[key] = dict(us=us, counter_GBs=gb, relative_to_copy=gb / scale["copy_GBs"])
            if "useful_TOPs" in info:
                top = info["useful_TOPs"]
                if phase == "prefill":
                    n = 65536 * 2048 * 768 * (4 if key.startswith("gate") else 2)
                else:
                    n = info["weight_MiB"] * 2**21
                assert math.isclose(top, n / (us * 1e6))
                row.update(useful_TOPs=top, relative_to_repeat=top / scale["repeat_reduce_TOPs"])
    return dict(control=scale, bus=probe["bus"], measurement=accounting["study"],
                calibration=probe["study"], **result)


def windows(obj, row, cus):
    """Recompute the wave area at one LDS size. Omit unverified per-CU data."""
    assert obj["probe"]["sha256"] != obj["stock"]["sha256"]
    for prop in ("vgprs", "waves", "lds", "spills", "limit"):
        assert obj["stock"][prop] == obj["probe"][prop]
    count = len(row["stock_us"])
    samples = row["wave_intervals"]
    assert count == len(row["probe_us"]) and len(samples) == count * 7
    assert count in (3, 4) and obj["stock"]["spills"] == 0
    values, ok = [], True
    for s in samples:
        assert s["driver_prediction"] == row["driver"] and s["span_ticks"] > 0
        v = s["integral_wave_ticks"] / (cus * s["span_ticks"])
        assert 0 < v <= s["max_global"] / cus and v == s["mean"]
        assert s["above_prediction"] == (s["max_global"] > cus * row["driver"])
        assert s["one_tick_range"][0] <= v <= s["one_tick_range"][1]
        assert 0 <= s["same_tick"] <= s["empty_slots"] < s["waves"]
        if s["placement_checked"]:
            assert s["slot_conflicts"] == 0 and s["peak_per_location"] <= s["hard_cap"]
            assert s["mask_counts"][str(s["mask_bits"])] == cus
        else:
            ok = False
        values.append(v)
    above = sum(s["above_prediction"] for s in samples)
    cost = sum(row["probe_us"]) / sum(row["stock_us"])
    assert row["valid"] == ok and median(values) == row["median_waves"]
    assert math.isclose(row["probe_time_ratio"], cost) and above == row["above_prediction"]
    return dict(waves_per_cu=median(values), driver=row["driver"], n=len(samples),
                exceeds_driver=above, placement_verified=ok, instrumented_time_ratio=cost,
                range_per_cu=[min(values), max(values)],
                local_waves=median(s["local_weighted"] for s in samples) if ok else None)


def occupancy(op, wave):
    """Ensure stock binaries correspond to this delivery before using clocks."""
    assert wave["diagnostic"] and wave["stage"] == "M247"
    assert op["bus"] == wave["bus"] and op["fixture"] == wave["index"]
    roles = op["wave_budget"]["roles"]
    out = {}
    for key in ("gate", "down", "joint", "post", "encode"):
        binary = (roles[key]["program"] if key in roles else op["binaries"]["p_duet"][key])
        obj = wave["objects"][key]
        assert all(obj["stock"][k] == v for k, v in binary.items()), key
        if key in roles:
            lds = roles[key]["dynamic_lds"]
        else:
            lds = op[key+"_issue"]["lds"]
            assert lds == obj["stock"]["lds"]
        data = wave["observations"][key]
        choices = {k: windows(obj, r, wave["cu"]) for k, r in data.items()}
        assert str(lds) in choices
        if key in roles:
            assert choices[str(lds)]["driver"] == roles[key]["waves_per_cu"]
        out[key] = dict(release_lds=lds, stock_sha256=binary["sha256"], diagnostic=choices)
    return out


def collect(folder, wave=True):
    def get(key):
        return json.loads((Path(folder)/(key + ".json")).read_bytes())
    accounting = get("m260-accounting")
    proof = get("m260op-op")
    assert proof["study"] == accounting["study"] and proof["bus"] == accounting["bus"]
    control = get("m262-op")
    assert proof["fixture"] == control["fixture"]
    result = rates(accounting, control)
    if wave:
        clock = get("m247d-op")
        result["clock_study"] = clock["study"]
        result["clock_diagnostic"] = occupancy(proof, clock)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent/"evidence")
    p.add_argument("--no-clocks", action="store_true")
    args = p.parse_args()
    print(json.dumps(collect(args.dir, not args.no_clocks), allow_nan=False, indent=2))
