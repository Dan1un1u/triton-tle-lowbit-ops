"""Audit the M263 occupancy interventions against uninstrumented M247d times.

Each device metric comes from a separate graph replay. Only compare like
counters across allocations. No time is derived by adding event counters.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from reduction_counters import GRID, SIZES, split


SITES = {0: "m263loc0", 60: "m263loc60", 120: "m263"}
PASS = ("SQ_INSTS_VMEM_RD", "SQ_INSTS_VMEM_WR", "SQ_INSTS_LDS",
        "SQ_WAIT_INST_LDS", "SQ_LDS_BANK_CONFLICT", "SQ_INSTS_VALU", "SQ_INSTS_SALU")
SCALARS = ("GRBM_GUI_ACTIVE", "FetchSize", "WriteSize", "TCC_HIT_sum", "TCC_MISS_sum")
ORDERS = ("forward", "reverse")


def validate_call(key, size, call, clock, op, idx):
    image = op["binaries"]["p_duet"]
    program = op["norm"]["rowparity"] if key == "joint" else image["rms" if key == "post" else key]
    stock = clock["objects"][key]["stock"]
    cap = call["capacity"]
    assert program["sha256"] == stock["sha256"] == cap["program"]
    assert cap["symbol"] == stock["name"] and cap["groups"] == GRID[key]
    assert cap["threads"] == stock["waves"] * 64 and cap["lds"] == size
    assert call["waves"] == GRID[key] * stock["waves"]
    reported = call["reported"]
    assert reported["scr"] == stock["spills"] == program["spills"] == 0
    assert call["compiler_vgprs"] == stock["vgprs"] == program["vgprs"]
    assert reported["arch_vgpr"] == (stock["vgprs"] + 3) // 4 * 4
    assert reported["lds"] == (size + 511) // 512 * 512
    obs = clock["observations"][key][str(size)]
    assert obs["valid"] and cap["waves_per_cu"] == obs["driver"] == cap["blocks_per_cu"] * stock["waves"]
    assert call["paired_timings_us"] == obs["stock_us"][idx] > 0
    assert set(call["passes"]) == set(PASS + SCALARS) and set(call["per_wave"]) == set(PASS)
    counter = {}
    for name, series in call["passes"].items():
        samples = series["samples"]
        assert all(isfinite(x) and x >= 0 for x in samples)
        assert series == split([{name:x} for x in samples], name)
        counter[name] = median(samples)
        if name in PASS:
            assert call["per_wave"][name] == counter[name] / call["waves"]
    for tag, metric in (("read", "FetchSize"), ("write", "WriteSize")):
        assert call[tag+"_raw"] == counter[metric] == call[tag+"_MiB"] * 1024
    hits, misses = counter["TCC_HIT_sum"], counter["TCC_MISS_sum"]
    assert call["tcc_hit_fraction"] == hits / (hits + misses)


def validate(data, clock, op, site):
    assert data["site"] == site in SITES
    assert data["bus"] == clock["bus"] == op["bus"]
    assert data["case_index"] == clock["index"] == op["fixture"]
    assert data["stock_study"] == clock["study"]
    exact = data["exact"]
    assert exact["ok"] and exact["exact"] and exact["output_l2"] < .01
    correct = op["site_checks"][str(site)]["checks"]["p_duet"]
    assert {key:correct[key] for key in exact} == exact
    assert all(exact[key]==0 for key in ("scale_diff","code_diff","down_diff","out_diff"))
    idx = tuple(SITES).index(site)
    for label in ("FetchSize","WriteSize"):
        scale = data["raw_per_MiB"][label]
        assert scale == data["copy_128MiB"][label]/128 and .85*1024 < scale < 1.15*1024
    order = ("post", "gate", "encode", "down", "joint")
    assert data["order"] == [key+"_"+str(SIZES[key][i]) for i in range(4) for key in order
                             if i < len(SIZES[key])]
    assert set(data["calls"]) == set(SIZES)
    result = {}
    for key, sizes in SIZES.items():
        group = data["calls"][key]
        assert set(map(str,sizes)) == set(group)
        for size in sizes:
            validate_call(key, size, group[str(size)], clock, op, idx)
        # Always compare the selected launch with its higher or lower
        # residency control. Extra levels still have to pass every check.
        if key in ("gate","down"):
            control, chosen = 36864, 32768
        else:
            live = op["wave_budget"]["roles"][key]
            control, chosen = sizes[0], live["dynamic_lds"]
            assert group[str(chosen)]["capacity"]["program"] == live["program"]["sha256"]
        low, high = group[str(control)], group[str(chosen)]
        result[key] = dict(
            control_lds=control, selected_lds=chosen,
            time_us=[x["paired_timings_us"] for x in (low,high)],
            read_MiB=[x["read_MiB"] for x in (low,high)],
            write_MiB=[x["write_MiB"] for x in (low,high)],
            delta_pct=(high["paired_timings_us"]/low["paired_timings_us"]-1)*100,
            per_wave_delta={k:high["per_wave"][k]-low["per_wave"][k] for k in PASS},
            order_delta={metric:[(high["passes"][metric][order]-low["passes"][metric][order])/div
                                 for order in ORDERS]
                         for metric,div in [("FetchSize",1024),("WriteSize",1024),
                                            ("SQ_WAIT_INST_LDS",high["waves"]),
                                            ("GRBM_GUI_ACTIVE",1000)]})
    return result


def compare(evidence, sites=tuple(SITES)):
    def read(name):
        return json.loads((evidence/(name+".json")).read_bytes())
    clock, op = read("m247d-op"),read("m260op-op")
    assert sites and len(set(sites)) == len(sites)
    probes = {s:read(SITES[s]+"-op") for s in sites}
    assert len({p["study"] for p in probes.values()}) == 1
    return {site:validate(d,clock,op,site) for site,d in probes.items()}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence",type=Path,default=Path(__file__).with_name("evidence"))
    cli.add_argument("--sites",type=int,nargs="+",choices=SITES,default=tuple(SITES))
    a=cli.parse_args()
    print(json.dumps(compare(a.evidence,a.sites),indent=2,allow_nan=False))
