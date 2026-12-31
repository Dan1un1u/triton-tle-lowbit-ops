"""M263. Validate and link counter groups to the timed, non-instrumented images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import flow


GRID = {"gate": 639*6, "down": 639*8, "encode": 4096, "joint": 8192, "post": 8192}
SIZES = {"gate": (32768,36864), "down": (32768,36864), "encode": (64,16384,20480,32768),
         "joint": (16,16384,20480,32768), "post": (16,16384,20480,32768)}


def packet(item, cap, role, lds, stock):
    assert item["name"] == role + "_" + str(lds)
    assert item["lds"] == cap["lds"] == lds
    assert item["code"]["sha256"] == cap["program"] == stock["sha256"]
    assert item["symbol"] == cap["symbol"] == stock["name"]
    assert item["grid"] == cap["groups"] == GRID[role]
    assert item["threads"] == cap["threads"] == 64 * stock["waves"]
    assert cap["waves_per_cu"] == cap["blocks_per_cu"] * stock["waves"] > 0
    assert item["reported"]["scr"] == item["code"]["spills"] == 0
    assert item["reported"]["lds"] == ((lds+511)//512)*512
    # DTK reports the allocation granule, whereas Triton exposes the last
    # register index plus one. Preserve both quantities in the report.
    assert item["code"]["vgprs"] == stock["vgprs"]
    assert item["reported"]["arch_vgpr"] == ((stock["vgprs"]+3)//4)*4


def split(rows, key):
    """Three forward and three reverse repetitions. Never add different passes."""
    assert len(rows) == 6
    seq = [r[key] for r in rows]
    assert min(seq) >= 0
    return dict(forward=median(seq[::2]), reverse=median(seq[1::2]),
                low=min(seq), high=max(seq), samples=seq)


def review(data, wave):
    assert data["complete"] and wave["stage"] == "M247" and wave["diagnostic"]
    assert data["bus"] == wave["bus"] and data["index"] == wave["index"]
    x = data["paired_lds"]
    site = x["site"]
    assert site["site"] == data["case"] and x["reference"] == wave["ref"]
    assert site["correct"]["exact"] and site["correct"]["ok"] and site["correct"]["output_l2"] < .01
    assert x["same_parameters"]
    kernels = {k["name"]: k for k in data["kernels"]}
    assert len(kernels) == len(data["kernels"]) == 17
    assert list(kernels) == x["order"] + ["copy128"]
    expected = {"waves", "lds", "read", "write", "cache", "issue"}
    assert set(data["metrics"]) == expected
    for group in data["metrics"].values():
        assert set(group) == set(kernels)
        assert all(len(rows)==6 for rows in group.values())
    c = flow.machine(data)
    assert all(0.85*1024 < a < 1.15*1024 for a in c["raw_per_MiB"].values())
    info = dict(site=site["site"], exact=site["correct"], order=x["order"], stock_study=wave["study"],
                study=data["study"], case_index=data["index"], bus=data["bus"], calls={},
                copy_128MiB=c["copy_128MiB"], raw_per_MiB=c["raw_per_MiB"])
    idx = (0,60,120).index(info["site"])
    for role, sizes in SIZES.items():
        stock = wave["objects"][role]["stock"]
        info["calls"][role] = group = {}
        assert len(sizes) == len(site[role])
        for item, size in zip(site[role], sizes, strict=True):
            name = item["name"]
            assert item["exact"]
            cap = item["capacity"]
            packet(kernels[name], cap, role, size, stock)
            clocks = wave["observations"][role][str(size)]
            assert cap["waves_per_cu"] == clocks["driver"]
            stats = c["kernels"][name]
            splits = {}
            for pass_data in data["metrics"].values():
                rows = pass_data[name]
                for metric in rows[0]:
                    if metric == "SQ_WAVES":
                        assert all(row[metric] == stats["waves"] for row in rows)
                    else:
                        assert metric not in splits
                        splits[metric] = split(rows, metric)
            group[str(size)] = dict(**stats, compiler_vgprs=stock["vgprs"], capacity=cap,
                                    paired_timings_us=clocks["stock_us"][idx],
                                    passes=splits)
    return info


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parse = argparse.ArgumentParser(description=__doc__)
    for k in ("profile","brackets","dest"):
        parse.add_argument(k,type=Path)
    a = parse.parse_args()
    result = review(json.loads(a.profile.read_bytes()),json.loads(a.brackets.read_bytes()))
    with a.dest.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
