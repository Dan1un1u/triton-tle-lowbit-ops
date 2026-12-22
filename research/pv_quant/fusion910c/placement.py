"""Within-process TP worker locality crossover. No graph, system or cgroup changes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from score import check_cfg, read
from timing import compare, medians, proof, timing

NAMES = ("auto", "node0", "node1", "node2", "node3")


def settings(typed):
    return (
        ("auto", "typed_auto", "node0", "typed_node0", "node2", "typed_node2")
        if typed
        else NAMES
    )


def orders(names=NAMES):
    for step in (1, -1):
        perm = names[::step]
        for shift in range(len(perm)):
            yield perm[shift:] + perm[:shift]


RPC = """
    def flagos_host_zone(self, zone):
        import ctypes, os
        from pathlib import Path
        from decode_host_compat import cpu_range
        state=self.flagos_host_decode
        allowed=state.allowed
        m=[]
        for file in sorted(Path('/sys/devices/system/node').glob('node*/cpulist'),
                           key=lambda x:int(x.parent.name[4:])):
            files=[]
            seen=set()
            for cpu in sorted(cpu_range(file.read_text()) & allowed):
                thread=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
                if thread not in seen:
                    files.append(cpu)
                    seen.add(thread)
            if files:
                assert len(files)>=32, len(files)
                j=BOARD_OFFSET
                m.append((int(file.parent.name[4:]),files[j:j+4]))
        assert len(m)==4, m
        assert zone in ("auto","node0","node1","node2","node3")
        focus=None if zone=="auto" else set(m[int(zone[-1])][1])
        assert not focus or (len(focus)==4 and focus<=allowed)
        state.focus=focus
        os.sched_setaffinity(0,focus or allowed)
        assert os.sched_getaffinity(0)==(focus or allowed)
        cpu=ctypes.CDLL(None).sched_getcpu()
        assert cpu in (focus or allowed)
        return dict(rank=self.rank,zone=zone,allowed=len(allowed),zones=m,cpu=cpu)
"""

CROSS = """
    def grid_call(zone,label):
        return call("guard",labelHOST)
    def zones(zone):
        zone=zone.split("_")[-1]
        return sorted(engine.collective_rpc("flagos_host_zone",timeout=60,args=(zone,)), key=lambda x:x["rank"])
    report["placement"]={"rounds":[],"probe":[]}
    trial=report["placement"]
    try:
        for i,order in enumerate(ORDERS):
            pair={"order":order}
            for zone in order:
                before=zones(zone)
                row=grid_call(zone,f"pv-guard-grid-{i}-{zone}")
                pair[zone]=dict(before=before,row=row,after=zones(zone))
            trial["rounds"].append(pair)
            write(output,report)
            print("GRID",i, {k:round(pair[k]["row"]["decode_s"]*1e3,2) for k in order},flush=True)
        for i,zone in enumerate(NAMES):
            before=zones(zone)
            enable(engine,"flagos_host_update_trace",True)
            try:
                row=grid_call(zone,f"pv-guard-grid-profile-{zone}")
            finally:
                stats=engine.collective_rpc("flagos_host_update_trace",timeout=90,args=(False,))
            trial["probe"].append(dict(zone=zone,row=row,before=before,after=zones(zone),trace=stats))
    finally:
        trial["reset"]=zones("auto")
"""


def install(m, stage, bench, cfg):
    host = stage / "decode_host_compat.py"
    m.replace_once(
        host,
        'self.cores if mode == "rank_affinity" else self.allowed',
        'self.cores if mode == "rank_affinity" else (getattr(self,"focus",None) or self.allowed)',
    )
    m.replace_once(
        host,
        "            self.origin = self.runner._update_full_graph_params_if_needed",
        "            import ctypes\n            getcpu=ctypes.CDLL(None).sched_getcpu\n            self.origin = self.runner._update_full_graph_params_if_needed",
    )
    m.replace_once(
        host,
        "self.times.append((wall / 1000, cpu / 1000))",
        "self.times.append((wall / 1000, cpu / 1000,getcpu()))",
    )
    compile(host.read_text(), str(host), "exec")
    line = "    def flagos_host_update_trace(self, enable):"
    m.replace_once(
        bench,
        line,
        RPC.replace("BOARD_OFFSET", str(4 * (cfg["board"] % 8))) + "\n" + line,
    )
    text = bench.read_text()
    i = text.index(
        '    for target, count in (("warmups", warmups), ("samples", rounds)):'
    )
    j = text.index('    report["kv_after"] = fixed_tables("check")', i)
    typed = bool(cfg.get("fia"))
    names = settings(typed)
    loop = CROSS.replace("ORDERS", repr(list(orders(names)))).replace(
        "NAMES", repr(names)
    )
    arg = (
        ',host=("typed" if zone.startswith("typed_") else "arg_cache")' if typed else ""
    )
    m.replace_once(bench, text[i:j], loop.replace("labelHOST", "label" + arg))
    cfg["host_grid"] = True
    cfg["natural_timing"] = False


def summarize(path, board):
    data = read(path)
    check_cfg(data, board)
    cfg = data["pv"]
    assert (
        data["completed"] and cfg["host_grid"] and data["host_modes"] == ["arg_cache"]
    )
    assert cfg["gate_math"]["variant"] == "div"
    typed = bool(cfg.get("fia"))
    if typed:
        assert not cfg["fia"]["trial"]
        assert (
            cfg["fia"]["source"]
            == sha256(Path(__file__).with_name("fia_bind.cpp").read_bytes()).hexdigest()
        )
    names = settings(typed)
    assert data["kv_after"] == data["kv_install"] and data["prefill_swiglu_arms"] == [
        "pipe8"
    ]
    grid = data["placement"]
    groups = [r["zones"] for r in grid["reset"]]
    assert set(a[0] for z in groups for a in z) == set(range(8))

    def validate(rows, name):
        name = name.split("_")[-1]
        assert [r["rank"] for r in rows] == [0, 1]
        for rank, r in enumerate(rows):
            assert r["zone"] == name and r["zones"] == groups[rank]
            if name != "auto":
                assert r["cpu"] in groups[rank][int(name[-1])][1]

    validate(grid["reset"], "auto")
    values = {n: [] for n in names}
    cpus = {n: [[], []] for n in names}
    routes = []

    def trial(v, name):
        name = name.split("_")[-1]
        row = v["row"]
        routes.append(proof(row, cfg, "guard", data["trajectory_sha256"]))
        validate(v["before"], name)
        validate(v["after"], name)
        assert [w["rank"] for w in row["host_workers"]] == [0, 1]
        assert sorted(
            (w["rank"], w["replaced"]) for w in row["fixed_decode_workers"]
        ) == [(0, 128), (1, 128)]
        for w in row["host_workers"]:
            assert w["active"] == (w["allowed"] if name == "auto" else 4)
        return timing(row)

    assert len(grid["rounds"]) == 2 * len(names) and len(grid["probe"]) == len(names)
    prior = {}
    for order, pair in zip(orders(names), grid["rounds"]):
        assert order == tuple(pair["order"])
        for n in order:
            values[n].append(trial(pair[n], n))
            for worker in pair[n]["row"]["host_workers"]:
                rank = worker["rank"]
                if typed:
                    if rank in prior:
                        assert worker["typed_steps"] - prior[rank] == 127 * int(
                            n.startswith("typed_")
                        )
                    prior[rank] = worker["typed_steps"]
            for part in ("before", "after"):
                for i, w in enumerate(pair[n][part]):
                    cpus[n][i].append(w["cpu"])
    profiles = {}
    for n, z in zip(names, grid["probe"]):
        assert n == z["zone"]
        el = trial(z, n)
        zone = n.split("_")[-1]
        stats = []
        for rank, item in enumerate(sorted(z["trace"], key=lambda x: x["rank"])):
            assert rank == item["rank"] and len(item["updates"]) in (127, 128)
            wall, cpu, ids = zip(*item["updates"][-127:])
            assert len(ids) == 127
            if zone != "auto":
                assert set(ids) <= set(groups[rank][int(zone[-1])][1])
            stats.append(
                dict(
                    wall_us=median(wall),
                    cpu_us=median(cpu),
                    elapsed_ms=sum(wall) / 1000,
                    cpu_ms=sum(cpu) / 1000,
                    migrations=sum(x != y for x, y in zip(ids, ids[1:])),
                    cores=len(set(ids)),
                )
            )
        profiles[n] = dict(instrumented_ms=el, per_rank=stats)
    assert all(r == routes[0] for r in routes)
    return dict(
        board=board,
        typed=cfg.get("fia"),
        method_ab={
            k: compare(v, values["typed_" + k])
            for k, v in values.items()
            if typed and not k.startswith("typed_")
        },
        source=sha256(path.read_bytes()).hexdigest(),
        numa_ids=[[x[0] for x in g] for g in groups],
        route=routes[0],
        samples=values,
        median_ms={k: medians(v) for k, v in values.items()},
        versus_auto={
            k: compare(values["auto"], v) for k, v in values.items() if k != "auto"
        },
        profile=profiles,
        endpoint_cpus={k: [len(Counter(z)) for z in c] for k, c in cpus.items()},
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("input", type=Path)
    a.add_argument("--board", type=int, required=True)
    a.add_argument("--save", type=Path, required=True)
    ns = a.parse_args()
    if not __debug__:
        raise RuntimeError("Use assertions")
    rec = summarize(ns.input, ns.board)
    ns.save.write_text(json.dumps(rec, indent=2) + "\n")
    print(rec["median_ms"])
