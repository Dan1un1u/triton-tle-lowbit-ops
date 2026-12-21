"""Factorial fork of the C8 prefill benchmark.

Cross the unchanged C8/mixed PV choice with original/independent static KV
scales. Only one model instance per batch. Run an additional check in both
activation directions after scoring, never include it in the timed arms.
"""

import json
import shutil
import sys
from pathlib import Path

import both_live
import key_live
import live
import mixed_depth
import propagate
import value_live
from run import digest


ARMS = ("stock_c8", "stock_pv", "dev_c8", "dev_pv")
ORDERS = tuple(
    tuple(ARMS[j] for j in order)
    for order in ((0, 1, 2, 3), (1, 3, 0, 2), (3, 2, 1, 0), (2, 0, 3, 1))
)


TOGGLE = """
    def flagos_pv_direction(self, direction):
        import live_probe
        assert type(direction) == bool
        live_probe.FORWARD = direction
        return (self.rank,live_probe.FORWARD)
"""


SETUP = """
    orders = __ORDERS__
    modes = orders[0]
    report["tables"] = {}
    report["joint_study"] = True
    def use_table(arm):
        assert arm in modes
        name = "dev_kv" if arm.startswith("dev_") else "stock_kv"
        group = sorted(engine.collective_rpc("flagos_crossover_key",timeout=90,args=(name,)),
                       key=lambda z:z["rank"])
        assert [v["rank"] for v in group] == [0,1] and all(v["mode"]==name for v in group)
        assert group == report["tables"].setdefault(name,group)
        return [[v["k"],v["v"]] for v in group]
    def choose(arm):
        table = use_table(arm)
        name = "int8" if arm.endswith("_pv") else "frozen"
        enable(engine,"flagos_select_pv",name)
        return name,table

    use_table("dev_c8")
    use_table("stock_c8")
    for old,new in zip(report["tables"]["stock_kv"],report["tables"]["dev_kv"],strict=True):
        assert old["k"] != new["k"] and old["v"] != new["v"]
        assert old["delta"] == new["delta"]
""".replace("__ORDERS__", repr(ORDERS))


TASK = """
        if pv_cfg.get("tasks") is not None:
            from tokenizers import Tokenizer
            from e2e_bench_common import token_hash
            from paired_tasks import get_benchmark,long_pair,benchmark_score
            long_rows=get_benchmark()
            assert len(long_rows)==pv_cfg["task_count"] and pv_cfg["tasks"]==0
            tok=Tokenizer.from_file("/models/int8/tokenizer.json")
            report["tasks"]=[]

            def direction(forward):
                states=sorted(engine.collective_rpc("flagos_pv_direction",args=(forward,)))
                assert [tuple(z) for z in states]==[(0,forward),(1,forward)]

            def once(mode,label):
                start=get_test_workers("arg_cache")
                entry=run(candidate,label)
                workers=validate(mode)
                end=sorted(get_workers(engine,"flagos_host_decode_status"),key=lambda z:z["rank"])
                for rn,(prev,now) in enumerate(zip(start,end,strict=True)):
                    assert rn==prev["rank"]==now["rank"] and prev["active"]==now["active"]
                    assert now["graph_fallbacks"] == prev["graph_fallbacks"] == {}
                    assert now["graph_calls"]-prev["graph_calls"]==127
                assert len(end)==len(workers)==2
                got=pv_ids.pop(label)
                assert len(got)==OUTPUT_TOKENS==128 and entry["output_token_sha256"]==token_hash(list(got))
                return entry, workers, got

            for index in range(pv_cfg["task_count"]):
                ids,case=long_pair(long_rows,index)
                truth=case.pop("answer")
                order=orders[index%4]
                case.update(input_sha=token_hash(ids),suite=0,order=order)
                for arm in order:
                    name,table=choose(arm)
                    entry,workers,got=once(name,f"pv-{name}-{arm}-task-{index}")
                    metrics_task=benchmark_score(tok,got,truth)
                    case[arm]=dict(**metrics_task,table=table,replays=[127,127],
                        elapsed_ms=[1000*entry[z] for z in ("prefill_s","decode_s","wall_s")],
                        hits=[len(w["hits"]) for w in workers])
                case["reference_table"]=use_table("dev_pv")
                for forward in (False,True):
                    direction(forward)
                    enable(engine,"flagos_select_pv","shadow")
                    _,workers,_=once("shadow",f"pv-shadow-{int(forward)}-task-{index}")
                    run_key="propagated" if forward else "reference"
                    checks=case[run_key]={"audit":[],"guard_proofs":[]}
                    for worker in workers:
                        assert len(worker["checks"])==144
                        for check in worker["checks"]:
                            assert check["rejection_exact"] and bool(check.get("forward_exact"))==forward
                            key=[worker["rank"],check["layer"],check["context"]]
                            if check["flag_diff"]:
                                proof=check["mask_proof"]
                                assert proof["both_match"] and proof["method"]=="forced_union_v1"
                                checks["guard_proofs"].append(key+[proof])
                            checks["audit"].append(key+[check["sq_error"],check["sq_norm"],check["l2"],
                                    check["p99"],check["rejects"],check["flag_diff"]])
                direction(False)
                report["tasks"].append(case)
                print("PV_CALIBRATED",index,len(case["propagated"]["audit"]),
                    max(x[5] for t in ("reference","propagated") for x in case[t]["audit"]),flush=True)
                if index%4==3:
                    write(output,report)
            use_table("stock_c8")
"""


def edit(m, stage, args, cfg, key, value):
    assert digest(key) == key_live.SCALES and digest(value) == value_live.SCALES
    assert digest(stage / "c8_vllm_overlay.py") == value_live.OVERLAY
    kd = json.loads(key.read_bytes())
    vd = json.loads(value.read_bytes())
    assert kd["capture"] == vd["capture"] == key_live.DEVELOPMENT
    assert kd["request"] == vd["request"] == key_live.REQUEST
    assert kd["checkpoint"] == vd["checkpoint"]
    assert cfg["depth_policy"] == mixed_depth.plan() and cfg["no_expand"]
    assert not cfg["capture"] and not args.teacher
    for target, path in (("key_scale.json", key), ("dev_scale.json", value)):
        shutil.copyfile(path, stage / target)
    bench = stage / "bench_c8_vllm_32k.py"
    probe = stage / "live_probe.py"
    if args.natural:
        assert not args.rounds and cfg["task_count"] in (3, 64) and cfg["benchmark"]
        m.replace_once(probe, 'MODE = "frozen"', 'FORWARD = False\nMODE = "frozen"')
        m.replace_once(probe, "    return output, base", propagate.PROBE)
    else:
        assert args.rounds == 16 and not cfg.get("tasks")
        # Preserve all frozen graph, output trajectory, gate and binary checks.
        m.replace_once(
            bench,
            '    def call(mode, label, audit=False):\n        enable(engine,"flagos_select_pv",mode)',
            '    def call(arm, label, audit=False):\n        mode,table = choose(arm)\n'
            '        label = "pv-" + mode + "-" + label',
        )
        m.replace_once(bench, 'report["full_tail_reference"][mode]', 'report["full_tail_reference"][arm]')
        m.replace_once(bench, 'return metrics(row) | {"pv_workers":proofs,',
                       'return metrics(row) | {"table":table,"pv_workers":proofs,')
        m.replace_once(bench, '            order = modes if i % 2 == 0 else modes[::-1]',
                       '            order = orders[i % 4]')
        m.replace_once(bench, '    report["completed"] = True',
                       '    use_table("stock_c8")\n    report["completed"] = True')
    for p in (probe, bench):
        compile(p.read_text(), str(p), "exec")
    cfg["joint_diagnostic"] = {
        "source": digest(Path(__file__)),
        "template": digest(Path(both_live.__file__)),
        "input_hash": kd["request"],
        "scales": [key_live.SCALES, value_live.SCALES],
        "runner": digest(bench),
        "probe": digest(probe),
        "orders": list(map(list, ORDERS)),
    }
    m.save(stage / "pv_config.json", cfg)


def main():
    key, value = [Path(sys.argv.pop(1)).resolve(strict=True) for _ in range(2)]
    assert sys.argv[1] == "primary"
    live.METHODS += both_live.METHOD + TOGGLE
    live.TASK_PHASE = TASK
    marker = "    if not rounds:"
    assert live.SHADOW.count(marker) == 1
    live.SHADOW = live.SHADOW.replace(marker, SETUP + marker)
    base = mixed_depth.patch_live

    def hook(m, stage, args, cfg, short):
        base(m, stage, args, cfg, short)
        edit(m, stage, args, cfg, key, value)

    mixed_depth.patch_live = hook
    mixed_depth.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
