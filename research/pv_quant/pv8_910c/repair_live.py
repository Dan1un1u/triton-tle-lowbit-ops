"""2 x 2 timing for C8 vs mixed PV, with and without repartitioned repair.

On one request at a time use a balanced four-way order. Never change the
32K prompt, 128-token native greedy path, guard threshold, or C8 binaries.
Check full outputs and guard flags on identical activations outside timing.
"""

import argparse
import ast
import shutil
import sys
from pathlib import Path

import live
from mixed_depth import patch_live
from run import HERE, digest

ARMS = ("c8", "mixed", "c8_narrow", "mixed_narrow")
ORDERS = [[ARMS[(i + j) % 4] for j in (0, 1, 3, 2)] for i in range(4)]

HELPERS = """
from guard_workers import distribute
REPAIR_MODE = 'normal'
REPAIRS = []

def repair_call(shared, mode, buf, observe, base_call, ctx):
    span = CFG["repair"]["span"]
    if REPAIR_MODE == 'normal':
        return base_call(mode, buf, observe)
    if REPAIR_MODE == 'verify':
        assert MODE == "shadow" and observe
        status = base_call(mode, buf, True)
        before = shared.reject_flags
        mask = before.cpu()
        lhs = buf.cpu().view(torch.int16)
        other = torch.empty_like(buf)
        hits = []
        with distribute(shared, span, hits):
            base_call(mode, other, True)
        assert hits == [span]
        assert buf.dtype == other.dtype == torch.bfloat16
        assert lhs.equal(other.cpu().view(torch.int16))
        assert mask.equal(shared.reject_flags.cpu()) and mask.shape == (1024, 2)
        rejected = (~mask.bool().all(1)).nonzero().flatten().tolist()
        shared.reject_flags = before
        REPAIRS.append([ctx, mode, hits[0], rejected])
        return status
    assert REPAIR_MODE == 'narrow' and not observe and MODE != 'shadow'
    hits = []
    with distribute(shared, span, hits):
        status = base_call(mode, buf, False)
    assert hits == [span]
    REPAIRS.append([ctx, mode, hits[0]])
    return status
"""

METHOD = """
    def flagos_select_repair(self, name):
        import live_probe as p
        assert name in ("normal","verify","narrow")
        p.REPAIR_MODE = name
        p.REPAIRS.clear()
        return self.rank

"""

TIMING = """
        if pv_cfg.get("tasks") is not None:
            from paired_tasks import get_benchmark, long_pair
            from e2e_bench_common import token_hash
            prompts = get_benchmark()
            control = pv_cfg["repair"]
            assert len(prompts)==pv_cfg["task_count"] and not rounds
            report["tasks"]=[]
            report["repair_data"]=report.pop("tasks")
            for pos, index in enumerate(control["indices"]):
                ids,meta = long_pair(prompts,index)
                # Untimed shadow on the given prompt also warms every span.
                enable(engine,"flagos_select_pv","shadow")
                enable(engine,"flagos_select_repair","verify")
                label=f"pv-shadow-repair-{index}"
                run(candidate,label)
                pv_ids.pop(label)
                workers=validate("shadow")
                proof=[]
                for worker in workers:
                    assert worker["repair_mode"]=="verify" and len(worker["checks"])==144
                    assert all(x["rejection_exact"] for x in worker["checks"])
                    data=worker["repairs"]
                    assert all(i[2]==control["span"] for i in data)
                    assert {(i[0],i[1]) for i in data} == {
                        (16384,"f16"),(24576,"s8"),(32768,"s8"),
                        (16384,"pv16"),(24576,"pv3"),(32768,"pv3")
                    }
                    proof.append(dict(rank=worker["rank"],match=data,
                                      tensors=len(worker["checks"]),
                                      worst=max(x["l2"] for x in worker["checks"])))
                row=dict(index=index,request=token_hash(ids),checks=proof,samples=[])
                for iteration in range(control["reps"]):
                    order=control["orders"][(pos+iteration)%4]
                    case=dict(order=order)
                    for arm in order:
                        low=arm.startswith("mixed")
                        mode="int8" if low else "frozen"
                        setting="narrow" if arm.endswith("_narrow") else "normal"
                        enable(engine,"flagos_select_pv",mode)
                        enable(engine,"flagos_select_repair",setting)
                        label=f"pv-{mode}-repair-{arm}-{index}-{iteration}"
                        start=get_test_workers("arg_cache")
                        entry=run(candidate,label)
                        workers=validate(mode)
                        end=sorted(get_workers(engine,"flagos_host_decode_status"),key=lambda z:z["rank"])
                        calls=[]
                        for rn,(prev,now) in enumerate(zip(start,end,strict=True)):
                            assert rn==prev["rank"]==now["rank"] and now["active"]==prev["active"]
                            assert now["graph_fallbacks"]==prev["graph_fallbacks"]
                            calls.append(now["graph_calls"]-prev["graph_calls"])
                        assert calls==[127,127]
                        got=pv_ids.pop(label)
                        assert len(got)==128 and entry["output_token_sha256"]==token_hash(list(got))
                        traces=[]
                        for worker in workers:
                            fixes=worker["repairs"]
                            assert worker["repair_mode"]==setting
                            if setting == "normal":
                                assert not fixes
                            else:
                                assert len(fixes)==3 and {x[0] for x in fixes}==set(pv_cfg["contexts"])
                                assert all(x[2]==control["span"] for x in fixes)
                            traces.append([worker["rank"],len(worker["hits"]),fixes])
                        case[arm]=dict(trace=traces,replays=calls,generated=entry["output_token_sha256"],
                          elapsed=[entry[z]*1000 for z in ("prefill_s","decode_s","wall_s")])
                    row["samples"].append(case)
                report["repair_data"].append(row)
                print("REPAIR_TIMING", index, [f"{case[a]['elapsed'][0]:.2f}" for a in order], flush=True)
                write(output,report)
"""


def change(m, stage, args, cfg, options):
    assert args.rounds == 0 and args.natural and cfg["benchmark"] and cfg["no_expand"]
    assert cfg["contexts"] == [16384, 24576, 32768] and not cfg["capture"]
    assert all(2 not in idx for idx in cfg["depth_policy"]["layers"].values())
    probe = stage / "live_probe.py"
    bench = stage / "bench_c8_vllm_32k.py"
    source = "guard_workers.py"
    shutil.copyfile(HERE / source, stage / source)
    m.replace_once(probe, "CHECKS = []", "CHECKS = []\n" + HELPERS)
    m.replace_once(probe, '"checks": list(CHECKS)',
        '"checks": list(CHECKS), "repairs": list(REPAIRS), "repair_mode": REPAIR_MODE')
    m.replace_once(probe, "    def call(mode, buf, observe):",
        """    def call(mode, buf, observe):
        if layer != 2 or REPAIR_MODE == "normal":
            return base_call(mode, buf, observe)
        return repair_call(shared,mode,buf,observe,base_call,context)

    def base_call(mode, buf, observe):""")
    # The layer-2 shadow executes the original binary twice on purpose:
    # once for each repair layout. Timed calls must still launch exactly once.
    m.replace_once(probe, "    assert link.launches == before + 1",
        """    copied = (layer == 2 and REPAIR_MODE == 'verify')
    assert not copied or MODE == 'shadow'
    assert link.launches == before + (2 if copied else 1)""")
    for f in (probe, bench):
        ast.parse(f.read_text())
    total = cfg["task_count"]
    subset = options.indices or list(range(total))
    assert len(set(subset)) == len(subset) and all(0 <= x < total for x in subset)
    assert len(subset) * options.reps <= 80
    cfg["repair"] = {
        "indices": subset, "orders": ORDERS, "reps": options.reps, "span": options.span,
        "driver": digest(Path(__file__)), "source": digest(stage / source),
        "probe": digest(probe), "host": digest(bench), "layer": 2,
    }
    m.save(stage / "pv_config.json", cfg)


def main():
    opts = argparse.ArgumentParser(add_help=False)
    opts.add_argument("--span", type=int, choices=(1, 2, 4, 8, 16), required=True)
    opts.add_argument("--reps", type=int, choices=(1, 4, 8, 12, 16), default=4)
    opts.add_argument("--indices", type=int, nargs="+")
    a, rest = opts.parse_known_args(sys.argv[1:])
    sys.argv[1:] = rest
    if "--longbench" not in rest or "--natural" not in rest:
        raise SystemExit("repair_live.py THREE SIX --mid MID --natural --longbench BLOCK ...")
    short = Path(sys.argv.pop(1)).resolve(strict=True)
    parent = live.patch

    def patched(m, stage, args, cfg):
        parent(m, stage, args, cfg)
        patch_live(m, stage, args, cfg, short)
        change(m, stage, args, cfg, a)

    live.TASK_PHASE = TIMING
    live.METHODS += METHOD
    live.patch = patched
    live.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all assertions")
    main()
