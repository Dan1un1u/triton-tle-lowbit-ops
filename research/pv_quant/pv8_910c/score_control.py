"""Diagnostic, not a replacement for C8 acceptance measurements.

Cross the late QK score handoff (C8/S8 vs F16) with PV (BF16 vs D3).
Always use identical input tokens, QK codes, checkpoint and fixed generation
settings within a batch. The initial default reference pass still runs.
Use only in a disposable D3 adapter built from the archived C8 study.
"""

import sys
from hashlib import sha256
from pathlib import Path

# The short, wide kernel has the same dynamic context ABI and 3-slot layout.
MID = "593720ea30e0bdf4525db1d86dce0c95ba7c08eb9f576ffb060b01dfed92dc48"
TAIL = "708298c3f87e1e0b474f6728c2a16288c381630dda2a0ee9627f383220f4ee80"
C8 = "828a642e8f52487415fe196eacc39ed24cd6bb79b826332adadab46d13f27bef"
WIDE = "efb43bf981c9331a3416bc588b3d02e092245e9adf778327cb57303fa87afa51"
SIG = {"pv16": MID, "pv": TAIL, "s8": C8, "f16": WIDE}

SETTING = """
    def flagos_pv_score_precision(self, wide):
        import live_probe as p
        assert isinstance(wide, bool)
        p.WIDER = wide
        p.ROUTES.clear()
        return self.rank

"""

# Only the two long contexts change. The 16K handoff is always FP16.
RECORD = """    use_half = context == 16384 or WIDER
    base = "f16" if use_half else "s8"
    custom = "pv16" if use_half else "pv"
    if not check and MODE in ("frozen", "int8"):
        which = custom if MODE == "int8" else base
        ROUTES.append((layer, context, which, shared.binary_ids[which]))"""

TASKS = """
        if pv_cfg.get("tasks") is not None:
            from tokenizers import Tokenizer
            from paired_tasks import get_benchmark, long_pair, benchmark_score
            from e2e_bench_common import token_hash
            prompts=get_benchmark()
            control=pv_cfg["score_control"]
            marks=control["binaries"]
            n=control["length"]
            assert pv_cfg["no_expand"] and len(prompts)==pv_cfg["task_count"] and not rounds
            assert n<=len(prompts)
            report["diagnostic_only"]=True
            report["tasks"]=[]
            tok=Tokenizer.from_file("/models/int8/tokenizer.json")
            for index in range(n):
                ids,meta=long_pair(prompts,index)
                order=control["orders"][index%4]
                case=dict(index=index,input_sha=token_hash(ids),id=meta["id"],
                          kind=meta["kind"],order=order)
                for arm in order:
                    wider=arm.startswith("wide")
                    use_low=arm.endswith("p8")
                    mode="int8" if use_low else "frozen"
                    label="pv-"+mode+("-wide-" if wider else "-standard-")+str(index)
                    enable(engine,"flagos_select_pv",mode)
                    enable(engine,"flagos_pv_score_precision",wider)
                    start=get_test_workers("arg_cache")
                    entry=run(candidate,label)
                    workers=sorted(get_workers(engine,"flagos_get_pv"),key=lambda v:v["rank"])
                    assert len(workers)==2
                    end=sorted(get_workers(engine,"flagos_host_decode_status"),key=lambda v:v["rank"])
                    calls=[]
                    routes=[]
                    for rn,(prev,now,worker) in enumerate(zip(start,end,workers,strict=True)):
                        assert rn==prev["rank"]==now["rank"]==worker["rank"]
                        assert now["active"]==prev["active"]
                        assert now["graph_fallbacks"]==prev["graph_fallbacks"]
                        calls.append(now["graph_calls"]-prev["graph_calls"])
                        assert worker["mode"]==mode
                        actual={(l,c):(name,h)for l,c,name,h in worker["routes"]}
                        assert set(actual)==selected and len(worker["routes"])==144
                        checked={}
                        for k in selected:
                            l,c=k
                            f16=(c==16384 or wider)
                            which=("pv16" if f16 else "pv") if use_low else ("f16" if f16 else "s8")
                            assert actual[k]==(which,marks[which])
                            checked[str(c)]=marks[which]
                        if use_low:
                            assert len(worker["hits"])==144
                            assert {(l,c):h for l,c,h in worker["hits"]}=={k:x[1] for k,x in actual.items()}
                        else:
                            assert worker["hits"]==[]
                        routes.append(dict(by_context=checked,count=len(actual)))
                    assert calls==[127,127]
                    got=pv_ids.pop(label)
                    assert len(got)==128 and entry["output_token_sha256"]==token_hash(list(got))
                    sc=benchmark_score(tok,got,meta["answer"])
                    case[arm]=dict(**sc,replays=calls,paths=routes,
                         elapsed_ms=[1000*entry[z] for z in ("prefill_s","decode_s","wall_s")])
                report["tasks"].append(case)
                print("SCORE_CONTROL",index,order, flush=True)
                if index%4==3:
                    write(output,report)
"""

ARMS = ("c8", "wide", "c8_p8", "wide_p8")
ORDERS = [[ARMS[(i + j) % 4] for j in (0, 1, 3, 2)] for i in range(4)]


def patch(m, stage, args, cfg, pilot):
    assert cfg["benchmark"] and cfg["no_expand"] and cfg["natural"] and not cfg["capture"]
    assert not args.rounds and not args.teacher
    assert cfg["baseline"] == C8 and cfg["sha"] == TAIL and cfg["mid_sha"] == MID and m.F16 == WIDE
    assert cfg["layers"] == list(range(48)) and cfg["contexts"] == [16384, 24576, 32768]
    probe = stage / "live_probe.py"
    m.replace_once(probe, 'MODE = "frozen"', 'WIDER = False\nROUTES = []\nMODE = "frozen"')
    m.replace_once(probe,
        '    base = "f16" if context == 16384 else "s8"\n'
        '    custom = "pv16" if context == 16384 else "pv"', RECORD)
    m.replace_once(probe, '"checks": list(CHECKS)', '"checks": list(CHECKS), "routes": list(ROUTES)')
    host = stage / "bench_c8_vllm_32k.py"
    for ctx in (24576, 32768):
        old = (f'"{ctx}": state["shared_ids"]["pv" if label.startswith("pv-int8-") '
               f'and {ctx} in {cfg["contexts"]} and 47 in {cfg["layers"]} else "s8"]')
        new = (f'"{ctx}": state["shared_ids"]["pv16" if label.startswith("pv-int8-wide-") '
               'else "pv" if label.startswith("pv-int8-") '
               'else "f16" if label.startswith("pv-frozen-wide-") else "s8"]')
        m.replace_once(host, old, new)
    compile(host.read_text(), str(host), "exec")
    compile(probe.read_text(), str(probe), "exec")
    cfg["score_control"] = {
        "length": 4 if pilot else cfg["task_count"], "orders": ORDERS, "binaries": SIG,
        "source": sha256(Path(__file__).read_bytes()).hexdigest(), "probe": m.digest(probe),
        "host": m.digest(host),
    }
    m.save(stage / "pv_config.json", cfg)


def main():
    import live

    pilot = "--pilot" in sys.argv
    if pilot:
        sys.argv.remove("--pilot")
    parent = live.patch

    def hook(m, stage, args, cfg):
        parent(m, stage, args, cfg)
        patch(m, stage, args, cfg, pilot)

    live.METHODS += SETTING
    live.TASK_PHASE = TASKS
    live.patch = hook
    live.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
