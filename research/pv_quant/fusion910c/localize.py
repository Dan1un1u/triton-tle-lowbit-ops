"""Track identical 32K requests through layers, then replay one isolated Down op."""

from pathlib import Path
import shutil

from workload import LOADER, stage_prompts

HERE = Path(__file__).resolve().parent
WORKER = """
    def flagos_checkpoints(self,start):
        import stability_probe
        return dict(rank=self.rank,checks=stability_probe.arm(start))
"""

BLOCK = """
    def sample(tag,mode):
        start=engine.collective_rpc("flagos_checkpoints",timeout=90,args=(True,))
        assert all(not s["checks"] for s in start)
        row=call(mode, f"pv-{mode}-repeat-{tag}", free=True)
        assert not row["fixed_decode_workers"] and row["decode_graph_replays"]==127
        stop=sorted(engine.collective_rpc("flagos_checkpoints",timeout=90,args=(False,)),key=lambda v:v["rank"])
        assert [e["rank"] for e in stop]==[0,1]
        return dict(workers=stop, row=row, mode=mode)
    report["probe"]=[]
    assert prompts[0][0]=="records"
    ds,h,ids=prompts[0]
    assert token_hash(ids)==h
    for i,mode in enumerate(("guard","frozen","frozen","guard","guard","frozen")):
        report["probe"].append(sample(str(i),mode))
        print("LAYER_CHECK",i,mode,flush=True)
        write(output,report)
"""


def install(m, stage, bench, study, cfg):
    shutil.copyfile(HERE / "stability_probe.py", stage / "stability_probe.py")
    cfg["localize"] = m.digest(stage / "stability_probe.py")
    overlay = stage / "c8_vllm_overlay.py"
    assert (
        m.digest(overlay)
        == "79399178fdeb712e2ecb16a73fd31624539029baff5335b8056df3b8e1d204d0"
    )
    tag = '                    index = int(layer.layer_name.split(".")[2])'
    m.replace_once(
        overlay,
        tag,
        tag
        + """
                    import stability_probe
                    stability_probe.cache(index,state,output)""",
    )
    down = stage / "tle_moe_runtime.py"
    assert (
        m.digest(down)
        == "2a8c43a2b6e94a402df596ad40568b667d77a7d5752bb0e79fd58d808dc31e33"
    )
    tag = "        output = accumulator.bfloat16()"
    m.replace_once(
        down,
        tag,
        tag
        + """
        import stability_probe
        stability_probe.down(call.ordinal,self.tle_kernels,launch,variant,x,packed,folded,
                             channels,plan,ids,accumulator,output,counts,probs,assignments)""",
    )
    key = "    def flagos_qk_heads_verify(self):"
    m.replace_once(bench, key, WORKER + key)
    spec = stage_prompts(stage, study.assets, "forward")
    t = bench.read_text()
    start = t.index(
        '    for target, count in (("warmups", warmups), ("samples", rounds)):'
    )
    end = t.index('    report["kv_after"]', start)
    m.replace_once(
        bench, t[start:end], LOADER.replace("WORKLOAD_SPEC", repr(spec)) + BLOCK
    )
    for p in (overlay, down, bench):
        compile(p.read_text(), str(p), "exec")
