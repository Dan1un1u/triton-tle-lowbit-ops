"""Install an experimental routing epilogue only in private, pinned C8 copies."""

from pathlib import Path
import shutil

from workload import LOADER, stage_prompts

HERE = Path(__file__).resolve().parent
PINS = {
    "tree": "cd53db964caf332b538dc5a3cf85b941bd127877264d70b564da9a35bc68a563",
    "pair": "d196d4653495eabf03f515fe98fac231361612ce5075d84d70f4a511d79296c8",
    "scaled": "9f4e26d36d2c52c3335fe61cd3b07537f23a143ca850ab3504065930563b3f60",
}
ENTRY = """
    def flagos_down_alternatives(self,on):
        import route_probe
        return dict(rank=self.rank,details=route_probe.start(on))
"""
TIMING = """
    assert prompts[0][0]=="records"
    ds,h,ids=prompts[0]
    assert token_hash(ids)==h
    start=engine.collective_rpc("flagos_down_alternatives",timeout=90,args=(True,))
    assert all(s["details"]==[] for s in start)
    row=call("guard","pv-guard-check",free=True)
    stop=engine.collective_rpc("flagos_down_alternatives",timeout=90,args=(False,))
    report["down_measure"]=sorted(stop,key=lambda v:v["rank"])
    report["sample_request"]=row
    write(output,report)
"""


def stage_code(m, stage, root):
    assert (
        m.digest(stage / "tle_moe_runtime.py")
        == "2a8c43a2b6e94a402df596ad40568b667d77a7d5752bb0e79fd58d808dc31e33"
    )
    assert (
        m.digest(stage / "dma_runtime.py")
        == "cf0b1fc92a62d5fab3f9632b47fe5d151be5fff414cd3f453e4f0cebcc877a01"
    )
    assert m.digest(root / "route_store.cce") == m.digest(HERE / "route_store.cce")
    for k, sha in PINS.items():
        src = root / (k + ".o")
        assert m.digest(src) == sha
        shutil.copyfile(src, stage / ("route-" + k + ".o"))
    (stage / "route_pins.py").write_text("BINARIES=" + repr(PINS) + "\n")
    shutil.copyfile(HERE / "ordered_down.py", stage / "ordered_down.py")
    shutil.copyfile(HERE / "route_math.py", stage / "route_math.py")
    return dict(
        binaries=PINS,
        source=m.digest(root / "route_store.cce"),
        runtime=m.digest(stage / "ordered_down.py"),
        arithmetic=m.digest(stage / "route_math.py"),
    )


def probe(m, stage, bench, study, cfg):
    cfg["ordered_probe"] = stage_code(m, stage, study.route_test)
    src = "route_range.py" if study.route_range else "route_probe.py"
    shutil.copyfile(HERE / src, stage / "route_probe.py")
    cfg["ordered_probe"]["range_only"] = study.route_range
    cfg["ordered_probe"]["experiment"] = m.digest(stage / "route_probe.py")
    m.replace_once(
        stage / "tle_moe_runtime.py",
        "        output = accumulator.bfloat16()",
        """        output = accumulator.bfloat16()
        import route_probe
        route_probe.test(self,call.ordinal,x,packed,folded,channels,plan,ids,assignments,accumulator,
                         output,counts,probs,row_scales,BM,CLEAR_TILE)""",
    )
    key = "    def flagos_qk_heads_verify(self):"
    m.replace_once(bench, key, ENTRY + key)
    spec = stage_prompts(stage, study.assets, "forward")
    t = bench.read_text()
    start = t.index(
        '    for target, count in (("warmups", warmups), ("samples", rounds)):'
    )
    end = t.index('    report["kv_after"]', start)
    m.replace_once(
        bench, t[start:end], LOADER.replace("WORKLOAD_SPEC", repr(spec)) + TIMING
    )
