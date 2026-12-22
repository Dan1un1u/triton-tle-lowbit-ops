"""Stage only the private arithmetic ablation. Existing preflight assertions stay live."""

from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
PINS = {
    "c8_pipeline_runtime.py": "b0d0823000a7555e1c04fbf37936b43c9541809a60bd85cec8924f9baa94ba47",
    "c8_fixpipe_runtime.py": "91d92b61f7bcc509e2eecea895cfca23de19c785903393a78a7e8156c2cc6234",
    "gate_half_vllm_overlay.py": "6b514da91001dfed74a6e1adda92820fa5f219e14687b3478e9b8495b4ae5910",
}
OBJECTS = {
    "div": "bf2f43337f31ce526968fa35df7c5c131a2a219c03168e73a2ba91fb289cdb6c",
    "newton": "1bc8e06db0c554a6399e59b1a202d4bfa0ae7ba1a7961076bf00c3eb0bca26f3",
    "peak": "8b9c95c1bd0b3d80b2bf16b299a370fb2df54ca66e461a250a4b3bde4978388f",
}
ENTRY = """
    def flagos_arithmetic_probe(self,on):
        import gate_audit
        return dict(rank=self.rank,items=gate_audit.toggle(on))
"""
BODY = """
    init=engine.collective_rpc("flagos_arithmetic_probe",timeout=90,args=(True,))
    assert all(not x["items"] for x in init)
    for i in range(6):
        for a in (("orbit8","guard") if i%2==0 else ("guard","orbit8")):
            call(a,f"pv-{a}-gate-diagnostic-{i}")
    result=engine.collective_rpc("flagos_arithmetic_probe",timeout=90,args=(False,))
    assert {x["rank"] for x in result}=={0,1} and all(len(x["items"])==12 for x in result)
    report["gate_audit"]=sorted(result,key=lambda x:x["rank"])
    write(output,report)
"""


def install(m, stage, bench, study, cfg):
    for name, expected in PINS.items():
        assert m.digest(stage / name) == expected, (name, m.digest(stage / name))
    for key, h in OBJECTS.items():
        src = study.gate_probe / (key + ".o")
        assert m.digest(src) == h
        shutil.copyfile(src, stage / src.name)
    shutil.copyfile(HERE / "gate_audit.py", stage / "gate_audit.py")
    cfg["arithmetic_probe"] = dict(
        objects=OBJECTS, sources=PINS, worker=m.digest(stage / "gate_audit.py")
    )
    target = "                    self.candidate_calls += 1"
    m.replace_once(
        stage / "gate_half_vllm_overlay.py",
        target,
        target
        + """
                    import gate_audit
                    gate_audit.inspect(self.rank,layer,self.pipeline,x,weights_scale,scaled_weight,gain,
                                       token_scale,groups,quant,scale)""",
    )
    marker = "    def flagos_qk_heads_verify(self):"
    m.replace_once(bench, marker, ENTRY + marker)
    raw = bench.read_text()
    start = raw.index(
        '    for target, count in (("warmups", warmups), ("samples", rounds)):'
    )
    end = raw.index('    report["kv_after"]', start)
    # Collect isolated, non-returned controls even when a later stock audit aborts.
    # Keep all original acceptance checks, gate outcomes and assertions.
    m.replace_once(bench, raw[start:end], "")
    marker = (
        '    for mode in modes:\n        call(mode, f"pv-{mode}-audit", audit=True)'
    )
    m.replace_once(bench, marker, BODY + marker)
