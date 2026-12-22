"""Pin an opt-in arithmetic variant in *all* C8 prefill arms; leave Decode unchanged."""

import json
from pathlib import Path
import shutil

from gate_evidence import STOCK, check
from gate_patch import OBJECTS, PINS

HERE = Path(__file__).resolve().parent

INIT = """
        # Retain the original binary and its existing digest check.
        from c8_fixpipe_runtime import NativeKernel
        self.control_vector = self.pipeline.vector
        self.test_vector = NativeKernel("flagos_swiglu_band_KIND", Path(__file__).with_name("KIND.o"), "aiv", 48)
        assert sha256(self.test_vector.binary).hexdigest() == "SHA"
        self.pipeline.vector = self.test_vector
        self.test_calls = 0
        self.test_begin = 0
"""
STATUS = """
        from hashlib import sha256
        op = self.flagos_gate_half
        assert op.pipeline.vector is op.test_vector
        assert op.test_calls == op.candidate_calls
        proof = dict(binary=sha256(op.test_vector.binary).hexdigest(),
                     launch_groups=op.test_calls-op.test_begin,bands=op.pipeline.bands)
"""


def read_evidence(path, kind, m):
    data = json.loads(path.read_bytes())
    assert data["probe"]["sources"] == PINS and data["probe"]["objects"] == OBJECTS
    assert data["probe"]["worker"] == m.digest(HERE / "gate_audit.py")
    stats = check(data["records"])
    assert stats == data["summary"]
    fit = stats[kind]
    assert fit["max_full"] < 0.01 and fit["max_sample"] < 0.01
    assert fit["max_full"] < stats["stock"]["max_full"]
    return data["source"]


def proof(spec):
    assert spec["original"] == STOCK and spec["variant"] in OBJECTS
    assert spec["binary"] == OBJECTS[spec["variant"]]
    return dict(binary=spec["binary"], launch_groups=48, bands=8)


def install(m, stage, bench, opt, cfg):
    kind, root, source = opt.gate_math
    assert kind in OBJECTS
    diagnostic = read_evidence(Path(source), kind, m)
    for name, digest in PINS.items():
        assert m.digest(stage / name) == digest
    target = stage / "gate_half_vllm_overlay.py"
    digest = OBJECTS[kind]
    obj = Path(root) / (kind + ".o")
    assert m.digest(obj) == digest
    shutil.copyfile(obj, stage / obj.name)
    tag = f'        assert sha256(self.pipeline.vector.binary).hexdigest() == "{STOCK}"'
    m.replace_once(target, tag, tag + INIT.replace("KIND", kind).replace("SHA", digest))
    tag = "                    self.candidate_calls += 1"
    m.replace_once(
        target,
        tag,
        tag
        + """
                    assert self.pipeline.vector is self.test_vector
                    self.test_calls += 1""",
    )
    spec = dict(original=STOCK, variant=kind, binary=digest, adapter=m.digest(target))
    cfg["gate_math"] = dict(**spec, pilot=diagnostic)
    tag = "    def flagos_select_pv(self, mode):"
    m.replace_once(
        bench,
        tag,
        tag
        + "\n        self.flagos_gate_half.test_begin = self.flagos_gate_half.test_calls",
    )
    tag = "    def flagos_get_pv(self):"
    m.replace_once(bench, tag, tag + STATUS)
    if opt.reduction:
        ret = "        return dict(details,reduction=route_worker.status(live_probe.MODE))"
        m.replace_once(bench, ret, ret[:-1] + ",arithmetic=proof)")
    else:
        m.replace_once(
            bench,
            "        return live_probe.status(self.rank)",
            "        return dict(live_probe.status(self.rank),arithmetic=proof)",
        )
    tag = "            assert mode == s['mode']"
    m.replace_once(
        bench, tag, tag + "\n            assert s['arithmetic']==" + repr(proof(spec))
    )
    if opt.part:
        tag = "                generated=pv_ids.pop(label)"
        m.replace_once(
            bench,
            tag,
            tag
            + """
                assert mode in ('guard', 'frozen')
                key = 'arithmetic_workers' if mode == 'guard' else 'shadow_arithmetic_workers'
                result[key] = [dict(rank=z["rank"], **z["arithmetic"]) for z in proof]""",
        )
    for p in (target, bench):
        compile(p.read_text(), str(p), "exec")
