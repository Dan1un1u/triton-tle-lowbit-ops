"""Opt-in deterministic store after per-board isolated tests. Does not edit C8."""

from hashlib import sha256
from pathlib import Path
import shutil

from down_evidence import test as summarize
from route_patch import PINS, stage_code

HERE = Path(__file__).resolve().parent

EARLY = """
        import live_probe
        if live_probe.MODE == "guard":
            assert not call.verify and not call.profile and self.tle_arm == "half"
            import route_worker
            return route_worker.active(self,call.ordinal,x,packed,row_scales,channels,counts,
                                       probs,assignments,BM,CLEAR_TILE)
"""

SELECT = """
        import route_worker
        route_worker.reset()
"""

STATUS = """
        import route_worker
        details=live_probe.status(self.rank)
        return dict(details,reduction=route_worker.status(live_probe.MODE))
"""


def install(m, stage, bench, study, cfg):
    kind, directory, pilot = study.reduction
    assert kind in PINS
    diag = Path(pilot)
    results = summarize(diag, study.board)
    assert results["binaries"][kind] == PINS[kind]
    assert results["source"] == sha256(diag.read_bytes()).hexdigest()
    sources = stage_code(m, stage, Path(directory), study)
    assert results["config"]["fp16"] and cfg["fusion_policy"]["fp16_scores"]
    assert (
        sources["source"]
        == "109aca6576d1f85ba7301fd2927b32f4a3b6120996cc9ce90dd7d8398b6ef605"
    )
    assert all(results["implementation"][k] == v for k, v in sources.items())
    source = HERE / "route_worker.py"
    shutil.copyfile(source, stage / source.name)
    cfg["reduction"] = dict(
        **sources,
        worker=m.digest(source),
        kind=kind,
        pilot=results["source"],
        audit=study.reduction_check,
    )
    down = stage / "tle_moe_runtime.py"
    tag = "        packed = self.pack_weight(w)"
    m.replace_once(down, tag, tag + EARLY)
    m.replace_once(
        bench,
        "        live_probe.select(mode)",
        "        live_probe.select(mode)" + SELECT,
    )
    m.replace_once(bench, "        return live_probe.status(self.rank)", STATUS)
    # mid_request.one_request verifies actual launched digest against this
    # expected pin, and the per-layer proof independently checks all 48 calls.
    tag = "physical_sha=active_attention,down_sha=active_down)"
    m.replace_once(
        bench,
        tag,
        "physical_sha=active_attention,down_sha=("
        + repr(PINS[kind])
        + " if label.startswith('pv-guard-') else active_down))",
    )
    tag = '    report["prefill_down_binary"] = active_down'
    m.replace_once(
        bench, tag, tag + '\n    report["prefill_down_for_guard"] = ' + repr(PINS[kind])
    )
    tag = "            assert mode == s['mode']"
    m.replace_once(
        bench,
        tag,
        tag
        + """
            down_info=s['reduction']
            assert down_info['layers']==(list(range(48)) if mode=='guard' else [])
            assert down_info['kind']==(pv_cfg['reduction']['kind'] if mode=='guard' else None)
            assert down_info['binary']==(report['prefill_down_for_guard'] if mode=='guard' else None)
            assert len(down_info['checks'])==(48 if mode=='guard' and pv_cfg['reduction']['audit'] else 0)""",
    )
    if study.part:
        label = "                generated=pv_ids.pop(label)"
        m.replace_once(
            bench,
            label,
            label
            + """
                assert worker_mode == 'guard'
                result['reduction_workers'] = [dict(rank=z["rank"], **z["reduction"]) for z in proof]""",
        )
    for p in (down, bench):
        compile(p.read_text(), str(p), "exec")
