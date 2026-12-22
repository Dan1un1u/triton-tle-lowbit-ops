"""Use the 16K score ABI across all three long chunks, never convert QK to float.

Both Q and K remain INT8, accumulated in INT32. Only the Fixpipe output is
different. Keep legacy C8 and its ordinary S8 score trajectory intact for A/B.
"""
from pathlib import Path


def verify(m,study,cfg,checked):
    plan=cfg["fusion_policy"]
    assert study.mid_variant and not study.variant
    item=plan["series"]["16384"]
    assert item["binary"]=="mix16" and item["recipe"]=="r7+den+center+native+prefix"
    parent=study.tail.resolve().parent
    assert len(study.fp16_scores)==2
    for ctx,folder in zip((24576,32768),study.fp16_scores):
        panel=folder.resolve(strict=True)
        assert parent==panel.parent
        path=Path("c8-paged-int8-pv-replay-v11")/"report.json"
        record=m.read(panel/path)
        base=(parent/record["config"]["fusion_anchor"]).resolve(strict=True)
        assert base.parent==parent
        if ctx==32768:
            assert base==study.tail.resolve(strict=True)
        origin=m.read(base/path)
        assert origin["completed"] and origin["config"]["board"]==study.board
        assert origin["config"]["standalone_context"]==ctx
        assert record["sha256"]["f16"]==m.read(study.mid/path)["sha256"]["f16"]
        obj,other=checked(m,panel,"wide+"+item["recipe"],base,study.board,ctx,fp16=True)
        assert other["sha"]==item["sha"]==m.digest(obj)
        # source recipe stays that of the single byte-identical binary.
        plan["series"][str(ctx)]=dict(item,full_probe=other)
    plan["fp16_scores"]=True


def patch(m,probe,bench):
    # A reference on the correct score format is needed to isolate PV error.
    # The extra reference and copy only exist on an untimed shadow request.
    m.replace_once(probe,'''        call(base, output, True)
        flags = shared.reject_flags.cpu().bool()''','''        call(base, output, True)
        legacy_output = output
        if context>16384:
            assert base=="s8" and custom.endswith("16")
            output=torch.empty_like(legacy_output)
            call("f16",output,True)
        flags = shared.reject_flags.cpu().bool()''')
    m.replace_once(probe,'    CHECKS.append(row)','''    row["reference_abi"]="f16"
    if context>16384:
        expected=legacy_output.float()
        def norm_difference(other):
            return float((other.float()-expected).norm()/expected.norm().clamp_min(1e-12))
        row["score_vs_legacy"]=norm_difference(output)
        row["all_vs_legacy"]=norm_difference(buf)
    assert not CANDIDATE_STATES
    output=legacy_output
    CHECKS.append(row)''')
    # The last layer is one of the eight full floating PV layers.
    for ctx in (24576,32768):
        start=f'"{ctx}": state["shared_ids"]["control" if label.startswith('
        new=f'"{ctx}": state["shared_ids"]["control16" if label.startswith("pv-guard-") else "control" if label.startswith('
        m.replace_once(bench,start,new)
