"""Regenerate the appendix from anonymous, committed measurements."""
import io
import contextlib
from pathlib import Path
import next_tables as tables
from next_check import check
from qualification import verify_pair,sensitivity

def render(root):
    z=root/"next_evidence"
    primary=z/"s241suite"
    holdout=z/"s241holdoutsuite"
    extra=z/"s296suite"
    for folder in (primary,holdout,extra,z/"s241live",z/"s241"):
        with contextlib.redirect_stdout(io.StringIO()):
            check(folder)
    data=verify_pair(primary,holdout)
    yield "# BW1000 本轮验收附表"
    yield ""
    yield "S241 两组分别在同卡完成五组自然生成，配对区间按任务与分片分层抽样 20,000 次。S296 为另一张卡上的原题补测。三组计时均使用各自同板的官方浮点结果。"
    yield ""
    yield "## 单算子与实机轨迹"
    yield ""
    yield from tables.detail(z/"s241")
    yield ""
    rows=tables.read(z/"s241live"/"checked.json")["tests"]
    yield from tables.table(["误差","粒度","样本","中位","最差","层/总 KV/头","≥1%"],tables.live_rows(rows))
    for i,(title,folder) in enumerate((("S241 原题",primary),("S241 独立题",holdout),("S296 原题补测",extra))):
        yield ""
        yield "## "+title
        yield ""
        target="candidate" if i<2 else "bridge_natural"
        names=dict(tables.LABELS,candidate="S241" if i<2 else "三项融合",bridge_natural="三项融合加 O 直算")
        summary=tables.read(folder/"summary.json")
        yield from tables.describe(summary,names,target)
        if i<2:
            a=sensitivity(data[i])["leave_one_out"]
            yield ""
            yield ("每次剔除一个 64 题分片，整请求加速比范围 %.4f×–%.4f×。与原生 W8A8 得分差范围 %+.2f 至 %+.2f 个百分点。"%(*a["speed"],*a["native_pp"]))
        yield ""
        yield from tables.time_order({k:tables.read(folder/(k+".json")) for k in summary["arms"]},names,target)

if __name__=="__main__":
    here=Path(__file__).resolve().parent
    text="\n".join(s.rstrip() for s in render(here))
    (here/"QUALIFICATION_RESULTS.md").write_bytes((text.rstrip()+"\n").encode())
