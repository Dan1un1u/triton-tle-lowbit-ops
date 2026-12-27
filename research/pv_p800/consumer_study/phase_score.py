"""Replay the LUT-gain diagnostics from scalar aggregates, without XPU data."""
from argparse import ArgumentParser
from pathlib import Path
from region_bank import E,read
from fit_clock import save
from phase_check import CHECK,STEPS
import numpy as np

C=Path(__file__).resolve().parent


def summary(records):
    original=read(E/"consumer_fold.json")
    assert len(records)==len(original["raw"])==96
    z=[]
    power=[]
    for i,(r,f) in enumerate(zip(records,original["raw"])):
        assert r["idx"]==f["idx"]==96+i and r["table"]==f["plans"]
        assert tuple(r["entries"])==CHECK
        for k,item in r["entries"].items():
            ref=f["rows"][k]
            assert ref["rows"]==item["rows"] and abs(ref["power"]-item["power"])<1.e-7*ref["power"]
            v=item["stats"]
            assert list(v)==[s[0] for s in STEPS]
            for x in list(v.values()):
                assert len(x)==6 and x[2]<=item["rows"] and x[3]<=item["rows"]
                assert 0.<=x[4]<=x[5] and x[5]==v["log"][5]
            prev=ref["values"]["factor"]
            assert np.allclose(v["log"][:2],[prev[0],prev[2]],rtol=1.e-6,atol=1.e-14)
            assert v["log"][2]==prev[4]
            z.append(item)
            power.append(item["power"])
    power=np.asarray(power)
    def risk(sse):
        a=np.asarray(sse)
        assert np.isfinite(a).all() and (a>=0).all()
        rel=np.sqrt(a/power)
        return dict(err=float(np.sqrt(a.sum()/power.sum())),max=float(rel.max()),
                    over=int((rel>=.01).sum()))
    out={}
    for name,_,_ in STEPS:
        values=np.asarray([item["stats"][name] for item in z])
        assert np.isfinite(values).all() and (values>=0).all()
        out[name]=dict(fp=risk(values[:,0]),mixed=risk(values[:,1]),
                       low=int(values[:,2].sum()),high=int(values[:,3].sum()),
                       lost=float(values[:,4].sum()/values[:,5].sum()))
    assert abs(out["log"]["fp"]["err"]-original["summary"]["modes"]["factor"]["lut_only"]["pooled"])<1.e-7
    probes=[risk([r["probes"][i] for r in z]) for i in range(4)]
    assert probes[3]["max"]<1.e-5
    return dict(rows=sum(r["rows"] for r in z),trials=out,probes=probes)


def doc(result):
    modes=result["trials"]
    base=modes["log"]["fp"]
    rows=["# 上游行补偿的精度损失出自哪里","",
          f"保持同样的 {result['rows']:,} 行、三组留出输入、指数表、物理行序和现行整数区域。"
          "取前次上游 192 点与离线表合成的整数偏移 b。将指数锚点平移 (b−c)δ。实数计算时 c 对一个分组只是公共倍率，归一化后消去。"
          "用 δ=22/32 让平移量对齐指数表的网格。这会稍微改变 b 对应的倍率，因此也会影响整数 P 的舍入。","",
          "| δ | c | 仅改查表 L2 | 混合 PV L2 | 混合最差层 | ≥1% | 归零质量占比 | 小分母行 | 高权重行 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,c,step in STEPS:
        a=modes[name]
        v=a["mixed"]
        delta="22/32" if step==22/32 else "ln 2"
        rows.append(f"| {delta} | {c} | {a['fp']['err']:.4%} | {v['err']:.4%} | {v['max']:.4%} | {v['over']}/288 | {a['lost']:.6%} | {a['low']} | {a['high']} |")
    rows+=["","小分母行按原保护下限计。高权重行是平移后最终未归一化 P 峰值达到 32,768 的行，用于观察高端风险。"
           "归零质量占比是本次变为零的原权重之和除以原权重总和，全样本加权可能掩盖特定行。三者均未模拟实际联合回退。","",
           "## 固定 δ=ln 2、c=0，分开检查不同数值区间","",
           "仅对纯浮点 PV 的权重做局部替换，目标值是原查表结果乘上准确的二次幂。每项都重新计算完整的分母和分子。"
           "小权重指前移或理想缩放后任一权重低于 2⁻¹⁴，使用最终权重的坐标，因果段额外乘过因子，不能直接视为查表硬件的次正规数计数。","",
           "| 替换范围 | 合并相对 L2 | 最差层 | ≥1% |","|---|---:|---:|---:|",
           f"| 不替换 | {base['err']:.5%} | {base['max']:.5%} | {base['over']}/288 |"]
    for tag,r in zip(("仅新归零","全部小权重","其余权重","全部权重"),result["probes"]):
        rows.append(f"| {tag} | {r['err']:.5%} | {r['max']:.5%} | {r['over']}/288 |")
    rows+=["","几个干预范围重叠，误差经过归一化也存在抵消，不能相加。以上均是 CPU 反事实重放。"
           "真实 K640 以 64 行共享边界，表中的逐行平移需要额外能力，不代表有可直接使用的免费实现。","",
           "[原查表试验](FOLD.md) · [重放代码](phase_check.py) · [逐层统计](../evidence/consumer_phase.json)"]
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--runs",type=Path)
    args=p.parse_args()
    assert __debug__
    path=E/"consumer_phase.json"
    records=[read(args.runs/f"phase-{i}.json") for i in range(96,192)] if args.runs else read(path)["raw"]
    report=dict(raw=records,summary=summary(records))
    text=doc(report["summary"])
    if args.runs:
        save(path,report)
        (C/"PHASE.md").write_bytes(text.encode())
    else:
        assert report==read(path) and text==(C/"PHASE.md").read_text(encoding="utf-8")
