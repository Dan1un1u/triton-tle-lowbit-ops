"""Report stepwise changes in scale granularity on a frozen sample."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from region_bank import E,read
from gain_score import evaluate,load,widest
from grouped_scales import WIDTHS,MODES
from fit_clock import save
from reach import necessary

C=Path(__file__).resolve().parent


def assess():
    a=load(E/"consumer_gain_cost.npz")
    with np.load(E/"consumer_groups.npz",allow_pickle=False) as file:
        data=dict(file)
    assert set(data)=={"count","hist","cost0","cost1"}
    assert np.array_equal(data["count"],a["count"]) and data["hist"].shape==(96,10,len(WIDTHS),5)
    assert (data["hist"].sum(-1)==data["count"].sum(-1)[:,:,None]).all()
    for key in ("cost0","cost1"):
        assert data[key].shape==a[key].shape and np.isfinite(data[key]).all() and (data[key]>=0).all()
    data.update(power=a["power"],modes=MODES)
    known=read(E/"consumer_gain.json")["rows"]
    active=read(E/"consumer_bank.json")["tables"]["current"]
    obs={}
    for key in MODES:
        table=widest(data,key,"lone")
        coupled=widest(data,key,"history")
        obs[key]=dict(current=evaluate(data,key,active),
                      lone=dict(table=table,score=evaluate(data,key,table)),
                      history=dict(table=coupled,score=evaluate(data,key,coupled)))
    src=read(E/"consumer_reach.json")
    for k in ("flat","factor","row"):
        obs[k]={t:known[k][t] for t in ("current","lone","history")}
    for k,v in obs.items():
        wide=v["lone"]["score"]
        assert wide["train"]["worst"]<=.004+1.e-12
        assert v["history"]["score"]["panels"]<=wide["panels"]
        n=wide["panels"]
        v["limit"]=necessary(n,src["slack"]["after"],src["cap_ms"])
        # Difference with sign, not a predicted speedup. A positive value
        # would have to pay for extra work to leave any margin over 1%.
        v["allowance"]=v["limit"]["with_no_excess"]-src["cap_ms"]
    return dict(rows=obs,hist=data["hist"][:,7:].sum((0,1)).tolist(),
                threshold=src["cap_ms"],legs=src["slack"]["after"])


def page(v):
    lines=["# 64 行到逐行，倍率在哪一步分开才有效","",
          "增加 32、16、8 行这三档。同一份 INT8 QK 和浮点 V 暂存，同一顺序的 64 行，不修改矩阵任务和线上表。复用已拟合的参数。分组在物理顺序上连续，不为这次实验重排行。两种实验的最大区别在于是否允许每个历史面板重新计算组尺度。","",
          "- 上游补偿用相同的 192 点信号和离线残差，对组内预测值取均值，减去 64 行内的最小值，取最近整数，平局取偶，限制在 0 至 4 位。每组只算一次偏移，沿全部历史复用。每面板仍然只允许一个矩阵恢复倍率。假定行补偿能免费精确合入指数。",
          "- 分组恢复在每个面板内按各组重新取峰值并定标。每次 64 行矩阵调用就要提供 2、4 或 8 个恢复倍率。当前入口只传一个，这里给的是假设更换接口后的数值对照。","",
          "每组均按同一整数码累加分子和分母。模型中其他回退行保持不变。先固定原有窗口，再按七组原标定约束单独求最多可用面板数。另三组只用于复核。此处是对同一批输入的后续分析，不增加独立数据量。","",
          "| 方法 | 组内行数 | 每面板恢复倍率数 | 现行窗口合并 L2 | 最差层 | 独立 / 共同历史最大面板数 | 重选后最差层 | ≥1% 的层块 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows=[("现行",64,1,"flat")]
    for group,label,end in (("head","上游补偿","factor"),("panel","分组恢复","row")):
        rows+=[(label,w,1 if group=="head" else 64//w,group+str(w)) for w in WIDTHS]
        rows.append((label,1,1 if group=="head" else 64,end))
    for method,w,g,k in rows:
        item=v["rows"][k]
        fixed,wide,shared=item["current"]["hold"],item["lone"]["score"],item["history"]["score"]
        h=wide["hold"]
        lines.append(f"| {method} | {w} | {g} | {fixed['pooled']:.3%} | {fixed['worst']:.3%} | {wide['panels']} / {shared['panels']} | {h['worst']:.3%} | {h['bad']}/{h['n']} |")
    lines+=["","## 相对全浮点 PV 的必要空间","",
            f"仍用七组原保护、预定网格与 1% 的内部时间线 {v['threshold']:.2f} ms。在已测时延不等式中，令每个新增面板的单价为 12 µs，96 个截距合计 {v['legs']:.2f} ms。表中为这个乐观参照减去内部目标。负值表示还需要发生额外的净节省，正值只表示这项判断没有排除，不能证明能够实现。","",
            "| 组内行数 | 上游补偿余量 ms | 分组恢复余量 ms |","|---|---:|---:|"]
    for n in WIDTHS:
        a,b=(v["rows"][t+str(n)]["allowance"] for t in ("head","panel"))
        lines.append(f"| {n} | {a:+.2f} | {b:+.2f} |")
    lines+=["","没有实测改变恢复接口的设备时间，也没有把额外的分块、读写和同步当成免费收益。此处以单一连续窗口为范围，不含分散的逐行掩码。","",
            "[CPU 复算](grouped_scales.py) · [分组汇总](../evidence/consumer_group_report.json) · [时延不等式及其范围](REACH.md) · [真实指数表复算](FOLD.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--build",action="store_true")
    arg=p.parse_args()
    assert __debug__
    v=assess()
    body=page(v)
    path=E/"consumer_group_report.json"
    if arg.build:
        save(path,v)
        (C/"GROUPS.md").write_bytes(body.encode())
    else:
        assert read(path)==v and (C/"GROUPS.md").read_text(encoding="utf-8")==body
    print("\n".join(body.splitlines()[10:20]))
