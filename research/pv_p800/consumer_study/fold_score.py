"""Score a counterfactual row-wise shift of the actual FP16 exponential table."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from region_bank import E,read
from fit_clock import save
from fold_check import CHECK,LABELS
from gain_score import load,TRAIN,TITLES

C=Path(__file__).resolve().parent


def score(records):
    active=read(C/"region_inputs.json")["active"]
    z=load(E/"consumer_gain_cost.npz")
    assert len(records)==96
    obs=[]
    n=[]
    power=[]
    for idx,r in enumerate(records):
        assert r["idx"]==96+idx and r["plans"]==active[idx] and r["banks"]==32
        assert tuple(r["rows"])==CHECK
        for k,item in r["rows"].items():
            j=len(TRAIN)+CHECK.index(k)
            assert item["rows"]==z["count"][idx,j].sum()
            assert abs(item["power"]-z["power"][idx,j].sum())<=1.e-7*item["power"]
            n.append(item["rows"])
            power.append(item["power"])
            assert item["low"]==.05*2.**-4
            obs.append([item["values"][a] for a in LABELS])
    energy=np.asarray(power)
    v=np.asarray(obs)
    assert v.shape==(288,len(LABELS),8) and np.isfinite(v).all() and (v>=0.).all()
    assert (energy>0.).all() and (v[:,:,4:]<=np.asarray(n)[:,None,None]).all()
    assert not v[:,0,(0,3)].any()
    report=dict(n=sum(n),blocks=len(energy),modes={})
    for i,key in enumerate(LABELS):
        stats={}
        for j,name in enumerate(("lut_only","ideal","folded","difference")):
            cost=v[:,i,j]
            per=np.sqrt(cost/energy)
            stats[name]=dict(pooled=float(np.sqrt(cost.sum()/energy.sum())),max=float(per.max()),
                             bad=int(np.count_nonzero(per>=.01)))
        stats["low"],stats["adjusted_low"],stats["shifted"],stats["low_without_s8"]=map(int,v[:,i,4:].sum(0))
        assert stats["adjusted_low"]<=stats["low"]
        report["modes"][key]=stats
    return report


def doc(r):
    lines=["# 把行补偿挪到指数输入会发生什么","",
        "下面只换权重生成方式，固定当前 P127 选区，用三类留出输入重算。每个 64 行组按原排序取样。"
        f"排除原已保护的行后，共 {r['n']:,} 个有效查询，来自 {r['blocks']} 份层块。","",
        "给第 $i$ 行选一个 0 至 4 的整数 $b_i$。理想形式将整行未归一化权重乘以 $2^{-b_i}$，"
        "再对选中的历史面板按 64 行各取一个共享峰值生成 P127。分子和分母的行因子相消。"
        "前移形式改为将查表锚点加上 $b_i\\ln2$，按实机导出的 FP16 表重新计算浮点区和整数区。"
        "所有编码实验执行 INT8 QK、INT8 PV 和 INT32 累加，PV 的浮点区使用原 V。","",
        "| 行补偿 | 发生移位 | 仅改查表 | 理想行缩放加混合 PV | 前移加混合 PV | 前移最差层 | 原阈值下低分母行 | 随行调整阈值后 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label,tag in zip(TITLES,LABELS):
        x=r["modes"][tag]
        lines.append(f"| {label} | {x['shifted']/r['n']:.2%} | {x['lut_only']['pooled']:.4%} | {x['ideal']['pooled']:.4%} | {x['folded']['pooled']:.4%} | {x['folded']['max']:.4%} | {x['low']} | {x['adjusted_low']} |")
    lines+=["","参考为原查表、同一组物理 KV 的纯浮点 PV。前三个误差列合并平方和计算。低分母计数使用修复前的抽样结果，比较原下限与下限同比缩小后的数量。它没有模拟高峰检查、128 行联合修复和后续层传播。","",
            "当前 K640 的指数查表上下界按 64 行一组配置。逐行独立的上下界是本模拟额外授予的能力。单独改 Q 的乘法尺度无法一般性地实现行平移，例如分数为零时任何乘法都不能改变它。若把补偿放到归一化之后，已经舍为零的整数码也无法恢复。","",
            "[行尺度分解](SCALES.md) · [CPU 回放](fold_check.py) · [逐输入统计](../evidence/consumer_fold.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--from-runs",type=Path)
    args=p.parse_args()
    assert __debug__
    target=E/"consumer_fold.json"
    records=[read(args.from_runs/f"fold-{t}.json") for t in range(96,192)] if args.from_runs else read(target)["raw"]
    result=dict(raw=records,summary=score(records))
    body=doc(result["summary"])
    if args.from_runs:
        save(target,result)
        (C/"FOLD.md").write_bytes(body.encode())
    else:
        assert read(target)==result and (C/"FOLD.md").read_text(encoding="utf8")==body
    print(body)
