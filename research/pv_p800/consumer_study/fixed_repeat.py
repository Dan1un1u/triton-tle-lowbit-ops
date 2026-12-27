"""Preserve the first fixed run even though the following natural preheat failed."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import numpy as np
from region_bank import read,E
from fit_clock import save
from engine_stats import summary,C,LABELS


def check_pair(a,b):
    for packet in (a,b):
        assert packet["forced"] and packet["rounds"]==16 and packet["timings"]==[]
    assert a["prompt"]==b["prompt"] and a["tables"]==b["tables"]
    for k in ("k640","short","sampler","board","decode","panel"):
        assert a["build"][k]==b["build"][k]
    one,two=(p["build"]["files"] for p in (a,b))
    assert set(one)==set(two) and one["consumer_plans.json"]==two["consumer_plans.json"]
    # The *only* source patch to the crossover driver was a restored
    # report["warmup"] for the production prefix checks in natural mode.
    current=(C/"common_engine.py").read_bytes()
    assert sha256(current).hexdigest()==two["common_engine.py"]
    tags=(b"# The first stock request checks all 192",b"# Preserve the production auditor",
          b'report["warmup"]=[]',b'report["warmup"].append')
    x=[line for line in current.splitlines(keepends=True) if not line.strip().startswith(tags)]
    assert len(x)+4==len(current.splitlines()) and sha256(b"".join(x)).hexdigest()==one["common_engine.py"]
    # All timed controls, receipts, fixed trajectories and symbols agree.
    for j,k in zip(a["rows"],b["rows"]):
        for r,s in zip(j,k):
            assert {t:v for t,v in r.items() if t not in ("wall_s","prefill_s","decode_s","events_ms")}=={
                      t:v for t,v in s.items() if t not in ("wall_s","prefill_s","decode_s","events_ms")}
    first,second=(summary(p,False) for p in (a,b))
    return [x["comparisons"] for x in (first,second)]


def table(rows):
    lines=["# 两次四组固定轨迹的交叉试验","",
           "每次都独立启动一个模型进程，四个配置共用该进程。每轮轮换次序，共 16 轮。"
           "两次之间修正自然生成预热状态的登记。固定轨迹分支未执行这段代码。原始固定轨迹结果保留，"
           "两次 128 个输出 token 的摘要、区间表、发射、图重放和修复计数一致。","",
           "| 参照 | 配置 | 第一批净省 ms | 第二批净省 ms | 两批均值 ms |",
           "|---|---|---:|---:|---:|"]
    for anchor,cases in rows[0].items():
        for alt in cases:
            x,y=(p[anchor][alt]["net_ms"][2] for p in rows)
            lines.append(f"| {LABELS[anchor]} | {LABELS[alt]} | {x:+.3f} | {y:+.3f} | {np.mean([x,y]):+.3f} |")
    lines+=["","主报告使用第二批，以便和自然生成组使用同一份复跑程序。"
            "这些请求共用同一条固定输入，不能把 32 次重复计时当成 32 道独立问题。"
            "严格择快表只作诊断，未通过全部留出层块的偏差检查。","",
            "[第一批证据](../evidence/consumer_repeat.json) · [第二批及自然生成](ENGINE.md) · [核对程序](fixed_repeat.py)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--first",type=Path)
    args=p.parse_args()
    assert __debug__
    target=E/"consumer_repeat.json"
    a=read(args.first) if args.first else read(target)["first"]
    b=read(E/"consumer_engine.json")["raw"]["fixed"]
    rows=check_pair(a,b)
    raw=dict(first=a,comparisons=rows)
    output=table(rows)
    if args.first:
        save(target,raw)
        (C/"REPEAT.md").write_bytes(output.encode())
    else:
        assert raw==read(target) and output==(C/"REPEAT.md").read_text(encoding="utf8")
    print(output)
