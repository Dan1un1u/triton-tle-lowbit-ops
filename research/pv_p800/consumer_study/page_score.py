"""Audit equal physical page order, controls and paired task scores."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from common_engine import ARMS,read_plans,stamp,KEY
import same_pages
from fit_clock import save
from region_bank import E,read
from paired_panel import C,NAMES,clustered


def schedule(record):
    assert record["done"] and record["layout_audit"] and not record["forced"]
    assert record["rounds"]==1 and len(record["rows"])==384 and len(record["aa"])==16
    assert len(record["order"])==96
    assert len(record["warmups"])==4 and len(record["timings"])==4
    pages=[r["pages"] for r in record["warmups"]]
    assert len(set(pages))==4 and all(len(k)==64 and int(k,16)>0 for k in pages)
    for i,group in enumerate(record["order"]):
        expect=list(same_pages.steps(i))
        assert list(map(tuple,group))==expect
        for slot in range(4):
            idx=i*4+slot
            rows=record["rows"][idx]+(record["aa"][idx] if idx<16 else [])
            assert [r["name"] for r in rows]==[arm for j,arm in expect if j==slot]
            assert all(r["index"]==idx and r["pages"]==pages[slot] for r in rows)
            assert len({r["input"] for r in rows})==1
    assert Counter(v[0]["name"] for v in record["rows"])=={"current":192,"off":192}


def check(packet,board):
    build=packet["build"]
    plan=C/"common_plans.json"
    assert packet["mode"]=="FULL_DECODE_ONLY" and packet["arm"]=="portable"
    assert build["board"]==board["board"] and build["k640"]==board["k640"]==KEY
    assert build["panel"]==384 and build["short"]==board["early_sha"]
    assert build["sampler"]==board["sampler_sha"] and build["decode"]==board["live_decode"]
    assert build["files"]["consumer_plans.json"]==sha256(plan.read_bytes()).hexdigest()
    body=same_pages.patch((C/"common_engine.py").read_text(encoding="utf8"))
    assert build["files"]["common_engine.py"]==sha256(body.encode()).hexdigest()
    assert build["files"]["same_pages.py"]==sha256((C/"same_pages.py").read_bytes()).hexdigest()
    assert packet["tables"]=={k:stamp(v) for k,v in read_plans(plan).items()}
    schedule(packet)
    assert [q["name"] for q in packet["warmups"]]==list(ARMS)
    for group in (packet["warmups"],*packet["rows"],*packet["aa"]):
        for r in group:
            assert r["ctx"]==32768 and r["route"]=="candidate"
            assert (r["graphs"],r["forced"],r["request_ticks"])==(127,0,131)
            assert r["int8_qk"]==r["bounded"]==192 and r["policy"]==29 and r["input_moves"]==[0,96,192]
            assert r["projection"]==dict(qkv=192,o=192,qscale=192)
            assert r["early"]==r["direct_sample"]=={"8192":48,"16384":48}
            assert r["calls"]=={"24576":96,"32768":96}
            assert r["binaries"]==dict.fromkeys(r["calls"],KEY)
            assert r["history"]==dict.fromkeys(r["calls"],"p800_history_640_depth3")
            assert r["control"]==dict(table=packet["tables"][r["name"]],calls=96)
            assert len(r["output_hash"])==64 and len(r["repairs"])==4


def score(packet,board):
    check(packet,board)
    q=read(E/"prefix_qa.json")
    expected={r[4]:(j,r[1],r[2]) for j,r in enumerate(q["meta"]) if r[3]==32768}
    assert len(expected)==384 and set(expected)=={r[0]["input"] for r in packet["rows"]}
    cohort={}
    pairs=[]
    same=[]
    for j,group in enumerate(packet["rows"]):
        ix,part,key=expected[group[0]["input"]]
        assert key not in cohort and all(v["domain"]==part for v in group)
        assert all(type(v["score"]["correct"]) is bool for v in group)
        off,on=sorted(group,key=lambda v:v["name"]=="current")
        assert (off["name"],on["name"])==("off","current")
        w=int(q["measure"]["w8a8"]["samples"][ix][0])
        x,y=(int(z["score"]["correct"]) for z in (on,off))
        cohort[key]=(part,x,y,w)
        pairs.append([on["output_hash"]==off["output_hash"],x>y,x<y,on["repairs"]==off["repairs"]])
        if j<16:
            for a,b in zip(group,reversed(packet["aa"][j])):
                assert a["name"]==b["name"] and a["pages"]==b["pages"] and a["input"]==b["input"]
                same.append([a["output_hash"]==b["output_hash"],a["score"]==b["score"],a["repairs"]==b["repairs"]])
    results={}
    for col,k in enumerate(("current","off","w8a8"),1):
        part=[]
        for dom in NAMES:
            vals=[t[col] for t in cohort.values() if t[0]==dom]
            part.append([sum(vals),len(vals)])
        assert [n for v,n in part]==[192,96,96]
        results[k]=dict(by_task=part,hits=sum(v for v,n in part),macro=float(np.mean([v/n for v,n in part])))
    return dict(n=384,repeat=32,aa=np.sum(same,axis=0).tolist(),ab=np.sum(pairs,axis=0).tolist(),
                scores=results,intervals=clustered(cohort,read(E/"prefix_ci.json")["groups"]["bundles"]))


def interactions(raw,earlier):
    """Trace propagation separately from the kernel's same-input error."""
    summary={}
    for name in ("off","current"):
        first,again=({r["input"]:r for row in cohort for r in row if r["name"]==name}
                      for cohort in (earlier,raw))
        assert len(first)==384 and set(first)==set(again)
        repaired=np.array([again[q]["repairs"] for q in first])
        summary[name]=dict(repairs=repaired.mean(0).tolist(),
                           same_repair=sum(first[q]["repairs"]==again[q]["repairs"] for q in first),
                           same_ids=sum(first[q]["output_hash"]==again[q]["output_hash"] for q in first),
                           changed=sum(first[q]["score"]["correct"]!=again[q]["score"]["correct"] for q in first))
    assert summary["off"]["repairs"][:2]==summary["current"]["repairs"][:2]
    return summary


def page(v):
    rows=["# 同一个物理页顺序下，PV 会改变多少道题的得分","",
          "单卡、同一引擎，仍用 32K 输入、128 输出、8K 分块和 127 次 Decode 图重放。"
          "每四题为一组，先各跑一次，再按同样的题序切换 PV。因此相同题目的两种配置相隔四次请求。"
          "每个位置先用哪种配置轮换，各有 192 题从混合 PV 开始或从浮点 PV 开始。","",
          "不干预分配器。每条请求实际读回四块结束及第一次 Decode 时的页号，验证 64、128、192、256、257 个页号逐段为同一序列的前缀。"
          "384 个配对的最终页序摘要逐一相符。读取页表会引入同步，本节只比较输出，时间取[无页表读回的轮换测试](PAIRED.md)。","",
          "| 配置 | Hotpot | SQuAD | 检索 | 共命中 | 三项等权 |",
          "|---|---:|---:|---:|---:|---:|"]
    s=v["scores"]
    for k,label in (("w8a8","原生 W8A8，同题存档"),("off","全浮点 PV"),("current","现行混合 PV")):
        x=s[k]
        rows.append("| "+label+" | "+" | ".join(f"{j}/{n}" for j,n in x["by_task"])+f" | {x['hits']}/384 | {x['macro']:.2%} |")
    eq,gain,loss,stable=v["ab"]
    aa,grade,rep=v["aa"]
    rows+=["",f"打开 P127 后，128 个 token 的输出摘要一致 {eq}/384，回退计数一致 {stable}/384。"
           f"正确性由错转对 {gain} 题，由对转错 {loss} 题。","",
           f"前 16 题另重复两种配置各一次。32 对同输入、同配置、同页序的控制中，"
           f"完整输出摘要一致 {aa}/32，评分记录一致 {grade}/32，回退计数一致 {rep}/32。这些重复没有计作新题。",""]
    for k,label,a,b in (("pv","混合 PV 相对浮点 PV","current","off"),
                        ("model","混合 PV 相对原生 W8A8","current","w8a8"),
                        ("fp","浮点 PV 相对原生 W8A8","off","w8a8")):
        gap=s[a]["macro"]-s[b]["macro"]
        lo,hi=v["intervals"][k]
        rows.append(f"- {label}，等权得分差 {gap*100:+.2f} 个百分点，95% 区间 [{lo*100:+.2f}, {hi*100:+.2f}]。")
    i=v.get("trace")
    if i:
        rows+=["","## 完整推理和离线输入回放的区别","",
               "表中前四个数字是本次每个分块平均有多少层触发过修复。后三列是同一配置与相同题目的无插桩配对计时对照。","",
               "| PV | 8K | 16K | 24K | 32K | 四块修复层数相同 | 输出摘要相同 | 命中状态变化 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k,t in (("off","浮点"),("current","混合")):
            r=i[k]
            rows.append(f"| {t} | "+" | ".join(f"{cnt:.3f}" for cnt in r["repairs"])+
                        f" | {r['same_repair']}/384 | {r['same_ids']}/384 | {r['changed']}/384 |")
        rows+=["","切换 PV 后，前层的输出成为下一层的输入，所以哪怕题目和物理页都相同，修复层数也会变。"
               "逐层回放时每层 Q/K/V 已固定，不包含这种传播。这里统计触发过修复的层数，不等于实际修复的行数或数据量。"
               "跨批总命中相同也不代表答对的是同一批题。没有记录未插桩请求的物理页序，不能据此把所有跨批差异都归给页序。"]
    rows+=["","原生 W8A8 比较同一题、不同进程的评分，不要求其采用相同页布局。区间按任务内来源或共享前缀聚类，10,000 次重抽。"
           "仅首个 EOS 前的内容参与计分。题库与之前重复使用，不据此断言两个算法严格等效。","",
           "[独立复核脚本](page_score.py) · [交错排程和页序核对](same_pages.py) · [原始读数](../evidence/consumer_pages.json)"]
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=Path)
    p.add_argument("--base",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    assert __debug__ and bool(args.base)==bool(args.out)
    evidence=E/"consumer_pages.json"
    if args.base:
        from check_streams import control_stream
        _,trial=control_stream(args.base)
        assert args.run and not args.out.exists() and not args.out.is_symlink()
        assert C.parents[2] not in args.out.resolve().parents
    else:
        trial=read(E/"prefix_live_local.json")
    packet=read(args.run) if args.run else read(evidence)["raw"]
    result=score(packet,trial["formal"])
    if not args.out:
        earlier=read(E/"consumer_engine.json")["raw"]["natural"]["rows"]+read(E/"consumer_pair384.json")["extra"]["rows"]
        result["trace"]=interactions(packet["rows"],earlier)
    report=page(result)
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            f.write("\n".join(v for v in report.splitlines() if not v.startswith("[")))
    elif args.run:
        save(evidence,dict(raw=packet,summary=result))
        (C/"PAGES.md").write_bytes(report.encode())
    else:
        assert read(evidence)==dict(raw=packet,summary=result)
        assert report==(C/"PAGES.md").read_text(encoding="utf8")
    print(report)
