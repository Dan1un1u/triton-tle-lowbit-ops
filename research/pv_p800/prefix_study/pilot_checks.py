"""Compare the 48-question screen with a larger matched question panel."""
from statistics import fmean,median
from collections import Counter
from pathlib import Path
import json
from length_driver import CONTEXTS
from score_panel import calculate,DOMAINS,summary
from length_tables import LABELS,read


def metrics(sample,final=None):
    m=sample["meta"]
    chosen="prefix-live-wide"
    base="w8a8"
    assert set(sample["measure"])=={base,chosen}
    assert len(m)==4*48 and len({k[2] for k in m})==48
    assert sample["results"]==calculate(m,sample["measure"])
    match={}
    for i,row in enumerate(m):
        assert row[3] in CONTEXTS and row[4] not in match
        match[row[4]]=i
        assert (row[2]==row[4])==(row[3]==32768)
    for n in CONTEXTS:
        assert Counter(v[1] for v in m if v[3]==n)==dict(zip(DOMAINS,(24,12,12)))
    result={}
    for kind,arm in sample["measure"].items():
        req=sum(r[6] for r in arm["samples"])
        assert req>0 and len(arm["samples"])==192
        assert arm["elapsed_s"]>=req and arm["preheat_s"]>0
        result[kind]=dict(preheat=arm["preheat_s"],elapsed=arm["elapsed_s"],requests=req,
                          other=arm["elapsed_s"]-req)
    data=dict(cost=result)
    if final is not None:
        # A shorter panel has a different rotation through the four lengths.
        # Compare by input digest instead of row number, never by score.
        r=final["meta"]
        index={x[4]:i for i,x in enumerate(r)}
        assert len(index)==len(r)==4*384
        ix=[index[v[4]] for v in m]
        assert all(tuple(r[i][1:])==tuple(v[1:]) for i,v in zip(ix,m))
        later=next((key for key in ("prefix-live-local","prefix-live-io") if key in final["measure"]),chosen)
        data["candidate"]=later
        rows={}
        for k,name in ((base,base),(chosen,later)):
            first=sample["measure"][k]["samples"]
            second=[final["measure"][name]["samples"][i] for i in ix]
            current=summary(m,second)
            rows[k]={}
            for n in CONTEXTS:
                pos=[i for i,x in enumerate(m) if x[3]==n]
                orig=sample["results"][k][str(n)]
                all_tasks=final["results"][name][str(n)]
                paired=current[str(n)]
                rows[k][n]=dict(reused=paired["macro"],screen=orig["macro"],all=all_tasks["macro"],
                    flips=sum(first[i][0]!=second[i][0] for i in pos),
                    different=sum(first[i][3]!=second[i][3] for i in pos))
        data["rows"]=rows
    return data


def first_request(doc):
    # Run all arms on the same first source. Do not trim by runtime or by loss.
    n=len(doc["meta"])//4
    candidate=[a for a in doc["measure"] if a not in ("bf16","w8a8")]
    assert len(candidate)==1 and n in (48,384)
    assert {v[0] for v in doc["meta"][:4]}=={0}
    assert {v[3] for v in doc["meta"][:4]}==set(CONTEXTS)
    table=[]
    for ctx in CONTEXTS:
        ids=[i for i,x in enumerate(doc["meta"]) if x[3]==ctx]
        assert len(ids)==n and ids[0]<4
        ref=doc["measure"]["w8a8"]["samples"]
        for arm in ("w8a8",*candidate):
            trial=doc["measure"][arm]["samples"]
            pre=[trial[j][4] for j in ids]
            wall=[trial[j][6] for j in ids]
            other=[ref[j][6] for j in ids]
            full=fmean(other)/fmean(wall)
            rest=fmean(other[1:])/fmean(wall[1:])
            wins=sum(a<b for a,b in zip(wall,other))
            shown="—" if arm=="w8a8" else f"{full:.3f} / {rest:.3f}"
            counts="—" if arm=="w8a8" else f"{wins}/{n}"
            table.append(f'| {n} | {ctx//1024}K | {LABELS[arm]} | {pre[0]:.4f} | {median(pre[1:]):.4f} | {1000*(fmean(wall)-fmean(wall[1:])):+.2f} | {shown} | {counts} |')
    return table


def report(sample,final=None):
    data=metrics(sample,final)
    rows=["# P800 日常筛查的实际成本","",
          "每条输入独立生成 128 个 token，每个长度 48 题，其中 Hotpot 24、SQuAD 12、检索 12。同一组 48 题测试四个上下文，共 192 条请求。","",
          "| 方案 | 请求累计 | 分词、构造、评分和保存 | 批次合计 | 引擎就绪后预热 |",
          "|---|---:|---:|---:|---:|"]
    for k,v in data["cost"].items():
        rows.append(f'| {LABELS[k]} | {v["requests"]/60:.2f} 分钟 | {v["other"]:.1f} s | {v["elapsed"]/60:.2f} 分钟 | {v["preheat"]:.1f} s |')
    total=sum(v["preheat"]+v["elapsed"] for v in data["cost"].values())
    rows+=["",f"两组依次运行合计 {total/60:.2f} 分钟，包含预热。镜像启动、权重加载和图捕获还需要额外时间。表中秒数是整批实测减去逐请求时间后的余额，不能继续区分各项。","",
           "这是用原生 W8A8 和两页 QK 加宽版做的早期检查。[逐题记录](../evidence/prefix_pilot.json)"]
    if final is not None:
        changed=data["candidate"]!="prefix-live-wide"
        rows+=["","## 同一批问题在大批次中的表现","",
               "以输入摘要逐条匹配。三个百分比均为三任务等权命中率。明细中输出变化涵盖全部 128 个 token，命中变化按原评分规则计算。",
               "自研的小批次与大批次用不同的代码版本，切换版本、物理页面和题序均可能影响输出。不能把差异单独归因给新内核。" if changed else
               "小批次和大批次的请求顺序及物理页可能不同。","",
               "| 输入 | 方案 | 初次 48 题 | 384 题中对应的 48 题 | 384 题全量 | 48 题输出变动 | 48 题命中变动 |",
               "|---|---|---:|---:|---:|---:|---:|"]
        for n in CONTEXTS:
            for k,record in data["rows"].items():
                label="原生 W8A8" if k=="w8a8" else "自研"
                v=record[n]
                rows.append(f'| {n//1024}K | {label} | {v["screen"]:.2%} | {v["reused"]:.2%} | {v["all"]:.2%} | {v["different"]} | {v["flips"]} |')
        rows+=["","[完整结果](RESULTS.md) · [分层抽样的精度代价](BUDGET.md)"]
    rows+=["","## 预热后第一题影响多大","",
           "主结果保留全部请求。此表另外固定移去题序第一题的四个版本，同时移去各对照中的相同请求，检查均值是否由第一题主导。没有按快慢选择待移去的请求。第一题的内容、缓存、运行时首次遇到某些分支等因素可能同时影响耗时，无法仅凭耗时确定原因。","",
           "| 题数 | 输入 | 配置 | 第一题 P (s) | 其余 P 中位 (s) | 首题对全请求均值的影响 (ms) | 对原生整请求倍率，全部 / 其余 | 全部逐题更快 |",
           "|---:|---|---|---:|---:|---:|---:|---:|",*first_request(sample)]
    if final is not None:
        rows+=first_request(final)
    rows+=["","P 表示 Prefill。首题对均值的影响为全样本平均整请求时长减去其余题的平均。小样本期间，部分自研请求与独立 CPU 离线误差计算并行，CPU 实验限制三个线程，未挂载计算卡。日常短测用于排错，正式计时独立运行。"]
    return "\n".join(rows)+"\n"


def render():
    qa=Path(__file__).resolve().parents[1]/"evidence/prefix_qa.json"
    return report(read("prefix_pilot"),json.loads(qa.read_bytes()) if qa.exists() else None)


if __name__=="__main__":
    assert __debug__
    Path(__file__).with_name("PILOT.md").write_bytes(render().encode())
