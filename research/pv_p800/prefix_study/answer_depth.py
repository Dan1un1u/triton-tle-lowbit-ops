"""Separate matched answer-step latency from extra generation length.

Uses observed timestamps only. No replay at a different stop condition, no
imputation after EOS, and no deletion of requests reaching the output cap.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from answer_timing import ARMS, SELF, NAMES, CONTEXTS, DOMAINS, eos, summarize


def components(reference,proposed):
    # row[0] counts outputs before the first EOS, or 128 if right-censored.
    x,y=reference[2],proposed[2]
    i,j=min(reference[0],127),min(proposed[0],127)
    k=min(i,j)
    ttft=x[0]-y[0]
    common=x[k]-y[k]
    rest=(x[i]-x[k])-(y[j]-y[k])
    ready=eos(reference)-eos(proposed)
    assert common+rest==ready
    return [ttft,common-ttft,common,rest,ready]


def analyze(panel,obs,grouping,ns=10000):
    assert summarize(obs,panel)==obs["summary"]
    idx=[panel["meta"][z] for z in obs["aligned"]]
    by={(r[2],r[3]):i for i,r in enumerate(idx)}
    assert len(by)==len(idx)==4*96
    keys={r[2]:r[1] for r in idx}
    assert len(keys)==96
    data={arm:obs["arms"][arm]["examples"] for arm in ARMS}
    ref=data[SELF]
    # Keep the paired question fixed across lengths and implementations.
    records={key:np.array([[components(data[arm][by[key,n]],ref[by[key,n]])
                           for n in CONTEXTS] for arm in ARMS[:-1]],dtype=np.int64)
             for key in keys}
    block=np.zeros((ns,2,4,2))
    rng=np.random.default_rng(38173)
    count={}
    for domain in DOMAINS:
        active={k for k,d in keys.items() if d==domain}
        groups=[[key for key in g if key in active] for g in grouping["bundles"][domain]]
        groups=[g for g in groups if g]
        members=[k for g in groups for k in g]
        assert sorted(members)==sorted(active)
        count[domain]=len(groups)
        # Columns are sum of common-step and first-EOS differences, followed
        # by the number of questions (a source bundle can include >1).
        total=np.stack([sum(records[key] for key in g)[...,[2,4]] for g in groups])
        size=np.array(list(map(len,groups)))
        m=len(groups)
        weights=rng.multinomial(m,np.full(m,1/m),size=ns)
        v=(weights@total.reshape(m,-1))/(weights@size)[:,None]
        block+=v.reshape(ns,2,4,2)*(len(members)/96)
    ci=np.quantile(block/1000,[.025,.975],axis=0)
    a=np.stack(list(records.values()))
    rows=[]
    for i,arm in enumerate(ARMS[:-1]):
        for j,n in enumerate(CONTEXTS):
            times=a[:,i,j,:]
            us=times.sum(axis=0)
            assert us[0]+us[1]==us[2] and us[2]+us[3]==us[4]
            assert abs(obs["summary"][str(n)][arm]["mean_gain_ms"]-us[-1]/96000)<1.e-6
            rows.append(dict(arm=arm,ctx=n,us=us.tolist(),
                        wins=int(np.count_nonzero(times[:,2]>0)),
                        ci_ms=ci[:,i,j,:].T.round(4).tolist()))
    return dict(rows=rows,clusters=count,repeats=ns)


def table(result):
    t=["# 最早可交付回答的耗时差从何而来","",
       "同一问题，两边分别记录首个 EOS 到达的步数。取较早的那个步数为共同终点。未观察到 EOS 时按第 128 步截尾。每个差值均为对照减自研，正数表示自研更早。这里只比较引擎原有时间戳，没有提前中止请求。","",
       "例如对照在第 6 步、自研在第 9 步结束，就都先算到第 6 步。自研多生成的 3 步单列为负的长度差。这样，双方的首 token 时间差加上共同步数内其余时间差，等于走到相同步数的时间差。再加长度差，恰好等于各自结束的时间差。回答内容仍可不同。","",
       "| 输入 | 对照 | 首 token | 共同后续步 | 相同步数合计与区间 | 自研较早 | 额外步数耗时差 | 各自到结束与区间 |",
       "|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in sorted(result["rows"],key=lambda r:(r["ctx"],ARMS.index(r["arm"]))):
        a,b,c,d,e=[u/96000 for u in x["us"]]
        def fmt(mean_ms,z):
            lo,hi=x["ci_ms"][z]
            return f"{mean_ms:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        t.append(f"| {x['ctx']//1024}K | {NAMES[ARMS.index(x['arm'])]} | {a:+.1f} | {b:+.1f} | {fmt(c,0)} | {x['wins']}/96 | {d:+.1f} | {fmt(e,1)} |")
    t+=["",f"每格为 96 个配对差的均值，单位毫秒。相同步数更早的题数由原始微秒差统计。全套四档长度复用同一批问题。共 {sum(result['clusters'].values())} 个问题或共享文档前缀的问题组。按任务分层、按组有放回重抽 {result['repeats']:,} 次，同一问题的三种配置和四档长度一同抽取。区间为逐格 95% 区间，只量化选题波动，不能排除独立进程之间的时间漂移。","",
       "这些差值回答短输出能否受益。阶段性能仍按完整 128 步的整请求计时，任务质量按 384 题独立报告。","",
       "[到首个结束符](ANSWERS.md) · [128 步时间戳](../evidence/prefix_answers.json) · [公开抽样分组](../evidence/prefix_ci.json)"]
    return "\n".join(t)+"\n"


def main():
    p=ArgumentParser()
    p.add_argument("panel",type=Path)
    p.add_argument("answers",type=Path)
    p.add_argument("ci",type=Path)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    assert __debug__ and not a.report.exists()
    rd=lambda f:json.loads(f.read_bytes())
    data=analyze(rd(a.panel),rd(a.answers),rd(a.ci)["groups"])
    with a.report.open("xb") as f:
        f.write(table(data).encode())


if __name__=="__main__":
    main()
