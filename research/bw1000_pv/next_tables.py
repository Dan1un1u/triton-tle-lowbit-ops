"""Markdown from verified BW1000 measurements, with task counts and paired CIs.

Use on an exported suite, not on raw requests. No model inputs, generated
tokens, physical host names or local paths are copied to the tables.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import statistics as st

LABELS = {
    "bf16":"官方 AITER BF16",
    "native":"原生 W8A8",
    "frozen":"原自研 FP16 PV",
    "v1119":"冻结 1119",
    "fp_sites":"匹配位置 FP16 PV",
    "p127_sites":"匹配位置 P127",
    "fp_panel":"FP16 面板",
    "split":"分离路由",
    "candidate":"基础候选",
    "guard_candidate":"第 43 层保护",
    "bridge_natural":"联合候选",
    "hidden_natural":"归一化与 QKV 合并",
    "matched":"基础候选",
}
SCORES = {"hotpot":"HotpotQA","squad":"SQuAD","lookup":"长上下文检索","all":"总计"}


def read(f):
    return json.loads(f.read_bytes())


def ci(r, k, unit=1., decimals=3):
    return "["+", ".join(f"{v*unit:.{decimals}f}" for v in r[k])+"]"


def table(header, body):
    yield "| " + " | ".join(header) + " |"
    yield "|"+"|".join([":---"]+["---:"]*(len(header)-1))+"|"
    for parts in body:
        assert len(parts)==len(header)
        yield "| "+" | ".join(map(str,parts))+" |"
    yield ""


def describe(stat, names, target):
    arms = stat["arms"]
    pairs = stat["pairs"]
    assert target in arms and len(arms)>=2
    n = stat["n"]
    times = ("prefill_s","decode_s","wall_s")
    def rows():
        for k,v in arms.items():
            if k=="bf16":
                ratio=1.
            elif "bf16" in arms:
                ratio=pairs[k+"_vs_bf16"]["speed"]["wall_s"]["ratio"]
            else:
                ratio=arms["v1119"]["times"]["wall_s"]["mean"]/v["times"]["wall_s"]["mean"]
            yield [names[k],*(f'{v["times"][t]["mean"]:.6f}' for t in times),
                   f'{v["times"]["wall_s"]["p95"]:.5f}', f"{ratio:.4f}×",
                   str(v["tasks"]["all"]["hits"])+"/"+str(n)]
    yield from table(["配置","Prefill s","Decode s","整请求 s","整请求 P95 s",
                      "相对 BF16" if "bf16" in arms else "相对 1119","总答对"],rows())
    def speed():
        for ref in arms:
            key=target+"_vs_"+ref
            if key not in pairs:
                continue
            item=pairs[key]["speed"]
            for t,title in zip(times,("Prefill","Decode","整请求")):
                a=item[t]
                yield [names[ref],title, f'{a["ratio"]:.4f}×',ci(a,"ratio_ci95",1.,4),
                       f'{a["saved_ms"]:+.2f}',ci(a,"saved_ci95_ms",1.,2),
                       f'{a["wins"]}/{n}']
    yield f"**{names[target]}的配对速度对照**"
    yield ""
    yield from table(["对照","区间","加速比","95% 区间","净省 ms","95% 区间","更快次数"],speed())
    def raw():
        for k,v in arms.items():
            r=v["tasks"]
            parts = [f'{r[t]["hits"]}/{r[t]["n"]}' for t in SCORES]
            yield [names[k],*parts,f'{v["macro_em"]*100:.2f}%',
                   f'{100*r["hotpot"]["token_f1"]:.2f}%', f'{100*r["squad"]["token_f1"]:.2f}%',
                   f'{100*r["lookup"]["fields"]:.2f}%']
    yield from table(["配置",*SCORES.values(),"宏平均","Hotpot F1","SQuAD F1","检索字段命中率"],raw())
    def deltas():
        for k in ("native","bf16","v1119","candidate","matched"):
            h=target+"_vs_"+k
            if h not in pairs:
                continue
            pair=pairs[h]
            for t in SCORES:
                row=pair["tasks"][t]
                yield [names[k],SCORES[t], f'{100*row["delta"]:+.2f}',
                       ci(row,"ci95",100.,2), row["won"],row["lost"]]
    yield f"**{names[target]}减对照的答对率差值**"
    yield ""
    yield from table(["对照","任务","百分点","95% 区间","仅候选答对","仅对照答对"],deltas())
    yield f'按任务与分片分层，对同一条请求的不同实现进行 {stat["draws"]:,} 次配对自助抽样。速度为各自均值之比。区间描述该题组的采样波动，未消除跨引擎的频率和负载变化。整请求独立计时。'
    yield ""
    for key,v in arms.items():
        if v["checked"]>0:
            yield (f'- {names[key]} 检查 {v["checked"]:,} 个 KV 头次，其中 {v["protected"]:,} 个触发局部范围保护，'
                   f'合计重算 {v["rescue_waves"]:,} 个 wave。')
    yield ""


def live_rows(tests):
    assert Counter((r["layer"],r["keys"]) for r in tests)==Counter(
        (l,k) for l in range(48) for k in (8192,16384,24576,32768))
    assert all(r["elements"]==33554432 for r in tests)
    for metric,head,title in (("same_l2","head_same_l2","同合同实现"),
                              ("pv_only_l2","head_pv_l2","仅 PV"),
                              ("actual_l2","head_actual_l2","分数与 PV 联合")):
        assert all(len(r[head])==32 for r in tests)
        layers=[(r[metric],r["layer"],r["keys"]) for r in tests]
        heads=[(v,r["layer"],r["keys"],i) for r in tests for i,v in enumerate(r[head])]
        for kind,x in (("层块",layers),("查询头",heads)):
            y=max(x)
            yield [title,kind,len(x),f"{st.median(t[0] for t in x)*100:.5f}%",
                   f"{y[0]*100:.5f}%", "/".join(map(str,y[1:])),sum(t[0]>=.01 for t in x)]


def detail(root, variant=1246):
    op=read(root/"both.json")
    assert op["verified"]
    row=next(t for t in op["tests"] if t["layer"]==47 and t["keys"]==32768 and t["dtype"]=="fp16")
    t=row["time"]
    assert t["graph_replay_verified"] and t["variants"][str(variant)]["full_matches_ready"]
    m=t["median_us"]
    def speed_rows():
        for k in ("ready","full"):
            values=[m[f"{name}_{k}"]/1.e3 for name in ("vendor","frozen","pv1119",f"pv{variant}")]
            yield ["输入就绪" if k=="ready" else "含准备与回退",*(f"{v:.5f}" for v in values),
                   f"{values[0]/values[3]:.4f}×"]
    yield "第 47 层，8192 个新查询与 32768 长度 KV，FP16 接口，同卡图重放。下表为中位时延。"
    yield ""
    yield from table(["边界","厂商 FP16 ms","原自研 FP16 PV ms","1119 ms",f"{variant} ms","对厂商"],speed_rows())
    cc=row["accuracy"][str(variant)]
    yield (f'同合同 L2 {cc["same_l2"]*100:.5f}%，单独 PV 偏差 {cc["pv_only_l2"]*100:.5f}%。'
           '完整边界包括编码、写页、重排、暂存、恢复和补算。第 47 层的时间不能乘层数代替整模实测。')
    yield ""


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--target",default="candidate",choices=list(LABELS))
    ap.add_argument("--name",default=None)
    ap.add_argument("--operator",action="store_true")
    ap.add_argument("--live",action="store_true")
    a=ap.parse_args()
    from next_check import check
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()):
        check(a.folder)
    assert not(a.operator and a.live)
    if a.operator:
        stream=detail(a.folder)
    elif a.live:
        data=read(a.folder/"checked.json")
        assert data["complete"] and data["verified"]
        stream=table(["误差","粒度","样本","中位","最差","层/总 KV/头","≥1%"],live_rows(data["tests"]))
    else:
        names=LABELS.copy()
        if a.name:
            names[a.target]=a.name
        stat=read(a.folder/"summary.json")
        stream=describe(stat,names,a.target)
    print("\n".join(stream))


if __name__=="__main__":
    main()
