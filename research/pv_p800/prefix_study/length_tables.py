"""Build the matched-length tables, separating fixed replay and scoring."""
import argparse
import json
from pathlib import Path
from length_driver import CONTEXTS,METRICS
from score_panel import DOMAINS

BASE=Path(__file__).resolve().parents[1]
LABELS={
    "bf16":"官方 BF16",
    "w8a8":"原生 W8A8",
    "early-flags":"原混合 PV",
    "early-flags0":"原浮点 PV",
    "prefix-stream":"首块流水",
    "prefix-count":"首块流水＋原生页计数",
    "prefix-live":"活动页调度 A",
    "prefix-live2":"活动页调度 B",
    "prefix-live-pair":"活动页＋每次两页 QK",
    "prefix-live-wide":"两页 QK＋扩大并行度",
}


def read(name):
    return json.loads((BASE/"evidence"/(name+".json")).read_bytes())


def section(title,data):
    return ["",f"## {title}","",*data]


def comparison(rows,fixed):
    table=["| 输入 | 配置 | Prefill (s) | Decode (s) | 整请求 (s) | 对 BF16 的三项倍数 | 对原生 W8A8 的三项倍数 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    def values(x):
        return [x[k] for k in METRICS] if fixed else list(x)
    for n in CONTEXTS:
        for name,trial in rows.items():
            record=trial[str(n)]
            def factor(ref):
                if ref==name:
                    return "—"
                return " / ".join(f"{v:.3f}" for v in values(record["vs_"+ref]))
            p,d,w=values(record["seconds"])
            label=LABELS.get(name,name)
            table.append(f'| {n//1024}K | {label} | {p:.5f} | {d:.5f} | {w:.5f} | {factor("bf16")} | {factor("w8a8")} |')
    return table


def decomposition(rows,fixed):
    """Use phase deltas at fixed query and output lengths, in milliseconds."""
    custom="prefix-live"
    if custom not in rows:
        return []
    info=["相对原生 W8A8，正数表示自研更快。该表使用各自的"+("九轮中位数。分项与整请求的中位数不具可加性，末列只列算术差额。" if fixed else
          "自然生成算术均值。末列为两组整请求差值扣除 Prefill 和 Decode 差值后的余额，包含阶段边界以外的开销。"),
          "","| 输入 | Prefill 净省 (ms) | Decode 净省 (ms) | 整请求净省 (ms) | 差额 (ms) |",
          "|---|---:|---:|---:|---:|"]
    for n in map(str,CONTEXTS):
        values=[]
        for arm in ("w8a8",custom):
            a=rows[arm][n]["seconds"]
            values.append([a[k] for k in METRICS] if fixed else a)
        p,d,w=[(a-b)*1000 for a,b in zip(*values)]
        info.append(f"| {int(n)//1024}K | {p:+.2f} | {d:+.2f} | {w:+.2f} | {w-d-p:+.2f} |")
    return section(("固定轨迹" if fixed else "自然生成")+"的阶段差额",info)


def evaluation(data,intervals):
    rows=data["results"]
    times=comparison(rows,False)
    out=section("自然生成时延",["每档 384 个请求取算术平均，包含实际回退。同一题的输出 token 由各模型自己决定。没有把预热、评分程序或写文件计入单请求时间。","",*times])
    out+=decomposition(rows,False)
    acc=["| 输入 | 配置 | Hotpot | SQuAD | 检索 | 总命中 | 三项等权命中率 | 相对原生净变化及区间 (百分点) |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    plan=intervals["analysis"]["by_arm"]
    for i,ctx in enumerate(CONTEXTS):
        n=str(ctx)
        for key,trial in rows.items():
            label=LABELS.get(key,key)
            score=trial[n]
            hits=" | ".join(str(score["domains"][d]["hit"]) for d in DOMAINS)
            text="—"
            if key not in ("w8a8","bf16"):
                a,b=plan[key]["paired"]["w8a8"]["delta_family95"][i]
                diff=score["macro"]-rows["w8a8"][n]["macro"]
                text=f"{diff*100:+.2f} [{a*100:+.2f}, {b*100:+.2f}]"
            acc.append(f'| {ctx//1024}K | {label} | {hits} | {score["hits"]} | {score["macro"]*100:.2f}% | {text} |')
    out+=section("任务命中",[
        "Hotpot 192、SQuAD 96、结构化检索 96。评分规则沿用天垓，三项命中率等权。相同 384 道题各用四种上下文，合计 1,536 个输入。同一道题随长度变化时保留其来源段落，删减干扰文档。检索题按长度等比例分布目标位置。32K 输入逐题哈希与原始题库一致。","",*acc,"",
        "区间按任务分层，候选和原生始终配对。同一问题四个长度一起抽样。指定来源段前 32 个 token 相同的题放在一起重采样，检索题按问题抽样。10,000 次 bootstrap，对四个长度做 Bonferroni 校正，报告约 95% 的同时区间。来源段前缀只是相依性的近似。重复使用旧题库，不能当作未见数据，也不能据此给出严格的等效性结论。","",
        "单算子同合同的相对 L2 < 1% 是实现正确性门槛。上表是不同量化合同和整模数值路径下的任务得分，两者要分开判断。"])
    budget=["| 配置 | 各长度请求时间之和 (分钟，依次为 8K / 16K / 24K / 32K) | 预热 (秒) | 四档评测 (分钟) |",
            "|---|---:|---:|---:|"]
    for k,r in plan.items():
        cells=" / ".join(f"{v/60:.2f}" for v in r["by_length"])
        budget.append(f'| {LABELS.get(k,k)} | {cells} | {r["preheat"]:.1f} | {r["batch"]/60:.2f} |')
    out+=section("单卡串行用时",["最后一列计入题目构造、请求、评分、周期性保存。引擎加载和预热另算。长度分项只累加请求墙钟。","",*budget])
    out+=["","[逐题脱敏账本](../evidence/prefix_qa.json) · [聚类抽样结果](../evidence/prefix_ci.json)"]
    return out


def series_check(forward,reverse):
    assert forward.keys()==reverse.keys()
    assert "prefix-live" in forward and "prefix-count" in forward
    header=["| 输入 | 相对 BF16 整请求 | 相对原生 W8A8 整请求 | 首块流水净省 Prefill (ms) | 页计数净省 Decode (ms) | 跳页净省 Decode (ms) |",
            "|---|---:|---:|---:|---:|---:|"]
    for n in map(str,CONTEXTS):
        pairs=[]
        for run in (forward,reverse):
            def t(arm,metric):
                return run[arm][n]["seconds"][metric+"_s"]
            wall=t("prefix-live","wall")
            def time(left,right,phase):
                return (t(left,phase)-t(right,phase))*1000
            pairs.append([t("bf16","wall")/wall,t("w8a8","wall")/wall,
                          time("early-flags","prefix-stream","prefill"),
                          time("prefix-stream","prefix-count","decode"),
                          time("prefix-count","prefix-live","decode")])
        cells=[f"{a:.3f} / {b:.3f}" if i<2 else f"{a:+.2f} / {b:+.2f}"
               for i,(a,b) in enumerate(zip(*pairs))]
        header.append(f'| {int(n)//1024}K | '+" | ".join(cells)+" |")
    return section("交换执行顺序后的复测",[
        "斜线两侧分别是首次和换序的九轮中位数。每组自研配置使用独立引擎。两列整请求加速比都取活动页方案。其余三列为依次加入一项改动后的时延差，正值表示节省。两次符号相反时不归因。",
        "",*header,"",
        "多次测量覆盖同一张物理卡，仍可能受频率和温度影响。两轮是重复性检查，不是独立样本置信区间。",
        "","[第二轮原始记录及计算结果](../evidence/prefix_reverse.json)"])


def render():
    rows=read("prefix_retest")["report"]
    out=["# P800 在四种完整分块长度上的结果","",
         "Qwen3-30B-A3B-Instruct-2507，单张 P800，TP=1，并发 1，输出 128 个 token。8K 指 8,192 个 token 的分块。vLLM 采用 FULL_DECODE_ONLY，每条请求实际重放 127 次 Decode 图，关闭前缀缓存和 XProfiler。四个长度共用 260 个物理页的容量，每个长度都单独发起请求。",
         "","下列加速比均为对照时长除以本行时长，依次为 Prefill、Decode、整请求。整请求包含额外调度开销，各列独立统计。"]
    out+=section("固定轨迹的九轮中位数",["自研各配方取各自目录内的 candidate 路由。32K 主验收与短输入补充实验分开，短请求没有重复执行完整 32K。","",*comparison(rows,True),"",
         "[原始记录及计算结果](../evidence/prefix_retest.json) · [复跑入口](README.md)"])
    out+=decomposition(rows,True)
    if (BASE/"evidence/prefix_reverse.json").is_file():
        out+=series_check(rows,read("prefix_reverse")["report"])
    if (BASE/"evidence/prefix_ci.json").is_file():
        out+=evaluation(read("prefix_qa"),read("prefix_ci"))
    return "\n".join(out)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    location=Path(__file__).with_name("RESULTS.md")
    if args.check:
        assert location.read_text(encoding="utf8")==render()
    else:
        location.write_bytes(render().encode())
