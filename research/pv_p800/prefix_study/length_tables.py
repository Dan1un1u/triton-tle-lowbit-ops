"""Build the matched-length tables, separating fixed replay and scoring."""
import argparse
import json
from pathlib import Path
from statistics import median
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
    "prefix-live-io":"重排＋半行缓存＋尺度换序",
    "prefix-live-local":"局部重排＋半行缓存",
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
    custom=next((a for a in ("prefix-live-local","prefix-live-io","prefix-live-wide","prefix-live") if a in rows),None)
    if custom not in rows:
        return []
    info=[f"对比{LABELS[custom]}和原生 W8A8，正数表示自研更快。该表使用各自的"+("九轮中位数。分项与整请求的中位数不具可加性，末列只列算术差额。" if fixed else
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
    matched=["| 输入 | 配置 | 仅自研答对 / 仅原生答对 | 逐题更快 | 自研 / 原生 P95 (s) | 对原生整请求倍数及同时区间 | 对 BF16 整请求倍数及同时区间 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    switches=["| 输入 | 配置 | Hotpot | SQuAD | 检索 | 两种模型输出全同的题数 |",
              "|---|---|---:|---:|---:|---:|"]
    base=data["measure"]["w8a8"]["samples"]
    for i,n in enumerate(CONTEXTS):
        ids=[j for j,x in enumerate(data["meta"]) if x[3]==n]
        assert len(ids)==384
        for name,v in rows.items():
            if name in ("bf16","w8a8"):
                continue
            sample=data["measure"][name]["samples"]
            label=LABELS.get(name,name)
            trial=v[str(n)]
            gains=trial["paired"]["w8a8"]["gains"]
            misses=trial["paired"]["w8a8"]["losses"]
            def compare(b):
                low,high=plan[name]["paired"][b]["wall_family95"][i]
                return f"{trial['vs_'+b][2]:.3f}× [{low:.3f}, {high:.3f}]"
            def movement(domain):
                group=[j for j in ids if data["meta"][j][1]==domain]
                up=sum(sample[j][0]>base[j][0] for j in group)
                down=sum(sample[j][0]<base[j][0] for j in group)
                return up,down
            deltas=[movement(d) for d in DOMAINS]
            assert list(map(sum,zip(*deltas)))==[gains,misses]
            changed=" | ".join(f"{u} / {d}" for u,d in deltas)
            identical=sum(sample[j][3]==base[j][3] for j in ids)
            faster=sum(sample[j][6]<base[j][6] for j in ids)
            tails=f"{trial['p95']:.3f} / {rows['w8a8'][str(n)]['p95']:.3f}"
            matched.append(f"| {n//1024}K | {label} | {gains} / {misses} | {faster}/384 | {tails} | {compare('w8a8')} | {compare('bf16')} |")
            switches.append(f"| {n//1024}K | {label} | {changed} | {identical}/384 |")
    out+=section("同题的速度和得分变化",[
        "每个长度的 384 题逐一配对。速度用两组总时间的比值，P95 按每个长度各自取第 365 个次序统计量。区间的抽样单位和长度校正与得分表一致，只反映题目抽样差异，不能覆盖不同机器或不同运行时段的波动。","",*matched,"",
        "以下每一对数字依次是只在自研上答对的题数、只在原生 W8A8 上答对的题数。命中相同可能产生不同文本，末列另按全部生成 token 的摘要统计。","",*switches])
    replay=["| 本轮 | 上一轮 | 128 个 token 一致 | 命中判定一致 | 本轮独有命中 / 上轮独有命中 |",
            "|---|---|---:|---:|---:|"]
    previous={entry["meta"]["input_hash"]:entry["measurements"] for entry in read("stage_ledger")["observations"]}
    for arm,series in data["measure"].items():
        other=arm if arm in ("bf16","w8a8") else "early-flags"
        pairs=[(sample,previous[meta[2]][other]) for meta,sample in zip(data["meta"],series["samples"]) if meta[3]==32768]
        assert len(pairs)==384
        matched_ids=sum(x[3]==y["digest"] for x,y in pairs)
        identical_hits=sum(x[0]==y["correct"] for x,y in pairs)
        wins=sum(x[0]>y["correct"] for x,y in pairs)
        losses=sum(x[0]<y["correct"] for x,y in pairs)
        assert 384==identical_hits+wins+losses
        assert all(x[0]==y["correct"] for x,y in pairs if x[3]==y["digest"])
        replay.append(f"| {LABELS.get(arm,arm)} | {LABELS[other]} | {matched_ids}/384 | {identical_hits}/384 | {wins} / {losses} |")
    out+=section("原题在两轮 32K 测试中的稳定性",[
        "用完整输入摘要与[上一轮 32K 记录](../evidence/stage_ledger.json)逐题关联。两次运行的输入顺序和页分配可能不同。若生成轨迹不同，此表不能单独定位其原因，也不能把两轮合计成更多独立问题。","",*replay])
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
    wider="prefix-live-wide" in forward and "prefix-live-pair" in forward
    chosen="prefix-live-wide" if wider else "prefix-live"
    header=["| 输入 | 相对 BF16 整请求 | 相对原生 W8A8 整请求 | 首块流水净省 Prefill (ms) | 页计数净省 Decode (ms) | 跳页净省 Decode (ms) |",
            "|---|---:|---:|---:|---:|---:|"]
    if wider:
        header[0]+=" 两页 QK 净省 Decode (ms) | 扩大并行度净省 Prefill (ms) |"
        header[1]+="---:|---:|"
    for n in map(str,CONTEXTS):
        pairs=[]
        for run in (forward,reverse):
            def t(arm,metric):
                return run[arm][n]["seconds"][metric+"_s"]
            wall=t(chosen,"wall")
            def time(left,right,phase):
                return (t(left,phase)-t(right,phase))*1000
            pairs.append([t("bf16","wall")/wall,t("w8a8","wall")/wall,
                          time("early-flags","prefix-stream","prefill"),
                          time("prefix-stream","prefix-count","decode"),
                          time("prefix-count","prefix-live","decode")])
            if wider:
                pairs[-1]+=[time("prefix-live","prefix-live-pair","decode"),
                            time("prefix-live-pair","prefix-live-wide","prefill")]
        cells=[f"{a:.3f} / {b:.3f}" if i<2 else f"{a:+.2f} / {b:+.2f}"
               for i,(a,b) in enumerate(zip(*pairs))]
        header.append(f'| {int(n)//1024}K | '+" | ".join(cells)+" |")
    return section("交换执行顺序后的复测",[
        f"斜线两侧分别是首次和换序的九轮中位数。每组自研配置使用独立引擎。两列整请求加速比都取{LABELS[chosen]}。其余各列为依次加入一项改动后的时延差，正值表示节省。两次符号相反时不归因。",
        "",*header,"",
        "多次测量覆盖同一张物理卡，仍可能受频率和温度影响。两轮是重复性检查，不是独立样本置信区间。",
        "","[第二轮原始记录及计算结果](../evidence/prefix_reverse.json)"])


def single_proofs(names):
    kernels=["| 方案 | 位置 | FP16 (ms) | 自研 (ms) | 单算子加速 | 同合同相对 L2 |",
             "|---|---|---:|---:|---:|---:|"]
    model=["| 方案 | Prefill (s) | Decode (s) | 整请求 (s) | 4 段事件中位数 (ms) | 回退层数 | 修复窗口数 |",
           "|---|---:|---:|---:|---|---|---|"]
    events=read("prefix_fixed_events")
    paths=[]
    for name in names:
        key=name.replace("-","_")
        label=LABELS[name]
        arm=read(key)
        note=arm["formal"]
        stats=arm["four-0"]
        paths.append(f"[{label}](../evidence/{key}.json)")
        for n in CONTEXTS:
            x=stats["by_context"][str(n)]
            fp=x["ms"]["fp16"]
            t=x["ms"]["custom"]
            e=x["pytorch"]["l2"]*100
            kernels.append(f"| {label} | 第 0 层 {n//1024}K | {fp:.3f} | {t:.3f} | {fp/t:.3f}× | {e:.5f}% |")
        tail=arm["tail-47"]["by_context"]["32768"]
        fp=tail["ms"]["fp16"]
        t=tail["ms"]["custom"]
        e=tail["pytorch"]["l2"]*100
        kernels.append(f"| {label} | 第 47 层 32K | {fp:.3f} | {t:.3f} | {fp/t:.3f}× | {e:.5f}% |")
        a=stats["aggregate"]["ms"]
        kernels.append(f"| {label} | 第 0 层四块连续 | {a['fp16']:.3f} | {a['custom']:.3f} | {a['fp16']/a['custom']:.3f}× | 各块见上 |")
        timing=" | ".join(f"{note['medians'][k]:.5f}" for k in METRICS)
        calls=" / ".join(str(median(x["layers"][i] for x in events[name]["repairs"])) for i in range(4))
        windows=" / ".join(str(note["repairs_median"][str(n)]) for n in CONTEXTS)
        cells=" / ".join(f"{v:.2f}" for v in events[name]["medians_ms"][:4])
        model.append(f"| {label} | {timing} | {cells} | {calls} | {windows} |")
    return section("同卡 Attention 与主口径 32K 联验",[
        "每次新增 8K 个 query。位置按该块结束时的 KV 总长标记。设备图九轮，包含本块 QKV 定标、写页、暂存、主核、归一化与需要的回退。单算子基准为同卡厂商 FP16。分子、分母和最后的输出按相同量化规则核对，每行的最终输出比较全部 33,554,432 个值。","",*kernels,"",
        "以下是每个候选独立目录的 32K 正式九对复跑。只取各自的 candidate 专家路由。调用计数、设备、整模及单测的 K640 摘要必须匹配。4 段事件是 32K 输入内部的阶段观测值，不等于分别发起短请求的总用时。","",*model,"",
        " · ".join(paths)+" · [分块事件](../evidence/prefix_fixed_events.json)"])


def render():
    base=read("prefix_retest")["report"]
    rows=read("prefix_transfer")["report"] if (BASE/"evidence/prefix_transfer.json").exists() else base
    out=["# P800 在四种完整分块长度上的结果","",
         "Qwen3-30B-A3B-Instruct-2507，单张 P800，TP=1，并发 1，输出 128 个 token。8K 指 8,192 个 token 的分块。vLLM 采用 FULL_DECODE_ONLY，每条请求实际重放 127 次 Decode 图，关闭前缀缓存和 XProfiler。四个长度共用 260 个物理页的容量，每个长度都单独发起请求。",
         "","下列加速比均为对照时长除以本行时长，依次为 Prefill、Decode、整请求。整请求包含额外调度开销，各列独立统计。"]
    out+=section("固定轨迹的九轮中位数",["自研各配方取各自目录内的 candidate 路由。32K 主验收与短输入补充实验分开，短请求没有重复执行完整 32K。","",*comparison(rows,True),"",
         "[原始记录及计算结果](../evidence/prefix_retest.json) · [复跑入口](README.md)"])
    if rows is not base:
        out+=["","[增量实验的原始记录](../evidence/prefix_transfer.json)"]
    out+=decomposition(rows,True)
    if "prefix-live-wide" in rows and (BASE/"evidence/prefix_fixed_events.json").is_file():
        names=["prefix-live","prefix-live-pair","prefix-live-wide"]
        for tag in ("prefix-live-io","prefix-live-local"):
            if tag in rows and tag in read("prefix_fixed_events"):
                names.append(tag)
        out+=single_proofs(names)
    if (BASE/"evidence/prefix_reverse.json").is_file():
        out+=series_check(base,read("prefix_reverse")["report"])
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
