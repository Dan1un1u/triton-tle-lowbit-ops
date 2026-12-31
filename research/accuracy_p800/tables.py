"""Build the human-readable tables from anonymized observations and audited statistics."""
from pathlib import Path
import argparse
import json
import numpy as np

from analyse import matrix, scores
from decompose import aligned,load
from stats import DOMAINS


def frame(headers,rows):
    output=["| "+" | ".join(map(str,r))+" |" for r in [headers,["---"]+["---:"]*(len(headers)-1),*rows]]
    return "\n".join(output)


def pct(x):
    return f"{x*100:.3f}%"


def signed(d):
    return f"{d*100:+.3f}" if abs(d)>1e-12 else "0.000"


def bounds(v):
    return "～".join(signed(x) for x in v)


def effects(row):
    return [signed(row["change"]),bounds(row["ci"])]+[
        signed(row["by_domain"][t].get("change",row["by_domain"][t].get("delta"))) for t in DOMAINS]


def per_score(d,arms,ids=None):
    rows=[]
    for arm in arms:
        if arm not in d:
            continue
        block=[d[arm][i] for i in (ids if ids is not None else sorted(d[arm]))]
        r=scores(block)
        tasks=[r["tasks"][s] for s in DOMAINS]
        rows.append([arm,len(block),*[str(v["correct"])+"/"+str(v["n"]) for v in tasks],pct(r["macro"]),
                     *[pct(v["aux"]) for v in tasks]])
    return frame(["方案","题量","HotpotQA","SQuAD","检索","宏平均 EM","Hotpot F1","SQuAD F1","检索字段"],rows)


def render(root,fresh=False):
    data=load(root)
    def get(name):
        return json.loads((root/(name+".json")).read_bytes())
    stats=get("decision")
    attr=get("attribution")
    if fresh:
        locked=get("confirm")
        assert stats["n"]==576 and locked["no_reused_input_digest"]
        assert locked["contrasts"]==stats["contrasts"]
    else:
        assert stats["n"]==384
    out=["# P800 独立验收明细" if fresh else "# P800 诊断明细",
         "每题每组只算第一次正式记录。宏平均给三个任务各三分之一权重。两个问答任务另列词级 F1，检索另列字段命中率。样本量不同的方案请比较下一节的同题差值。",
         per_score(data,"ABhHOXYJKkNnMmCPILGVSWQDEFRTZUr"),
         "## 成对变化",
         "箭头右侧减左侧。先列答对转错、答错转对的题数，再列宏平均和各任务的 EM 差，单位为百分点。区间为逐题配对、分任务分层的 95% bootstrap 区间。探索性比较没有多重检验校正。"]
    table=[]
    for a,v in attr["steps"].items():
        table.append([" → ".join(a),v["n"],v["lost"],v["gained"],*effects(v)])
    out.append(frame(["变化","同题数","丢分","得分","宏平均","95% 区间","Hotpot","SQuAD","检索"],table))
    main=stats["contrasts"]
    if "interaction" in stats:
        v=stats["interaction"]
        out.append(f"归一化与 PV 的交互 (U−Z)−(F−E) 为 {signed(v['change'])} 个百分点，95% 区间为 {bounds(v['ci'])}。")
    out.extend(["## 生成轨迹与不确定性",
         "首 token 分叉与后续有效分叉分列。EOS 之后的分叉不改变评分。相对变化按宏平均 EM 的比值减一计算，不能解读为百分点。双侧 p 值来自在任务内交换配对回答的精确检验。"])
    table=[]
    for pair,row in main.items():
        f=row["first_fork"]
        table.append([" → ".join(pair),*[f.get(k,0) for k in ("initial","later","after","identical")],
                      signed(row["relative_change"])+"%",bounds(row["relative_ci"])+"%",f'{row["exact_swap"]:.4g}'])
    out.append(frame(["变化","首 token","后续有效","仅 EOS 后","完全相同","相对变化","相对变化 95% 区间","双侧 p"],table))
    if fresh:
        out.extend(["## 独立组速度",
                    "按每题实际测量取算术平均，单位为 ms。三项加速均用 A 的均值除以对应均值。整请求包括采样和调度等额外开销。不同整模是同卡分时运行，仅 E/F 和 Z/U 各自在同进程交替。"])
        table=[]
        for arm in "ABEFZU":
            if arm not in data:
                continue
            t=matrix([data[arm][i] for i in sorted(data[arm])])
            if arm=="A":
                base=t.mean(0)
            table.append([arm,*[f"{x:.2f}" for x in t.mean(0)],f"{np.percentile(t[:,2],95):.2f}",
                          *[f"{x:.4f}×" for x in base/t.mean(0)]])
        out.append(frame(["方案","Prefill","Decode","整请求","整请求 P95","Prefill 倍率","Decode 倍率","整请求倍率"],table))
        for pair in ("EF","ZU"):
            if pair in main:
                c=main[pair]["clock"]
                out.append(f"关闭整数 PV（{pair[1]} → {pair[0]}）平均增加 {c['saved_ms'][2]:.2f} ms，"
                           f"成对差中位数 {c['median_paired_ms'][2]:.2f} ms，"
                           f"相对代价 {pct(c['left_overhead'])}，按相邻四题成组重采样的 95% 区间为 {bounds(c['left_overhead_ci'])}%。")
        out.extend(["### 运行顺序与相邻窗口检查",
                    "整组按运行次序分成六段，每段都是相同的 96 个请求。A、B 和自研分时测量，按题序分段不能消除卡频或外部负载随时间变化的影响。"])
        batches={arm:np.array(state["ordered_batch_means_ms"])[:,2]
                 for arm,state in locked["runs"].items()}
        table=[]
        for j in range(6):
            table.append([f"{j*96+1}～{(j+1)*96}",*[f"{batches[a][j]:.2f}" for a in "ABEF"],
                          f"{batches['A'][j]/batches['F'][j]:.4f}×",
                          f"{batches['E'][j]-batches['F'][j]:+.2f}"])
        out.append(frame(["序号","A 毫秒","B 毫秒","E 毫秒","F 毫秒","A/F","E−F 毫秒"],table))
        order=main["EF"]["per_order"]
        out.append("按同题谁先运行分层，E 先运行的平均 E−F 为 "
                   f"{order['E_first']['mean_ms']:+.2f} ms，F 先运行的平均 E−F 为 "
                   f"{order['F_first']['mean_ms']:+.2f} ms。主分析保留所有题。")
    if (root/"hotpot.json").exists():
        out.extend(["## 检索和多跳问答",
                    "检索主分要求按顺序给出全部八个字段。字段总数的分母为题数乘八。找到但位置错误的字段仅计入“找到”。"])
        rows=[]
        result=get("retrieval")
        active=[k for k in "ABEFZU" if k in data]
        for arm in active:
            h=result["primary"][arm]
            rows.append([arm,h["em"],h["n"],h["fields"],h["retrieved_anywhere"],h["n"]*8,
                         h["by_correct_count"][7],h["zero_parsed"]])
        out.append(frame(["方案","整题正确","题数","顺序正确","找到","字段总数","恰好错一项","无可解析字段"],rows))
        tags={"bridge":"桥接","comparison":"比较","binary":"二元","span":"文本",
              "all":"全部","early":"两段都在前半","split":"两段分处前后","late":"两段都在后半"}
        out.append("下表为 HotpotQA 正确题数。两个文档分别按中点落在前 16K 或后 16K 分组。它们的分布受题目难度及构造影响。题型、答案形式与文档位置有交叉，不能相加。")
        rows=[]
        for cell in get("hotpot"):
            rows.append([tags[cell["cell"]],cell["n"],*[cell["arms"][a]["em"] for a in active],
                         cell["contrasts"]["EF"]["lost"],cell["contrasts"]["EF"]["gained"]])
        out.append(frame(["类别","题数",*active,"E → F 失","E → F 得"],rows))
    if "three_factors" in attr:
        f=attr["three_factors"]
        out.extend(["## 原生量化的完整八组对照",
                    "QKV 与输入归一化增益作为一组。每组分别在另两组的四种组合下切换精度。六种切换次序的平均边际效应为 Shapley 分摊。分摊总和等于 B−A，受数据和干预方式约束，不能据此认为每一组都有独立、固定的损失。"])
        table=[]
        for k,alias in zip(("qkv_input_norm","o","expert"),("QKV 和增益","O 投影","路由专家")):
            for edge,v in f["conditional"][k].items():
                table.append([alias," → ".join(edge),*effects(v)])
            table.append([alias,"六序平均",*effects(f["permutation_average"][k])])
        out.append(frame(["量化项","变化","宏平均","95% 区间","Hotpot","SQuAD","检索"],table))
    if "qkv_recovery" in attr:
        fit=attr["qkv_recovery"]
        out.extend(["## 原生 QKV 损失对应的两个步骤",
                    "h、k 都用同一套 W8A8 QKV 权重码乘逐输出通道尺度，再转 BF16，搭配压缩检查点的输入归一化增益。"
                    "h 的 O 和专家保留 BF16，k 的 O 和专家保留 W8A8。下表给出 A→h→H 与 K→k→B 的同题等权平均。"
                    "第一步包括权重恢复到 BF16 的舍入，第二步包括激活动态定标、投影算子和结果写回。"
                    "这里仅取两种下游条件，与六序平均涵盖的四种条件不同。"])
        out.append(frame(["对照","宏平均","95% 区间","Hotpot","SQuAD","检索"],[
            [label,*effects(fit[key])] for key,label in (
                ("weights_gain_and_bf16_cast","权重、增益及 BF16 转换"),
                ("activation_and_int8_implementation","激活与 W8A8 执行"),
                ("combined","两步合并"))]))
    if "upstream_orders" in attr:
        out.extend(["## 固定厂商浮点 Attention 后的上游交互",
                    "N 使用原生投影与专家。M 只替换投影，m 只替换专家，C 全部替换。n 保留 N 的算子，只修改 Prefill 残差归一化。下表是两种切换顺序的平均以及二阶差分。"])
        fit=attr["upstream_orders"]
        out.append(frame(["变化","宏平均","95% 区间","Hotpot","SQuAD","检索"],
                         [[name,*effects(fit[k])] for k,name in
                          (("projections","投影"),("experts","专家"),("interaction","交互"))]))
    if "representations" in attr:
        f=attr["representations"]
        out.extend(["## 输入表示的完整八组对照",
                    "统一由厂商 BF16 Attention 执行 Prefill，自研 Decode 保持不变。替换的是恢复后的输入。Q、K 两项包含逐行编码、恢复和 BF16 舍入。此表不用于证明整数矩阵乘的内核精度或速度。"])
        table=[]
        for k in ("q","k","v"):
            for edge,v in f["conditional"][k].items():
                table.append([k.upper()," → ".join(edge),*effects(v)])
            table.append([k.upper(),"六序平均",*effects(f["permutation_average"][k])])
        out.append(frame(["输入项","变化","宏平均","95% 区间","Hotpot","SQuAD","检索"],table))
    if "BCPVQDEF" in attr:
        chain="BCPVQDEF"
        ids,t,y=aligned(data,chain)
        a=attr[chain]
        assert a["matched"]==len(ids)
        table=[[ " → ".join(k),v["lost"]["n"],v["gained"]["n"],*effects(v)] for k,v in a["steps"].items()]
        out.extend(["## 稳定 Softmax 共同子集",
                    f"以下 {len(ids)} 题按既定分层名单取交集。D 同时改变分段、保护、指数、归一化和 PV 写回，D → E 对应整个实现包。Q 为量化后再恢复的浮点对照。独立指数误差另见[相同激活回放](MECHANISMS.md)。",
                    per_score(data,"ABCPVQDEFRZU",ids) if all(set(ids)<=set(v) for v in data.values()) else per_score(data,chain,ids),
                    frame(["变化","丢分","得分","宏平均","95% 区间","Hotpot","SQuAD","检索"],table),
                    f"这条链路中有 {a['multiple_changes']} 题至少两次改变正误，其中 {a['transient']} 题的起点和终点相同。不能把某一步丢分直接等同于最终损失。"])
    return "\n\n".join(out)+"\n"


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--fresh",action="store_true")
    opts=cli.parse_args()
    opts.out.write_bytes(render(opts.root,opts.fresh).encode("utf8"))
