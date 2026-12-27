"""Write the measured tables, without selecting a record or pooling boards.

Use review44.py --resample before release. Python standard library only.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
ARM = {
    "bf16": "官方 BF16", "frozen": "冻结 W8A8",
    "previous": "R30 三层保护", "matched": "FP16 双缓冲",
    "double": "FP8 双缓冲", "candidate": "R44 FP8 三缓冲",
    "r44": "R44 分层步长", "budget": "R51 前缀标定",
}
TIME = ("prefill","decode","wall")
SCORE = {"hotpot_EM":"HotpotQA EM", "hotpot_token_F1":"HotpotQA F1",
         "squad_EM":"SQuAD EM", "squad_token_F1":"SQuAD F1",
         "lookup_EM":"检索全对", "lookup_field_hit":"字段命中",
         "domain_macro_EM":"三任务宏 EM"}


def load(name):
    return json.loads((DATA/f"{name}.json").read_bytes())


def number(x,p):
    return f"{x:.{p}f}" if abs(x) >= 0.5 * 10**(-p) else f"{0:.{p}f}"


def ci(z,i=None,p=2):
    def fmt(k):
        return number(z[k] if i is None else z[k][i],p)
    return f'{fmt("mean")} [{fmt("lo")}, {fmt("hi")}]'


def table(headers,rows,aligned=1):
    assert all(len(r)==len(headers) for r in rows)
    lines = [headers,["---"]*aligned+["---:"]*(len(headers)-aligned),*rows]
    return "\n".join("| " + " | ".join(map(str,row)) + " |" for row in lines)


def timing(d,base="bf16",quantiles=False):
    rows=[]
    for k,z in d["arms"].items():
        fields=[ARM[k],*[ci(z["ms"][t]) for t in TIME]]
        if quantiles:
            fields.append(f'{z["p50_ms"][2]:.2f} / {z["p95_ms"][2]:.2f}')
        if base:
            fields.append("1.0000" if base==k else ci(d["comparisons"][f"{k} vs {base}"]["speedup"],2,4))
        rows.append(fields)
    title=["配置","Prefill ms","Decode ms","整请求 ms"]
    if quantiles:
        title+=["整请求 P50 / P95"]
    if base:
        title+=["相对"+ARM[base]+" ×"]
    return table(title,rows)


def delta(d,pairs):
    rows=[]
    for k,ref in pairs:
        row=d["comparisons"][f"{k} vs {ref}"]
        rows.append([ARM[k]+" 对 "+ARM[ref],*[ci(row["saved_ms"],j) for j in range(3)],
                     ci(row["speedup"],2,4),str(row["wins"][2])+"/"+str(d["n"])])
    return table(["候选对基准","Prefill 省 ms","Decode 省 ms","整请求省 ms","整请求 ×","更快对数"],rows)


def qual(d):
    rows=[]
    for k,desc in SCORE.items():
        rows.append([desc]+[ci(a["quality"][k]) for a in d["arms"].values()])
    return table(["百分制"]+[ARM[k] for k in d["arms"]],rows)


def quality_delta(d,pairs):
    rows=[]
    for k,desc in SCORE.items():
        rows.append([desc]+[ci(d["comparisons"][f"{a} vs {b}"]["quality_delta_pp"][k]) for a,b in pairs])
    return table(["百分点"]+[ARM[a]+" 对 "+ARM[b] for a,b in pairs],rows)


def desc(key,d):
    cards={x["gpu"] for x in d["metadata"].values()}
    assert len(cards)==1
    gpu,=cards
    return (f'[数据与配对区间](evidence/{key}-summary.json) · {gpu} 号卡，{d["n"]} 条。'
            '各配置均使用本组内同一份输入。')


def section(title,key,explain,pairs,*,score=True,base="bf16",quantiles=False):
    d=load(key+"-summary")
    blocks=[f"## {title}",desc(key,d),explain,timing(d,base,quantiles),delta(d,pairs)]
    if score:
        blocks+=["### 任务分数",qual(d),"### 配对分差",quality_delta(d,pairs)]
    return blocks


def blocks():
    checks=[
        ("5 号卡，前测","stable-stage44","bf31"),
        ("5 号卡，后测","stable-post44","bfpost44"),
        ("2 号卡，独立复测","stable-card2","bf2r44"),
    ]
    rows=[]
    for name,source,ref in checks:
        d=load(source)[ref]
        block=[s[2] for s in d["ordered_64"]]
        rows.append([f"[{name}](evidence/{source}.json)",ci(d["blocks_of_24"]["speedup"],2,4),
                     f"{min(block):.4f} – {max(block):.4f}", d["at_170"],d["at_175"]])
    return table(["同卡 BF16 对照","每 24 条成组重抽样 ×","连续 64 条的范围 ×",
                  "单条 ≥1.70× 数","单条 ≥1.75× 数"],rows)


def exc():
    rows=[]
    for key,n in [("chain44all",384),("chain-extra44",832)]:
        d=load(key)
        assert d["n"]==n
        for title,group in [("全部","all"),("FP8 混合","fp8"),("FP16 保护","fp16")]:
            a=d["summary"][group]
            peak=a["peak"]
            rows.append([f"[{n} 条](evidence/{key}.json) · {title}", f'{a["n"]:,}',
                         *[f"{v*100:.4f}%" for v in (a["global_l2"],a["median"],a["p95"],peak["l2"])],
                         a["at_least_one_percent"],f'{peak["index"]} / {peak["layer"]} / {peak["context"]//1024}K'])
    return table(["集合与派发","层块数","合并 L2","中位数","P95","最大","≥1% 数","最差编号 / 层 / KV"],rows)


def step_stats():
    d=load("times55")
    rows=[]
    names={"first":"首次图重放","next15":"后 15 次","middle":"中间 80 次","last31":"最后 31 次",
           "replay":"图内事件区间合计","gaps":"126 个图间间隔合计","span":"设备首尾跨度",
           "decode":"请求 Decode","pre_watts":"Prefill 末段功率 W","pre_mhz":"Prefill 末段频率 MHz",
           "decode_watts":"Decode 功率 W","decode_mhz":"Decode 频率 MHz","decode_deg_c":"Decode 温度 °C"}
    for k,title in names.items():
        x=d["stats"][k]
        lo,hi=x["ci"]
        rows.append([title,*[number(x[key],3) for key in ("frozen","candidate")],
                     f'{number(x["diff"],3)} [{number(lo,3)}, {number(hi,3)}]'])
    return table(["诊断项，默认 ms","冻结","R44","R44 减冻结"],rows)


def comparisons():
    out=[]
    for n,v in load("decode55").items():
        name={"main_previous":"5 号卡对 R30","main_matched":"5 号卡对 FP16 双缓冲",
              "main_frozen":"5 号卡对冻结前测","paired3":"3 号卡对冻结交替",
              "paired5":"5 号卡对冻结交替","buffer":"2 号卡对 FP8 双缓冲",
              "extra":"6 号卡对冻结留出集"}[n]
        def fmt(k):
            p=v.get(k)
            return "—" if not p else f'{p["mean_extra_ms"]:.3f} ({p["n"]})'
        out.append([name,*[fmt(k) for k in ("all","identical","different","earlier","later")]])
    return table(["额外 Decode ms（条数）","全部","生成相同","生成不同","R44 在前","R44 在后"],out)


def main_table():
    keys=["bf16","frozen","previous","matched"]
    return section("1. 主对照 · 384 条","stage44",
        "官方与冻结 W8A8 分别启动。其余三路同进程按六种次序各 64 组轮转。R30 为起点三层保护版。"
        "R44 对 FP16 双缓冲的差额包括 FP8 和缓冲级数两部分，严格控制级数的独立收益见第 2 节。"
        " [逐请求核验](evidence/proof-stage44.json)",
        [("candidate",k) for k in keys],quantiles=True)

def joint_error():
    data=load("joint56")
    names={"matched":"FP16 双缓冲", "frozen":"冻结 FP16 PV", "r44":"R44", "r51":"R51"}
    rows=[]
    for pair,v in data["active"].items():
        label=" 相对 ".join(names[x] for x in pair.split("_vs_"))
        assert v["n"]==384*135
        peak=v["peak"]
        row=[label, f'{v["n"]:,}', *[f'{v[k]*100:.5f}%' for k in ("global_l2","median","p95")],
             f'{peak["l2"]*100:.5f}%', f'{peak["index"]} / {peak["layer"]} / {peak["context"]//1024}K',
             v["at_least_one_percent"]]
        rows.append(row)
    return table(["候选相对参考","层块","合并 L2","中位","P95","最大","题 / 层 / 总 KV","≥1%"],rows)


def retrieval(key,subset):
    group=load(key)["stats"][subset]
    labels={**ARM,"q128":"最后 128 行用 FP16","q8192":"最后一块全 FP16"}
    if key=="single83":
        labels["candidate"]="R44 三层保护"
    vals,delta,by_style=[],[],[]
    for name,arm in group["arms"].items():
        info=arm["detail"]
        assert info["misses"]==8*group["n"]-sum(info["by_band"])
        vals.append([labels[name],*[ci(arm[k]) for k in ("exact","field","unordered")],
                     f'{round(arm["exact"]["mean"]*group["n"]/100)}/{group["n"]}',info["length_not_8"]])
    for name,x in group["delta_pp"].items():
        pair=" − ".join(labels[a] for a in name.split(" vs "))
        delta.append([pair,*[ci(x[k]) for k in ("exact","field","unordered")],
                      *[f'{x[k]["wins"]}/{x[k]["losses"]}' for k in ("exact","field")]])
        by_style.append([pair,*[f"{v[0]:+.2f} / {v[1]:+.2f}" for v in (x["by_template"][k] for k in ("row","chinese","xml"))]])
    return [table(["配置","检索全对 %","字段命中 %","无序命中 %","全对数","输出数量≠8"],vals),
            table(["差值，百分点","检索全对","字段命中","无序命中","全对胜/负","字段胜/负"],delta),
            table(["按文体的全对 / 字段差，百分点","英文 Row","中文","XML"],by_style)]


def extra_audits():
    twins=load("proof-twin61")
    return ["## 10. 固定相同的 Q、K、V 分解算法偏差",
            "[3 号卡同前向对照](evidence/joint56.json)复用阶段 384 条，不增加样本数。"
            "每次仅将冻结输出送入下一层。只纳入会用到 FP8 的 45 层 × 3 个块。"
            "本表能将浮点调度差异与实际 FP8 和保护策略的差异分开。"
            "这组是另一次完整执行，不能覆盖第 5 节已观察到的异常。",joint_error(),
            "## 11. 检索任务的额外复查",
            "192 条是主批和补充批已有题目的重放。768 条使用预先锁定的新随机种子，"
            "以相同模板和位置规则生成。每个问题 8 个字段，每个 4K 位置区间抽一个。"
            "全对要求顺序、数量和内容一致，字段命中也要求位置匹配。无序命中只作诊断。"
            "三种配置每题各跑一次，六种排列各占六分之一。每种文体内按问题成对重抽样 20,000 次，"
            "同题的字段一起抽取。以下批次未取时延。[口径](score57.py) · [输入签名](retrieval57.txt)",
            "### 同题复查，192 条 · [分项与汇总](evidence/ret57.json)",
            *retrieval("ret57","both"),
            "### 新题，768 条 · [分项与汇总](evidence/fresh57.json)",
            *retrieval("fresh57","fresh"),
            "### 只改最后一块指定行，192 条旧题 · [诊断](evidence/query62.json)",
            "同一前向计算出 FP8 和匹配的 FP16 输出，再按行覆盖，位于 O 投影之前。"
            "两条分支均参与执行，不能把这组结果作为可部署内核的时延。"
            "这是对已分析题目的定向复查，不参与 768 条新题的结论。",
            *retrieval("query62","both"),
            "## 12. 同一前向中两种缓冲深度的逐位对照",
            f'[诊断](evidence/proof-twin61.json)在同一张卡上交换主从，384 对请求、'
            f'{twins["layer_blocks"]:,} 个层块，其中 {twins["fp8_blocks"]:,} 个混合层块。'
            f'BF16 输出中有位差异的层块共 {len(twins["changes"]):,} 个。'
            f'两次完整生成的输出序列一致 {twins["same_tokens"]["previous"]}/384。'
            '同一前向内部的比较固定了当前层的真实输入。不同前向即使使用相同提示，也不保证每层隐藏态完全相同。']


def domain_table():
    z=load("domains72")
    rows=[]
    for name,data in (("HotpotQA","hotpot"),("SQuAD","squad"),("多字段检索","lookup")):
        block=z[data]
        for col,metric in enumerate(("全对率" if data=="lookup" else "EM",
                                     "字段命中率" if data=="lookup" else "F1")):
            pair=block["changes"]["candidate vs frozen"]
            rows.append([name,metric,block["n"],
                        *[ci(block["arms"][k],col) for k in ("frozen","candidate")],
                        ci(pair["delta_pp"],col),pair["gains"][col],pair["losses"][col]])
    return table(["任务","指标","题数","冻结 W8A8 %","R44 %","R44 分差，百分点","改善题数","退步题数"],rows,2)


def operator_routes():
    r=load("pairedop71")
    rows=[]
    for code,name in (("fp16_gather","MATE FP16 收页连续"),("fp16_paged","MATE FP16 分页"),
                      ("pv","R44，独立标定"),("pv_reuse","R44，复用 16K 的标定")):
        mode="recalibrate" if code=="pv" else "reuse"
        val=r[mode]["fp16_gather"]
        rows.append([name,ci(r["ms"][code],p=3),
                     ci(val["speed"],p=3) if code.startswith("pv") else "—",
                     ci(r[code+"_refinement_ms"],p=3) if code.startswith("pv") else "—"])
    return table(["路径","中位数 ms","相对收页 FP16 ×","补偿写页减旧写页 ms"],rows)


def operator_layers():
    d=load("layerstat68")
    rows=[]
    for k,g in {**d["by_context"],"all":d["all"]}.items():
        m=g["sum_ms"]
        name="合计" if k=="all" else str(int(k)//1024)+"K"
        rows.append([name,*[number(m[c],2) for c in ("fp16_gather","fp16_paged","matched","r44","r44_cold","r51")],
                     ci(g["vs_gather"]["r44"],p=3),number(g["vs_fastest"]["r44"],3),
                     f'{g["r44_fast_count"]}/{g["calls"]}'])
    return table(["总 KV","收页 FP16","分页 FP16","匹配浮点","R44","R44 重标","R51",
                  "收页时延 ÷ R44","逐层快者时延 ÷ R44","对快者 ≥1.2×"],rows)


def transition():
    names={"frozen":"冻结","matched":"FP16 双缓冲","r44":"R44",
           "r30":"起点 R30","double":"FP8 双缓冲"}
    rows=[]
    for key in ("transition55","transition65","depth65"):
        d=load(key)
        for pair,stats in d["pairs"].items():
            row=[f'[{d["board"]} 号卡，{d["n"]} 条](evidence/{key}.json)',
                 " 减 ".join(names[r] for r in pair.split(" vs "))]
            for stat in ("first8","rest119","all_graphs","decode"):
                v=stats[stat]
                a,b=v["ci"]
                row.append(f'{v["diff"]:+.3f} [{a:+.3f}, {b:+.3f}]')
            rows.append(row)
    return table(["诊断批次","时延差 ms","前 8 次图内","后 119 次图内","共 127 次图内","Decode 总时间"],
                 rows,2)


def replication():
    names={**ARM,"depth":"FP8 双缓冲 → 三缓冲"}
    studies={"post44":"后测","adj44":"同进程交替","paired3":"重新编译","cross44":"复测",
             "model51":"标定对照组","extra":"补充批复测"}
    rows=[]
    for key,v in load("replicate65").items():
        code,_,study=key.partition("-")
        r=v["scores"]["all"]
        rows.append([names[code],studies.get(study,"改变深度")," → ".join(v["boards"]),
                     f'{r["identical_tokens"]}/{r["n"]}',r["gain_em"],r["loss_em"],
                     r["secondary_changed"]])
    return table(["对照","实验","卡号","128 token 一致","EM 由错变对","由对变错","F1 或字段分变化题数"],rows,3)


def witness_rows():
    rows=[]
    notes=[]
    for title,label in (("7 号卡单题","short73"),("4 号卡同序","recheck73")):
        event=load(label)
        stats=load(label+"-cpu")["metrics"]
        for ctx in ("16384","24576","32768"):
            v=stats[ctx]
            def pct(pair):
                return number(v[pair]["l2"]*100,5)
            rows.append([title,int(ctx)//1024,number(event["older"][ctx]["l2"]*100,5),
                         pct("candidate vs frozen"),pct("matched vs frozen"),pct("candidate vs matched"),
                         pct("candidate vs reference"),pct("matched vs reference")])
        first=event["first_different_norm"]
        msg=(f"首个差异在 {first[0]//1024}K、第 {first[1]} 层" if first else "未观察到差值")
        tokens="相同" if event["same_tokens"] else "不同"
        notes.append(f"{title}与原记录对照，冻结输出的平方范数在 {event['different_norms']} / 192 个层块有差值，"
                     f"{msg}。第 212 题的 128 个输出 token 序列{tokens}。")
        if not event["short"]:
            d=event["scan_comparison"]
            seen=d["first_norm_difference"]["8192"]
            count=d["n"]-d["equal_norms"]
            notes.append(f"4 号卡的 {d['n']} 题中，{event['paired_sequences']} 题生成序列与原记录逐位一致。"
                         f"{d['equal_norms']} 题的 192 个冻结输出平方范数全相同，其中 {d['equal_norms_and_errors']} 题的误差平方和也全部相同，"
                         f"{d['equal_norms_and_tokens']} 题输出序列相同。其余 {count} 题中，{sum(seen.values())} 题在 8K 首次出现范数差异，"
                         f"这部分有 {seen['different_tokens']} 题的输出序列不同。首个 8K 块的 PV 全部用浮点。")
    runs=[load(k+"-cpu")["observed"] for k in ("short73","recheck73")]
    inputs=0
    pages=0
    outputs=0
    for ctx in ("16384","24576","32768"):
        a,b=[r[ctx] for r in runs]
        inputs+=int(all(a["inputs"][k]==b["inputs"][k] for k in ("q","k","v","q_scale","k_scale","v_scale")))
        pages+=int(a["inputs"]["page_ids"]!=b["inputs"]["page_ids"])
        outputs+=int(a["outputs"]==b["outputs"])
    notes.append(f"两次新采集相互比较，{inputs}/3 个长块的逻辑 Q、K、V 码值和尺度摘要相同，"
                 f"{pages}/3 个长块页号不同，{outputs}/3 个长块中冻结、匹配浮点、R44 的输出摘要各自跨次一致。")
    return [table(["复核","总 KV，K","初次 R44 对冻结","本次 R44 对冻结","本次匹配浮点对冻结",
                   "本次 R44 对匹配浮点","R44 对自身参考","匹配浮点对自身参考"],rows),
            " ".join(notes)]


def per_task():
    obj=load("stability75")
    tasks=[]
    titles={"hotpot":"HotpotQA","squad":"SQuAD","lookup":"多字段"}
    for run in obj["domains"].values():
        for k,z in run["tasks"].items():
            tasks.append([run["board"],titles[k],z["n"],ci(z["speed"],2,4),number(z["min"],4),
                          z["over170"],z["over175"],number(z["max_prefill_ms"],2)])
    columns=["卡","任务","题量","BF16 时延 ÷ R44","逐题最小","≥1.70","≥1.75","最长 Prefill，ms"]
    order=[]
    for k,r in obj["order"].items():
        size=r["cycle_size"]
        for window in (size,24 if size==6 else 26):
            order.append([r["cycles"]*size,window,number(r["r44_before_ms"][1],3),number(r["r44_after_ms"][1],3),
                          *[ci(r[str(window)],i,3) for i in range(3)]])
    labels=["题量","每组题数","先跑的 Decode","后跑的 Decode","Prefill","Decode","整请求"]
    return [table(columns,tasks,2),
            "下表为 5 号卡 R44 减 R30 的净时差，单位 ms。前两项 Decode 是按 R44 比 R30 先跑或后跑分组的均值。"
            "最后三列保留各次序，在同一连续区间内整体抽取，20,000 次配对重抽样。"
            "384 条三路轮换的最小周期为 6，832 条两路轮换为 2。另按接近 24 且整除题量的完整周期分组。"
            "周期越长，允许相邻请求之间有越长的时间相关性，但可供重抽的组数也更少。"
            "这是稳定性检查，正式的按任务分层区间见第 1 和 18 节。",
            table(labels,order)]


def supplement():
    evidence=load("held79")
    rows=[]
    labels={"hotpot":"HotpotQA","squad":"SQuAD","lookup":"检索"}
    for domain,g in evidence["domains"].items():
        for i,k in enumerate(("EM","字段命中" if domain=="lookup" else "F1")):
            rows.append([labels[domain]+" "+k,g["n"],
                         *[number(g["arms"][name]["mean"][i],2) for name in ("frozen","r44","budget")],
                         *[ci(g["delta"][label],i) for label in ("r44 vs frozen","budget vs frozen","budget vs r44")]])
    m=evidence["macro"]
    rows.append(["三任务宏平均 EM",evidence["n"],
                 *[number(m["arms"][name]["mean"],2) for name in ("frozen","r44","budget")],
                 *[ci(m["delta"][label]) for label in ("r44 vs frozen","budget vs frozen","budget vs r44")]])
    return table(["指标","题数","冻结","R44","R51","R44 减冻结","R51 减冻结","R51 减 R44"],rows)


def miss_types(name):
    obj=load("miss80-"+name)
    arm={"budget":"R51","matched":"匹配 FP16","r44":"R44","frozen":"冻结"}
    classes,paired=[],[]
    for k,title in (("row","英文 Row"),("chinese","中文"),("xml","XML")):
        group=obj["templates"][k]
        for entry in ("frozen",obj["labels"][1],"r44"):
            a=group["arms"][entry]
            classes.append([title,arm[entry],*a["counts"],f'{a["total_ordered"]}/{8*a["n"]}'])
        for key,z in group["deltas"].items():
            left,right=[arm[j] for j in key.split(" vs ")]
            row=z["from_reference_to_candidate"][0]
            paired.append([title,left+" 减 "+right,ci(z["delta_pp"],0),ci(z["delta_pp"],1),
                           f'{z["wins"]}/{z["losses"]}'," / ".join(map(str,row[1:]))])
    return [table(["模板","配置","全对","错一项","错多项","纯乱序","数量错","按位命中"],classes,2),
            table(["模板","比较","全对差，百分点","字段差，百分点","转对 / 转错","转错的四类题数"],paired,2)]


def bracket_rows():
    z=load("isolate82")
    names={"before":"R30 第一次","candidate":"R44","after":"R30 第二次"}
    rows=[[names[k],*[ci(v,i,3) for i in range(3)]] for k,v in z["arms"].items()]
    times=table(["配置","Prefill ms","Decode ms","整请求 ms"],rows)
    delta=[]
    for k,c in z["comparisons"].items():
        a,b=k.split(" vs ")
        delta.append([names[a]+" 减 "+names[b],*[ci(c["delta"],i,3) for i in range(3)],c["same_tokens"]])
    delta.append(["R44 减两次 R30 的均值",*[ci(z["diff_to_bracket"],i,3) for i in range(3)],"—"])
    return [times,table(["比较","Prefill 差值 ms","Decode 差值 ms","整请求差值 ms","完全相同的序列数"],delta)]


def report():
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    parts=["# S5000 R44 实测表",
           "由 [report44.py](report44.py) 从锁定的请求统计生成。"
           "[结论和限制](RESULT_R44.md) · [技术分析](TECHNICAL_R44.md) · [冷启动和复核](HANDOFF_R44.md)",
           "Qwen3-30B-A3B-Instruct-2507，单张 S5000，TP=1，32,768 输入，128 输出，8192 分块，页长 64，并发 1。"
           "四次 Prefill，FULL_DECODE_ONLY 模式重放 127 次 Decode 图。关闭前缀复用和性能探针。"
           "贪心生成至 128 个 token。只在评分时将输出截在首个结束符以前。"
           "预热行不进入任何统计。Prefill 从首次调度计到首 token，Decode 从首 token 计到末 token，"
           "整请求还包括其余引擎开销。",
           "所有配置沿用 vLLM-MUSA 0.28.0、PyTorch 2.11.0.post2+musa5.2.0。"
           "官方 BF16 使用镜像自带的 Triton 3.2.0，冻结与研究 W8A8 使用相同的 FlagTree 覆盖包，运行时报告 Triton 3.6.0。",
           "均值后为 95% 区间。用 [stage35.py](stage35.py) 在任务域内按相同提示配对重抽样 20,000 次。"
           "加速比为基准平均时延除以候选平均时延。节省时间取基准减候选，分差为候选减基准。"
           "表中精度区间按题抽样，不能把同一题的 8 个字段当作 8 条独立请求。"
           "各区间只表达对应组内的变异，未对多重比较校正。不因区间跨零就宣布等效。",
           "HotpotQA、SQuAD 用[完整回答评分](qa.py)。去标点、英文冠词和多余空白，"
           "从合法参考中分别取最佳 EM 和词级 F1。检索报告八项全对和字段命中率。宏 EM 是三类 EM 的等权均值。"
           "全表只给冻结自研 W8A8 这一量化对照，不标称厂商原生 W8A8。"]
    parts+=main_table()
    order=[("double","matched"),("candidate","double"),("candidate","matched"),("candidate","bf16"),("candidate","frozen")]
    parts+=section("2. 固定调度与独立复测 · 384 条","cross44",
        "后三路同进程交错。前两行差分分别只改 PV 格式路径、只改 FP8 的预取级数。三路写页器、动态物理 KV 和 Decode 一致。"
        "本组 BF16 与冻结对照在三路实测之后独立运行。"
        "[三路证据](evidence/proof-same52.json) · [独立三路统计](evidence/same52-summary.json)。"
        "早前的中断批次[整体不计](evidence/fault52.json)。",order)
    parts+=section("3. 前后漂移与持续性","post44",
        "复用第 1 节的研究三路，只将独立 BF16 和冻结 W8A8 替换为同卡后测。"
        "这张表用来判断基线漂移的影响，不将重复数据记成新的独立样本。",
        [("candidate","bf16"),("candidate","frozen")],score=False)
    parts+=["[连续成组重抽样](stability44.py)将相邻 24 条作为一个抽样单位。"
            "连续 64 条一列按原顺序取六段的最小和最大比值。单请求达标数的分母均为 384。"
            "这些检查无法消除不同进程间的硬件状态差异。",blocks()]
    parts+=section("4. 补充留出验证 · 832 条","extra44",
        "先锁定 [832 条输入](extended44.txt)，再独立运行冻结 W8A8、R44 和官方 BF16。"
        "包括 320 条 HotpotQA、416 条 SQuAD 和 96 条检索。与主表的任务比例不同，"
        "不合并计算加速比。[派发证据](evidence/proof-extra44.json)",
        [("candidate","bf16"),("candidate","frozen")])
    parts+=["## 5. 两个误差口径",
            "同合同 PyTorch 参考逐项检查 [192 个层块](evidence/alltest44.json) 的全量输出。"
            "混合和保护两路均使用相同的物理缓存、尺度、舍入和保护策略，见[技术说明](TECHNICAL_R44.md)。"
            "下表只度量相对冻结浮点 PV 的算法偏差。在每个层块固定上游输入，输出仍由冻结路径传给下一层。"
            "合并 L2 先按元素汇总误差平方和及参考平方和，再取比值的平方根。其余列对层块等权。"
            "保护段保留新调度下的数值舍入差异。",exc()]
    for title,key in [("6. 同进程交替复测","adj44"),("7. 重新编译后复跑","paired3")]:
        parts+=section(title+" · 384 条",key,
             "冻结和 R44 使用同一引擎、同一张卡，AB 和 BA 各 192 对。"
             f"[调用与二进制](evidence/proof-{key}.json)",
             [("candidate","frozen")],base="frozen")
    parts+=["## 8. Decode 诊断",
            "[按输出和运行顺序分组](evidence/decode55.json)。本节正数代表 R44 多用时间。"
            "按最终生成结果分组会引入选择偏差，只供定位，正式指标始终使用全部样本。",comparisons(),
            "[额外的 64 对事件记录](evidence/times55.json)来自 3 号卡，同一引擎交替，"
            "每两对作为一个抽样单位，20,000 次配对重抽样。"
            "使用图重放前后各一枚事件和主机独立采样，第一步到最后一步的设备跨度包括图间等待。"
            "功率、温度与频率是板卡采样窗口的均值，不能解释成某个算子的独立功耗。"
            "本批次不参与任何正式速度或任务精度统计。",step_stats()]
    parts+=section("9. 单独研究选项 R51 · 384 条","model51",
        "R51 使用前缀范围留一位指数余量，矩阵核与 R44 相同。"
        "同进程三路交错，不替换主表 R44，不用补充集选择参数。"
        "[标定与派发](evidence/proof-model51.json)",
        [("budget","r44"),("budget","matched")],base=None)
    parts+=extra_audits()
    parts+=section("13. 锁定 R51 后的 832 条交替复验","hold64",
        "6 号卡。R51 与 R44 同一进程，AB、BA 各 416 次。官方 BF16 和冻结 W8A8 使用第 4 节同卡数据。"
        "题目与第 4 节相同。对照 R44 的再次生成不计为新样本。"
        "此轮只改动首段幅值规则。原始 384 条上的 R51 表现曾用于决定是否追加验证。"
        "[核验](evidence/proof-hold64.json)",
        [("budget",k) for k in ("bf16","frozen","r44")])
    parts+=["## 14. R51、R44 与冻结 W8A8 在同一批 768 道检索新题上的复验",
            "4 号卡单独启动 R51，沿用第 11 节完整的同卡 R44 与冻结对照。768 题全部从头生成，未更改幅度上限和保护层。"
            "此批共用第 11 节新题，样本数不能相加。另两次三路运行在 [2 号卡](evidence/fault76.json) 和 [7 号卡](evidence/fault83.json) 中断，均整组剔除。独立进程间仅比较质量，不比较时延。[派发与评分](evidence/single83.json)",
            *retrieval("single83","fresh")]
    parts+=["## 15. 相同配置跨次运行的输出一致性",
            "前 12 行以第 1 节对应配置作参照。补充集以第 4 节为参照。仅最后一行改变缓冲级数，"
            "比较第 2 节的双缓冲与三缓冲。表中各项逐题核对输入、全长输出摘要、EM 和第二个指标。"
            "问答的第二个指标是 F1，检索是字段命中率。生成一致要求全部 128 个 token 一致，"
            "评分只看首个结束符前的内容。跨卡仅比较输出，不对跨卡时延作差。"
            "[重算脚本](replicate65.py) · [分项](evidence/replicate65.json)",replication()]
    parts+=["## 16. Prefill 结束后的前几次 Decode 图重放",
            "先在第 8 节的 64 对里观察到前 8 次图重放的时差，随后按这个位置固定分组。"
            "另取主批的前 96 个输入，两次独立启动各自执行三路轮转。"
            "三个批次均额外插入计时事件，不能作为正式性能数据。"
            "64 条按每两条合组，96 条按每六条合组以保留次序平衡。重抽 20,000 次给出 95% 区间。"
            "各项为前者减后者，正数表示前者更慢。整段 Decode 包含图间间隔等开销。"
            "[按请求重算](transition65.py) · [原三路派发](evidence/proof-transition65.json) · "
            "[双缓冲对照派发](evidence/proof-depth65.json)",transition()]
    parts+=["## 17. 真实 32K 请求全层单算子复核",
            "一条真实请求，层层取出 RoPE 后的同源输入。每次都是 8K 个新查询。两套 MATE 路径包含本次写页，"
            "收页连续路径包含全量 K/V 收集。低比特包含定标、写页、暂存和输出。"
            "R44 和 R51 仅在 16K 标定一次，后两个长度计入标定表的复用成本。R44 重标指在 24K、32K 也重新计算。"
            "第一块以及第 4、14、45 层实际执行匹配浮点 PV。保护层不重复计时，按其同一条路径填入各配置。",
            "独立写页包含对 FP32 商的余数修正。192 个层块已确认与整模写页及两套精度合同的输出摘要一致。"
            "旧入口的舍入差异见[技术说明](TECHNICAL_R44.md)。",
            operator_layers(),
            "时间单位为 ms。每个层块预热 6 轮后交错计时 60 轮，每项为各层中位数之和。"
            "加速比用厂商时延除以候选时延。逐层快者逐行取两种 MATE 路径的较小值后求和。"
            "区间在各层内部将相邻的正、反两轮成对重抽样 20,000 次，仅描述这份固定输入的计时波动。"
            "不将独立重放的时长和当作整模墙钟。"
            "[修正后统计](evidence/layerstat68.json) · [原始数据](evidence/layers68.json) · [重算](layerstat66.py) · "
            "[旧入口及单独 CPU 参考](evidence/layerstat66.json)",
            "### 6 号卡第 47 层 32K 尾块的独立交叉复核",
            "在同一张卡上保留旧入口为对照。108 次轮换，按正反两轮成对抽样。"
            "最后一列为整个算子时延之差，不是单独写页器的核时间。"
            "[放行数据](evidence/route71.json) · [统计](evidence/pairedop71.json)",operator_routes()]
    parts+=section("18. 在补充集上对起点 R30 再次配对","origin70",
            "与第 4 节的题目相同，换回第 1 节的物理卡，R30、R44 同进程交替运行 832 对。"
            "每个顺序各 416 对。未记录逐步事件，未打开 profiler。只有本节的同卡两臂可以直接相减。"
            "[派发与输入核验](evidence/proof-origin70.json)",[("candidate","previous")],base="previous")
    parts+=["## 19. 去重后的分任务成绩",
            "此表是补充分析。共 1,984 条不同输入。每一题只比较同一张卡上的生成。"
            "两种问答各取第 1 节与第 4 节首次运行的题目。检索采用 4 号卡上的 192 条复查与 768 条新题，"
            "不再计入此前的重复运行。每类任务单独统计，按原批次分层，检索再按模板分层。"
            "95% 区间保留原分组样本数，20,000 次配对重抽样。"
            "汇总中包括已观察的开发题，独立验证仍以分批数据为准。没有跨卡合并时延。"
            "[分层评分代码](domains72.py) · [逐组结果](evidence/domains72.json)",domain_table()]
    parts+=["## 20. 第 212 题第 16 层的全量重查",
            "初次逐层扫描有两个层块超过 1%。本次从同一输入提示出发，分别单题和按原 336 题相同次序运行，"
            "始终让冻结路径的原始输出进入下一层。第 16 层先按原流程计算冻结和 R44，再留存同一份 QKV，"
            "另算匹配浮点 PV。离线用独立 CPU PyTorch 参考逐个重算 32 个头的全部输出。"
            "这些运行未用于任何时延指标。表内为相对 L2 的百分数，参考放在比较项右侧。",
            *witness_rows(),
            "初次没有保存当时的原始 QKV。冻结输出平方范数相同也不是输入逐位相同的充分条件，"
            "不能用新一轮的结果替换原来的观测或据此断定根因。"
            "[单题](evidence/short73.json) · [同序](evidence/recheck73.json) · "
            "[单题逐头对照](evidence/short73-cpu.json) · [同序逐头对照](evidence/recheck73-cpu.json) · "
            "[采集与重算](witness73.py)"]
    parts+=["## 21. 分任务稳定性和执行次序",
            "按第 1、2、4、22 节分别重算。保留原始输入、全部请求和运行顺序。三次 384 条使用相同问题。"
            "加速比是各组整请求时延均值之比，95% 区间在每行按提示配对重抽样 20,000 次。"
            "逐题最小和阈值达标次数直接使用该题的两次实测时延相除。"
            "最长 Prefill 取该组 R44 的最大值。描述已测样本，不能保证任意负载下的下限。"
            "[计算](stability75.py) · [数值](evidence/stability75.json)",*per_task()]
    parts+=section("22. 交接流程整模复跑 · 每个配置单独启动","solo77",
        "沿用第 7 节独立重编的库和同卡单测。3 号卡三个相互独立的临时容器依次运行官方 BF16、"
        "R44 和冻结 W8A8。每进程四次预热后自然生成主批 384 题，不在一次前向内增加其他 Attention，"
        "也不在请求间切换计算路径。每一组题只算一次。"
        "[单测](evidence/replica44-op.json) · [派发](evidence/proof-solo77.json) · "
        "[服务器直接统计](evidence/solo77host.json)",[("candidate","bf16"),("candidate","frozen")])
    parts+=section("23. 在另一张板卡上复核格式收益 · 384 条","same78",
        "保留第 2 节相同的题目和全部六种执行顺序。重新做同卡单测，用相同双缓冲的 FP16 与 FP8 对照，"
        "再以增加一级缓冲的 FP8 为对照。该组不与别处的 BF16 计时相除，也不增加独立题目数。"
        "[单测](evidence/op78.json) · [核验](evidence/proof-same78.json)",
        [("double","matched"),("candidate","double"),("candidate","matched")],base=None)
    parts+=["## 24. 两套标定与冻结 W8A8 的补充分数",
            "只统计第 13 节和第 14 节的 1,600 条不同输入。每题均在同一张物理卡上比较三臂，"
            "6 号卡的冻结对照独立启动，4 号卡的 R51 独立启动。"
            "分数为百分制，差值为百分点。按原批次、任务和检索模板分层，配对重抽样 20,000 次。"
            "宏平均对三种任务等权。此汇总在已见第 13 节结果后追加，仅作描述，不作为预先设定的等效性检验。"
            "不同于第 19 节，本表不纳入主批，检索新题使用第 14 节的同卡对照。"
            "[逐题汇总程序](held79.py) · [统计与输入来源](evidence/held79.json)",supplement()]
    parts+=["## 25. 为什么按字段接近，全对题数仍可能下降",
            "每个模板 256 道新题。先从首个结束符前抽取六位数。若数量不为 8，归入数量错。"
            "数量正确且八个值都找全但顺序有误，归为纯乱序。其余答错的题按位置分成错一项和错多项。"
            "每题只落一类。按位命中使用原有的八个目标位置，包括输出数量不对的题。",
            "转对、转错均从比较右侧到左侧。转错的四类题数依次为错一项、错多项、纯乱序、数量错。"
            "按题配对重抽样 20,000 次。先观察整组差异再拆模板，区间没有校正多重比较，只用于定位。",
            "### 4 号卡，主候选与同调度浮点",
            "[新题统计](evidence/miss80-fresh57.json) · [192 题原题统计](evidence/miss80-ret57.json) · "
            "[分类逻辑](retrieval80.py)",*miss_types("fresh57"),
            "### 4 号卡，主候选与逐通道调整幅度的版本",
            "R51 单独启动，与同卡第 11 节的 768 题按输入摘要匹配。"
            "[新题统计](evidence/miss80-single83.json)",*miss_types("single83")]
    parts+=["## 26. 相同卡上独立启动 R30、R44、R30",
            "5 号卡分三个连续进程。每次只加载一套研究配置，4 次预热后对主批 384 题做自然生成。"
            "本节每行按提示配对，分任务重抽样 20,000 次。正值表示前者更慢。"
            "两次 R30 按题求均值后再与 R44 配对。重复运行不增加独立题数，前后差可用于检查进程间时延漂移。"
            "这里每个配置只启动一次或两次，按题计算的区间不含重新启动引擎的不确定性。"
            "[整组数据和派发记录](evidence/isolate82.json) · [验证器](isolate82.py)",
            *bracket_rows()]
    return "\n\n".join(parts)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opt=parser.parse_args()
    path=ROOT/"STAGE_R44.md"
    text=report()
    if opt.check:
        assert path.read_text(encoding="utf8")==text, "stale or manually edited output"
    else:
        path.write_bytes(text.encode())
    print("OK",path.name,len(text.splitlines()),"lines")
