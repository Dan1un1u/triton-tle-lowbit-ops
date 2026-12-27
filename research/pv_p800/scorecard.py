"""Rebuild a Chinese scorecard using only anonymized measurements."""
import argparse
from pathlib import Path

from verify_public import verify, read, ROOT

CONTROL={"bf16":"官方 BF16","w8a8":"原生 W8A8","frozen":"冻结自研 †"}
TASKS=("hotpot","squad","lookup")
COLUMNS=("prefill_s","decode_s","wall_s")


def table(out, header, rows):
    def row(seq):
        assert len(seq)==len(header)
        return "| "+" | ".join(map(str,seq))+" |"
    out.extend(["",row(header),row(["---"]+["---:"]*(len(header)-1))])
    out.extend(row(r) for r in rows)
    out.append("")


def report(folder):
    fixed=read(folder/"stage_fixed.json")
    stage=read(folder/"stage.json")
    arms=stage["arms"]
    evidence=fixed["evidence"]
    labels={k:CONTROL.get(k,f"`{k}`") for k in arms}
    assert list(arms)==list(fixed["summary"]) and tuple(stage["columns"])==COLUMNS
    out=["# P800 混合 PV 的消融与归因","",
         "本页固定早期调度，便于复核单个优化。最新短块和解码调度见[独立请求结果](prefix_study/RESULTS.md)及[首块逐层追踪](prefix_study/ATTENTION.md)。","",
         "[结论与解释](REPORT.md) · [复跑入口](README.md) · [逐轮记录](EXPERIMENTS.md)","",
         "Qwen3-30B-A3B-Instruct-2507，单张 P800，TP 和并发均为 1。32,768 输入，128 输出，"
         "每块 8,192，物理页长 128。关闭前缀缓存和 XProfiler。vLLM 采用 `FULL_DECODE_ONLY`，"
         "四块 Prefill 在整图外执行，Decode 每请求重放 127 次。各配置的正式计时使用同一张板，设备指纹为 "
         f"`{fixed['board']}`。时间单位为秒，倍数以实测 BF16 的对应阶段为分子。",
         "",
         "## 固定轨迹","",
         "官方配置各九次取中位数。自研配置各自单独启动，取九对专家路由 A/B 中的 `medians_s.candidate`。"
         "不同 Attention 配方在不同运行目录中测量。每个量各自取中位数，整请求另含框架开销。"]
    header=["配置","Prefill","Decode","整请求","Prefill 倍数","Decode 倍数","整请求倍数"]
    times=lambda seq: [f"{v:.5f}" for v in seq]
    ratios=lambda seq:[f"{v:.3f}×" for v in seq]
    rows=[]
    for name,arm in fixed["summary"].items():
        sec=arm["seconds"]
        assert all(evidence[name]["formal"]["n"]==9 for name in arms)
        rows.append([labels[name],*times(sec[k] for k in COLUMNS),
                     *ratios(arm["vs_bf16"][k] for k in COLUMNS)])
    table(out,header,rows)
    serial=read(folder/"serial.json")["comparison"]["arms"]
    out.extend(["## 调换测量顺序后的固定轨迹","",
        "先正序、再逆序重新启动六套配置。每个位置独立准备、编译、计时，正序和逆序分别报告每个阶段的中位数。"
        "合并值只对两个中位数等权平均，再用 BF16 的合并时延除以相应时延。首次测量单独保留在上表。"])
    rows=[]
    for key,arm in serial.items():
        assert key in labels
        for order,caption in (("forward","正序"),("reverse","逆序")):
            pos=arm["positions"][int(order=="reverse")]+1
            m=arm[order]
            rows.append([labels[key],f"{caption} {pos}",*times(m[k] for k in COLUMNS),
                         *ratios(serial["bf16"][order][k]/m[k] for k in COLUMNS)])
    table(out,[header[0],"顺序和位置",*header[1:]],rows)
    table(out,["两次合并",*header[1:]],[[labels[key],*times(arm["midpoint"][k] for k in COLUMNS),
          *ratios(arm["vs_bf16"][k] for k in COLUMNS)] for key,arm in serial.items()])
    out.extend(["[流程与限制](EXPERIMENTS.md#trial-116) · [独立复测数据](evidence/serial.json)",""])
    out.extend(["## 384 题自然生成","",
        "下表取同一组输入的算术平均。加速比为两组平均时间之比。保留形状首次编译及慢请求，"
        "不剔除异常题。区间为 20,000 次按分片与任务分层、按同一输入配对的 95% 自举区间，"
        "衡量这批请求的抽样波动，不能消除不同时段的设备漂移。"])
    rows=[]
    for name,arm in arms.items():
        m=arm["means"]
        span="—"
        if name!="bf16":
            lo,hi=stage["paired"][name+"_vs_bf16"]["wall_s"]["ci95"]
            span=f"{lo:.3f}–{hi:.3f}×"
        rows.append([labels[name],*times(m),
                     *ratios(b/a for b,a in zip(arms["bf16"]["means"],m)),span,
                     f'{arm["p95"][2]:.3f}'])
    table(out,header+["整请求区间","整请求 P95"],rows)
    out.extend(["† 冻结自研的固定轨迹可以计时。自然生成在原加载流程下出现数值异常，"
        "384 题均未答对，并在中途遇到内存不足。保留前四片，在新进程重测后两片，重合题只计一次。"
        "该行供诊断。加载修复、短段处理、非整数保护和混合 PV 均影响整模，绝不能把整模差值全归给整数 PV。","",
        "## 相同输入的下游表现","",
        "沿用天垓 384 题的顺序和评分器。前三列分别为严格答对题数，宏平均是三项正确率的等权平均。"
        "比较区间以原生 W8A8 为零点，单位是百分点。最后三列是辅助指标。"])
    rows=[]
    for name,arm in arms.items():
        q=arm["quality"]
        gap="—"
        if name not in ("bf16","w8a8"):
            info=stage["paired"][name+"_vs_w8a8"]["macro"]
            low,high=info["ci95"]
            gap=f'{info["delta"]*100:+.2f} ［{low*100:+.2f}, {high*100:+.2f}］'
        pct=lambda x:f"{x:.2%}"
        rows.append([labels[name],*[q[k]["exact"] for k in TASKS],arm["exact"],pct(arm["macro"]),gap,
                     pct(q["hotpot"]["token_f1"]),pct(q["squad"]["token_f1"]),pct(q["lookup"]["fields"])])
    table(out,["配置","Hotpot /192","SQuAD /96","检索 /96","合计 /384","宏平均","与 W8A8 差值和 95% 区间",
               "Hotpot F1","SQuAD F1","检索字段"],rows)
    out.extend(["各配方用同一批题，不能把多次观察后最高的单项分数当作独立泛化证明。"
        "未预设非劣界，区间跨零也不能用来证明等效。","",
        "## 完整 Attention 的独立对照","",
        "以同张卡厂商 FP16 为分子。第 0 层四块按完整请求顺序放到一张设备图，"
        "每块独立时间与四块联合图独立测量。包括查询准备、KV 写入、读页、低比特转换、"
        "主核、归并和已确定计划的数值重算。CPU 读取保护标记和动态制订修复计划另在整模中计入。"
        "每块新增 8K 查询。列头为当时总 KV，块内为加速倍数，最后两列为第 47 层 32K 的绝对时延。"])
    rows=[]
    for name in arms:
        if name in CONTROL:
            continue
        a=evidence[name]["four-0"]
        b=evidence[name]["tail-47"]["by_context"]["32768"]
        blocks=[a["by_context"][str(k*8192)] for k in range(1,5)]
        rows.append([labels[name],*ratios(x["relative"]["fp16"] for x in blocks+[a["aggregate"],b]),
                     f'{b["ms"]["fp16"]:.3f}',f'{b["ms"]["custom"]:.3f}'])
    table(out,["配置","8K","16K","24K","32K","四块联合","末层尾块","FP16 ms","自研 ms"],rows)
    out.extend(["## 生产快照的 K640 回放","",
        "保留两个槽位的独立对照，单位 ms。左列的对照是冻结 K640，已经采用 INT8 QK 和浮点 PV。"
        "主核只计两次长段发射。收尾列另含风险检查、归一化和预先确定的保护重算。"
        "均为九次设备图中位数，未计前置写页和主机选行。与上表同卡厂商 FP16 的比较分开解释。"
        "下表的槽位为实机输入的编号，144 对应最后一块第 0 层，191 对应第 47 层。"])
    rows=[]
    for name in arms:
        if name in CONTROL or name.endswith("0"):
            continue
        for slot in ("144","191"):
            item=evidence[name]["tail"][slot]
            clocks=item["timing"]
            durations=[clocks[k]["ms"] for k in ("stock_main","candidate_main","stock_finish","candidate_finish")]
            rows.append([labels[name],slot,*(f"{x:.4f}" for x in durations),item["fallback_tiles"],
                         item["candidate_fallback_tiles"],f'{item["pytorch"]["l2"]:.5%}'])
    table(out,["配置","槽位","冻结主核","候选主核","冻结含收尾","候选含收尾","冻结重算块","候选重算块","同合同 L2"],rows)
    out.extend(["## 输出误差与整数覆盖","",
        "两份生产快照取槽 144 与 191。另在固定输入的 4 × 48 层完整输出上用同尺度、同编码、同保护和同舍入"
        "的 PyTorch 复算实现误差。整数覆盖按保护和重算后仍保留整数 PV 的有效因果配对数计算。"
        "长段仅含 24K、32K，整次 Prefill 另计 8K 和 16K。分母包含 48 层和 32 个查询头。"
        "这些比例描述有效配对，不是运行时间占比，也不含 Decode。"
        "另一路影子实验在候选运行时对相同输入加算纯浮点 PV，逐题、逐层测量算法误差，共 384 × 96 份，"
        "不将这些复算计入速度。最大值按单层完整输出统计，分头偏差单列在证据中。"])
    stack=read(folder/"full_layers.json")
    rows=[]
    for name,arm in arms.items():
        if name in CONTROL or name.endswith("0"):
            continue
        x=stack[name]
        n_pairs=sum(g["surviving_pairs"] for g in x["requested_payload"].values())
        visible=sum(g["visible_pairs"] for g in x["requested_payload"].values())
        all_pairs=48 * 32 * (32768 * 32769 // 2)
        assert 0 <= n_pairs <= visible == all_pairs - 48 * 32 * (16384 * 16385 // 2)
        fraction=n_pairs / visible
        max_impl=max(g["max_impl"] for g in x["totals"].values())
        db=read(folder/f"shadow-{name}.json")
        y=db["all"]
        slots=evidence[name]["tail"]
        assert all(t["verified_full_writes"] for t in slots.values())
        err=lambda v:f"{v:.5%}"
        rows.append([labels[name],err(slots["144"]["pytorch"]["l2"]),err(slots["191"]["pytorch"]["l2"]),
                     err(max_impl),f"{fraction:.2%}",f"{n_pairs/all_pairs:.2%}",err(y["pooled_l2"]),err(y["max_l2"]),
                     y["over_budget"],db["identical_output_digests"]])
    table(out,["配置","144 实现","191 实现","192 份最差实现","长段整数覆盖","整次 Prefill 覆盖","PV 合并","PV 最差","PV ≥1% 份数",
             "影子与计时输出相同 /384"],rows)
    out.extend(["尾缀 `0` 表示零整数区间的控制。未计时的影子和三题全层抽检在独立开发卡进行。"
       "按相同 K640 二进制、配置和题目输入配对，计时轨迹与精度捕获各自用独立的引擎。输出摘要相同的数量只反映两次完整生成的一致程度。"
       "影子实验中一对算法的比较始终固定同一层的实际操作数，不跨引擎直接比较两份不同生成轨迹的张量。","",
       "[固定轨迹数据](evidence/stage_fixed.json) · [自然生成数据](evidence/stage.json) · "
       "[逐题摘要](evidence/stage_ledger.json) · [全层复核](evidence/full_layers.json) · [生成脚本](scorecard.py)"])
    out.extend(["","## 验收边界与复核设备","",
        "尾块按 8K 新查询、32K 总 KV 计时，取第 0 层和第 47 层较小的加速比。"
        "设备图用事件计时，主机边界包含提交和等待。四块合计按第 0 层完整图。"
        "首个 8K 属于无历史输入，单独列示。每项单算子目标均以同卡 FP16 计。"])
    eligible=[k for k in arms if k not in CONTROL and not k.endswith("0")]
    rows=[]
    for name in eligible:
        pack=evidence[name]
        a=pack["four-0"]
        b=pack["tail-47"]["by_context"]["32768"]
        tail=[a["by_context"]["32768"],b]
        minimum=min(v["relative"]["fp16"] for v in tail)
        host_minimum=min(v["host"]["relative"]["fp16"] for v in tail)
        ratio=a["aggregate"]["relative"]["fp16"]
        first=a["by_context"]["8192"]["relative"]["fp16"]
        natural=stage["paired"][name+"_vs_bf16"]["wall_s"]
        fixed_speed=fixed["summary"][name]["vs_bf16"]["wall_s"]
        rows.append([labels[name],*ratios([first,minimum,host_minimum,ratio]),
             "是" if min(minimum,host_minimum,ratio)>=1.2 else "否",
             "是" if min(natural["mean_ratio"],fixed_speed)>=1.5 else "否",
             f'{natural["ci95"][0]:.3f}×'])
    table(out,["配置","首块","尾块图","尾块主机","四块图","尾块和四块 ≥1.2×","固定与自然均 ≥1.5×","自然区间下界"],rows)
    out.extend(["区间下界仅描述抽样不确定性。若考核包括首块独立 ≥1.2×，请另看首块一列。","",
        "三题全层抽检从首分片各取一条，每条 192 次调用，逐元素对照 PyTorch。"
        "实现误差比较 BF16 写回结果。单头 PV 偏差则固定复算的保护集合，取最终 BF16 舍入前的浮点结果，与影子实验的完整 BF16 输出不同。下表最后一列是三条生成的 128 位置摘要与正式轮相同的题数。"])
    rows=[]
    for name in eligible:
        audit=read(folder/f"qa_{name}.json")
        shadow=read(folder/f"shadow-{name}.json")
        checks=list(audit["results"].values())
        assert len(checks)==3
        layers=[x for case in checks for x in case["blocks"].values()]
        assert sum(x["layers"] for x in layers)==3*192
        rows.append([labels[name],"`"+shadow["board"]+"`","`"+audit["board"]+"`",
            f'{max(x["max_impl"] for x in layers):.5%}', f'{max(x["worst_head"] for x in layers):.5%}',
            f'{max(case["max_head_pv"] for case in checks):.3%}',str(sum(case["same_output"] for case in checks))+"/3"])
    table(out,["配置","影子板","三题抽检板","实现整层最大","实现单头最大","PV 算法单头最大","输出一致"],rows)
    d=read(folder/"softmax.json")
    out.extend(["## 额外数值诊断","",
        f"取开发板 `{d['board']}` 的 `drain` 快照，按任务各一题，每题两个长段共 96 次完整输出。"
        "固定量化 QK 和 V，前两列比较混合 PV 与实际指数下的浮点 PV，均在 BF16 舍入前计算。"
        "后三列改用稳定 FP32 Softmax 加浮点 PV 当分母，统计达到或超过 1% 的次数。"
        "这些值不修改同实现验收口径。"])
    rows=[]
    for task,label in zip((*TASKS,"all"),("Hotpot","SQuAD","检索","合计")):
        info=d["summary"][task]
        pv=info["pv_same_contract"]
        rows.append([label,f'{pv["pooled"]:.4%}',f'{pv["maximum"]:.4%}',info["layers"],
                     *[info["partial"][step]["failures"] for step in ("ew16","pv","output")]])
    table(out,["任务","单独 PV 合并","单独 PV 最坏","总数","实际指数","再加混合 PV","再转 BF16"],rows)
    out.append("[误差分解方法](EXPERIMENTS.md#trial-115) · [能量和交叉项](evidence/softmax.json)")
    return "\n".join(out).rstrip()+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify(ROOT,True)
    path=Path(__file__).with_name("SCORECARD.md")
    payload=report(ROOT).encode()
    if args.check:
        assert path.read_bytes().replace(b"\r\n",b"\n")==payload
    else:
        path.write_bytes(payload)
