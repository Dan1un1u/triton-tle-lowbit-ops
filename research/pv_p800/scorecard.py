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
    out=["# P800 同卡实测明细","",
         "[结论与解释](REPORT.md) · [复跑入口](README.md) · [逐轮记录](EXPERIMENTS.md)","",
         "Qwen3-30B-A3B-Instruct-2507，单张 P800，TP 和并发均为 1。32,768 输入，128 输出，"
         "每块 8,192，物理页长 128。关闭前缀缓存和 XProfiler。vLLM 采用 `FULL_DECODE_ONLY`，"
         "四块 Prefill 在整图外执行，Decode 每请求重放 127 次。所有下表使用同一正式板，设备指纹为 "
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
    out.extend(["## 输出误差与整数覆盖","",
        "两份生产快照取槽 144 与 191。另在固定输入的 4 × 48 层完整输出上用同尺度、同编码、同保护和同舍入"
        "的 PyTorch 复算实现误差。整数占比使用该次捕获中两个长段的有效因果 QK 对数作分母。"
        "另一路影子实验在候选运行时对相同输入加算纯浮点 PV，逐题、逐层测量算法误差，共 384 × 96 份，"
        "不将这些复算计入速度。最大值按单层完整输出统计，分头偏差单列在证据中。"])
    stack=read(folder/"full_layers.json")
    rows=[]
    for name,arm in arms.items():
        if name in CONTROL or name.endswith("0"):
            continue
        x=stack[name]
        fraction=sum(g["surviving_pairs"] for g in x["requested_payload"].values()) / sum(
                   g["visible_pairs"] for g in x["requested_payload"].values())
        max_impl=max(g["max_impl"] for g in x["totals"].values())
        db=read(folder/f"shadow-{name}.json")
        y=db["all"]
        slots=evidence[name]["tail"]
        assert all(t["verified_full_writes"] for t in slots.values())
        err=lambda v:f"{v:.5%}"
        rows.append([labels[name],err(slots["144"]["pytorch"]["l2"]),err(slots["191"]["pytorch"]["l2"]),
                     err(max_impl),f"{fraction:.2%}",err(y["pooled_l2"]),err(y["max_l2"]),
                     y["over_budget"],db["identical_output_digests"]])
    table(out,["配置","144 实现","191 实现","192 份最差实现","整数覆盖","PV 合并","PV 最差","PV ≥1% 份数",
             "影子与计时输出相同 /384"],rows)
    out.extend(["尾缀 `0` 表示零整数区间的控制。影子运行与计时运行为分离的引擎，输出摘要的相同数量反映了可重复程度。"
       "影子实验中一对算法的比较始终固定同一层的实际操作数，不跨引擎直接比较两份不同生成轨迹的张量。","",
       "[固定轨迹数据](evidence/stage_fixed.json) · [自然生成数据](evidence/stage.json) · "
       "[逐题摘要](evidence/stage_ledger.json) · [全层复核](evidence/full_layers.json) · [生成脚本](scorecard.py)"])
    return "\n".join(out)+"\n"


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
