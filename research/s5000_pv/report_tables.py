"""Recreate the benchmark appendix from paired natural generation and untimed traces."""
import argparse
import json
from pathlib import Path

NAMES={"bf16":"官方 BF16","frozen":"冻结 W8A8","matched":"新调度 FP16 PV",
       "pv":"混合，保护 7 层","guarded":"混合，保护 22 层"}
SCORES=[
    ("hotpot","em","HotpotQA EM"),
    ("hotpot","token_f1","HotpotQA token F1"),
    ("squad","em","SQuAD EM"),
    ("squad","token_f1","SQuAD token F1"),
    ("lookup","em","检索 8 项全对"),
    ("lookup","fields","逐字段命中率"),
    ("all","em","全部请求 EM"),
    ("macro_em",None,"三类等权 EM")]


def table(header, rows):
    def line(fields):
        assert len(fields)==len(header)
        return "| "+" | ".join(map(str,fields))+" |"
    return "\n".join([line(header),line(["---"]+["---:"]*(len(header)-1))]+list(map(line,rows)))


def point(delta):
    lo,hi=delta["ci"]
    return f'{delta["delta"]*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]'


def render(doc,trace=None,guarded_trace=None,repeat=None):
    timing=doc["timing"]
    quality=doc["quality"]
    pairs=doc["paired"]
    arms=[k for k in NAMES if k in timing]
    def avg(arm,key):
        return timing[arm][key]["mean"]
    lines=["# S5000 同卡实测附表",
        "Qwen3-30B-A3B-Instruct-2507，单卡，32,768 输入、128 输出，8,192 分块，并发 1。各组 384 条自然生成，不含预热、对拍和 profiling。官方 BF16 是整模基线。冻结 W8A8 是自研 FP16 PV 路径。所有自研版本保持 INT8 QK 和动态 INT8 KV。",
        "## 整模时延",
        "单位为秒，TPOT 为毫秒。整请求包含调用开销，分段均值之和可小于整请求。加速比按所有请求的总时间之比计算。"]
    rows=[]
    for arm in arms:
        r=timing[arm]["wall_s"]
        row=[NAMES[arm],*[f"{avg(arm,k):.5f}" for k in ("prefill_s","decode_s","wall_s")],
             f'{r["p50"]:.4f}',f'{r["p95"]:.4f}',f'{avg(arm,"tpot_ms"):.3f}']
        rows.append(row)
    lines.append(table(["实现","Prefill","Decode","整请求","整请求 P50","整请求 P95","TPOT"],rows))
    lines.append("### 相对同卡 BF16 的加速比")
    rows=[]
    for arm in arms[1:]:
        speed=pairs[arm+"_vs_bf16"]["speed"]
        v=speed["wall_s"]
        row=[NAMES[arm],*[f'{speed[k]["ratio"]:.4f}×' for k in ("prefill_s","decode_s","wall_s")],
             f'[{v["ci"][0]:.4f}, {v["ci"][1]:.4f}]',
             f'{min(v["shard_ratios"]):.4f}–{max(v["shard_ratios"]):.4f}',
             f'{v["wins"]}/384']
        rows.append(row)
    lines.append(table(["实现","Prefill","Decode","整请求","整请求 95% 区间","6 个子集范围","更快的请求"],rows))
    lines.append("### 逐条请求的稳定性")
    lines.append("将同一条输入的 BF16 整请求时间除以对应候选时间。观察六个分片和逐条加速比时，各组都保留原始计时，未删除慢请求。")
    rows=[]
    for arm in arms[1:]:
        v=pairs[arm+"_vs_bf16"]["wall_by_request"]
        rows.append([NAMES[arm],*[f"{v[k]:.4f}×" for k in ("minimum","p05","p50","p95")],
                    f'{v["above_150"]}/384',f'{v["above_160"]}/384'])
    lines.append(table(["实现","最小值","P5","P50","P95","≥1.5×","≥1.6×"],rows))
    lines.append("### 改动带来的净节省")
    lines.append("单位为毫秒。正数表示右侧实现平均用时更短。与冻结版相比，匹配调度的浮点控制组也有在线指数范围和流水变化。混合版相对该控制组的差值包括标定、重排、两种 PV、保护与恢复的净影响。")
    rows=[]
    for k,entry in pairs.items():
        new,old=k.split("_vs_")
        if old=="bf16" and new!="frozen":
            continue
        q=entry["speed"]
        interval=q["wall_s"].get("saved_ms_ci")
        rows.append([f'{NAMES[old]} → {NAMES[new]}',
                    *[f'{q[key]["saved_ms"]:+.3f}' for key in ("prefill_s","decode_s","wall_s")],
                    f'[{interval[0]:+.3f}, {interval[1]:+.3f}]' if interval else '—',
                    f'{q["wall_s"]["ratio"]:.4f}×',str(q["wall_s"]["wins"])])
    lines.append(table(["变化","Prefill","Decode","整请求","整请求 95% 区间","相对加速","更快条数"],rows))
    lines+=["## 任务得分",
            "单位为百分比。HotpotQA 为 192 题，SQuAD 为 96 题，检索为 96 题、每题 8 个字段。EM 要求整个回答规范化后匹配。多字段逐项统计与整题全部正确分别给出。"]
    rows=[]
    for group,key,label in SCORES:
        data=[]
        for a in arms:
            item=quality[a][group]
            v=item[key] if key else item
            count=f' ({item["hits"]}/{item["n"]})' if key=="em" else ""
            data.append(f'{v*100:.2f}'+count)
        rows.append([label,*data])
    lines.append(table(["指标"]+[NAMES[k] for k in arms],rows))
    lines+=["### 相对冻结 W8A8 的配对差值","单位为百分点，括号内为 95% 区间。正数表示提升。每一列均按相同请求与冻结版配对。"]
    rows=[]
    for group,key,label in SCORES:
        row=[label]
        for arm in arms[2:]:
            v=pairs[arm+"_vs_frozen"]["quality"][group]
            row.append(point(v[key] if key not in (None,"em") else v))
        rows.append(row)
    lines.append(table(["指标"]+[NAMES[k] for k in arms[2:]],rows))
    if "matched" in arms:
        lines.extend(["### 相对新调度 FP16 PV 的配对差值",
            "同调度下，衡量启用混合 PV 后的净变化。单位为百分点，括号内为 95% 配对区间。"])
        rows=[]
        contrast=[k for k in ("pv","guarded") if k in arms]
        for group,key,label in SCORES:
            row=[label]
            for arm in contrast:
                v=pairs[arm+"_vs_matched"]["quality"][group]
                row.append(point(v[key] if key not in (None,"em") else v))
            rows.append(row)
        lines.append(table(["指标"]+[NAMES[k] for k in contrast],rows))
    lines.append("### 每对实现的直接比较")
    lines.append("新增和失去按同一条请求的精确命中计算。输出相同按完整 128 个生成 token 的摘要计算，与评分相同是两个概念。")
    rows=[]
    for k,entry in pairs.items():
        new,old=k.split("_vs_")
        q=entry["quality"]
        rows.append([f'{NAMES[old]} → {NAMES[new]}',entry["identical_outputs"],q["all"]["won"],q["all"]["lost"],
                     point(q["macro_em"])])
    lines.append(table(["变化","完整生成相同","新增命中","失去命中","等权 EM 差与区间"],rows))
    lines.append(f'六个连续的 64 条子集内按任务分层，对相同请求做 {doc["bootstrap_draws"]:,} 次配对重采样。报告百分位区间，随机种子 {doc["bootstrap_seed"]}。时间区间不覆盖卡间、进程间或日期间漂移。得分区间跨零不能证明等效。')
    if repeat:
        lines+=["## 同卡冻结 W8A8 重复性",
                "重启引擎后按相同顺序再次评测，使用与第一次相同的输入、运行参数、派发和实际图重放数。主表一律保留第一批作为对照。"]
        re=repeat["second_baseline"]
        changes=repeat["changes"]["all"]
        lines.append(f'第二次冻结版平均 Prefill {re["prefill_s"]["mean"]:.5f} s，Decode {re["decode_s"]["mean"]:.5f} s，'
                     f'整请求 {re["wall_s"]["mean"]:.5f} s。完整生成发生变化的有 {changes["changed_token_sequences"]} 条，'
                     f'EM 判定发生变化的有 {changes["changed_exact_scores"]} 条。')
        cols=[("复跑减首次","repeat_vs_frozen"),("新调度 FP16 PV 减复跑","matched_vs_repeat"),
              ("7 层减复跑","pv_vs_repeat"),("22 层减复跑","guarded_vs_repeat")]
        lines.append("差值和 95% 区间单位为百分点。")
        rows=[]
        for group,key,label in SCORES:
            row=[label]
            for _,arm in cols:
                score=repeat["paired"][arm]["quality"][group]
                row.append(point(score[key] if key not in (None,"em") else score))
            rows.append(row)
        lines.append(table(["指标"]+[v[0] for v in cols],rows))
    for trace in (trace,guarded_trace):
        if not trace:
            continue
        lines+=[f'## 额外一次 Prefill 设备跟踪，保护 {len(trace["protected"])} 层',
                "按每块 48 层相加，单位毫秒。历史段按 PV 类型区分，尾段包括因果可见页和部分和恢复。写页来自投影之后的融合算子。设备核累计时间会受并行与采样影响，不能当作墙钟占比。"]
        rows=[]
        for ctx,entries in trace["per_chunk"].items():
            def bucket(*keys):
                return sum(entries[k]["total_ms"] for k in keys if k in entries)
            rows.append([str(int(ctx)//1024)+"K",*[f"{v:.3f}" for v in (
                bucket("write"),bucket("calibrate_pages","calibrate_reduce"),bucket("pack_pv","pack_matched"),
                bucket("history_pv"),bucket("history_matched"),bucket("tail_pv","tail_matched"))]])
        lines.append(table(["总 KV","写页","标定","暂存","FP8 历史","FP16 历史","因果与归并"],rows))
    return "\n\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--trace",type=Path)
    p.add_argument("--guarded-trace",type=Path)
    p.add_argument("--repeat",type=Path)
    a=p.parse_args()
    doc=json.loads(a.summary.read_bytes())
    trace=json.loads(a.trace.read_bytes()) if a.trace else None
    guarded=json.loads(a.guarded_trace.read_bytes()) if a.guarded_trace else None
    repeat=json.loads(a.repeat.read_bytes()) if a.repeat else None
    a.out.write_bytes(render(doc,trace,guarded,repeat).encode())
