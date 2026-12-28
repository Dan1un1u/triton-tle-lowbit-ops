"""Cross-check ABBA runs in distinct build and model processes.

Do not infer a paired device speedup from separate processes. ABBA balances
only a linear trend by start index, not unrelated clock or host differences.
Inputs are the aggregate exports of replay_case.py, not the private logits.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json
import math

from float_control import CURRENT,OFF,C,METRICS,check_layouts,samples
from region_bank import E,read
from process_events import stages

ORDER=(CURRENT,OFF,OFF,CURRENT)


def extract(base):
    observations=[stages(base/str(i)) for i in range(len(ORDER))]
    assert len(observations)==len(ORDER)
    return [dict(case=read(base/str(i)/"case.json"),fixed=read(base/str(i)/"fixed.json"),events=observations[i])
            for i in range(len(ORDER))]


def delta(times):
    assert len(times)==4 and all(len(row)==3 for row in times)
    a,b,c,d=times
    sub=lambda p,q:[float(x-y) for x,y in zip(p,q)]
    ab,ba=sub(b,a),sub(c,d)
    return [ab,ba,[(x+y)/2 for x,y in zip(ab,ba)],sub(d,a),sub(c,b)]


def verify(raw):
    assert len(raw)==4
    archive=read(E/"consumer_control.json")
    references={CURRENT:read(E/"prefix_live_local.json"),OFF:archive["control"]}
    cases=dict(zip((CURRENT,OFF),archive["cases"]))
    initial=raw[0]["fixed"]["formal"]
    sources=set()
    same={}
    times=[]
    for name,row in zip(ORDER,raw):
        meta=row["case"]
        record=row["fixed"]
        events=row["events"]
        assert len(events)==9 and all(len(s)==5 and all(0<t<10000 for t in s) for s in events)
        f=record["formal"]
        ref=references[name]
        assert meta==dict(cases[name],board=initial["board"])
        assert f["board"]==record["board"]==initial["board"]
        assert record["binary"]==f["k640"]==initial["k640"]
        assert f["n"]==len(f["seconds"])==9 and f["audited_rows"]==18
        for k in ("version","request","mode","k640","early_sha","pv_dispatch","prefix_io_sha256",
                  "prefix_io","live_decode","decode_native_counts","prefill_inputs_sha256","sampler_sha",
                  "direct_per_request","launches_per_request","early_per_request","internal_route"):
            assert f[k]==ref["formal"][k],(name,k)
        check_layouts(f,initial)
        assert same.setdefault(name,f["layout_proof"])==f["layout_proof"]
        src=f["source"]
        assert len(src)==64 and int(src,16)>0 and src not in sources
        sources.add(src)
        assert set(record["tail"])=={"144","191"}
        for idx,v in record["tail"].items():
            assert v["verified_full_writes"] and v["independently_checked_guard"]
            assert v["pytorch"]["checked_values"]==33554432 and 0<=v["pytorch"]["l2"]<0.01
            assert v["pytorch"]==ref["tail"][idx]["pytorch"]
            samples(v["timing"])
        assert all(len(r)==3 and all(math.isfinite(t) and t>0 for t in r) for r in f["seconds"])
        for j,k in enumerate(METRICS):
            assert math.isclose(f["medians"][k],median(r[j] for r in f["seconds"]),abs_tol=1e-9)
        times.append([f["medians"][k]*1000 for k in METRICS])
    return times


def report(raw):
    times=verify(raw)
    lines=["# 独立进程的顺序对照","",
           "同一张 P800，固定 32K 输入、128 输出、8K 分块、单并发。A 用现行混合 PV，B 仅将 PV 改为全 FP16。按 A、B、B、A 分别准备、启动和计时。每次对照跑九对专家派发，分别取 candidate 路由九次实测的中位数。复核两份尾块的完整结果、实际二进制、每块调用次数和 127 次 Decode 重放。四种物理页序跨配置一致，同一配置的两次启动还核对完整 logits。","",
           "| 启动 | Prefill ms | Decode ms | 整请求 ms | 九轮整请求范围 ms |",
           "|---|---:|---:|---:|---:|"]
    for tag,x,row in zip(("A1","B1","B2","A2"),times,raw):
        obs=[r[-1]*1e3 for r in row["fixed"]["formal"]["seconds"]]
        lines.append(f"| {tag} | "+" | ".join(f"{t:.3f}" for t in x)+f" | {min(obs):.3f}–{max(obs):.3f} |")
    lines+=["","| 差值 | Prefill ms | Decode ms | 整请求 ms |",
            "|---|---:|---:|---:|"]
    for label,x in zip(("B1 − A1","B2 − A2","两侧平均","A2 − A1","B2 − B1"),delta(times)):
        lines.append(f"| {label} | "+" | ".join(f"{t:+.3f}" for t in x)+" |")
    lines+=["","## 按设备事件检查没有使用整数 PV 的前两块","",
            "| 启动 | P1 | P2 | P1 与 P2 合计 | P3 | P4 | Decode |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for tag,row in zip(("A1","B1","B2","A2"),raw):
        obs=row["events"]
        cells=[median(s) for s in zip(*obs)]
        cells.insert(2,median(s[0]+s[1] for s in obs))
        lines.append(f"| {tag} | "+" | ".join(f"{x:.2f}" for x in cells)+" |")
    lines+=["","上述为每次运行九轮的设备事件中位数，单位 ms。合计列先逐请求相加再取中位数。前两块均不使用 INT8 PV，不能用这里的差额指认 PV 的加速。设备事件不是主机请求墙钟。","",
            "差值表前两行正值表示混合 PV 快。末两行只比较相同方案的两次启动。两侧平均可消去随启动序号线性变化的公共时间漂移，无法消掉非线性的变化，也没有把九轮重复当成九次独立启动。要估计修改对请求的净作用，优先看同一进程内交错次序的配对结果。","",
            "[独立算子和整请求](CONTROL.md) · [同进程固定轨迹](REPEAT.md) · [同题配对](PAIRED.md) · [四次启动记录](../evidence/consumer_starts.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--root",type=Path)
    opt=parser.parse_args()
    assert __debug__
    if opt.root:
        runs=extract(opt.root)
        target=opt.root/"starts.json"
        text=report(runs)
        assert not target.exists() and not target.with_suffix(".md").exists()
        target.write_bytes((json.dumps(runs,separators=(",",":"),allow_nan=False)+"\n").encode())
        target.with_suffix(".md").write_bytes(text.encode())
    else:
        text=report(read(E/"consumer_starts.json"))
        assert (C/"STARTS.md").read_text(encoding="utf8")==text
    print("\n".join(text.splitlines()[12:17]))
