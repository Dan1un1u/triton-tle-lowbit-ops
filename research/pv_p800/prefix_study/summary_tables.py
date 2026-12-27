"""Generate the high-level tables in REPORT.md from the evidence for each regime."""
from pathlib import Path
import argparse
from length_tables import read
from length_driver import METRICS,CONTEXTS


def phase_str(v):
    return " / ".join(f"{x:.3f}" for x in v)


def source_summary():
    lines=["| 输入 | 自研 Prefill / Decode / 整请求（s） | 相对官方 BF16 | 相对原生 W8A8 |",
           "|---|---|---|---|"]
    for n,v in read("prefix_transfer")["report"]["prefix-live-local"].items():
        cells=[phase_str(v[k][metric] for metric in METRICS) for k in ("seconds","vs_bf16","vs_w8a8")]
        lines.append(f"| {int(n)//1024}K | {cells[0]} | {cells[1]}× | {cells[2]}× |")
    return lines


def anchor():
    labels={"bf16":"官方 BF16","w8a8":"官方原生 W8A8","frozen":"冻结自研 W8A8（仅固定轨迹）",
            "early-flags":"最初混合 PV `early-flags`","prefix-live-local":"当前候选 `prefix-live-local`"}
    data={r["position"]["label"]:r["fixed"]["formal"] for r in read("serial")["records"][:6]}
    new=read("prefix_live_local")["formal"]
    data["prefix-live-local"]=new
    lines=["| 配置 | Prefill (s) | Decode (s) | 整请求 (s) | 整请求相对 BF16 |",
           "|---|---:|---:|---:|---:|"]
    for k,title in labels.items():
        sample=data[k]
        assert sample["mode"]==new["mode"] and sample["board"]==new["board"] and sample["n"]==9
        times=sample["medians"]
        ratio=data["bf16"]["medians"]["wall_s"]/times["wall_s"]
        lines.append("| "+title+" | "+" | ".join(f"{times[m]:.5f}" for m in METRICS)+f" | {ratio:.3f}× |")
    return lines


def ops():
    lines=["| 层号 | 总 KV 长度 | 同卡厂商 FP16 | 当前候选 | 加速比 | 同合同 PyTorch 相对 L2 |",
           "|---|---|---:|---:|---:|---:|"]
    data=read("prefix_live_local")
    def render(layer,label,c):
        times=c["ms"]
        fp,custom=times["fp16"],times["custom"]
        ratio=fp/custom
        assert abs(ratio-c["relative"]["fp16"])<1.e-8
        error=f"{c['pytorch']['l2']:.5%}" if "pytorch" in c else "各块见上"
        lines.append(f"| {layer} | {label} | {fp:.3f} ms | {custom:.3f} ms | {ratio:.3f}× | {error} |")
    for key in ("four-0","tail-47"):
        for n,c in data[key]["by_context"].items():
            render(data[key]["layer"],str(int(n)//1024)+"K",c)
    render(0,"四块连续",data["four-0"]["aggregate"])
    return lines


def questions():
    qa=read("prefix_qa")
    runs=qa["results"]
    custom="prefix-live-local"
    assert len(qa["meta"])==4*384
    limits=read("prefix_ci")["analysis"]["by_arm"][custom]["paired"]["w8a8"]["delta_family95"]
    lines=["| 输入 | 官方 BF16 / 原生 W8A8 / 自研整请求均值 (s) | 自研相对 BF16 | 自研相对原生 | 自研 / 原生宏平均 | 得分差及同时区间（百分点） |",
           "|---|---|---:|---:|---|---|"]
    for i,n in enumerate(CONTEXTS):
        base,ref,new=(runs[k][str(n)] for k in ("bf16","w8a8",custom))
        times=phase_str(a["seconds"][2] for a in (base,ref,new))
        diff=100*(new["macro"]-ref["macro"])
        lo,hi=(v*100 for v in limits[i])
        lines.append(f"| {n//1024}K | {times} | {new['vs_bf16'][2]:.3f}× | {new['vs_w8a8'][2]:.3f}× | "
                     f"{new['macro']:.2%} / {ref['macro']:.2%} | {diff:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    return lines


def render(before):
    doc=before
    for func in (source_summary,anchor,ops,questions):
        if func is questions and not (root/"evidence/prefix_qa.json").exists():
            continue
        lines=func()
        assert doc.count(lines[0])==1
        start=doc.index(lines[0])
        end=doc.index("\n\n",start)
        doc=doc[:start]+"\n".join(lines)+doc[end:]
    return doc


root=Path(__file__).resolve().parents[1]
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    report=root/"REPORT.md"
    old=report.read_text(encoding="utf8")
    updated=render(old)
    if parser.parse_args().check:
        assert old==updated
    else:
        report.write_bytes(updated.encode())
