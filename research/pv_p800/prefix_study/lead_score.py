"""Report schedule effects using within-round deltas. No official speed claims."""
from pathlib import Path
from statistics import median
import json
import math

from lead_guard import order,CONTEXTS,NAMES,WITNESS
from score_lengths import FORCED,METRICS


def summarize(trace,case,proof):
    s=trace["build"]
    assert trace["done"] and trace["rounds"]==8
    assert s["decode"]==case["live_decode"]==proof["live_decode"]
    assert s["board"]==case["board"]==proof["board"]
    assert s["short"]==case["early_sha"]==proof["short"]
    assert s["k640"]==case["k640"]==proof["k640"] and case["sampler_sha"]==s["sampler"]
    assert all(len(d)==64 and int(d,16)>0 for d in s["files"].values())
    expected={r["length"]:r for r in proof["rows"]}
    warm=[(-1,n,k) for k in range(4) for n in WITNESS]
    proofs={}
    count_warm=0
    schedule=list(order(trace["rounds"]))
    assert len(trace["warmups"])==len(warm) and len(trace["rows"])==len(schedule)
    groups={}
    fallback={}
    for (idx,n,k),row in zip(warm+schedule,trace["warmups"]+trace["rows"]):
        b=n//8192
        count=48*min(2,b) if k else 0
        assert row["calls"]==dict(mode=k,issued=count,used=count)
        assert (row["index"],row["ctx"],row["route"])==(idx,n,"candidate")
        assert row["graphs"]==127 and row["request_ticks"]==b+127
        assert row["output_hash"]==FORCED and row["forced"]==128
        assert row["int8_qk"]==row["bounded"]==b*48
        assert row["early"]==row["direct_sample"]==dict.fromkeys(("8192","16384")[:b],48)
        assert row["input_moves"]==[0,min(b,2)*48,b*48]
        assert row["binaries"]==dict.fromkeys(("24576","32768")[:max(0,b-2)],s["k640"])
        assert len(row["events_ms"])==b+1
        assert all(math.isfinite(y) and y>0 for y in row["events_ms"]+[row[m] for m in METRICS])
        assert fallback.setdefault(n,row["repairs"])==row["repairs"]
        if idx<0:
            target=expected[n]
            p=row["proof"]
            slot=count_warm%len(WITNESS)
            count_warm+=1
            assert row["witness"]==slot and WITNESS[slot]==n
            assert p["prompt"]==target["prompt"] and p==proofs.setdefault(slot,p)
            if slot<3:
                assert p["order"]==target["page_order_sha256"]
                assert p["logits"]==target["logits"]["full_logits_sha256"]
            assert target["logits"]["rows"]==128 and p["repairs"]==row["repairs"]
        else:
            groups[idx,n,k]=[1000*row[metric] for metric in METRICS]+row["events_ms"][:-1]
    out={}
    for n in CONTEXTS:
        for k in range(1,4):
            pairs=[(groups[r,n,0],groups[r,n,k]) for r in range(8)]
            vals=[[a-b for a,b in zip(u,v)] for u,v in pairs]
            out[str(n)+"/"+NAMES[k]]=[dict(ms=median(x),positive=sum(t>0 for t in x))
                                       for x in zip(*vals)]
    return out


def table(data):
    lines=["# 把短块输入整理提前到范围检查返回之前","",
           "每轮在同一引擎内交错四个顺序，相同长度每种顺序各运行一次。八轮内每个顺序在每个位置出现两次。每格为与当轮原顺序相比节省的毫秒中位数，括号内为有收益的轮数。P1 和 P2 取设备事件。前三列取完整请求的阶段和整请求计时。","",
           "| 输入 | 改动 | Prefill | Decode | 整请求 | P1 | P2 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for n in CONTEXTS:
        for m,label in enumerate(("先准备再检查","先提交检查再准备","先提交检查和异步复制再准备"),1):
            row=data["summary"][str(n)+"/"+NAMES[m]]
            cells=[f"{v['ms']:+.3f} ({v['positive']}/8)" for v in row[:5]]
            if n==8192:
                cells.append("—")
            lines.append(f"| {n//1024}K | {label} | "+" | ".join(cells)+" |")
    lines+=["","检查对象是 Q、K 和 V 的尺度。原顺序先等设备返回检查位，再按固定布局整理 Q 尺度和抽取 K 样本。三个变体均先提交与检查结果无关的整理工作。所有下标只依赖形状。只有范围有效才允许执行采样、分桶、矩阵乘和写出。第三种顺序还在当前流中记录事件，主机仅读取确认完成的锁页内存。","",
            "对照使用 12 号目录中的权重、路由、192 簇主核和 Decode 图。预热按 8、16、32、16、32、32、8、32K 的顺序正常请求，每种方案一组。不改写页表。逐位置核对四种方案的物理页序、128 行词表结果和修复次数，并对前 3 个位置额外核对原始独立验证记录。这些预热不计入性能。正式的独立目录成绩仍以[无追踪复跑](RESULTS.md)为准。本表只能说明在当前负载下重新排序可节省的时间。","",
            "[同引擎记录](../evidence/prefix_lead.json) · [调度对照](lead_guard.py)"]
    return "\n".join(lines)+"\n"


def collect(path,out,case_root,proof_path=None):
    raw=json.loads(path.read_bytes())
    if proof_path is None:
        # Rebuild the archived comparison from the public data snapshot.
        formal=json.loads((case_root/"prefix_live_local.json").read_bytes())["formal"]
        proof=json.loads((case_root/"prefix_logits.json").read_bytes())["prefix-live-local"]
    else:
        # The repeat is bound to the current user's machine and build.
        formal=json.loads((case_root/"fixed.json").read_bytes())["formal"]
        proof=json.loads(proof_path.read_bytes())
    assert proof["done"] and len(proof["rows"])==4
    data=dict(trace=raw,summary=summarize(raw,formal,proof))
    dest=out.with_suffix(".md")
    assert not out.exists() and not dest.exists()
    dest.write_bytes(table(data).encode())
    out.write_bytes((json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(",",":"))+"\n").encode())


if __name__=="__main__":
    import sys
    assert __debug__
    collect(*(Path(s) for s in sys.argv[1:]))
