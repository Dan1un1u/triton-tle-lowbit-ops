"""Check the physical Prefill Attention interval in both vLLM baselines.

Layer attribution only. The formal operator comparison still replays identical
page snapshots with FP16 under the production handoff timing boundary.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from length_tables import read

PROFILE={8192:("prefix_profile_live","prefix_profile_io"),
         32768:("prefix_profile_full","prefix_profile_io_full")}
KINDS={"bf16":"torch.bfloat16","w8a8":"torch.int8"}


def phase(w):
    events=w["events"]
    assert 0<=events[0][0] and events[-1][0]+events[-1][1]<=w["period_us"]+.01
    assert all(x[0]+x[1]<=y[0]+.001 for x,y in zip(events,events[1:]))
    names=[e[2] for e in events]
    rotation=[j for j,s in enumerate(names) if "infer_rotary" in s]
    stores=[j for j,s in enumerate(names) if "infer_reshape_and_cache" in s]
    flash=[j for j,s in enumerate(names) if "flash_attention_context_two_loop_q_sdnn" in s]
    assert len(rotation)==len(stores)==len(flash)==48
    stats=[]
    ops=Counter()
    for layer,(r,c,f) in enumerate(zip(rotation,stores,flash)):
        assert r<c<f<(rotation[layer+1] if layer<47 else len(names))
        assert "xbfloat16" in names[f]
        before=c-r-1
        assert before in (0,1) and (not before or "strided_slice_copy2d" in names[r+1])
        aux=names[c+1:f]
        assert all("host2device_async_sdnn" in x or "tensor_calc_1_k" in x for x in aux),aux
        ops.update(names[r+1:f+1])
        stats.append([sum(x[1] for x in events[r+1:c]),events[c][1],
                      sum(x[1] for x in events[c+1:f]),events[f][1]])
    assert sum(ops.values())>=96 and all(t[-1]>0 for t in stats)
    return dict(layer_us=stats,symbols=ops)


def collect(path,arm,reference):
    data=path.read_bytes()
    doc=json.loads(data)
    md=doc["metadata"]
    x=md["rows"][-1]
    assert md["arm"]==arm and md["weight"]==KINDS[arm]
    assert md["mode_probe"]=="xprofiler" and md["mode"]=="FULL_DECODE_ONLY"
    assert md["done"] and md["repeats"]==1
    for k in ("board","version","mode","settings"):
        assert md[k]==reference[k]
    assert x["graphs"]==127 and x["request_ticks"]==127+x["ctx"]//8192 and x["forced"]==128 and x["route"]=="official"
    assert x["output_hash"]==reference["rows"][0]["output_hash"]
    span=x["ctx"]
    assert span in PROFILE
    keys=[f"P{k}" for k in range(1,1+span//8192)]
    assert set(keys)|{f"D{j:03d}" for j in range(1,128)}==set(doc["windows"])
    return dict(board=md["board"],file_sha256=sha256(data).hexdigest(),weight=md["weight"],
                n=span,output=x["output_hash"],graphs=x["graphs"],blocks={k:phase(doc["windows"][k]) for k in keys})


def rows(x):
    assert len(x["layer_us"])==48
    return [sum(t)*.001 for t in x["layer_us"]]


def validate(profiles,track=None,fresh=None):
    if track is None:
        track=read("prefix_retest")["raw"]
    assert set(profiles)=={str(n) for n in PROFILE}
    for n,(native,_) in PROFILE.items():
        records=profiles[str(n)]
        assert set(records)==set(KINDS)
        base=read(native)["w8a8"] if fresh is None else fresh[n]["w8a8"]
        assert records["w8a8"]["file_sha256"]==base["file_sha256"]
        for label,d in records.items():
            assert d["graphs"]==127 and d["weight"]==KINDS[label] and d["board"]==track[label]["board"]
            assert d["output"]==track[label]["rows"][0]["output_hash"] and d["n"]==n
            assert set(d["blocks"])==set(base["by_block"])
            for block,t in d["blocks"].items():
                assert sum(v for k,v in t["symbols"].items() if "flash_attention_context_two_loop_q_sdnn" in k and "xbfloat16" in k)==48
                assert sum(v for k,v in t["symbols"].items() if "infer_reshape_and_cache" in k)==48
                assert all(len(g)==4 and min(g)>=0 and g[-1]>0 for g in t["layer_us"])
                if label=="w8a8":
                    old=base["by_block"][block]["per_layer_attention_us"]
                    assert len(old)==48 and max(abs(a*1000-b) for a,b in zip(rows(t),old))<.001


def table(profiles,track=None,fresh=None,arm=None):
    validate(profiles,track,fresh)
    lines=["# P800 整模首块的 48 层对照","",
           "取同一张物理卡上 8K 独立输入和 32K 输入的各一条 XProfiler 轨迹，单位为毫秒。整模输入和输出轨迹相同。自研、原生 W8A8、原始 BF16 使用各自的权重和逐层中间张量。对应层输入数值可能不同。两套官方整模逐层均命中 BF16 的融合 Attention。","",
           "从 Q/K 的旋转结束算到 Attention 输出就绪，含 V 整理、KV 写页、定标及修复，截止到 O 投影输入编码之前。只加总窗口内无重叠的设备事件。整模时间还包括其他算子和调度，单算子 FP16 另用相同实机张量对拍。","",
           "| 输入 | 到达的 KV | BF16 | 原生 W8A8 | 自研 | 比 BF16 快的层数 | 比原生快的层数 | 自研回退 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    cols=["| 输入 | KV | 配置 | 整理 V | 写 KV | 辅助 | 融合核 |","|---|---|---|---:|---:|---:|---:|"]
    cost=["| 输入 | KV | 有效 QK 对数相对首块 | Attention 净省 | 其他额外开销 | 整段净省 | 单靠 Attention 还需省 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for span,(source,candidate) in PROFILE.items():
        w8=read(source)["w8a8"] if fresh is None else fresh[span]["w8a8"]
        if arm is None:
            local=Path(__file__).resolve().parents[1]/"evidence"
            available=all((local/(k+".json")).exists() for k in ("prefix_profile_local","prefix_profile_local_full"))
            arm="prefix-live-local" if available else "prefix-live-io"
        if arm=="prefix-live-local":
            candidate=candidate.replace("_io","_local")
        trial=(read(candidate) if fresh is None else fresh[span])[arm]
        cases=profiles[str(span)]
        assert trial["board"]==cases["bf16"]["board"] and trial["ctx"]==span
        for name,measure in trial["by_block"].items():
            prefix=f"| {span//1024}K | {int(name[1:])*8}K |"
            for label,ref in cases.items():
                layer=ref["blocks"][name]
                stats=[sum(part)*.001 for part in zip(*layer["layer_us"])]
                cols.append(prefix+" "+label+" | "+" | ".join(f"{y:.3f}" for y in stats)+" |")
            owned=[v*.001 for v in measure["per_layer_attention_us"]]
            assert len(owned)==48
            repairs=sum(measure["per_layer_repair_us"])*.001
            pre=w8["by_block"][name]
            saved=pre["attention_ms"]-measure["attention_ms"]
            net=pre["wall_ms"]-measure["wall_ms"]
            exposure=1+2*(int(name[1:])-1)*8192/8193
            cost.append(prefix+f" {exposure:.3f} | {saved:+.2f} | {saved-net:+.2f} | {net:+.2f} | {max(-net,0):.2f} |")
            fp,int8=(rows(cases[k]["blocks"][name]) for k in ("bf16","w8a8"))
            wins=lambda base:sum(u<v for u,v in zip(owned,base))
            lines.append(prefix+f" {sum(fp):.2f} | {sum(int8):.2f} | {sum(owned):.2f} | {wins(fp)}/48 | {wins(int8)}/48 | {repairs:.2f} |")
    lines+=["",f"自研配置为 `{arm}`。","","## 每个 8K 块能抵消多少额外开销","",
            "原生 W8A8 与自研在当前块的设备窗口相减，单位为毫秒。其他额外开销含该块其他算子和未覆盖间隙。末列假设其余开销不动，仅给出追平整段的时间预算。这里不将单层的峰值或微基准差额外推到全部 48 层。","",*cost,"",
            "第 j 个块每个查询头的有效分数个数为 (j−1) M² + M (M+1)/2，M 为 8,192。相同的分块长度对应不同的历史 KV，按可见分数计的相对工作量约为 1、3、5、7。实际主核还要处理填充和分块边缘，这个比值不等于执行时间之比。",
            "","## 厂商两条路径的事件归属","",*cols,"",
            "辅助项仅含融合核前的张量计算或异步主机到设备事件。单次轨迹能检查调用边界和热点，正式速度由[无追踪复测](RESULTS.md)给出。[逐层计时与实际符号](../evidence/prefix_vendor_layers.json) · [自研内部阶段](PROFILE.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("out",type=Path)
    cli.add_argument("--report",type=Path)
    cli.add_argument("--fixed",type=Path)
    cli.add_argument("--candidate",type=Path,nargs=2)
    cli.add_argument("--tag",choices=("prefix-live-io","prefix-live-local"))
    cli.add_argument("--bf16",nargs=2,type=Path,required=True)
    cli.add_argument("--w8a8",nargs=2,type=Path,required=True)
    args=cli.parse_args()
    assert __debug__
    assert (args.fixed is None)==(args.candidate is None)
    ref=(read("prefix_retest") if args.fixed is None else json.loads(args.fixed.read_bytes()))["raw"]
    fresh=None
    if args.candidate is not None:
        from compare_profile import analyze
        fresh={n:{} for n in PROFILE}
        assert args.tag in ("prefix-live-io","prefix-live-local")
        for paths,arm in ((args.w8a8,"w8a8"),(args.candidate,args.tag)):
            for path in paths:
                item=analyze(path,arm!="w8a8",arm if arm!="w8a8" else False)
                assert item["board"]==ref[arm]["board"]
                if arm==args.tag:
                    assert all(item[k]==ref[arm][k] for k in ("k640","short","live_decode"))
                fresh[item["ctx"]][arm]=item
    docs={str(n):{} for n in PROFILE}
    for name in KINDS:
        for path in getattr(args,name):
            entry=collect(path,name,ref[name])
            docs[str(entry["n"])][name]=entry
    report=table(docs,ref,fresh,args.tag)
    args.out.write_bytes((json.dumps(docs,separators=(",",":"),allow_nan=False)+"\n").encode())
    dest=args.report or args.out.with_suffix(".md")
    if fresh is not None:
        report=report.split("正式速度由")[0]+"正式速度以当前轮次的无追踪计时为准。\n"
    dest.write_bytes(report.encode())
