"""Observer-only crossover check on full 128-step trajectories.

Retain the existing engine timestamps at the output processor. Never shorten,
flush, or synchronize generation to time a prefix. No token IDs are saved.
"""
import json
import math
from pathlib import Path
from statistics import median
import sys
from textwrap import dedent

from length_driver import CONTEXTS, METRICS
from score_lengths import valid_run
from stage_lengths import replace

OBSERVATION='''    processor = engine.llm_engine.output_processor
    original = processor.process_outputs
    assert "process_outputs" not in vars(processor)
    arrivals = []
    def observe(batch, *args, **kwargs):
        stamp = kwargs.get("engine_core_timestamp", args[0] if args else None)
        for part in batch:
            if part.new_token_ids:
                assert len(part.new_token_ids)==1 and stamp is not None
                arrivals.append(stamp)
        return original(batch, *args, **kwargs)
    processor.process_outputs = observe
    try:
        started = time.perf_counter()
        (request,) = engine.generate([{"prompt_token_ids": prompt}], sampler, use_tqdm=False)
        elapsed = time.perf_counter() - started
    finally:
        del processor.process_outputs
'''

CHECK='''    assert len(arrivals)==OUTPUT_TOKENS==128
    assert arrivals[0]==metrics.first_token_ts and arrivals[-1]==metrics.last_token_ts
    assert all(a<b for a,b in zip(arrivals,arrivals[1:]))
    times = [v - metrics.scheduled_ts for v in arrivals]
'''


def instrument(src):
    start=src.index("    started = time.perf_counter()",src.index("\ndef sample_request("))
    end=src.index('    (audit,) = engine.collective_rpc("finish_native_request"',start)
    assert dedent(src[start:end])==dedent(OBSERVATION.split("    try:\n")[1].split("    finally:")[0])
    src=src[:start]+OBSERVATION+src[end:]
    ret="    return dict(round=index, prefill_s=prefill,"
    return replace(src,ret,CHECK+"    return dict(token_curve=times, round=index, prefill_s=prefill,")


def stage(trial):
    for filename in ("p800_portable_progress.py","length_driver.py"):
        p=trial/filename
        src=p.read_text()
        if filename=="length_driver.py":
            src=replace(src,"result=dict(ctx=ctx,route=route_name,",
                         'result=dict(token_curve=row["token_curve"],ctx=ctx,route=route_name,')
        else:
            src=instrument(src)
        compile(src,str(p),"exec")
        p.write_text(src)


def earliest(times):
    """First 1-based token followed by no later loss. Equality is not a win."""
    last=max((i for i,x in enumerate(times,1) if x<=0),default=0)
    return None if last==len(times) else last+1


def analyze(values,formal,baseline):
    custom=next((key for key in ("prefix-live-local","prefix-live-io") if key in values),"prefix-live-wide")
    assert set(values)=={"bf16","w8a8",custom}
    tracked={}
    for arm,v in values.items():
        valid_run(v,arm,formal[arm])
        ref=baseline[arm]
        for key in ("board","settings","mode","version","checkpoints","live_decode","k640","short","weight"):
            assert v.get(key)==ref.get(key)
        for row in v["rows"]+v["warmups"]:
            x=row["token_curve"]
            assert len(x)==128 and all(math.isfinite(t) and t>0 for t in x)
            assert all(s<t for s,t in zip(x,x[1:]))
            assert x[0]==row["prefill_s"] and x[-1]<=row["wall_s"]
            assert abs(x[-1]-x[0]-row["decode_s"])<1.e-10
        tracked[arm]={n:[r["token_curve"] for r in v["rows"] if r["ctx"]==n and r["route"]!="stock"] for n in CONTEXTS}
    out={}
    for n in CONTEXTS:
        med={a:list(map(median,zip(*g[n]))) for a,g in tracked.items()}
        bounds={a:[list(map(f,zip(*g[n]))) for f in (min,max)] for a,g in tracked.items()}
        allrows={}
        for arm in ("w8a8","bf16"):
            deltas=[1000*(x-y) for x,y in zip(med[arm],med[custom])]
            # If the slowest candidate beats even the fastest reference from
            # every following step, all 9 x 9 cross-process pairs agree.
            least=[1000*(x-y) for x,y in zip(bounds[arm][0],bounds[custom][1])]
            most=[1000*(x-y) for x,y in zip(bounds[arm][1],bounds[custom][0])]
            diff=[earliest([a-b for a,b in zip(x,y)]) for x in tracked[arm][n] for y in tracked[custom][n]]
            assert len(diff)==81
            last=None if None in diff else max(diff)
            assert last==earliest(least)
            allrows[arm]=dict(gain_ms=deltas,low_ms=least,high_ms=most,
                     every_pair=last,median=earliest(deltas),
                     first_pair=min((u for u in diff if u is not None),default=None),
                     did_not_cross=diff.count(None))
        extra={}
        for k,v in values.items():
            t=v["medians"][str(n)]
            ctrl=baseline[k]["medians"][str(n)]
            extra[k]={a:1000*(t[a]-ctrl[a]) for a in METRICS}
        out[str(n)]=dict(relative=allrows,median_seconds=med,vs_formal_ms=extra)
    return out


def report(doc):
    out=["# 从调度到第几个 token 开始领先","",
         "下表使用完整 128 步请求内的时间戳。每档原生和自研各取九次，按同一位置的中位数相减，正数为自研省时。另列从哪一步起，九轮自研中最慢的一轮也持续快于九轮对照中最快的一轮。81 种组合复用了相同的十八次测量，不能当作 81 个独立样本。","",
         "| 输入 | 基准 | 第 1 个 | 第 16 个 | 第 32 个 | 第 48 个 | 第 64 个 | 第 96 个 | 第 128 个 | 持续领先起点 | 所有组合均领先起点 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in CONTEXTS:
        for arm,g in doc["summary"][str(n)]["relative"].items():
            ref="原生 W8A8" if arm=="w8a8" else "官方 BF16"
            vals=[f'{g["gain_ms"][t-1]:+.2f}' for t in (1,16,32,48,64,96,128)]
            out.append(f'| {n//1024}K | {ref} | '+" | ".join(vals)+f' | {g["median"] or "未达到"} | {g["every_pair"] or "未达到"} |')
    out+=["","时间差单位为毫秒，起点为生成 token 的序号。诊断仅增加主机侧的观测回调，记录 vLLM 已产生的 engine_core_timestamp。第一项按每个请求的 scheduled_ts 计时，首末时间戳逐请求与原生 Prefill、Decode 指标核对。无额外设备同步，保留并验证相同的请求、路由、长核和 127 次图重放。","",
           "这些时间不含调度前和生成结束后的处理。它们不能直接当作提前停止时的端到端测试结果。正式 [128 输出数据](RESULTS.md) 在没有这个回调的独立进程中采集。见[逐步记录](../evidence/prefix_curve.json)。"]
    return "\n".join(out)+"\n"


def collect(folder,out,items):
    source=json.loads((folder/"fixed_lengths.json").read_bytes())["raw"]
    values={}
    formal={}
    for key,fn in (p.split("=",1) for p in items):
        assert key in source and key not in values and Path(key).name==key
        formal[key]=json.loads((folder/key/"fixed.json").read_bytes())
        values[key]=json.loads(Path(fn).read_bytes())
    assert not out.exists() and not out.with_suffix(".md").exists()
    doc=dict(raw=values,summary=analyze(values,formal,source))
    out.write_bytes((json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode())
    out.with_suffix(".md").write_bytes(report(doc).encode())


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="stage":
        stage(Path(sys.argv[2]))
    else:
        assert sys.argv[1]=="collect"
        collect(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4:])
