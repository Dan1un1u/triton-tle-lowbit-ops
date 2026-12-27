"""Measure the wall time a teammate budgets for a complete lengths.sh run.

The monotonic clock surrounds staging, container creation, model loading,
warmup, generation, scoring and teardown. The worker's own latency and
phase clocks are unchanged. The operator build is intentionally separate.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import re
import subprocess
import time


def audit(data,elapsed_s):
    run=json.loads(data)
    assert run["done"] and run["mode"]=="FULL_DECODE_ONLY"
    count=len(run["results"])
    assert count in (192,384,768,960,1536)
    requests=sum(x["wall_s"] for x in run["results"])
    assert 0<requests<=run["elapsed_s"]
    outside=elapsed_s-run["elapsed_s"]-run["preheat_s"]
    assert outside>=0
    return dict(arm=run["arm"],requests=count,wall_s=elapsed_s,setup_teardown_s=outside,
                sha256=sha256(data).hexdigest())


def report(data,timers):
    tags=data["measure"]
    assert set(tags)==set(timers)
    rows=["# 从启动命令到生成评分结果","",
          "用同一台主机上的单调时钟包围每次 lengths.sh。先完成冻结复跑与候选构建，下表从独立测量启动开始，含准备评分驱动、容器启动、加载、捕图、预热、逐题生成、评分、保存和退出。请求用时取全部整请求时长之和。其他环节按时钟的覆盖范围列出，单位为分钟。","",
          "| 配置 | 仅 32K 请求 | 四档请求 | 构造及评分等 | 预热 | 其余启停 | 总用时 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    total=0.
    for name,arm in tags.items():
        t=timers[name]
        assert t["arm"]==(name if name in ("bf16","w8a8") else "portable")
        assert t["sha256"]==arm["sha256"] and t["requests"]==len(data["meta"])==len(arm["samples"])==1536
        all_times=[x[6] for x in arm["samples"]]
        single=sum(x for x,m in zip(all_times,data["meta"]) if m[3]==32768)
        full=sum(all_times)
        spare=arm["elapsed_s"]-full
        assert min(spare,arm["preheat_s"],t["setup_teardown_s"])>=0
        assert abs(t["wall_s"]-arm["elapsed_s"]-arm["preheat_s"]-t["setup_teardown_s"])<1.e-7
        parts=(single,full,spare,arm["preheat_s"],t["setup_teardown_s"],t["wall_s"])
        rows.append(f"| {name} | "+" | ".join(f"{y/60:.2f}" for y in parts)+" |")
        total+=parts[-1]
    rows+=["",f"三套合计 {total/3600:.2f} 小时。每套测试 384 个不同问题，每个问题独立发起四种上下文的请求。仅 32K 请求是四档中的子集，不重复计入合计。各项单独取整，和总用时可能有舍入差。","",
           "[每套计时及评分文件摘要](../evidence/prefix_qa_clocks.json) · [全部结果](RESULTS.md) · [48 题短测](PILOT.md)"]
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("trial",type=Path)
    arg.add_argument("label")
    arg.add_argument("questions",type=int,choices=(48,96,192,240,384))
    args=arg.parse_args()
    assert __debug__ and re.fullmatch("length_[A-Za-z0-9_]+",args.label)
    root=args.trial.resolve()/"run/results"
    result=root/(args.label+".json")
    clock=root/(args.label+".clock.json")
    assert root.is_dir() and not result.exists() and not clock.exists()
    start=time.monotonic()
    subprocess.run(["bash",str(Path(__file__).resolve().with_name("lengths.sh")),
                    str(args.trial),args.label,"1",str(args.questions)],check=True)
    dt=time.monotonic()-start
    info=audit(result.read_bytes(),dt)
    assert info["requests"]==4*args.questions
    with clock.open("xb") as f:
        f.write((json.dumps(info,allow_nan=False)+"\n").encode())
    print("P800_QA_WALL",info["arm"],info["requests"],round(dt,1),flush=True)
