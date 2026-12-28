"""Check independent nine-pair runs, never treat these as a matched PV crossover."""
from argparse import ArgumentParser
from pathlib import Path
import sys

from fit_clock import save
from region_bank import read,E
from common_engine import pack,KEY

C=Path(__file__).resolve().parent
sys.path[:0]=[str(C.parent),str(C.parent/"prefix_study")]
from verify_prefix import check_boundary,samples,METRICS
from replay_case import PLANS

CURRENT="prefix-live-local"
OFF=CURRENT+"0"


def read_run(folder):
    case=read(folder/"case.json")
    proof=read(folder/"fixed.json")
    edges=read(folder/"boundary.json")
    assert all(edges[k]==v for k,v in proof.items())
    return case,edges


def check_layouts(f,reference):
    # The four physical orders must match. The full logits may change with
    # PV, but the two expert routes within each policy must agree exactly.
    original=reference["layout_proof"]["stock"]
    stock,verified=(f["layout_proof"][k] for k in ("stock","candidate"))
    assert len(stock)==len(verified)==len(original)==4
    assert len({r["page_order_sha256"] for r in stock})==4
    for j,(a,b,prior) in enumerate(zip(stock,verified,original)):
        assert a["slot"]==b["slot"]==prior["slot"]==j
        assert a["pages"]==b["pages"]==prior["pages"]==257
        key=a["page_order_sha256"]
        assert key==b["page_order_sha256"]==prior["page_order_sha256"]
        for code in (key,a["logits"]["full_logits_sha256"]):
            assert len(code)==64 and all(c in "0123456789abcdef" for c in code)
        assert a["logits"]["rows"]==128
        assert b["routes"]==dict(calls=192,checks=192)
        assert b["logits"]==dict(rows=128,max_relative_l2=0,different_logit_rows=0,different_argmax_rows=[])


def check(meta,control,prev):
    info=read(C/"region_inputs.json")
    assert len(meta)==2
    assert PLANS[CURRENT][1].replace("--policy 29 ","--policy 24 ")==PLANS[OFF][1]
    assert PLANS[CURRENT][0]==PLANS[OFF][0]
    ref=prev["formal"]
    check_boundary(prev,prev)
    check_boundary(control,prev,require_logits=False)
    for record,arm,policy,result in zip(meta,[CURRENT,OFF],[29,24],[prev,control]):
        assert record["case"]==arm
        assert (record["commit"],record["options"])==PLANS[arm]
        assert record["board"]==ref["board"] and result["binary"]==KEY
        for path,digest in record["modified"].items():
            assert path.startswith("src/lowbit_ops/") and ".." not in path and len(digest)==64
        f=result["formal"]
        for k in ("early_sha","sampler_sha","prefix_io","live_decode","k640","request","board",
                  "launches_per_request","direct_per_request","decode_native_counts","prefill_inputs_sha256","version"):
            assert f[k]==ref[k]
        assert set(f["prefix_io_sha256"])==set(ref["prefix_io_sha256"])
        changes=[key for key,v in f["prefix_io_sha256"].items() if v!=ref["prefix_io_sha256"][key]]
        assert set(changes)<={"p800_pv_config.hpp","pv_features.py"}
        assert f["prefix_io"]==[0,96,192]
        table=pack(info["active"]) if policy==29 else [[0]*4 for _ in range(48)]
        assert f["pv_dispatch"]=={**ref["pv_dispatch"],"policy":policy,"per_layer":table}
        check_layouts(f,ref)
        for value in result["tail"].values():
            samples(value["timing"])
    a,b=(d["modified"] for d in meta)
    changes=[k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)]
    assert changes and all(k.endswith(("p800_pv_config.hpp","pv_features.py")) for k in changes)
    return changes


def doc(meta,control,prev=None):
    if prev is None:
        prev=read(E/"prefix_live_local.json")
    files=check(meta,control,prev)
    lines=["# 关闭 P127，保持调度与矩阵接口","",
           "独立目录重新准备，只把策略 29 换为 24。两组都实际读取区间表，24 的两个长块四头全关。物理 KV、INT8 QK、编译后的 K640 二进制、短段、采样、外层调度和 Decode 路由保持一致。两次准备的源码摘要差异只出现在 "+"、".join(f"‘{str(s).split('/')[-1]}’" for s in files)+"。","",
           "单张 P800，32K 输入、128 输出、8K 分块、单并发，每条请求重放 127 次 Decode 图。在两个目录里分别取正式九对中的 candidate 专家路由中位数。两次启动时间不同，不能直接把两行之差归为 PV 因果增益。两套 PV 的四种物理页序逐一匹配。在每套 PV 内，专家派发的两条路径在每个页序上 128 行 logits 全部相同。切换 PV 改变数值计算，跨策略的 logits 允许不同，另测算法误差和任务得分。","",
           "| PV 策略 | Prefill s | Decode s | 整请求 s | 第 144 份同合同 L2 | 第 191 份同合同 L2 |",
           "|---|---:|---:|---:|---:|---:|"]
    pairs=(("全 FP16",control),("现行混合",prev))
    for label,q in pairs:
        t=q["formal"]["medians"]
        lines.append("| "+label+" | "+" | ".join([*(f"{t[k]:.5f}" for k in METRICS),
                     *(f"{q['tail'][k]['pytorch']['l2']:.5%}" for k in ("144","191"))])+" |")
    lines+=["","两份实机输入各检验全部 33,554,432 个输出值、未写哨兵和回退条件。这里的 L2 比较使用各自同精度同实现的 PyTorch 参考。两方案间的算法误差另用同输入比较。","",
            "| 第 0 层整算子 | 全 FP16 PV ms | 该轮厂商 FP16 ms | 倍数 | 现行混合 ms | 该轮厂商 FP16 ms | 倍数 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("8192","16384","24576","32768","all"):
        fields=[]
        for name,v in pairs:
            x=v["four-0"]
            y=(x["aggregate"] if k=="all" else x["by_context"][k])["ms"]
            fields+= [f"{y['custom']:.3f}",f"{y['fp16']:.3f}",f"{y['fp16']/y['custom']:.3f}×"]
        label="四块连续" if k=="all" else f"{int(k)//1024}K"
        lines.append("| "+label+" | "+" | ".join(fields)+" |")
    lines+=["","8K、16K 两种配置的 PV 均为浮点。分轮结果中的波动不能算作 PV 的收益。四块连续有独立计时。","",
            "[同一进程配对比较](ENGINE.md) · [跨合同全量误差](CONFIRM.md) · [全浮点 PV 读数](../evidence/consumer_control.json) · [现行混合读数](../evidence/prefix_live_local.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--runs",type=Path,nargs=2,metavar=("MIXED","ALL_FP16"))
    opt=parser.parse_args()
    assert __debug__
    target=E/"consumer_control.json"
    if opt.runs:
        m,current=read_run(opt.runs[0])
        n,control=read_run(opt.runs[1])
        assert current==read(E/"prefix_live_local.json")
        payload=dict(cases=[m,n],control=control)
    else:
        payload=read(target)
    text=doc(payload["cases"],payload["control"])
    if opt.runs:
        save(target,payload)
        (C/"CONTROL.md").write_bytes(text.encode())
    else:
        assert (C/"CONTROL.md").read_text(encoding="utf8")==text
    print("\n".join(text.splitlines()[7:10]))
