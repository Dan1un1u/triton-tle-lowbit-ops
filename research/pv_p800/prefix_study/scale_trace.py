"""Device busy time vs elapsed gaps between scale guard and K384 sampling.

No CPU causality inferred from an idle span. The eight in-process switches
and the XProfiler timelines have distinct measurement boundaries.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from length_tables import read

ARMS={"prefix-live-wide":"prefix_profile_live",
      "prefix-live-io":"prefix_profile_io",
      "prefix-live-local":"prefix_profile_local"}


def parse(events,transpose):
    assert all(a[0]+a[1]<=b[0]+.001 for a,b in zip(events,events[1:]))
    anchors=[i for i,x in enumerate(events) if x[2]=="_scale_guard_mask"]
    samples=[i for i,x in enumerate(events) if x[2]=="px_sample_pipe"]
    assert len(anchors)==len(samples)==48
    out=[]
    for i,j in zip(anchors,samples):
        start=events[i][0]+events[i][1]
        x=events[i+1:j]
        r=2 if transpose else 1
        assert len(x)>r+1
        if transpose:
            assert all("transpose_0213_cluster" in v[2] for v in x[:r])
        else:
            assert "index_select_mt" in x[0][2]
        assert "tensor_calc_scalar" in x[r][2]
        assert "index_select_tn" in x[r+1][2] and "signed char" in x[r+1][2]
        end=x[r+1][0]
        busy=sum(e[1] for e in x[:r+1])
        waited=x[0][0]-start
        gap=end-start-busy
        assert gap+.01>=waited>=-.001
        total=sum(e[1] for e in x)
        span=events[j][0]-start
        assert span+.01>=total and span+.01>=end-start
        out.append([busy,waited,gap-waited,end-start,total,span])
    return out


def collect(name,filename):
    src=filename.read_bytes()
    d=json.loads(src)
    n=d["metadata"]["rows"][-1]["ctx"]
    assert n in (8192,32768)
    stages=("P1",) if n==8192 else ("P1","P2")
    return dict(sha=sha256(src).hexdigest(),ctx=n,stages={k:parse(d["windows"][k]["events"],name=="prefix-live-io") for k in stages})


def table(records):
    assert set(records)==set(ARMS)
    rows=["# Q 尺度排列的设备忙时和阶段历时","",
          "固定同一张 P800 的两条实机请求。每个单元格把 48 层同一段时间相加，单位为毫秒。这里的每组轨迹单独采集，累计数字只用于定位。","",
          "从范围检查核结束算到读取 K 样本的事件开始。原版和组合 6 各启动一次索引读取，组合 7 使用两次转置。均包含后续的标量乘。前间隔为检查结束到第一条排列指令所属核开始，内部和末尾间隔为其余未覆盖部分。最右两列将窗口扩展到采样核即将开始，已经包含左侧各项。","",
          "| 请求 | 分块 | 设置 | 排列与乘法 | 前间隔 | 内部和末尾间隔 | 此段历时 | 到采样前设备忙时 | 到采样前历时 |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for n,stage in ((8192,"P1"),(32768,"P1"),(32768,"P2")):
        for k,b in ARMS.items():
            item=records[k][str(n)]
            ref=b if n==8192 else b.replace("_live","")+"_full"
            evidence=read(ref)[k]
            assert item["sha"]==evidence["file_sha256"] and item["ctx"]==n
            series=item["stages"][stage]
            assert len(series)==48
            for y in series:
                assert all(t>-.01 for t in y) and abs(sum(y[:3])-y[3])<.01
                assert len(y)==6 and y[5]+.01>=y[4]>=y[0]>0
            fields=" | ".join(f"{sum(col)*.001:.3f}" for col in zip(*series))
            label={"prefix-live-wide":"原顺序","prefix-live-io":"组合 7","prefix-live-local":"组合 6"}[k]
            rows.append(f"| {n//1024}K | {stage} | {label} | {fields} |")
    rows+=["","每个区间都按事件先后检查无交叠。没有被设备核覆盖的时间可能包含主机处理、同步和发射间隙。无法仅凭这一条轨迹进一步定位这些时间的原因。对开关的实际取舍依据[同一引擎交错试验](PROFILE.md)，不依据单条追踪。","",
           "[每层观测与文件摘要](../evidence/prefix_scale_gaps.json) · [提取代码](scale_trace.py)"]
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("traces",nargs=6,help="In order, short/full pairs for wide, io then local")
    args=p.parse_args()
    data={k:{} for k in ARMS}
    for k,file in zip((k for k in ARMS for _ in range(2)),args.traces):
        row=collect(k,Path(file))
        data[k][str(row["ctx"])]=row
    report=table(data)
    args.out.write_bytes((json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode())
    Path(__file__).with_name("SCALE.md").write_bytes(report.encode())
