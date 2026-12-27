"""Account for logical operands, never infer physical HBM or busy time."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256

from fit_clock import save
from region_bank import E,read
from time_bank import reference_sequence,consumer_counts,digest,BINARY

C=Path(__file__).resolve().parent
N=C.parents[2]/"src/lowbit_ops/backends/kunlun_p800/native"
MIB=1024**2


def tasks(order):
    counts=[[0,0] for _ in range(4)]
    for x in order:
        logical=2*(~x) if x<0 else x
        counts[(logical//8)%4][int(x<0)]+=1
    assert counts==[counts[0]]*4
    return counts[0]


def amounts(one,two):
    loads=one+two
    groups=8*one+16*two
    p=64*640*groups
    v=640*160*loads
    # For each phase count only the operand transferred, once per endpoint.
    return dict(loads=loads,groups=groups,p=p,v=v,
                bytes={"source_v":[2*v,2*v],"stage_v":[2*v,v],"ds_v_read":[2*v,v],
                       "l1d_v_write":[2*v,v],"read_ew_p":[2*p,2*p],
                       "encoded_p_write":[0,p],"encoded_p_read":[0,p],"l1w_p_write":[2*p,p]})


def audit():
    import json
    src={p.name:p.read_bytes().replace(b"\r\n",b"\n") for p in
         (N/"p800_history_640_depth3.xpu",N/"p800_pv_pipeline.hpp")}
    k,header=src.values()
    assert b"pv_width*sizeof(uint16_t),live,1" in k and b"constexpr int pv_width=160;" in k
    assert b"__builtin_xpu_dma_cfg(pv_width,pv_width*2,live,4)" in header
    assert b"pack_byte(input,operand,packed_bank,live,2)" in header
    assert b"__builtin_xpu_dma_cfg(packed_bank,bank_bytes,live,4)" in header
    counts=[]
    for i,item in enumerate(read(E/"consumer_clock.json")):
        order=reference_sequence(96+i)
        assert item["graph"]["sequence_hash"]==digest(json.dumps(order).encode())
        assert item["binary"]==BINARY and consumer_counts(order)==item["graph"]["consumers"]
        counts.append([tasks(order[:192]),tasks(order[192:]),tasks(order)])
    assert counts==[[[0,48],[16,8],[16,56]]]*96
    data=[amounts(*x) for x in counts[0]]
    packets=data[-1]
    assert packets["p"]==8192*8*640 and packets["v"]==72*640*160
    for key in ("groups","loads","p","v"):
        assert sum(x[key] for x in data[:2])==packets[key]
    volume=packets["bytes"]
    change={k:b-a for k,(a,b) in volume.items()}
    assert sum(change.values())==packets["p"]-3*packets["v"]
    options=read(E/"consumer_pick.json")
    return dict(binary=BINARY,source={k:sha256(v).hexdigest() for k,v in src.items()},
                waves=data,extra=sum(change.values()),regions={key:v["panels"] for key,v in options["lines"].items()})


def text(data):
    a,b,p=data["waves"]
    n=data["regions"]["current"]
    rows=(
        ("source_v","从全局暂存取 V，读端"),
        ("stage_v","载入 V 后写入片上暂存"),
        ("ds_v_read","DS 读片上 V"),
        ("l1d_v_write","DS 写矩阵的 V 操作数"),
        ("read_ew_p","读 FP16 指数结果，浮点用 DS 读，整数用 DMA 读"),
        ("encoded_p_write","片上另存 P 码"),
        ("encoded_p_read","DS 读取 P 码"),
        ("l1w_p_write","DS 写矩阵的 P 操作数"))
    out=["# 共享 V 时哪些字节真的减少","",
         "取某一层、某一个长块、某一个 KV 头中一个完整历史面板。切换这一项时，所有消费者共同使用 INT8 或 FP16。下表按指令的逻辑输入输出算字节，不是硬件计数器读数。","",
         f"真实派发顺序在 96 个层块上均通过摘要校验。第一波每 KV 头 48 个双任务，第二波 8 个双任务和 16 个单任务。双任务让 16 组 64 行共用一次 V，单任务为 8 组。总共 {a['loads']} + {b['loads']} = {p['loads']} 次读取，{a['groups']} + {b['groups']} = {p['groups']:,} 组 P 编码。每次的 V 是 640 × 160，含分母列和对齐空间。每组 P 是 64 × 640。","",
         "| 操作数端点 | FP16 PV (MiB) | INT8 PV (MiB) | 整数减浮点 (MiB) |",
         "|---|---:|---:|---:|"]
    for k,title in rows:
        x,y=p["bytes"][k]
        out.append(f"| {title} | {x/MIB:.3f} | {y/MIB:.3f} | {(y-x)/MIB:+.3f} |")
    out+=["","## 为什么整数矩阵变快不代表交接也变快","",
          "1. 物理 KV 已按 INT8 保存。这里比较的是准备完浮点 V 暂存之后的分支。两条路径每次从同一位置请求 640 × 160 × 2 字节。整数分支在 DMA 载入时乘 V 倍率并转码，不减少这一次的源读取。跨 24K 和 32K 强制同精度也没有自动复用前一次的片上数据。",
          f"2. INT8 路径给矩阵写入的 P 和 V 操作数合计少 {(p['p']+p['v'])/MIB:.3f} MiB。可是产生 P 的指数仍为 FP16。新增的片上 P 码写入和再读取共 {2*p['p']/MIB:.0f} MiB。扣掉 V 暂存写入、DS 读 V 和两份矩阵操作数的节省，表列端点的字节数合计多 {data['extra']/MIB:.3f} MiB。",
          f"3. 现行表的 {n:,} 个层块、头和面板组合中，V 暂存读端两种模式各请求 {2*p['v']*n/1024**3:.2f} GiB。这里汇总同一区域被不同任务重复访问的逻辑字节。没有统计额外的因果区域和未切换区域。","",
          "各端点有独立的带宽、复用和重叠，不能把字节数之和换算成延迟。未计矩阵内部的操作数复读、最初的页展开、两条路径共有的 QK 和指数写入、其他元数据、缓存命中及请求粒度。前两波的共享只发生在一次载入内部。是否减少实际 HBM 事务要另查缓存和内存控制器读数。","",
          "[K640 载入与任务派发](../../../src/lowbit_ops/backends/kunlun_p800/native/p800_history_640_depth3.xpu) · [V 转换和 P 编码](../../../src/lowbit_ops/backends/kunlun_p800/native/p800_pv_pipeline.hpp) · [复算](traffic.py) · [主核计时](TIME.md)"]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--build",action="store_true")
    opt=parser.parse_args()
    assert __debug__
    data=audit()
    body=text(data)
    path=E/"consumer_traffic.json"
    page=C/"TRAFFIC.md"
    if opt.build:
        save(path,data)
        page.write_bytes(body.encode())
    else:
        assert read(path)==data and page.read_text(encoding="utf8")==body
    print(data["extra"]/MIB)
