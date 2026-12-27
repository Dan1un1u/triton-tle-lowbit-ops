"""Export first-chunk numerical controls and on-chip buffer controls separately."""
from pathlib import Path
from statistics import median
from length_tables import read,section
from prefix_policy import verify,ROUTES
BASE=Path(__file__).resolve().parents[1]
NAMES={"p_only":"P127，浮点 V","head":"P127，每头一个 V 增益",
       "center":"P127，V 分块逐通道中心化","inside":"再保护头尾各两块",
       "second":"仅第二个完整 K 块","pair":"跨两个 K 块共享 P/V 尺度",
       "row":"逐行 P，浮点 V","row_joint":"逐行 P，V 分块逐通道中心化",
       "matched":"逐行 P，浮点 V，匹配原分母"}


def accuracy(doc):
    verify(doc,full=True)
    details=doc["layers"]
    rows=["取同一条 32K 实机轨迹里可见 KV 为 8K 的 6 层和 16K 的 8 层。每层全量 8,192 行、32 头、128 维。每个变体都沿用原来已触发的修复行，其他行不额外回退。结论只覆盖这些样本，没有用它们搜索出层名单再声称验证通过。","",
          "本节为 CPU PyTorch 数值对照。Q 和 K 的整数码实际做 INT8 乘、INT32 累加，按 K384 当前表计算概率权重。浮点 PV、原 BF16 输出和整数 PV 用相同的指数权重、因果边界和分组。下文的算法偏差以同一份重构的浮点 PV 为参考。低比特 P 与浮点 V 组合只用于隔离 P 的误差。","",
          "每行保护第一个 384 键块及含因果边界的尾块。其余完整块用 127 除以同一物理行组内的最大权重，整数码舍入到最近偶数。每个组包含 64 行。V 按头使用第一个可见前缀内的整数增益，或者按 384 个键、逐通道减均值和定标。后者用整数部分和与码和恢复分子和分母。双块方案将中间相邻两个完整块合并为 768 列，落单块保留浮点。逐行方案在每块内为每一行单独缩放。匹配原分母方案把非空编码块的概率质量缩放回原值。","",
          "按层统计整个输出的相对 L2。头内最大值单列。覆盖率为计划中整数块占实际可见的 QK 对数，包含后续被修复的行。低于 1% 的层数只作为选择算法的参考。","",
          "| KV | 方案 | 覆盖率 | 层 L2 中位数 | 层 L2 最大值 | 头 L2 最大值 | 层 L2 <1% | 新增非正分母行数 |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for n in (8192,16384):
        group=[r for r in details.values() if r["ctx"]==n]
        for name in ROUTES:
            a=[r["variants"][name] for r in group]
            exposure=sum(x["exposure"] for x in a)/sum(x["visible"] for x in group)
            layer=[x["delta_l2"] for x in a]
            peak=max(x["worst_head_l2"] for x in a)
            zero=sum(x["nonpositive"] for x in a)
            rows.append(f"| {n//1024}K | {NAMES[name]} | {exposure:.2%} | {median(layer):.3%} | {max(layer):.3%} | {peak:.3%} | {sum(e<.01 for e in layer)}/{len(a)} | {zero} |")
    worst=max(s["reference_l2"] for s in details.values())
    rows+=["",f"重构浮点 PV 与实机原输出的同合同相对 L2 最高 {worst:.6%}。原本走修复路径的行保留原实机值。新增非正分母用全零输出计入算法误差。只对保留片段复算了同合同浮点对照。此处没有测量这些新整数配方的设备速度。","",
           "| KV | 层号 | 原修复行数 | 对实机同合同 L2 | 只压 P | 联合逐通道 | 联合逐行 P | 仅第二块 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,x in details.items():
        v=x["variants"]
        tail=" | ".join(f'{v[k]["delta_l2"]:.4%}' for k in ("p_only","center","row_joint","second"))
        rows.append(f'| {x["ctx"]//1024}K | {int(i)%48} | {x["restored_rows"]} | {x["reference_l2"]:.5%} | {tail} |')
    rows+=["","[逐层脱敏记录](../evidence/prefix_policy.json) · [计算方法](prefix_policy.py)"]
    return section("先区分 P 舍入和 V 重编码",rows)


def rings(doc):
    out=["只测原实机第 0 层 K384 主核的图回放。锁定 Q、K、V、尺度、任务顺序、查询位置、锚点和同一片输出。每个变体计时前用 NaN 填满分子、分母和峰值，检查与对照逐值一致后才能进入时序对照，完成后再检查。P 和 V 仍为 FP16，QK 仍为整数。","",
         "| 配置 | 分数槽 | P 操作数槽 | K 尺度读法 | 8K (μs) | 16K (μs) |",
         "|---|---:|---:|---|---:|---:|"]
    from prefix_ring import CONFIGS
    for k,(s,p,t) in {"base":(3,3,False),**CONFIGS}.items():
        times=[]
        for n in ("8192","16384"):
            v=doc["blocks"][n]["timing"].get(k)
            times.append(f'{1000*v["ms"]:.2f}' if v else "未通过")
        out.append(f'| {k} | {s} | {p} | {"片上展开" if t else "提前展开"} | {" | ".join(times)} |')
    out+=["","分数槽增加到 4 时，因果掩码移动到两块输出暂存区与查表区之间。V 仍用两个槽。片上展开路径使用 K640 的批量重排指令，在角色 2 释放 K 输入后执行，令 EW 使用相同的半精度尺度。紧凑输入由计时外准备。","",
          "| KV | K 读取轮数 | 提前展开的尺度描述符请求 | 紧凑描述符请求 |",
          "|---|---:|---:|---:|"]
    for k,x in doc["blocks"].items():
        a=x["load"]
        out.append(f'| {int(k)//1024}K | {a["tiles"]:,} | {a["expanded_bytes"]/2**20:.2f} MiB | {a["compact_bytes"]/2**20:.2f} MiB |')
    out+=["","以上是按实际分块和传输指令推算的读取字节数。它们包含多次访问相同地址，无法据此推断访存命中率或实际 HBM 流量。[逐次计时和完整写入检查](../evidence/prefix_ring.json) · [构建代码](prefix_ring.py)"]
    return section("片上缓冲深度和 K 的尺度展开位置",out)


def strides(doc):
    out=["只改每次启动的逻辑簇数与任务编号的取得方式。各版本都按可见键数从大到小处理全部 512 个任务，每个任务的 INT8 QK、FP16 PV、分块、事件及归约顺序相同。原版与 n 系列从设备全局内存读取一次任务序号，a 系列由位置计算相同编号。峰值、分子、分母必须与对照完全相等。","",
         "| 配置 | 逻辑簇 | 单簇最多任务数 | 8K 主核 μs | 16K 主核 μs |",
         "|---|---:|---:|---:|---:|"]
    from prefix_stride import CASES
    blocks=doc["blocks"]
    for name in ("base",*CASES):
        grid=blocks["8192"]["states"][name]["grid"]
        times=[blocks[k]["timing"].get(name) for k in ("8192","16384")]
        cells=" | ".join(f'{t["ms"]*1000:.2f}' if t else "未通过" for t in times)
        out.append(f'| {name} | {grid["clusters"]} | {grid["max_tasks"]} | {cells} |')
    out+=["","逻辑簇减少时，每个簇被分配更多独立任务，一次初始化的工作量会分摊到更多任务上。设备同时执行多少个物理簇无法由此表确定。[逐次计时](../evidence/prefix_stride.json) · [生成方法](prefix_stride.py)"]
    return section("常驻长度与任务索引",out)


def render():
    rows=["# P800 首块能从 PV 量化中获得什么"]
    if (BASE/"evidence/prefix_policy.json").is_file():
        rows+=accuracy(read("prefix_policy"))
    if (BASE/"evidence/prefix_ring.json").is_file():
        rows+=rings(read("prefix_ring"))
    if (BASE/"evidence/prefix_stride.json").is_file():
        rows+=strides(read("prefix_stride"))
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    assert __debug__
    Path(__file__).with_name("FIRST_PV.md").write_bytes(render().encode())
