# S5000 长 Prefill 的混合精度 PV

该目录是独立研究分支 `research/pv-quant-s5000` 的入口。基于冻结交接 `ddcac941`，直接替换 S5000 的历史核与因果尾核。权重、物理 KV 页、Decode、请求长度和图配置沿用原版。**QK 为 INT8，混合历史 PV 为 FP8 E4M3，保护 PV 为 FP16。**

| 希望完成的工作 | 入口 |
|---|---|
| 了解各组速度、精度和限制 | [研究结果](RESULTS.md)与[逐轮假设和证据](LOG.md) |
| 从新目录复建、验证、进入 vLLM | [芯片负责人交接草稿](HANDOFF.md)与[逐步运行脚本](replay.sh) |
| 核实从投影到恢复的输入、精度和页布局 | [数据流与数值合同](METHOD.md) |
| 开发新候选 | [暂存与标定](runtime.py)、[历史核生成](generate.py)、[等待顺序](overlap.py)、[因果尾核](boundary.py)、[实际派发](serving.py) |
| 检查数值与二进制 | [全量 PyTorch](reference.py)、[同前向逐层比较](one_compare.py)和[逐层热图](layer-map.svg)、[封存检查](seal.py)、[浮点保护检查](fp_seal.py) |

只想核验已提交的记录时，不需要登录服务器。在仓库根目录用带 NumPy 的 Python 3 运行。所有输出可写到个人临时目录，仓库内的原始证据保持不变。

~~~bash
p=research/s5000_pv
e="$p/evidence"
w=$(mktemp -d)
python3 -B "$p/one_compare.py" "$e/common26.jsonl.gz" "$w/common.json"
python3 -B "$p/error_map.py" "$e/common26.jsonl.gz" "$w/layer-map.svg"
python3 -B "$p/verify_stage.py" --version 17
python3 -B "$p/stats.py" --bf16 "$e/natbf.jsonl.gz" --frozen "$e/natw.jsonl.gz" \
  --pv "$e/nat17.jsonl.gz" --out "$w/stage17.json"
python3 -B "$p/verify_stage.py" --control "$e/fresh17-meta/control.jsonl.gz" \
  --study "$e/fresh17-meta/study.jsonl.gz"
~~~

不要把诊断库作为候选。带时钟的主核使用额外状态缓冲区，必须通过 `bash research/s5000_pv/replay.sh clocks` 运行。删减计算的探针没有有效输出。正式验收按同卡、完整写页边界、无插桩、无前缀复用的结果进行。
