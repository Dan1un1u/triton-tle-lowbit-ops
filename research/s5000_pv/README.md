# S5000 长 Prefill 的混合精度 PV

## 当前研究版 R44

**[独立引擎交接复跑](CLOSEOUT85.md)** 已从空目录重建并完成同卡四组验证。每组 384 条，官方 BF16 5.393 秒，冻结 W8A8 3.624 秒，独立 FP16 PV 回退 3.257 秒，R44 3.022 秒，R44 对 BF16 提速 **1.7847×**。新同事从 [交接草稿](HANDOFF_R44.md) 的第二至第四节开始。原生 INT8 加载受阻，质量主对照使用冻结自研 W8A8。

[结果与取舍](RESULT_R44.md) · [时延、质量和区间](STAGE_R44.md) · [交接草稿](HANDOFF_R44.md) · [量化和流水](TECHNICAL_R44.md) · [实验日志](LOG.md)

以下保留前期研究记录，与本次交接复跑分开统计。单张 S5000，32K 输入、128 输出、8K 分块，图模式。主卡 [384 条自然生成](evidence/stage44-summary.json)相对官方 BF16 为 1.7561×，Prefill 1.773 s。保留原 INT8 物理 KV 及 Decode，FP8 E4M3 用于第 2–4 块的 45 层历史段，因果尾段和敏感层用 FP16。

* [同调度更换 PV 格式](evidence/same52-summary.json)，双缓冲 FP16 换为双缓冲 FP8，整请求省 187.38 ms。另一张卡同样对照省 207.56 ms。对比[厂商 FP16 单算子](evidence/layerstat68.json)，8K 新查询、32K 总 KV 在 48 层合计快 1.430×。
* [同合同 PyTorch 全量验证](evidence/alltest44.json)覆盖一条请求的 192 个层块，最大相对 L2 为 0.03922%。[相对冻结浮点 PV 的算法偏差](evidence/chain44all.json)有两处超过 1%，复查未重现。检索全对率存在批次差异，[去重成绩](evidence/domains72.json)不能作为所有任务质量等效的证明。
* [同卡独立引擎复跑](evidence/solo77-summary.json)每个配置均完成 384 题。建议交接复跑先用独立引擎。长时间交替三套配置曾发生设备异常，三组中断数据均剔除。未确定根因，处理方式见交接草稿第六节。

## 早期研究 · 保留复跑入口

**后续研究**　[分层 FP8 从 8 层保护降至 3 层](ADAPTIVE.md)。同进程 384 对整请求平均省 11.02 ms，同卡连续复跑相对官方 BF16 为 1.6672×。算法偏差检查通过，问答精度仍需扩样。下文保留此前结果。

该目录是独立研究分支 `research/pv-quant-s5000` 的入口。基于冻结交接 `ddcac941`，直接替换 S5000 的历史核与因果尾核。权重、物理 KV 页、Decode、请求长度和图配置沿用原版。**QK 为 INT8，混合历史 PV 为 FP8 E4M3，保护 PV 为 FP16。**

**早期配置保护 22 层，整请求 3.25419 s，相对同卡官方 BF16 为 1.6441×。** 384 条自然生成逐条都超过 1.6×。同前向的 9,216 个完整层输出相对冻结版合并 L2 为 0.2358%，单处最大 0.7374%。与冻结 W8A8 同为 199/384 题全对。保留 7 层快版 1.6598× 和同调度全 FP16 PV 对照 1.6261×。单算子从写页前计时，对厂商分页 FP16 为 4.692×，对额外测试的收集后连续 FP16 为 1.161×。

| 希望完成的工作 | 入口 |
|---|---|
| 了解各组速度、精度和限制 | [结果](RESULTS.md)、[时延、任务与置信区间](TABLES.md)、[概要图](summary.svg)与[研究日志](LOG.md) |
| 从新目录复建、验证、进入 vLLM | [芯片负责人交接草稿](HANDOFF.md)与[逐步运行脚本](replay.sh) |
| 核实从投影到恢复的输入、精度和页布局 | [数据流与数值合同](METHOD.md) |
| 开发新候选 | [暂存与标定](runtime.py)、[历史核生成](generate.py)、[等待顺序](overlap.py)、[因果尾核](boundary.py)、[实际派发](serving.py) |
| 检查数值与二进制 | [全量 PyTorch](reference.py)、[同前向逐层比较](one_compare.py)和[逐层热图](layer-map.svg)、[封存检查](seal.py)、[浮点保护检查](fp_seal.py) |

只想核验已提交的记录时，不需要登录服务器。在仓库根目录用带 NumPy 的 Python 3 运行。第 26 版是本轮候选。`verify_stage.py` 同时检查编译产物、图重放、同合同参考、保护策略、逐条计时和统计复算。不要使用 Python 的 `-O` 选项。所有输出可写到个人临时目录，仓库内的原始证据保持不变。

~~~bash
p=research/s5000_pv
e="$p/evidence"
w=$(mktemp -d)
python3 -B "$p/one_compare.py" "$e/common26.jsonl.gz" "$w/common.json"
python3 -B "$p/error_map.py" "$e/common26.jsonl.gz" "$w/layer-map.svg"
python3 -B "$p/verify_stage.py" --version 26 --check-stats --out "$w/verified26.json"
python3 -B "$p/verify_stage.py" --control "$e/fresh26-meta/control.jsonl.gz" \
  --study "$e/fresh26-meta/study.jsonl.gz" --expect-protected 7
python3 -B "$p/verify_stage.py" --control "$e/fresh26-meta/control.jsonl.gz" \
  --study "$e/fresh26-meta/study-guarded.jsonl.gz" --expect-protected 22
python3 -B "$p/offline.py" "$w/S5000-PV.html" --primary guarded
python3 -B "$p/plot.py" "$e/stage26.json" "$e/routes26reuse.json" "$w/summary.svg" --primary guarded
printf '%s\n' "$w"
~~~

离线报告可在 7 层与 22 层之间切换，`--primary pv` 会优先显示 7 层。要查看第 17 版的早期里程碑，执行 `python3 -B "$p/verify_stage.py" --version 17`。仓库只有输入摘要、逐条得分、输出摘要、对拍与计时记录，不包含模型、原始语料、实机激活或编译生成的研究库。

不要把诊断库作为候选。带时钟的主核使用额外状态缓冲区，必须通过 `bash research/s5000_pv/replay.sh clocks` 运行。删减计算的探针没有有效输出。正式验收按同卡、完整写页边界、无插桩、无前缀复用的结果进行。
