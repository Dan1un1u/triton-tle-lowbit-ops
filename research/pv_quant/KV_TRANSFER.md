# 天垓 150 直接读取昇腾 910C 的静态 K / V 表

**910C 的静态表可直接用于天垓。优先保留动态 K 与静态 V 的组合。** 它在双阶段验证中与动态 `full_select` 耗时相当，检索结果接近冻结版。全静态 KV 可以运行，现阶段还有约 0.21 秒的额外开销。默认配置暂时不变。

## 验证范围

Qwen3-30B-A3B-Instruct-2507，单板双 die，TP=2，32,768 输入，128 输出，8,192 新查询一块，页长 128。沿用天垓 `full_select` 的保护页、P 编码、分母和物理内核派发。表不参与选层。本轮用真实激活回放和自然生成验证算法。临时缓存、重写和检查会引入额外耗时，计时仅用于比较验证方案的实际开销，不能作为正式加速比。

910C 的来源是 `research/910c-pv-fusion` 的 `feb8d43`，对应 `fusion910c/tables.py` 里的 A 表。保留 BF16 表值，逐文件和逐层校验后做 FP32 乘除。没有从天垓激活反推这两张表。未引入按概率重新拟合的 V 表。

- 两端模型索引摘要、分词器摘要相同，都是 48 层、32 个 Q 头、4 个 KV 头、头维 128。两端各 480 个 Attention 权重/尺度张量的合并摘要不同。Q/K Norm 权重相同，Q/K/V 投影整数码和尺度均不同。相同的模型索引不能保证权重相同。
- 按原 rank、层、KV 头、通道寻址，每张表 2×48×2×128 个 BF16 数，每个 KV 头服务本 rank 的 8 个 Q 头。两条回放样本中，K 和 V 各 4 个逻辑头的通道 log 峰值与同编号表的距离始终最小。仅将其作为顺序合理性的交叉检查。
- 静态 K 在 Q/K Norm 和 RoPE 之后使用。K 除以各通道尺度，最近偶数舍入并饱和至 [-127,127]。Q 先乘所属 KV 头的 K 尺度，再逐 token 逐 Q 头动态量化。点积仍为 INT8×INT8，INT32 累加。K 组也改变 Q 的量化误差。
- 静态 V 将投影值按逐通道尺度编码。浮点页路径还原 V 或保留整数码在输出乘回尺度。混合路径中间页沿用天垓 16 相位舍入与补偿，最后按通道乘回 V 尺度，未启用 V 中心化。Decode 沿用天垓分页内核，将静态 V 尺度乘在合并输出处。
- 按两种阶段范围做对照。第一种只有 Prefill 使用静态缓存副本。第二种在 Prefill 末尾把静态页交给 Decode，后续 127 次图重放同时切换写页、Q 折算和输出尺度。每次切换只更新固定地址中的控制值和表，按每层每 rank 的设备计数检查单 token 写入。每个测试臂都从头执行同一条请求。

## 离线对照

在天垓冻结 W8A8 上分别采集 records 和 source 两条请求的 BF16 Q/K/V。四个块都采集，每个评估长度各取 48 层和 2 个 rank、每头 18 个查询位置。下列主表以未再次量化的 Q、K、V 在 FP32 下做 Attention 作为参考。分子分母各自求平方和再开方。这里的浮点计算用于隔离 Q/K/V 量化，不包括 P 舍入或最终 BF16 写回，也不等价于原始浮点模型。

| 输入 | KV 长度 | 天垓动态 | 仅换 910C K | 仅换 910C V | 910C KV | 天垓同文本重制 KV |
|---|---:|---:|---:|---:|---:|---:|
| records | 16K | 4.021% | 2.332% | 4.918% | 3.647% | 3.469% |
| records | 24K | 3.788% | 2.372% | 4.606% | 3.495% | 3.264% |
| records | 32K | 3.552% | 2.454% | 4.403% | 3.541% | 3.310% |
| source | 16K | 4.242% | 2.459% | 4.890% | 3.439% | 3.371% |
| source | 24K | 4.165% | 2.551% | 4.668% | 3.295% | 3.225% |
| source | 32K | 4.167% | 2.738% | 4.759% | 3.562% | 3.495% |

只换 K 在 6 个组合的合并 L2 都最低（只比较移植方案和动态基线）。32K 的 96 组层与 rank 中，分别有 55 和 53 组变好。并非所有层都受益。

### 控制标定文本

另固定原始 Q/K 的 FP32 概率，只量化 V。天垓在相同冻结模型上换两条标定文本，各自按通道取最大绝对值除以 127 并转 BF16。articles 是 910C 制表时的同一条开发长文，32,768 个输入 token 已核对摘要。以下只看 32K 尾块。

| V 来源 | records | source |
|---|---:|---:|
| 原动态 | 0.5515% | 0.6270% |
| 上轮 benchmark 文本，天垓重制 | 4.6152% | 5.4307% |
| articles 文本，天垓重制 | 2.6596% | 2.3864% |
| articles 文本，直接复用 910C 表 | 2.6592% | 2.3803% |

仅改标定输入，天垓静态 V 偏差就大幅下降。两条输入中，V 取整后超出 [-127,127] 的比例从 0.1260% / 0.3575% 降到 0.00257% / 0.00706%，接近 910C 原表的 0.00253% / 0.00707%。固定制表文本后，天垓重制与直接复用表的 V 单独偏差很接近。同文本重制的 K 配动态 V 得到 2.078% 和 2.650%，比直接套 K 表更低。实际检查点、上游实现和运行环境均有差异，不能从中分离某种硬件的贡献。上轮 V 诊断省略一层且固定量化 Q/K，口径略有不同。

## 实现检查

用 records 实机输入抽查 rank 0 第 24 层和 rank 1 第 47 层。Prefill 在倒序物理页表上全量比较 8192×16×128 个输出，K、V 和 KV 三种配置各两次，共 6 份。对静态写页做 CPU PyTorch 逐码比对，全部相同。无回退，同合同相对 L2 最大 0.00373%，低于 1%。Decode 用同一批尾块的最后一个位置模拟单 token，覆盖四个配置的末位置写页及合并输出。8 份抽查的 BF16 输出与按同一分块顺序模拟的 PyTorch 参考相同。抽查不能代替全层全步的精度验收。


## 自然生成

使用相同 24 条 32K 合成长文检索，每题按顺序找回 8 个六位数，贪心生成 128 个 token，不强制输出。每格为整题全对数 / 逐位置正确数，分母分别为 24 和 192。对照为天垓自研冻结版 W8A8 和研究版 `full_select`。本轮没有另跑厂商原生 W8A8。

| 配置 | 只在 Prefill 切换 | Prefill 和 Decode 一起切换 |
|---|---:|---:|
| 冻结 W8A8 | 16 / 176 | 16 / 176 |
| 动态 `full_select` | 14 / 172 | 14 / 172 |
| 仅静态 K | 15 / 173 | 17 / 174 |
| 仅静态 V | 18 / 179 | 17 / 177 |
| 静态 K 和 V | 15 / 172 | 17 / 175 |

只切 Prefill 时，V 相对 `full_select` 新增 4 题全对，原本全对的题无一退步。两阶段都切换时，KV 相对 `full_select` 新增 4 题全对，但也丢掉 1 题。双阶段只换 V 单独与冻结版配对，较冻结版赢 3 题、丢 2 题。三组输入逐题摘要相同，冻结版逐题得分一致。 本轮复用开发集，24 题只能筛选候选。单层 Attention 的浮点偏差和整模按位置命中数衡量不同目标，不能用一个替代另一个。

审计覆盖每条请求的两个 rank。四个 Prefill 块每块 48 层，候选均按 `select` 的层策略命中。未触发保护重算。两阶段测试每个 rank 的每层均核对 127 次 Decode 图重放中的静态 K/V 写页次数。

## 整模开销

单板双 die，vLLM `FULL_DECODE_ONLY`，仅 Decode 重放图。另用相同的固定输出轨迹做两组四配置平衡轮换，每配置 4 次。列值分别取中位数，整请求还包括首 token 和框架间隙。差值采用同组整请求中位数相减。

| 组别 | 配置 | Prefill (s) | Decode (s) | 整请求 (s) | 相对同组 full_select (ms) |
|---|---|---:|---:|---:|---:|
| A | frozen | 4.33140 | 1.99840 | 6.32572 | +638.52 |
| A | full_select | 3.78371 | 1.89534 | 5.68720 | 0.00 |
| A | full_ak | 3.94964 | 1.87820 | 5.83550 | +148.30 |
| A | full_akv | 3.96459 | 1.93083 | 5.90436 | +217.16 |
| B | frozen | 4.33781 | 1.98654 | 6.35390 | +665.50 |
| B | full_select | 3.78597 | 1.89163 | 5.68840 | 0.00 |
| B | full_av | 3.77756 | 1.89301 | 5.67848 | -9.92 |
| B | full_akv | 3.96613 | 1.93381 | 5.90009 | +211.69 |

双阶段只换 V 的整请求中位数减少 0.17%，分轮比较两快两慢，按持平处理。全 KV 两组都慢了约 0.21 s。只切 Prefill 且保留动态 Decode 的配置未单独计时。

静态组在常规动态写页之后另外生成静态页，最后一块还要把静态页复制到 Decode 缓存。Decode 保留原写入后再按开关改写。动态组也经过同一个诊断图。以上差值包含这些额外操作，未做分段归因。若继续开发，应先让静态方案在原缓存上一次写成，并保留动态对照做同场复测。

## 复跑

文件位于本研究分支的 `research/pv_quant`。在天垓服务器上，从包含冻结提交 `3a9fe8294e7a8cf4093a332083e8f65a12136090` 的仓库运行。先指向原静态表资产根目录 `PV_TABLES`，其下包含 `keyScale1/dev_k.json` 和 `vcal1/dev_scale.json`。运行脚本仅复制这两个文件至临时导出目录。手动选择同板相邻空闲 die 作为 `FLAGOS_T150_DEVICES`，单核重放另用空闲 `PV_DIE`。模型、固定轨迹及镜像要求见 [原始说明](ONLINE_PV.md)。

```bash
unset PV_BOTH_PHASES PV_WILLIAMS PV_RECALL_SUITE PV_TEACHER_DIR PV_LIVE_ARMS
export PV_REPO=$(git rev-parse --show-toplevel)
export PV_TABLES=/data1/flagos-qwen3-tiangai150/reports/orbitK-tables1
export PV_ARTICLE=/data1/flagos-qwen3-tiangai150/reports/orbitK-article/long-context.txt
# 在研究目录副本中运行采集，要求当前目录不存在 raw 子目录，或使用已有采集数据
bash orbit_capture.sh benchmark articles records source
# 只替换 Prefill，另保留一套动态 Decode 页
bash replay_online.sh recall frozen,full_select,full_ak,full_av,full_akv
# 两阶段均启用静态候选
PV_BOTH_PHASES=1 bash replay_online.sh recall frozen,full_select,full_ak,full_akv
PV_BOTH_PHASES=1 bash replay_online.sh recall frozen,full_av
PV_BOTH_PHASES=1 PV_WILLIAMS=1 bash replay_online.sh model frozen,full_select,full_ak,full_akv 4
PV_BOTH_PHASES=1 PV_WILLIAMS=1 bash replay_online.sh model frozen,full_select,full_av,full_akv 4
```

`full_ak` 只动 K，`full_av` 只动 V，`full_akv` 同时动 K/V。不能用原 `boundary` 的动态合成输入入口证明新分支命中。每组测试在 `DATA_DIR/requests.json` 中查每个 worker 的 `static_calls` 和 `decode_static_per_layer`。静态候选的 Prefill 预期每 rank 为 192。双阶段实验中每层的 Decode K/V 次数分别应为 [127,0]、[0,127] 或 [127,127]，动态对照均为零。配置和数据汇总见 [kv_results.json](kv_results.json)。

```bash
# PV_SOURCE 指向冻结源码导出，PV_INPUTS 依次用 records 和 source
# PV_CAL 依次用 benchmark 和 articles。三者均为绝对路径
bash kv_screen.sh local 32768 24576 16384 > screen.log
python3 kv_summary.py screen.log
bash kv_screen.sh verify 0,24 1,47
# Decode 独立检查需指向 PV_BOTH_PHASES=1 的 RUN_DIR/repo
PV_SOURCE="$DUAL_RUN_DIR/repo" bash kv_screen.sh decode 0,24 1,47
python3 kv_summary.py recall "$PREFILL_DATA_DIR/requests.json" prefill
python3 kv_summary.py recall "$BOTH_DATA_DIR/requests.json" both
python3 kv_summary.py recall "$VONLY_DATA_DIR/requests.json" vonly
python3 kv_summary.py timing "$TIMING_DATA_DIR/requests.json"
python3 kv_summary.py timing_v "$TIMING_V_DATA_DIR/requests.json"
python3 -B -m unittest test_online test_transfer test_kv
```

`kv_results.json` 中 `runs` 为服务器报告目录名和两枚 die 的编号。离线回放的偏差与饱和率表用百分数。单算子 `contract` 和 `decode_l2` 用比值。每条检索记录依次表示逐位置正确数、是否整题全对、忽略位置时找回的目标数。所有标定原文、表值和激活留在项目服务器侧。
