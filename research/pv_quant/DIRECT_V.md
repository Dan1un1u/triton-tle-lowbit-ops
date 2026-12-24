# 天垓 150 的静态 V 直写与前缀中心化

**保留 full_select 为默认方案。** 静态 V 直写和中心化在 32K 请求中分别减少约 64、67 ms 的 Prefill 时间，但 Decode 变慢，整请求仅净省约 0.3%–0.4%。64 条新检索上，两者整题得分均低于 full_select。

## 实验设置

沿用 Qwen3-30B-A3B-Instruct-2507 的天垓 W8A8 检查点，单板双 die、TP=2，单请求 32,768 输入、128 输出，分 4 块各 8,192。页长 128。vLLM 的 `FULL_DECODE_ONLY` 只在 Decode 重放图。没有更改交接冻结分支。实现来自 [直写器](direct_v.py)、[Prefill 暂存和 PV](online.py) 与 [单次导出上的接入脚本](inject_direct.py)。

| 名称 | 路径 |
|---|---|
| 原生 W8A8 | 相同的 compressed-tensors 检查点。关闭 portable，保留项目的 ixFormer 适配，走厂商 W8A8 线性和 MoE，Prefill 和 Decode 都用 ixFormer 浮点 Attention。该配置由项目接入，未宣称为厂商发布的完整推理配方。 |
| frozen | 天垓自研冻结算术策略，保留动态 K/V。 |
| full_select | 在自研路径中按层与上下文长度保护部分浮点 PV，其他内部页使用 INT8 PV。K/V 均为逐 token、逐 KV 头动态定标。 |
| full_direct | 保留 full_select 的 QK 和 P，改用 910C 的逐通道 V 表与单次物理写页，Decode 共用 V 码。 |
| full_center | 在 full_direct 基础上，仅对后续混合 PV 块做 V 中心化。 |

四个自研组使用同一个可切换写入器，动态组使用原量化公式，合并 Decode 输出时通道乘数为 1。这样可在进程内交替测试，动态组的计时也包含开关和统计开销。原生 W8A8 另起进程。每条候选请求核对两个 rank 的全部 48 层、4 块 Prefill、127 次 Decode 图重放、实际写页次数、派发和回退。静态组的旧缓存旁路计数必须为 0。

## 写页与 PV

- 投影和 RoPE 后的 K 保留逐 token、逐头动态定标。V 从投影 BF16 直接除以 [910C 原表](kv_910.py) 的逐通道尺度，最近偶数舍入、饱和到 [-127,127]，直接写 INT8 物理页。每 rank 含 2 个 KV 头，物理 V 为 [页, 头, 128 通道, 128 token]。沿用页内行尺度槽，静态 V 写 1。Decode 取原码，输出端乘回对应 V 的通道尺度。
- `full_center` 的首个 8K 块保持浮点 PV。写码同时做块内求和，另一次小归约得到每层每 KV 头每通道的中心 `round_even(15 × sum(Vcode[:8192]) / 131072)`。后续块使用前缀中心，不依赖未来 token。首块不应用中心。原码常驻物理页，暂存时对内部 INT8 页减中心并截到 [-128,127]，保护页使用未截断的 FP16 残差。输出先加回中心再乘 V 尺度，回退候选读取原码恢复值。该实验沿用天垓的 16 相位 P 舍入、偏差补偿和浮点保护窗口，只迁移 910C 的中心化方法。
- 首块归约临时区为每 rank 512 KiB，48 层复用。没有上一轮的第二套静态 V 页、跨阶段整份复制或 Decode 先动态量化再覆盖。仍需将物理页暂存为 Prefill 核需要的布局。

### 单层写页

同一 die，records 真实输入的 4 个 rank/层组合。每次图回放连续写四个块，不含 QK、PV 或 Decode。旧静态路径包括最终把 32K V 复制进 Decode 缓存。每组 8 次热身、32 次计时。表中是四个用例各自中位数的中位数。

| 写入方式 | 毫秒 |
|---|---:|
| 旧动态写入器 | 0.3322 |
| 上轮静态 V，双份量化和交接 | 1.1532 |
| 新写入器，动态组 | 0.3688 |
| 静态 V 直写 | 0.3829 |
| 静态 V 直写并计算中心 | 0.4047 |

直写相对旧静态验证路径减少 66.8% 的写页时间。该收益仅衡量去掉重复工作。直写比同场动态写入多约 14 微秒，不能将单层收益直接乘层数作为整模收益。

## 正确性与误差来源

两条独立输入，倒序物理页，覆盖第 16、24、36、47 层和两个 rank。每组 8 个实例，三种配置共 24 份完整 8K×16×128 尾块输出。K 码与尺度和动态回放一致，静态 V 码与 CPU PyTorch 一致，中心逐通道相等。对同合同 PyTorch 参考的最大相对 L2 为 **0.00425%**，小于 1%。另模拟最后一个位置的单 token Decode，24 份均与分块 PyTorch 参考的 BF16 结果相同。该检查未逐步覆盖所有层的真实生成。

### 只看 PV 量化的增量偏差

以相同量化 QK、相同 V 还原值的浮点 PV 为参考。两条真实输入、每头 18 个采样查询位置，按所有混合层和 rank 的平方误差及参考平方和合并。分层全浮点的块不纳入。U 和 H 仅做数值诊断。

| KV | 动态 V | 静态 V | 静态 V + 中心 | U 去掉残差截断 | H 用首块范围约束中心 | 中心化改善组数 |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 0.11167% | 0.10129% | 0.10523% | 0.09739% | 0.09797% | 137/168 |
| 24K | 0.08910% | 0.07720% | 0.07736% | 0.07528% | 0.07559% | 155/188 |
| 32K | 0.07332% | 0.06669% | 0.07277% | 0.06519% | 0.07022% | 130/188 |

U 让中心化残差可以超出 INT8 表示范围，仅用于分离截断影响。H 把中心约束到首块所有值减中心后仍可用 INT8 表示的范围，未来块仍可能越界。在 32K 上，records 的中心化误差由 0.05441% 降为 0.05169%，source 由 0.07550% 升为 0.08665%。少数层的额外误差抵消了多数层的改善。

若固定同一份量化 QK，改为投影后未量化的 BF16 V 做浮点 PV 参考，32K 动态、静态和中心化三组的总偏差分别为 **0.619%、2.183%、2.183%**。其中静态 V 编码本身的偏差为 2.182%。这项诊断包含算法量化损失，不适用实现对拍的 1% 门槛。

## 整模速度

同一张天垓板（die 4、5）上的固定输入与输出轨迹。四个自研组按 Williams 顺序交替，先后两批各 8 轮，第二批交换排列，两批间独立启动一次 ixFormer W8A8 对照。下表为各阶段和整请求分别取中位数，单位秒。最后一列仅以本次 ixFormer W8A8 的整请求为分子，未重跑 BF16。

| 配置 | Prefill | Decode | 整请求 | 对原生 W8A8 |
|---|---:|---:|---:|---:|
| ixFormer W8A8 | 5.75165 | 2.61583 | 8.36691 | 1.000× |
| frozen | 4.34348 | 1.94032 | 6.28784 | 1.331× |
| full_select | 3.79779 | 1.84186 | 5.64969 | 1.481× |
| full_direct | 3.73430 | 1.88763 | 5.63129 | 1.486× |
| full_center | 3.73106 | 1.89009 | 5.62883 | 1.486× |

相对 full_select，直写和中心化在 16 轮中每轮 Prefill 都更快，整请求各有 14 轮更快。合并中位数各净省 18.4 和 20.9 ms。两批分别比较整请求中位数，直写省 12.7 和 2.7 ms，中心化省 50.1 和 3.6 ms。中位数不具有可加性。中心化同直写相比，两批优势不一致。

Decode 从动态 V 切到静态 V 后，仍保留每行尺度槽，尺度改写为 1，最终归并乘回 V 的逐通道尺度。动态控制组也执行归并乘法，因子为 1。静态组的写页分支、值分布和算子执行时间都可能变化。此轮没有 Decode 内部的分段计时，不能把近 46–48 ms 回退全部归因于某一步。

## 新增 64 条长文检索

使用 216–279 号新样本，英文表格、中文记录和 XML 三种格式，每条 8 个六位数，分布在不同 4K 区间。每条自然贪心生成 128 token，不固定输出。两套验证组分别在同一张板上轮流运行四个自研配置。原生组在另外两张板上独立执行，逐题核对输入摘要。这些不同板的自然生成不计入同卡性能对照。

| 配置 | 整题全对 / 64 | 逐位置正确 / 512 | 无序找回 / 512 |
|---|---:|---:|---:|
| ixFormer W8A8，修复后主对照 | 40 | 468 | 468 |
| frozen | 39 | 452 | 453 |
| full_select | 41 | 455 | 461 |
| full_direct | 37 | 458 | 458 |
| full_center | 38 | 456 | 457 |

与主对照逐题比较，直写赢 6 题、丢 9 题，中心化赢 6 题、丢 8 题。两种静态配置的逐位置得分分别低 1.95 和 2.34 个百分点。另一次原生 W8A8 为 35 题、447 个位置，观测到运行间波动。两次的 64 条输入摘要相同，40 条的 8 个位置命中情况相同，4 条的完整 128 token 摘要相同。未独立定位波动来源。两次结果不能当作统计置信区间。三种自研候选均只跑过这 64 条一次，不能宣称已证明与原生 W8A8 等效。

**后续决策。** 以 full_select 为默认，保留静态直写供进一步定位 Decode，中心化作为实验开关。优先对同一批真实 V 分开测单 token 写页、读页、分片 PV 和输出归并。在新增部署前，用多轮配对自然生成和其他任务检查稳定性。

## 复跑

入口在研究分支 `research/pv_quant` 下。镜像和冻结提交依赖见 [上一轮复跑说明](KV_TRANSFER.md)。下列命令都在该目录运行。按空闲情况设置同板相邻两枚 die。不同实验可以重新选板，一组计时内固定同板。每个脚本创建新目录，原始实验目录名见 [direct_paths.json](direct_paths.json)。

```bash
export PV_REPO=$(git rev-parse --show-toplevel)
export PV_TABLES=/data1/flagos-qwen3-tiangai150/reports/orbitK-tables1
export FLAGOS_T150_DEVICES=4,5   # 示例，按空闲板修改
unset PV_BOTH_PHASES PV_RECALL_SUITE PV_WILLIAMS PV_TEACHER_DIR PV_LIVE_ARMS
PV_WILLIAMS=1 bash replay_online.sh model frozen,full_select,full_direct,full_center 8
PV_RECALL_SUITE=time bash native_recall.sh
PV_WILLIAMS=1 bash replay_online.sh model frozen,full_center,full_direct,full_select 8
for suite in 7 8; do
  PV_RECALL_SUITE=$suite bash native_recall.sh
  PV_RECALL_SUITE=$suite bash replay_online.sh recall frozen,full_select,full_direct,full_center
done
```

下游与速度分开测。原生自然生成入口沿用单配置检索脚本，样本名称从整模配置读取。首轮曾误用 BF16 标签，修复后两组原生数据已重新生成。主表使用修复后的结果。首轮另作波动对照，汇总器核对两套生成脚本只有标签一行不同。核验时同时检查模型路径、量化类型、两个 rank 的 ixFormer 调用日志和关闭 portable 的设置。

```bash
# DUAL_RUN_DIR 指向上述任一自研组的 RUN_DIR，注入后的源码只读挂载
export PV_SOURCE="$DUAL_RUN_DIR/repo"
export PV_DIE=6   # 示例，选择空闲 die
r=/data1/flagos-qwen3-tiangai150/reports
export PV_CAL="$r/pvnext-f9v3tnxs-capture"  # 仅满足共用挂载，尺度只读 910C 表
export PV_INPUTS="$r/pvnext-ycspdcs4-capture"
bash kv_screen.sh direct 0,24 1,47 0,36 1,16 > check1.log
bash kv_screen.sh writer 0,24 1,47 0,36 1,16 > writer.log
bash kv_screen.sh pinned 32768 24576 16384 > records.log
bash kv_screen.sh residual 32768 24576 16384 > res1.log
export PV_INPUTS="$r/pvnext-y677bhlb-capture"
bash kv_screen.sh direct 1,24 0,47 1,36 0,16 > check2.log
bash kv_screen.sh pinned 32768 24576 16384 > source.log
bash kv_screen.sh residual 32768 24576 16384 > res2.log
```

按 `direct_paths.json` 的结构建立本次路径清单，`repeat` 代表反向轮换，`first_` 四项复用历史标记错误的存档，只用于核对本次历史重复性。独立新复跑不必重新制造错误标签，删去路径清单中所有 `first_` 项即可汇总新数据，建议写绝对路径。整模和检索项使用 DATA_DIR，三个 ix 项使用对应原生 RUN_DIR 下的 native.log，其余各项为上面输出的日志。服务器在报告目录下用 `python3 "$SRC/direct_summary.py" "$SRC/direct_paths.json"` 可复核存档，SRC 为研究脚本目录。新复跑应改用自己的路径清单。仓库仅保留去除文本与模型输出的 [汇总与逐题计数](direct_results.json)。本地可运行 `python3 -B -m unittest test_online test_transfer test_kv test_direct`。
