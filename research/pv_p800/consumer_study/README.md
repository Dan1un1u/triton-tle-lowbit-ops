# 共享 V 时，P800 的整数 PV 还能省多少时间

[返回主报告](../REPORT.md) · [原始量化与搬运路径](../DATAFLOW.md) · [七组标定下的可选区域](REGIONS.md) · [首批实测与上界](TIME.md) · [P 与 V 的读写量](TRAFFIC.md)

本轮固定 `prefix-live-local` 的图、算子、路由和分块，研究 PV 本身对整模的贡献。**内部判断线为同调度下整请求净省 1%。** 比较有两个起点。一是把整数窗口全部关闭，只在 PV 改回 FP16。二是现有 P127 表，判断继续改选区还能拿到多少增量。两者都保持 INT8 QK、原有物理 KV 和其余 W8A8 路径。此处全浮点 PV 与整模 BF16 是两个不同参照。

## 本轮决策

**保留现行 `prefix-live-local`，多数位置继续使用 FP16 PV。** 对照为同一套 W8A8、同一个 K640、同样的页长与调度，仅把 PV 整数窗口清零。384 个整请求全部获得净收益，但测得的 0.284% 距内部 1% 判断线还有 31.08 ms。原来已获得的整模加速包含投影、解码和数据布局等多项改动。不能都归因于整数 PV。

![同调度配对计时和三任务命中率](../figures/consumer_request.png)

| 要核对的判断 | 直接证据 |
|---|---|
| 独立复跑是否一致 | [关掉整数 PV 的九对复跑](CONTROL.md)核对主核摘要、实际派发、PyTorch 全量输出和同卡 FP16 计时。分开启动的绝对时延仅用来复现。 |
| 每请求省多少 | [两批固定轨迹](REPEAT.md)平均 12.13 ms。[同题交叉计时](PAIRED.md)平均 12.31 ms，95% 区间 12.02–12.68 ms。观察到的时间包含真实修复、路由及后续层变化。 |
| 共同历史都用同一种精度是否划算 | 每次载入 V 的任务内部已经共用一种布局。跨两个块额外绑定没有消除再次读取，首批 96 题比现行表慢 4.32 ms。[四组整模](ENGINE.md) · [放宽到两波分开选的 16 种组合](WAVES.md) |
| 还能否靠换区达到目标 | 原保护下按层块择快的主核最多省 12.39 ms，独立复核省 12.31 ms，比同批现行多省 0.48 ms。[择快后重新计时](CONFIRM.md) |
| 为什么不选最快表 | 它在双语输入的一个层块超过 1%。现行表在三类留出实机输入的 288 个完整层块中最差 0.926%。[全量复核](HELD.md) |
| 能否向其他芯片借鉴 | 三端都能用整数矩阵乘。P 的尺度共享、V 的复用集合和硬件每次累加允许的恢复粒度不同。[对比和重新启动研究的条件](CROSS_DEVICE.md) |

## 固定接口时，精度和速度分别限在哪里

![两批选区的累计节省、行补偿与逻辑读写](../figures/consumer_design.png)

1. 一层在一次长段调用中有四个 KV 头。允许将四个窗口联合选择，测量整个两波程序，再向上对 96 个层块求和。原保护按七个标定请求的逐层误差 0.4%、逐头 0.6% 和最少行数筛选。用严格表和仅保留层误差 1% 的表做两轮对照。见[实测表的上界](CEILING.md)和[假设敏感性](LIMITS.md)。
2. 在预设起点与长度的网格上实测每个可行宽度组合的代表位置。再用全部连续区间分析遗漏的宽度和起点。没有测到的时延只给[达到 1% 所需的额外增益](REACH.md)，不把推算时间写成实测。
3. 把数值尺度拆成离线、上游生成的行倍率和每面板恢复倍率。[抽样与重新选区](SCALES.md)和[连续位置](DENSE.md)都只评估误差。最差层块、合并 L2 和保留原精度规则时的可行域是不同指标。各项差异的硬件前提见[三端实现比较](CROSS_DEVICE.md)。

## 共享发生在哪一层

1. 同一层的 32 个查询头按 8 比 1 共享四个 KV 头。物理页只保留一份编码。长段先有浮点 V 暂存。每次载入一个面板，由当前任务决定在片上生成哪种矩阵操作数。`PV_LOCAL` 的双布局实验未启用。区间内用 DMAI 读时转换，区间外走浮点。不要把临时载入与常驻缓存混为一谈。
2. 一个单任务有 512 行，双任务有 1,024 行。同一面板的 8 或 16 组 64 行共用这一次载入的 V。每个 KV 头有 56 个双任务和 16 个单任务，现行控制字让 72 个任务的选择一致，仍分别载入 V。第一波 192 组双任务，第二波 32 组双任务和 64 组单任务。硬件整数操作数不需要在两波之间保留。
3. 24K 和 32K 调用还会访问共同的历史键。强制跨调用同精度可以简化上游预编码选择，但现行路径没有缓存预打包结果，不能把这项约束算作省掉一次 HBM 访问。另做共同历史一致和所有位置一致两种受限选择。

[生产派发](../../../src/lowbit_ops/backends/kunlun_p800/prefill/late_mixed_stripes.py) · [任务顺序](../../../src/lowbit_ops/backends/kunlun_p800/prefill/mixed_stripe_grid.py) · [读取与矩阵接口](../../../src/lowbit_ops/backends/kunlun_p800/native/p800_pv_pipeline.hpp) · [两波不同选择的审计](consumer_waves.py)

## 预先固定的判断规则

- 用单卡 P800、Qwen3-30B-A3B-Instruct-2507、并发 1、32,768 个输入、128 个输出、分块 8,192，vLLM `FULL_DECODE_ONLY`，每条请求实际重放 127 次 Decode 图。关闭前缀缓存和 XProfiler。保留原有投影、专家路由、采样和提前读回。
- 现行整数区间不包含第一面板、非完整历史与因果段。每个头在一次调用内最多一个连续区间。24K、32K 以外不切换 PV。P127 采用 64 行共享峰值，分子和分母使用相同整数码。V 的上游表示、整数倍率及额外分母列沿用冻结合同。
- 原保护条件使用七种非计分实机输入。每层块抽样相对 L2 至多 0.4%，每 KV 头至多 0.6%，被选头每类至少 1,024 个有效行。另算仅约束层误差 1% 的宽松情形，仅用于上界。再用三种未参与拟合的输入单独审计。落地检查用完整层输出，算法偏差与同精度 PyTorch 误差分开列。
- 主核计时基于同一批 96 份真实输入，K640 两次发射组成一次测量。每轮随机打乱次序，每测完一组至多 16 个选项就插入一次浮点 PV 对照。取同层浮点基准与候选各自中位数之差。穷举已测时延表时使用奇数轮选择、偶数轮验证，反向再做一次。另起一次回放检查入选方案，不能将回放各层节省之和直接标作整请求收益。
- 整请求只比较同一进程的现行表、全关闭、共同历史一致、严格标定下已测位置取快四组。轮换每组次序。在发请求前完成表切换、请求结束后核对设备控制表。固定轨迹隔离采样变化，另取 96 题自然生成检查路由和任务变化。试验不设置改变生产默认值的开关。严格择快表仅用于测量上限。双语层块 183 的完整输出相对浮点 PV 偏差达到 1.016%，禁止将这张表作为已通过精度复验的部署配置。
- 硬件现有的一次矩阵调用只使用一个恢复系数。行补偿实验先假设所有行在进入 P127 前已获得免费的正倍率，同样作用于未量化区。在末端分子与分母一起消去。另用真实查表数据试算把倍率前移到指数输入引起的额外误差。这是数值假设，不能当作已得到逐行转换硬件支持。
- 只比较净收益。若实际整模增量明显落在 1% 以内，保留原方案和有价值的负结果。更改矩阵接口、重新排布查询或重写 Softmax 不属于本轮上界的适用范围。

### 更新倍率的频率和恢复位置

![每组行数、补偿位置与单倍率的条件时间界](../figures/consumer_factors.png)

看[分组比较](GROUPS.md)、[联合选择补偿的条件上界](FREE_FACTORS.md)、[实机指数表的舍入](FOLD.md)、[小权重与查表位置](PHASE.md)和[跨芯片比较](CROSS_DEVICE.md)。固定当前窗口的误差和重新选择最大窗口后的误差应分开看。每个面板分别恢复需要矩阵输出提供足够的倍率，否则还得计算向量恢复和临时存储的时间。

## 先复跑整模和同调度对照

下面有两种复跑。只想复核结论时在本目录执行离线核验或只跑整模。需要重做选区研究时再进行后面的全层实机回放。不同批次的复跑可以用不同空闲板，同一次比较中的各项必须共用一张物理卡。

### 复跑四组整模

1. 按[阶段复跑](../prefix_study/README.md#只复跑阶段成绩)设置本人的新目录 `OUT`，先完成 `base`、`fixed`。以下命令从项目根目录开始，保留这些环境变量。再次做对照前另起一个新的 `COMPARE` 目录和新运行名。题库、同卡要求、镜像与主试验一致。
2. 独立目录只将策略从 29 改为 24，关闭后两块整数 PV。重新准备并跑九对和四块整算子。两个目录都取各自专家派发为 `candidate` 的结果。策略 24 仍有 INT8 QK 和 W8A8 投影。
3. 再由现行目录启动同一进程内的交叉试验。固定输入和自然生成分开启动。每个进程内全部配置共用一份运行环境。切换发生在请求之外，参数仅驻留在个人测量进程，未修改原库。
4. 汇总工具按本轮 `fixed.json` 检查物理卡、K640、短核和运行脚本的摘要。所有新结果写到仓库以外。程序会核对提交与原有二进制入口，开发新 kernel 时应另做完整验证。不要覆盖归档证据或跳过校验。

```bash
set -euo pipefail
L=research/pv_p800
C=$L/consumer_study
P=$L/prefix_study
BASE="$OUT/prefix-live-local"
COMPARE="$OUT/check-pv"
OFF="$COMPARE/prefix-live-local0"
mkdir "$COMPARE"
for stage in prepare fixed boundary; do
    python3 -B "$L/replay_case.py" prefix-live-local0 "$OFF" "$stage"
done
PV_CONSUMER_PLAN="$C/common_plans.json" bash "$P/lengths.sh" "$BASE" length_consumer_fix_x 16 0
PV_CONSUMER_PLAN="$C/common_plans.json" bash "$P/lengths.sh" "$BASE" length_consumer_nat_x 1 96
PV_CONSUMER_PLAN="$C/common_plans.json" PV_CONSUMER_COMPLEMENT="$BASE/run/results/length_consumer_nat_x.json" \
  bash "$P/lengths.sh" "$BASE" length_consumer_pair_x 1 384
python3 -B "$C/check_streams.py" --base "$BASE" --off "$OFF" \
  --extra "$BASE/run/results/length_consumer_pair_x.json" \
  --fixed "$BASE/run/results/length_consumer_fix_x.json" \
  --natural "$BASE/run/results/length_consumer_nat_x.json" --out "$COMPARE/summary"
```

第一轮用 96 个不同的层块快照做主核回放。整模对照无需保存这些快照。最后的 384 题命令仅补未运行的 288 题，只切换现行表和全关。做快速检查时可以略过补充步骤，并去掉汇总命令的 `--extra` 参数。计时越接近毫秒级，应越重视同一进程内轮换的配对差与区间。独立目录复跑的中位数用于确认验收口径与实际入口。

### 可选的独立启动顺序对照

[本次测量](STARTS.md)同卡另起四个目录，顺序为混合、浮点、浮点、混合。每组原样准备、检查全量尾块并执行九对专家派发。独立启动只能检查进程和顺序敏感性。评估约十毫秒的改动优先使用上文同引擎交叉对照。

```bash
bash "$C/repeat_process.sh" "$COMPARE/processes"
python3 -B "$C/starts.py" --root "$COMPARE/processes"
```

### 单独复核相同物理页序下的质量

[384 题同页序结果](PAGES.md)中，现行混合 PV 与同调度浮点 PV 的三任务等权得分相差 +1.04 个百分点，95% 区间为 −2.08 至 +4.17 个百分点。

[第一批 96 题](ENGINE.md)和[完整配对计时](PAIRED.md)在连续请求间切换 PV，分配器可能使用不同的物理页顺序。为了单独观察算法偏差，按下面的命令轮转每四题，实际读回每个块的页表。核对相同物理页的四个前缀和最终 257 个页号，再计分。前 16 题还会再跑两组相同配置作为对照。页表检查额外引入同步，时间不能用于报加速。

```bash
PV_SAME_PAGES="$C/common_plans.json" bash "$P/lengths.sh" "$BASE" length_consumer_pages_a 1 384
python3 -B "$C/page_score.py" --base "$BASE" --run "$BASE/run/results/length_consumer_pages_a.json" --out "$COMPARE/page-comparison.md"
```

执行时保持 `PV_CONSUMER_PLAN`、`PV_CONSUMER_COMPLEMENT` 未设置。该测试依赖当前 260 页池形成的四请求页序周期。实际页序不合时会终止，不能跳过检查。运行时不修改页分配器。与之前题库使用相同题目和评分规则，答案不重复计数。

## 全层研究的输入与复跑

所有命令从仓库根目录执行。按[阶段复跑](../prefix_study/README.md#只复跑阶段成绩)得到 `BASE`，它指向完成过九轮对照的 `prefix-live-local` 案例根目录，包含 `run`、`source`、`case.json`、`boundary.json` 和 `fixed.json`。下列 `PROBE` 必须是新的个人实验目录。使用[原项目的同卡环境检查](../../../docs/p800-owner-quickstart.md)，新开目录，切勿覆盖其他成员的环境。

需要两组不随仓库发布的材料。`STATES` 是本轮 SF29 固定轨迹的层输入目录，包含 `tail-layer-96.pt` 至 `tail-layer-191.pt`。原始输入逐层摘要放在 [region_inputs.json](region_inputs.json)。`CALIBRATION` 下有十个目录，名称为 `base`、`memo`、`program`、`stream`、`repeat`、`tables`、`logbook`、`columns`、`bilingual`、`dialogue`。每个目录放同一条非计分输入的全部长段层状态。重采的新状态需单独生成并记录新证据，不要放宽归档摘要来冒充相同输入。

```bash
set -euo pipefail
L=research/pv_p800
C=$L/consumer_study
P=$L/prefix_study
export P800_TIMEOUT_SECONDS=16200
PROBE="$COMPARE/probe"
test ! -e "$PROBE"
python3 -B "$C/stage_trials.py" "$BASE" "$PROBE"
PV_STATES="$STATES" bash "$L/lab.sh" run "$PROBE" time_bank.py --out pilot --ids 96 97 144 191 --smoke
PV_STATES="$STATES" bash "$L/lab.sh" run "$PROBE" time_bank.py --out strict --plans region_inputs.json --rounds 9
PV_STATES="$CALIBRATION" bash "$L/lab.sh" cpu "$PROBE" row_compensation.py --dense --out gains --workers 6 --threads 2
bash "$L/lab.sh" cpu "$PROBE" pack_costs.py --folder gains --output consumer_gain_cost.npz
PV_STATES="$STATES" bash "$L/lab.sh" run "$PROBE" time_bank.py --out loose --plans relax_inputs.json --rounds 5
PV_STATES="$CALIBRATION" bash "$L/lab.sh" cpu "$PROBE" fold_check.py --out fold
PV_STATES="$CALIBRATION" bash "$L/lab.sh" cpu "$PROBE" grouped_scales.py --out groups --export consumer_groups.npz
PV_STATES="$CALIBRATION" bash "$L/lab.sh" cpu "$PROBE" phase_check.py --out phase
PV_STATES="$STATES" bash "$L/lab.sh" run "$PROBE" confirm_bank.py --plans plans.json --out confirmation.json
PV_STATES="$STATES" bash "$L/lab.sh" run "$PROBE" consumer_waves.py --out waves
python3 -B "$C/check_probe.py" --base "$BASE" --probe "$PROBE" --clocks --confirmation --waves --out "$COMPARE/check.json"
```

逐行测试会消耗服务器 CPU 和内存带宽，与正式计时错开。区间代价文件只保存误差平方和、计数、能量与拟合统计，不包含原始 QKV、模型权重、测试题或答案文本。

开始新一轮前，将脚本和归档读数保留在不同目录。数值部分的 Python 依赖为 NumPy。保持 Python 断言开启。选择区间和测量性能使用独立脚本。参考 [原标定说明](../EXTENSIONS.md) 与 [实机输入采集说明](../README.md)。


### 复核未参与原标定的输入

这一步可单独运行，使用 `HELD` 指向历史三类留出材料的根目录。该目录下必须有 `results/freshmix.json`，以及三个原始目录 `calibrate-columns`、`calibrate-bilingual`、`calibrate-dialogue`。完整层回放额外对照采集路径，不能用自行生成的短序列替代。与前面 CPU 抽检不同，这里用设备端所有行和完整修复。先试两份，再补齐剩余的 286 份。

```bash
PV_STATES="$HELD" bash "$L/lab.sh" run "$PROBE" held_replay.py --out held-pilot --domains bilingual --ids 151 183
PV_STATES="$HELD" bash "$L/lab.sh" run "$PROBE" held_replay.py --out held --skip-pilot
python3 -B "$C/check_probe.py" --base "$BASE" --probe "$PROBE" --held "$PROBE/held-pilot" "$PROBE/held" --out "$COMPARE/check-held.json"
```

`check_probe.py` 只读本次 `BASE` 的同卡证明和私有的运行结果。输入和选区沿用归档清单，允许换空闲物理卡。若没有实机输入，可用下面的离线检查重算数值结果、导出表和计时汇总。每个原始时间表内部先做差，不把两批不同进程的绝对时间直接相减。

### 在普通 CPU 上复核公开结果

在完整研究分支的根目录用 Python 3 和 NumPy 执行。归档复核不访问模型、硬件或远程路径，不写入新证据。默认按已测的组合复核。加 `--full` 重新枚举原有保护及放宽后的宽度和位置。

```bash
python3 -B research/pv_p800/consumer_study/verify.py --full
```

`verify.py` 检查归档设备、输入、组合、输出摘要和文档与数据的一致性。公开统计量支持从误差平方和及原始计时开始重算。重新生成指数和全量 Attention 输出仍需私有输入。请将新结果留在自己的试验目录，勿将 `--build` 或导入原始设备数据的选项指向归档文件。
