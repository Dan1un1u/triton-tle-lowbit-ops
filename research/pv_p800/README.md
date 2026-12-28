# P800 生产 Attention 的混合 PV 研究

本目录随 `research/pv-quant-p800` 提供。基于 `handoff/p800-kernels` 的 `7e43e38349001910135d9ce33f51a4cf93b82fda`，以 Qwen3-30B-A3B-Instruct-2507、单板 TP=1、并发 1、32,768 输入、128 输出、8,192 chunk 为主。另测同一配置下的 8K、16K、24K 独立输入。先看[研究报告](REPORT.md)、[早期同卡消融](SCORECARD.md)、[量化和存储位置](DATAFLOW.md)、[阶段耗时图](figures/timeline.png)及[原环境说明](../../docs/p800-owner-quickstart.md)。所有命令从研究仓库根目录执行。

**阶段结论。** 继续采用 `prefix-live-local`。单卡 32K 正式对照为 4.282 s，相对官方 BF16 为 1.663×。单独切换 PV 的 384 道自然生成题平均只省 12.31 ms（0.284%）。[同调度计时、物理页序和复核命令](consumer_study/README.md)用于分清 PV 对整模的贡献。[条件上界](consumer_study/CEILING.md)和[硬件差异](consumer_study/CROSS_DEVICE.md)给出停止扩大整数区域的依据。

复现短块和解码调度先跑 [prefix-live-local](prefix_study/README.md#只复跑阶段成绩)，参看[四档实测](prefix_study/RESULTS.md)。复核现行方案中的 PV 收益时，在同一轮中对比 [`prefix-live-local` 和 `prefix-live-local0`](consumer_study/CONTROL.md)，再用[同题交叉](consumer_study/PAIRED.md)估计净收益。只有复跑早期消融时才使用 `early-flags` 和 `early-flags0`。在[12 个独立目录的正反序复测](EXPERIMENTS.md#trial-116)中，前者为 4.34847 s，后者为 4.35585 s。前者的 384 题自然生成平均 4.46460 s，208 题命中。复现小幅收益时还应核对[按题轮换实验](EXPERIMENTS.md#trial-112)，勿把历史冻结版的质量问题计作 PV 收益。模型口径为四个 Prefill 块和 127 次 Decode 图重放。完整调用及单算子边界见下文。

## 1. 复现所需材料

- 使用研究分支的完整 Git 历史。每个命名方案会定位到实际构建时的提交，单独在工作目录创建副本，给副本写入配置，保留实际调用符号。换配置或换物理卡都新建试验目录。不要在已有目录里重新 prepare。
- 按交接手册在宿主机确认空闲卡，用 PCI 地址关联设备节点与 UUID。导出 `P800_DEVICE`、`P800_UUID`、`P800_MODEL_DIR`、`P800_TAIL_FIXTURES`、`P800_FLAGTREE_DIR`。每个命令使用单独的离线容器，检查设备 UUID。选卡只需在同一组比较中保持一致。
- 从原始交接材料取得两份真实尾块输入（144、191）和基线二进制。做完整边界时还需导出 `PV_PAGES_DIR` 指向官方 BF16 未改写的五份物理页快照目录（四个上下文层 0 和尾块层 47）。做自然生成时设置 `PV_CASES` 指向独立的天垓同题数据目录。它们不包含在 Git 内。
- 使用本研究分支最新提交中的 `replay_case.py` 及配套驱动。脚本从本地 Git 历史提取对应内核源码。请勿用旧驱动替换 `boundary.py`。旧的 xvLLM 初始化顺序可能触发 `vllm._custom_ops` 循环导入。
- 准备仓库外、有足够剩余空间的 `RUNS`。全层捕获另需预留数十 GB。勿用 Python `-O`。保留实验目录中的日志和 JSON，公开时只提交去标识汇总。

**复跑当前最佳配置。** 设置好上述设备和输入后，按[独立请求复跑](prefix_study/README.md#只复跑阶段成绩)的 `base → fixed → check` 依次执行，再按[同调度对照](consumer_study/README.md)隔离 PV 的作用。下面的命令仅用于重建早期阶段对照。

```bash
set -euo pipefail
umask 077
lab=research/pv_p800
: "${RUNS:?choose a private directory outside Git}"
mkdir -p "$RUNS"
export P800_TIMEOUT_SECONDS=14400
case_run() { python3 -B "$lab/replay_case.py" "$1" "$RUNS/$1" "$2" --official-repeats 9; }
candidate=early-flags
control=${candidate}0
case_run "$candidate" describe
case_run "$control" describe
```

## 2. 早期消融复跑

下文沿用上面的 shell 环境。`candidate` 与 `control` 使用同一长核二进制，`control` 仅将混合 PV 的整数区间清零，保留正常的 INT8 QK。对照和候选都要在新目录各自启动。

```bash
for cfg in bf16 w8a8 frozen aa; do
    case_run "$cfg" prepare
    case_run "$cfg" fixed
done
for cfg in "$control" "$candidate"; do
    case_run "$cfg" prepare
    case_run "$cfg" fixed
    case_run "$cfg" boundary
done
python3 -B "$lab/fixed_report.py" "$RUNS/fixed-comparison.json" \
    "bf16=$RUNS/bf16" "w8a8=$RUNS/w8a8" "frozen=$RUNS/frozen" \
    "$control=$RUNS/$control" "$candidate=$RUNS/$candidate"
```

- `aa` 在冻结提交重编原 K640。先核对它与 frozen 的 SHA、输出、峰值、分母和保护标志。相同 SHA 的跨轮波动可大于 PV 的净增益。
- `fixed` 先对研究版跑原 `tail.sh timing`，再跑无 XProfiler 的九对整模。官方两臂分别做九轮。自研内部 stock/candidate 切换专家路由，比较 Attention 时只取**不同目录** `run/device-route-verified-summary.json` 的 `medians_s.candidate`。固定输出只用于计时，不能用输出哈希证明模型质量。
- 检查 `fixed.json`、`boundary.json`、`case.json`。每请求 192 层次 QK，24K/32K 每段 48 层 × 两次长核，各 96 次。核对单测与整模的 `long_history_sha256`、`long_history_binaries`、短核摘要和面板政策。图模式沿用 `FULL_DECODE_ONLY`，Decode 有 127 次图重放。这里没有宣称四次 Prefill 已被整图捕获。
- `boundary` 用相同物理页、相同候选二进制和厂商 FP16 做设备图与主机边界对照。四块累计、逐块与尾块分别报告。厂商 BF16 的结果单列。表中加速比统一为对照时间 ÷ 候选时间。

## 3. 独立检查自然生成、PV 算法误差和实现误差

若已有私有数据目录，仅执行检查。首次创建需在 `T150_REPO` 可读指定天垓研究提交，`T150_INPUTS` 指向未改写的 `fresh1/inputs`。复制后逐项验证输入和评分脚本。

```bash
# 仅首次运行；目标必须是新目录
# python3 -B "$lab/prepare_cases.py" "$PV_CASES" --inputs "$T150_INPUTS" --repo "$T150_REPO"
python3 -B "$lab/prepare_cases.py" "$PV_CASES" --check
for cfg in bf16 w8a8 "$control" "$candidate"; do case_run "$cfg" natural; done
case_run "$candidate" shadow
case_run "$candidate" capture
case_run "$candidate" stack

# 同一镜像内离线评分。末尾还可追加 frozen 或其他标签，目标目录须为新目录。
bash "$lab/stage_offline.sh" "$RUNS/eval-384" \
    "bf16=$RUNS/bf16/run/results/natural.json" \
    "w8a8=$RUNS/w8a8/run/results/natural.json" \
    "$control=$RUNS/$control/run/results/natural.json" \
    "$candidate=$RUNS/$candidate/run/results/natural.json"
```

| 运行项 | 实际问题 | 工件 |
|---|---|---|
| natural | 384 条逐题自然生成。192 Hotpot、96 SQuAD、96 结构化检索。统一输出 128 个 token，评分截到首个 EOS。三任务等权并另报总命中数 | `natural.json`、`run/results/natural.json` |
| shadow | 同一请求每个长段层使用其实际输入，额外执行禁用整数 PV 的路径。比较完整输出和回退决定，输出不回灌。含额外计算，不能计时 | `shadow.json` |
| crossover | 同一进程切换同一个二进制的面板预算和零预算，平衡顺序，隔离 PV 的小幅收益。独立于九对正式复跑 | `crossover.json` |
| capture、stack | 固定请求导出四块全部 192 层次。在 CPU 用同精度、同舍入的 PyTorch 参考逐元素核对。每层 33,554,432 个元素，分开报最大层与最大头偏差 | `run/live-tensors/`、`stack.json` |

如需历史诊断，另跑 `case_run frozen natural`。冻结自研在自然生成中存在权重尺度别名缺陷，可能出现大量回退及内存压力。务必保留其失败记录。必要时以 [join_interrupted.py](join_interrupted.py) 校验重叠样本后拼接，分开披露重启。修复前仅作历史比较。如需隔离小幅收益，按[交错实验步骤](EXTENSIONS.md)在同一引擎内切换写回和整数 PV 或提前回传和整数 PV。`case_run drain crossover` 也可在 `drain` 已完成 fixed 时单测它的 PV 增量。

## 4. 运行可选的保护与编译实验

| 方案 | 用途 |
|---|---|
| frozen / aa / correct | 冻结加载、同源码重编、修复模型加载后仍用冻结核 |
| floating / mixed / disabled | 优化的 FP16 PV、第一轮混合、同二进制零预算 |
| release / release0 | 提前归还分数槽的修订与对应零预算。具体队列次序看实验记录 |
| guarded / guarded0 | 使用跨输入标定的整数区间及其零预算对照 |
| joined / joined0 / safe | 加入 Q 布局与短段 K/V 联读。safe 进一步保护极小预算的层 |
| fusion / fusion0 | 合并保护重算的归并发射 |
| targeted / targeted0 | 在长段候选窗口多时，压缩真正触发保护的行 |
| bound / bound0 | 在 targeted 的五个受测程序上复用单组编译产物，按实际组数发射 |
| drain / drain0 | 复用最后一块 V 已经释放的 SRAM，配对任务逐份写回。重算策略沿用 bound |
| sat192 / refit192 | 在 bound 上提高倍率后截峰，分别使用原表 29 和单独拟合的表 32 |
| early-flags / early-flags0 | 在归一化前异步回传保护标志，事件完成后才由主机读取。沿用 drain 的二进制，单独评估调度 |
| drain192 / drain-refit | 研究开关，将逐份写回与两套截峰策略组合。只存在开关不代表已经验收 |

[实测明细](SCORECARD.md)和证据中的 `safe0` 是 `joined0` 的统计别名，命令行请使用 `joined0`。建议先复跑 `early-flags` 和 `early-flags0`。要隔离标志回传的增量，另跑 `drain` 和 `drain0`。四组使用同一份分批写回的长核。名称以 0 结尾的配置使用相同长核、相同重算策略，关闭整数 PV 区间。记得在各自目录先完成 prepare 和 fixed。以下以 `bound` 为例，`targeted` 和 `fusion` 的操作相同。第一次 factorial 仍有固定请求及两条合成预热。`factorialwarm` 启动新的引擎并保留上次的磁盘缓存。

```bash
for cfg in bound0 bound; do
    for mode in prepare fixed boundary natural; do case_run "$cfg" "$mode"; done
done
for mode in shadow capture; do case_run bound "$mode"; done
# 全新的目录，避免 384 题、spot、shadow 已把稀疏重算形状编译过。
for mode in prepare fixed boundary factorial factorialwarm; do
    python3 -B "$lab/replay_case.py" bound "$RUNS/ab-bound" "$mode"
done
# 以下为 CPU 验证。按空闲 CPU 数和内存调整并行度，4 个进程各用 4 线程。
python3 -B "$lab/audit_captures.py" "$RUNS/bound" --workers 4 --threads 4
for mode in prepare spot; do
    python3 -B "$lab/replay_case.py" bound "$RUNS/qa-bound" "$mode"
done
python3 -B "$lab/audit_captures.py" "$RUNS/qa-bound" --spot --workers 4 --threads 4 \
    --timed "$RUNS/bound/run/results/natural.json"
```

- 每个 `factorial` 实验在同一引擎做 96 题 × 四种组合，分别开关整数区间和本次改进的保护路径。按题平衡顺序。它测交互和长尾，不替代固定九对与正式 384 题。原始文件完整而统计中断时，可用 `factorial-score`、`factorialwarm-score` 或 `crossover-score` 单独计算。
- `spot` 只在新的 prepare 目录中执行。跟踪 Hotpot、SQuAD、结构化检索各一题，每题 192 份完整输入和输出，约 73 GiB。本项与 `shadow`、`capture` 均禁止用于性能计时。
- 仅核查公开证据时，在有 NumPy 的机器运行 `python3 -B research/pv_p800/verify_public.py`。它会重算固定请求、逐题统计和关联校验。复算不需要服务器或模型。加 `--full` 还会检查逐层证据、归档与重编的同输入写回实验和概率编码实验。运行 `python3 -B research/pv_p800/scorecard.py --check` 检查公开表格与底层记录是否一致。

## 5. 开发下一版

1. 从研究分支另开个人分支。改 [K640](../../src/lowbit_ops/backends/kunlun_p800/native/p800_history_640_depth3.xpu) 或 [Python 派发](../../src/lowbit_ops/backends/kunlun_p800/prefill/pv_features.py)。新增编译选项时同步 [select_plan.py](select_plan.py) 和 [replay_case.py](replay_case.py)。不要改已验证配置的定义。提交到个人分支后在干净仓库上使用下列命令。省略 `--current` 会复跑记录中的历史提交。
2. 用独立目录做 XProfiler。不要在正式计时目录启用追踪。保留所有二进制和计数口径。计数器可能并行，局部耗时不能相加当作整核墙钟。
3. 做真实快照上的压力对照，跑完整正确性与整模，再做自然生成。不要用单独的 P/V 预量化或预排页成绩代替实测。

```bash
for action in prepare fixed boundary natural shadow; do
    python3 -B "$lab/replay_case.py" "$candidate" "$RUNS/my-experiment" "$action" --current
done
python3 -B "$lab/replay_case.py" "$candidate" "$RUNS/my-experiment" waves --current
python3 -B "$lab/replay_case.py" "$candidate" "$RUNS/my-profile" profile --current
```

在改源码前，可以先用两份干净目录检验开发入口。下例要求第 2 节的候选已在同一物理卡上完成。两套命令都需要重新 prepare，不复用旧的运行目录。新提交应保留原计算与二进制。真正改动数值实现后，改用上面的开发流程重新验证精度和速度。

```bash
for action in prepare fixed boundary waves; do
    python3 -B "$lab/replay_case.py" "$candidate" "$RUNS/rebuilt" "$action" --current
done
python3 -B "$lab/member_rebuild.py" "$RUNS/$candidate" "$RUNS/rebuilt" "$RUNS/rebuilt.json"
```

这会检查二进制、九对计时、候选策略、两份尾块回放、五份分页输入和计数器插桩前后的输出。XProfiler 波形仅用于解释设备上的流水重叠。

静态预算、排序、近似补偿、缓冲回收及编译阶段的独立诊断见[补充实验复现](EXTENSIONS.md)。

更多对照见 [逐轮研究记录](EXPERIMENTS.md) 和 [机器可核对的汇总](evidence/)。输入、模型、运行目录及设备凭据均留在私有环境。
