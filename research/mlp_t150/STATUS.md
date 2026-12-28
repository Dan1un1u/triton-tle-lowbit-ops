# 天垓 150 的 MoE 研究

起点为 `handoff/tiangai150-kernels` 的 `5faa5c074ade4ec0cee248952ef0b1055c0e46f0`，恢复标签为 `t150-full-block127-20261226`。本目录只在 `research/mlp-moe-t150` 上开发。保留 [原始交接](../../docs/tiangai150-owner-quickstart.md) 和 [384 题记录](../pv_quant/STAGE_32K.md)。

## 当前状态

**优先复跑 `--tp-codec cols3x4 --decode-packet`**。采集提交 `12b86885eb3f2e8513ed855423f6781e1204a6cb`。从当前研究工作树运行 [完整命令](TP_PRECISION.md#上机)，同一组对比用同一块空闲板，不需要指定历史板号。固化运行保持原样，本项研究由显式开关启用。

- 按原通道分片，额外专家权重 0。无损恢复每个 die 参与相加前的 BF16 局部和，预留 81 MiB 接收双缓冲。正式主集 Prefill 3.494 s，Decode 1.635 s，整请求 5.136 s。相对 BF16 为 1.730×。
- 原有 SQuAD 从 309/512 改善到 317/512，同题两次原生为 318 和 316。新增 692 题命中 440，原生 437，旧版 442。416 题检索命中 212，原生 215。与未压缩对照 704 条生成摘要一致。传输环节的修复可逐值验证，尚未证明在不同题集上总能比旧版多答对题。
- [结果与适用范围](RESULTS.md) · [M98 采集与统计](EXPERIMENTS.md#m98-无损传输的同板验证) · [离线复核](TP_PRECISION.md#离线核查)。

## 既往版本

M95 的 `cols3` 使用有损指数压缩，主集为 1.753×，见 [五组对照](RESULTS.md#m95-不复制权重的同板对照)。本次重新测试相同版本，生成摘要 384/384 与 M95 相同。旧版离线图表使用 `python3 -B research/mlp_t150/results_view.py --audit research/mlp_t150/evidence/columns_audit.json --output mlp-columns.html`。

**前一轮主结果为 `seq48wide`，采集提交 `1781a9314582dd27999906947e21712f59191a30`。** 四组实测 384 题的 Prefill / Decode / 整请求为 3.32645 / 1.63505 / 4.96823 s，BF16 为 5.97916 / 2.88377 / 8.87299 s。整请求 1.786×，对同场冻结版节省 600.03 ms。见 [四组数据](evidence/stagerep_report.json) 和 [双端核对](evidence/stage448.json)。[复跑方法](#复跑本轮配置)。下文中原 1.764× 和 1.781× 属于历史版本。

同引擎 36 对三段流水和全层数值检查见 [M90–M94](EXPERIMENTS.md)。四段试验只做到子图，不纳入本轮候选。

### 之前的版本与验证记录

- [x] 达到 1.65×、1.67× 和 1.70× 的阶段目标。同一批 384 题、同板四配置的 `seq48late` 为 **1.764× BF16**，整请求 5.03822 s，较同轮 full_block127 少 540.96 ms，命中 201 题，原生 W8A8 为 198 题。详见 [正式结果](RESULTS.md)。
- [x] `seq48wave` 固定主集复测 3.349 / 1.636 / 4.992 s。与 `seq48late` 输出逐题相同，沿用同板同题的 BF16 实测为 1.781×。这是分轮对照。[派发审计](evidence/wave384_audit.json)。
- [x] 同等算术调度的 `seq48wave` 在 64 题独立留出上为 3.35754 / 1.62379 / 4.98792 s，命中 40/64，与同板分轮的 `seq48late` 64 题输出摘要相同。完整对照另行检验。
- [x] `seq48tail` 在 24 对交替请求上进一步节省 10.15 ms。双端全层对拍和逐项派发已核对。拥挤环境可选 `seq48mix64`，仅常驻一半对端 Gate/Up 权重，目前是 24 题分轮性能观察。

- [x] 48 层按 token 划分的 `seq48` 完成固定 384 题。按输入和实机板卡配对，沿用同批控制，平均 3.40547 / 1.64061 / 5.05306 s，较 BF16 整请求 1.75765×，命中 198/384，原生 W8A8 命中 200/384。64 题混合留出集上两侧各 39 题。注意两端各多占用 13.56 GiB，之前没有复制额外权重的 `e2g32` 仍适合余量有限的机器。
- [x] 两条不同真实请求双端 48 层独立对拍，验证 `seq48late` 延迟 Down 权重尺度恢复，最坏层对 PyTorch 0.00244%，对旧 W8A8 子图 0.589%。这是数值算法变体，不能解释为逐位相同的重排。
- [x] 事先锁定 `eb3b0b088855a72f3f18bf880d9d18b4d862c415` 的 `seq48late`。独立 704 题四臂复核为 1.765×，命中 390/704，原生 W8A8 为 391/704。每个分片固定物理板、轮转配置顺序。与 384 题之间没有重复输入，已核查 24 份 rank 派发清单。
- [x] 独立缓冲区的原生 W8A8 复核，704 题为 394 次命中。分轮控制与正式原生 W8A8 的 391 次命中分开报。
- [x] 连续写在 24 对交替测试中再省 9.10 ms Prefill，全层对拍通过。两种受保护的 FP16 暂存通过单请求全层检查。精度与时间见 [M77–M80](EXPERIMENTS.md)。
- [x] 已完成 1,440 个唯一输入的实机审计和统计。[问答与检索分开报告](RESULTS.md)。审计包括 40 份 rank 清单和每端 182,880 次图重放。
- [x] 同板交替、跨端拼尾和受保护的中间格式都已做过对比。保留 BF16 Down 加权前舍入。
- [ ] 后续要检验不同设备的显存限制、通信成本和分区开销。不能把这款卡上的额外权重常驻开销隐藏在 kernel 加速比里。

### 全模型对照

- [x] 8992e53 的 E2M7/32 联合候选完成同板四配置 384 题复测，BF16 8.88149 s，候选 5.15606 s，整请求 1.72254×。64 题独立测试 1.71493×，288 题补充检索 1.71944×。原生 W8A8 基线中发现 Prefill RoPE 原位读写的重复性问题。原数据保留，额外修正对照单列。
- [x] 3a6747e 的 `--tp-codec seq48` 在 20 对交替输入上比 E2M7/32 省 106.72 ms，真实全层同合同 L2 < 1%。每个 die 需多占 13.56 GiB，合并次序改变。只用同样输入的同场对照做判定。
- [x] `seq48` 复核 736 道不同题目，28 份双端派发清单、两套 RoPE 对照。288 题检索中，`seq48` 和原生 W8A8 都命中 148 题，独立缓冲区的原生 W8A8 命中 144 题。单独报告不同题型。
- [x] `seq48late` 已复核 64 道混合留出，40 题命中，原生 W8A8 为 39 题，独立缓冲区为 41 题。此小样本不足以排除精度回退。
- [x] M60 至 M63 从提前写给对端、分开本地路由推进至分列流水。已验证上一段归并和传输可与下一段投影交错调度。混合发射仅凭计时不能分配每个子任务的独占耗时。

### 开发和数值检查

- [x] 固定三个整模对照，在同板复跑三题并核查四个 Attention 尾块。
- [x] 增加独立 MLP 工作树入口。原样导出对照，改名探针只进入候选。
- [x] 两 rank 真实 Prefill 和 Decode 诊断，采集首条自然样本的 192 组负载和各 4 组可回放输入。
- [x] 同合同 PyTorch 分块全量对拍，测量原版子图、厂商 FP16 和硬件计数。
- [x] 384 题原始三臂和仅 Prefill 开启的双累加、宽列 Down 对照。
- [x] 提取两个 rank 的真实 Decode 行，单独验证 Down 和 TopK。
- [x] 首次 384 题联合候选 1.67582×，超过 1.65×、1.67×。
- [x] 在固定的 384 题与板卡组合上达到 1.70436×。按板分开时仍有多个分片不足 1.70×。
- [x] 定位实际 Decode 最坏路由的 BF16 舍入边界，完成两 rank 共 97,536 条真实路由的 PyTorch 验证。
- [x] 在保留 BF16 通信时完成第二轮 384 题，联合候选 1.70787×，保持整数码逐位一致的对照为 1.70448×。
- [x] 量化 Down 部分和并实测成本，保留 BF16 投影，更改归并后的通信表示作为独立研究。
- [x] 核实 E2M7/32 通信候选的自然生成速度、分任务质量及相对原生的误差。384 题为 1.72464×。
- [x] 复核两种表示和共享调度在完整整模的增量，40 对 Prefill 全部改善，保留 `dual_square`。
- [x] 双核 Decode 同步原型通过 158,400 次动态交换，先作为独立选项验证。
- [x] 复核 Decode 同步在真实路由、图捕获和自然生成下的正确性与性能，完成 384 题，整模 1.73857×。
- [x] 四臂 384 题同场复测。保留原 TP 权重分片时的对照为 **1.72254×**，每个分片都超过 1.70×，分片与板卡联合自举 95% 区间为 1.7053–1.7518×。
- [x] 按锁定配置完成独立 64 题与额外 288 题检索，在相同硬件上另外核对保留 BF16 通信的版本。

不增加常驻专家副本时，预先锁定的研究配置为 `8992e53d6a65dd46dd11f521ced5c5bc87c88631`，`--variant dual_square --decode down --topk both --split-router --window --act exact --gate-silu boundary --tp-codec e2g32 --decode-packet`。去掉 `--decode-packet` 恢复原图内归并。去掉 `--tp-codec e2g32` 恢复原 Prefill 通信。这些是各自独立的开关。首次 384 题的版本 `207f07a8f77aa9ea76d69ac573f8da1e339209b1` 与锁定版本在启动自检与参考审计上有差异，分批统计。

保留原 TP 的候选 `--variant dual_plan --decode down --topk both --split-router --window --act exact` 在 384 对同板自然请求中平均净省 Prefill 110.71 ms、Decode 194.53 ms、整请求 305.57 ms。去掉 `--act exact` 可复现封存的激活舍入。保留封存 `full_block127` 作为独立对照。见 [实验](EXPERIMENTS.md)。所有性能结论按 [结果](RESULTS.md) 标注的计时边界解释。[研究问题](CHALLENGES.md) 记录可迁移结论与限制。

## 复跑本轮配置

本节收录 M95 及之前的复跑命令。无损版请按 [M98 手册](TP_PRECISION.md) 操作。以下旧版本沿用下方的环境和分片操作。只需把下方命令中的版本、方法和结果前缀替换为下表对应的值。方法同时作用于 `--tp-codec`、`--tag` 和审计的 `--method`。前缀决定汇总文件名及审计的 `--prefix`。锁定的是采集代码，读取汇总和运行审计请回到研究分支的最新提交。

| 配置 | PIN | 前缀 | 范围 |
|---|---|---|---|
| seq48wide | `1781a9314582dd27999906947e21712f59191a30` | stage | 256 行跨端拼尾，连续传输 |
| cols3 | `dda06ff4fe054741b01a2fdb11539d9542e7ba24` | columns | 保留通道分片。复测主集和混合留出用四组，合并另跑的 seq48wide 为五组 |
| seq48late | `eb3b0b088855a72f3f18bf880d9d18b4d862c415` | final | 下方原始示例 |

五组复测时 `cols3` 在其锁定版本中运行四组，`seq48wide` 使用同一物理板和相同分片，另在自身版本中运行 `--arms candidate`。本轮 `seq48wide` 主集和混合留出结果前缀为 `twinwide`。两套命令中都显式指定同一空闲 `--board "$BOARD"`，不跨板拼一组。偶数分片先启动四组，奇数先启动复制权重版。按板记录 RUN_DIR，后续每一组文件使用 `study.py` 单独生成，避免覆盖原始资料。独立显存诊断使用 `12dfccf253f1d4d9a8acb71f3379dab995d2679e`，在同一板分别设 `--tp-codec cols3` 和 `--tp-codec seq48wide`，运行下方 `run.py` 单题例子的相同选项，把 `--samples 1 --panel` 换成 `--samples 4 --memory-probe --memory-source "$KERNEL_TREE"`，其中 `KERNEL_TREE` 指向相应测速版本的仓库根目录。这两组只取各自 RUN_DIR 下的 `memory.json`。

为避免误读，`--panel` 只用于数值诊断，`--profile` 只用于时间线。报告的无插桩耗时使用 `holdout.py`。本轮 384 题按 `--replicate --arms all`，另一次 64 题混合留出用两个分片和 `--arms all`，不传 `--replicate`。704 题和 288 题分别用 `--qa-dir "$QA_DIR" --arms candidate` 和 `--retrieval --arms candidate`，同输入、同板引用前次控制。不要把分轮数据当成同期测量。

## 复跑 1.764× 的正式版本

用带有原始 Git 对象及实验提交的仓库。先按[交接手册](../../docs/tiangai150-owner-quickstart.md)确认容器、运行根目录、驱动环境、模型和固定样本。要复跑历史采集，用下方提交创建独立工作树。要开发候选，在新的工作树使用自己的提交并保留 `run.py` 与 `worker.py` 的派发检查。两种情形都不要设置 `T150_DEVELOPMENT_SHA`。一个板的两个 die 都须空闲，且该档需要每端额外约 13.56 GiB。

```bash
PIN=eb3b0b088855a72f3f18bf880d9d18b4d862c415
git worktree add --detach ../t150-seq48late-replay "$PIN"
cd ../t150-seq48late-replay
M=research/mlp_t150
OPT=(--variant dual_square --decode down --topk both --split-router --window
     --act exact --gate-silu boundary --decode-packet --tp-codec seq48late)
# 先只验证一题。由脚本挑空闲板，或传入 --board
python3 -Bu "$M/run.py" "${OPT[@]}" --shard 0 --samples 1 --panel
python3 -Bu "$M/run.py" "${OPT[@]}" --shard 0 --samples 1 --profile
# 正式 384 题。每次运行四个引擎并打印 RUN_DIR，一组内板号不变
for SHARD in 0 1 2 3 4 5
do
  python3 -Bu "$M/holdout.py" "${OPT[@]}" --shard "$SHARD" --arms all \
    --tag seq48late --sensors 8 --replicate || break
done
```

若要用多块空闲板并行，每板运行一个不同的分片。不要把两个分片或两组同卡对照重叠在一块板上。要重现 704 题的独立问答，将 `--replicate` 换为 `--qa-dir "$QA_DIR"`。不要重用 384 题素材充当留出。

回到研究分支的工作树，从六次正式运行的输出路径构造数组 `REPS`，按分片从 0 到 5 排序，`OUT` 指向一个新的结果目录。下面三条既验证两端的派发、编译和原始提交，也对四套配置做同题同板的配对比较。离线分析需要 NumPy。

```bash
M=research/mlp_t150
python3 -B "$M/study.py" "${REPS[@]}" --output "$OUT/finalrep384.json"
python3 -B "$M/analysis.py" "$OUT/finalrep384.json" --output "$OUT/rep_report.json"
python3 -B "$M/seq_audit.py" --dir "$OUT" --cohorts rep --method seq48late \
  --prefix final --standalone --git --lock "$PIN" --output "$OUT/rep_audit.json"
```

若只想先看已保留的统计，直接在研究分支执行 `python3 -B research/mlp_t150/results_view.py --output mlp-384.html`，不需要芯片。各候选在显存、精度和通信上的差异见 [README](README.md)。每次采集必须确认 `--tp-codec` 和统计标签匹配。后续沟通用的 `seq48wave`、`seq48tail`、`seq48wire` 不在上述历史提交里，应使用各自锁定版本或当前工作树。

## 新成员复跑冻结入口和早期消融

在天垓上按交接手册配置运行根目录、驱动 PATH 与库路径，使用完整克隆。优先通过 `ixsmi` 确认物理板及两个 die 均空闲。每一组 A/B 使用同一物理板，`BOARD` 是当次选中的物理板号。运行器复查空闲状态。如未指定 `--board`，运行器自行选择。每次输出独立的 RUN_DIR，原树不写回。

```bash
bash research/pv_quant/stage_run.sh reproduce --board "$BOARD" --shard 0 --samples 3
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --variant probe --samples 3
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --variant frozen --capture --profile --samples 1
```

前两条按输入摘要对齐后校验生成的 128 个 token 摘要。第三条只用于采样。设 `RUN` 为第三条的 RUN_DIR，`REPLAY` 为它的同级目录，其中有两个 rank 的 requests、trace 和输入张量。真实激活、模型参数、原始日志及二进制保留在服务器受限目录，禁止上传。

```bash
REPLAY="${RUN}-0-block-dev"
python3 -B research/mlp_t150/trace_report.py "$REPLAY" --output "$RUN/table.json"
for RANK in 0 1; do
  python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --rank "$RANK" -- --chunks 0,1,2,3 --verify
  python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --rank "$RANK" -- --chunks 0,1,2,3 --vendor
  python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --rank "$RANK" -- --chunks 3 --scenarios uniform,skew,tail,zero,extreme --verify
done
python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --counters -- --counters
```

硬件计数取最后一条的 RUN_DIR 下 `results/counters.txt`，通过 `trace_report.py --counters "$COUNTER_RUN/results" --output "$COUNTER_RUN/table.json"` 解析。计时时必须关闭硬件计数。

## 候选复跑

```bash
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --variant dual_wide --paired --samples 12
python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --program pipeline -- --chunks 0,1,2,3 --verify --variants dual,dual_wide
```

`--paired` 每题跑两次，两次分别执行封存专家投影与候选。只在 8192 行 Prefill 切换，在预热中编译并核对两 rank 的真实派发。单独测试双累加用 `dual`，单独测试宽列 Down 用 `wide`。没有改动模型文件、Attention 与 Decode。用带 NumPy 的 Python 执行 `paired_stats.py RUN_DIR/rows.json`。见两组 [压力 0](evidence/stress0.json) 和 [压力 1](evidence/stress1.json)。

## 同板三臂及增量的复跑方式

每个分片选一块当时空闲的物理板，完整对比期间固定。六个分片分别使用编号 0 到 5 的样本集，分片编号不限制板号。各跑次的两个 rank 必须完成 127 次图重放。下例中 `SHARD` 为分片号，`BOARD` 为这批对比的物理板号。

```bash
bash research/pv_quant/stage_run.sh reproduce --board "$BOARD" --shard "$SHARD" --samples 64 --only model
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --shard "$SHARD" --samples 64 --variant dual_wide
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --shard "$SHARD" --samples 64 --variant dual_plan --decode down --topk both --split-router
```

图是在启动时捕获的。Decode 变体必须独立启动，不能在同一张捕获的图中更换 Python 函数。候选每次预热校验编译产物、实际派发和被覆盖源码，失败时禁止把不完整数据并入结果。带 `--profile` 的独立运行会生成算子轨迹及图事件，带 `--capture` 会保存自然请求的真实数据用于单算子回放。这两类诊断都不能充当速度对照。

将相同配置的六个 RUN_DIR 按分片顺序传给 `study.py`，从原始记录重新验证，生成一份可分享的汇总。最后把各臂汇总送入统计程序。示例中的 `DIR0` 到 `DIR5` 是同一套配置的六个运行目录。

```bash
python3 -B research/mlp_t150/study.py "$DIR0" "$DIR1" "$DIR2" "$DIR3" "$DIR4" "$DIR5" --output baseline384.json
python3 -B research/mlp_t150/analysis.py baseline384.json prefill384.json joint384.json --output report.json
```

真实微基准沿用上文的 `REPLAY`，最新版本需要目录中同时包含 `decode-r*.pt`。在同一板顺序运行，各个程序均对照实际输入。每条命令单独生成输出目录。

```bash
for PROGRAM in decode_verify router_verify split_joint; do
  for RANK in 0 1; do
    python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --rank "$RANK" --replay "$REPLAY" --program "$PROGRAM"
  done
done
```

`split_joint` 默认取最后一块，完整检查额外传入 `-- --chunks 0,1,2,3 --rows 8192`。

## 复核不增加专家常驻副本版本的四组自然生成

用完整克隆保留原始的 git 对象。要严格重建本次锁定实验，在独立工作树检出 `8992e53d6a65dd46dd11f521ced5c5bc87c88631`，运行下面的采集命令。要开发新候选，从研究分支检出新工作树。不要把环境变量 `T150_DEVELOPMENT_SHA` 设成其他提交，此变量仅用于保留了真实来源信息的导出包。默认由脚本读取实际 HEAD。原始封存树和素材都无需修改。

```bash
M=research/mlp_t150
COMMON=(--variant dual_square --decode down --topk both --split-router --window
        --act exact --gate-silu boundary --tp-codec e2g32 --decode-packet)

# 先检查真实工作树，单题诊断不会计入正式统计
python3 -Bu "$M/run.py" --board "$BOARD" --shard "$SHARD" --samples 1 "${COMMON[@]}" --panel
python3 -Bu "$M/run.py" --board "$BOARD" --shard "$SHARD" --samples 1 "${COMMON[@]}" --profile

# 下列三种实验分别执行，每次设置当次空闲板和对应的样本分片
python3 -Bu "$M/holdout.py" --board "$BOARD" --shard "$SHARD" --tag ep2 --sensors 8 "${COMMON[@]}" --replicate
python3 -Bu "$M/holdout.py" --board "$BOARD" --shard "$SHARD" --tag ep2 --sensors 8 "${COMMON[@]}"
python3 -Bu "$M/holdout.py" --board "$BOARD" --shard "$SHARD" --tag ep2 --sensors 8 "${COMMON[@]}" --retrieval
```

- 复测 `--replicate` 用原 384 题，六个分片 0–5 各 64 题。每个分片四个配置依次启动，板号固定，运行顺序由分片决定。
- 独立混合留出不带上述两个标记。只用分片 0 和 1，各 16 题 SQuAD 与 16 题合成查询。不要在这一步使用 2–5。
- 额外检索留出 `--retrieval` 用六个分片 0–5，各 48 题。按英文、中文、XML 三类报告。以上都让模型自然生成。不能将合成检索成绩当作新 HotpotQA 的证据。
- 需要回到原通信时，将 `--tp-codec e2g32` 换成 `--tp-codec none`，并移除 `--decode-packet`。若只隔离 Prefill 压缩，保留后一个开关。每个候选使用不同的 `--tag`。
- 未持有运行时标定、固定题集或完整冻结对象的环境应先恢复交接手册列出的文件。双 die 短消息只用于经验证的单机双进程 Decode 图。任一 rank 交换计数异常、超时、联合审计失败时整轮作废。

对于每类采集，分别记录各次输出的 RUN_DIR。将其按样本分片编号装入 Bash 数组 `REPS`、`HOLDS` 和 `RETRS`，独立指定一个新的输出目录 `OUT`。用研究分支的分析脚本复核。

```bash
M=research/mlp_t150
python3 -B "$M/study.py" "${REPS[@]}" --output "$OUT/rep384.json"
python3 -B "$M/study.py" "${HOLDS[@]}" --output "$OUT/hold64.json"
python3 -B "$M/study.py" "${RETRS[@]}" --output "$OUT/retr288.json"
python3 -B "$M/analysis.py" "$OUT/rep384.json" --output "$OUT/rep_report.json"
python3 -B "$M/analysis.py" "$OUT/hold64.json" --held --output "$OUT/hold_report.json"
python3 -B "$M/analysis.py" "$OUT/retr288.json" --held --output "$OUT/retr_report.json"
```

如需复核仓库中本次锁定版本的复测、时钟、逐分片敏感性与编译记录，在研究分支用 `python3 -B research/mlp_t150/robustness.py --held --retrieval`。该脚本额外核对本次证据的实际提交、相同题目在两轮中的板卡映射，不要求今后使用固定板号。新候选始终使用自己的真实版本标识。

## 额外问答集的预注册设计

在读取新面板的模型输出之前，锁定 `qa_extra.py` 中的原输入清单、分片顺序、输入摘要和题量。同一套 910C 研究的 1,024 题原清单中，天垓已经使用了前 128 道 SQuAD 和前 192 道 HotpotQA。保留其余 704 题作额外检验。SQuAD 384 题，HotpotQA 320 题。使用先前项目的 32K 预分词输入，不重写题目，不附加自定义的蒸馏提示。此前 736 题中包含 416 道合成检索，不能与这 704 题当同分布样本平均。

输入位于使用者指定的单独资产目录，含原 `manifest.json` 和 `block02` 至 `block07`、`block11` 至 `block15` 的 JSON 文件，内容摘要受原清单约束。不得将内容提交版本库。运行 `holdout.py` 时用 `--qa-dir "$QA_DIR"` 替代 `--retrieval` 或 `--replicate`。六个分片各分配 64 题 SQuAD 和 53 或 54 题 HotpotQA，分层取每六题中的一题，随后按固定种子混排。各臂使用相同顺序，2 次预热，不计入运行。用 `study.py` 验证实际输入和双端派发，`analysis.py --held` 做对照，`seq_audit.py --standalone --cohorts qa` 验证无重叠。

以原生 W8A8 的命中差、分任务 F1 差和双侧 95% 配对区间为主要质量证据。独立缓冲区的 RoPE 版本仅用于敏感性分析。无预定义非劣阈值，不能从区间包含零得出严格持平。保留真实 BF16 的全部分片和频率波动，分开列完整请求加速、分片范围、板和题同时造成的差异。

### 不等宽流水的确认范围

锁定 `34dcb72af8e3166a66334a99cf8ac34f87febc83` 的 `seq48wave`。在看完整 704 题结果之前，确定主要对照仍然是 `seq48late` 的四配置检验。额外的 `seq48wave` 需要在四个面板各自相同的物理板及输入上，对每条自然生成请求检验 128 个输出 token 摘要与 `seq48late` 一致，另测 384 题的速度。此额外研究若没有同轮新启动的 BF16 与封存引擎，汇报时标注分轮同板。参数不随题目改变。按原方案，704 题不参与调优或选择量化策略。

### 传输位宽的附加对照

在读取独立 704 题的汇总前，额外锁定 `d340e8011996a846b6649b8edbd75acfec6b9289` 的 `seq48wire`。与压缩版本比较真实 384 题、704 题、混合留出和额外检索。两种方法都是探索性对照，主验证仍为前述 `seq48late`。只比较 8 路加权后的传输表示和配套的输出分块。若质量区间跨零，不宣称更高精度。若算子偏差减小，且速度成本可接受，单独保留该选项。
