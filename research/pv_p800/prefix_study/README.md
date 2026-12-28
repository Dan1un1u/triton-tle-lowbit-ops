# P800 独立上下文验证

先读 [研究报告](../REPORT.md) 和 [P800 交接手册](../../../docs/p800-owner-quickstart.md)，复用仓库的工作负载、镜像、单卡、模型和设备检查。这里测试的是与 32K 同一份图和 KV 池的 1、2、3、4 个完整 8K 块。每个请求独立完成 128 个输出，不能从一次 32K Prefill 截取时间代替短请求。最大模型长度固定 32,896，页长 128，物理容量 260 页，并发 1，关闭前缀缓存，TP=1，vLLM FULL_DECODE_ONLY。Prefill 按块执行，Decode 每条请求重放 127 次图。

## 输入与计时

- 固定轨迹先核对每个前缀 token 的 SHA-256，强制同一条 128 token 轨迹，核对图重放、调度次数和实调算子。每轮四档各一条，轮换起点、轮换顺序，九轮取中位数。自研额外运行路由 stock，比较 Attention 必须使用独立目录中各自的 candidate。
- 自然生成采用天垓的 Hotpot、SQuAD 和多字段检索题，比例 2:1:1。所有题先固定选择再运行。保留全部源文档、文档相对顺序、问题和答案，按固定优先级减少干扰文档。只允许截短末尾用于填充的干扰文档，检索题的八个位置随总长度等比例缩放。32K 版本逐题与原 384 个输入哈希对齐。生成固定 128 步，评分只到首个 EOS，不强制输出。四个长度回答同一题应视为配对样本。不得将 384 题的四个版本当成 1,536 道独立新题。
- 计时和完整 logits 验证分开进程执行。固定轨迹的输出 token 相同只证明轨迹一致。跨二进制数值等价还要逐请求核对物理页序、全部 128 行 logits 散列及分支覆盖。比较自然生成时，报告逐任务命中率的等权宏平均、每题得分变化和预填充、解码、整请求的各自均值。
- XProfiler 在独立进程采集。按实际顺序定位每一层的 Attention。窗口中硬件事件有交叠就拒收，未覆盖时间单列。对调度或等待的归因还需要进一步的因果对照。

## 只复跑阶段成绩

先按 [环境准备](../README.md#1-复现所需材料) 设置模型、实机输入、编译器、题库、设备和空闲卡检查。以下命令在研究分支的完整克隆根目录执行。用仓库外一个尚不存在的目录作为 OUT。记录在该目录内，脚本拒绝覆盖已有实验。只复跑主结果无需构建所有中间版本。

```bash
set -euo pipefail
S=research/pv_p800/prefix_study
: "$OUT"
bash "$S/replicate.sh" "$OUT" base
bash "$S/replicate.sh" "$OUT" fixed
bash "$S/replicate.sh" "$OUT" check
bash "$S/replicate.sh" "$OUT" curve
bash "$S/replicate.sh" "$OUT" trace
bash "$S/replicate.sh" "$OUT" panel
bash "$S/replicate.sh" "$OUT" score
# 以下为可选的独立诊断
bash "$S/replicate.sh" "$OUT" lead
bash "$S/replicate.sh" "$OUT" answers
```

- `base` 先在同卡做冻结和原样重编 A/A，再跑官方 BF16 与原生 W8A8。冻结版仅作 32K 固定轨迹对照。新样本的自然生成使用下述三套正常配置。
- `fixed` 用全新目录运行最初的混合 PV 和局部重排候选。核对 144、191 后完成同卡九对、四块单算子和独立长度的九次测量。优先读取 `fixed_lengths.json` 的 `report` 和各目录的 `fixed.json`。不要把同一引擎的两种专家派发当成两套 Attention。
- `check` 交叉检查逐词表结果、物理页序和末步 Decode。可选的 `curve` 在单独的进程内读取 128 个时间戳。可选的 `trace` 另采集六条 XProfiler 轨迹，需预留存储空间。两者都在正式计时之外。
- `panel` 连续运行原生 W8A8、官方 BF16 和 `prefix-live-local`。每组 384 个源问题、4 个长度，共 4,608 次正式请求。仅复核性能时可略过这一步和 `score`。后者由宿主机 Python 和 NumPy 读取同批次数据，生成 `ledger.json`、`ci.json`、`budget.md` 和 `cost.md`。
- `lead` 依赖 `check`。使用同一引擎交错测量首块准备和量化范围检查的四种顺序，保留浮点保护和回退。检查用的是本次 `fixed.json` 和 `length_check.json`，允许在另一块空闲物理卡上另起整轮。
- `answers` 依赖 `score`。用相同题集的 96 道题做额外诊断，按每个 token 的引擎时间戳观察首次 EOS。实际生成仍跑满 128 步，未测到 EOS 的按第 128 步截尾，不能用来估计真正提前结束后节省的调度或资源。
- 若某一步中断，保留已产生的原始记录。可用下方分步命令只补缺项，使用新的实验标签。不要为了续跑重用已有目录构建新二进制。

## 复跑方式

先在本地准备与 [主试验](../REPORT.md) 相同的环境变量，包括 `PV_PAGES_DIR`（实机页快照）和 `PV_CASES`（题集与天垓评分脚本）。所有候选目录必须是该操作者的新目录，同一对照内的所有组必须选同一张空闲物理卡。每次运行先完成独立 prepare 和原口径 32K 复跑。下方的 XProfiler、逐词表和数值诊断可单独安排，正式时延使用不带这些选项的命令。示例中的路径变量 `OUT` 指向本轮个人目录。

```bash
set -euo pipefail
R=research/pv_p800
S="$R/prefix_study"
export P800_TIMEOUT_SECONDS=14400
arms=(bf16 w8a8 early-flags early-flags0 prefix-stream prefix-count prefix-live prefix-live-pair prefix-live-wide prefix-live-io prefix-live-local)
args=()
for arm in "${arms[@]}"; do
    python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" prepare
    python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" fixed
    if [[ $arm == early-flags || $arm == prefix-stream || $arm == prefix-live* ]]; then
        python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" boundary
    fi
    bash "$S/lengths.sh" "$OUT/$arm" length_fixed 9
    args+=("$arm=$OUT/$arm/run/results/length_fixed.json")
done
python3 -B "$S/score_lengths.py" --run-dir "$OUT" "$OUT/fixed_lengths.json" "${args[@]}"
```

所有额外试验使用唯一的 length_ 开头标签，保留原 run/results。末尾参数可选 profile（8K）、profile32（32K）、logits（完整模型词表输出摘要）、numeric（四层末步对拍）或自然生成的每档题量（48、96、192、384）。固定轨迹与自然生成的原始结果不混合。

```bash
for arm in early-flags prefix-stream prefix-live prefix-live-pair prefix-live-wide prefix-live-io prefix-live-local; do
    bash "$S/lengths.sh" "$OUT/$arm" length_check 1 logits
done
python3 -B "$S/prefix_logits.py" compare "$OUT/early-flags/run/results/length_check.json" "$OUT/prefix-stream/run/results/length_check.json"
python3 -B "$S/prefix_logits.py" compare "$OUT/early-flags/run/results/length_check.json" "$OUT/prefix-live/run/results/length_check.json"
for arm in prefix-live-pair prefix-live-wide prefix-live-io prefix-live-local; do
    python3 -B "$S/prefix_logits.py" compare "$OUT/early-flags/run/results/length_check.json" "$OUT/$arm/run/results/length_check.json"
done
for arm in prefix-live prefix-live-wide prefix-live-io prefix-live-local; do
    bash "$S/lengths.sh" "$OUT/$arm" length_verify 1 numeric
done
for arm in prefix-stream prefix-count prefix-live prefix-live-pair prefix-live-wide prefix-live-io prefix-live-local w8a8; do
    bash "$S/lengths.sh" "$OUT/$arm" length_prof 1 profile
done
for arm in prefix-count prefix-live prefix-live-pair prefix-live-wide prefix-live-io prefix-live-local w8a8; do
    bash "$S/lengths.sh" "$OUT/$arm" length_prof_full 1 profile32
done
for label in length_prof length_prof_full; do
    traces=()
    for arm in prefix-stream prefix-count prefix-live prefix-live-pair prefix-live-wide prefix-live-io prefix-live-local w8a8; do
        if [[ $label == length_prof_full && $arm == prefix-stream ]]; then continue; fi
        traces+=("$arm=$OUT/$arm/run/results/$label.raw.json")
    done
    python3 -B "$S/compare_profile.py" "$OUT/$label.json" "${traces[@]}"
done
qa=()
for arm in bf16 w8a8 prefix-live-local; do
    python3 -B "$S/timed_qa.py" "$OUT/$arm" length_qa 384
    qa+=("$arm=$OUT/$arm/run/results/length_qa.json")
done
python3 -B "$S/score_panel.py" "$OUT/ledger.json" "${qa[@]}" --fixed "$OUT/fixed_lengths.json"
python3 -B "$S/panel_precision.py" "$OUT/ledger.json" "$OUT/ci.json" --inputs "$PV_CASES/fresh1/inputs"
python3 -B "$S/panel_budget.py" "$OUT/ledger.json" "$OUT/budget.json"
```

`timed_qa.py` 在每套 `lengths.sh` 调用外读主机单调时钟。每组另存 `run/results/length_qa.clock.json`，保留对应实际评分文件的摘要。使用同一容器、相同的图设置，捕图和预热放在请求计时之外。为使总耗时口径一致，在三个进程之间不穿插其他试验。

## 对齐两套官方整模的 Attention

给官方 BF16 也采集两条独立轨迹。下面的命令假设已按上文产生原生 W8A8 与候选的相应追踪文件。只分析旋转后至 O 投影编码前的设备事件，核对每层的实际符号。指定本轮的固定轨迹和候选轨迹，输出与仓库归档彼此分开。

```bash
bash "$S/lengths.sh" "$OUT/bf16" length_prof 1 profile
bash "$S/lengths.sh" "$OUT/bf16" length_prof_full 1 profile32
python3 -B "$S/vendor_layers.py" "$OUT/attention.json" \
    --fixed "$OUT/fixed_lengths.json" \
    --tag prefix-live-local --candidate "$OUT/prefix-live-local/run/results/"{length_prof,length_prof_full}.raw.json \
    --bf16 "$OUT/bf16/run/results/"{length_prof,length_prof_full}.raw.json \
    --w8a8 "$OUT/w8a8/run/results/"{length_prof,length_prof_full}.raw.json
```

## 分离首块与解码优化

- `early-flags` 是本轮短序列研究前的混合 PV。首块和第二块在所有配方中均为 INT8 QK 与 FP16 PV。后两块仍用有回退保护的 K640 混合 PV。
- `prefix-stream` 只改 8K 和 16K 的采样与短块流水。
- `prefix-count` 再将物理页的访问计数切换为原生实现，保留稠密桥接和 PV。
- `prefix-live` 每个解码步从设备端计数编码一次页内位置。48 层复用，在桥接和 PV 阶段跳过无效页，保留 QK。正式测量包含生成、读取元数据、跳页、清零以及最后归并的全部代价。

- `prefix-live-pair` 在前者基础上，把每个 Decode 的整数打分程序从连续四页改成两页。网格从 4×65 变成 4×130，QK 仍计算 260 个物理页。没有启用曾经出错的条件跳过 QK 的实验。
- `prefix-live-wide` 再加短块的原生分桶、保护检查并行度和 8 行双缓冲 Q 量化。保持原有的尺度、舍入、主核、分母与物理页归并顺序。后两项配方从同一提交生成两个独立目录，实际运行前校验生成的入口和内核文件。

- `prefix-live-io` 沿用两页 QK 版的图和矩阵核。只对 8K 与 16K 块做 Q 尺度顺序转换和区内地址重排，再对四个块的 O 投影输入做半行缓存。32K 的每轮实测都必须包含这三种调用各 96、96、192 次。单算子对照的结束点在 O 编码之前。

- `prefix-live-local` 由与 `prefix-live-io` 相同的源码提交、不同的头文件配置生成。用 6 替换 7，沿用原 Q 尺度索引，只启用局部重排和 O 投影半行缓存。每个 32K 请求的三项计数为 0、96、192。前两块在独立测试时还要看到 `P800_SHORT_IO_GRAPH` 对应的局部重排计数。短块图复跑在计时前初始化厂商平台，和整模载入相同的计数逻辑。

同一个引擎内的 stock 与 candidate 只切换专家派发，不能作为这几个候选之间的对照。按独立目录的 candidate 比较。计时结果由 `score_lengths.py` 按每条实际调用和图重放数检查。新一轮测量用 `--run-dir` 读取本轮所有配置的板卡记录。仅当复核仓库已有的那次实验时，才复用随仓库发布的固定结果，并以 `--candidate 名称=该目录/fixed.json` 补充扩展配方。调试期间更改源码后用 `replay_case.py ... --current` 在新目录重新执行 prepare、fixed、boundary，保留原有运行目录和结果。

## 分解三个 Prefill 修改

先完成上面的独立目录复跑。在 `prefix-live-pair` 的单独诊断进程里，用 `PV_WIDE_CASE` 指向当前已验证的 `prefix-live-wide` 目录。程序先核对两套输入源文件摘要和正式结果，再为加宽版的三个调用点及 TLE 绑定创建隔离的 Python 模块。只有诊断目录会载入开关。

```bash
pair="$OUT/prefix-live-pair"
wide="$OUT/prefix-live-wide"
export PV_WIDE_CASE="$wide"
bash "$S/lengths.sh" "$pair" length_components 8 width
python3 -B "$S/width_score.py" "$pair/run/results/length_components.json" \
    "$pair/fixed.json" "$wide/fixed.json" "$OUT/components.json"
python3 -B "$S/fixed_events.py" "$OUT/events.json" \
    "prefix-live=$OUT/prefix-live" "prefix-live-pair=$pair" "prefix-live-wide=$wide" \
    "prefix-live-io=$OUT/prefix-live-io" "prefix-live-local=$OUT/prefix-live-local"
```

三个开关分别是第 0 位的分桶并行度、第 1 位的风险检测并行度及第 2 位的双缓冲 Q 打包。每次在请求外切换，每条请求用 candidate 专家路由、同一张卡、同一个 Decode 图和同样的长核。8K 和 32K 分别进行八轮，每轮遍历八种组合，各组合在每个次序恰好出现一次。每个开关的对照固定另两位，得到四个差值。先取轮内中位数，再汇报八轮中位数和获益轮数。全开与全关另直接对比。跨组时延差和机制对照各自保留，后者不能替代独立候选的整模测量。

## 页访问计数与跳页诊断

一条请求的最后一轮 Decode 在 8K、16K、24K、32K 时分别读取至多 65、129、193、257 个不同物理页。容量均为 260。每个 KV 页含 128 个 token。重复使用页号时，分数和乘 V 的贡献要按实际访问次数累计。跳页只取消没有访问的工作，禁止将部分和移到另一个物理槽位，否则会改变后续浮点归并次序。

1. 先用原版的图和分配器回放。单看强制产生的 token 相同不能说明算法相同。另用 `prefix_logits.py` 对比物理页序、128 行完整 logits、图重放次数。页序不一致时不得计算逐位等价。
2. 合成图诊断使用生产 QK、桥接、页权重与 PV，从 QK 就绪计时至 33 个部分和。每次只换一个环节，比较同一组缓冲中的浮点值。既检查连续页，也检查轮转页、任意页号、重复页和最后一个物理页，防止空页掩码隐藏未写值。
3. QK 保持 INT8 乘、INT32 累加，沿用原有的 FP16 分数交接。生产候选 prefix-live 仍会在全部物理页上执行两级 QK。按页跳过 QK 的实验有未通过对拍的情况，保留作诊断。桥接只读取有效页的分数，空页仍写峰值 -65504、分母 0。PV 保持同一组内每页的 FP16 计算、FP32 累加。每个头及每个物理页组的结果只写原来的地址，最后一级归并和 O 输入量化不变。
4. 运行前验证计划和组访问计数。保留无效组时，组号可乘一个与总任务数互素的整数再取模，用于分散连续任务。该排列与实际时延之间的关系要在设备上测量。`decode_stride.py` 只做负载敏感性分析，不代表实测处理器个数。
5. 脱敏计时用 `decode_screen.py` 汇总。逐层时差乘以 48 层、127 步，再减去逐步共享的元数据开销只用于筛选。正式速度仍用关闭 XProfiler 的 vLLM 端到端请求。

## 单独检查 Q 重排与 O 输入缓存

先为两套方案分别完成 32K 固定轨迹的九对复跑。以下实验只在请求之间切换三个开关，所有对照均使用同一专家路由和解码图。第 0 位改 Q 尺度顺序，第 1 位改重排，第 2 位仅改 O 编码。每轮请求都会独立核对开关的实际命中次数。激活开关进行诊断时仍以该版固定的权重和 K640 运行，正式计时使用独立的两个目录。

```bash
io="$OUT/prefix-live-io"
wide="$OUT/prefix-live-wide"
export PV_WIDE_CASE="$wide"
bash "$S/lengths.sh" "$io" length_moves 8 moves
python3 -B "$S/width_score.py" "$io/run/results/length_moves.json" \
    "$wide/fixed.json" "$io/fixed.json" "$OUT/moves.json"
```

## 单独观察生成过程

在同样的 128 步内，额外保留 vLLM 每步已产生的 `engine_core_timestamp`。诊断不更改采样器、目标 token 数或停止规则。以 vLLM 的 `scheduled_ts` 为起点，逐条核对第一个和最后一个时间戳与原有的 Prefill、Decode 指标。由此可以看出原生与自研哪一边先生成第 n 个 token。不要用这个表替代关闭观测时的 128 步整请求时延，也不要将它等同于只生成 n 步的独立实验。

```bash
curve=()
for arm in bf16 w8a8 prefix-live-local; do
    bash "$S/lengths.sh" "$OUT/$arm" length_curve 9 curve
    curve+=("$arm=$OUT/$arm/run/results/length_curve.json")
done
python3 -B "$S/token_curve.py" collect "$OUT" "$OUT/curve.json" "${curve[@]}"
```

## 从自然请求观察短回答

[按题实测](ANSWERS.md) · [相同步数复核](ANSWER_DEPTH.md)。另有[短块异步范围检查](LEAD.md)作为独立调度消融。

普通 `panel` 和 `score` 完成后，可以在同一张卡另启动三个时间戳观测进程。这里仍生成 128 步，在已有评分器认定的 EOS 位置取时间。每档固定抽 96 题，与全量的 384 题按输入摘要逐题对应。每条请求必须满足调度和派发要求。

```bash
stamps=()
for arm in prefix-live-local bf16 w8a8; do
    bash "$S/lengths.sh" "$OUT/$arm" length_answers 1 answers96
    stamps+=("$arm=$OUT/$arm/run/results/length_answers.json")
done
python3 -B "$S/answer_timing.py" "$OUT/ledger.json" "$OUT/fixed_lengths.json" \
    "$OUT/answers.json" "${stamps[@]}"
python3 -B "$S/answer_depth.py" "$OUT/ledger.json" "$OUT/answers.json" "$OUT/ci.json" "$OUT/answer-depth.md"
```

## 可选的微基准

下列实验只改新建的临时试验目录。`prefix-stream` 是修改分桶和 Q 打包之前的版本。先运行其 prepare，确认环境和快照与整模相同。不要把微基准放入封存目录或正式计时目录。每次复测改用新标签。输出为该临时目录下各自的 JSON。

```bash
lab="$OUT/probe_stream"
python3 -B "$R/replay_case.py" prefix-stream "$lab" prepare
for what in regions risk edge static map logical regroup row rings; do
    bash "$S/probe.sh" "$lab/run" "$what" "run_${what}"
done
```

- `regions` 和 `risk` 改变同一工作量的任务分组，`edge` 测 Q 定标与输出恢复。生成源码和实机输入与正式入口一致的部分会在构建时核对。`static` 再比较任务数由参数传入和编译进内核的区别。
- `map` 只看输入重排与定标表的生成，整合各输入后再核对所有行号、尺度与边界。`regroup` 利用 512 行内排序的条件先加载连续数据，在本地存储做查表，检查实机顺序、顺序和逆序三种排列，再计入 Q 读取和尺度恢复。`row` 测试输出投影的编码消费端，计时单列，不计为 Attention 单算子收益。
- `rings` 改变 K384 片上分数缓冲和 PV 操作数的槽数，另有两组将 K 尺度压缩存放、片上再展开。后两组仅测量已经备好紧凑尺度的主核。各自先验证 NaN 哨兵、全部分子、分母与峰值，只有逐值一致的候选才计时。构建会使用同一仓库中的 `benchmarks/kunlun_p800/build_native.sh`。
- `prefix_stride.py` 仅保留离线任务映射检查。减至 96 个逻辑簇的实验未完成并报告设备异常，已移除可执行入口。保留原 192 簇，不复跑该变体。
- `logical` 直接形成二维索引。曾失败的 `reshape` 编译探针只供诊断，默认复跑不执行。
- `guard`、`rect` 和 `pages` 只用于重建历史反例。需要额外的解码代码，可以用 `prefix-live-pair` 新建另一份探针目录。部分旧调度已知会产生错误数值。默认复跑不运行它们。不要将负例接进模型。
- 在仓库根目录，以 `python3 -B "$S/verify_prefix.py"` 审计随附脱敏结果。此命令无法替代实机重编和复跑。脚本依赖 NumPy。所有测试均需保留 Python 断言。

## 单独检查前两块的 PV 算法误差

取上述 early-flags 的非计分轨迹，采集原始状态后在独立试验目录里用 CPU 按 8 个行组完整复算 14 层。脚本通过 K384 的原查表函数恢复在线权重，检查实机分母、分子合成的浮点结果与原输出。重算中只对原本未回退的行替换 PV。此项不报告芯片速度。首次快速检查可用 `--banks 1 --indices 0` 和新的文件名。设置 `PV_STATES` 时先确认该目录来自相同版本及同一组数据。

```bash
python3 -B "$R/replay_case.py" early-flags "$OUT/early-flags" capture
cp "$S/prefix_policy.py" "$lab/run/"
PV_STATES="$OUT/early-flags/run/live-tensors" P800_TIMEOUT_SECONDS=7200 \
    bash "$R/lab.sh" cpu "$lab/run" prefix_policy.py first_precision.json --banks 8
```

## 有效题量与耗时

实际单卡开销见[批次计时](COST.md)。建议日常先跑每档 48 道分层抽样题，入围版本再跑满每档 384 道。若只想筛查量级在三个百分点左右的差异，优先选 240 题的[预算估计](BUDGET.md)，该数字只对现有题库有效。当前复跑脚本直接支持 48、96、192、240 和 384 题。240 是题量敏感性估算，本轮没有单开 240 题整模。题库只增加不同的验证长度，并没有增加独立问题的数量。阶段报告需要同时列出题数、命中率差、配对区间、自然生成时延，以及数据集复用的限制。对多套模型，用相同版本的快照与相同题序，不要用一次生成的答案替另一次评分。若只调整调度，还应核对每道题的输出摘要和回退次数。

48 题筛查沿用相同的分层样本和全部四个长度，先核对原生 W8A8 和上一轮通过完整词表对照的候选。按实际选型调整数组，保留独立标签。

```bash
pilot=()
for arm in w8a8 prefix-live-local; do
    bash "$S/lengths.sh" "$OUT/$arm" length_pilot 1 48
    pilot+=("$arm=$OUT/$arm/run/results/length_pilot.json")
done
python3 -B "$S/score_panel.py" "$OUT/pilot.json" "${pilot[@]}" --fixed "$OUT/fixed_lengths.json"
```

- 对同一路线的不同配置，`score_panel.py` 逐条比较输入摘要、长度、实际调度、图、路由和长核。只公开检查信息、相对性能、脱敏指标及摘要。原始题面、参考答案和 logits 保留在研究环境。
- `panel_precision.py` 的同时区间将同一问题的多个长度聚成一组。进一步按任务内指定来源段落的前 32 个 token 是否相同做保守的分组。它能缓解对重复输入的过度计数，但不能消除多轮调参和题库选择偏差。
