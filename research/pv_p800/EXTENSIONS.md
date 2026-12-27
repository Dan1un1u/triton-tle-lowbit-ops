# P800 补充实验复现

用于[实验记录](EXPERIMENTS.md)的第 59 节起。整模验收、固定轨迹和模型准确率请走[主复跑入口](README.md)。这些脚本测的是机制、独立子过程或附带约束的可行范围。离线筛查不计入板上速度。只有运行生产入口、核对摘要与请求轨迹后才能报告整模收益。

## 准备私有工作区

先完成主入口的镜像、运行环境和设备检查。在 Linux 主机同一 Bash 中操作。下文的 `$RUNS`、`$PV_CASES`、`$PV_PAGES_DIR` 使用主复跑说明中的**绝对路径**。`$RUNS` 在仓库外。创建新的本地克隆用于生成变体，执行位置从本研究分支的干净仓库根目录开始。禁止直接在交接分支生成变体。CPU 模式没有挂载设备。实机模式只使用指定的空闲 P800。

```bash
set -euo pipefail
R=$(mktemp -d "$RUNS/pv-extra-XXXXXXXX")
git clone --no-hardlinks --quiet . "$R/src"
cd "$R/src"
H=research/pv_p800
L="$H/lab.sh"
W=src/lowbit_ops/backends/kunlun_p800/native
stem=p800_history_640_depth3
D="$R/priorA"
E="$R/evidence"
export P800_TIMEOUT_SECONDS=18000
mkdir "$E"
python3 -B "$H/select_plan.py" pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 29 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter --ingress 3 --merge-repairs --targeted 8 --bind-rows
bash "$L" prepare "$D" "$stem"
sha256sum "$D/long_variant/$stem.xpubin"
```

这份无改动对照的摘要应为 `d7022af7b6166cb1ec7d3f99f42dd3ef1e5423756f3beead6dcc2bfd1b925d68`。若不同，先核对源码、配置和镜像，单独记录版本。下文不提供模型、私有张量、编译器安装包或裸二进制。不要把捕获目录加入 Git。

## 输入和离线筛查

- `BASE` 指非计分基础请求的 live-tensors，含 tail-layer-96.pt 至 tail-layer-191.pt。`CAL` 下分别是 calibrate-memo、calibrate-program、calibrate-stream、calibrate-repeat、calibrate-tables 和 calibrate-logbook。原筛查在若干早期配置上采集，输入摘要保存在各项证据中。在新候选上重新生成这些文件只能作为另一次实验。
- `FLOW` 为另一组真实请求的 96 份长段数据，来自合并保护版本的 capture。用于换排和调度。不要把它和用于拟合的 BASE 混用。校准请求、固定轨迹和正式评测请求分开。
- 每组都由主入口的 `capture` 或下列非计分扩展产生。新采集在**另一个**已 prepare、完成 fixed 且还没有 live-tensors 的专用目录运行。扩展脚本会在容器工作区生成独立子目录。检查实际路径后设置 BASE、CAL、FLOW。采集与筛查需预留数百 GB，按需选择实验。

```bash
PV_CAPTURE=$(seq -s, 96 191) PV_DOMAINS=memo,program,stream,repeat,tables,logbook \
  bash "$H/natural.sh" "$PRIVATE_RUN" portable calibration 0 1
```

下列命令写入新的结果目录。使用主机 Python 的 NumPy 运行汇总，严核对项需要与留档原始输入一致的参照。对新输入不要跳过摘要检查，把本次生成的原始文件及其对应汇总放在同一实验目录。旧版归档核对脚本 `page_summary.py` 还会读取仓库 evidence/row_freedom.json，`visit_summary.py` 还会核对原始七组标定的数量。这些属于归档检查，移植到新数据时另建证据。

```bash
G="$R/rowgauge"
bash "$L" prepare "$G"
for tag in base repeat tables; do
    state="$CAL/calibrate-$tag"
    if [[ $tag == base ]]; then state="$BASE"; fi
    for spec in row_freedom: page_exposure:page- page_floor:floor- shared_selection:shared- exception_screen:exc- column_screen:cols- temporal_screen:prev-; do
        PV_STATES="$state" bash "$L" cpu "$G" "${spec%:*}.py" \
            --input /states --out "${spec#*:}$tag.json"
    done
    PV_STATES="$state" bash "$L" cpu "$D" gain_screen.py --out "gain-$tag.json"
done
python3 -B "$H/page_summary.py" "$G" "$E/pages.json"
python3 -B "$H/selection_summary.py" "$G" "$E/selection.json"
python3 -B "$H/temporal_summary.py" "$G" "$E"
python3 -B "$H/gain_summary.py" "$R" "$E/gains.json"
```

## 单区间与双区间

最优数量求解使用完整七组标定。若已经有与输入匹配的 window_screen 输出，可将 `$R/windows` 指向它，并跳过窗口生成步骤。保持原采样参数。先检查解的可行性，再用主核验证实际时延。

```bash
T="$R/windows"
bash "$L" prepare "$T"
for tag in base memo program stream repeat tables logbook; do
    state="$CAL/calibrate-$tag"
    if [[ $tag == base ]]; then state="$BASE"; fi
    PV_STATES="$state" bash "$L" cpu "$T" window_screen.py --banks 32 --input /states --out "$tag.json"
    PV_STATES="$state" PV_TABLES="$T" bash "$L" cpu "$G" support_bounds.py --input /states --name "$tag" --root /tables
done
python3 -B "$H/interval_oracle.py" "$T" "$E/oracle.json"
python3 -B "$H/support_oracle.py" "$G" "$G/support.json" --controls "$T"
cp "$W/$stem.xpu" "$R/plain.xpu"
sed -i '1i#define PV_VISIT_PAIR 1' "$W/$stem.xpu"
V="$R/visitD1"
bash "$L" prepare "$V" "$stem"
cp "$R/plain.xpu" "$W/$stem.xpu"
mkdir "$V/arms"
cp "$D/long_variant/$stem.xpubin" "$V/arms/pinned.xpubin"
cp "$V/long_variant/$stem.xpubin" "$V/arms/visit.xpubin"
cp "$G/support.json" "$V/"
for tag in actual linked relaxed; do
    opts=()
    if [[ $tag != relaxed ]]; then opts+=(--selection support.json); fi
    if [[ $tag == linked ]]; then opts+=(--compare-control); fi
    PV_STATES="$FLOW" bash "$L" run "$V" visit_bench.py --input /states --out "$tag.json" "${opts[@]}"
done
python3 -B "$H/visit_summary.py" "$G" "$V" "$E"
```

## 例外键与缓冲回收

先跑独立的预打包矩阵测试，再在生产源码上修改发射回收。运行 retire_sources 前确认当前目录为上文新建的实验克隆。变更只发生在这个克隆。

```bash
for spec in excmac1:pv_exceptions:check_exceptions queue1:pv_exception_queue:check_exception_queue splitP1:pv_split_columns:check_columns; do
    IFS=: read -r folder kernel check <<< "$spec"
    bash "$L" prepare "$R/$folder" "$kernel"
    PV_STATES="$BASE" bash "$L" run "$R/$folder" "$check.py"
done
python3 -B "$H/exception_summary.py" "$G" "$R/excmac1/exception-clocks.json" "$E"
mkdir "$R/unmodified"
cp "$W/$stem.xpu" "$W/p800_pv_pipeline.hpp" "$R/unmodified/"
for mode in ordinary pv qk both; do
    cp "$R/unmodified/"* "$W/"
    python3 -B "$H/retire_sources.py" "$mode"
    bash "$L" prepare "$R/ret-$mode" "$stem"
    mkdir -p "$R/ret-ordinary/arms"
    cp "$R/ret-$mode/long_variant/$stem.xpubin" "$R/ret-ordinary/arms/$mode.xpubin"
done
cp "$R/unmodified/"* "$W/"
cmp "$R/ret-ordinary/arms/ordinary.xpubin" "$D/long_variant/$stem.xpubin"
PV_STATES="$FLOW" bash "$L" run "$R/ret-ordinary" retire_bench.py --out all.json
python3 -B "$H/column_summary.py" "$R" "$E"
```

## 跨块预测和写页代价

K640 预排序使用前一分块捕获的实际 Q 和 K。物理页快照用于估计排列的额外成本，只共用层号和排列，轨迹不相同。排名脚本不生成预测分数，先由 CPU 准备它们。

```bash
python3 -B "$H/permutation_sources.py" "$D"
cp "$E/temporal.json" "$D/"
PV_STATES="$BASE" bash "$L" run "$D" rank_bench.py
PV_STATES="$BASE" bash "$L" run "$D" permutation_bench.py --precomputed-only
PV_STATES="$BASE" bash "$L" run "$D" permutation_bench.py
PV_STATES="$BASE" bash "$L" run "$D" prior_bench.py --out prior.json
python3 -B "$H/temporal_cost.py" "$R" "$E"
```

## 编译阶段定位

只使用 CPU 模式。输入为自有的 Triton 最小程序。重新审查原版四个目标 ELF。其余程序做离线编译，预计会保留若干失败日志。不要发射独立 indices 测试。若厂商编译器更新，不应要求新版本仍发生旧版错误。归档核对仅适用于相同编译器和源码。

```bash
for layout in on off ron roff; do
    opts=()
    if [[ $layout == r* ]]; then opts+=(--row); fi
    if [[ $layout == *on ]]; then opts+=(--sdnn); fi
    bash "$L" cpu "$D" compiler_stages.py "st3-$layout" "${opts[@]}"
done
for example in indices halfplanes regroup; do
    for route in on off; do
        opts=()
        if [[ $route == on ]]; then opts+=(--sdnn); fi
        name="op4-$example-$route"
        if ! bash "$L" cpu "$D" compiler_stages.py "$name" --program "$example" "${opts[@]}" > "$D/$name.log" 2>&1; then
            printf '保留编译失败日志 %s\n' "$D/$name.log"
        fi
    done
done
cp "$H/evidence/selector.json" "$E/"
python3 -B "$H/compiler_summary.py" "$D" "$E"
```

## 从首次捕获复核写回和概率编码

下面的命令从干净的研究分支根目录执行，沿用[主复跑说明](README.md)的环境。每个命令创建自己的新目录。只想复核 96 层时，先完成 `safe` 的 `prepare`、`fixed`、`capture` 及 `audit_captures.py`。复核倍率时另开一个 `bound` 的 `prepare`、`spot` 和 `audit_captures.py --spot`，保留原始实机张量。不要仅靠文件名相同替换输入。核验包括捕获来源的 K640、每份输入摘要和原始输出。

```bash
H=research/pv_p800
export P800_TIMEOUT_SECONDS=18000
bash "$H/panel_study.sh" drain "$RUNS/writes" "$RUNS/safe"
bash "$H/panel_study.sh" saturation "$RUNS/clipping" "$RUNS/qa-bound"
```

- `writes` 对相同的 96 份实机数据测原实现、仅改临时地址、每份就绪即写回。接着加入双缓冲和切分版本，逐项排查按位等价性。先做无插桩九轮图计时，另行构建局部计数器版本，最后对 144、191 抽取 XProfiler。末尾的 `drain.json` 同时核对三份证据。这里的写回指 K640 未归一化分子的写出，仍需后续归并和保护。
- `clipping` 固定同一张 29 号策略表及真实修复计划。对三条请求各自的后两个分块做五臂轮换。先测 144、191，统计时按原始编号分块。结果中 `zero` 关闭整数区间，只保留浮点 PV。127、160、192、254 只改变曝光倍率，物理码值始终限制到 0 至 127。`saturation.json` 中耗时是图计时的主核项目，误差取保护、归并及 BF16 写回完成的输出。以下另用 CPU 拆分 BF16 写出的影响，按主机资源自选并行度。

```bash
python3 -B "$H/component_audit.py" "$RUNS/qa-bound" --cast --workers 4 --threads 4 --parallel 4
python3 -B "$H/saturation_summary.py" "$RUNS/clipping/127" "$RUNS/qa-bound" \
  "$RUNS/clipping/with-cast.json" --cast "$RUNS/qa-bound/run/pv-cast2"
```

## 在一次引擎生命周期内交叉计时

`bound` 和 `drain` 同时保有两个候选二进制。使用同一模型、输入和专家路由，每题轮换四次，交叉切换写回方式与整数面板预算。所有四次均自然生成，逐请求验证控制字、二进制、192 次长段与 127 次 Decode 图重放。每四题组成一个顺序均衡组。分层自举时保持组的完整性。每题生成轨迹可能不同，分析时保留输出摘要、修复计数和答题结果。四题预检仅检查路径和数据格式，不参与统计。

```bash
bash "$H/drain_study.sh" "$RUNS/four-pilot" 0 4
python3 -B "$H/drain_score.py" "$RUNS/four-pilot/bound/run/results/drain-cross.json" "$RUNS/four.json"
bash "$H/drain_study.sh" "$RUNS/four-full"
python3 -B "$H/drain_score.py" "$RUNS/four-full/bound/run/results/drain-cross.json" "$RUNS/interaction.json"
```

交叉计时用于拆开两种优化。固定轨迹的九对中位数、独立启动的 384 题计时、同一实际输入的 PV 输出误差仍按主入口分别执行。重新编译的 K640 摘要与[归档摘要](evidence/drain.json)不同时，`drain_score.py` 默认拒绝计入本轮成绩。

## 不改变 P 量化策略，重复自然生成

四题预检中，改变写回次序后并非每次都能生成完全相同的 128 个 token。为判断这一现象是否超出引擎自身的重复波动，固定策略 29，各用同一个二进制生成两次。取每个分片前 16 题，轮换 AABB、BBAA、ABAB、BABA、ABBA、BAAB 六种顺序。每个二进制在四个位置的出现频率相同。每题分别计算同一二进制内的两个不同率和跨二进制的四个不同率，最后取按题配对的差。不要把四次运行的结果视作四道独立试题。

```bash
H=research/pv_p800
bash "$H/drain_study.sh" "$RUNS/writes-repeat" 0,1,2,3,4,5 16 repeat
python3 -B "$H/write_repeat.py" "$RUNS/writes-repeat/bound/run/results/drain-cross.json" "$RUNS/repeat.json"
```

这是对自然生成稳定性的诊断。它不能取代逐元素检查，也不会参与正式 384 道题的速度或得分统计。

## 对照引擎不切换时的输出波动

在同一物理设备上重新启动两次引擎，先原生 W8A8 后分批写回候选。每个进程内每道题连续执行四次，不替换运行时函数，不切换整数预算，不对候选切换二进制。下面的例子使用每分片前 16 条，与前一节相同。把 16 换成 4 可先做小试验。

```bash
H=research/pv_p800
bash "$H/repeat_study.sh" "$RUNS/no-switch" 16
python3 -B "$H/write_repeat.py" "$RUNS/no-switch" "$RUNS/no-switch.json" --regular
```

每题有六种配对，分别检查首个位置、完整输出、截至 EOS 的评分序列、是否得分和保护次数。配对数只用于描述同题变化，不代表独立样本数。

## 输入固定时的整数覆盖率和保护信息回传

先用主手册的 `safe` 做完 prepare、fixed 和 capture，保留 192 个层次的真实状态。每组另用一个新目录。工作副本中的 `saturate_bench.py` 和 `guard_order.py` 只负责分析，不重编已经 pin 到 `drain` 的模型和二进制。计时阶段关闭 XProfiler。

```bash
H=research/pv_p800
export PV_STATES="$RUNS/safe/run/live-tensors"
python3 -B "$H/replay_case.py" drain "$RUNS/pressure" prepare
D="$RUNS/pressure/run"
cp "$H/saturate_bench.py" "$H/window_pressure.py" "$D/"
bash "$H/lab.sh" run "$D" window_pressure.py --indices 98 191 144 96 --out pilot.json
bash "$H/lab.sh" run "$D" window_pressure.py --out full.json
python3 -B "$H/window_pressure.py" --score "$D/full.json" --out "$RUNS/windows.json"
python3 -B "$H/window_model.py" "$RUNS/windows.json" "$RUNS/window-predictions.json"
python3 -B "$H/replay_case.py" drain "$RUNS/flags" prepare
D="$RUNS/flags/run"
cp "$H/guard_order.py" "$D/"
bash "$H/lab.sh" run "$D" guard_order.py --loops 32 --out guard-32.json
bash "$H/lab.sh" run "$D" guard_order.py --matrix --loops 20 --out with-mac.json
python3 -B "$H/guard_summary.py" "$D" "$RUNS/flags.json"
unset PV_STATES
```

`window_pressure.py --score` 检查真实输入快照哈希与仓库中已存的 96 层是否相同。不同采集的张量不能混到同一份报告里。重新 capture 时先在同一批状态上跑写回基准，用 `--provenance "$RUNS/本次写回汇总.json"` 指定同一批输入的来源记录。额外区间只用于分析可达到的速度范围。不要把它们写入模型配置。回传调度的四种方式都要等归一化完成，四种计时都包括选出要修复的行，不包括后续重算。

## 自然生成时记录物理页序

```bash
H=research/pv_p800
bash "$H/layout_study.sh" "$RUNS/layouts" 16
python3 -B "$H/layout_report.py" "$RUNS/layouts/run/results/layouts.json" "$RUNS/layouts-summary.json"
```

每个分片前 16 题，同一道题连续生成八次。使用原有的 `begin_route_layout_audit` 和 `finish_route_layout_audit` 观察真实分配器。不指定物理页，不改变路由，不强制生成轨迹。比较时以实际 257 页次序摘要分组，逐题计算每组 128 个位置的输出是否相同、首个 EOS 前的评分序列是否相同、正确与否是否相同、所有 logits 是否相同。一次请求产生的多对比较存在相关性，不能当成独立重复数。复制 logits 需要额外费用，严禁使用此目录的时间作为速度结果。

## 固定调度对照与同引擎交错开关

在同一张已选好的板上顺序执行下面的命令。重编实验列出的版本是研究分支的一次审计快照。新的开发提交可以用相同方法复跑，保留新源码和命名配置的区别。

```bash
H=research/pv_p800
for t in drain early-flags; do
    for action in prepare fixed boundary; do
        python3 -B "$H/replay_case.py" "$t" "$RUNS/check-$t" "$action"
    done
done
for action in prepare fixed boundary; do
    python3 -B "$H/replay_case.py" drain "$RUNS/from-head" "$action" --current
done
python3 -B "$H/guard_joint.py" "$RUNS/schedule.json" \
    "$RUNS/check-drain" "$RUNS/check-early-flags" "$RUNS/from-head"
bash "$H/guard_study.sh" "$RUNS/guard-pairs" 16
python3 -B "$H/guard_toggle_score.py" \
    "$RUNS/guard-pairs/run/results/guard-toggle.json" "$RUNS/readback-contrast.json"
```

前一个命令检查受测的长短核、配置、风险和同页序的输出观测。若开发者已经修改内核或数值合同，应改用 [README](README.md) 的常规验证。后三份目录之间的跨启动差值不适合测量几毫秒的变化。交错实验用到 96 题，每题八次，检查每轮的实际异步复制次数是 0 或 192。配对使用相差四次访问的记录，不预设这一定等价于真实页序。只有单独的页序实验记录了真实分配次序。区间按任务和分片分层、按题而非按单次访问重采样。

## 在相同输入上分开检查截峰倍率和区间重拟合

下列诊断在上述整数窗口压力试验的同一卡和同一批 capture 上运行。只在单测中更换四个区间字，保持配对任务和分批写回。这里的 P192 仍使用有符号 INT8 并截峰到 127，乘数 192 不表示码值上限。计时之外重新计算所有输出。

```bash
H=research/pv_p800
export PV_STATES="$RUNS/safe/run/live-tensors"
python3 -B "$H/replay_case.py" drain "$RUNS/cross127" prepare
python3 -B "$H/replay_case.py" drain-refit "$RUNS/cross192" prepare
D="$RUNS/cross127/run"
cp "$H/packing_interaction.py" "$H/saturate_bench.py" "$D/"
cp "$H/evidence/fit192.json" "$D/refit.json"
cp "$RUNS/cross192/run/long_variant/p800_history_640_depth3.xpubin" "$D/stream192.xpubin"
bash "$H/lab.sh" run "$D" packing_interaction.py --out split-all.json
mkdir "$RUNS/split-summary"
cp "$RUNS/windows.json" "$RUNS/split-summary/window_pressure.json"
cp "$H/evidence/fit192.json" "$RUNS/split-summary/"
python3 -B "$H/packing_interaction.py" --score "$D/split-all.json" \
    --out "$RUNS/selection.json" --evidence "$RUNS/split-summary"
unset PV_STATES
```

另在原写回版本上对比 `bound`、`sat192`、`refit192`，依次改变编译倍率和运行时区间。每个版本在独立目录做 prepare、fixed、boundary 和 natural。`refit192` 另做 shadow。切换目录时仍需同卡。复跑 [refit_compare.py](refit_compare.py) 的跨板一致性检查需要与之前的独立测量使用不同的板卡。一般复现实验用 [stage_results.py](stage_results.py)，输入时将本板的 bf16 和 w8a8 放在最前，再加上述三个配置。

## 风险位的提交、等候和整段重叠

保持物理卡和版本不变，各自新建追踪目录。脚本复用对应的历史源码，必要时只在采集目录使用新版 NVTX 插桩脚本，`profile-instrumentation.json` 记录插桩器切换前后的摘要和当前驱动提交。操作顺序由 [AST 测试](../../tests/test_p800_profile_hooks.py) 核对。不要拿附加标记的耗时填九对速度表。

```bash
H=research/pv_p800
for t in drain early-flags; do
    python3 -B "$H/replay_case.py" "$t" "$RUNS/trace-$t" profile
done
python3 -B "$H/guard_profile.py" "$RUNS/flag-pair.json" "$RUNS/trace-drain" "$RUNS/trace-early-flags"
```

`FLAG_EARLY_ISSUE` 位于 `COMPACT_COMPUTE_SUBMIT` 内，前者不能再加到后者上。同步版的 `RANGE_FLAGS_READ` 包含复制和等待。提前版在同一条流上，主机等待的是标志复制结束时记录的事件。范围未被记录设备活动覆盖的部分仍可能包含调度和采样遗漏。必须配合前述无追踪、按题交错的比较。

还可以从上述两份原始追踪里抽取每层的 `normalize_scatter`，以该设备事件的起点为零，与同层的标志回传等待、CPU 重算决策分别求交。程序需读两份完整设备 JSON，不需要设备权限。输入所用方案与上面的 `guard_profile.py` 保持一致。仅保留相对时间与摘要，拒绝时钟警告、测量缺失或阶段关联不明的结果。

```bash
python3 -B "$H/guard_intervals.py" "$RUNS/trace-drain" "$RUNS/trace-early-flags" \
    "$RUNS/flag-pair.json" "$RUNS/guard-intervals.json"
```

要把 131 段的设备事件逐层还原，继续执行以下命令。保留原始追踪及中间文件在本地。仅发布核对过时间和调用次数的分类结果。遇到新的发射顺序需先重新确认其含义。

```bash
for t in drain early-flags; do
    python3 -B "$H/timeline_sections.py" "$RUNS/trace-$t" "$RUNS/trace-$t.private.json"
done
python3 -B "$H/phase_attribution.py" "$RUNS/trace-drain.private.json" "$RUNS/trace-early-flags.private.json" \
    "$RUNS/flag-pair.json" "$RUNS/timeline.json"
```

## 关闭整数区间与直接丢掉计算的区别

零配额关闭整数编码后，所有面板仍做浮点 PV。删掉面板则既不累加分子，也不累加分母。先在新的 `drain` 目录做未计时的 `spot`，用其 3 条实机输入的逐层记录作交叉校验。采集完成后，误差对照只运行 CPU，重算 288 份 24K 和 32K 长段。保留所有物理行、保护和真实输入。下列最后一条命令需要 NumPy。

```bash
H=research/pv_p800
Q="$RUNS/drain-spot"
for action in prepare spot; do python3 -B "$H/replay_case.py" drain "$Q" "$action"; done
python3 -B "$H/audit_captures.py" "$Q" --spot --workers 4 --threads 4
python3 -B "$H/component_audit.py" "$Q" --omit --workers 4 --threads 4 --parallel 4
python3 -B "$H/omission_score.py" "$Q" "$RUNS/omission.json"
```

`omit` 是删掉整数区间后重归一，`centroid` 按每个面板内 V 的算术均值和精确浮点权重和近似被删分子。`mass_only` 保留现有整数分子、使用原分母。`mass_with_centroid` 进一步按每个面板损失或多出的权重和、用对应 V 均值补偿分子。此处假设可以免费获得这些统计量，不能按它们推算速度。

## 固定 QK 和 V 后，分别看 Softmax 与 PV 的误差

沿用上节同一份三题实机数据和已核验的 288 份长段结果。此项只用 CPU。用共享的 INT32 点积和持久化 Q/K 步长算稳定 FP32 Softmax，不做同精度验收。逐级加入半精度暂存与尺度、半精度乘法、生产 EW16 与实际修复行、混合 PV、BF16 写回。每级都在上一层结果上考察，不将相对误差逐项相加。保存完整的误差 Gram 矩阵。旁路的宽表控制使用同锚点和相同的修复行，仅当不存在其他无效行时汇报。这个旁路与冻结模型自身运行时的锚点、保护和激活分布可能不同。

```bash
python3 -B "$H/component_audit.py" "$Q" --softmax --workers 6 --threads 4 --parallel 18
python3 -B "$H/softmax_score.py" "$Q" "$RUNS/softmax.json"
```

按机器实际可用核数调整并发。本轮使用每项任务 6 份、每进程 4 线程，共 18 个进程。运行时间可能超过单个普通基准。中断后用同一目录、相同命令恢复，已有分片逐行核对输入摘要。结果在 `pv-softmax64`，不要混入原先使用不同减法精度的旧目录。

核对 `summary.all.fp64_check` 与 `summary.all.fp32_sub_check`。前者要求各级差值的内积总和与直接对整份输出作 FP64 减法后求平方和一致。后者记录先做 FP32 减法的差别，专门复现[第 113 节的失败](EXPERIMENTS.md#trial-113)。对比 [第 115 节](EXPERIMENTS.md#trial-115) 时应先看每个阶段的 `partial` 与 `pieces`，再核对 `before_cast_budget` 和 `interaction`，保留 `invalid_wide` 的行数。

## 矩阵恢复系数的离线筛选

用同一批 7 份非评测输入，在程序输出 INT8 PV 的局部结果后，按相同比例改变分子与附加的分母列。P127、P192 都另外跑一遍原始估计器。原始恢复倍率为 1，扫描需复现该点的每个头与区间的误差。离线容器使用 `PV_STATES` 挂载实机输入。主机侧的拟合步骤需要 NumPy。材料含义见本页开头。

```bash
H=research/pv_p800
RATIO="$RUNS/ratio-check"
bash "$H/lab.sh" prepare "$RATIO"
for t in 127 192; do
    mkdir "$RATIO/g$t" "$RATIO/rec$t"
    for label in base memo program stream repeat tables logbook; do
        input="$CAL/calibrate-$label"
        if [ "$label" = base ]; then input="$BASE"; fi
        PV_STATES="$input" bash "$H/lab.sh" cpu "$RATIO" window_screen.py \
            --input /states --integer-dots --banks 32 --threads 3 --p-target "$t" --out "g$t/$label.json"
        PV_STATES="$input" bash "$H/lab.sh" cpu "$RATIO" recovery_gain.py \
            --threads 3 --target "$t" --out "rec$t/$label.json"
    done
    python3 -B "$H/recovery_fit.py" "$RATIO/g$t" "$RATIO/rec$t" \
        "$H/evidence/peak_envelope.json" "$RATIO/summary-$t.json" --target "$t"
done
```

上面最后一条命令会用 [原始标定摘要](evidence/peak_envelope.json) 检查输入。若采用新采集，在独立目录用对应的两套新标定结果生成新的摘要，禁止将其当作对旧样本的精确复现。以上扫描不读取问答标签或得分。每层、每头可分别选择倍率的数字只说明此离散集合内的标定覆盖能力。

## 两个短段的任务投放对照

使用尚未修改短核的 `drain` 目录和前述 `safe` 的 192 份快照。8K、16K 各用 8 层。首层子集扫描会减少发射的任务数，只用于判断逻辑任务数和时间的关系。正式对照完整运行 512 个任务，校验所有分子、分母、峰值、风险位、未重算结果。时间仅包含主核，不包含校准和输出归一化。

```bash
H=research/pv_p800
python3 -B "$H/replay_case.py" drain "$RUNS/prefix-load" prepare
D="$RUNS/prefix-load/run"
cp "$H/prefix_balance.py" "$D/"
PV_STATES="$RUNS/safe/run/live-tensors" bash "$H/lab.sh" run "$D" prefix_balance.py --out balance.json
python3 -B "$H/prefix_balance.py" --score "$D/balance.json" --out "$RUNS/short-summary.json"
```

```bash
PV_STATES="$RUNS/safe/run/live-tensors" bash "$H/lab.sh" run "$D" prefix_balance.py --balance --out minload.json
python3 -B "$H/prefix_balance.py" --balance --score "$D/minload.json" --out "$RUNS/optima-summary.json"
```

第二轮针对同一个短段二进制和同一批输入。每个逻辑任务覆盖 64 行新查询及一组头。将可见键数除以 384 向上取整，加上整数常数作为任务代价。512 个任务分到 192 条逻辑执行序列，128 条各三个任务，64 条各两个。最大代价至少是全部任务代价均值的上取整，也至少是最短 384 个任务总代价除以 128 的上取整。脚本构造达到两者最大值的指派，改变同行任务的先后顺序和临近执行序列的头分布。这个下界只对可加的代价模型成立，片上争用和执行队列可能使实机结果不同。

## 提前回传与整数 PV 的交互

每次保持同一个 `early-flags` 二进制。整模仅在请求之间改变两项配置，即区间表 24 或 29、归一化之后阻塞回传或归一化之前异步回传。四个配置都使用分批写回，回到 24 号表只关闭整数 PV，保留 INT8 QK 和其他改动。各重复都核对实际读取的表、保护标志回传计数、长段二进制与调用数和图重放。

```bash
H=research/pv_p800
# 先用同一分片四题确认入口与表项
bash "$H/joint_study.sh" "$RUNS/joint-test" 4
python3 -B "$H/drain_score.py" --joint "$RUNS/joint-test/run/results/joint-cross.json" "$RUNS/joint-pilot.json"
# 再用每个分片全部 64 题
bash "$H/joint_study.sh" "$RUNS/joint" 64
python3 -B "$H/drain_score.py" --joint "$RUNS/joint/run/results/joint-cross.json" "$RUNS/joint.json"
```

按相邻四题轮换先后顺序。每组中每个配置在每个位置出现一次，所有相邻有序对在四个题内各出现一次。统计按分片、按四题为组重采样。比较提前回传时的整数 PV 收益用 `pv_after_early`，比较启用整数 PV 时的提前回传收益用 `early_after_pv`。交互量是联合节省减去两个单开节省，正值说明有额外收益。正式成绩仍按未插入切换和审计回调的各自独立目录。

## 如何确认换一轮官方基线不会改变结论

沿用 [README](README.md) 第 2、3 节的 shell 环境和同一块物理卡。中间轮与收尾轮可在不同时段分开执行。每次 prepare 使用空目录。冻结自研只再测固定请求。以下汇总命令需要 Python 和 NumPy，有原始 JSON 即可离线运行。

```bash
for phase in interim closing; do
    for cfg in bf16 w8a8 frozen; do
        if [[ $phase == interim && $cfg == frozen ]]; then continue; fi
        for step in prepare fixed; do
            python3 -B "$lab/replay_case.py" "$cfg" "$RUNS/$phase-$cfg" "$step"
        done
        if [[ $phase == closing && $cfg != frozen ]]; then
            python3 -B "$lab/replay_case.py" "$cfg" "$RUNS/$phase-$cfg" natural
        fi
    done
done
mkdir "$RUNS/repeats"
cp "$RUNS/fixed-comparison.json" "$RUNS/repeats/stage_fixed.json"
cp "$RUNS/eval-384/ledger.json" "$RUNS/repeats/stage_ledger.json"
python3 -B "$lab/repeat_baselines.py" "$RUNS/repeats/controls_repeat.json" \
    "$RUNS/interim-bf16" "$RUNS/interim-w8a8" --tag "$candidate" \
    --closing "$RUNS/closing-bf16" "$RUNS/closing-w8a8" "$RUNS/closing-frozen" \
    --natural "$RUNS/closing-bf16/run/results/natural.json" "$RUNS/closing-w8a8/run/results/natural.json"
```

观察 `summary.measurements` 的三组比值，另读 `comparison.agreement` 查看自然生成的逐题一致性。统计时不得把复用同一份候选计时得到的比值当作相互独立的重复测量。

## 顺序对换的独立进程对照

此试验独立于首轮所有同卡对照。先结束同一研究的并发任务，确认目标设备空闲。固定 `P800_DEVICE` 和 `P800_UUID`，其余环境与主手册相同。在一张卡上串行执行 12 次独立 prepare、固定轨迹和必要的尾块检测。每个目录只测一种方案，顺序见[第 110 节](EXPERIMENTS.md#trial-110)。只需要计时和预备的两份真实尾块，五份分页对照仍用主手册中的 boundary 单测。

```bash
python3 -B "$lab/serial_sweep.py" run "$RUNS/serial"
python3 -B "$lab/serial_sweep.py" score "$RUNS/serial" --output "$RUNS/serial.json"
```

评分只读取每个编号目录的 `case.json`、`fixed.json` 和 `position.json`。本实验不含自然生成或下游评分。[正反两轮的实测记录](EXPERIMENTS.md#trial-116)。
