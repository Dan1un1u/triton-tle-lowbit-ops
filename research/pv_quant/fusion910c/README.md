# 昇腾 910C 分页 PV 融合研究

研究分支 `research/910c-pv-fusion` 从 [路线 B 的受保护页分支](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/66a7823d90e932a216d70cb328ab92cfac96b6ea/research/pv_quant/protected910c) 开出。引入[路线 A 的开发集标定与下游对照](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/b78ae80169bc771fff3eac7307504eb3a3d7ed34/research/pv_quant/pv8_910c)。改动全部放在此目录，保留原分支和冻结交接入口。

请先读[结果与取舍](RESULTS.md)和[数据流与验证边界](METHOD.md)。逐轮对照和失败案例见[实验记录](EXPERIMENTS.md)。对应模型为 Qwen3-30B-A3B-Instruct-2507。整模加速比取同板原始 BF16 耗时除以候选耗时。下游质量与原生 W8A8 比较。

第一次复跑建议阅读[环境与目录设置](#在已有-910c-上复跑)，再跳到[完整组合](#验证完整的确定性组合)。其中 `bound` 为推荐的 4 层 Orbit 策略，`bound9` 在此基础上再保护 9 层。其他章节保留各阶段单项实验。只想复核已提交的脱敏记录时，在本目录运行以下命令。前四条仅需 Python 标准库，第五条运行离线单元测试。实际推理另需服务器上的模型、原始输入和运行环境。

```bash
python3 -B check_results.py
python3 -B quality_check.py --expanded
python3 -B check_fusion.py
python3 -B check_decision.py
python3 -B -m unittest test_fusion test_extra
```

## 在已有 910C 上复跑

1. 选一张两个 die 都空闲的物理板卡，避免和别人的任务共享。一次对比中的重放、基线、候选保持同板。下次换板使用新目录。
2. 在部署过冻结 C8 的宿主机上工作。需要[路线 B 的冻结包和镜像](../protected910c/VALIDATION.md)、配套驱动、Python 3、Docker 和 CANN。冻结包的路径由 [run.py](../protected910c/run.py) 给出。保留相邻的 `protected910c`、`fusion910c` 目录，两个目录均从本分支复制。构建脚本核对本地镜像 ID，不拉取新镜像。
3. 将变量 `A` 指向已有的路线 A 资产根目录。需含 `keyScale1/dev_k.json`、`vcal1/dev_scale.json` 和 `native1` 的三组原始评分驱动，另有 `records1/inputs`、`lb_public/lb32`、`fresh1/inputs` 和 `qa32/inputs`。后者供开发用例使用。生成方式见路线 A 的 [CALIBRATED.md](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/b78ae80169bc771fff3eac7307504eb3a3d7ed34/research/pv_quant/pv8_910c/CALIBRATED.md) 和 [NATIVE.md](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/b78ae80169bc771fff3eac7307504eb3a3d7ed34/research/pv_quant/pv8_910c/NATIVE.md)。仓库只保存代码和汇总，不包含权重、标定表、题目、回答或实机激活。
4. 每个脚本阶段依赖前面阶段成功完成。工件指针只在命令成功后写入，禁止覆盖已有同名计时。默认开启 Python 断言。先核对目录和表。

```bash
set -euo pipefail
umask 077
: "${A:?Export the route A assets directory}"
: "${BOARD:?Export one free physical board ID}"
export A BOARD PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
D=$(mktemp -d)
export D
F=$(realpath research/pv_quant/fusion910c)
run_stage() { bash "$F/reproduce.sh" "$@"; }
printf 'Run directory %s\n' "$D"
(cd "$F" && python3 -m unittest test_fusion)
run_stage anchors
run_stage replay
```

这一步重新生成 16K、24K、32K 的 B 对照，编译两种分数交接和 V 准备主核，验证两份 rank 输入的重复性、正常用例、回退压力和边界用例。查看 `$D/panel.json`。以 `checks` 中标明的同格式浮点 PV 为算法对照。旧版统计字段 `drift` 始终跟随该段历史对照，24K 和 32K 切换分数格式时同时包含分数误差。

## 整模性能

单板双 die、TP=2、并发 1、32K 输入、128 输出、`FULL_DECODE_ONLY`、`arg_cache` 和 `pipe8`。引擎接收整个 32K 请求，Attention 内部按 8192 个新查询切分。先后顺序平衡。避免在计时期间运行 CPU 对拍和 profiler。

```bash
run_stage bf before
run_stage timing wide widePre
run_stage writers widePre
run_stage timing both fused1
run_stage timing both fused2
run_stage timing wide widePost
run_stage bf after
python3 "$F/release.py" --output "$D" --board "$BOARD" --baselines before after \
  --runs widePre fused1 fused2 widePost --save "$D/release6.json"
```

`writers` 从刚刚通过的原始入口提取 C8 源码，核对摘要。单测 32K V 码的全部位置、舍入边界，另测 Decode 的负槽位和全部 128 个可能位置。随后独立加载调试引擎，逐层核对两个 rank 的 64 页 V 与第 65 页 KV，包括未写区。Decode 还保留原始 BF16 输入，由 CPU 计算第三份参考码。复跑计时不带双写。写页版本在校验通过前不用于正式对照。

可分别执行 `run_stage timing base baseline`、`run_stage timing narrow shortScore`、`run_stage timing values valueOnly` 观察增量效应。每次指定新的标签。打开 Decode 写入器会作用于该进程的所有计时臂。其增益需跨进程比较，不能用进程内四个臂互相相减。

## 正确性、下游和 profiling

```bash
run_stage profile both traced
run_stage witness both witness
run_stage native
run_stage score orig
run_stage score sync
run_stage score final
run_stage score wide
run_stage score fused
run_stage score retained
python3 "$F/quality_matrix.py" --output "$D" --board "$BOARD" \
  --labels orig sync final wide fused retained --save "$D/quality.json"
```

- `profile` 单独记录 Prefill 和 Decode，见 `$D/traced.json`。Decode 取第 9、57、105 个重放步的内核明细，整步时延另取未采样的步数。汇总的主核计数与各流水活跃时间不可相加。
- `witness` 保存一份真实请求，完整张量约 26 GiB。CPU PyTorch 对拍所有 288 个输出，只在服务器私有目录下进行。与同合同参考比较，逐份相对 L2 必须小于 1%。
- `native` 实际运行原生 W8A8。后面的 `score` 比较 216 份查找、387 份长文、512 份 SQuAD、512 份 HotpotQA。每套 1627 题，需要数小时。待选项由 [campaign.py](campaign.py) 和 [reproduce.sh](reproduce.sh) 定义。相同命令支持按已通过验证的分组续跑。
- 开发机可运行 `python -B -m unittest discover -s research/pv_quant/fusion910c`。这是纯 Python 结构校验，设备正确性以实机证据为准。

## 分开估计两个写入器的作用

`values` 只换 Prefill V 写页。`both` 另外换掉 Decode 图里的 KV 更新。`narrow_io` 也启用这两个写入器，保留 24K、32K 的窄分数。估计前后进程变化时建议先后用同一个 `values` 夹住两次 `both`，两侧各加载一次 BF16。

```bash
run_stage bf ioBefore
run_stage timing values valuesA
run_stage timing both bothB
run_stage timing both bothC
run_stage timing values valuesD
run_stage bf ioAfter
python3 "$F/release.py" --output "$D" --board "$BOARD" --baselines ioBefore ioAfter \
  --runs valuesA bothB bothC valuesD --save "$D/writer-processes.json"
run_stage profile values valueProfile
run_stage profile both dualProfile
run_stage writer_ab
```

`writer_ab` 在同一进程捕获两张 Down 图，唯一的计算差别为逐 token 写页。从第一张图开始交替测 24 对固定轨迹和 12 对自然生成。再换新进程，反转两图的捕获顺序。两个进程的结果写入 `writer-graphs.json`。这组试验单独看写入器的增益，正式整模型时延仍取只装载一个候选的试验。

## 额外的查找题和跨板复核

准备新题需要完整的 `$A/records1` 生成脚本及 BF16 检查点本地分词器目录。两组各 216 题，使用固定生成种子。前两块的 96 条校验样本不计分。预先执行上面的 `writers`。生成时会校验分词器、模板、原始样本的一致性以及新题的唯一性。

```bash
: "${FLOAT_MODEL:?Export the absolute BF16 checkpoint directory}"
run_stage make_extra
run_stage extra
```

要复核两板组合，使用两个独立工作目录。在第一张板按顺序运行 `anchors`、`replay`、`native` 及 `score orig`、`score sync`、`score final`、`score wide`。在第二张板运行 `anchors`、`replay`、`timing wide widePre`、`writers widePre`、`native`、`score fused`、`score retained`、`make_extra` 和 `extra`。以下命令从第二张板的目录读取本板原生 W8A8。用 `FIRST`、`FIRST_BOARD` 指向第一套数据。各板在自己的原生结果上计算差值，确认两个版本除写入器外的签名相同后，再为同一题的两次生成取均值。

```bash
: "${FIRST:?Export the first run directory}"
: "${FIRST_BOARD:?Export the first physical board ID}"
for label in fused retained; do
  python3 "$F/replication.py" --output "$FIRST" --primary-board "$FIRST_BOARD" \
    --other "$D" --other-board "$BOARD" --label "$label" \
    --new "$D/extra/2026122500" "$D/extra/2026123000" --save "$D/paired-$label.json"
done
python3 "$F/shadow_stats.py" --output "$D" --prefix fused --save "$D/shadow.json"
```

初期标定探索用了主集合中每类 16 道题。如工作目录中有 `qaPilot.path`，分析脚本也给出去掉这 64 题的结果。这里新增两批查找题，文末另有独立短答题。不要把相同输入在两张板的结果累加成更多的独立样本。

## 可选的 V 静态表对照

保持 K 和推理时的算子完全相同。只在开发文档上拟合 V，第二份文档只做诊断。两份均为原始 QKV 的 `paired` 目录，含 `c8-result.json`、`pv-r0`、`pv-r1`。精确身份见 [tables.py](tables.py) 的 `CAPTURE` 和 [score_handoff.py](score_handoff.py) 的 `EXTERNAL`。本次固定 CANN 镜像、CPU 线程数和表摘要。不同捕获不可直接复用本次结论。

建议在完成 `fused1`、`native` 和 `make_extra` 之后运行。已经完成的原生分组在命令和证据一致时可复用。用下列步骤将新表的独立计时与两表同进程的逐题结果对应起来。

```bash
: "${DEV_CAPTURE:?Export A development capture}"
: "${SECOND_CAPTURE:?Export a different capture for diagnosis}"
export DEV_CAPTURE SECOND_CAPTURE
run_stage score_precision
run_stage fit
run_stage bf pjbefore
run_stage timing projected pjtime
run_stage bf pjafter
python3 "$F/release.py" --board "$BOARD" --output "$D" --baselines pjbefore pjafter \
  --runs pjtime --save "$D/pjtiming.json"
run_stage witness projected pjwitness
run_stage score projected
run_stage extra projected
python3 "$F/projected_audit.py" --output "$D" --board "$BOARD" \
  --default "$(cat "$D/fused1.path")" --standalone "$(cat "$D/pjtime.path")" \
  --extra "$D/extra" --save "$D/projected.json"
```

`score projected` 和 `extra projected` 在同一进程中交替两表的顺序。每次切换只更新固定地址中的 V 尺度，并检查两个 rank 的摘要。此阶段的切换和验证成本只用于研究，不计入时延。在性能阶段只安装所选的表，不逐请求切换。

## 64 个不同输入的自然生成时延

该复核使用上述四个任务的全部输入摘要，不按答案筛选。每个任务按输入摘要升序取 16 条，四组交错运行，再用相反次序复测。私有工作目录只向计时进程传入 token 编号和输入摘要。BF16 和候选都用原始请求函数和相同的计时起止点。每次进程先用固定的预热请求检查图，正式请求全用自然生成，每个 rank 必须实测 127 次图重放。这里没有评分、逐层对拍或 profiler。先运行 `writers` 和 `native`。两条 `projected` 命令依赖 `fit`，未拟合时可同时略去它们和汇总中的 `--projected newF newR`。

```bash
run_stage documents bf refF forward
run_stage documents both vtF forward
run_stage documents projected newF forward
run_stage documents projected newR reverse
run_stage documents both vtR reverse
run_stage documents bf refR reverse
python3 "$F/workload_audit.py" --output "$D" --board "$BOARD" --native-root "$D" \
  --bf16 refF refR --fused vtF vtR --projected newF newR --save "$D/documents.json"
```

汇总先对同一输入的两次生成取平均，再按耗时总和的比值计算加速。另报达到 1.5× 的请求数。按任务分层、每个输入成对抽取 5000 次。该样本与下游题集相交，仅扩大时延对照的输入范围，不增加独立答题样本数。

## 两块板上复核完全相同的融合配置

两块板各用一个目录和自己的原生 W8A8 结果。在第一块板跑 `score fused`、`extra` 和 `timing both fused1`，在第二块板跑可选 V 静态表对照的全部步骤。这里专门取第二块板中装回 A 表的每次回答，逐一核对两个 rank 的表、二进制和写页配置与第一块板一致。先算每块板与本板原生 W8A8 的差，再按同题两次生成汇总。

```bash
python3 "$F/table_repeat.py" --root "$FIRST" --board "$FIRST_BOARD" --extra "$FIRST/extra" \
  --other "$D" --other-board "$BOARD" --other-extra "$D/extra" \
  --primary-timing "$(cat "$FIRST/fused1.path")" --other-timing "$(cat "$D/fused1.path")" \
  --save "$D/production-repeat.json"
```

## 可选的 Decode 主机端试验

这一项与正式 `arg_cache` 整模计时分开。先完成 `writers`。使用固定镜像编译 [fia_bind.cpp](fia_bind.cpp)，只支持该镜像、TP=2、单请求和固定 C8 缓存布局。运行时复用当前图上的逻辑页表地址以及 48 个更新句柄与事件，不改变序列长度。每个 worker 只有满足这些条件才能走 `typed`。普通候选的正式计时和答题仍然使用原入口。文末的 `bound` 是单列的主机优化组合。

```bash
run_stage build_host
run_stage host_pair compareHost forward
```

复跑时也可将方向改为 `reverse`。同一进程先检查两臂自由生成的完整输出 token 摘要、两个 rank 的图重放和回退计数。单独采样每步主机参数更新。随后交错执行 16 对固定轨迹，最后对 64 份不同的 32K 输入逐题交替两条路径。每类题各有 8 份先执行 `typed`。在输出的 `compareHost.json` 中查看 `natural.equal_outputs` 和 `natural.saved`。主机提交与设备执行存在重叠，单步更新减少的时间不能直接乘 127 当作整请求收益。

如果两臂自然生成校验不一致，保留失败记录，不能把失败的一轮计入加速比。另用 `run_stage host_stability repeatHost forward` 做诊断。每条输入对两种方式各运行两次，交替两次运行所占的四个位置。报告每种方式内部的分歧率、跨方式的分歧率以及两种方式各自稳定但生成不同的输入数。该诊断不提供发布版性能结论。

## 检查重复生成的分歧

先完成 `writers`。这组操作完全在新的私有目录中执行。冻结 C8、原生 W8A8、两条研究分支的源码和二进制保持不变。代码只选择 Prefill 的 32K Down，Decode 保持原图。这项实验独立于上面的 PV 主结果。

```bash
run_stage route_localize
run_stage route_build
run_stage route_probe
```

- `route_localize` 使用四组任务中第一份按摘要选出的查找题，各跑三次原始 C8 加 A 表和融合版，顺序为融合、原始、原始、融合、融合、原始。记录两 rank 上第 0、1、2、47 层的输入和输出指纹。在第 0、2 层拿原始缓冲原地重放两次，只把第一次的输出送给模型。含同步、回读和 CPU 检查，不能用于计时。
- `route_build` 只在容器内编译。复用原来的 Cube 分块、调度、Fixpipe 和编译器 IR，替换 Vector 写回最后一步。脚本检查原始文件、二进制和重新编译结果。需要原冻结目录下的 `profile-32k-prefill-down-fp16-handoff-build-v1`。
- `route_probe` 在同一请求的 0、2、20、47 层分别比较 4 种归并。每个 rank 和层遍历全部 24 种运行次序。计时从清零与准备路由元数据开始，覆盖 Down 主核、归并和输出 BF16。重放只用相同的当前层输入，候选输出不回灌模型。汇总时先按每层、每 rank 求中位数，再对 8 组取中位数。

再运行 `run_stage route_range`。这一步读回两 rank 全 48 层每个 token 的全部 8 个专家贡献极值。聚合结果为 `$D/route_range.json`。上面的 `route_probe` 只量四个代表层，`route_range` 则查大值并验证界限。两者都不需要把实机激活复制出服务器。

```bash
# 可选研究，另开进程并保留正式 Attention 配置。
run_stage route_parts
run_stage route_fast_probe
run_stage route_check reduce_fast
run_stage bf ordBefore
run_stage timing reduce_fast ordTrial
run_stage bf ordAfter
python3 "$F/release.py" --board "$BOARD" --output "$D" --baselines ordBefore ordAfter \
  --runs ordTrial --save "$D/ordered-timing.json"
run_stage documents reduce_fast ordF forward
run_stage documents reduce_fast ordR reverse
python3 "$F/workload_audit.py" --output "$D" --board "$BOARD" --native-root "$D" \
  --bf16 refF refR --fused vtF vtR --ordered ordF ordR --save "$D/ordered-documents.json"
```

先运行 `route_parts`，在同一份路由数据上验证并比较每个阶段的实现。只有所有值逐码相等的实现才能参与选择。探索时可以按各阶段中位时延选配置。正式复跑默认传 `--route-pinned`，逐项确认 `max`、`bank16` 和 `restore_4` 在本板通过对拍，再由 `route_fast_probe` 在真实模型中测试完整归并。任一项未通过就停止。这样换卡时测量噪声不会悄悄切换内核。

`reduce_scaled` 使用原始逐 token 方案。`reduce_tree` 和 `reduce_pair` 也可用相同命令，标签需随之更改。每项实验在本地配置中保留原始 Down 二进制及替代二进制的摘要。控制臂、影子臂仍断言原来的摘要，候选臂的每个 rank 必须看到 48 次替代归并。独立的 `route_check` 对四组任务各选一份输入，逐层检查重放以及按 127 个 token 的间隔轮换抽查 PyTorch 对拍。验证进程包含额外的清零、归并和 CPU 拷贝，不能计入性能。

## 独立的 692 道短答题

在运行 `writers` 后，用同一块板复核原生 W8A8 和已锁定配置 `92dcef4273f5891e`。这批题只用于报告，不能据此选择层号、表和实现。运行目录需要新的子目录 `reserved692`。

```bash
: "${FLOAT_MODEL:?Use the local BF16 directory containing tokenizer.json}"
export FLOAT_MODEL
run_stage reserve
run_stage reserved
```

[选题脚本](build_unseen.py)沿用 A 的 `fresh1/src` 生成器、本地 `qa_public` 语料、原始 32K 拼接及解析方式。先核对 `qa32` 和 `fresh1` 共 2,048 个已用输入。去掉重复题目后，选择剩余全部 180 道 SQuAD 和原顺序的后续 512 道 HotpotQA。检查题目 ID、归一化文本、整段 token 摘要与原两批的重复情况。SQuAD 目标段不同，仍可能共用文章或干扰材料。输出 `$D/reserved692/heldout.json`，包括原生与候选逐题配对的差值及按文章重抽样的敏感性检查。

## 独立排查第 47 层 SwiGLU

```bash
# 在完整仓库内可直接定位源文件。若只复制研究目录，需另设 GATE_SOURCE。
run_stage gate_build
run_stage gate_probe
```

`GATE_SOURCE` 指向 [C8 冻结源码](../../../backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/kernels/swiglu_band.cce)。只在私有目录生成三个算术变体，构建后核对二进制。沿用原 C8 的所有入口检查。在 Orbit 和融合版各进行 6 次完整固定轨迹的过程中，保留第 47 层原版实际输入，回放同一组路由和 8 个专家分组。对照原倒数、直接除法、倒数一次牛顿修正、另加峰值倒数修正。每个 rank 都必须先逐位重现原版量化码与尺度。对拍按全部行、小样本当前舍入顺序、小样本旧舍入顺序分别报告，输出 `$D/gate_test.json`。变体只在影子调用中运行，不传给 Down，也不用这次进程计算整模加速比。

## 页内指令分段测量

在 `anchors` 和 `replay` 后运行 `run_stage vector_clocks`。脚本用同板两份真实输入比较 Orbit、直接舍入的 INT8 分数版和 FP16 分数版。每份插桩对象都要与对应的未插桩对象核对完整输出和回退位。采样刻意串行化部分 Vector 操作，只能用来解释哪些段发生了变化。`vector_clocks.json` 保存低位计数器差和扣除连续两次计数开销后的估算。计数值不是微秒。完整时延与加速比始终取正常的回放。

## 可选的严格算术与跨次一致性

`both` 复跑原融合结果。使用下方两种配置前，先按本页运行 `writers`、`gate_build` 和 `native`。核实程序会读取[第 47 层同输入对照](evidence/gate7.json)，验证探针源码、厂商构建对象和 24 份结果。也可以把 `GATE_PROOF` 设为自己用 `gate_probe` 生成的完整报告。若冻结入口在预检中报错，应保存本次退出证据，不能跳过检查或将只通过的轮次当作全部。

- `precise` 只在预填充的 8 组 Cube 与 Vector 流水内把门控的近似倒数乘法改为直接除法，保留上一版的定标、量化写回、Down 和全部 Decode。四个测速臂都使用这个选择。
- `ordered` 在 `precise` 上仅对融合臂的 Prefill Down 启用逐 token 整数归并。仍允许并发发射，整数加法的结果与归并次序无关。需先完成上一节链路中的 `route_fast_probe`。运行 `route_check` 时单独调用诊断入口，候选与参考不参与计时。

```bash
run_stage timing precise divTrial
run_stage witness precise divWitness
run_stage profile precise divProfile
run_stage score precise
# 需已有主留出实验的 heldout.json。复用同一批题及同一次原生 W8A8。
run_stage reserved_precise

# 下列步骤仅用于加入逐 token 归并的配置
run_stage route_check ordered
run_stage timing ordered jointTrial
run_stage score ordered
python3 "$F/quality_matrix.py" --output "$D" --board "$BOARD" \
  --labels projected precise ordered --save "$D/quality-choices.json"
```

上面的完整质量矩阵还要求先运行 `run_stage score projected`，只需比较最后两臂时可省略参数 `projected`。补充两组查找题可以使用 `run_stage extra precise` 和 `run_stage extra ordered`。在同一运行目录中复用之前的原生任务，程序会核对调用参数和已完成状态。

若要比较同样一批 64 条长文，保留 BF16 的 `refF` 和 `refR`。以 `precise` 代替示例里的 `both`，以 `ordered` 代替 `reduce_fast`。每个进程须用新的结果名。给 `workload_audit.py` 传 `--fused` 和 `--ordered` 的两对记录时，除了 Down 归并设置外各参数须完全一致。首个成功的计时报告也要核验标识，原配置为 `92dcef4273f5891e`，只改门控为 `75dbd54c5c549787`。留出实验的两个配置分开存放，第二个的汇总为 `reserved692/heldout-precise.json`。

## 测量跨核通知和分母归约

```bash
run_stage cut_vector
run_stage cut_joint
run_stage notify_p
```

前两项在同一 FP16 分数、INT8 PV 的尾块回放上做删减诊断。它们保留页数、工作区与通知次数，但有意跳过某些运算或读写。生成的报告用 `diagnostic_only` 标识，严禁接入整模或报告为候选性能。对照压力输入的真实输出请用独立的 `replay`。

`notify_p` 中对照两种通知时机。两对实现均在发出 P 之前确保上轮 PV 的结果已经读入片上缓冲。每对保留相同的 Vector 和 Cube CCE 源码，只改变 MLIR 中发出三槽通知和执行尾部计算的先后顺序。`postmerge/premerge` 改动上一页归并的相对位置。`postsum/presum` 还把归约移到通知之后。逐份核对输入、正常输出、压力输出、边界输出、回退位和 MLIR，结果保存在 `notify_p.json`。

补充执行 `run_stage skew` 可改变同一工作区相邻槽的间隔，同时保留无改动和零间隔的对照。只对已完成的设备回放计算时间差。核对输出和拒绝位，不能用不同板卡的时长相减。

## 对照 QK 与 PV 共用 Fixpipe 缩放值

完成 `anchors` 后运行 `run_stage shared_fix`。它使用同一个 32K 尾块上的两个 rank 输入，每个输入在同一 die 上独立重放 80 轮。与正式融合配置相同，使用上限 68。在原先 /64 的 QK 分数和 /512 的 PV 部分和基础上，让两者都用 /512，并把 Vector 的 QK 行系数扩大 8 倍。比较三种写回方式，再分别把 P 通知提前到上一页部分和归并之前。

- `fix-ir.json` 给出 Cube 与 Vector 目标文件、MLIR 调度和编译期 `SET.QUANT.PRE` 调用。这里的调用数是生成函数中的静态计数。
- `shared_fix.json` 同时检查正常、压力、原保护边界及新保护边界四组设备输出和回退掩码。按实际硬件行为定是否等价。若系数进入 FP16 次正规区或溢出，不能从乘 8 再除 8 推出普遍相同。
- 这组开关仅供单算子研究。完整模型的 `bound` 始终使用原先的 /64 和 /512。

## 长文中归一化范围与回退

下列配置依赖 `precise` 的全套预检。保留原有下界和拒绝机制，在实数域仅改变分母上限。先使用 `range_panels` 编译 16K、24K、32K 的原候选与扩展版，依次核对正常、压力、原边界与新边界的输出码和标志。每段只允许一个校验过的实现，三个长度共用同一二进制。对给定的长文，`range_capture` 保存两个 rank 上的候选与冻结对照，`range_cpu` 独立计算第 2 层的 6,144 个块。下列 CPU 工作与所有正式测速错开。

```bash
run_stage range_panels
run_stage range_capture precise hardOld
run_stage range_capture range hardNew
run_stage range_cpu hardOld
run_stage range_cpu hardNew
python3 "$F/recovered.py" "$(dirname "$(cat "$D/hardNew.path")")" --save "$D/recovered.json"
```

`recovered.py` 限定在浮点 PV 影子路径拒绝而新路径接纳的块，分别对比 PyTorch 同合同、同一输入的浮点 PV 影子输出和未舍入点积。对应的整层对拍仍需运行 `reference.py`。不要把两个进程不同输入之差当成局部误差。

```bash
run_stage range_pair range pairF forward
run_stage range_pair range pairR reverse
python3 "$F/mass_compare.py" --dir "$D" --native "$D" --board "$BOARD" \
    --bf16 refF refR --ctl divTrial --cases pairF pairR --save "$D/mass-pair.json"
```

`range_pair` 在同一个进程中对每条长文轮流使用两个对象。独立加载两次，第二次反转题序和每道题的先后顺序。要加入逐 token 归并，先做 `ordered` 的验证，再把参数改为 `range_ordered`，并给 `mass_compare.py` 传 `--ordered --ctl jointTrial`。64 条多输入比较也需要先复跑上面列出的原生输入和两个 BF16 对照。

## 排查主机干扰

`run_stage host_grid python gridA` 在当前进程里按多种允许的主机 CPU 集合复跑固定请求，`run_stage host_grid typed gridB` 另需先生成 FIA 绑定。仅用于诊断，不能用改变亲和性后的计时替代默认时延。只对本研究的临时进程做改变。CPU 参考、轨迹采集和测速互相错开。

使用 `run_stage host_ordered bindF forward` 和 `run_stage host_ordered bindR reverse` 可把主机对照限定到通过实机核验的 `ordered`。每次先核对两种入口的自然输出，再测 16 对固定轨迹和 64 对自然输入。只允许在当前镜像、双方同参数更新次数和相同 Decode 图上做这个附加实验。保留 `arg_cache` 作为正式基线。

## 扩大自然生成计时范围

在 64 条主测速输入之外，锁定同样四类题每类各 64 条，使用按输入 token 摘要升序的第 17–80 个样本。首轮 64 条和高回退诊断长文均不在该集合中。这 256 条用于速度复核，仍来自同一个开发语料库，不再计为新答题样本。两个集合的正式整模复跑都要在 CPU 对拍结束后进行。

```bash
run_stage followup_bf beforeLarge forward
run_stage followup_pair range rangeLargeF forward
run_stage followup_pair range rangeLargeR reverse
run_stage followup_bf afterLarge reverse
python3 "$F/mass_compare.py" --dir "$D" --native "$D" --board "$BOARD" \
    --bf16 beforeLarge afterLarge --ctl divTrial --cases rangeLargeF rangeLargeR \
    --large --save "$D/large.json"
```

用 `--large` 核对输入集合和摘要。每条题先平均正反两次原始耗时，再计算基线总时长除以候选总时长。报告中另有逐题加速比中位数、达到 1.5 倍的请求数和各任务分组。配对重采样按问题分组，反序测量不算新题。


## 验证完整的确定性组合

若只需复跑最终候选，可在空的运行目录中执行下列阶段。除了本节需要的 `swiglu_band.cce`，使用与上文相同的两个源码目录和 A 资产。如果只复制两份目录，设置 `GATE_SOURCE` 为本分支 [swiglu_band.cce](../../../backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/kernels/swiglu_band.cce) 的绝对路径。脚本核对原件与构建产物，沿用相同的 `A`、`BOARD`、`D` 和 `run_stage`。已成功的准备步骤不需要重做。

```bash
run_stage anchors
run_stage replay
run_stage gate_build
run_stage prepare_sources
run_stage writers_checked
run_stage route_build
run_stage route_parts
run_stage route_fast_checked
run_stage route_check ordered
run_stage range_panels
run_stage build_host
run_stage host_range bindWideF forward
run_stage host_range bindWideR reverse
```

这里 `prepare_sources` 只构建私有目录和运行所需文件。随后 `writers_checked` 和 `route_fast_checked` 都使用最终的直接除法门控，仍要实机核对每层写页和归并。早期研究的 `writers`、`route_fast_probe` 输入使用封存的倒数乘法。第 47 层曾在一个对照上触发旧舍入顺序的 1% 检查，见[停止记录](evidence/stopped6.json)。遇到检查失败应保留日志并单独查明原因，不能把该次运行当成计时样本。两种准备流程请分别使用空目录。

可选的 `run_stage prepare_bound` 会先在私有目录分别组装答题、计时、采集、256 条自然请求和候选轨迹五种入口。每种入口都要输出 `CHECKED`。此步骤只核对静态配置、实机对照凭据和启动代码，不提交设备计算，也不能代替实际推理。

两次 `host_range` 在相同的 PV、SwiGLU、Down 和图配置下比较 `arg_cache` 与 C++ 批量提交。每次都需要 16 对固定轨迹和 64 对自然生成的输出完全一致。两次的自然输出也要按输入逐条一致。每个 rank 的实测记录会核对 127 次图重放与对应提交次数。通过这些检查，才允许选择 `bound`。原始 BF16 和普通候选保留自己的基线调用。

`bound` 的配置标识为 `30694b4e905a6b10`。它同时包含图参数提交库、Down 归并代码与所选的三段实现、Attention 内核、静态表、门控方式和两个写入器。单板试跑记录的摘要仍保存在每份原始结果中，跨板比较配置时只剔除该试跑文件的摘要。若代码、二进制或选择的实现变化，复跑不能沿用此标识。

```bash
run_stage bf warmBF
run_stage timing range_ordered plainFirst
run_stage timing bound bridgeFirst
run_stage timing bound bridgeLast
run_stage timing range_ordered plainLast
run_stage bf coldBF
python3 "$F/release.py" --output "$D" --board "$BOARD" --baselines warmBF coldBF \
  --runs plainFirst bridgeFirst bridgeLast plainLast --save "$D/bridge.json"
python3 "$F/gate_evidence.py" --division-controls \
  "$(cat "$D/plainFirst.path")" "$(cat "$D/bridgeFirst.path")" \
  "$(cat "$D/bridgeLast.path")" "$(cat "$D/plainLast.path")" --save "$D/bridge-checks.json"
run_stage native
run_stage score bound
python3 "$F/quality_matrix.py" --output "$D" --board "$BOARD" \
  --labels bound --save "$D/bridge-quality.json"
```

需要扩展测试时，在 `make_extra` 后用 `run_stage extra bound`。同一套 256 条输入需先完成本机 `native`。以下代码包含两次 `followup_bf`。若之前在本运行目录已生成并检查过 `beforeLarge` 和 `afterLarge`，跳过这两行，避免重复使用同一个标签。计时期间请停用本实验的 CPU 参考对拍。

```bash
run_stage followup_bf beforeLarge forward
run_stage followup_bound bridgeF forward
run_stage followup_bound bridgeR reverse
run_stage followup_bf afterLarge reverse
python3 "$F/workload_audit.py" --output "$D" --board "$BOARD" --native-root "$D" \
  --bf16 beforeLarge afterLarge --bound bridgeF bridgeR --large --save "$D/bridge-large.json"
```


若还完成了 `run_stage score bound`，请核对正序、反序和答题三次独立运行中的完整输出。以下脚本按输入摘要匹配，只输出汇总。这里的 256 条属于开发题中的计时子集，不能另算为 256 条新题。

```bash
python3 "$F/timed_quality.py" --timing "$D/bridge-large.json" --output "$D" \
  --questions "$D" --save "$D/graded-times.json"
```

只有 `same_both` 为 256 时，该子集的实机答题率才能直接对应两次计时中的全部自然输出。查看 `answers` 可按任务和运行顺序定位不一致数。

### 采集完整组合的设备时间

```bash
run_stage profile bound boundTrace
```

检查 `$D/boundTrace.json`。两份 rank 记录都要命中 144 次自研 Prefill Attention 和 48 个 Down 层。两份图计数均须为 127 次图重放及 127 次批量参数更新。Prefill 收集整个前向，Decode 只取第 9、57、105 步。分析使用设备时间线，各流水可能重叠。整模延迟取自关闭采集的独立进程。

### 检查真实候选向后传递的输出

完成 `bound` 的同板答题和整模测速之后，执行以下两步。每次捕获一条已知存在高回退的 32K 长文。需要数十 GiB 的临时目录，先确保该板及 CPU 空闲。运行时沿用候选自身的输出推进下一层。前面的 `witness` 用冻结浮点 PV 的上游状态逐层对比，两种输入序列不同。

```bash
run_stage capture_served served
run_stage verify_served served
```

检查 `served-check.json`。捕获和正常推理需相同输入、完成相同的双 rank 候选调用，并且 128 个输出 token 完全一致。这条输入用于回退诊断，不能重复计为独立问题。CPU 读取真实 Q 码、KV 码、尺度和实际回退位置，逐份核验 288 个完整 Attention 输出。另保留同一分数格式和同一回退位置，计算与 PyTorch 浮点 PV 的偏差。计时期间不要运行该对拍。

### 最终配置的两批问答

先设置 `FLOAT_MODEL`，在本运行目录内执行一次 `run_stage reserve`。先前的 692 题既可重用本板的原生记录，也能在另一板从头生成配对。以下步骤要求 `bound` 的主机对照已通过。

```bash
run_stage reserve_followup
run_stage confirm_fresh
run_stage confirm_repeat
```

- `confirm/fresh1024.json` 对应预先固定的完整候选与同板原生 W8A8。延续原始采样顺序，跳过已使用的 2,740 道短答题，在余下 HotpotQA 中取 1,024 个不同问题。原生驱动每次最多接收 512 道，分两组后按输入摘要合并。生成器会核对题目、规范化文本和输入，验收脚本校验两份已登记的清单。该组只有一个题型。
- `repeat692.json` 复核已使用过的 692 道题。单独记录，不能当作 692 条新样本重复计数。两项复核不用于调参。


### 按层检查长文偏差

只使用先行 64 题确定层号。在装载 A 表、两套写入器和 4 层 Orbit 的版本上，每层统计相对同分数格式浮点 PV 的偏差达到 1% 的张量数。取至少 3 次的层，得到 22、24、25、26、27、28、30、37、39 共 9 层。`tail9` 把它们连同原 4 层交给 Orbit，保持 8 个浮点层和两端受保护页。对照 `plain4` 与 `precise` 相同，二者均使用直接除法、原始 Down、上限 52 和 `arg_cache`。该消融单独运行，完整 `bound` 仍用 4 层 Orbit。

```bash
run_stage pilot
run_stage long_shadow plain4
run_stage long_shadow tail9
python3 "$F/quality_matrix.py" --output "$D" --board "$BOARD" \
  --labels plain4 tail9 --sets long --save "$D/long-paired.json"
run_stage bf riskBF1
run_stage timing plain4 riskA
run_stage timing tail9 riskB
run_stage timing tail9 riskC
run_stage timing plain4 riskD
run_stage bf riskBF2
python3 "$F/release.py" --output "$D" --board "$BOARD" --baselines riskBF1 riskBF2 \
  --runs riskA riskB riskC riskD --save "$D/risk-time.json"
```

先完成 `native` 和 `precise` 的准备。已有 `qaPilot.path` 时省略第一步。每个影子任务固定源文档，分开记录浮点 PV 下游状态上的局部差异和候选向下传递得到的答题结果。两次进程的上游张量可能受原归并顺序影响。

### 在完整融合版上单独启用 9 层保护

从已经完成 `prepare_bound` 和 `native` 的目录开始。四层策略用 `bound`，十三层策略用 `bound9`。第二种策略另需两次同图交叉对照，禁止拿第一种策略的主机对照替代。若已经完成 `score bound`，复用该目录的原始结果，跳过相应命令。计时、答题、采集及 CPU 数值核验分开运行。

```bash
run_stage host_range9 bindLong9F forward
run_stage host_range9 bindLong9R reverse
run_stage prepare_bound9
run_stage score bound
run_stage bf compareStart
run_stage timing bound compareA
run_stage timing bound9 compareB
run_stage timing bound9 compareC
run_stage timing bound compareD
run_stage bf compareEnd
python3 "$F/release.py" --output "$D" --board "$BOARD" \
  --baselines compareStart compareEnd --runs compareA compareB compareC compareD \
  --native n-records n-long n-squad n-hotpot --save "$D/policyPair.json"
python3 "$F/gate_evidence.py" --division-controls \
  "$(cat "$D/compareA.path")" "$(cat "$D/compareB.path")" \
  "$(cat "$D/compareC.path")" "$(cat "$D/compareD.path")" --save "$D/policyPairChecks.json"

run_stage followup_bf multiStart forward
run_stage followup_bound multiA forward
run_stage followup_bound9 multiB forward
run_stage followup_bound9 multiC reverse
run_stage followup_bound multiD reverse
run_stage followup_bf multiEnd reverse
run_stage score bound9
python3 "$F/quality_matrix.py" --output "$D" --board "$BOARD" \
  --labels bound bound9 --save "$D/policyGrades.json"
for key in bound bound9; do
    names=(multiA multiD)
    if [[ $key == bound9 ]]; then names=(multiB multiC); fi
    python3 "$F/workload_audit.py" --output "$D" --board "$BOARD" --native-root "$D" \
      --bf16 multiStart multiEnd --bound "${names[@]}" --large --save "$D/multi-$key.json"
    python3 "$F/timed_quality.py" --timing "$D/multi-$key.json" --output "$D" \
      --questions "$D" --label "$key" --save "$D/check-$key.json"
done
```

`workload_audit.py` 的 `--bound` 指经过图参数核对的完整融合候选。实际层组由结果中的 `config.orbit` 标识。第二步由 `--label` 约束该策略的配置摘要，逐题核对自然输出与计时期间生成的完整 token 序列。反转输入顺序不会新增题数。

用以下命令对同一文档在两种策略下的生成轨迹分别作同合同数值验证。若已经使用前文的 `served` 捕获，沿用已有结果即可。两种策略都分别与各自未采集的正常推理核对，不能相互替用。

```bash
run_stage capture_served served4 bound
run_stage capture_served served9 bound9
run_stage verify_served served4 bound
run_stage verify_served served9 bound9
```

### 单独诊断 Down 的峰值收集和恢复

在 `route_parts` 成功后运行 `run_stage stream_probe`。该步骤另编译 [route_stream.cce](route_stream.cce)，保留原 `route_fast.o` 作对照。结果在 `$D/stream.json`。测试用合成路由和完整尺寸的 INT32 数据，交换输入后重放同一张图，核对所有码位及符号位。该命令不修改模型派发。性能按未采集的 120 轮配对，硬件计数来自额外执行。

### 用同一份问答对照核验可选策略

`confirm_fresh`、`confirm_repeat`、`prepare_bound9` 成功后，可追加以下两项。它们只执行第二个候选。脚本读取原有的原生 W8A8 和 4 层 Orbit 输出，核对输入清单、原始文件摘要、两个策略的配置和逐题身份。只将三方结果写到新文件，不能作为另一次独立留出。

```bash
run_stage confirm_fresh9
run_stage confirm_repeat9
```

结果分别是 `$D/confirm/fresh1024-paired.json` 和 `$D/repeat692-paired.json`。两套分层在查看这两批成绩前已经确定。不可根据某几道题的答案做运行时派发。

### 比较同一候选在两块物理板的完整输出

这里仍为两次独立的单板试验。先在两板各自的空运行目录中完成同板原生对照和 `score bound`。第一板另完成 `score ordered`。下列命令在第一板运行，预先导出 `SECOND` 和 `SECOND_BOARD`，分别为第二板同一主机上的运行目录和板号。若两批补充问题已生成，跳过 `make_extra`。

```bash
run_stage make_extra
run_stage extra ordered
run_stage extra bound
python3 "$F/policy_repeat.py" --primary "$D" --extra "$D/extra" --board "$BOARD" \
  --replica "$SECOND" --other-board "$SECOND_BOARD" --save "$D/cross-board.json"
```

`same_policy` 检查同一题在两板的 128 个 token 是否完全相同。`change_policy` 比较第一板的上限 52 与 68，同时涉及主机调用的切换，需结合 `host_range` 看。`additional_records` 只含独立种子的 432 道查找题。问答流程会提早返回，核验时使用 `retrieval_completed` 和完整分片数。常规计时的 `completed` 在该模式下为假。

如运行 256 条的 `followup_pair`，两个上限在正序和反序各执行一遍，每个进程需要生成 512 条结果。脚本仅对这种双候选大批测试将私有启动脚本的时间上限从 1,000 秒延至 2,400 秒。单候选和正式计时不变。出错时保留原始日志，使用新标签完整复跑，不拼接中断前后的样本。

### 额外核对两个锁定方案的查找题

在同一板已跑完 `score bound` 和 `score bound9` 的目录中，先按上文生成两组额外查找题。若已经有额外问题的原生或 4 层版本，不要更改命令行，复用原始结果。每组输入只算一次。

```bash
run_stage extra bound
run_stage extra bound9
python3 "$F/lookup_choices.py" --primary "$D" --extra "$D/extra" --board "$BOARD" \
  --save "$D/lookup-choices.json"
```

汇总包含开发集 216 道原题和另外 432 道复测题。逐批检查两候选及原生的输入一致、三批互斥、图重放与完整回答数量。按每题全部 8 项正确和按单项正确两种口径分别统计。比较整题时以题为重采样单位。
