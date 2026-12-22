# 昇腾 910C 分页 PV 融合研究

研究分支 `research/910c-pv-fusion` 从 [路线 B 的受保护页分支](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/66a7823d90e932a216d70cb328ab92cfac96b6ea/research/pv_quant/protected910c) 开出。引入[路线 A 的开发集标定与下游对照](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/b78ae80169bc771fff3eac7307504eb3a3d7ed34/research/pv_quant/pv8_910c)。改动全部放在此目录，保留原分支和冻结交接入口。

请先读[结果与取舍](RESULTS.md)和[数据流与验证边界](METHOD.md)。对应模型为 Qwen3-30B-A3B-Instruct-2507。整模加速比取同板原始 BF16 耗时除以候选耗时。下游质量与原生 W8A8 比较。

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
export D=$(mktemp -d)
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

初期标定探索用了主集合中每类 16 道题。如工作目录中有 `qaPilot.path`，分析脚本也给出去掉这 64 题的结果。与主集合严格分离的新增复核只有两批查找题。不要把相同输入在两张板的结果累加成更多的独立样本。

## 可选的 V 静态表对照

保持 K 和推理时的算子完全相同。只在开发文档上拟合 V，第二份文档只做诊断。两份均为原始 QKV 的 `paired` 目录，含 `c8-result.json`、`pv-r0`、`pv-r1`。精确身份见 [tables.py](tables.py) 的 `CAPTURE` 和 [score_handoff.py](score_handoff.py) 的 `EXTERNAL`。本次固定 CANN 镜像、CPU 线程数和表摘要。不同捕获不可直接复用本次结论。

建议在完成 `fused1`、`native` 和 `make_extra` 之后运行。已经完成的原生分组在命令和证据一致时可复用。用下列步骤将新表的独立计时与两表同进程的逐题结果对应起来。

```bash
: "${DEV_CAPTURE:?Export A development capture}"
: "${SECOND_CAPTURE:?Export a different capture for diagnosis}"
export DEV_CAPTURE SECOND_CAPTURE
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

这一项与正式 `arg_cache` 整模计时分开。先完成 `writers`。使用固定镜像编译 [fia_bind.cpp](fia_bind.cpp)，只支持该镜像、TP=2、单请求和固定 C8 缓存布局。运行时复用当前图上的逻辑页表地址以及 48 个更新句柄与事件，不改变序列长度。每个 worker 只有满足这些条件才能走 `typed`。正式计时和答题仍然使用原入口。

```bash
run_stage build_host
run_stage host_pair compareHost forward
```

复跑时也可将方向改为 `reverse`。同一进程先检查两臂自由生成的完整输出 token 摘要、两个 rank 的图重放和回退计数。单独采样每步主机参数更新。随后交错执行 16 对固定轨迹，最后对 64 份不同的 32K 输入逐题交替两条路径。每类题各有 8 份先执行 `typed`。在输出的 `compareHost.json` 中查看 `natural.equal_outputs` 和 `natural.saved`。主机提交与设备执行存在重叠，单步更新减少的时间不能直接乘 127 当作整请求收益。

如果两臂自然生成校验不一致，保留失败记录，不能把失败的一轮计入加速比。另用 `run_stage host_stability repeatHost forward` 做诊断。每条输入对两种方式各运行两次，交替两次运行所占的四个位置。报告每种方式内部的分歧率、跨方式的分歧率以及两种方式各自稳定但生成不同的输入数。该诊断不提供发布版性能结论。
