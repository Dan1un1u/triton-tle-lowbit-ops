# 在自然生成的真实调用中核对 1017 与 1099

## 为什么还测一遍

冻结输入回放适合单变量实验。若前一层已切换 PV，后一层看到的 Q、K、V 也可能变化。[交接手册](HANDOFF.md)第 3 节的 `recapture live` 已覆盖三个请求、每个请求的 48 层和 4 个分块。这里把检查扩大至 384 条阶段请求中预先指定的敏感层，另核对在真实调用里扩大保护或发生紧急重算的所有额外输出。两种检查互补。

## 1017 的覆盖和参考

- 固定第 0、45 层的四个分块和第 21 层首块。选择依据分别是历史 V 动态范围、实现舍入偏差和第一块的异常裁剪。每条请求固定 9 次，合计 3,456 次。额外命中与固定位置取并集。
- 在原生产调用前保留 Q 与写页前的 K、V，根据 8K、16K、24K 或 32K 的实际总长拼接可见历史。在主核和必要的回退完成后取真实输出。独立的 PyTorch 参考重新进行动态量化、V 标定、P127、中心补偿、归一化和 BF16 输出，不从候选中间码推导期望结果。
- 每个选中输出的 33,554,432 个元素全部计算。保护起点与 PyTorch 逐头对照。若发生紧急重算，用原始动态页、逐 64 键的稳定在线 Softmax 和 FP16 PV 参考替换受影响的行。`same_l2` 核对实际合同。未做紧急修复的反事实 P127 结果用于计算 `pv_only_l2` 和 `algorithm_l2`。另用 `actual_l2` 比较最终 BF16 结果和物理量化后的浮点公式。
- 这组实验插入张量复制、同步与逐请求 PyTorch 计算，全部排除在性能测试外。禁止将其与 384 题测速合并扩大样本量。探针在设备上只保留当前请求所需的输入输出，仓库只收录摘要、计数和距离。

## 复跑

沿用交接手册的 `p`、`gpu`、`cases`。这一节将 `pin` 和 `out` 指向 1017 的固定工作树和对应结果目录。要求 `replay` 成功，且编译产物为固定 1017 版。从工具工作树执行。每个分片均为独立的单卡进程，先以三道不同类型的题检查环境。正式复跑每个分片 64 题，不传 `--limit`。每次启动前按手册检查显存与占用。

~~~bash
check_bw1000_live() {
    label=$1
    shift
    python3 -B "$p/runner.py" --gpu "$gpu" --probe-source "$pin" \
        --verified "$out/replay" --inputs "$cases" --out "$out/$label" \
        sensitive "$@"
}
check_bw1000_live pilot --shards 0 --limit 3
python3 -B "$p/sensitive_check.py" "$out/pilot-distances.json" \
    --partial --from-raw "$out/pilot/sensitive.json"
for i in 0 1 2 3 4 5; do
    check_bw1000_live "check-$i" --shards "$i"
done
python3 -B "$p/sensitive_check.py" "$out/stage-distances.json" \
    --from-raw "$out"/check-{0..5}/sensitive.json
~~~

[探针](sensitive.py)只切入诊断流程。派发、库、数值参考、模型配置均从干净的固定工作树加载。[检查器](sensitive_check.py)逐题核对输入哈希、无强制 token、192 次接管、127 次 Decode 图重放、扩窗和重算次数、每份对拍的覆盖。输出哈希和保护事件再与原始无探针面板独立比较，报告匹配数量。只靠输出哈希相同不足以推断中间张量误差为零。

## 1099 与 1017 同输入逐位核对

1099 改了 V 的 LDS 排列和矩阵加载调度。为了能判别只在早期层出现的差异，用 `dual` 在一次 1099 自然生成中同时加载经过单算子验证的 1017 库。在每次真实调用中让两份代码从相同的 Q 码、物理页和页表独立完成 V 定标、重排、主核与必要的救援。两者独占输出和定标缓冲区。逐位比较每份 BF16 输出、1,032 个 FP32 元数据和 16,384 个标记槽，包括填充的零槽。逐请求核对各分块的 48 次调用和 127 次 Decode 图重放。发生非有限值、漏测或位差时停止。只有 1099 的结果进入下一层。

这项检查不计时，不替代独立 PyTorch 对拍。它只检验两套实现对同一批输入的逐位一致性，无法发现共享的公式错误。

复跑需两个不同的固定源码工作树和同一块卡上完成的两份 `replay`。以下变量中 `pin99`、`out99` 对应 b80h，`out17` 对应 b74g。检查工具从研究分支最新版运行，两个固定工作树保持干净。先跑三条试题，再跑全部六片。结果目录必须不存在。

~~~bash
check_bw1000_dual() {
    label=$1
    shift
    python3 -B "$p/runner.py" --gpu "$gpu" --probe-source "$pin99" \
        --verified "$out99/replay" --peer-verified "$out17/replay" \
        --inputs "$cases" --out "$out99/$label" dual "$@"
}
check_bw1000_dual dual-pilot --shards 0 --limit 3
python3 -B "$p/dual_check.py" "$out99/dual-pilot.json" \
    --partial --peer-only --from-raw "$out99/dual-pilot/dual.json"
check_bw1000_dual dual-full --shards 0 1 2 3 4 5
python3 -B "$p/dual_check.py" "$out99/dual-full.json" \
    --from-raw "$out99/dual-full/dual.json"
~~~

`--peer-only` 只减少与已归档测速记录交叉比对的组数，两份库的逐位检查始终执行。只有 `dual_check.py` 导出的白名单字段适合留档。不要提交原始运行目录。

## 对 1099 逐题、逐层、逐块使用 PyTorch 检查

这一步用于检验敏感层以外是否还藏有误差。完整用例集为 384 条自然请求，每条包含 4 个分块、每块 48 层。共计 73,728 次独立的 PyTorch 参考计算，每次比较 33,554,432 个 BF16 输出元素。它和前面的双库比较回答不同问题。

- 每次取写页前的原始 BF16 输入。单个请求的 Q 和 Attention 输出临时放在主机内存，合计 24 GiB，历史 K、V 暂留设备。完成同一请求后逐一释放，不将张量保存成文件。每个进程启动和每次请求前都要求主机至少还有 48 GiB 可用。请按实际余量安排，避免争用共享机器。
- 只在请求完成后执行 PyTorch 计算。先保存模型的浮点矩阵精度设置，参考期间使用 `highest`，对拍后还原。不把任何插入检查时的用时写入性能表。单独保留预热，只按敏感层检查，排除在正式覆盖量以外。
- 每个索引恰好用一次。按每条请求的哈希关联独立测速。对比同合同误差、仅 PV 算法偏差、全公式偏差和最终偏差。按层、长度、任务和是否有扩窗分别报告。末尾再对比 1017 重叠测点。保护不等于回退。
- 绑定 1099 的干净代码、`replay` 库与单算子验证所用设备。可在另一张空闲卡按手册另做该卡的 `build tail replay`，再开始独立分片。每次推理只用一张卡。原卡已经开始新任务时不得抢占。

~~~bash
check_bw1000_grid() {
    local part=$1 begin=$2 end=$3
    python3 -B "$p/runner.py" --gpu "$gpu" --probe-source "$pin99" \
        --verified "$out99/replay" --inputs "$cases" \
        --out "$out99/grid-$part-$begin-$end" \
        grid --shard "$part" --start "$begin" --end "$end"
}
check_bw1000_grid 0 0 1
python3 -B "$p/grid_check.py" "$out99/grid-pilot.json" --partial \
    --from-raw "$out99/grid-0-0-1/grid.json"
for i in 0 1 2 3 4 5; do
    begin=$(( i == 0 ? 1 : 0 ))
    for end in 22 43 64; do
        check_bw1000_grid "$i" "$begin" "$end"
        begin=$end
    done
done
for i in 0 1 2 3 4 5; do
    python3 -B "$p/grid_check.py" "$out99/shard-$i.json" --partial \
        --from-raw "$out99"/grid-"$i"-*/grid.json
done
python3 -B "$p/grid_check.py" "$out99"/shard-{0..5}.json \
    --summary "$out99/grid-summary.json"
~~~

实测逐层对照约每题 4 分钟。旧版工具单次容器限时 160 分钟，直接做完一整片约需要 4 小时。新版本仅为 `grid` 调整了限时。以上示例仍将每片分成三个短区间，减小意外中断代价。不要把每题对拍的用时看作推理时延。

若有完整的 1017 敏感层记录，在最后一条命令追加 `--history "$out17/stage-distances.json"`。每次只追加半开区间内完整的请求。因环境中断时，可用 `--recover` 单独导出最后一次完整写入的前缀，再起新目录从未完成的索引继续。终验必须覆盖所有分片且无重复，禁止重复挑选样本。若只在 1017 题录存在的旧工作树进行试跑，`--partial --peer-only` 允许先核对题集身份，不能用于终验。

### 复查单个高误差张量

从最终归档的全部 384 题定位。命令只读取本地脱敏的逐层记录，不需要权重与加速卡。所有题号和层号都从 0 起。每行显示同合同、仅 PV、算法合计、最终对公式的相对 L2 百分数。按单个张量排序，不合并不同输入的范数。

~~~bash
python3 -B "$p/locate.py" --metric pv_only_l2 --top 5
python3 -B "$p/locate.py" --metric same_l2 --keys 32768 --task squad --layer 0
python3 -B "$p/locate.py" --cells > "$run/1099-by-layer.json"
~~~

`--cells` 的每个记录包含一个层号和一个 KV 长度下所有完整张量的分位数、最坏值和位置，数值为比值。`where` 的顺序为分片、片内题号、层号、总 KV。复跑单题应使用上文的 `check_bw1000_grid`，指定片内半开区间 [题号, 题号+1)。若该区间已跑过，请先把示例函数的输出位置改为新的私有目录。复跑仍将请求交给完整的生产调度，不用提取某个算子的输入代替真实上游。比较时检查实际输出、参考与保护状态，计时另跑无探针的实验。

## 实机逐位结果

[1099 和 1017 双库数据](evidence/dual-1099.json) · [审计摘要](evidence/dual-1099-summary.json) · [检查器](dual_check.py)

在一张 BW1000 上用 384 条既定输入做自然生成。每次提交 1099 的真实输出给下一层，1017 只处理同一输入的旁路。两份库各自由此前的算子核验固定，代码来自不同提交。这样可以直接检查输出的每一个位置，避免根据最后生成文本倒推中间层一致。

| 检查对象 | 对照总数 | 不同 |
|---|---:|---:|
| 真实 Attention 调用对 | 73,728 | 0 漏测 |
| BF16 输出元素 | 2,473,901,162,496 | 0 |
| FP32 定标与控制数据 | 76,087,296 | 0 |
| 回退和保护标记槽，含填充 | 1,207,959,552 | 0 |

四个分块分别检查每题的 48 层。无非有限值，正式请求无紧急重算，预热触发一次。实际重放 48,768 次 Decode 图。与两版独立无探针的测速记录相比，各有 384/384 次输出哈希和 384/384 组保护事件相符。本实验只支持 V 读取调度保持数值一致的结论。两版使用相同的 P127、V 和指数算法，对公式的偏差应另以 PyTorch 对照衡量。

## 1017 的敏感层与保护事件

[逐题汇总](evidence/sensitive-1017-summary.json) · [逐输出距离](evidence/sensitive-1017.json) · [核验](sensitive_check.py)

按前述方案检查敏感层和全部保护事件。每题固定 9 份输出，共 3,456 份。额外有 11,569 份，去重后共 15,025 份真实 BF16 输出。插桩前后的 384 条输出轨迹和 384 条保护记录分别相同。所有请求都在某个位置主动扩大了浮点窗口，正式请求没有紧急重算。每条插桩轨迹亦重放 127 次 Decode 图。

| 实机输出范围 | 份数 | 最大同合同 L2 | 最大 PV 偏差 | 最大算法合计 | 最终对公式最大偏差 |
|---|---:|---:|---:|---:|---:|
| 第 0、45 层四块，第 21 层首块 | 3,456 | 0.0904% | 0.8364% | 0.8378% | 0.8546% |
| 另加保护命中，已去重 | 11,569 | 0.0578% | 0.9457% | 0.9452% | 0.9587% |
| 合并 | 15,025 | 0.0904% | 0.9457% | 0.9452% | 0.9587% |

同合同检查最差的是分片 2 的第 22 题、第 45 层 32K 尾块。PV 单项最差的是分片 3 第 57 题、第 33 层首块。最差值离 1% 只有 0.0543 个百分点。只查预先指定的层会漏过它，这也是扩大到 1099 全层对拍的原因。以上定位均从 0 编号。

| 按可见 Q、K 位置对加权 | 8K | 16K | 24K | 32K | 合计 |
|---|---:|---:|---:|---:|---:|
| 按初始窗口计算的 INT8 PV | 85.54% | 96.35% | 97.81% | 98.44% | 97.04% |
| 含全部扩大窗口的 INT8 PV | 76.93% | 96.35% | 97.81% | 98.44% | **96.50%** |

原始分母为 316,669,012,475,904 个因果可见位置对，分子为其中 305,600,539,656,192 个使用 INT8 PV 的位置对。没有将填充和因果遮挡计入，也没有把面积占比直接解释为耗时或机器指令占比。

## 为什么要再看逐题得分

这个问题在 1017 敏感层峰值出现后提出，使用同一批 384 题做探索性诊断。在 1099 全层数据收齐前确定[以下分组](outcomes.py)。不依据这批题调整参数，也不将其视为新增的验证集。

1. 一题取四个分块、48 层的 192 个完整输出中最大的 `pv_only_l2`，不以得分或整模耗时参与排序。
2. 分别在 HotpotQA、SQuAD、八字段检索内部升序排列。相同数值按分片、题号排序。每组最高四分之一合计 96 题，其余共 288 题。这样两边的任务构成相同。
3. 按输入和全部 128 个输出位置的摘要，连接无探针的 1099 测速记录。分别与原生 W8A8、冻结 W8A8 对照。按严格得分列出由对转错与由错转对的数量，检索还分开算八个字段的得失。全轨迹一致额外统计。
4. 在仓库根目录运行 `python3 -B research/bw1000_pv/outcomes.py` 可以重建。此分组描述误差与得分变动是否同时出现。输入难度、参考模型差异、生成的后续依赖等均会影响结果，不能从分组直接判断 PV 量化造成了某道题的得失。

## 把 PV 偏差分解到 V 裁剪、舍入、P127 和浮点保护

在各个总 KV 长度的 18,432 个真实输出中找 PV 相对 L2 的中位秩、99% 秩和最高三项，共 20 份。按相对 L2 升序排列，第 q 分位取秩 ceil(q·18432)，最小的秩为 1。只用偏差选位置，不看下游答题结果。对于每一份，先用验证过的 1099 和整条请求生成激活，得到最终输出 token 后再做额外的 PyTorch 对比。检查每个被选中的 8,192 × 32 × 128 张量的绝对位置、输出摘要、扩窗地点与四项距离。带探针的运行不参与测速。

把相同 QK、相同指数权重和相同物理 V 的未编码 FP32 结果记作基准。内区先裁剪中心化的 V，再舍入 V，再把 P 编码误差乘已舍入的 V。与 P 舍入相乘的 V 误差计入 P 项。浮点保护内单独计算 FP16 分子与操作数舍入。保持 FP32 分母不变，得到四个输出差向量，向量之和为总偏差。分别列出每个向量的范数与基准范数之比，不能将四个比例直接相加。另算每项和总差向量的内积除以总差的平方范数，四个投影系数之和为 1，方向相反的项可以为负。这个分解依赖选定的先后次序。

在收齐六片的干净工具工作树执行。选择同一张卡上验证过的 1099 回放目录。下面第一行只使用脱敏证据。最后一条命令将重建四项偏差和关联关系，拒绝缺少位置、重复位置或与完整网格不符的结果。只保存脱敏的摘要，原始运行目录留在内部。

~~~bash
read -r -a positions < <(python3 -B "$p/terms_check.py" --cases)
test "${#positions[@]}" -eq 20
python3 -B "$p/runner.py" --gpu "$gpu" --probe-source "$pin99" \
    --verified "$out99/replay" --inputs "$cases" --out "$out99/terms" \
    terms --cases "${positions[@]}"
python3 -B "$p/terms_check.py" --raw "$out99/terms/terms.json" \
    --save "$out99/terms-checked.json" > "$out99/terms-summary.json"
~~~

## 带 V 裁剪保护的确认流程

以下复用[交接手册](HANDOFF.md)中指定的 `p`、`gpu`、`cases`、`cap`、`pin` 和 `out`，要求本次选择 `b82h`，已经完成 `build` 和同卡 `replay`。工具工作树提供记录代码。候选的派发、计算、定标、缓存和数值参考从手册固定的提交加载。输入变化时切勿把历史误差直接算作新的实测。

### 单题定位与完整核对

~~~bash
test "$release" = b82h
check_bw1000_guard() {
    local part=$1 begin=$2 end=$3
    python3 -B "$p/runner.py" --gpu "$gpu" --probe-source "$pin" \
        --verified "$out/replay" --inputs "$cases" --grid-variant "$variant" \
        --out "$out/guard-$part-$begin-$end" \
        grid --shard "$part" --start "$begin" --end "$end"
}
python3 -B "$p/locate.py" --variant "$variant" --metric pv_only_l2 --top 8
~~~

可以只复查单题，例如 `check_bw1000_guard 2 24 25`。如需复查所有题，在尚无 `guard-*` 目录的新输出根目录内完成上述前置步骤后再执行以下命令。记得保留长任务的同卡空闲条件。各题独立执行。

~~~bash
for i in 0 1 2 3 4 5; do
    for start in 0 32; do
        check_bw1000_guard "$i" "$start" "$((start + 32))"
    done
    python3 -B "$p/grid_check.py" "$out/guard-part-$i.json" \
        --partial --variant "$variant" \
        --from-raw "$out"/guard-"$i"-*/grid.json
done
python3 -B "$p/grid_check.py" "$out"/guard-part-{0..5}.json \
    --variant "$variant" --summary "$out/guard-summary.json"
~~~

新结果逐个输入核对**该变体**的自然生成输出哈希、保护头次、被保护的区段数和紧急重算数。更换变体时，不能把 1099 的记录当作新变体的目标。归档的 [grid_compare.py](grid_compare.py) 按输入、KV 长度与层号比较两条真实轨迹。两个配置在后续层的 Q/K/V 可以不同。用它检查整条推理路径上的影响。若要把因果关系精确到一项算术操作，使用同一输入的对拍或对上文的分解实验做扩展。

### 保护开销与额外检索

同一台空闲设备上先做一份同时含 1099 与新规则的对照用例。请在固定实现工作树调用 `runner.py` 构建这份对照，避免把工具分支的源码记为实际执行的算子。

~~~bash
python3 -B "$pin/$p/runner.py" --gpu "$gpu" --out "$out/two-arm" \
    --compiled "$out/build" --inputs "$cap/base" \
    --first-inputs "$cap/front/base" op --verify --rounds 11 --extras \
    --variants 1099 "$variant" --keys 8192 16384 24576 32768 --dtypes fp16 bf16

python3 -B "$p/runner.py" --gpu "$gpu" --out "$out/triple" \
    --probe-source "$pin" --verified "$out/two-arm" \
    --inputs "$cases" --triad-variant "$variant" triad
~~~

`triple/triad.json` 每题都有三个完整请求。按任务将六种顺序分配给不同题目。三者共享基础模型与 Decode 图，每次只在计时外切换 Prefill 派发。临时开启的算子在下一次切换前恢复。每个配置都要命中原定调用数，同时核对从首 token 至第 128 个 token 的哈希。下列汇总命令需要带 NumPy 的 Python 环境。

~~~bash
python3 -B "$p/triad.py" --inspect "$out/triple/triad.json" \
    --op-record "$out/two-arm/op.json" --summary "$out/triple/summary.json"
~~~

增加检索压力测试时，先按[评测方案](EVALUATION.md)确认种子与用途。运行以下命令只使用额外的 240 条样本。这里使用带 `--extra-recall` 的辅助提交。其相对固定源码的改动包含额外输入和取证工具，计算和运行时集成保持原样。两套候选均要求单算子和模型使用同一份已验证动态库。

~~~bash
git worktree add --detach ../bw-recall-tools 18dc85b1bcd4742089d974c99b89d1f3f3b3c853
python3 -B "../bw-recall-tools/$p/extra_recall.py" run \
    --gpu "$gpu" --inputs "$cases" --out "$out/extra" --build "$out/build" \
    --control "$out/two-arm" --chosen "$out/replay" --variant "$variant"
~~~

`extra/recall.json` 只保存逐题得分、时延、输入及输出摘要、设备与派发证据。未保存题干、目标答案或生成文本。程序在五组测量后检查输入唯一性与图重放。组间统计使用 [extra_recall.analyze](extra_recall.py)，按题内八个字段整体重采样，不能把八个字段当作八个独立题目。

~~~bash
python3 -B - "$p" "$out/extra/recall.json" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import extra_recall
p = Path(sys.argv[1]) / "evidence/natural-1099-pairs.json"
ids = {x["meta"]["input_hash"] for x in json.loads(p.read_bytes())["rows"]}
print(json.dumps(extra_recall.analyze(json.loads(Path(sys.argv[2]).read_bytes()), ids), indent=2))
PY
~~~

## 用相同的 Q、物理页和页表，分开保护规则与前层输入变化

1099 和 1119 即便输入题目相同，到第 25 层时的 Q、K、V 也可能不同。给两条模型轨迹各做一次配对。在同一次真实 Attention 调用中保留 Q 和物理页，另开两个暂存区，在相同调度和相同库内分别执行两条保护规则。只把原主路的输出送给下一层。要求本地重放主路与真实 BF16 输出和重算标志逐位一致，未影响头与可见范围之前的元素不变，且额外计算不改变该请求的输出哈希。这个流程不计入计时。

[guard_cross.py](guard_cross.py) 默认检查开发阶段的 6 个位置。[cross_sites.py](cross_sites.py) 在两份逐层检查完成后从非紧急重算的位置另选压力样本。纳入任一版本 PV 偏差达到 1% 的位置，以及每种上下文长度下新版的最大偏差、偏差增幅最大和降幅最大的位置，去重。重算位置的异常单列，不能按普通舍入重放。选取完全不读取回答正确与否，也不用这些样本估计发生比例。编译和门槛在这些复核之前固定。

设 A 为 1099，B 为 1119，记 e(输入轨迹, 本层规则) 为 PV 相对 L2。两条轨迹各有 e(i,A)−e(i,B) 这个可复核的本地量。若两者都为零，但各自模型轨迹下的误差不同，说明差别来自前面算子传入的张量。对两种切换顺序取算术平均，局部项为 [e(A,A)−e(A,B)+e(B,A)−e(B,B)]/2。其余部分是固定规则时输入变化的平均影响。正数表示偏差下降。这里分解的是标量差，不把各类残差的 L2 范数相加。若两个局部项差很多，应并列给出，不从平均量推断对其他输入的效果。

保护窗内也使用硬件指数，故这个切换比较整个保护策略。每个 PV 偏差是相对于保留当时指数和浮点分母、只换回浮点 PV 的参考。需另看 [pv_ref.py](pv_ref.py) 的 `algorithm_l2`（以物理 Q/K/V 和未做候选近似的浮点运算为参照），及两条规则产生的实际 BF16 输出距离。

## 多张独立单卡分摊逐层核对

全量 PyTorch 逐层实验与计时分开。各卡独立加载 TP=1 模型，每个请求完整运行于同一张卡。可以按不重叠的题号区间并行，不能将单次推理拆到多张卡上，或用机器之间的时延比代替同卡配对。一次完整发布须检查 384 个唯一输入、每题 192 次真实调用、48,768 次图重放。还要与同版本无探针自然生成核对每个输出哈希和每题保护计数。

每张参与核对的卡都先运行 `build tail replay`。已跑整模的卡使用该卡的 fixed 或 natural 回执。只分摊精度核对的卡用下面命令保存单算子回执。参数 `out` 是该卡自己的运行目录。该回执只证明单算子及同卡来源，不能替代整模验收。

~~~bash
python3 -B "$p/grid_proof.py" "$out" 1119 "$out/operator-receipt.json"
~~~

[grid_proof.py](grid_proof.py) 用每个区间内实测的 `op.json` 摘要关联同卡回执，再比较设备、镜像、源码、库、暂存与版本。验证不要求首日和复测使用同一张卡。若长任务中断，`--recover` 只取已写完的请求，从首个缺失题号另开目录续跑，合并时拒绝重复、缺失或越界的输入。第 80 组最初三路都有已完成题目后进程超时的情况，保留了原起止区间、真实完成数和 `finished=false`。后面按较小区间接续。

## 固定激活的第一次实测

同库重放，固定 Q 的实际整数码、尺度、K/V 物理页和页表。每条轨迹分别在 6 个位置执行两种规则。[源码](guard_cross.py)只把主路结果返回给 vLLM，不把探针用时计入模型速度。单项 PV 偏差如下。行表示本层输入来源，两列表示在同一份输入上执行的策略。

| 位置 | 输入轨迹 | 原规则 1099 | 新规则 1119 | 该层因切换而改变的 BF16 元素数 |
|---|---|---:|---:|---:|
| 分片 2 题 24，24K 第 25 层 | 1099 | 1.3613% | 0.2313% | 2,795,733 |
| 同上 | 1119 | 1.2302% | 0.2323% | 2,759,440 |
| 分片 3 题 57，8K 第 33 层 | 1099 | 0.9457% | 0.9457% | 0 |
| 同上 | 1119 | 0.6399% | 0.6399% | 0 |

24K 那一层，KV 头 2 的最大区域损失平方和分别为 6383 和 5357，两次都超过 4096。新规则均从键下标 17536 起保护该头。前 1408 个查询以及另外三个头保持逐位一致。原输入上仅 V 裁剪一项由 1.3288% 降到 0.0247%，新输入上由 1.1954% 降到 0.0391%。两次切换的本层收益分别为 1.1300 和 0.9978 个百分点。两种切换顺序取平均，合计下降 1.1289 个百分点，其中本层规则贡献 1.0639，进入本层的张量变化贡献 0.0650。

8K 第 33 层完全不同。在任一固定输入上，两个判据标出的保护位置相同，实际输出没有任何位变化。两次整模运行看起来相差 0.3058 个百分点，不能归功于这一层的保护。第 0 层的 32K 和第 25 层其余三个分块也没有直接改变。以上为已知风险点的因果定位，不代表所有题目和层。

[原轨迹的双路回放](evidence/b82-cross-1099.json) · [新轨迹的双路回放](evidence/b82-cross-1119.json) · [逐项分解](evidence/b82-cross-summary.json)。直接执行 `python3 -B research/bw1000_pv/review.py --subset fixed_inputs` 可核对。

## 1099 首次覆盖全部 384 题

六个分片作为[同一组输入](evidence/grid-1099-summary.json)汇总。每题使用一张卡。将逐层探针的计算分到三张独立卡，每张 128 题，不计入性能。检查所有调用的输入标识、测试脚本和与各自设备上实际验证的单算子库的关联。真实生成的 384 个输出摘要、384 个浮点保护记录均与正式计时一致。复核 73,728 个完整张量。同合同最大相对 L2 为 0.09045%。仅 PV 的 P99 为 0.70215%，最大为 1.46288%，有 5 个位置达到或超过 1%。与此前 1017 重合的 15,025 个张量，四种相对 L2 数值都一致。独立的应急重算在这轮没有触发。

| 分片 / 题号，从 0 起 | 总 KV | 层 | PV 相对 L2 |
|---|---|---:|---:|
| 4 / 16 | 16K | 19 | 1.46288% |
| 2 / 24 | 24K | 25 | 1.36126% |
| 5 / 3 | 24K | 19 | 1.23169% |
| 5 / 23 | 24K | 19 | 1.17480% |
| 0 / 57 | 24K | 19 | 1.05706% |

这五个位置都在 1099 没有扩窗的调用中，四个在第 19 层。按[任务内各自最高的四分之一](evidence/outcomes-1099.json)分组，高误差组 96 题中 1099 和原生各命中 50 题，1099 对原生多答对和少答对各 3 题。其余 288 题中分别命中 153 和 146。该分组依据每题的峰值误差，不作为优化规则，也不能证明大误差对单题无影响。
