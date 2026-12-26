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
    part=$1
    begin=$2
    end=$3
    python3 -B "$p/runner.py" --gpu "$gpu" --probe-source "$pin99" \
        --verified "$out99/replay" --inputs "$cases" \
        --out "$out99/grid-$part-$begin-$end" \
        grid --shard "$part" --start "$begin" --end "$end"
}
check_bw1000_grid 0 0 1
python3 -B "$p/grid_check.py" "$out99/grid-pilot.json" --partial \
    --from-raw "$out99/grid-0-0-1/grid.json"
check_bw1000_grid 0 1 64
for i in 1 2 3 4 5; do
    check_bw1000_grid "$i" 0 64
done
for i in 0 1 2 3 4 5; do
    python3 -B "$p/grid_check.py" "$out99/shard-$i.json" --partial \
        --from-raw "$out99"/grid-"$i"-*/grid.json
done
python3 -B "$p/grid_check.py" "$out99"/shard-{0..5}.json \
    --summary "$out99/grid-summary.json"
~~~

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
