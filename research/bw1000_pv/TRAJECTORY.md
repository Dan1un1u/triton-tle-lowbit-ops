# 在自然生成的真实调用中核对 1017

## 为什么还测一遍

冻结输入回放适合单变量实验。若前一层已切换 PV，后一层看到的 Q、K、V 也可能变化。[交接手册](HANDOFF.md)第 3 节的 `recapture live` 已覆盖三个请求、每个请求的 48 层和 4 个分块。这里把检查扩大至 384 条阶段请求中预先指定的敏感层，另核对在真实调用里扩大保护或发生紧急重算的所有额外输出。两种检查互补。

## 覆盖和参考

- 固定第 0、45 层的四个分块和第 21 层首块。选择依据分别是历史 V 动态范围、实现舍入偏差和第一块的异常裁剪。每条请求固定 9 次，合计 3,456 次。额外命中与固定位置取并集。
- 在原生产调用前保留 Q 与写页前的 K、V，根据 8K、16K、24K 或 32K 的实际总长拼接可见历史。在主核和必要的回退完成后取真实输出。独立的 PyTorch 参考重新进行动态量化、V 标定、P127、中心补偿、归一化和 BF16 输出，不从候选中间码推导期望结果。
- 每个选中输出的 33,554,432 个元素全部计算。保护起点与 PyTorch 逐头对照。若发生紧急重算，用原始动态页、逐 64 键的稳定在线 Softmax 和 FP16 PV 参考替换受影响的行。`same_l2` 核对实际合同。未做紧急修复的反事实 P127 结果用于计算 `pv_only_l2` 和 `algorithm_l2`。另用 `actual_l2` 比较最终 BF16 结果和物理量化后的浮点公式。
- 这组实验插入张量复制、同步与逐请求 PyTorch 计算，全部排除在性能测试外。禁止将其与 384 题测速合并扩大样本量。探针在设备上只保留当前请求所需的输入输出，仓库只收录摘要、计数和距离。

## 复跑

沿用交接手册的 `p`、`pin`、`gpu`、`cases` 和 `out`。要求 `replay` 成功，且编译产物为固定 1017 版。从工具工作树执行。每个分片均为独立的单卡进程，先以三道不同类型的题检查环境。正式复跑每个分片 64 题，不传 `--limit`。每次启动前按手册检查显存与占用。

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
