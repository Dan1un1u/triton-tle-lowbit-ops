# 单独替换 K 的逐通道尺度

[Prefill 对照](ISOLATION.md)发现，将原始 BF16 K 换成从 C8 INT8 缓存恢复的 K，会让 128 道短答的正确数从 86 降到 74。这一步还包含生成 K 时的算术差异。接下来固定分层 INT8 PV、QK 算法、Softmax、V 尺度和页布局，检查只换一张 K 尺度表能否找回分数。

## 标定和交叉对照

- 每层每个 rank 从[与 V 标定相同的一份开发输入](CONTROLS.md)取 RoPE 后的 BF16 K，形状是 `[32768,2,128]`。对每个 KV 头和通道计算 `max(abs(K))/127`，转成 BF16。新表共 48 × 2 × 2 × 128 个值。测试问题、答案或任务得分均不参与制表。
- `stock_k` 使用该进程原有的校准结果，`dev_k` 使用独立开发集表。每题按照固定的交错顺序分别自然生成。每次只在前一请求全部结束后写入原缓冲，核对 48 层的 K、V 地址和两张表的实际内容。两种模式均使用分层 PV。新 K 同时作用于 Prefill 和 Decode，不能按这项实验拆分两阶段对答题的贡献。
- C8 还会把逐通道 K 尺度乘到 Q 上再逐行量化 Q。改动这张表会同时改变量化后的 Q、K 和后续层的输入。保持的是 QK 算法以及整数乘法合同。
- 每题每个 rank 核对 144 次 Prefill 派发和 127 次 Decode 图重放。第三遍将开发集 K 用于同输入下的冻结浮点 PV 和分层 INT8 PV，检查 288 个输出的相对 L2。这个差值只衡量替换 PV，并不表示重标定后 K 与原始浮点 K 的差异。
- 与上一项诊断复用同一批题。题目之间并非全独立，按原文重抽样 5,000 次，区间为 2.5% 与 97.5% 分位数。本项用于定位潜在改进，切表同步及第三遍的时延不计入加速比。

## 真机上的短答结果

同一个进程内只切换 K 的尺度，两条路径都采用相同的分层 INT8 PV。测试使用 [先前定位问题](ISOLATION.md)的 SQuAD 第 00、07 组，覆盖 35 篇原文。下表中前两行是同一批问题的其他进程记录。只有后两行属于本次同进程切换。[逐题证据及校验数据](diagnostics/key_scale.json)可用 `python3 -B key_audit.py` 离线检查。

| 模式 | 第 00 组，64 题 | 第 07 组，64 题 | 共 128 题 | 词级 F1 |
|---|---:|---:|---:|---:|
| 原始 BF16 | 46 | 42 | 88 | 81.54% |
| 原生 W8A8 | 44 | 42 | 86 | 79.94% |
| 分层 PV，原 K 尺度 | 42 | 36 | 78 | 75.07% |
| 分层 PV，开发集 K 尺度 | 47 | 41 | 88 | 82.12% |

每组各有 7 题从错到对、2 题从对到错。按原文重抽样，严格匹配率提高 7.81 个百分点，95% 区间 [2.63, 13.18]。词级 F1 提高 7.05 个百分点，区间 [3.73, 10.67]。两批题都用于过问题定位和对照设计。新表没有读这些问题或答案，测试集却已有被观察的历史。恢复至 BF16 的同一正确数仅限这批题，不代表全部下游持平。

Prefill 中位数分别为 1,605.01、1,604.73 ms，配对净省中位数为 0.37 ms。替换尺度时的同步发生在请求前，未计入时延。两臂都做相同的量化计算，没有依赖按请求切换来加速。用固定开发 K 对比浮点和分层 PV，36,864 份整张量的全局相对 L2 为 0.3577%，最大为 0.6622%，均在 1% 内。这一数字只度量 PV 差异。见[固定尺度实测](STATIC_KV.md)及[四路对照](CALIBRATED.md)。

## 同一会话中的复跑

在[短答](SHORT_QA.md)和[两项独立对照](CONTROLS.md)的会话中执行。需要同一份开发输入和基准文件，写入新的私有目录。沿用现有图配置和相同的分层参数。

```bash
mkdir -m 700 "$out/key_trial"
docker run --rm --runtime=runc --network none --pull=never --ipc=private --cpus 3 \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/src:ro" -v "$dev_capture:/devdata:ro" -v "$dev_panel:/reference.json:ro" \
  -v "$out/key_trial:/out" -w /src --entrypoint /usr/bin/env "$image" \
  python3 -B prepare_k_scale.py /devdata /reference.json /out/dev_k.json
ks=()
kb=()
for n in 0 7; do
    k=$(printf '%02d' "$n")
    run_case "key_$k" "$run_short/key_live.py" "$out/key_trial/dev_k.json" primary \
        "$three" "$six" --mid "$middle" --board "$board" --no-expand --rounds 0 --natural \
        --longbench "$data_short/block$k.json"
    ks+=("$(field PAIRED "key_$k")/c8-result.json")
    kb+=("${bfs[$n]}")
done
python3 -B key_audit.py --out "$out/key_scale.json" --runs "${ks[@]}" --bf "${kb[@]}"
```

脚本会校验开发输入、两边 rank、每个请求的表摘要与测试顺序。离线可以运行 `python3 -B key_audit.py` 和 `python3 -B -m unittest test_key_table`。公开的证据不包含原始激活、尺度数值或回答。

## K 的截断、Q 的量化与分数交接

对[原分数实验](SCORE_PATH.md)中的一条峰值输入，重用原始 BF16 Q、K、V，设备生成的整数码、尺度和异常回退位置。保持同一批查询、因果范围和拒绝位图。每种方案都用 FP32 做 Softmax 与浮点 PV，故以下是数值诊断，不能据此估算新方案的 NPU 运行时间。

- 只量化 K 时，其余 Q、V 仍用原始值。放开原尺度下的取值范围可以分离饱和和舍入。该对照不能存入一个字节的缓存。
- 再把 K 尺度乘进 Q，逐行、逐头量化 Q，恢复 QK 分数。随后模拟 32K 的 INT8 分数交接。最后也替换原始 V，改用真正缓存内的 INT8 V 及其尺度恢复的 BF16 V。
- 除了当前表和独立开发集表，额外检查两表按通道取较大值、开发集表预留 25% 余量。这两项只在 CPU 模拟。对原尺度的 K、整数 QK、INT8 分数交接后使用原缓存 V 三条路径逐份核对已保存的平方误差与分母。
- 均匀抽取 192 个查询位置，保留全部 16 个头、两边 rank 和 48 层。另在第 6 层 rank 0 和第 36 层 rank 1 对所有 8,192 行全量重算。两份全量输入覆盖上述抽样，不重复计数。

使用上文生成的独立 K 表和 [SCORE_PATH](SCORE_PATH.md) 指向的峰值输入 `panel`。设备数据和尺度表只读挂载。

```bash
mkdir -m 700 "$out/key_cpu"
for mode in all stress; do
    workers=8
    threads=4
    if [[ "$mode" == stress ]]; then workers=2; threads=6; fi
    docker run --rm --network none --pull=never --runtime=runc --ipc=private \
      --shm-size=1g --cpus "$((workers * threads))" -e PYTHONDONTWRITEBYTECODE=1 \
      -e OMP_NUM_THREADS="$threads" -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      -v "$PWD:/study:ro" -v "$out/key_cpu:/out" -v "$panel:/data:ro" \
      -v "$PWD/diagnostics/boundary/peak.json:/peak.json:ro" \
      -v "$PWD/diagnostics/repair/peak.json:/repair.json:ro" \
      -v "$out/key_trial/dev_k.json:/dev_k.json:ro" \
      -w /study --entrypoint /usr/bin/env "$image" python3 -B -u key_probe.py \
      /peak.json /repair.json /data "/out/key_$mode.json" --mode "$mode" \
      --workers "$workers" --threads "$threads"
done
python3 -B key_probe_audit.py --folder "$out/key_cpu"
```

### 96 份尾块抽样

相对 L2 的分母统一为量化前的 BF16 Q、K、V 在 FP32 下的完整 Attention 参考。表中每列是在上一列基础上再引入一种量化。最后一列替换回原 V 缓存，但仍用 FP32 算 PV。同一份张量的四种尺度使用相同的上游输入和查询位置。

| K 尺度 | 取整后超范围的 K 元素数 | 只量化 K | 再量化 Q | 再交接 INT8 分数 | 再恢复原 V 缓存 |
|---|---:|---:|---:|---:|---:|
| 原表 | 2,826,667 | 4.3555% | 4.8098% | 7.3689% | 9.1899% |
| 开发长文 | 52,759 | **1.1484%** | 2.0816% | **6.0389%** | **7.9634%** |
| 原表与开发集尺度表取较大值 | 41,670 | 1.1717% | **2.0792%** | 6.0701% | 7.9906% |
| 开发集尺度表乘 1.25 | 692 | 1.3838% | 2.2075% | 7.4242% | 9.0244% |

原尺度下只量化 K、放开码值限制，误差降至 0.9670%。改用开发集尺度表后，单独量化 K 在 94/96 份更接近参考，计入原 V 缓存后有 91/96 份改善。K 越少截断，最后的误差却未必越小。预留 25% 后截断只剩 692 个，同时分数量化的影响增大。在同一张表下，以完整整数点积恢复的输出为分母，原表的 INT8 分数交接引入 5.6289%，开发长文为 5.6705%，预留 25% 为 7.1036%。各项误差受 Softmax 和 V 影响，不能相加。

共检查 805,306,368 个 K 码值、37,748,736 个抽样 Q 码值。原 K 码与 CPU 重算全部一致，2 个 Q 码相差 1。原表对照实际使用设备生成的码。初次抽样用 3 个 CPU 线程，平方和与早期 4 线程的对照存在至多 3.72×10⁻¹⁶ 的相对差，另用原来的 4 线程重算。存档对照的三个累计值均逐份严格相等。

### 两组完整输出

| 全量重算 | 只量化 K | 再量化 Q | 再交接 INT8 分数 | 再恢复原 V 缓存 |
|---|---:|---:|---:|---:|
| 第 6 层 rank 0，原 K | 10.6161% | 10.7207% | 11.5982% | 27.3564% |
| 第 6 层 rank 0，开发 K | 0.8841% | 1.6867% | 4.7468% | 23.9659% |
| 第 36 层 rank 1，原 K | 2.5294% | 3.5522% | 7.5700% | 7.6463% |
| 第 36 层 rank 1，开发 K | 1.1731% | 2.4552% | 7.1757% | 7.2580% |

在第 6 层，仅改 K 已能大幅改善其本身的偏差，但恢复原 V 缓存后，误差仍在 20% 以上。第 36 层的错误主要在分数交接时放大。两层均未出现 INT8 分数超过可表示范围的情况，舍入精度仍能产生明显影响。这两组仅反映对应的层和 rank。交叉核对 4 线程抽样和 6 线程全量时，K 码值及截断计数完全一致。两路原始 K 误差的双精度归约最大相对差为 3.48×10⁻¹⁶，跨线程数的这一项允许最多 4 个末位单位。

## 同时检查两张尺度表

为了估计两种校准能否互补，另做两张表的交叉试验。V 表也从同一条独立开发输入中按通道生成。同时复用 32K 尾块的分层规则与浮点 PV 对照，观察改动传到 P 量化之后的结果。INT8 与 FP16 分数交接都从整数 QK 点积开始。每次都保留冻结 C8 在原尺度下的异常回退位置，新的尺度或分数格式在真机上可能触发不同的回退。该结果只用于归因，不代表换表之后的速度、逐层验收或模型分数。

```bash
for mode in all stress; do
    workers=8
    threads=4
    if [[ "$mode" == stress ]]; then workers=2; threads=6; fi
    docker run --rm --network none --pull=never --runtime=runc --ipc=private \
      --shm-size=1g --cpus "$((workers * threads))" -e PYTHONDONTWRITEBYTECODE=1 \
      -e OMP_NUM_THREADS="$threads" -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      -v "$PWD:/study:ro" -v "$out/key_cpu:/out" -v "$panel:/data:ro" \
      -v "$PWD/diagnostics/boundary/peak.json:/peak.json:ro" \
      -v "$PWD/diagnostics/repair/peak.json:/repair.json:ro" \
      -v "$out/key_trial/dev_k.json:/dev_k.json:ro" \
      -v "$out/value_trial/dev_scale.json:/dev_v.json:ro" \
      -v "$PWD/diagnostics/mixed/plan.json:/plan.json:ro" \
      -w /study --entrypoint /usr/bin/env "$image" python3 -B -u joint_probe.py \
      /peak.json /repair.json /data "/out/joint_$mode.json" --mode "$mode" \
      --workers "$workers" --threads "$threads"
done
python3 -B joint_probe_audit.py --folder "$out/key_cpu"
```

复算新数据时，`joint_probe_audit.py` 会自动与随代码保存的 K 单项和 V 单项数据核对。重新生成的 K 数据另用 `key_probe_audit.py` 检查。原表与 K 单项的小数按相同线程数逐项严格比较。V 单项的原始抽样由另一种线程数生成，双精度归约允许十万亿分之一的相对差异。

### K、V 交叉结果

下表仍以量化前 BF16 输入的输出为分母。前四个数据列用 FP32 做 Softmax 和 PV，最后一列换成分层 PV 的 PyTorch 数值实现。所有结果只对应这份长文。

| 输入与分数交接 | 原 K、原 V | 仅换 K | 仅换 V | 同时换 K、V | 同时换 K、V 和分层 PV |
|---|---:|---:|---:|---:|---:|
| 96 份抽样，INT8 | 9.1899% | 7.9634% | 7.6613% | 6.3937% | 6.4104% |
| 96 份抽样，FP16 | 7.3368% | 5.6438% | 5.2534% | 2.9642% | 2.9869% |
| 第 6 层 rank 0 全量，INT8 | 27.3564% | 23.9659% | 12.2370% | 5.3799% | 5.3832% |
| 第 6 层 rank 0 全量，FP16 | 26.9984% | 23.5540% | 11.4101% | 3.0472% | 3.0488% |
| 第 36 层 rank 1 全量，INT8 | 7.6463% | 7.2580% | 7.6045% | 7.2152% | 7.2716% |
| 第 36 层 rank 1 全量，FP16 | 3.7271% | 2.7070% | 3.6267% | 2.5703% | 2.6293% |

改用**同一组量化分数和 V 的浮点 Softmax、PV 输出**作分母，才能识别分层 PV 的自身影响。96 份抽样中，原 K、V 和 INT8 分数时全局偏差为 0.4809%。同时使用开发 K、V，INT8 分数为 0.4679%，FP16 分数为 0.3970%。两份完整输出中同时换表后的最大偏差分别为 0.8707% 和 0.5138%。

第 6 层的偏差需要同时处理 K、V 才有明显改善。第 36 层即使换两张表，INT8 分数仍引入较大偏差。分数交接精度是一个独立选项。这里没有给分层版切换分数格式，也没有把此处模拟结果列入正式加速比。
