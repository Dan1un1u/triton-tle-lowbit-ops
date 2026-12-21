# 使用一次加载的 K、V 尺度复核分层 PV

[四路交叉实验](CALIBRATED.md)在同一引擎内切换两种 KV 尺度，适合区分缓存和 PV 的作用。为确认实际部署的一次加载也具有相同的数值语义，新增一组独立对照。两条路径共用开发长文生成的两张表，唯一有意改变的是 Prefill 的 PV 计算。对照由 C8 算术和新尺度组成，不能当作原封不动的冻结模型。

## 固定方式

- 开发长文、每层每通道的 BF16 定标值与检查点由摘要绑定。仅在启动时一次性加载。每个 rank 各写入 K 和 V 两张 `[48,2,128]` 的 BF16 表，两个 rank 合计 96 KiB。加载后仍用原设备地址。两端在运行前后分别核对所有 48 层。表的计算与加载属于离线校准和启动成本。
- 计时和取数使用两个独立进程。两次必须通过相同的 W8A8 检查点、静态表、RoPE、分层派发、SwiGLU、`arg_cache` 与 Decode 图检查。计时固定 128 步轨迹，独立取数允许自然生成。
- 在新表下重新捕获所有实际输入，按三个长度 16K、24K、32K 执行图回放，核对两块 die 上合计 288 份分层输出，再用同份输入运行独立 PyTorch 参考。计时与正确性核对分开。原表和新表的输入不能相互替代。

## 逐层回放结果

在同一份固定 32K 请求上，16K、24K、32K 各检查 48 层与两个 rank，三段共 288 份。先分别导出 16K 版本的 96 份、两种长段版本各 192 份，再按[已固定的分层策略](diagnostics/mixed/plan.json)选取整模实际命中的 288 份。16K 选 96 份，长段从三页版选 144 份、六页版选 48 份。每条路径共 4,831,838,208 个 BF16 元素，模型实际调用与对应独立回放**全部逐位一致**。两臂都没有触发异常回退。

| 总 KV | 同尺度 C8，ms | 分层 PV，ms | 比值 | 对同尺度 C8 最大 L2 | 对 PyTorch 同合同最大 L2 |
|---|---:|---:|---:|---:|---:|
| 16K | 4.548 | 4.117 | 1.105× | 0.4870% | 0.1263% |
| 24K | 7.096 | 6.234 | 1.138× | 0.5355% | 0.1243% |
| 32K | 9.715 | 8.299 | 1.171× | 0.5571% | 0.1234% |

计时从已写好 KV 页开始，包括 V 准备、Attention 和回退处理。每份先取图回放的中位数，再取同一长度 96 份的中位数。16K 重放 6 次，24K 和 32K 各重放 8 次。每个长度均有 96/96 份更快。[逐层表](diagnostics/static_kv/layers.csv)保留各项范数与误差平方和。[整模派发表](diagnostics/static_kv/dispatch.csv)对应单独的 16 轮固定轨迹计时。包含写页的旧表对照另见[完整边界](BOUNDARY.md)，两类数字不能相除。

合并全部 288 份输出，分层 PV 相对同尺度 C8 的 L2 为 **0.3774%**，相对独立 PyTorch 同合同为 **0.0889%**。每份完整张量都低于 1%。若把粒度缩小到单头，最大偏差为 1.1028%，单查询行最大 6.9462%。此处没有给出每行都低于 1% 的保证。

若从量化前的 BF16 QKV 计算 FP32 参考，浮点 PV 和分层 PV 的合并偏差为 3.8406% 与 3.8480%。在[同一请求的原表运行](diagnostics/mixed/layers.csv)中，分别为 3.6614% 与 3.6623%。不同进程逐层重新取数，新表未在该请求上降低总误差。先前[固定一份长文输入的模拟](KEY.md)能减少部分层的 K、V 截断，两项结果并不说明每个请求和每层都有改善。

## 复测的原因

首次单次加载的 16 对计时中，Prefill 每轮都快，整请求每轮也都快，但 Decode 配对中位数慢约 25 ms。四路轮换的固定轨迹中未见同样幅度的差值。为核实这项不利结果，安排在独立时段按原参数再运行一组完整的 16 对。两组分别汇报，保留首次结果。另一个进程和另一个时段会同时带入环境波动，不能用跨进程的时延差对某个内核归因。

## 两次独立启动的同板复测

固定标定表只装入一次，以下两次运行均通过 48 层双 rank 尺度逐项核对、派发和图重放断言。两边各自预热两轮后交替 16 对。对照为采用同一张新表的 C8 浮点 PV，候选使用分层 INT8 PV。这两次的独立进程都没有在每条请求前换表。

| 运行 | 阶段 | 同表 C8 ms | 分层 PV ms | 中位数之比 | 配对净省 ms 和 95% 区间 | 更快轮数 |
|---|---|---:|---:|---:|---:|---:|
| [首次](diagnostics/static_kv/model.csv) | Prefill | 1,716.24 | 1,598.53 | 1.074× | +118.06 [117.19, 118.28] | 16/16 |
| 首次 | Decode | 1,237.88 | 1,264.09 | 0.979× | −25.36 [−58.75, −5.55] | 4/16 |
| 首次 | 整请求 | 2,957.36 | 2,866.37 | 1.032× | +90.67 [59.76, 112.31] | 16/16 |
| [复测](diagnostics/static_kv/repeat/model.csv) | Prefill | 1,717.00 | 1,599.19 | 1.074× | +117.57 [117.17, 118.39] | 16/16 |
| 复测 | Decode | 1,259.23 | 1,263.46 | 0.997× | +0.37 [−22.66, 15.61] | 8/16 |
| 复测 | 整请求 | 2,979.97 | 2,866.03 | 1.040× | +117.78 [94.80, 134.16] | 16/16 |

两次的 Prefill 和整请求均为 16 对全快。首次观察到 Decode 慢约 25 ms，复测中没有重现这个幅度。两次分层版的 Decode 中位数相差 0.63 ms，对照中位数相差 21.35 ms。没有定位到首次波动的硬件或调度原因，既不宣称 Decode 有收益，也不排除个别时段回退。表内净省为每轮对照减候选后再取中位数，与两列中位数直接相减可能不同，复测的 Decode 就属于这种情况。

## 在本次 910C 上复跑一组同板计时

在已保留 C8 交接环境的服务器上，进入研究版本的 `research/pv_quant/pv8_910c`。先用 `npu-smi info -m` 和 `npu-smi info` 确认板 6 的两个 die 都空闲。本节复用这块板上已验证的三个回放目录。若换板，需要按[运行手册](RUNBOOK.md)和[分层说明](MIXED.md)重建对应目录，因为入口会核对来源板号与二进制。以下路径只在保留原实验数据的服务器上有效。

```bash
set -euo pipefail
umask 077
reports=/data/flagos-qwen3-int8-2507/reports
study="$reports/pv910c-20261219-kgX0MGHX"
three="$reports/quant-attention-resume-pv-ussmqpoi"
six="$reports/quant-attention-resume-pv-1w3l7cou"
middle="$reports/quant-attention-resume-pv-hoo9o2b3"
trial=$(mktemp -d "$reports/pv8-static-check-XXXXXX")
echo "$trial"
python3 -B -u static_calibration.py \
    "$study/keyScale1/dev_k.json" "$study/vcal1/dev_scale.json" \
    primary "$three" "$six" --mid "$middle" --board 6 --no-expand --rounds 16 \
    2>&1 | tee "$trial/one.log"
pair=$(awk '/^PAIRED / {v=$2; n++} END{if(n!=1)exit 1; print v}' "$trial/one.log")
python3 -B mixed_audit.py --out "$trial/check" --timing "$pair/c8-result.json"
```

这里的 `baseline_ms` 是载入同一套开发集表的 C8 浮点 PV，`candidate_ms` 是分层 PV。两个 rank 和 16 对的逐层派发在 `$trial/check/dispatch.csv` 中核验，应该有 4,608 条数据。该命令复核固定轨迹的速度，不能用于给答题计分。原生 W8A8 的任务对照另见[下游结果](W8A8.md)。如果使用其他机器，先查阅下方完整步骤，注意归档包不携带静态尺度值或权重。

## 复跑

在 [分层版本](MIXED.md)和[交叉实验](CALIBRATED.md)已准备好 `d3`、三个二进制目录、两张尺度表及 `$out/calibrated/fixed.json` 后执行。首次复跑需要在已验证的工作目录，先按 [运行手册](RUNBOOK.md) 定义 `run_case` 等工具。CPU 的参数可根据共享机器上的空闲资源调小。

```bash
fk=( static_calibration.py "$out/key_trial/dev_k.json" "$out/value_trial/dev_scale.json"
     primary "$three" "$six" --mid "$middle" --board "$board" --no-expand )
run_case fk_time "${fk[@]}" --rounds 16
run_case fk_capture "${fk[@]}" --rounds 0 --natural --capture --raw --float-qk --all-q
timing=$(field PAIRED fk_time)/c8-result.json
capture=$(field PAIRED fk_capture)
run_case fk16 run.py --board "$board" --panel "$capture" --export-all --panel-rounds 6 --context 16384
run_case fk6 run.py --board "$board" --panel "$capture" --export-all --panel-rounds 8
run_case fk3 "$d3/run.py" --board "$board" --panel "$capture" --export-all --panel-rounds 8
f16=$(field REPLAY fk16)
f6=$(field REPLAY fk6)
f3=$(field REPLAY fk3)
run_case fk_link check_link.py "$capture" "$f16" "$f6" --three "$f3"
tail -n 1 "$out/fk_link.log" > "$out/fk_link.json"
run_case fk16_cpu verify.py "$f16" --workers 12 --threads 5 --cpu-step 2 --cpu-offset 24
run_case fk6_cpu verify.py "$f6" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 6
run_case fk3_cpu "$d3/verify.py" "$f3" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 22
R=c8-paged-int8-pv-replay-v11
python3 -B mixed_audit.py --out "$out/static_kv" --timing "$timing" \
    --natural "$capture/c8-result.json" --link "$out/fk_link.json" \
    --panel-mid "$f16/$R/report.json" --panel-tail "$f6/$R/report.json" --panel-three "$f3/$R/report.json" \
    --ref-mid "$(field CHECKS fk16_cpu)" --ref-tail "$(field CHECKS fk6_cpu)" --ref-three "$(field CHECKS fk3_cpu)"
run_case fk_rep "${fk[@]}" --rounds 16
repeat=$(field PAIRED fk_rep)/c8-result.json
python3 -B mixed_audit.py --out "$out/static_kv/repeat" --timing "$repeat"
python3 -B static_audit.py --out "$out/static_kv" --fixed "$out/calibrated/fixed.json" \
    --timing "$timing" --natural "$capture/c8-result.json" --repeat "$repeat"
```

使用本次的归档副本离线检查则运行 `python3 -B static_audit.py`。该命令检查证据的一致性，无法重新测量设备时间。

## 同一张开发集尺度表能否改善多字段提取

[首次查表](NATIVE.md)看到分层 PV 相对原生 W8A8 的 1,728 个位置里少对 65 项，其中 52 项在换到冻结 C8 时已经出现。这个发现和开发长文取表规则均早于下述复测。复测保留原 216 道题，也保留原来的错误。通过独立进程对比原尺度和固定尺度，同一进程内则比较新尺度下的浮点 PV 和分层 PV。

沿用[首次查表](EXTRA_CHECKS.md)的 `rf`、`record_runner`、`record_inputs`、评分器、四批划分和逐题顺序。若此前生成的评分副本缺少下述入口，改用 `stage_records.py` 从当前源码重新生成一份新目录。每题分别自由生成两次，第三次在浮点 PV 的输入轨迹上核对所有参与替换的层和 rank。只复测四批计分题。汇总时与已核对的 BF16、原生 W8A8、原校准的两组结果按请求标识逐题配对。95% 区间按英文、中文和 XML 三组分别重抽 72 题，共 5,000 次。不把同一个问题中的八个字段当作八个独立样本。

```bash
for i in 2 3 4 5; do
    name="lookup_kv_$i"
    run_case "$name" "$out/record_runner/lookup_calibration.py" \
        "$out/key_trial/dev_k.json" "$out/value_trial/dev_scale.json" primary \
        "$three" "$six" --mid "$middle" --board "$board" --no-expand \
        --rounds 0 --natural --longbench "$out/record_inputs/block0$i.json"
    python3 -B lookup_audit.py --out "$out/lookup_kv" --fixed "$out/calibrated/fixed.json" \
        --block "$i" --candidate "$(field PAIRED "$name")/c8-result.json" --bf16 "${rf[$((i-2))]}"
done
python3 -B lookup_audit.py --out "$out/lookup_kv" --fixed "$out/calibrated/fixed.json"
```

新实验要把同批首次查表和原生 W8A8 证据分别放在私有分析副本的 `diagnostics/records` 和 `diagnostics/native`。打包的离线数据可直接用 `python3 -B lookup_audit.py` 核对。测试问题和模型输出文本未进入归档。

## 八字段提取的结果

[这四批复测](diagnostics/lookup_kv)共 216 题。每种格式各 72 题。下表的每格分别列整题全对数和位置正确字段数。原生 W8A8 来自同一输入的独立运行，后两列在同一进程内只切换 PV。

| 格式 | 原生 W8A8 | 同表 C8 浮点 PV | 同表分层 INT8 PV |
|---|---:|---:|---:|
| 中文 | 36 / 422 | 31 / 386 | 34 / 408 |
| 英文 | 26 / 503 | 30 / 508 | 24 / 491 |
| XML | 52 / 550 | 55 / 548 | 51 / 549 |
| 合计 | 114 / 1,475 | 116 / 1,442 | 109 / 1,448 |

| 每题有多少字段在正确位置 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 同表 C8 | 20 | 1 | 0 | 1 | 1 | 3 | 27 | 47 | 116 |
| 分层 PV | 18 | 0 | 0 | 0 | 1 | 7 | 30 | 51 | 109 |

分层版比同表 C8 少 7 题全对，中文净多 3 题，英文与 XML 分别净少 6 题和 4 题。位置正确字段净增 6 个，忽略位置后两者都是 1,459 个。每一题都保留，未将中文全错题或空回答移出分母。没有用这些数字调整分层名单。

额外的 62,208 份同层同输入检查用 C8 浮点 PV 的输出送入下一层。合并相对 L2 为 0.3794%，最高单份为 0.5219%。没有超过 1% 的完整张量或回退标记分歧。这个例子说明，局部误差达标之后仍可能观察到整题提取率下降。参见[同题区间](W8A8.md)。
