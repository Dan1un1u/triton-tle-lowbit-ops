# 长段分数交接和 V 尺度的独立诊断

这两项实验都用[短答案测试](SHORT_QA.md)中预先指定的第 00、07、08、15 组，每组 64 题。每个数据集各取第一和最后一组。生成、输入、分词和评分不变。每题按自身的输出推进后续层，并在单板双 die 上完成 128 步贪心生成。实验出发点是[按层定位](SCORE_PATH.md)中看到的量化偏差。

## 长段 QK 的输出精度

[四路交叉实验](score_control.py)在同一进程里分别用 BF16 PV 和固定三页保护的 INT8 PV。两种 PV 各测一次原交接和一次 FP16 交接。原交接在 16K 采用 FP16，在 24K、32K 采用有符号 INT8。FP16 方案在这三段都用 FP16。**四路的 QK 仍然是 INT8 乘 INT8，INT32 累加。** 改变的是定标后送到 Vector 的分数格式和对应主核，不能把这组差值全归为存储字节数。三页方案是为了让同一套布局能在长段交换二进制，不能拿它代替按层三页或六页的主比较。

每道题运行四路，按预定顺序每四题轮换，核对两边 rank 的 144 次派发、二进制标识和 127 次 Decode 图。回答按匹配、词级 F1 两个维度计分。四题预试验不再单独计分。此实验不作逐层 1% 验收。

## V 的静态尺度

[开发集重标定](prepare_v_scale.py)只访问事先保留的单篇开发长文激活。每层每个 rank 在 32,768 个 token 上按 KV 头、通道计算一次 `max(abs(V)) / 127`，以 BF16 保存。每层每个 rank 为 [2,128]，共 24,576 个数。预先固定整张表。测试时不读题目来选择尺度。原 KV 格式与 K 尺度保留。

[整模对照](value_live.py)只在独立进程的原校准位置替换这张表，确认原张量地址保持不变，运行前后在两边 rank 核对 K 和 V 的逐层摘要。组内测C8 的 BF16 PV 与分层 INT8 PV。另取主比较同题的两臂作为原尺度组。只有同标定下的两种 PV 是同引擎成对切换。两种标定跨进程，存在整模自身的波动。标定同时作用于 Prefill、Decode，不能单独归因于 Prefill 的某一处。

按题统计严格匹配和词级 F1。重抽样时 SQuAD 按文章成组，HotpotQA 按题抽取。总分先分别算两个来源的均值再等权平均，每次抽样也各占一半。

## 为什么跨进程不能只归因给 V

在第 00、07 组的两次独立启动中，两个 rank 各 48 层的开发集 V 尺度摘要全部一致。进程间比较原有 K 和原有 V 的摘要，各有 46 层不同，完全一致的层索引为 0、1。原 C8 会在每次进程启动时根据一次校准推理重新计算尺度。相同的输入 token 摘要不足以保证每一层校准时的激活逐位相等。这里的摘要只表明是否一致，不能反推出数值变化大小或变动原因。

`value_model_audit.py` 会列出相对于第 00 组发生变化的层，复核替换后的 V 逐层相同，以及每个进程内部从启动到结束 K、V 逐位相同。额外使用 `--require-initial-match` 可以复现跨进程原始尺度严格相等检查的失败。跨进程只用作描述，不能作为单独替换 V 的因果证据。同进程更换 PV 时两边的尺度来自同一张表。

## 复跑用的输入

在[实机手册](RUNBOOK.md)、[分层对照](MIXED.md)、[短答案对照](SHORT_QA.md)相同会话完成基础数据准备。这里复用 `three`、`six`、`middle` 与 `bfs`、`mx`。分数交接对照使用早期三页工作区的偏移，V 重标定使用当前分层版的偏移。二者分别生成目录。`stage_three_controls.py` 会核对旧提交 `e776c75` 的 `center_runtime.py` 摘要。固定旧三页版 16K 二进制与开发集目录如下。更换输入、权重、设备、底层实现后需另外建立一套可比材料。

```bash
run_three="$out/three_controls"
python3 -B stage_three_controls.py "$run_three"
old_middle="$project/reports/quant-attention-resume-pv-1a1qrg4u"
dev_capture="$project/reports/quant-attention-resume-attn-0d5is_4x/c8-decode-host-compat-v2/w8a8/paired"
dev_panel="$project/reports/quant-attention-resume-pv-k1puv_9n/$R/report.json"
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
mkdir -m 700 "$out/value_trial"
docker run --rm --runtime=runc --network none --pull=never --ipc=private --cpus 3 \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/src:ro" -v "$dev_capture:/devdata:ro" -v "$dev_panel:/reference.json:ro" \
  -v "$out/value_trial:/out" -w /src --entrypoint /usr/bin/env "$image" \
  python3 -B prepare_v_scale.py /devdata /reference.json /out/dev_scale.json
qb=()
raw=()
hand=()
cal=()
for n in 0 7 8 15; do
    k=$(printf '%02d' "$n")
    opt=(--board "$board" --no-expand --rounds 0 --natural --longbench "$data_short/block$k.json")
    run_case "handoff_$k" "$run_three/score_control.py" "$three" --mid "$old_middle" "${opt[@]}"
    run_case "value_$k" "$run_short/value_live.py" "$out/value_trial/dev_scale.json" primary \
      "$three" "$six" --mid "$middle" "${opt[@]}"
    qb+=("${bfs[$n]}")
    raw+=("${mx[$n]}")
    hand+=("$(field PAIRED "handoff_$k")/c8-result.json")
    cal+=("$(field PAIRED "value_$k")/c8-result.json")
done
python3 -B score_audit.py --out "$out/score/factorial.json" --manifest "$data_short/manifest.json" \
    --pv "${hand[@]}" --bf "${qb[@]}"
python3 -B value_model_audit.py --out "$out/value_model.json" --manifest "$data_short/manifest.json" \
    --mixed "${raw[@]}" --cal "${cal[@]}" --bf "${qb[@]}"
```

两类脚本都使用断言，保持 Python 的常规检查开启。聚合证据不含回答原文、开发集激活或 V 尺度文件。独立调用 `python3 -B score_audit.py` 和 `python3 -B value_model_audit.py` 可在本地复算汇总。

## 只固定 V 标定的实测

[四组短答](diagnostics/value_model.json)分别用常规启动和只替换 V 表的启动。每个格子是 128 道短答的严格匹配题数与词级 F1。K 沿用各进程自己的启动标定。

| 方案 | SQuAD | HotpotQA |
|---|---:|---:|
| 原标定，C8 | 75 / 74.54% | 64 / 62.15% |
| 原标定，分层 PV | 77 / 74.75% | 64 / 62.40% |
| 开发集 V，C8 | 76 / 75.63% | 65 / 62.44% |
| 开发集 V，分层 PV | 77 / 76.52% | 63 / 61.17% |

这组输入上，没有观察到只替换 V 表就能稳定恢复两个题库的成绩。分层 PV 对应的严格匹配题数一个不变，另一个少一题。跨进程的 K 表并没有完全固定，这个差不能归到 V 本身。使用开发集 V 表的同一进程内，分层 PV 比 C8 少答对一题，73,728 份逐层张量最大 L2 为 0.7241%，全部通过。判断整体任务表现时，以[同时固定 K 和 V](W8A8.md)的复测为准。

## 放宽长段分数精度的实测

[同进程四路交叉](diagnostics/score/factorial.json)只在 24K、32K 两段改变 QK 输出交接。两份题库各 128 题。得分列为严格匹配题数与词级 F1，时延列是全部 256 题的 Prefill 中位数。

| 长段分数 | PV 算法 | SQuAD | HotpotQA | Prefill |
|---|---|---:|---:|---:|
| INT8 | C8 浮点 PV | 78 / 74.43% | 61 / 60.18% | 1,723.46 ms |
| FP16 | C8 浮点 PV | 76 / 75.22% | 62 / 60.45% | 1,740.86 ms |
| INT8 | 固定三页 INT8 PV | 78 / 77.17% | 61 / 60.01% | 1,599.31 ms |
| FP16 | 固定三页 INT8 PV | 74 / 74.59% | 60 / 59.42% | 1,610.23 ms |

换成 FP16 交接后，浮点 PV 一侧多耗时 17.39 ms，严格匹配从 139 题降到 138 题，差值的配对 95% 区间为 [−3.34, +2.64] 个百分点。固定三页一侧多耗时 10.92 ms，严格匹配从 139 题降到 134 题，区间为 [−5.06, +1.17] 个百分点。计算用未取整时延。这组题不支持为了短答精度而换成长段 FP16 交接。主方案保留原交接，并在新问题上单独核对静态标定的分层版本。
