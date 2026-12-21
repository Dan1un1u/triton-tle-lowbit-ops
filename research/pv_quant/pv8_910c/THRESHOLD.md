# 只改历史页 P 的取整阈值

按页交替阈值能用约三页版的时间，把四组输入中的最大偏差从 1.0186% 降到 0.8810%。原来的分层版在同场的最大偏差为 0.9052%。两者平均只差 0.055 ms，分层版反而在 239 / 384 份上更快。这里先检验取整对实现和误差的影响。它能否替代分层派发，要看完整请求的逐层结果、自由生成和同场时延。

## 固定近端三页，比较三种取整

延续[开发输入的舍入试验](ROUNDING.md)，改动一处编译期逻辑和相应的独立 PyTorch 实现。先算半精度指数 e，再对半精度的 e − s 向下取整并饱和到有符号 INT8。固定版始终取 s=127.5。按键版在 512 列内交错使用 127.5 和 127.4375。按页版在相邻的 512 键分组间交替。选择只看逻辑位置，历史 V 中心、权重零点、近三页的两个字节、分母和回退都保持原样。

| 真实 32K 尾块，384 份 | 平均 ms | 相对冻结 C8 | 全局 L2 | 最高 L2 | 超线份数 |
|---|---:|---:|---:|---:|---:|
| 冻结 C8，BF16 PV | 9.946 | 1.000× | 0 | 0 | 0 |
| 固定三页 | 8.538 | 1.165× | 0.4811% | 1.0186% | 1 |
| 逐键交替，三页 | 8.806 | 1.129× | 0.4537% | 0.8459% | 0 |
| 逐页交替，三页 | 8.567 | 1.161× | 0.4575% | 0.8810% | 0 |
| 固定六页 | 8.837 | 1.125× | 0.4473% | 0.9052% | 0 |
| 按层选三页或六页 | 8.623 | 1.153× | 0.4558% | 0.9052% | 0 |

与[原边界](BOUNDARY.md)相同，8,192 个新查询，32,768 个总 KV，从本块写页到输出，计入准备与回退。7 路同 die 交错各测 14 轮，另两路为 CANN 和早期探针。分层版按既定层名单提取结果。每层、每个 TP rank 为一份，取各自时延中位数再平均。对照数据在[逐份回放](diagnostics/phase)。四篇输入包括用于设计取整的长文、已知异常样本和峰值样本。

- 将原三页结果逐份配对，按键版有 347 份偏差变小，按页版有 336 份偏差变小。两版触发重算的位图都与原三页版逐位相同。原来 1.0186% 的层 43、rank 0 在按键和按页下分别为 0.8346% 和 0.8482%，原分层版为 0.7934%。
- 按页相对分层版有 145 份的时延中位数较短，按全部配对轮数为 2,816 / 5,376。按页降低的是选用六页的开销，无法保证每层都更快。
- 在另一组归档输入中，对两份 TP 张量各做 60 对图回放并独立重算。三种实现的 PyTorch 同合同全量相对 L2 最大为 0.0855%。rank 0 的主核时延，固定版 8.059 ms、按键 8.317 ms、按页 8.055 ms。Vector 计算分别为 7.424、7.688、7.425 ms。按键要用向量操作数，按页可以继续使用标量加法。计数器有重叠，不能用两列之差做瓶颈归因。见[原始对照](diagnostics/phase/second_layer.json)。

## 复现

本地运行 `python3 -B threshold_audit.py`。实机先按[手册](RUNBOOK.md)、[分层配置](MIXED.md)与[边界实验](BOUNDARY.md)准备变量。d3 是固定三页代码，three 是该版本已编译的 32K 运行目录。生成器只写新目录。

```bash
for mode in page key; do
    python3 -B threshold_variant.py "$d3" "$mode" "$out/$mode"
    run_case "phase_$mode" "$out/$mode/run.py" --board "$board" --rounds 60 --profile --future-test
    work=$(field REPLAY "phase_$mode")
    run_case "ref_$mode" "$out/$mode/verify.py" "$work" --threads 6
done
python3 -B threshold_replay.py "$out/phase"
for i in 0 1 2 3; do
    label=${names[$i]}
    panel="$project/reports/quant-attention-resume-attn-${inputs[$i]}/c8-decode-host-compat-v2/w8a8/paired"
    run_case "phase_$label" "$out/phase/boundary.py" --board "$board" --layers 48 --rounds 14 \
        --panel "$panel" --probe "$probe" --three "$three" --six "$six" \
        --key3 "$(field REPLAY phase_key)" --page3 "$(field REPLAY phase_page)"
    work=$(field REPLAY "phase_$label")
    python3 -B "$out/phase/boundary_audit.py" --name "$label" \
        --build "$work/$R/report.json" "$panel/c8-result.json"
done
```

在独立目录生成对应的单层摘要时，给 `threshold_audit.py` 传入 `--folder "$out/phase/diagnostics/phase"`，再给 `--graph` 和 `--cpu` 各三个文件，顺序均为原始三页、按键、按页。分别取图回放的 report.json 与 verify 输出的合并指标。原始三页也要使用相同的 60 轮、性能分析与因果检查。

## 接入整模后的结果

用固定三页的派发方式，在 24K、32K 改用按页交替取整。16K 沿用该版的原二进制。页表、缓存和首个 8K 不变。实际执行的镜像、权重、板卡、SwiGLU 与 Decode 配置同[分层测试](MIXED.md)。计时与答题分别进行。

| 固定轨迹，16 对 | 冻结 C8，ms | 按页交替，ms | 比值 | 配对净省中位数，ms | 更快轮数 |
|---|---:|---:|---:|---:|---:|
| Prefill | 1,715.06 | 1,590.49 | 1.078× | 124.52 | 16 |
| Decode | 995.08 | 996.85 | 0.998× | 0.03 | 8 |
| 整请求 | 2,713.87 | 2,590.04 | 1.048× | 124.27 | 16 |

在 387 道长文的实际自由生成中，387 道的 Prefill 都更快，383 道的整请求更快。冻结 C8 和按页交替分别答对 116、117 题。后者新增答对 14 题、错失 13 题，正确率变化 +0.26 个百分点，配对 95% 区间 [−2.33, +2.84]。同一批原始 BF16 答对 125 题。与 BF16 的差为 −2.07 个百分点，区间 [−4.65, +0.52]。未能从回答中提取选项的题数分别为 50、49 和 28。

| 上下文 | 份数 | 相对 C8 合并 L2 | 最大 L2 |
|---|---:|---:|---:|
| 16K | 37,152 | 0.3701% | 0.7081% |
| 24K | 37,152 | 0.3862% | 0.8951% |
| 32K | 37,152 | 0.4023% | 0.8811% |
| 合计 | 111,456 | 0.3868% | 0.8951% |

计算这些偏差时以浮点 PV 驱动下一层。全套中一处回退标记不同，出现在 24K 的第 2 层 rank 1。对两边都用合并掩码重放，实际输出分别与强制重放逐位一致，保留了这份相对 L2 为 0.4022% 的数据。见[公开逐层表](diagnostics/phase_live/downstream_layers.csv.gz)、[配对计时](diagnostics/phase_live/model.csv)与[答题摘要](diagnostics/phase_live/downstream.csv)。

按页交替是可用的简化候选，省去了按层选择的过程。用各自对照的配对净省估计，较分层版多省约 6 ms Prefill。两次整模独立启动，不能由此断言它同场一定比按层版本快。它已通过首次长文和单层 PyTorch 核对，尚未复现分层版的全部双向传播和逐层 PyTorch 检查。

## 复跑整模

使用前述 `phase_page` 的结果和[分数精度对照](CONTROLS.md)中三页版本配套的 `old_middle`。按[长文复跑说明](RUNBOOK.md)准备同一批 `manifest` 和 `bf16` 输出目录。

```bash
phase=( "$out/page/live.py" "$(field REPLAY phase_page)" --mid "$old_middle"
        --board "$board" --no-expand )
run_case page_timing "${phase[@]}" --rounds 16
pv=()
for input in "$out"/lb32/block*.json; do
    label="piece_$(basename "$input" .json)"
    run_case "$label" "${phase[@]}" --rounds 0 --natural --longbench "$input"
    pv+=("$(field PAIRED "$label")/c8-result.json")
done
python3 -B page_audit.py --out "$out/page_evidence" \
    --time "$(field PAIRED page_timing)/c8-result.json" --manifest "$manifest" \
    --bf16 "$bf16/bf16.json" --tasks "${pv[@]}"
```

离线复核已附证据可执行 `python3 -B page_audit.py`。
