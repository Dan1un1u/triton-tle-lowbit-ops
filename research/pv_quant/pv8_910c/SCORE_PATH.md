# 分清原缓存、分数交接和 PV 的误差

第 6 层 rank 0 上，冻结 C8 对同层量化前的 QKV 参考已经有 **27.3562%** 偏差。保持冻结 QK、缓存与输入不变，替换 PV 后这份张量的新增偏差为 **0.3960%**。第 36 层 rank 1 恰好相反，冻结 C8 的偏差较小，PV 的新增偏差更大。若只报告一个 L2 数字，很容易把两个问题混在一起。

## 固定同一份尾块输入

采用[第四组抓取](BOUNDARY.md)的 BF16 Q、K、V、原始 INT8 缓存、尺度和同层 C8 输出。两层都是 32K 请求的最后 8K 个查询，每份完整输出形状为 [8192,16,128]。以下各行仅改变数值路径，不重跑下一层。单份完整输出为 16,777,216 个数。

- 前两列是同一输入的两个异常点，各重算全部查询位置和 16 个头。第三列在 48 层两个 rank 的每份张量上等距选取 192 个查询位置并保留全部头。用所有差值平方和除以相应参考平方和，再开方。
- 第一张表所有分母都用该层量化前的 BF16 Q、K、V，转 FP32 完成 QK、因果 Softmax、PV。输入取自当前 W8A8 模型。这里没有重跑另一套 BF16 权重的模型。
- 使用设备写入的实际 Q/K 整数码与尺度。点积按可精确表示的整数范围用 FP32 模拟。两种分数交接都从同一个 INT8 点积开始。固定原始重算位图，拒绝的块保留未压窄的分数。非设备行均用 FP32 做 Softmax 与 PV，便于隔离上游变量。

| 路径，对同层未量化 QKV 的相对 L2 | 层 6，rank 0 | 层 36，rank 1 | 96 份抽样合并 |
|---|---:|---:|---:|
| 仅 V 换成现有缓存的恢复值 | 23.4741% | 1.1128% | 5.2237% |
| 仅 V 按原尺度舍入，放开码值范围 | 1.3460% | 0.7219% | 1.9060% |
| 仅 K 换成缓存恢复值 | 10.6161% | 2.5294% | 4.3555% |
| 原 QK 整数点积，保留完整分数，V 用原值 | 10.7207% | 3.5522% | 4.8098% |
| 再换成现有 V 缓存 | 26.9983% | 3.7249% | 7.3342% |
| 同上，QK 按 FP16 交接 | 26.9984% | 3.7271% | 7.3368% |
| 同上，按 INT8 交接，步长 1024 | 27.3564% | 7.6463% | 9.1899% |
| 实机冻结 C8 输出 | 27.3562% | 7.6507% | 9.1946% |

放开 V 码值范围只用于观察饱和的影响，不满足单字节缓存合同。码数为一份 32K 张量的 8,388,608 个元素。两处实际超范围的 V 码分别有 5,051、6,424 个。**超范围的个数相近，传导到输出的影响却相差很大。** 点积、Softmax 和 V 相互作用，表内各项不能相加。

| 成对差异，分母随行改变 | 层 6，rank 0 | 层 36，rank 1 | 96 份抽样合并 |
|---|---:|---:|---:|
| V 饱和相对 V 不限码值，保持原浮点 QK | 23.4301% | 0.8483% | 4.8619% |
| FP16 分数相对完整整数点积分数，保持已量化 QKV | 0.1157% | 0.1268% | 0.1291% |
| INT8 分数相对完整整数点积分数，保持已量化 QKV | 4.9743% | 6.7281% | 5.6308% |
| INT8 分数仅放开截断，基准为不限码值的同一步长 | 0 | 0 | 0.2117% |
| INT8 交接模拟相对实机冻结 C8 | 0.2670% | 0.2529% | 0.2616% |
| 实机分层 PV 相对实机冻结 C8 | 0.3960% | 0.9052% | — |

两份全量重算各涉及 3,758,161,920 个有效分数。步长 1024 时，两份都没有超范围的分数，仍存在舍入偏差。步长改成 512，分别出现 19,766、19,207 个超范围分数。96 份抽样中有效分数共 8,452,462,534 个，步长 1024、512、256 分别截断 361、167,030、63,483,384 个。对应原始 QKV 的全局 L2 为 9.1899%、11.2172%、30.3322%。直接减小步长没有在这批输入上取得整体收益。

这项实验没有修改 C8 的分数尺度和 V 定标。对 PV 的判断用第二张表最后一行，对使用者关心的答题质量另做自然生成。这里的 CPU 对照没有设备加速比含义。

## V 的偏差是否来自开头两个位置

保持浮点 QK，仅改变 V。前两列是同一个峰值请求上的全量检查，第三列是上面的 96 份抽样。每格均为输出相对同层未量化 QKV 的 L2 偏差。

| V 方案 | 层 6，rank 0 | 层 36，rank 1 | 96 份抽样合并 |
|---|---:|---:|---:|
| 原 INT8 缓存 | 23.4741% | 1.1128% | 5.2237% |
| 仅开头两个 V 使用未量化值 | 23.4480% | 0.9877% | 4.9111% |
| 开头 128 个 V 使用未量化值 | 23.4465% | 0.9802% | 4.9074% |
| V 逐通道尺度统一乘 2 再量化 | 4.4431% | 1.2961% | 3.2897% |
| V 逐通道尺度统一乘 4 再量化 | 4.4080% | 2.5116% | 5.0223% |
| 用独立开发长文生成 V 尺度 | 2.4989% | 0.7543% | 2.1125% |
| 逐通道取原尺度与开发尺度的较大值 | 2.5000% | 0.7583% | 2.1728% |

第 6 层有 5,051 个 V 码饱和，前两个位置没有，前 128 个位置只有 40 个。保留原始前缀无法解决这一层的问题。保护开头两列 **P 的权重贡献** 仍有必要，它针对另一个误差来源。增大所有 V 尺度能减少饱和，也会增大步长。第 36 层乘 2 后超范围的码已经清零，输出偏差反而变大。

### 用独立的开发长文校准 V

现用 `c8_vllm_overlay.py` 的 `Cache.finalize_prefill` 在首次校准时取输入在 token 轴上的绝对值峰值，除以 127 并转成 BF16。每层、每个 rank 的 K 和 V 各有 [2,128] 个值，此后复用。这里单独改 V。使用[原来确定三页或六页的那篇长文](MIXED.md)的 32K V，按相同方式生成静态尺度，每个层与 rank 仅用一张表。该文章由排除在长文测试之外的短文构成。没有按当前请求或当前得分选尺度。涉及的开发输入和峰值长文均参与过前面的诊断，不构成新盲测。

按现有分数交接重算，即继续用 INT8 QK、步长 1024、原 K 和 Q。只替换 V 的校准表，96 份抽样中有 84 份更接近原浮点参考，全局相对 L2 从 9.1899% 到 7.6613%。第 6 层全量从 27.3564% 降到 12.2370%，即便 V 恢复成未量化值也仍有 11.5982%。第 36 层从 7.6463% 到 7.6045%。这项对照无法评估端到端的精度或时延，后续要另做两种尺度各自的同引擎比较。

还发现，开发输入与峰值输入两次抓取使用同一套校准 token，但并非同一引擎。初次核对要求两次的 V 尺度逐位相同，断言失败。按各自保存的实机证据复核，24,576 个 V 尺度中有 18,782 个不同。不能把两次进程的变化直接归给一个数值开关。离线重算要求每组尺度分别和该次抓取的指纹逐位匹配，并固定峰值输入和原始分数再替换 V。尺度变化的具体原因没有从上述对照中确定。

## 复现和核对

进入研究分支本目录，运行 `python3 -B score_path_audit.py`、`python3 -B prefix_audit.py` 和 `python3 -B value_audit.py`。前者核实每个张量的输入、有效分数计数、回退与饱和，并与[早先全量重算](diagnostics/peak/torch.csv)内 C8 的差值平方和及分母相互核对。另外两项核对相同计算的平方和与两份独立输入的来源。

要重新计算，按[手册](RUNBOOK.md)设置 project、out，在有原始抓取的主机执行。仅需 CPU 和已归档的输入文件。命令中的板号依赖于输入归档，无需挂载 NPU。

```bash
panel="$project/reports/quant-attention-resume-attn-fqglpdyu/c8-decode-host-compat-v2/w8a8/paired"
dev="$project/reports/quant-attention-resume-attn-0d5is_4x/c8-decode-host-compat-v2/w8a8/paired"
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
python3 -B prefix_control.py "$out/value"
python3 -B value_control.py "$out/static"
mkdir "$out/offline"
for mode in all stress; do
    for variant in score prefix calibration; do
        src=$PWD
        script=score_path.py
        key=$mode
        workers=8
        threads=4
        if [[ "$variant" == prefix ]]; then
            src="$out/value"
            script=prefix_probe.py
            key="pre_$mode"
            workers=6
        fi
        if [[ "$variant" == calibration ]]; then
            src="$out/static"
            script=value_probe.py
            key="value_$mode"
            workers=6
        fi
        if [[ "$mode" == stress ]]; then workers=2; threads=6; fi
        docker run --rm --network none --pull=never --runtime=runc --ipc=private \
            --shm-size=1g --cpus "$((workers * threads))" -e PYTHONDONTWRITEBYTECODE=1 \
            -e OMP_NUM_THREADS="$threads" -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
            -v "$src:/study:ro" -v "$out/offline:/out:rw" -v "$panel:/data:ro" \
            -v "$dev:/devcase:ro" -v "$PWD/diagnostics/boundary/articles.json:/devref.json:ro" \
            -v "$PWD/diagnostics/boundary/peak.json:/peak.json:ro" \
            -v "$PWD/diagnostics/repair/peak.json:/repair.json:ro" \
            -w /study --entrypoint /usr/bin/env "$image" python3 -B -u "$script" \
            /peak.json /repair.json /data "/out/$key.json" \
            --mode "$mode" --workers "$workers" --threads "$threads"
    done
done
python3 -B score_path_audit.py --folder "$out/offline"
python3 -B prefix_audit.py --folder "$out/offline"
python3 -B value_audit.py --folder "$out/offline"
```

CPU 分析与正式设备计时分开。全量两例包含样本行，不能当成额外独立样本。
