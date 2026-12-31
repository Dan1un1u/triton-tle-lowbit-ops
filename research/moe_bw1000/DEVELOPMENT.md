# BW1000 MoE 研究进度与实机接续

**评测分两步。** 开发中固定使用 16 道题和同题原生 W8A8 答案，先用[轻量检查](M260_REPLAY.md#6开发题集和验证题集)找出退化的具体任务。只在有稳定收益、数值通过、候选锁定后做正式验证。任何参加过调参的题目都不计入新的独立验证集。

**新候选请以 [M260](M260_REPLAY.md) 为起点。** 第五组 384 题对官方 BF16 达到 2.1313×。本目录与正式交接分支分开。旧程序可以复跑历史研究，无法替代当前的双投影写回与驻留配置。

|要改的环节|开发入口|回归时核对|
|---|---|---|
|Router、TopK、专家任务|[选路](ffn_top8.hip)、[路由核验](ffn_selection.py)|八路稳定次序、权重、专家内排列、逆排列与任务尾部|
|Gate/Up 与激活|[计算](ffn_width.py)、[发射](ffn_issue_live.py)|2112 字节输入行距、BF16 乘积、激活行峰及实际写回指令|
|SwiGLU 输入 Down 前的整行定标|[动态编码](ffn_step_device.py)、[加载检查](ffn_encoder_live.py)|每行 768 通道、单行尺度、所有 INT8 码和异常分支|
|Down、归并及下一层|[分块](ffn_scaled.py)、[发射](ffn_duet_live.py)、[并发配额](ffn_budget.py)|16×64 权重、188 次跨层、4 次末层调用及每核的实际 LDS|
|Decode|[投影与尾部绑定](ffn_product_link.py)、[图核验](tally.py)|Gate 13、Tail 164 各 6096 次，完整 127 次图重放|

先在一张卡执行复跑步骤的开发段，以 M260 和 S296 各自的代码身份建立证据。为改动后的候选建立新的算子验证记录，保留此前记录。只改 Prefill 时，优先固定同一个 Decode 图，分开报告 Prefill、Decode 和整请求。若图、权重布局或算子改变，在同一张卡重跑完整部署。后续方法需要新的留出题做首次验收。

## M183 至 M251 的历史复跑

[已完成自然生成验证的 M183](M183_RESULTS.md) · [S296 交接](../bw1000_pv/S296_HANDOFF.md) · [数据流](DATAFLOW.md) · [复跑准备](RUNBOOK.md) · [实验台账](EXPERIMENTS.md)

**M183 通过两组各 384 题的自然生成验证。M243 在 16 题开发对照中进一步加快 Prefill。** 以下只针对 Qwen3-30B-A3B-Instruct-2507、单张 BW1000、TP=1、并发 1、32,768 输入、128 输出、8,192 分块、禁前缀缓存、FULL_DECODE_ONLY。每题 127 次 Decode 图重放。S296 底座固定为 `bb1be271`，核对 `pack4_kn`、Gate 87、`flip8`、`dpp16`、`guard43` 和 hidden、router、tail。所有开发对照保留原 Attention。

## 历史测量及其适用范围

|场景|对照|候选|当前证据|
|---|---|---|---|
|独立第 4 组 384 题，自然生成|官方 AITER BF16 6096.94 ms，S296 3008.80 ms|M183 2874.04 ms，2.1214×|相对 S296 省 134.76 ms，384 个序列相同。原生 W8A8 答对 195 题，S296 和 M183 各 198 题|
|原 384 题，自然生成|官方 AITER BF16 6151.53 ms，S296 3044.72 ms|M183 2915.60 ms，2.1099×|两组的连续分块重采样区间下端均高于 2.10×。详见[正式评测](M183_RESULTS.md)|
|16 轮固定轨迹|S296 2114.66 / 914.46 / 3032.91 ms|M235 1976.15 / 910.06 / 2890.02 ms|[按 Prefill、Decode、整请求列示](evidence/m235ab.json)。投影在计时外逐位核对 192 处。固定轨迹不用于判断任务得分|
|16 题，每档两次自然生成，同一 Decode 图|M235 1980.08 / 905.89 / 2889.54 ms|M243 1974.68 / 905.87 / 2884.11 ms|[128 次请求时钟](evidence/m243-clocks.json)，另采 12 条时间线，完整输出匹配，详见[实验台账](EXPERIMENTS.md)|
|四处真实路由，Router 投影至归并|厂商 FP16 4041.69 µs|M243 2315.92 µs，1.745×|[M243](evidence/m243op-op.json) 与同一套输入的 [M235](evidence/m243base-op.json) 分进程运行。跨进程差值 31.17 µs 不直接折算整模|
|外部 FP16 的独立 SwiGLU|厂商 FP16 278.09 µs|M244 244.76 µs，1.136×|[单独实测](evidence/m244-op.json)。保持 288 MiB 接口，计入定标、INT8 舍入和恢复。距离 1.20× 还差 13.02 µs|

M243 在外部 FP16 路由至归并的最坏同合同相对 L2 为 0.00393%，内部归并为 0.00144%。M244 的最坏同合同相对 L2 为 0.008865%。同一组激活对未量化的 FP16 输出仍有约 2.09% 至 4.16% 的偏差，这个指标特指量化本身。实际模型中 SwiGLU 已融合进 Gate/Up，保留 BF16 乘积交给整行编码器。不能把任一独立 SwiGLU 时间直接加入模型分解。

## 从 M183 开始，逐一看各项改动

在 16 个开发请求上，每项只改一侧，保持相同 Decode 图。各行都以题为配对单位，先在每题内部平均两次重复。下表的时间单位均为 ms。加速归因以同一行内的差值为准。

|相邻实现|Prefill 净省及 95% 区间|另行采集的目标节点净省|整请求净省及 95% 区间|
|---|---:|---:|---:|
|M183 → [M197](evidence/m197.json)，Gate 双槽发布|6.74 [6.40, 7.12]|6.47|6.14 [4.58, 7.34]|
|M197 → [M224](evidence/m224.json)，Down 五槽预取|3.22 [2.77, 3.76]|3.17|3.15 [1.47, 5.00]|
|M224 → [M235](evidence/m235.json)，整行精确编码|2.06 [1.69, 2.45]|1.78|1.76 [0.42, 3.17]|
|M235 → [M243](evidence/m243.json)，成对写回、倒数和短专家调度|5.40 [5.11, 5.72]|Gate 4.86，Down 0.77|5.43 [5.12, 5.77]|

[M235 设备时间与字节模型](evidence/m235-budget.json)显示，含相邻归一化的 MoE 约占 Prefill 的 22.52%、Decode 的 27.31%、整请求的 24.00%。后两项没有把共享 hidden 处理全部记到 MoE。整模时钟、设备轨迹及计数器分开采集。

|M235 阶段|设备时间 ms|可优化的对象|
|---|---:|---|
|Post RMSNorm|27.37|每层的整行读写、定标和带步长输出|
|Router、TopK、排列|10.63、2.80、3.38|同分次序、专家布局及稀疏任务描述符|
|Gate/Up 与 SwiGLU|196.13|主循环和短专家预取、激活发布、负倒数修正|
|整行编码|24.33|原始 96 MiB BF16 产品不能在只有 128 列时就确定 768 列的动态尺度|
|Down|115.34|整行尺度允许一次 INT32 累加后再恢复，短专家用单独预取距离|
|八路归并与下一层归一化|65.03|188 次联合执行和四次末层归并，区分逆排列、读带宽及归约|
|Decode 路由与归一化、Gate、Tail|30.05、138.76、79.70|每步每层 Gate 和 Down 依次需要 24、12 MiB 权重，不能把局部读取次数直接折算成 HBM 流量|

## 已实测和待核对的增量

1. **M243 的增量主要来自 Gate。** [同图四组干预](evidence/m243.json)中，Gate 单独省 4.68 ms，Down 单独省 0.71 ms，同时更改省 5.40 ms，交互项接近零。保留 `both4` 和 `only64`。同场的[初始双图对照](evidence/m243nat.json)用 M235，对应的整请求 2895.43 ms 仅适用于该对照。
2. **减少并发能否降低访存竞争。** [M246](evidence/m246-op.json) 在同一机器码上只改变动态 LDS 请求量。联合归并从 341.51 降到 310.61 µs，编码从 127.24 降到 120.71 µs。Post RMSNorm 两种启动顺序的差值分别约 2.64 和 14.11 µs，先列为不确定。M251 必须用真实请求单独验证。驱动允许的驻留上限和时间加权的活跃 wave 数是两个指标。

## 无设备复核

在包含本文的研究检出根目录，用 Python 3.10 或更高版本执行。最后一条命令需要 ReportLab 和支持简体中文的两个 TrueType 字体文件，输出至本地工作区。

~~~bash
m=research/moe_bw1000
python3 -B "$m/research_check.py" --prefix m183r
python3 -B "$m/development_limits.py"
python3 -B "$m/grid_audit.py" verify m243
python3 -B "$m/progress_figure.py" "$OUT/BW1000-MoE-evidence.pdf" --font "$FACE" --bold "$BOLD"
~~~

## 真机开发复跑

[原有流程](RUNBOOK.md)完成选空闲卡、创建私有目录和 `bridge-fixed` 后继续。以下入口使用含本文件的干净研究检出，按步骤执行，每一组都使用同一张物理卡。两组之间允许换卡，换卡须为该次 A/B 重新生成同卡 S296 和输入。命令中的标签仅用于区分实验，不写死设备、镜像、个人目录或二进制。

~~~bash
trial_moe() {
    local kind=$1 prefix=$2 step=$3
    shift 3
    python3 -B "$study/$m/development_runs.py" "$kind" "$step" \
        --ref-src "$src" --reference "$job" --workspace "$root" --gpu "$gpu" \
        --cases "$cases" --prefix "$prefix" "$@"
}
trial_moe projection proj- proof --print-only
trial_moe projection proj- capture
trial_moe projection proj- proof
trial_moe projection proj- measure
trial_moe projection proj- collect
~~~

先看 `$root/proj-.json` 的 `stats.prefill_s.effects`。0、1、2、3 分别是 M235、只改 Gate、只改 Down 和同时改动。检查 `total`、`gate`、`down`、`down_after_gate`、`gate_after_down`、`interaction`，再核查相应 `trace.mean_saved_ms`。同一张 Decode 图上切换 Prefill，不把额外的 12 次带时间线重放混进时延。**另一个文件 `proj-nat.json` 的直接对照是 S296 与 M235，不能给 M243 署名。**

选择投影之后，用同一组实机输入验证并发上限。下面用 M243 演示，若只有 Gate 有效，三条命令统一使用 `--capacity-control gate`。还支持 `down` 和 `M235`。换卡或重新采样时先执行 `trial_moe capacity cap- capture`，随后去掉 `--inputs`。

~~~bash
trial_moe capacity cap- proof --inputs "$root/jobs/proj-capture/moe-input" --capacity-control M243
trial_moe capacity cap- measure --capacity-control M243
trial_moe capacity cap- collect --capacity-control M243
~~~

`cap-.json` 为 0 原启动参数、1 仅限制联合归并、2 再限制 Post RMSNorm、3 再限制编码。三个改动依次只改变动态 LDS。核对 188、192、192 次对应发射记录和原始程序摘要。不同候选可能共用同一个 ELF，需要连同启动资源核对。直接对照 `cap-nat.json` 是 S296 与完整 3 号组合。要把子集单独作为正式研究候选，需要重新走 `moe_runs.py` 的 proof、counters、fixed、screen、witness 和 single，不能将交叉测量当作正式验收。

若只在取数时断开，先查看该轮目录是否有完整结束标识。文件齐全且校验通过时只运行 collect。历史任务也可直接以 `grid_review.py JOB BASE_PROOF CANDIDATE_PROOF NEW_REPORT` 和 `tally.py JOB NEW_SUMMARY` 复核投影组。并发组省略 CANDIDATE_PROOF。已有文件一律保留。若任何一次实机运行未完成，保存不完整记录，换用独立的新前缀重建相应对照。全程不传回原始题目、输入张量和生成 token。

[评估规约](PROTOCOL.md)的原题 384 题用于复现，新的第 5 组 384 题只在通过上述测试、锁定唯一候选后使用。开发入口不接受独立题路径或正式注册。M183 及之前已经使用的题组都不能再次宣称为新样本。
