# 海光 BW1000 MoE 专项

基于 `a0d5d0cb` 的研究分支 `research/moe-bw1000`。生产源码固定为 `bb1be271`，直接运行交接提交的推理文件会混入其他试验改动。冻结版本、标签、main 均保持原样。

目标是在 32,768 输入、128 输出、单卡 TP=1、并发 1、8,192 分块、禁前缀复用、FULL_DECODE_ONLY、实际 127 次图重放下，比同场官方 AITER BF16 快 2.10 倍。保留 guard43、flip8、pack4_kn、Gate 87、dpp16、O rows、hidden/router/tail 三项 Decode 融合。精度基准为原生 W8A8。

历史独立验收均值 BF16 6.122981 s、S296 3.051179 s，对应预算 2.915705 s，需省 135.47 ms。目标会随同场 BF16 变化。已经用过的筛选题与两套预留题不再用作独立验证。

先看[实验台账](EXPERIMENTS.md)、[研究问题](CHALLENGES.md)和[复跑步骤](RUNBOOK.md)。

## 同卡复现

GPU 入口透过本次选出的空闲设备启动，不在脚本里固定编号。已从独立的干净源码重编。已通过 32K 尾块完整 Attention、48 层的 Q 与缓存页对照、翻页和 Gate 87 的 127 步验证。第 47 层 32K 尾块为 26.9970 → 10.9606 ms。未开 `hidden/router/tail` 的初始固定轨迹是前置控制，不参与晋级比较。

图诊断若启用 `--trace-decode`，会选择从 `decode_bridge.PageWorker` 派生的临时观测类 `ffn_collect.PageWorker`，在计时实验中禁止使用。独立留出题组编号 v3、v4，使用前需要锁定候选程序和评估规则。

### 首轮 S296 对照

实测见[运行回执](evidence/m00-runtime.json)和[时间线](evidence/m00-trace.json)。每组 16 轮固定轨迹，表内均为不带 profiler 的中位数，单位为 ms。前置组刻意不计为正式基线。独立 384 题使用自然生成均值，不能与此表横算加速比。

|配置|Prefill|Decode|整请求|
|---|---:|---:|---:|
|前置 fixed|2110.83|968.74|3083.43|
|完整 bridge-fixed|2110.90|907.53|3022.21|

192 次 pack4_kn 调用、Gate 87、flip8、dpp16、hidden、router、tail、256 列归并和 Attention 实际二进制及派发信息逐项对齐 `promotion_evidence/s296/s296bridge/solo.json`。全部 16 轮均为 127 次图重放。逐块保护计数 1153/1184/1213/1215/1246 分别为 32/6/8/6/140。

|单独采集的设备时间|每请求 ms|相应阶段占比|
|---|---:|---:|
|Prefill，Router 到归并|532.68|25.16%|
|Prefill，上述范围加 post-Attention Norm|558.87|26.40%|
|Decode，Norm/Router、TopK/Gate、尾部融合|254.02|26.74%|

分母为带时间线的 Prefill 2117.03 ms、Decode 949.92 ms。两段 MoE 加总占其 25.65%。Prefill 的 Norm 单列，Decode 的 Norm 无法从融合核剥离。相邻 hidden/QKV 还有 70.42 ms，没有并入 MoE。图内 436 个节点，127 张图的设备时间并集为 724.84 ms，图间跨度 216.71 ms 包含其它活动，不能直接视为可省调度。
