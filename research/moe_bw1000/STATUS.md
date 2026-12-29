# 海光 BW1000 MoE 专项

基于 `a0d5d0cb` 的研究分支 `research/moe-bw1000`。生产源码固定为 `bb1be271`，直接运行交接提交的推理文件会混入其他试验改动。冻结版本、标签、main 均保持原样。

目标是在 32,768 输入、128 输出、单卡 TP=1、并发 1、8,192 分块、禁前缀复用、FULL_DECODE_ONLY、实际 127 次图重放下，比同场官方 AITER BF16 快 2.10 倍。保留 guard43、flip8、pack4_kn、Gate 87、dpp16、O rows、hidden/router/tail 三项 Decode 融合。精度基准为原生 W8A8。

历史独立验收均值 BF16 6.122981 s、S296 3.051179 s，对应预算 2.915705 s，需省 135.47 ms。目标会随同场 BF16 变化。已经用过的筛选题与两套预留题不再用作独立验证。

进度与判断见 [实验台账](EXPERIMENTS.md) 和 [研究问题](CHALLENGES.md)。
