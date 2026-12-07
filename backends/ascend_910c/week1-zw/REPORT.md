# Week 1 (zw) — 910C Prefill Attention

The replay uses the sealed tag `qwen3-30b-910c-baseline-20261202`.
See the [Chinese report](REPORT.zh.md) for inputs, profiler counters and methods.

- **Full-model replay.** The workload uses Qwen3-30B-A3B-Instruct-2507,
  32,768 input tokens, 128 output tokens and vLLM `FULL_DECODE_ONLY` on a
  single physical board with two dies (TP=2). On 12 fixed-token runs, BF16
  Prefill/Decode/end-to-end medians are 2099.56/1547.10/3652.27 ms.
  The W8A8 `arg_cache` values are 1738.07/999.04/2739.58 ms, or
  1.208×/1.549×/1.333×. W8A8 `stock` reports 1.448× Decode and 1.300×
  end-to-end. Six natural-generation runs are recorded separately.
- **Production Attention.** For an 8K-query, 32K-KV model tail, C8 `s8`
  uses INT8 QK, floating-point online Softmax and BF16 PV.
  It is 1.294–1.298× faster than CANN FP16 from prepared input to output,
  and 1.250–1.259× with KV write and Q/V preparation. The standalone
  carry configuration, F, is slower than its own CANN baseline
  (19.21 vs about 12.30 ms).
- **Experimental INT8 PV.** With per-head V scales, the all-query,
  same-contract PyTorch relative L2 is 0.00450% on the synthetic case
  and 0.00119% on the captured layer-2, rank-0 case. The old 1.56%
  measurement used a different probability quantization contract. On the
  synthetic graph replay, the INT8 and FP16 PV arms take 41.879 and
  27.297 ms, respectively.
- **Rows and counters.** On the captured FP16 PV case, graph replay
  takes 27.571 ms at 64 rows and 79.864 ms at 32. In production,
  Cube scalar and Fixpipe occupancy are both high. These counters
  and the GM traffic leave the causal critical path unresolved.

[Replay and evidence index](README.md)
