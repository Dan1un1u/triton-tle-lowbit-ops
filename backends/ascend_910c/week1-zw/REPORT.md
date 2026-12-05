# Week 1 (zw): 910C Prefill Attention

Full write-up (tables, method, caveats): see the team doc.
This file is the condensed, in-repo record.

## Scope

8K new tokens / 32K total KV, single card (TP=2 over two dies),
`FULL_DECODE_ONLY` graph, baseline tag `qwen3-30b-910c-baseline-20261202`.

## Single-op vs full-model (CANN FP16 and BF16 baselines)

| level | config | prefill | baseline | ratio | correctness |
| --- | --- | --- | --- | --- | --- |
| single-op | CANN FP16 | 12.30 ms | - | 1.00x | - |
| single-op | A row-wise INT8 PV | 67.99 ms | CANN FP16 | 5.53x slower | L2 5.77e-03 |
| single-op | C headwise + FP16 PV | 27.44 ms | CANN FP16 | 2.24x slower | L2 2.67e-04 |
| single-op | F full stack (production) | 19.21 ms | CANN FP16 | 1.56x slower | L2 1.65e-03 |
| full 32K | BF16 | 2099.6 ms | - | 1.00x | - |
| full 32K | W8A8 (contains F) | 1738.1 ms | BF16 | 1.21x faster | output tokens identical |

Full-model decode: 1547.1 -> 1068.2 ms (1.45x), TPOT 12.18 -> 8.41 ms.
The two levels compare against different baselines and must not be divided.

## Five-stage breakdown of token_prefill (A config, per launch, wall 16864.2 us)

| stage | counter | us | share |
| --- | --- | --- | --- |
| page read (K/V GM->L1) | aic_mte2_time | 1187.4 | 7.0% |
| QK | aic_mac_time (split) | 436.9 | 2.59% |
| PV | aic_mac_time (split) | 437.9 | 2.60% |
| online softmax + P requant | aiv_vec_time | 14729.9 | 87.3% |
| handoff, Cube side | aic_fixpipe_time | 2002.4 | 11.9% |
| handoff, Vector side | aiv_mte3_time | 406.9 | 2.4% |

Pipes run concurrently; the column does not partition wall time.

## PV ladder (production packages all four together)

| config | single-op | step | vs A | vs CANN FP16 | L2 |
| --- | --- | --- | --- | --- | --- |
| A row-wise | 67.99 ms | - | 1.000x | 5.53x | 5.77e-03 |
| C headwise + FP16 PV | 27.44 ms | -59.6% | 0.404x | 2.24x | 2.67e-04 |
| D + running_max | 26.91 ms | -1.9% | 0.396x | 2.16x | 2.88e-04 |
| E + paired_pv | 22.79 ms | -15.3% | 0.335x | 1.85x | 2.88e-04 |
| F + carry_pv | 19.21 ms | -15.7% | 0.283x | 1.56x | 1.65e-03 |

- `running_max` is an enabler, not an optimization: 1.9% on its own,
  but `paired_pv` requires it.
- `paired_pv` is the best value: 15.3% at zero accuracy cost.
- `carry_pv` is the only real accuracy-for-speed trade on the ladder.
- headwise + INT8 PV (not in the table) fails the budget: L2 1.56e-02.
  The archived `headwise-prefill-vllm-v2` ran exactly that and proved
  dispatch only, with no accuracy assertion.

## Where the time goes after the ladder

| metric | A (token_prefill) | F (token_prefill_carried) |
| --- | --- | --- |
| wall per launch | 16748.0 us | 4177.9 us |
| aiv_vec_ratio | 0.881 | 0.569 |
| aiv_mte3 | 2.4% | 19.3% |
| aic_mte2 | 7.1% | 34.6% |
| aic_fixpipe | 12.0% | 32.3% |
| aic_scalar | 21.5% (3604 us) | 83.5% (3489 us) |

`aic_scalar` is unchanged in absolute terms while the kernel got 4x
shorter, so address and loop control is now the largest fixed cost and
the whole ladder never touched it. Next targets are movement and
control, not arithmetic.

## Limits of this report

1. No new optimization was produced. Production already enables all four
   PV knobs (`hybrid_attention.py:597`); C is a subset of what ships.
2. CLOSED. QK and PV share `aic_mac_time` (875.0 us total) but are now
   separated. B and C differ only in `pv_int8`, so with
   `r = PV(fp16)/PV(int8)` measured independently by a 128x128x128
   `tl.dot` microbenchmark (`macrate.py`, 32 distinct tiles per launch so
   load traffic lands on `aic_mte2`): int8 5.671 us, fp16 10.222 us per
   32 dots, r = 1.8025. Then
       PV(int8) = (1226.287 - 874.834) / 0.8025 = 437.9 us
       QK       = 874.834 - 437.9              = 436.9 us
   The two agree to 0.24%, which is what identical shapes and precisions
   predict, and it falls out of two independent measurements that could
   have disagreed. Script: `qk_pv_split.py`.
3. Accuracy numbers hold on this dataset only. V is `torch.randn`, whose
   head-scale / row-scale ratio spans 1.00-3.04 (median 1.836), i.e. about
   0.88 bit typical loss. That is close to the best case for headwise.
   Real model V has outlier channels; ratios of 10-100 would make B worse
   and would erode C. Timing numbers are unaffected by data distribution.
4. CLOSED. P requantization is measured, not inferred: differencing
   `aiv_vec_time` across the same two configs gives B 9445.5 us vs
   C 5755.0 us, i.e. 3690.5 us per launch -- 0.4% from the 3675 us
   previously inferred end-to-end.
5. Archived scripts hardcode `physical_devices = [2, 3]` and `die = 2`.
   These runs were on board 4 (`board-die.txt` reads `4 0 8`), so the
   downstream `assert host["physical_devices"] == [2, 3]` guards are
   vacuously true for this data.
