# Week 1 (zw): 910C Prefill Attention

`REPORT.zh.md` is the authoritative version. This file is a short English
summary of it; where the two differ, the Chinese one is correct.

An earlier revision of this file carried several results that were later
measured again and overturned. Rather than keep two documents that can drift
apart, the detail now lives in one place.

## What the official baseline looks like

Official baseline is INT8 QK, float Softmax, float PV. INT8 PV is a shelved
experimental path; its accuracy pressure is against float, not against a
same-implementation PyTorch reference.

Real 8K new query / 32K total KV, main kernel `token_prefill_carried`,
9440.7 us wall:

| stage | counter | us | occupancy |
| --- | --- | ---: | ---: |
| Cube scalar | aic_scalar | 9242.2 | 0.987 |
| handoff, Cube side | aic_fixpipe | 8815.8 | 0.941 |
| online softmax | aiv_vec | 6721.2 | 0.715 |
| QK + PV | aic_mac | 4635.5 | 0.495 |
| page read | aic_mte2 | 4103.9 | 0.438 |
| Vector scalar | aiv_scalar | 2358.9 | 0.251 |
| handoff, Vector side | aiv_mte3 | 2257.9 | 0.240 |

Pipes run concurrently; the column does not partition wall time.

The score/probability handoff goes through HBM, not on chip: `aic_L0C_to_GM`
and `aiv_UB_to_GM` are both 7.41 GB per launch, matching 128 query tiles x 64
rows x ~28704 visible keys x 16 heads at BF16.

At the same boundary CANN FP16 is 12.346 ms and production s8 is 9.511 ms, so
production is 1.30x faster than CANN. The 1.56x-slower figure elsewhere comes
from a standalone entry measured against a single-op CANN call and is not
comparable.

## What was measured on the experimental INT8 PV path

Five-stage split, PV ladder A through F, QK/PV separation by config
differencing plus a Cube throughput microbenchmark, and the refutation of
headwise with INT8 PV (L2 1.56e-02, 56% over the 1% budget). All of this is in
`REPORT.zh.md` sections two, four and five.

The ladder is not a new optimization: production already enables all four PV
knobs (`hybrid_attention.py:597`).

## probability_rows

On real input with the C configuration, 64 rows is about 2.8 to 2.9 times
faster than 32, not the other way round. `aic_mac` is identical between the
two, `aiv_vec` grows about 25%, and the cost lands in control and movement
plus instruction cache misses. Only 32 and 64 are legal values
(`quant_attention/attention_ascend.py:391` rejects anything else), so both are
covered and there is no saturation curve to draw.

## Open

- Cube MAC is busy 50.9% of cycles (ArithmeticUtilization) against a scalar
  occupancy of 0.987, so at least 97.35% of MAC-idle time has the scalar pipe
  busy. That is an occupancy overlap bound, not causation: an intra-kernel
  timeline is still missing.
- An intra-kernel timeline is out of reach with this toolchain: Triton on this
  stack exposes no clock or cycle intrinsic, none of the 614 .cce files in the
  project defines `token_prefill`, and the op-level trace's NOTIFY_WAIT is a
  host-side event. Cube fully-idle time is bounded at 198.5 us in total, about
  1.55 us per query tile.
- Real-input measurements cover `model.layers.2`, rank 0 only.

## Scripts

See the table at the end of `REPORT.zh.md`.
