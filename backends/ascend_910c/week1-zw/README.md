# Week1 (zw): 32K prefill attention profiling

- stage_profile.py: per-kernel profile (profile_graph + make_attention_case)
- ab_rows.py: probability_rows 32 vs 64 A/B
- ab_knobs.py: headwise / pv_int8 / log2 timing ablation
- replay32k_zw.sh: 32K full-model replay, retargeted to board 4 (die 8,9)
- headwise_validate.py: per-head V scales, L2 against a reference gathered from the cache
- pv_ladder.py: monotone ablation of running_max / paired_pv / carry_pv
- pv_profile.py: pipe occupancy for the A and F configurations
