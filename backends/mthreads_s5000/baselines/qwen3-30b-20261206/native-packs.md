# 原生 kernel 源码与复跑包

冻结的运行二进制在 Git 下的 `backends/mthreads_s5000/`。下列源码包从实验产物原样固定到 S5000 服务器 `/data/flagos-qwen3-s5000/baselines/qwen3-30b-s5000-20261206/native-packs/`。在个人目录解包。与模型、镜像和 FlagTree overlay 一起用于复跑或在 MUSA 编译环境中继续修改。

| 对象 | 源码包 | 从哪里开始 |
| --- | --- | --- |
| Prefill 因果尾部，四个 8K 边界及 MATE 对照 | `reproducible-prefill-all-boundaries.tar.gz` | `native/tail/`、`operator-fp-op/` |
| Prefill 历史核 cached anchor | `history-cached-anchor-repro.tar.gz` | `native/w8a8.mu`、`native/build.sh`、`REPLAY.md` |
| Head-major K 的写页、Decode、布局验证 | `burst-score-and-key-layout-repro.tar.gz` | `key/producer/`、`key/single/` |
| Gate/Up 列打包、Decode Gate/SwiGLU | `gate-column-pack-repro.tar.gz` | `native-gate/gemm.mu`、`shared-layout-decode/gate_pair.mu` |
| Prefill Down | `reproducible-down-scale-staging.tar.gz` | 运行目录使用的定标与原生写回实验 |
| Decode 双页与 MATE 对照 | `decode-combine-and-o-repro.tar.gz` | `vendor/decode_ab.py` |
| 32K 单块历史 | `s5000-prefill-chunk-ab.tar.gz` | `rerun/32k/` 与 `selected-source.tar.gz` |

包版本固定在 [SHA-256 清单](native-packs.sha256)。Cached anchor 和 head-major K 写页的源码包内二进制已与本标签对应的 `.so` 核对。原生重编译需要对应的 MUSA 和 MUTLASS 环境。整模复跑使用已归档二进制。
