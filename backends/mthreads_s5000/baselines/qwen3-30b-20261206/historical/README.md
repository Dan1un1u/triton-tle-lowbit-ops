# 32K 单块历史实验

单卡 TP=1，输入 32,768 token，输出 128 token，图模式为 `FULL_DECODE_ONLY`，每次请求重放 127 次 Decode 图。两组均将 32,768 个新 token 一次送入 Prefill。

| 配置 | Prefill | Decode | 整请求 |
| --- | ---: | ---: | ---: |
| 官方 BF16 | 2.8313 s | 2.1095 s | 4.9437 s |
| 自研 W8A8 | 2.2488 s | 1.2548 s | 3.5063 s |
| 同分块加速 | 1.259× | 1.681× | 1.410× |

历史汇报的 1.514× 来自 32K 单块 W8A8 的 3.5063 s 对比 8K 分块 BF16 的 5.3098 s。当前阶段验收用 8K 分块的同分块配对。

整模原始记录为 [BF16](bf16-32k.json) 与 [W8A8](w8a8-32k.json)，单算子抽样见 [GEMM](gemm-32k.json) 和 [Attention](attention-32k-chunk.json)。历史运行源码、两个分块口径和复跑脚本在服务器冻结目录的 `native-packs/s5000-prefill-chunk-ab.tar.gz`。先解包到个人目录，再看 `rerun/32k/run.sh`。
