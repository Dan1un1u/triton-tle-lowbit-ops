# 摩尔线程 S5000

本目录维护 MUSA 原生源码、TME GEMM、QKV 准备、分段 Attention 和 MoE 路径。安装 wheel 后，单独调用原生算子可将 `LOWBIT_S5000_HANDOFF` 指向恢复的交接仓库，或将 `LOWBIT_S5000_NATIVE_DIR` 指向汇集对应 .so 的目录。候选整模命令会在独立副本中准备这些库。

[整模接入](../../integrations/vllm/README.md) · [平台基线登记](../../../../baselines/qwen3_30b_w8a8.json)
