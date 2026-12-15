# 昇腾 910C

**负责 910C Prefill Attention 的成员从 [C8 Attention 开发手册](c8_attention/README.md) 开始。** 24K 和 32K 共用 `shared-s8.o`。在 `c8_attention/kernels/` 改源码，使用 `benchmarks/ascend_910c/attention.py` 构建、测单算子并验证整模命中。

独立分页 Attention、Softmax、KV 写页和 SwiGLU 也在本目录。独立入口的 `token_prefill` 用于单独的算法实验。C8 整模需要服务器上手册指定的模型、镜像与外部资源。

[整模接入](../../integrations/vllm/README.md) · [平台基线登记](../../../../baselines/qwen3_30b_w8a8.json)

C8 整模准备从个人 Git 检出的 `c8_pipeline/overlay/` 取 12 个覆盖文件，从相邻的 `c8-decode-host-compat-v2/w8a8-input/` 取 52 个基础文件。在仓库根目录运行 `python -m unittest discover -s tests -p test_c8_overlay.py -v` 可离线检查全部 64 个输出。

迭代 [C8 Gate/Up → SwiGLU 流水](c8_pipeline/README.md) 时，在 `c8_pipeline/kernels/` 修改原生源码，在 `c8_pipeline/overlay/` 和相邻 worker 目录修改 Python 接入。通过 [C8 候选复跑](../../integrations/vllm/README.md#910c-c8-候选复跑) 编译并核对整模采用的版本。
