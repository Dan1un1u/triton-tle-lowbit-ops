# 昇腾 910C

**910C Prefill Attention 开发**　从 [Orbit 融合版交接手册](../../../../research/ascend_910c/c8_orbit/README.md) 开始。使用 reproduce 复现封存版本，使用 develop 对照自己的候选。下方生产 C8 复跑仍保留。

本目录包含独立分页 Attention、Softmax、KV 写页和 SwiGLU 的平台实现。生产 C8 原生源码、目标文件、运行脚本和清单位于 [c8_pipeline](c8_pipeline/README.md)。C8 整模需要服务器上手册指定的模型、镜像与外部资源。

[整模接入](../../integrations/vllm/README.md) · [平台基线登记](../../../../baselines/qwen3_30b_w8a8.json)

C8 整模准备从个人 Git 检出的 `c8_pipeline/overlay/` 取 12 个覆盖文件，从相邻的 `c8-decode-host-compat-v2/w8a8-input/` 取 52 个基础文件。在仓库根目录运行 `python -m unittest discover -s tests -p test_c8_overlay.py -v` 可离线检查全部 64 个输出。

迭代 C8 时，在 `c8_pipeline/kernels/` 修改原生源码，在 `c8_pipeline/overlay/` 和相邻 worker 目录修改 Python 接入。通过 [C8 候选复跑](../../integrations/vllm/README.md#910c-c8-候选复跑) 编译并核对整模采用的版本。
