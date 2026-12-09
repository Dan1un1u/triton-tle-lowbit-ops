# 昇腾 910C

本目录包含独立分页 Attention、Softmax、KV 写页和 SwiGLU 的平台实现。生产 C8 原生源码、目标文件、运行脚本和清单位于 [c8_pipeline](c8_pipeline/README.md)。C8 整模需要服务器上手册指定的模型、镜像与外部资源。

[整模接入](../../integrations/vllm/README.md) · [平台基线登记](../../../../baselines/qwen3_30b_w8a8.json)

C8 整模准备从个人 Git 检出的 `c8_pipeline/overlay/` 取 12 个覆盖文件，从相邻的 `c8-decode-host-compat-v2/w8a8-input/` 取 52 个基础文件。在仓库根目录运行 `python -m unittest discover -s tests -p test_c8_overlay.py -v` 可离线检查全部 64 个输出。
