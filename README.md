# Triton-TLE 低比特算子

**910C Prefill Attention 开发请从 [生产 C8 主核手册](backends/ascend_910c/replay/c8_attention/README.md) 开始。** 从本分支开个人分支，在 32K 尾块先复现约 9.5 ms 的输入就绪时延，再改主核。单算子和整模使用同一份 `shared-s8.o`。[真机实测](docs/validation/910c-c8-attention-20261215.md)

当前模型为 Qwen3-30B-A3B-Instruct-2507。910C 交接包含 W8A8 32K 分页 Attention，以及已通过同卡对照的 C8 Prefill Gate/Up、Fixpipe 和 SwiGLU 8 段流水。

[GEMM、Attention、Softmax、RMSNorm 和 SwiGLU 的交接文档](docs/handoff-910c.md)列出通用 kernel、910C 特化源码、测试用例及厂商基线。通用代码包括 Qwen3 QKV 投影前的残差 RMSNorm 与逐 token INT8 定标。

在昇腾上开工时，从 [910C 负责人上手手册](docs/910c-owner-quickstart.md) 获取登录、选卡、容器、首测和基线恢复命令。

在目标芯片的 FlagTree 和 PyTorch 环境中，从仓库根目录执行同精度正确性检查。下面使用昇腾设备名。

~~~bash
python -m portable.verify --device npu
~~~

910C 上已有 32,768 输入 token、128 输出 token 的单板双 die TP=2 对照。当前 [C8 Prefill SwiGLU 交接包](backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/README.md) 保存 8 段流水的复跑入口、精度和 A/B。原 BF16 与 W8A8 基线见 `qwen3-30b-910c-baseline-20261202`。
