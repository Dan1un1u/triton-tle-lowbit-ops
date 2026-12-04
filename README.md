# Triton-TLE 低比特算子

本分支交付天垓 150 上已验证的 Qwen3-30B W8A8 算子、运行配置和 32K 图模式结果。请从 [天垓 150 负责人交接](docs/tiangai150-owner-quickstart.md) 开始，按冻结标签创建自己的开发分支。

## 910C 交接资料

当前模型为 Qwen3-30B-A3B-Instruct-2507。交接沿用 910C 上已复跑的 W8A8 与 32K 分页 Attention，首轮移植从 Qwen3 MoE 的 W8A8 expert Down 开始。

[GEMM、Attention、Softmax、RMSNorm 和 SwiGLU 的交接文档](docs/handoff-910c.md)列出通用 kernel、910C 特化源码、测试用例及厂商基线。通用代码包括 Qwen3 QKV 投影前的残差 RMSNorm 与逐 token INT8 定标。

在昇腾上开工时，从 [910C 负责人上手手册](docs/910c-owner-quickstart.md) 获取登录、选卡、容器、首测和基线恢复命令。

在目标芯片的 FlagTree 和 PyTorch 环境中，从仓库根目录执行同精度正确性检查。下面使用昇腾设备名。

~~~bash
python -m portable.verify --device npu
~~~

910C 上已有 32,768 输入 token、128 输出 token 的单板双 die TP=2 对照。部署机可通过 `/data/flagos-qwen3-int8-2507/tools/replay-32k.sh` 复跑 BF16 和 W8A8，按阶段记录 Prefill、Decode 和整请求。
