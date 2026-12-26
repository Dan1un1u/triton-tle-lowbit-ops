# Triton-TLE 低比特算子

**天垓 150 · full_block127**　[从这里上手](docs/tiangai150-owner-quickstart.md) · [384 题同板评测](research/pv_quant/STAGE_32K.md) · [量化合同](research/pv_quant/BLOCK_V.md)

当前开发基线为 Qwen3-30B-A3B-Instruct-2507 W8A8 混合 PV。32K 输入、128 输出下整请求均值 5.537 秒，相对 BF16 为 1.628×。请用 `research/pv_quant/stage_run.sh` 的 `reproduce` 与 `develop`。旧版 `replay-32k.sh pair` 和默认 `frozen` 均指向早期浮点 PV。

## 其他平台的历史资料（910C）

当前模型为 Qwen3-30B-A3B-Instruct-2507。交接沿用 910C 上已复跑的 W8A8 与 32K 分页 Attention，首轮移植从 Qwen3 MoE 的 W8A8 expert Down 开始。

[GEMM、Attention、Softmax、RMSNorm 和 SwiGLU 的交接文档](docs/handoff-910c.md)列出通用 kernel、910C 特化源码、测试用例及厂商基线。通用代码包括 Qwen3 QKV 投影前的残差 RMSNorm 与逐 token INT8 定标。

在昇腾上开工时，从 [910C 负责人上手手册](docs/910c-owner-quickstart.md) 获取登录、选卡、容器、首测和基线恢复命令。

在目标芯片的 FlagTree 和 PyTorch 环境中，从仓库根目录执行同精度正确性检查。下面使用昇腾设备名。

~~~bash
python -m portable.verify --device npu
~~~

910C 上已有 32,768 输入 token、128 输出 token 的单板双 die TP=2 对照。部署机可通过 `/data/flagos-qwen3-int8-2507/tools/replay-32k.sh` 复跑 BF16 和 W8A8，按阶段记录 Prefill、Decode 和整请求。
