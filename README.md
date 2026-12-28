# Triton-TLE 低比特算子

**天垓 150 · cols3x4**　[负责人上手与首周任务](docs/tiangai150-owner-quickstart.md) · [交接实测](research/mlp_t150/validation.json) · [研究数据](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/ee5b6542ecaa45bbab67296c0375713f25875c1d/research/mlp_t150/RESULTS.md)

Qwen3-30B-A3B-Instruct-2507，单板双 die、TP=2、8K 分块、32K 输入、128 自然生成。384 题整请求均值 5.1358 秒，相对同轮 BF16 为 1.730×。保留 full_block127 Attention，更新 MoE 与跨 die 通信，无需镜像专家权重。

从仓库根目录执行 `bash research/mlp_t150/owner.sh reproduce` 复跑，执行 `bash research/mlp_t150/owner.sh develop` 比较当前源码。旧入口仅用于[复跑上一版](docs/tiangai150-block127-owner.md)。

## 其他平台的历史资料（910C）

当前模型为 Qwen3-30B-A3B-Instruct-2507。交接沿用 910C 上已复跑的 W8A8 与 32K 分页 Attention，首轮移植从 Qwen3 MoE 的 W8A8 expert Down 开始。

[GEMM、Attention、Softmax、RMSNorm 和 SwiGLU 的交接文档](docs/handoff-910c.md)列出通用 kernel、910C 特化源码、测试用例及厂商基线。通用代码包括 Qwen3 QKV 投影前的残差 RMSNorm 与逐 token INT8 定标。

在昇腾上开工时，从 [910C 负责人上手手册](docs/910c-owner-quickstart.md) 获取登录、选卡、容器、首测和基线恢复命令。

在目标芯片的 FlagTree 和 PyTorch 环境中，从仓库根目录执行同精度正确性检查。下面使用昇腾设备名。

~~~bash
python -m portable.verify --device npu
~~~

910C 上已有 32,768 输入 token、128 输出 token 的单板双 die TP=2 对照。部署机可通过 `/data/flagos-qwen3-int8-2507/tools/replay-32k.sh` 复跑 BF16 和 W8A8，按阶段记录 Prefill、Decode 和整请求。
