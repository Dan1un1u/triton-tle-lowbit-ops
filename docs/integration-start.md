# Qwen3-30B 五芯整合清单

2026-12-15 更新。本次目录整合基于主线提交 `94bf818`。当前先补齐五款芯片的 W8A8 和 W4A4 基线，本页用于找源码、认领缺项和安排合并顺序。登记有交接点表示能找到已交付材料，实际可复跑的配置和实测提交以对应手册及结果清单为准。

五个算子均保留 GPU、NPU 两个派发入口，分别在 `src/lowbit_ops/ops/<算子>/gpu.py` 和 `npu.py`。RMSNorm 共用同一份计算实现。下文的历史提交和测量值对应各自的冻结版本。

## 整合起点与迁移进展

- [W8A8 模型合同](qwen3-w8a8-contract.md)、[RMSNorm 合同](rmsnorm-quantization-contract.md)和 [SwiGLU 合同](swiglu-optimization-contract.md)沿用主线版本。现有 [W4A4 合同](qwen3.6-w4a4-contract.md)的对象是 Qwen3.6-35B-A3B 的路由专家。Qwen3-30B 的 W4A4 路径需按本模型另行登记。
- [910C 首周目录](../backends/ascend_910c/week1-zw/README.md)包含 PR #3 的实验、脚本和证据。其复跑说明明确引用 910C 封存源码和服务器侧输入。生产 C8、独立 Attention 和 INT8 PV 实验各自绑定相应入口。
- 五个 W8A8 公共算子的实现、参考与五算子小输入检查均已迁入新包。天垓、S5000、海光的整模验证，四端五算子小输入和四个冻结恢复点的证据见[目录迁移验证](validation/full-layout-20261209.md)。成员从团队约定的同一提交安装，再按芯片手册恢复外部环境。

## 五芯基线登记

| 芯片 | W8A8 的已知来源 | Qwen3-30B W4A4 | 现在先做什么 |
| --- | --- | --- | --- |
| 昇腾 910C | [交接手册 e70a4ba](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/e70a4ba29cec4bdf66372d56239efcc79a438d1f/docs/910c-owner-quickstart.md)，早期 baseline tag 指向 `e81c795` | 待登记 | 开发 [C8 生产 Attention](../src/lowbit_ops/backends/ascend_910c/c8_attention/README.md) 时从当前分支构建 S8，单算子与整模加载同一候选。旧 tag 只复现历史结果。 |
| 天垓 BI-V150 | [交接手册及恢复点 57f900d](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/57f900dcea0206a31b7153f955b3c9768dd3477e/docs/tiangai150-owner-quickstart.md) | 待登记 | 登记图模式整模入口、Prefill 分段派发和实际 PV 精度。 |
| 摩尔线程 S5000 | [交接手册 1f351d7](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1f351d74bddf686d84781c1a196fc4a698fc8122/docs/s5000-owner-quickstart.md)，实测交接 tag 指向 `3df2191` | 待登记 | 按冻结的 8K chunk 配方登记正式结果，32K chunk 的历史探索单列。 |
| 海光 BW1000 | [交接手册及恢复点 1b41186](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/docs/bw1000-owner-quickstart.md) | 待登记 | 沿用手册中的环境锁定、单算子和整模复跑入口。 |
| 昆仑芯 P800 | [交接手册](p800-owner-quickstart.md)，冻结标签 `qwen3-30b-p800-handoff-20261211` | 待登记 | 同卡复跑三路整模与 32K Attention 尾块，完成首周 A/B。 |

每个芯片负责人补本平台两种精度。每条记录写明模型和检查点、合同或数值变体、浮点对照及精度、低比特实现来源、代码提交、镜像、卡数及 TP、图模式和请求规格、复跑命令、实测结果位置。对照整模分列 Prefill、Decode 和全请求。当前共同请求口径为 32K 输入、128 输出，按 8K Prefill 分块，记录分块实际发生在引擎还是 Attention 内部。缺少权重、算子支持或完整实测时，填写具体缺项。“待登记”表示尚未从本次核对的交接材料建立证据条目。

## 开发入口和来源

公共实现来自冻结提交 `1b41186`。从 [W8A8 配方](../recipes/qwen3_30b_a3b/w8a8.json) 的 `operators` 查找每个算子的 Python 入口及独立参考。普通、分组与按专家索引的矩阵乘都位于 `ops/gemm/`。分页 Attention、写页及调优参数位于 `ops/attention/`。独立 Softmax 位于 `ops/softmax/`。两者共用的低比特行张量在 `quantization/`。旧导入转发到新实现。

平台适配、冻结恢复与候选整模的运行方法见 [vLLM 接入](../src/lowbit_ops/integrations/vllm/README.md)。开发者在个人容器安装本分支，在自己有权限的空闲卡上运行。硬件专用镜像、模型和厂商动态库沿用对应手册。

## 按什么顺序合并

1. **先合协作规则和基线索引。** 各平台可并行补两种精度的证据。原始日志和大权重留在项目存储，仓库记录复跑入口及定位信息。
2. **基线明确后，按算子收公共代码。** 四位算子负责人各自从同一主线基础开短分支，每个算子提交入口、合同或合同链接、参考和最小复跑方法。跨算子的依赖在 PR 中显式关联。例如独立 Softmax 可单测，Attention 与 Softmax 共用的参考或工具只引入一次。对原样收录标明来源和等价复验，性能结论引用原测量条件。含性能优化的候选另附作者自己的五芯结果。
3. **再按芯片接入特化与 vLLM。** 芯片负责人从已合入的公共版本开分支，带入本平台的特化、派发、环境与复跑入口。先同合同对拍，再在同卡同配置下对比冻结运行，检查实际命中和 Prefill、Decode、全请求。整理已有成果与新优化分开提交，便于定位回退。
4. **由 leader 确定共同版本。** 选定一个主线提交，逐项登记五芯、五算子、两种精度的 50 格进度及每芯整模结果。已发布的交接 tag 持续作为历史恢复点。公共优化的作者责任与合入标准见[五芯 A/B 规则](project-workflow.md#公共算子优化的五芯-ab)。
