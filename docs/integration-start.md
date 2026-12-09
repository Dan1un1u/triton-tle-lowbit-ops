# Qwen3-30B 五芯整合清单

2026-12-09 核对。GitHub 主线为 `94bf818`。当前先补齐五款芯片的 W8A8 和 W4A4 基线，本页用于找源码、认领缺项和安排合并顺序。登记有交接点表示能找到已交付材料，实际可复跑的配置和实测提交以对应手册及结果清单为准。

## 整合起点与迁移进展

- [W8A8 模型合同](qwen3-w8a8-contract.md)、[RMSNorm 合同](rmsnorm-quantization-contract.md)和 [SwiGLU 合同](swiglu-optimization-contract.md)沿用主线版本。现有 [W4A4 合同](qwen3.6-w4a4-contract.md)的对象是 Qwen3.6-35B-A3B 的路由专家。Qwen3-30B 的 W4A4 路径需按本模型另行登记。
- [910C 首周目录](../backends/ascend_910c/week1-zw/README.md)包含 PR #3 的实验、脚本和证据。其复跑说明明确引用 910C 封存源码和服务器侧输入。生产 C8、独立 Attention 和 INT8 PV 实验各自绑定相应入口。
- 起点 `94bf818` 的根目录 `w4a8/` 属于早期迁移。当前分支已将 W8A8 SwiGLU 放入 [公共算子包](../src/lowbit_ops/ops/swiglu/)，并验证了 910C 单算子和天垓整模。其余四个算子各有冻结源码索引，待逐项迁入。[验证记录](validation/swiglu-layout-20261209.md)

## 五芯基线登记

| 芯片 | W8A8 的已知来源 | Qwen3-30B W4A4 | 现在先做什么 |
| --- | --- | --- | --- |
| 昇腾 910C | [交接手册 e70a4ba](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/e70a4ba29cec4bdf66372d56239efcc79a438d1f/docs/910c-owner-quickstart.md)，早期 baseline tag 指向 `e81c795` | 待登记 | 把早期 C8 复跑与后续 Prefill SwiGLU 更新分别对应到各自的提交、配置和结果。 |
| 天垓 BI-V150 | [交接手册及恢复点 57f900d](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/57f900dcea0206a31b7153f955b3c9768dd3477e/docs/tiangai150-owner-quickstart.md) | 待登记 | 登记图模式整模入口、Prefill 分段派发和实际 PV 精度。 |
| 摩尔线程 S5000 | [交接手册 1f351d7](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1f351d74bddf686d84781c1a196fc4a698fc8122/docs/s5000-owner-quickstart.md)，实测交接 tag 指向 `3df2191` | 待登记 | 按冻结的 8K chunk 配方登记正式结果，32K chunk 的历史探索单列。 |
| 海光 BW1000 | [交接手册及恢复点 1b41186](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/docs/bw1000-owner-quickstart.md) | 待登记 | 沿用手册中的环境锁定、单算子和整模复跑入口。 |
| 昆仑芯 P800 | 已有官方 BF16、原生 W8A8 的实测文件及自研运行快照。核对时团队远端尚无 P800 专属交接分支或 tag | 待登记 | 从实际计时快照选取代码，补齐环境、运行入口、结果索引和 Git 提交。区分官方 W8A8 对照和自研整模配置。 |

每个芯片负责人补本平台两种精度。每条记录写明模型和检查点、合同或数值变体、浮点对照及精度、低比特实现来源、代码提交、镜像、卡数及 TP、图模式和请求规格、复跑命令、实测结果位置。对照整模分列 Prefill、Decode 和全请求。当前共同请求口径为 32K 输入、128 输出，按 8K Prefill 分块，记录分块实际发生在引擎还是 Attention 内部。缺少权重、算子支持或完整实测时，填写具体缺项。“待登记”表示尚未从本次核对的交接材料建立证据条目。

## 公共代码从哪里取

BW1000 冻结提交 `1b41186` 与公共工作提交 `e667b4d` 在以下三个目录的 Git 树相同，提供了团队可获取的候选来源。各算子负责人核对论文或合同约定、公共计算、平台派发、可选依赖、参考和测试后，选出要进入主线的文件。独立工作树中更新的 P800 路径另行比对。已有三端结果可辅助选版本，公共性能优化的采纳依据仍为五芯同卡 A/B。 [冻结源码](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/1b4118679caf59502e01998ad32096a7c41af0c3) · [已有通用实现测量](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/docs/portable-kernel-validation.md)

| 算子 | 在上述提交检查的入口 | 首次整理关注点 |
| --- | --- | --- |
| GEMM | `qwen3_int8/int8_gemm.py` | 区分普通投影和专家 Grouped GEMM，保留各自的调用形状和数值参考。 |
| Attention | `quant_attention/attention.py`、`quant_attention/cache.py` | 连同页表、KV 尺度和 Prefill、Decode 消费接口整理，区分融合 Softmax 与独立 Softmax。 |
| Softmax | `quant_attention/softmax.py` | 标明独立入口、近似方式及对应参考，独立计时。 |
| RMSNorm | `portable/rmsnorm.py` | 核对归一化、残差与动态定标的写回边界。 |
| SwiGLU | `portable/swiglu.py` | 核对 Gate/Up 输入精度、行尺度和传给 Down 的输出。 |

`portable/verify.py` 包含 GEMM、RMSNorm 和 SwiGLU 对拍，`quant_attention/reference.py` 与 `quant_attention/verify.py` 提供 Attention、Softmax 侧的参考和验证。优先检查导入依赖能否在各端独立加载。平台专用的代码和参数逐项归到相应的后端入口，保留源码出处和证据。

## 按什么顺序合并

1. **先合协作规则和基线索引。** 各平台可并行补两种精度的证据。原始日志和大权重留在项目存储，仓库记录复跑入口及定位信息。
2. **基线明确后，按算子收公共代码。** 四位算子负责人各自从同一主线基础开短分支，每个算子提交入口、合同或合同链接、参考和最小复跑方法。跨算子的依赖在 PR 中显式关联。例如独立 Softmax 可单测，Attention 与 Softmax 共用的参考或工具只引入一次。对原样收录标明来源和等价复验，性能结论引用原测量条件。含性能优化的候选另附作者自己的五芯结果。
3. **再按芯片接入特化与 vLLM。** 芯片负责人从已合入的公共版本开分支，带入本平台的特化、派发、环境与复跑入口。先同合同对拍，再在同卡同配置下对比冻结运行，检查实际命中和 Prefill、Decode、全请求。整理已有成果与新优化分开提交，便于定位回退。
4. **由 leader 确定共同版本。** 选定一个主线提交，逐项登记五芯、五算子、两种精度的 50 格进度及每芯整模结果。已发布的交接 tag 持续作为历史恢复点。公共优化的作者责任与合入标准见[五芯 A/B 规则](project-workflow.md#公共算子优化的五芯-ab)。
