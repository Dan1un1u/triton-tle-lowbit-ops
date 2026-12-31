# 算子开发者手册

先按[贡献指南](../CONTRIBUTING.md)从主线开分支。模型调用与 Leader 对齐后，先交合同和独立参考，再通知对应的芯片负责人并行接入。

算子负责人交付可跨芯片复用的调用接口、数值合同、Triton-TLE 共用实现、独立 PyTorch 参考和验证入口。芯片 Kernel 开发者用这套材料在目标芯片上适配、复验和调优。服务器接入和公共开发环境由项目 leader 管理。 [项目协作手册](project-workflow.md)

当前 Qwen3-30B 的五个公共入口、固定来源提交和各芯片的上手位置见[项目整合清单](integration-start.md)。

## 在目标芯片上开始

从项目仓库当前开发提交建个人分支，在目标芯片的个人容器中进入仓库根目录。在 `src/lowbit_ops/ops/<算子>/` 下先查合同和参考，再按目标设备改 `gpu.py` 或 `npu.py`。RMSNorm 的两个入口共用 `shared.py` 中的计算核。两套派发经同一个公共接口调用；若改动共享的数值函数，两个家族都要复核。 [GEMM GPU](../src/lowbit_ops/ops/gemm/gpu.py) · [GEMM NPU](../src/lowbit_ops/ops/gemm/npu.py) · [PyTorch 参考](../src/lowbit_ops/ops/gemm/reference.py)

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import lowbit_ops; print(lowbit_ops.__file__)'
python -m unittest discover -s tests -v
python -m lowbit_ops.validation.smoke --device npu
```

导入路径应指向本仓库的 `src/lowbit_ops/__init__.py`。每次在新的终端或容器里开始验证，先执行这条 `export`。最后一条在同一容器内用服务器 CPU 跑参考、用 910C 跑实际 kernel。天垓和 BW1000 传 `cuda`，S5000 传 `musa`。小输入通过后，在约定的真实形状上检查同合同相对 L2，并按项目口径进行图模式 A/B。

## 先写算子合同

Qwen3-30B 的激活、权重与 KV 量化选择，以及昇腾与天垓各自的接口，已记录在当前合同。 [Qwen3-30B W8A8 量化合同](qwen3-w8a8-contract.md)

算子负责人在开工前根据模型的调用需求，**和项目 leader 对齐**并确定下表的合同，再据此编写参考和共用 kernel。合同初稿可以同步给芯片 Kernel 开发者，方便对方并行准备后端适配和厂商 FP16 基线。上卡复验时沿用合同里的测试输入和参考。做性能对照时，双方再核对厂商算子入口、本机布局转换和计时边界。

| 要定的内容 | 要写到什么程度 |
| --- | --- |
| 接口 | 公共接口输入和输出的 shape、dtype、stride 和布局。注明调用者需要准备的数据和算子返回的元数据 |
| 量化 | 激活、权重或 KV 的量化粒度。给出 scale、零点的 shape 和生成位置，说明打包、解包、舍入及饱和规则 |
| 计算 | 用什么精度累加，在哪一步应用 scale、掩码或重量化，最终输出的 dtype。涉及分页时给出页表、位置和 KV 更新接口 |
| 测试形状 | 一个便于排错的小用例、一个边界用例、一个来自目标模型的用例。需要时分别覆盖 prefill 和 decode |
| 计时边界 | 一条从输入就绪到输出可用。一条包括运行时必须做的动态量化、布局转换、KV 写页等实际工作 |

以 Qwen3 W8A8 专家投影为例，输入激活和权重均为有符号 INT8。激活使用逐行 scale，权重使用每个专家的逐输出通道 scale。kernel 用 INT32 累加，应用两份 scale 后按调用合同写出 FP16 或 BF16。 [W8A8 配方和参考入口](../recipes/qwen3_30b_a3b/w8a8.json)

## 写参考、实现和测试

1. **先写独立 PyTorch 参考。** 用合同规定的量化码值和参数计算，覆盖舍入、裁剪、掩码和输出转换。W8A8 GEMM 的 CPU 参考先用 FP64 精确表示整数乘加，再应用尺度并转为约定的输出类型。
2. **实现可调用的共用路径。** Python 入口接合同规定的参数，Triton-TLE kernel 完成设备上的计算。先选能通过小用例的实现。把按芯片选的 tile、布局和调度参数留在后端配置里，供芯片 Kernel 开发者试验。
3. **按形状逐级对拍。** 依次跑小输入、边界和真实形状。用相同的量化输入和参数，比较完整输出。相对 L2 为 `||Y - Y_ref||₂ / ||Y_ref||₂`，每个验收用例严格低于 **1%**。参考范数为零时，实际输出全零记为通过，其余情况判为失败。
4. **整理固定输入。** 提交小用例的生成脚本和种子。真实形状记录模型来源、输入、量化参数和数据校验值，便于在独立机器上原样复跑。调优时保留同一版本的固定输入。

## 大用例参考怎么跑

默认在目标服务器的 CPU 上运行参考。参考生成与设备计时分开，小形状可以随每次修改直接对拍。大 GEMM 和长序列 Attention 可以先量参考生成耗时。固定数据按输入、量化参数和参考代码版本保存完整参考输出，后续调 tile 或搬运时复用。

长 Attention 按 query 分块计算以控制内存。8K query × 32K KV 若展开完整 FP32 分数，单个 Q head 就需要 1 GiB。分块时保持同一掩码、归一化和量化规则。参考生成仍明显占据开发时间时，可以试用目标芯片的 PyTorch 后端，在一组覆盖边界的用例上对照 CPU 参考，核对累加、舍入和输出，再用设备参考加快迭代。

## 用 profiling 决定每轮改动

首版通过对拍后，立刻用代表性输入跑单算子计时，并和芯片 Kernel 开发者查看同一用例的 profiling。把下一项改动写成可验证的假设，说明预计省掉哪一步，以及用哪个计时边界和 profiler 指标验证。每轮改一处，例如去掉一次重复布局转换，再用原输入复跑对拍和两种计时。若方案改变了量化数学，同时更新匹配的独立 PyTorch 参考。

优化公共 kernel 时，你作为作者直接在五款芯片上做同卡 A/B，把同一候选提交的五行正确性、时延、波动和命中证据附在 PR 中。搭档可协助排障和复核。涉及整模派发时，用能命中候选的请求核对实际调用，并记录 Prefill、Decode 和全请求时延。公共合入与慢端回退按[五芯 A/B 评审规则](project-workflow.md#公共算子优化的五芯-ab)处理。

## 当前算子开发中的交接点

- **GEMM** 先用五算子小输入检查复跑 W8A8 GEMM。从 Qwen3 的线性层或专家路由记录 M、N、K、每个专家的有效行数和输出类型，选择代表形状跑同合同参考和厂商基线。
- **Attention** 先固定 8K 新 token、32K 总 KV 的分页 Prefill 用例。默认 INT8 QK、浮点 Softmax、浮点 PV，K/V 保留 INT8 页。按目标后端的尺度、页布局和逐 tile 回退合同对拍，并在整模核对 vLLM 实际派发。 [Attention 与 KV 缓存](qwen3-w8a8-contract.md#attention-与-kv-缓存)
- **Softmax** 单测交独立入口，整模与 Attention 负责人验证融合。已有 INT8 Softmax 保留为性能候选。涉及 log2 或 NR64 近似时，独立参考按同一指数、倒数近似和舍入规则计算。
- **RMSNorm 和 SwiGLU** 按已合入的[RMSNorm 合同](rmsnorm-quantization-contract.md)和[SwiGLU 合同](swiglu-optimization-contract.md)分别准备参考和测试。明确归一化或门控结束时的输出，以及后续量化是本算子输出的一部分还是下一算子的输入准备。

## 交接给芯片 Kernel 开发者

在个人工作目录提交任务分支，开 Draft PR 并给出可取得的 Git 提交号。下表可以直接用作交接记录。

| 字段 | 内容 |
| --- | --- |
| 提交和接口 | 提交号、算子入口、合同版本、支持的位宽和形状 |
| 运行环境 | 已验证的芯片与镜像、FlagTree 和 PyTorch 版本 |
| 复跑方式 | 完整命令、输入生成方法或文件校验值、参考版本 |
| 验证结果 | 各用例的相对 L2、两种计时边界的 A/B、vLLM 复验状态与结果 |
| 迭代依据 | 本轮优化假设、相关 profiling、待联调的形状或调用 |

芯片 Kernel 开发者改后端参数时，按原合同重新对拍。若需要改公共布局、scale 或舍入约定，两边一起更新合同、独立参考和对应测试，再复跑。 [芯片 Kernel 开发者手册](chip-kernel-development.md)
