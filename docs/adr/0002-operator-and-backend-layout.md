---
status: accepted
---

# 按公共算子、芯片实现和模型接入组织代码

2026-12-09，项目 leader 确认采用该结构，从 SwiGLU 开始迁移。四位主力维护五类公共算子，芯片负责人维护各自平台的特化与整模。项目需要让这两组人能独立提交改动，也要能从任意一次整模结果查回实际执行的 kernel。

## 现在重构能解决什么

- 主线 `94bf818` 的根安装包仍叫 `triton-w4a8-migration`，只打包 `w4a8` 并注册早期的 Down 插件。冻结快照 `1b41186` 另有一个安装 `int8_gemm` 和 vLLM 插件的子项目。仅凭仓库名和当前所在目录，成员很难判断装进去的是哪套代码。 [主线打包配置](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/94bf818a23ff1a5a6922bb1705713f9ce5fae5cc/pyproject.toml) · [子项目打包配置](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/qwen3_int8/pyproject.toml)
- 在同一份冻结源码中，公共 SwiGLU 同时判断天垓型号和昇腾设备类型，GEMM 文件同时含公共计算和 S5000 的专用实现。多个芯片负责人优化各自的路径时，会同时修改公共算子文件。 [SwiGLU](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/portable/swiglu.py) · [GEMM](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/qwen3_int8/int8_gemm.py)

## 建议的目标目录

```text
pyproject.toml
src/lowbit_ops/
  ops/                    gemm/  attention/  softmax/  rmsnorm/  swiglu/
  backends/               ascend_910c/  kunlun_p800/  hygon_bw1000/  mthreads_s5000/  tiangai150/
  integrations/vllm/      插件入口、模型调用点、各厂商 vLLM 适配
  dispatch.py             选择当前设备可用的公共实现或特化实现
recipes/qwen3_30b_a3b/    W8A8、W4A4 各自的模型配置与合同引用
tests/                    CPU 参考样例、真机正确性与派发检查
benchmarks/               单算子与整模的公共跑测入口
baselines/                按芯片索引已冻结的提交、环境、命令、结果摘要和原始记录
docs/                     模型数值合同、成员手册、决策与实验报告
```

**算子负责人**在自己的 `ops/<算子>/` 下交付调用接口、独立 PyTorch 参考和公共 Triton/TLE kernel。参考允许仅在 CPU 环境加载。一个算子可有多个 kernel，例如 Attention 的 Prefill、Decode 和写页。独立 Softmax 有自己的参考、入口和计时边界，整模 Attention 可以在自己的 kernel 内完成在线 Softmax。Grouped GEMM 归 GEMM，路由器提供的专家索引、重排及恢复次序是模型接入侧需要对齐的数据。

**芯片负责人**在 `backends/<芯片>/` 放本平台的 tile、物理布局、编译参数、专用 kernel 和适用范围。仅需要不同 tile 的平台直接复用公共实现。涉及厂商 vLLM 的 worker、插件注册或模型挂钩的改动放 `integrations/vllm/` 下相应的平台适配文件，也由该芯片负责人维护。上层通过同一算子接口派发，五个平台按需加载各自依赖。基准可显式选择公共路径、项目特化或厂商对照，并记录实际命中与回退。图模式在初始化或捕获时选好实现，计时在图重放阶段进行。

**量化合同**由项目 leader 和算子负责人共同确认。模型级合同描述各计算环节中的量化对象、scale、舍入和输出，算子参考把这些约定变成可执行的对拍。模型配置引用合同版本和具名的平台数值变体，两种精度共用同一套算子和后端目录。比如，改变 KV 页内的物理地址顺序属于后端实现，改成逐通道定标则需要更新合同、参考以及 Prefill 写页与 Decode 读页的用例。每个基线记录使用的模型与权重版本、合同、实现、设备与环境、计时边界和原始证据位置。

需要被两个算子实际复用的量化张量表示或基础操作再单独提取。目录随真实交付建立。对上游 FlagGems 的导出接入复用同一份实现，芯片特化的第一落点仍是本仓库已有 FlagTree 后端所编译的 kernel。

## 用一个算子检验结构

1. **当前先保基线。** 继续补五芯 W8A8、W4A4 的可复跑记录，并为 P800 实测快照确定 Git 恢复点。冻结手册中的命令、旧版包名、外部二进制及其精确版本仍可从原提交恢复。
2. **先迁 SwiGLU。** 它已有主线合同、冻结实现、PyTorch 对拍和整模消费者。用原始输入先比旧、新入口的输出码、逐行 scale 和同合同恢复值，再确认 vLLM 图实际命中同一计算路径。保留旧 import、插件名或复跑命令所需的薄转发，直至对应使用者切换完成。结构迁移与性能优化分开提交。
3. **复制已验证的组织方式。** 接着迁 RMSNorm 和普通、分组 GEMM，再迁 Attention/KV 和独立 Softmax。保留能独立测试的算子边界，单独核对长序列 Prefill、Decode 以及融合后的真实调用。作为新公共优化合入时，仍由优化作者完成五芯同卡 A/B。

SwiGLU 试点的完成信号是成员能在各自已有的厂商镜像中，按同一项目入口安装对应版本，通过公共接口指定实现，复现同合同输出，并在整模确认实际派发。届时再推广目录和安装方式。现有来源与芯片交接版本见[整合清单](../integration-start.md)，已确认的责任和合入规则见[团队协作决定](0001-team-integration.md)。
