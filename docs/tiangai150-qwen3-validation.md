# 天垓 150 Qwen3-30B 迁移验证

2026-12-02。验证对象为 Qwen3-30B-A3B-Instruct-2507。整模请求固定 32,768 输入、128 输出，并发 1。整模使用同一张板的两个逻辑设备，单算子使用该板的逻辑设备 0。

## 环境与源码

- 主机为 u79。PCIe 路径显示逻辑设备 0 和 1 同属物理插槽 10，各有 32 GiB HBM。
- 单算子使用 CoreX 4.5.0、PyTorch 2.10.0 和 FlagTree 0.6.0+iluvatar.git7d5dbab6。容器镜像 ID 为 f7ca2198aa97。
- 通用 kernel 来自 e81c7955c1dac4d8b2b8198fe3554ff1cb598ded，迁移首轮保留了算子实现。天垓原生分页计时和 32K 请求驱动见 ce13043。
- 复跑目录为 u79 的 /data1/flagos-qwen3-tiangai150。原始报告位于该目录的 reports。

## 同精度正确性

| 算子 | 样本范围 | 最大相对 L2 |
| --- | --- | --- |
| W8A8 expert Down | Qwen3 rank 0 的已发布权重，M 为 1、8、64、2,048 | 0 |
| RMSNorm 和逐 token 定标 | 5×2,048，含相消零行 | 0 |
| SwiGLU 和逐 token 定标 | 5×768，含零行 | 0 |
| 独立 Softmax | 4/8 bit 共 22 例 | 0 |
| 稠密 Attention | 4/8 bit 共 14 例 | 0.08652% |
| 分页 Attention | 4/8 bit 共 26 例 | 0.08813% |

相对 L2 使用独立 PyTorch 同精度同实现参考。分页性能样本为 8,192 新查询、32,768 总 KV、16 个 Q 头、2 个 KV 头、head dim 128、页长 128。该形状的抽样查询与 PyTorch 同实现参考的相对 L2 为 0.00284%。

## 单算子同卡浮点对照

| 路径 | 浮点基线 | 通用 INT8 | 计时边界 |
| --- | ---: | ---: | --- |
| 独立 Softmax 256×32,768 | 0.306 ms | 0.061 ms | 各自的输入就绪 |
| 8K×32K 分页 Attention | 23.988 ms | 771.669 ms | Q 和分页 KV 就绪 |
| 8K×32K 分页 Attention | 24.123 ms | 771.048 ms | 浮点 QKV 就绪，包含 KV 写页及候选量化 |

分页基线为 ixFormer FP16。写页对照由 PyTorch 更新 FP16 页后调用 ixFormer。独立 Softmax 基线为 CoreX PyTorch FP16 Softmax。

GEMM 比较同一层同一专家的 CoreX FP16 Linear 和通用 W8A8 GEMM，K=384、N=2,048。激活为固定种子的合成 FP16。

| M | FP16 µs | INT8 输入就绪 µs | PyTorch 动态定标加 INT8 GEMM µs |
| ---: | ---: | ---: | ---: |
| 1 | 10.97 | 13.20 | 52.93 |
| 8 | 11.05 | 13.61 | 62.77 |
| 64 | 11.59 | 11.78 | 77.92 |
| 2,048 | 48.73 | 188.48 | 310.82 |

## 整模输入与复跑

原版 BF16 权重已比对冻结版本的分片布局和大小。W8A8 权重来自 RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w8a8 的公开版本 b2b37fb1c4cd5a5769b841ef1f672627b8304d8e，七个分片均匹配发布方的 SHA-256。

固定请求驱动为 qwen3_int8/bench_fixed_request.py。它用实际的流式 token ID 和 usage 核对输入、输出长度，分别记录 TTFT、首 token 后的 Decode、请求到末 token 和 SSE 完成时间。性能报告应记录服务端图配置，并用关闭 profiler 的样本比较。诊断 trace 单独采集。
