# Qwen3-30B 项目目录迁移验证

本轮将已有 W8A8 实现迁入 `lowbit_ops`，以同合同正确性、真实加载位置及固定请求的图重放验证迁移。Qwen3-30B W4A4 仍待确定量化合同。P800 仍由平台成员在原工作树开发。

## 安装与恢复

从 Git 暂存树导出源码，在空目录离线构建并安装 wheel。初版 10 项 CPU 测试通过，覆盖五个 PyTorch 参考的导入、旧模块身份、分组 GEMM 的空专家、共享输入的专家映射、全零行和跨实现 L2 判定。wheel 包含海光 HIP 源码和摩尔 MUSA 源码。

已从独立 checkout 恢复下列四个源码版本，并逐项确认手册、启动器存在。910C 的 `c8_pipeline/` 与交接版的 Git 树对象均为 `76815002ed565ad8a33ec533d612927b2003623e`，其中源码、编译产物、清单和原始证据逐字节相同。服务器上的厂商镜像、权重和外部运行资源沿用对应手册。 [基线索引](../../baselines/qwen3_30b_w8a8.json) · [分平台启动命令](../../src/lowbit_ops/integrations/vllm/README.md)

| 芯片 | 冻结提交 | 本轮验证范围 |
| --- | --- | --- |
| 昇腾 910C | `e70a4ba` | 五算子实卡小输入对拍；从干净检出生成 64 个生产 C8 worker 文件，并与冻结输出逐字节对比通过。本次未重新计时 C8 整模。 |
| 天垓 BI-V150 | `57f900d` | 五算子实卡小输入对拍；冻结与新包 W8A8 同板整模 ABBA。 |
| 摩尔线程 S5000 | `1f351d7` | 五算子实卡小输入对拍；单卡官方 BF16 与新 worker W8A8 图模式对照。 |
| 海光 BW1000 | `1b41186` | 已恢复生产 worker、HIP 依赖及冻结入口，并在独立目录生成候选接入。新包的海光实卡正确性和整模性能待复跑。 |

## 910C 完整 worker 准备

`c8_pipeline/` 的主目录沿用冻结提交 `e70a4ba`。准备脚本优先使用目录内的 12 个覆盖文件，其余 52 个文件从相邻的 `c8-decode-host-compat-v2/w8a8-input/` 读取。此次将这 52 个固定输入从同一冻结提交补入仓库。在 `b881520` 的独立源码树中可复现缺少 `hybrid_attention.py`。修复后的干净源码树可离线从任意工作目录生成完整的 64 个文件，文件名、逐文件 SHA-256 和输出字节均与冻结版一致。

在仓库根目录运行以下回归，只需要 Python 标准库。测试调用整模启动器实际使用的 `prepare_overlay.py`，并依据完整输出清单校验。910C 整模时间沿用原交接记录。

```bash
python -m unittest discover -s tests -p test_c8_overlay.py -v
```

## 设备小输入对拍

每端从独立安装目录执行 `python -m lowbit_ops.validation.smoke --device DEVICE`。服务器 CPU 执行同合同的 PyTorch 参考。表中单位均为**百分比**，门槛为相对 L2 < 1%。GEMM 为两种 M 的最大值。Attention 在这里覆盖稠密 GQA 的因果掩码与浮点 PV。长上下文分页和图重放另见整模记录。

| 设备 | GEMM | RMSNorm | SwiGLU | 独立 Softmax | Attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| 910C，逻辑 die 12 | 0 | 0.00000405% | 0.00000408% | 0 | 0.033027% |
| 天垓，逻辑 die 0 | 0 | 0.00000405% | 0.00000408% | 0 | 0.033037% |
| S5000，物理卡 2 | 0 | 0.00000405% | 0.00000408% | 0 | 0.033033% |

原始日志分别为 910C 的 `/tmp/lowbit-layout-all-M6Shlhaj/smoke.log`、天垓的 `/data1/flagos-qwen3-tiangai150/reports/lowbit-layout-all-Vl8jOvhZ/smoke.log`、S5000 的 `/data/flagos-qwen3-s5000/reports/lowbit-layout-all-CxenEnLW/smoke.log`。可用同一入口与固定种子重建。

## 天垓迁移前后

Qwen3-30B-A3B-Instruct-2507，W8A8，单板双 die、TP=2、32,768 输入、128 输出、8,192 chunk、`FULL_DECODE_ONLY`。每臂启动两次，每次预热一轮、采四轮，按每臂八个计时样本取中位数。两个 rank 都实际命中 Prefill 四段 × 48 层的 Attention/Softmax、投影、SwiGLU、Down 和两处量化 RMSNorm。Decode 捕图核对 48 层，每个计时请求在每个 rank 重放 127 次。固定 token 轨迹用于比较运行时间。

| 同板 W8A8 | Prefill | Decode | 全请求 |
| --- | ---: | ---: | ---: |
| 冻结版 | 4.31349 s | 1.84654 s | 6.16911 s |
| 新目录版 | 4.31645 s | 1.84703 s | 6.17236 s |
| 新目录减冻结 | +2.97 ms | +0.49 ms | +3.25 ms |

两臂全请求中位数相差 0.053%。[逐轮样本与两 rank 命中](full-layout-tiangai150.json)。完整服务器结果位于 `/data1/flagos-qwen3-tiangai150/reports/swiglu-ab-U7iasSrU/`。

## S5000 整模接入

单卡物理卡 1，使用交接版本的官方镜像、32K 输入、128 输出及 8K chunk 配方。启动器校验输入和固定输出、阶段覆盖及每轮 127 次 Decode 图重放。候选日志记录了新 worker 的路径 `/flagos-src/lowbit_ops/integrations/vllm/mthreads_s5000/portable_runtime.py`。

| 同卡配置 | Prefill | Decode | 全请求 |
| --- | ---: | ---: | ---: |
| 官方 BF16 | 3.19576 s | 2.11373 s | 5.31340 s |
| 冻结 W8A8，同卡复跑 | 2.37750 s | 1.25224 s | 3.63342 s |
| 新目录 W8A8 | 2.37763 s | 1.25382 s | 3.63510 s |
| 官方 BF16 / 新目录 W8A8 | 1.344× | 1.686× | 1.462× |

当次 1.5× 全请求目标对应 3.54227 s，实测还差 92.84 ms。交接手册原先登记的同一 8K 配方为 5.3098 / 3.6432 s，1.457×。原始结果位于 `/data/flagos-qwen3-s5000/reports/layout-replay-nbttr05f-{bf16,w8a8}/requests.json`。

同一物理卡随后复跑冻结 W8A8。候选相对冻结 Prefill +0.13 ms、Decode +1.58 ms、全请求 +1.68 ms（+0.046%）。两个 W8A8 配置各有八轮，BF16 有三轮。冻结对照保存在 `layout-control-04w8frr6/requests.json`。[本轮三臂样本与覆盖](full-layout-s5000.json)
