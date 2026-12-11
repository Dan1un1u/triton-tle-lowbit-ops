# 910C C8 Prefill Gate/Up 与 SwiGLU 流水

交接版本使用 Qwen3-30B-A3B-Instruct-2507 W8A8、CANN 9.0、vLLM 0.20.2 和 `FULL_DECODE_ONLY`。已验证配置为 32,768 输入、128 输出、并发 1、单板双 die TP=2。整模使用物理板卡 3 的逻辑 die 6、7，单算子在 die 6 回放。历史 C8 基线标签为 `qwen3-30b-910c-baseline-20261202`。

## 输入输出与流水

32K Prefill 每个 rank 的 Gate/Up 路由输入为 INT8 `[262144,2048]`，权重逻辑形状为 INT8 `[128,2048,768]`，在设备上使用 FRACTAL_NZ。累计专家行数用 INT64 表示。Cube 以 INT32 累加，沿用 C8 的 `128×256×128` L0 分块、专家派发、L0A/L0B 双缓冲。Fixpipe 应用逐输出通道权重尺度后直接将 FP16 `[262144,768]` 写入 GM。遇到可能超出 FP16 范围的尺度时，写回与下一步逐行定标通过互逆的二次幂倍率配合。

Vector 以 FP32 合并逐行激活尺度并计算 SwiGLU，将乘积舍入 FP16，再以 `maxabs/127` 动态定标。每行输出 INT8 `[262144,384]` 和 FP32 `[262144]` 给 Down。码值采用最近偶数舍入和 `[-127,127]` 饱和，全零行输出零码和零尺度。交接名为混合精度 SwiGLU + INT8 动态量化。

8 段各处理 16 个专家。Cube 写完一段后记录事件，Vector 在另一条流上消费该段完整的 32 行块，Cube 继续写下一段。跨段的尾行随下一段处理。进入 Down 前，两条流在主流汇合。

## 在现有 910C 上复跑

使用镜像 `local/flagos-qwen3-int8:ascend-flagtree-2507`。脚本校验镜像 ID、包内校验和，以及部署目录 `/data/flagos-qwen3-int8-2507` 下的封存数据。单算子从 `reports/quant-attention-resume-migration-bpGYpi/c8-gate-pipeline-capture-v1` 读取四组实机输入，整模沿用同一归档目录下的权重路径、请求轨迹、C8 runtime 依赖和编译缓存。先确认目标 die 空闲，再在宿主机从本目录执行。

~~~bash
bash replay.sh operator 6
bash replay.sh e2e
~~~

第一个入口可指定任一空闲逻辑 die，比较原 C8、串行直写、同样分段的串行版，以及 2、4、8 段流水。第二个入口沿用归档的板卡 3 和固定 token 轨迹，交替比较串行直写与 8 段流水。两者各自创建结果目录。整模准备脚本从交接分支的 [C8 源码](../c8-decode-host-compat-v2/w8a8-input/) 和本包的 [实际运行文件](overlay/) 组装工作目录，并逐文件查验实测 SHA-256。

在上述 CANN 镜像内，可运行 `bash build.sh <个人输出目录>` 重编译五份二进制，并逐字节对比归档产物。仓库提供可重建的源文件和二进制，部署机提供模型、历史 fixture 及 runtime 依赖。

## 从个人分支复跑候选

在主仓库根目录运行 `python benchmarks/replay.py ascend_910c --candidate --dest /data/my-work/c8-candidate-01 -- e2e`。选定的目录保存本次源码。已用该命令准备源码且省略了 `-- e2e` 时，在副本的 `c8_pipeline/` 目录执行 `bash replay.sh e2e --candidate`。启动器会编译候选并在整模汇总中校验两 rank 加载的产物和派发次数。

## 实测记录

四组 32K 路由输入分别来自两个 TP rank 的第 0、47 层。8 段流水比串行直写配对净省 331–413 µs，96 对全胜。FP16 中间值、INT8 码及行尺度逐元素一致。对原 PyTorch 同合同全量对拍的最大相对 L2 为 0.6305%。

| 32K/128 整模 | 串行直写 P50 | 8 段流水 P50 | 配对净省 P50 | 净省的 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 1731.34 ms | 1715.45 ms | 15.79 ms | 14.88 至 16.45 ms |
| Decode | 1000.23 ms | 998.90 ms | −0.18 ms | −12.66 至 4.61 ms |
| 整请求 | 2734.25 ms | 2716.99 ms | 15.55 ms | 2.86 至 20.35 ms |

每个 rank 在候选路径中运行 48 层 Prefill，Decode 图每请求重放 127 次。整模 SwiGLU 整层最大相对 L2 为 0.617%，从 Gate/Up 起算的真实输入抽样最大为 0.787%。单算子回放从 Gate/Up 投影输入就绪开始，到 Down 输入就绪为止。5×5 验收的 SwiGLU 一栏另按独立算子边界与厂商 FP16 实现对比。 [算子原始样本和时间线](evidence/operator.json) · [整模原始样本](evidence/e2e.json) · [整模统计](evidence/e2e-summary.json)
