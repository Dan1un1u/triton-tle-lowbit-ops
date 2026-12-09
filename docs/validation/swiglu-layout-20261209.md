# W8A8 SwiGLU 迁移验证

本轮验证同一实现迁移到新 Python 包后，图重放数值和真实模型调用点是否正确。源文件固定为 [冻结版 portable/swiglu.py](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/portable/swiglu.py)。拆分后的 13 个 Triton JIT 函数与冻结源码逐个比较，Python 抽象语法树一致。离线构建的 wheel 在干净的安装目标上通过 5 项 CPU 测试，覆盖参考实现、零行及异常输入、旧导入和 vLLM 插件绑定。

## 昇腾 910C 单算子

板卡 6 的第一个 die，固定种子 47，首行全零。旧、新入口分别捕图，共用输入，图捕获后更新一次输入。每条路径预热后交替重放 51 次。下表是包含每次设备同步的墙钟中位数。参考在 CPU 上用 PyTorch 按同一合同独立计算，误差比较 INT8 码乘各自逐行 FP32 scale 后的恢复值。

| Gate/Up 输入 | 新入口实际派发 | 冻结版 / 新版（ms） | 对 PyTorch 恢复值相对 L2 | 新旧 INT8 码、scale |
| --- | --- | ---: | ---: | --- |
| FP16 `[1025,768]` | 910C 行块，含尾块 | 0.04881 / 0.04660 | 0.008865% | 均逐项相同 |
| FP16 `[65536,768]` | 910C 行块 | 0.42382 / 0.42041 | 0.009150% | 均逐项相同 |
| BF16 `[8,768]` | 公共逐行 kernel，经 NPU launcher 发射 | 0.04577 / 0.04570 | 0% | 均逐项相同 |

三组全零行均精确还原。前两组与独立 PyTorch 分别有 1、76 个码值差异，均满足恢复值相对 L2 < 1%。复跑使用仓库根目录 README 的 `benchmarks/swiglu.py` 命令，分别设表中行数和 dtype 并加 `--repeats 51`。当次服务器日志为 `/tmp/flagos-layout-swiglu-ex8QpPzo/graph-final-ab.log`，临时目录可能回收。

复审后在同一 die 上以 FP16 `[65536,768]` 重跑两种判定。每组交替计时 11 次，旧版自动派发均为 32 行特化。

| 候选与判定 | 旧版 / 候选（ms） | 旧版 / 候选对 PyTorch 恢复值相对 L2 | 新旧 INT8 码、scale |
| --- | ---: | ---: | --- |
| 强制公共逐行，`contract` | 0.43351 / 2.69424 | 0.009150% / 0.008933% | 两者均有差异，两臂各自通过 |
| 自动选择 32 行特化，`exact` | 0.42569 / 0.42448 | 0.009150% / 0.009150% | 均逐项相同，通过 |

固定种子和零行与上表相同。此次复跑日志为 `/tmp/pr4-swiglu-contract-Xhm08FS8/results.log`。额外的 CPU 回归用例覆盖两臂相差 0.05% 时两种判定的差别，以及任一臂恢复值相对 L2 达到 1% 时的失败处理。 [两组单算子实测 JSON](data/910c-swiglu-comparison-20261209.json)

## 天垓 150 最初的单臂接入检查

模型为 Qwen3-30B-A3B-Instruct-2507 W8A8。首次在[冻结启动器](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/57f900dcea0206a31b7153f955b3c9768dd3477e/qwen3_int8/run_t150_portable.sh)的实验副本中补传插件及安装目录，原 worker 和旧 `portable.swiglu` 源码保持冻结版本。单板双 die、TP=2、32,768 输入、128 输出、8,192 的 Prefill 分块、固定 token。基准在派发处记录实际 launcher，在每个 worker 记录 Decode 图重放次数。新旧同卡复跑的入口见[插件接入说明](../../src/lowbit_ops/integrations/vllm/README.md)。

| 阶段 | 两个 TP rank 命中的模型输入 | 新包执行路径 |
| --- | --- | --- |
| Prefill | BF16 `[65536,768]` | 天垓特化 `launch_warp_rows` |
| Decode | BF16 `[8,768]` | 公共 `launch_rows`，两个 rank 均观测到图捕获 |

有效图配置为 `FULL_DECODE_ONLY`。Prefill 在图外运行。预热 1 轮，计时 2 轮，每轮每个 rank 均重放 127 次 Decode 图。

| 轮次 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 1 | 4.310421 | 1.844830 | 6.163919 |
| 2 | 4.310613 | 1.842941 | 6.162298 |
| 中位数 | 4.310517 | 1.843885 | 6.163108 |

首次单臂计时的天垓服务器原始数据在 `/data1/flagos-qwen3-tiangai150/reports/layout-swiglu-plqmy2sp-plugin/`。S5000、BW1000、P800 对新包的硬件验证待补。

## 天垓 150 同卡旧版与新版对照

在上述同一模型和请求配置下，用[本次提交的入口](../../benchmarks/tiangai150/run_swiglu_ab.sh)运行。冻结版使用 `57f900d`，新版从 PR 的源码构建 wheel。板卡的可见 die 固定为 `0,1`。旧、新、新、旧各独立启动一次，每次一轮预热、四轮计时，每臂共八次计时。两个版本的输入和固定输出轨迹哈希、引擎配置、有效 KV 块数一致。16 次计时请求，每个 rank 每次均重放 127 次 Decode 图。

| 每臂八次请求的中位数 | 旧版（s） | 新版（s） | 新版耗时变化 | 旧版 / 新版 |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 4.314370 | 4.309971 | −4.40 ms | 1.00102× |
| Decode | 1.843351 | 1.844880 | +1.53 ms | 0.99917× |
| 整请求 | 6.167180 | 6.164296 | −2.88 ms | 1.00047× |

两次相邻的新旧对照，第一次新版整请求中位数少 5.20 ms，调换顺序后新版多 2.33 ms。此次数据支持整模耗时基本持平。Prefill 取调度至首 token，Decode 取首 token 至末 token，整请求用独立墙钟计时。表中三项分别取中位数。

| 两个 rank 的实际 JIT 发射 | 旧版 | 新版 |
| --- | --- | --- |
| 首个预热请求的 Prefill，BF16 `[65536,768]` | `portable.swiglu._swiglu_int8_width384_warp_rows` | `lowbit_ops.backends.tiangai150.swiglu._swiglu_int8_width384_warp_rows` |
| Decode 图捕获，BF16 `[8,768]` | `portable.swiglu._swiglu_int8` | `lowbit_ops.ops.swiglu.kernels._swiglu_int8` |

进程在计时前撤除 JIT 观测。旧臂的源码来自 `/work/portable/`，新臂来自只读挂载的 `/candidate-site/lowbit_ops/`。服务器报告目录是 `/data1/flagos-qwen3-tiangai150/reports/swiglu-ab-usdDiOc0/`，其中四个启动子目录各有请求记录、日志和两个 rank 的派发证据。仓库附逐轮时延、图计数、源码路径、wheel 摘要与请求配置。[同卡对照 JSON](data/tiangai150-swiglu-ab-20261209.json)
