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

## 天垓 150 整模

模型为 Qwen3-30B-A3B-Instruct-2507 W8A8。使用[冻结启动器](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/57f900dcea0206a31b7153f955b3c9768dd3477e/qwen3_int8/run_t150_portable.sh)，单板双 die、TP=2、32,768 输入、128 输出、8,192 的 Prefill 分块、固定 token。按[插件接入说明](../../src/lowbit_ops/integrations/vllm/README.md)启用新包，原 worker 和旧 `portable.swiglu` 源码保持冻结版本。基准在派发处记录实际 launcher，在每个 worker 记录 Decode 图重放次数。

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

天垓服务器的原始数据在 `/data1/flagos-qwen3-tiangai150/reports/layout-swiglu-plqmy2sp-plugin/`，请求与各 rank 的图计数见 `requests.json`，实际派发见 `adapter-*.jsonl`。本次天垓实验只验证新包接入，旧版整模未同场计时。S5000、BW1000、P800 对新包的硬件验证待补。
