# 芯片基线索引

Qwen3-30B 两种精度的实测提交、已交接版本、环境及缺项见[五芯基线登记](../docs/integration-start.md#五芯基线登记)。从对应提交和镜像复跑。新的基线在本目录按芯片登记模型、合同、代码提交、镜像、芯片、请求、单算子计时边界、Prefill/Decode/全请求结果及原始记录位置。

从仓库根目录执行 `python benchmarks/replay.py 芯片标识`，可在个人目录恢复指定提交并看到启动器位置。支持 `ascend_910c`、`tiangai150`、`mthreads_s5000`、`hygon_bw1000` 和 `kunlun_p800`。端到端候选与冻结版的入口见 [vLLM 接入](../src/lowbit_ops/integrations/vllm/README.md)。
