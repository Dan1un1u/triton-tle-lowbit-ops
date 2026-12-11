# 昆仑芯 P800

本目录维护 Qwen3 W8A8 的 P800 特化实现。Python 发射器和片上 .xpu 源码在本目录，Prefill 各阶段依赖在 `prefill/`，可离线编译的矩阵、向量和头文件位于 `native/`。

[复跑工具](../../../../benchmarks/kunlun_p800/) 会从当前检出组装运行目录。`replay_abi/` 保存阶段版量化和导入依赖，以便在 xvLLM worker 中恢复原有模块名。公共算子的日常开发在 [ops](../../ops/)，P800 worker 的模型派发在 [vLLM 接入](../../integrations/vllm/kunlun_p800/)。冻结运行使用 [阶段基线](../../../../baselines/kunlun_p800/qwen3-30b-20261211/) 下的目标文件、固定请求与实测结果。

[芯片负责人手册与首周目标](../../../../docs/p800-owner-quickstart.md)
