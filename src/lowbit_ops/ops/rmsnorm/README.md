# RMSNorm

残差相加、归一化和量化调用 `qwen3_rmsnorm_quant`，返回 INT8 码、逐行尺度和 BF16 残差；浮点入口及 Q/K 按头归一化沿用各自的派发。

[调用入口](kernels.py) · [GPU 派发](gpu.py) · [NPU 派发](npu.py) · [共享设备实现](shared.py) · [独立 PyTorch 参考](reference.py) · [模型合同与入口](../../../../recipes/qwen3_30b_a3b/w8a8.json)
