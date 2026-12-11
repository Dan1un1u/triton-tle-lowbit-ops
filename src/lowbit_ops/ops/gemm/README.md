# GEMM

普通投影使用 `scaled_int8_gemm`，分组及路由专家使用 `grouped_int8_gemm`、`indexed_expert_int8_gemm`。输入为 INT8，分别应用逐行激活和逐输出通道的权重尺度。

[调用入口](kernels.py) · [GPU 通用核](gpu.py) · [NPU 通用核](npu.py) · [独立 PyTorch 参考](reference.py) · [模型合同与入口](../../../../recipes/qwen3_30b_a3b/w8a8.json)
