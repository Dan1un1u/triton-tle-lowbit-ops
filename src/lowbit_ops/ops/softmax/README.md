# 独立 Softmax

独立算子使用 `low_bit_softmax`；整数近似候选 `log2_softmax` 对应自己的参考。融合 Attention 内的在线 Softmax 在整模随 Attention 核验。

[调用入口](kernels.py) · [GPU 通用核](gpu.py) · [NPU 通用核](npu.py) · [独立 PyTorch 参考](reference.py) · [模型合同与入口](../../../../recipes/qwen3_30b_a3b/w8a8.json)
