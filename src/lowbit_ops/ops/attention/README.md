# 分页 Attention

分页入口为 `low_bit_paged_attention`，稠密入口为 `low_bit_attention`。缓存写读、页表和预排分别见同目录的 `cache.py`、`prefill_layout.py`。Qwen3 的浮点 PV Prefill 显式传 `pv_int8=False`。分页实测要记录写页、Q 准备和实际派发。

[调用入口](kernels.py) · [GPU 通用核](gpu.py) · [NPU 通用核](npu.py) · [独立 PyTorch 参考](reference.py) · [模型合同与入口](../../../../recipes/qwen3_30b_a3b/w8a8.json)

使用 `FLAGOS_TLE_PAGED_TUNING` 的容器升级后，旧源码指纹会触发一次警告，当前调用将使用传入的分块。目标设备、软件栈和源码指纹均匹配时，只有已测形状会采用文件中的 tile。[升级与 32K 图重放](../../../../benchmarks/profiles/paged_attention/README.md)
