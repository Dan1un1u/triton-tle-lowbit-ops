# 分页 Attention

此目录预留给公共入口、PyTorch 参考和通用 kernel。现阶段可运行版本见[冻结源码](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/quant_attention/attention.py)。写页、Prefill 和 Decode 共享 KV 的合同，整模核对在线 Softmax。本次迁移的可运行样例为相邻的 `swiglu/`。
