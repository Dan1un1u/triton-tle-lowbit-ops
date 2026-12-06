# S5000 FP16 单算子记录

同卡官方 FP16 是速度基线。这里保留 8K 形状或当前图配置可用的既有对照和精度证据，注明采样时的实现。验收以冻结版本同场、边界对齐的实测为准。

## Attention

下表是已验证的 shared-boundary 版本，使用 8,192 个新 query、64-token 页和厂商 MATE FP16。计入定标、写页、暂存至 Attention 输出。累计 KV 越长，Attention 会读取更多历史页。

| 累计 KV | MATE FP16 | 自研 | 加速 |
| --- | ---: | ---: | ---: |
| [8K](attention-prefill-8192-fp16.json) | 7.545 ms | 2.689 ms | 2.806× |
| [16K](attention-prefill-16384-fp16.json) | 22.089 ms | 6.339 ms | 3.484× |
| [24K](attention-prefill-24576-fp16.json) | 36.781 ms | 9.871 ms | 3.726× |
| [32K](attention-prefill-32768-fp16.json) | 50.672 ms | 13.732 ms | 3.690× |

此前的 [Decode 双页版本](attention-decode-fp16.json) 含写页、定标和尺度准备为 1.574–1.596×。冻结版加入 cached anchor 和 head-major K 布局，有独立图重放对拍和派发证据。Prefill cached anchor 在所测真实层、正常页、重排页与缺页压力样本上，同精度 PyTorch 最大相对 L2 为 0.1523%。最终 Decode 的 head-major K 在 514、515 项页表上的同精度 PyTorch 最大相对 L2 为 0.000852%。 [Prefill 对拍](prefill-cached-anchor-proof.json) · [Decode 与写页对拍](head-major-key-proof.json)

## 其他算子

| 算子 | 可用 FP16 对照 |
| --- | --- |
| GEMM | 保留 8K 输入的 QKV、O 的早期配对原样本，以及 MoE 投影证据。QKV、O、专家投影的代表形状和计时边界各自记录。最终版的五类算子完整矩阵待补齐。 [稠密投影](softmax-dense-gemm-fp16.json) · [MoE](moe-8k-proof.json) |
| 独立 Softmax | `[256,32768]`，早期配对相对同卡 FP16 为 1.508–1.574×，换输入后的最大同合同相对 L2 为 0.00464%。 [原始配对](softmax-dense-gemm-fp16.json) |
| RMSNorm | 已有 BF16 和融合路径数据，冻结版同边界官方 FP16 单算子对照待补。 |
| SwiGLU | 已有 BF16 和融合路径数据，冻结版同边界官方 FP16 单算子对照待补。 |
