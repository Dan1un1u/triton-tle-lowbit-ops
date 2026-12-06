# 2026-12-07 同源 kernel 复测

## 分页 Attention

三端从投影后的 FP16 QKV 开始，计入 Q 定标、KV 写页和暂存，结束于 FP16 Attention 输出。用 8,192 个新 query、32,768 总 KV、16 个 Q 头、2 个 KV 头和 128 维，比较单逻辑设备上的图重放中位数。

| 芯片 | 厂商 FP16 | 通用 INT8 QK、FP16 PV | 加速比 | 全量同合同相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| 昇腾 910C | 12.37 ms | 52.07 ms | 0.238× | 0.00544% |
| 天垓 150 | 25.74 ms | 28.45 ms | 0.905× | 0.00551% |
| S5000 | 21.58 ms | 20.98 ms | 1.028× | 0.01196% |

910C 把 Q 和展开后的 V 排成可直接按块读取的布局，并分开完整前缀和因果尾部。在同一轮布局对照中，从 53.72 ms 降到 52.72 ms。QK 预写 INT32 分段的同卡对照为 53.31 ms，分段版最快为 78.09 ms。融合主核的 Cube MAC 活跃比例仍约 10%，L0C→GM 计数约 22 GB。天垓和 S5000 用已验证的布局、分块和逐 tile 回退。

`--autotune` 可按给定的 staged 布局搜索 tile。配置按设备、编译器、源文件、张量形状和 staged 选项匹配。910C 的 512 query / 2,048 KV 图模式验证通过，选出 Q64×K256。改用其它布局时，已保存的配置按键匹配失效。

## SwiGLU 和 GEMM

| 设备与形状 | 同场对照 | 当前通用实现 | 全量同合同相对 L2 |
| --- | --- | ---: | ---: |
| 910C SwiGLU，65,536 行 FP16 输入、INT8 输出 | 旧通用 1.650 ms，CANN FP16 SwiGLU 加原生动态量化 0.181 ms | 最快候选 0.389 ms | 0.01791% |
| 910C SwiGLU，262,144 行 FP16 输入、INT8 输出 | CANN FP16 SwiGLU 加原生动态量化 0.821 ms | 公开入口 1.359 ms | 0.01753% |
| 910C SwiGLU，262,144 行 BF16 输入、INT8 输出 | CANN BF16 SwiGLU 加原生动态量化 0.834 ms | 公开入口 1.411 ms | 0.03814% |
| S5000 GEMM，M8192 / N2048 / K2048 | 厂商 FP16 0.366 ms，旧通用指针版 1.423 ms | 公开入口 W8A8 0.371 ms | 0.000512% |

SwiGLU 在共同的三段 128 通道逻辑中复用行峰值。910C 大行数调度给每个程序持续分配行块，每行求一次定标倒数。Profiling 中，262,144 行 FP16 配置的 GM 读写计数由厂商两核约 887 MB 降到融合核约 493 MB。融合核的 Vector 活跃比例约 92%，继续优化的依据是向量计算和归约。

S5000 的 GEMM 在同一个 INT8 点积、INT32 累加和浮点定标主体中通过 TME 描述符读取。单级调度通过图重放与全量对拍。双级调度出现设备同步报错，已从候选配置中排除。

三段 128 通道的 SwiGLU 核也在天垓和 S5000 完成图重放和全量对拍。天垓使用块指针，S5000 使用掩码张量指针。65,536 行 FP16→INT8 下，两个候选分别为 0.286 ms 和 0.453 ms。

## 复跑

```bash
common=(--operator attention --bits 8 --queries 8192 --keys 32768 --heads 16 \
  --kv-heads 2 --dim 128 --paged --fp16-pv --include-kv-update --num-stages 1 \
  --prefill-split-causal --graph --full-reference --warmup 2 --repeats 9)

python3 -m quant_attention.benchmark "${common[@]}" --device npu:0 --page-size 128 \
  --prefill-layout staged --prefill-accumulator outer --prefill-row-major-value \
  --prefill-affine-query --block-queries 64 --block-keys 256 --num-warps 4

python3 -m quant_attention.benchmark "${common[@]}" --device cuda:0 --page-size 128 \
  --native-paged-flash --prefill-layout staged --prefill-accumulator guarded \
  --prefill-full-prefix --prefill-value-tiled --block-queries 512 --block-keys 128 \
  --query-head-group 8 --num-warps 16

python3 -m quant_attention.benchmark "${common[@]}" --device musa:0 --page-size 64 \
  --native-paged-flash --prefill-layout staged-tme --prefill-accumulator guarded \
  --prefill-full-prefix --block-queries 32 --block-keys 64 --num-warps 4

python3 -m portable.verify --device npu:0
```

本轮代码和图模式单算子证据用于通用开发分支。其余模型输入、整模增益和五芯验收需要同口径实测。
