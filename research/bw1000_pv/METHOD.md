# BW1000 的 Prefill PV 迁移实验

固定起点 `handoff/bw1000-kernels@b899412`。本页记录优化前的起点，当前复跑请使用 [1119 交接手册](HANDOFF.md)。Qwen3-30B-A3B-Instruct-2507 单卡 TP1，每次一个请求，四次 8192 token 预填充，128 个输出，单次请求重放 127 次 Decode 图。图配置为 vLLM `FULL_DECODE_ONLY`，单算子另用设备图回放。Prefill 调度至首 token，Decode 首至末 token，整请求单独测 generate 墙钟。正式样本不挂 profiler。

## 对照与输入

* 官方 BF16 加原 vLLM-HCU 镜像及 AITER MoE 调优表。审计捕图和第一次预热的命中次数，随后解除追踪。
* 原生 W8A8 复用同镜像的 RedHatAI 检查点与 slimquant_marlin 派发，核对专家权重及 48 层 INT8 MoE。冻结自研和候选复用同一检查点，均走 packed-K 和 packed-V 的 Decode 图。
* 固定轨迹只做性能对比。自然生成不改采样值，关闭前缀缓存，固定 128 个生成位置，EOS 之前评分。用天垓 `5faa5c0` 的 stage_eval、stage_qa、recall 和 stage_pairs 生成、核对并评分。192 条 HotpotQA、96 条 SQuAD 和 96 条八字段检索，逐题输入哈希与原记录核对。输入文件和模型响应不进 Git。
* 单算子复用第 47 层真实尾块，8192×32×128 的 Q，KV 为 32768×4×128，倒序 64-token 页。独立对照为厂商 FP16。准备好的主核和从投影后 QKV 到输出的完整边界分别计时。后者包含量化、写页、暂存、恢复和必要保护。整模使用 BF16 接口。分别报告同合同 PyTorch 实现误差和改用低比特 PV 的算法增量误差。

## 迁移依据

* 天垓 `full_block127` 保留逐 token、逐 KV 头动态 INT8 缓存。首块以浮点 PV 运行。历史 [256,8192) 的恢复 V 决定后续逐通道步长和中心。浮点分母，保护前缀、因果尾窗和敏感层，内部页按局部峰值对未归一化指数做 P127 舍入，INT32 乘加后恢复。天垓的页长为 128，海光为 64。窗口按 token 对齐。
* 昇腾 `feb8d43` 和主线 `68f64f3` 的 C8 Orbit 路径把分层保护、尺度延迟恢复、实际派发取证与独立下游对照分开。昇腾采用静态逐通道 KV，使用 Cube、Vector 和 Fixpipe。海光保留动态物理 KV，优先在 wave 内消费 P。
* BW1000 前三块优先使用 token-query 124。24K 同时列入两张表，fragment 排在后面。尾块为 fragment 123，逆序遍历 K，每 CTA 4 个 wave，每 wave 两组 16 行，tile 为 128×32。32 个 Q 头分成 4 组，每组 8 个查询头共享一个 KV 头。K 的 16 个位置预置换以匹配 QK 的累加寄存器。FP16 V 两个相邻列 fragment 配对读取。每 tile 的 LDS 为 K 4096 字节、V 8192 字节及 K 尺度 128 字节，合计 12416 字节。

## 矩阵微基准

运行 `python3 -B research/bw1000_pv/runner.py --gpu "$gpu" --out "$output/micro" micro`。设备为 gfx936，80 个 CU，64 线程波前，KFD 报告 64 KiB LDS。DTK 的 `du_mma_sync` 对应 `v_mmac_i32_16x16x32_i8` 和 `v_mmac_f32_16x16x16_f16`。对行主序 A、列主序 B 和跨 lane 的累加结果用小整数逐元素核对。每个 wave 计算 M16，N 为 16、32、64、128；对比相同 K。图重放 11 轮交替，按 2MNK 计，含操作数首次读取及 FP32 写回，寄存器长循环成绩不能用作整算子吞吐。原始样本见 [micro.json](evidence/micro.json)。

| N128 的条件 | INT8 TOP/s | FP16 TFLOP/s | 比值 |
| --- | ---: | ---: | ---: |
| K128，寄存器复用 | 31.00 | 30.71 | 1.01× |
| K8192，寄存器复用 | 861.75 | 458.62 | 1.88× |
| K4096，每步从循环工作集读取 B | 88.12 | 46.97 | 1.88× |
| 同上，首地址错开一个元素 | 59.33 | 29.29 | 2.03× |

后两行包含缓存复用。错位还改变了编译器能使用的对齐保证。比较包含寻址和访存的联合影响，不能从中单独反推 HBM 带宽。短 K 的固定输出成本和每行局部尺度恢复是迁移的主要风险。
