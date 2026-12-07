# 首周交付：910C Prefill Attention（zw）

复跑基于封存 tag `qwen3-30b-910c-baseline-20261202`。本报告记录整模基线复跑、独立分页 Attention 的配置对照，以及 C8 生产尾块的 profiling。被测 C8 生产尾块用 INT8 QK、浮点在线 Softmax 和 BF16 PV。INT8 PV 保留为实验路径。

## 一、整模复跑

Qwen3-30B-A3B-Instruct-2507，单张物理板卡 4、die 8/9（TP=2），容器内设备型号 `Ascend910_9382`。vLLM 0.20.2，输入 32,768 token，输出 128 token，`max_model_len=32896`、`max_num_batched_tokens=32768`、`block_size=128`、关闭 prefix cache。图模式是 `FULL_DECODE_ONLY`、capture sizes `[1]`，Decode 日志确认复用已捕获的图。整模 Prefill 的 vLLM chunk 上限为 32K，C8 Attention 在算子内部按 8K 子块处理。C8 自用的 KV 页长为 512。下文独立入口的页长为 128。

| 配置 · 12 轮固定 token 轨迹 | Prefill 中位数（ms） | Decode 中位数（ms） | 整请求中位数（ms） | 三段相对本次 BF16 加速比 |
| --- | ---: | ---: | ---: | --- |
| 厂商 BF16 | 2099.56 | 1547.10 | 3652.27 | 1.000× / 1.000× / 1.000× |
| 自研 W8A8 · stock | 1738.13 | 1068.16 | 2808.62 | 1.208× / 1.448× / 1.300× |
| 自研 W8A8 · arg_cache（封存版本的对照档） | 1738.07 | 999.04 | 2739.58 | 1.208× / 1.549× / 1.333× |

| 配置 · 6 轮自然生成 | Prefill 中位数（ms） | Decode 中位数（ms） | 整请求中位数（ms） |
| --- | ---: | ---: | ---: |
| 厂商 BF16 | 2101.56 | 1547.16 | 3651.19 |
| 自研 W8A8 · stock | 1737.34 | 1049.46 | 2789.53 |
| 自研 W8A8 · arg_cache | 1737.98 | 996.10 | 2737.02 |

相对于封存 manifest 里的 BF16 固定轨迹，复跑的 Prefill、Decode、整请求分别变动 +0.18%、−2.05%、−0.89%。各阶段及整请求分别对样本取中位数。`stock` 和 `arg_cache` 是同一 W8A8 实现的两种 host 配置。

`replay32k_zw.sh` 复制三段运行输入后才改设备号，并由归档子脚本沿用共享复跑锁。

BF16 worker 日志中候选 Attention 派发标记 `FLAGOS_TLE_ATTENTION` 匹配为 0。固定轨迹每轮强制使用 128 个输出 token。自然生成在这一个请求上 6/6 轮的 token 摘要跨配置一致。同合同数值对拍见第五节。

## 二、独立 INT8 PV 入口的分段 profiling

A 是逐 token V 定标的 INT8 PV 入口。合成输入固定为 8K 新 query、32K 总 KV，Q tile 64、KV 页长 128。`token_prefill` 主核单次 launch 的墙钟中位数为 16,864.2 µs。融合核用 Cube/Vector 同步信号协调各阶段。NPU Event 计量核的两端，核内观测使用 PipeUtilization。各 pipe 可以并发，占用量会重叠。

| 段 | 计数器 | 耗时（µs） | 占墙钟 |
| --- | --- | ---: | ---: |
| K/V GM→L1 | aic_mte2_time | 1187.4 | 7.0% |
| QK 和 PV 合计 | aic_mac_time | 875.0 | 5.2% |
| 在线 Softmax、P 重量化及其他 Vector 指令 | aiv_vec_time | 14729.9 | 87.3% |
| Cube 写出 | aic_fixpipe_time | 2002.4 | 11.9% |
| Vector 写出 | aiv_mte3_time | 406.9 | 2.4% |

`aiv_vec_time` 在 A 上占用最高。它包含 Softmax、P 的定标和编码等操作，现有计数器无法将这些操作各自的墙钟代价单独分离。生产浮点 PV 的计数器见第六节。

补充 B/C 都采用逐头 V scale，B 用 INT8 PV，C 用 FP16 PV。主核 Cube MAC 分别为 874.834 µs 和 1226.288 µs。在 128×128×128 的独立 Cube 微基准上，FP16/INT8 的 MAC 时间比是 1.8025。若 B/C 的 QK 开销相同、实际 PV 也满足这个比例，可估算 B 的 QK 和 PV 分别约 437 µs 和 438 µs。合计仍以 PMU 读数为准。QK/PV 的近似相等是模型估计，缺少独立拆分测量。

同一 B/C 对照的 Vector 计数相差 3,690.5 µs/launch。这个差值涵盖改变 PV 精度后生成、编码和打包 P 的整套变化。它给出了量级，无法与 A 的交接计数直接相加成关键路径。

## 三、probability_rows 的 A/B

C 配置（逐头 V scale、FP16 PV），同一份真实模型第 2 层 rank 0 输入，固定 8K 新 query、32K 总 KV、页表和实际逐头 V scale。只改 `probability_rows`，输入就绪到 Attention 输出。

| 计时方法 | 64 行（默认） | 32 行 | 64 行相对 32 行 |
| --- | ---: | ---: | ---: |
| 原 NPU Event A/B | 27.725 ms | 77.455 ms | 2.79× |
| 补测 NPU graph replay（回放并同步） | 27.571 ms | 79.864 ms | 2.90× |

两档的图回放结果逐元素一致，末 256 query 的同合同相对 L2 均为 1.22e−05。

原 profiling 的 Cube MAC 两档约为 1,226 µs，Vector 计算由 5,755 µs 升至 7,229 µs。32 行的标量、搬运和 Vector 指令缓存缺失计数也更高。图计时和 profiler 对方向一致，累计计数无法给出各因素对墙钟的独立贡献。

该版本只接受 32 和 64，48、96、128 均在参数校验阶段被拒绝。`log2` 实验还改变概率计算和 P 打包。现有对照可用于选择 64 行，收益饱和点和 `log2` 的单独开销未测。

## 四、PV 配置阶梯

合成 8K/32K，独立 `low_bit_paged_attention` 入口。C 到 F 都用逐头 V scale 和 FP16 PV。三个后续开关依赖关系为 `carry_pv` → `paired_pv` → `running_max`。

| 配置 | 单算子 | 较前一档 | 耗时 / A | 耗时 / 同场 CANN FP16 | 旧参考相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · 逐 token V scale + INT8 PV | 67.99 ms | — | 1.000× | 5.53× | 5.77e−03 |
| C · 逐头 V scale + FP16 PV | 27.44 ms | −59.6% | 0.404× | 2.24× | 2.67e−04 |
| D · C + running_max | 26.91 ms | −1.9% | 0.396× | 2.16× | 2.88e−04 |
| E · D + paired_pv | 22.79 ms | −15.3% | 0.335× | 1.85× | 2.88e−04 |
| F · E + carry_pv | 19.21 ms | −15.7% | 0.283× | 1.56× | 1.65e−03 |

从 A 到 F 的耗时降低 3.54 倍。A 到 C 同时改变 V 定标粒度和 PV 精度。F 复现了封存 `hybrid_attention.py` 中同类开关的组合；它在合成输入上经独立入口完成页布局准备，并发射四次 carry 主核。C8 生产回放使用预排缓存和特化 `s8` 二进制，计时见第六节。最后一列来自旧通用参考，各配置与该参考的差异不能直接解释成某个开关的数值代价。

独立入口的主核 A → F 每次 launch 时长由 16,748.0 µs 降至 4,177.9 µs，`aic_scalar` 从 3,604 µs 降至 3,489 µs，占用由 21.5% 升至 83.5%。每次 launch 的标量绝对耗时变化很小。F 有四次 carry 主核 launch，整段耗时见上表。标量是否阻塞其他流水仍待验证。

## 五、同精度同实现 PyTorch 数值对拍

补测沿用封存 kernel，在板卡 3 的 die 7 上用图执行。参考从 cache 读回相同的 Q/K/V 整数码、尺度及页索引。PyTorch 用 128-key 页内锚点计算指数权重。B 的 P 按 `floor(exp2(delta) * 127 + 0.5)` 编码，分母仍使用未舍入的权重并跨页合并。旧通用参考默认每 64 key 分组，并用动态无符号 255 级 P，与 B 的合同不同。C 的同合同参考先把 P 转 FP16 再做 PV。

| 配置与输入 | 串行图回放中位数 | 旧参考 L2 · 末 256 query | 同合同 L2 · 末 256 query | 同合同 L2 · 全部 8K query |
| --- | ---: | ---: | ---: | ---: |
| A · 合成 | 67.934 ms | 0.57724% | 0.00614% | — |
| B · 逐头 V scale + INT8 PV · 合成 | 41.879 ms | 1.56133% | 0.00497% | 0.00450% |
| C · 合成 | 27.297 ms | 0.02673% | 0.00352% | — |
| B · 真实模型第 2 层 rank 0 | 42.201 ms | 1.02661% | 0.00111% | 0.00119% |

B 在两例全量 8K 同合同对拍均通过 1% 门槛。在同一组合成输入上，B 比 C 慢 14.583 ms。B 继续留作实验，切换生产 PV 仍需模型级精度和等边界性能证据。真实输入的覆盖范围为一个模型层、一个 rank。

## 六、C8 生产浮点 PV 尾块实测

回放真实模型的 8K 新 query / 32K 总 KV。`s8` 与整模尾块加载同一个二进制。两条边界都包含完整 Attention 和护栏回退：ready 从 Q/V 已准备好开始，complete 还包含本块 KV 写页、V 展开和 Q 准备。各列使用同实例同边界的 CANN FP16 和生产 C8 数据。

| rank | 边界 | CANN FP16 | C8 s8 | 加速比 |
| --- | --- | ---: | ---: | ---: |
| 0 | ready | 12.346 ms | 9.511 ms | 1.298× |
| 1 | ready | 12.316 ms | 9.518 ms | 1.294× |
| 0 | complete | 12.276 ms | 9.751 ms | 1.259× |
| 1 | complete | 12.193 ms | 9.751 ms | 1.250× |

原始正常输入回退零命中，rank 0 的 PyTorch 相对 L2 为 6.70e−05。另有强制回退用例覆盖输出检查。

rank 0 在物理 die 8 的 s8 主核单次 launch 中位数为 9,440.7 µs。为取到 AIV 计数器，profiler 直接采集同一个二进制的调用，性能表继续使用捕获后的图计时。该批 ready 为 9.519 ms，额外的 ArithmeticUtilization 采样批次 ready 为 9.560 ms。

| 段 | 计数器 | 耗时（µs） | 占用率 |
| --- | --- | ---: | ---: |
| Cube 标量 | aic_scalar | 9242.2 | 0.987 |
| Cube 写出 | aic_fixpipe | 8815.8 | 0.941 |
| Vector 算术（含在线 Softmax） | aiv_vec | 6721.2 | 0.715 |
| QK + PV | aic_mac | 4635.5 | 0.495 |
| GM→L1 | aic_mte2 | 4103.9 | 0.438 |
| Vector 标量 | aiv_scalar | 2358.9 | 0.251 |
| Vector 写出 | aiv_mte3 | 2257.9 | 0.240 |

Cube 标量和 Fixpipe 的占用都高。另一批 ArithmeticUtilization 的 MAC 占用为 0.509，与这里的 0.495 接近。两批分别采集和聚合，无法据此确认同一周期的事件先后，也无法估计 Cube 等待 P 的暴露时间。`aic_L0C_to_GM` 和 `aiv_UB_to_GM` 的累计搬运各约 740.6 万 KB（PMU 原始单位），与代码中的 GM workspace 交接一致。物理 HBM 流量及越过缓存的比例在本次采样中未测。

归档 `p_split_early` 干预把半页 P 的预读提前，rank 0 ready 中位数为 13.700 ms，原路径为 9.532 ms，24 对样本中 0 对变快。结论限于该调度和输入。

## 七、口径与限制

- 整模延迟按相同 Decode 图配置和同一固定轨迹对比，`arg_cache` 的三段数据来自同一配置。自然生成 6 轮单列。
- 随机输入上的独立入口和真实输入上的 C8 s8 分别对齐各自同场的 CANN FP16。两条边界见各自的表。
- 整模板卡由 `board-die.txt` 和容器可见设备确认。旧运行脚本输出中的 `physical_devices=[2,3]`、`die=2` 是源模板留下的字面量。
- 真实 V 的 head scale / token scale 比在当前第 2 层 rank 0 样本上中位数 2.202、最大 4.814，合成样本分别为 1.836 和 3.042。真实样本的归档 head scale 与从输入重新计算的值相差约 0.7% 和 1.5%。
- GM 流量、Cube 标量占用、跨流水依赖均有后续定位价值。排序需以对单个环节的干预和同边界墙钟差异为依据。

## 产物与脚本

| 文件 | 用途 |
| --- | --- |
| `replay32k_zw.sh` | 32K 整模复跑编排，目标为板卡 4、die 8/9 |
| `stage_profile.py`、`pv_profile.py` | A 和 F 的 pipe 计数器 |
| `pv_ladder.py`、`headwise_validate.py` | 原独立入口计时及旧通用参考 |
| `qk_pv_split.py`、`macrate.py` | B/C 差分及 Cube MAC 微基准 |
| `ab_rows.py`、`ab_knobs.py` | 合成输入的行数 A/B 与配置消融 |
| `real_rows.py`、`real-rows.json`、`real_rows_sweep.py`、`real-rows-sweep.json` | 真实输入的 NPU Event 行数 A/B 及参数有效性 |
| `verify_int8_pv.py`、`pv-contract-recheck.json`、`rows-graph-recheck.json` | 同合同 PyTorch 补测与图回放数据 |
| `critical-path.json` | s8 独立采集的 ResourceConflictRatio 和 ArithmeticUtilization 计数器 |
| `measurement-audit.json` | 整模、生产尾块的原始日志索引和核对数据 |

[复跑说明](README.md) · [English summary](REPORT.md)
