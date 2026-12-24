# 天垓 150 的动态 V 缓存与 Prefill 共享尺度

本实验只适用于 Qwen3-30B-A3B-Instruct-2507 W8A8，单板双 die、TP=2、并发 1、32K 输入、8K 分块、128 输出、页长 128。vLLM 的 FULL_DECODE_ONLY 在 Decode 重放图。候选为研究开关。物理页、单算子和整模分别验收。

## V 的表示与计算

- `full_select` 保留动态逐 token、逐 KV 头 V 尺度。内部页将 V 的行尺度乘入 P 后编码为 0–255，采用 16 相位舍入和列补偿。`full_dyn127` 只把 P 改为 0–127 最近偶数舍入。
- `full_center127` 为[上一轮](SIGNED_V.md)静态 V 候选，物理页直接按 910C 通道表写 INT8，中心从首块整数码估计，Decode 归并时乘回逐通道尺度。
- `full_block127` 与 `full_block255` 保留动态 V 物理缓存。每个 rank 的 V 页按 [页, 2 头, 128 通道, 128 token] 存有符号 INT8，尺度为 [页, 128 token, 2 头] FP32。Decode 仍读原始动态码与逐行尺度。共用测试写入器的静态分支关闭，归并阶段通道乘数为 1。
- 每个混合层首次需要时，[标定核](block_v.py)按设备页表读取首块逻辑页 2–63，共 7,936 个历史 token，跳过始终用浮点 PV 的页 0–1。由物理码与逐行尺度恢复 V。每头每通道求出共享步长 s = max(maxabs(V), 1e-5) / 127 和中心 c = mean(V) / s。按层保留这两个 FP32 向量，后续分块复用，每请求重置。第 45 层始终保护，每 rank 每请求共标定 47 层。首块自身不消费该表，避免未来 token 参与本块计算。
- [暂存核](online.py)读取 V 时融合尺度恢复、中心化和再次编码。内部页使用 round_even(V/s − c) 并饱和至 [-127,127]，保护页保留 FP16 的 V/s − c。主循环按原窗口做 INT8 QK、浮点指数与分母、内部 INT8 PV、保护页 FP16 PV，最后 (分子/分母 + c) × s 写 BF16。P127 和 P255 对应两种 P 编码。保留原始动态还原值用于保护重算。既有暂存区依然存在，无第二份常驻 KV。
- 该实验每请求只有一个序列，不能直接推广到并发请求、前缀缓存或不满 8K 的分块。生产接入需要按请求隔离标定表并支持不同长度。

## 偏差与正确性

固定量化 QK 和因果掩码，以投影后的原始 BF16 V 算浮点 PV，分别合并两组真实输入、每头 18 个采样位置、全部混合层与两个 rank 的误差平方和及参考平方和，再开方。每列都是包含 V 量化的相对 L2。表中 128-token 对照均由投影 V 直接编码，最后两列经过原动态 KV 缓存。单一共享步长的 128-token 对照每头一份，逐通道对照每头 128 份。筛选结果不等同于整模精度。

| 总 KV | 每 token 每头 P127 | 每 128 token 每头 P127 | 每 128 token 每通道 P127 | 新 P127 | 新 P255 |
|---|---:|---:|---:|---:|---:|
| 16K | 0.7540% | 2.4881% | 1.0792% | 0.6828% | 0.6599% |
| 24K | 0.7193% | 2.5245% | 1.2715% | 0.6323% | 0.6098% |
| 32K | 0.7394% | 2.6785% | 1.3451% | 0.6591% | 0.6374% |

32K 上新 P127 取消中心化为 0.7288%，让前两页也参与定标为 0.6571%，跳过前两页未体现稳定的精度优势。若假设始终能读取原投影 V，使用同一中心化方法为 0.2361%，此项未计算额外保存与读回原值的代价。上一轮静态 V 加中心的总偏差为 2.1893%。相对还原后的同一份动态 V 的浮点 PV，新 P127 的增量偏差为 0.2372%，包含重编码、P 舍入和保护页处理。

[完整回放](direct_verify.py)基于两份输入、第 16、24、36、47 层与两个 rank 的交错组合。每组验证 8 份完整 8192×16×128 的 BF16 输出，采用倒序物理页，独立检查 K/V 页与尺度、中心和最后一个位置的 Decode。40 份同合同 PyTorch 对拍全部小于 1%，新 P127 最大 0.004151%，新 P255 最大 0.003930%。最后一槽 Decode 同合同误差均为 0。未逐位置验证整个自然生成过程。

## 速度

单算子为 die 14 上的 8K 新 query、32K 总 KV 图回放，4 份实机输入各 20 轮取中位数再平均。整段包含尾块写页、Q 量化、暂存、主核及回退检查，不含投影与先前分块已完成的标定。三个边界分别测量。核对了单算子和整模两 rank 对应主核的机器码、只读常量与资源。各次测试的硬件负载与频率可能不同，单算子对照只比较本表同场数据。

| 方案 | 主核 ms | 暂存及主核 ms | 整段 ms |
|---|---:|---:|---:|
| full_select | 16.839 | 16.885 | 20.030 |
| full_dyn127 | 15.654 | 15.709 | 18.753 |
| full_center127 | 14.913 | 15.024 | 17.884 |
| full_block127 | 14.913 | 15.073 | 17.881 |
| full_block255 | 15.872 | 15.987 | 19.030 |

固定输入输出轨迹，die 4、5 同一进程，五组平衡轮换各 10 轮。中位数分别统计，两 rank 每轮各 192 次 Prefill 派发、127 次 Decode 重放，保护检查无回退。未重跑 BF16 或原生 W8A8 计时。

| 方案 | Prefill s | Decode s | 整请求 s |
|---|---:|---:|---:|
| full_select | 3.91318 | 1.86301 | 5.77999 |
| full_dyn127 | 3.79719 | 1.86320 | 5.66663 |
| full_center127 | 3.73050 | 1.86519 | 5.60108 |
| full_block127 | 3.72769 | 1.85833 | 5.59037 |
| full_block255 | 3.82710 | 1.86358 | 5.69613 |

新 P127 对 full_select 整请求快 189.62 ms，对 full_center127 快 10.72 ms，两组均 10/10 轮胜出。新旧 P127 主核相同。主要收益为保留原静态 P127 的 Prefill 速度并减小 V 量化误差。上一轮在不同批次得到的静态 5.545 s 比本轮新 P127 的 5.590 s 更短，不能宣称刷新历史绝对纪录。

## Decode 归因

常规 torch.profiler 看不到图内细节，因此复用冻结的 CoreX 图内事件工具。die 2、3 插桩，3 轮每轮每 rank 采 1、19、37、55、73、91、109、127 步。分别对 48 层写页、分页计算、归并等做互斥计时，每个 rank 每次请求对 8 步求均值再乘 127，最后平均 6 份估计。TP 项含等待。事件节点改变运行开销，估计不与未插桩墙钟直接相减。单位为 ms。

| 方案 | KV 写页 | 分页计算 | 归并 | Attention 其他 | MoE | TP |
|---|---:|---:|---:|---:|---:|---:|
| full_select | 65.11 | 448.13 | 47.85 | 28.87 | 506.30 | 189.04 |
| full_center127 | 69.26 | 445.20 | 47.45 | 28.66 | 503.02 | 180.95 |
| full_block127 | 64.65 | 445.57 | 47.47 | 28.65 | 503.37 | 179.85 |

静态组相对新 P127 的写页多约 4.61 ms，分页和归并合计少约 0.39 ms。同一轮无插桩的静态与 full_select 只差 2.18 ms。上轮 72.16 ms 差距没有稳定复现，无法从事后插桩唯一归因。

再在正式计时所用的 die 4、5 上，每次重放前后异步记录设备事件，结束后统一读取。三组平衡轮换各 6 轮。图内时间是两个 rank 各自 127 次事件时长之和再取两者平均，余量是当轮 Decode 墙钟减去此平均，含图外工作、调度、测量及 rank 差异，不能直接当作 CPU 耗时。各列独立取中位数，单位为 ms。

| 方案 | Decode | 图重放 | 余量 |
|---|---:|---:|---:|
| full_select | 1856.81 | 1634.67 | 222.64 |
| full_center127 | 1864.66 | 1640.47 | 224.19 |
| full_block127 | 1854.30 | 1634.62 | 220.00 |

新方案与 full_select 的图重放中位数相差 0.05 ms。相对静态方案，新方案低 5.85 ms，与图内写页的差异量级接近。

## 长文检索

重跑 216–279 号 64 条合成检索，每条 8 个数字，128 token 自然贪心生成。四组分片各 16 题，每条的五个自研组同板。原生 W8A8 使用历史相同的 ixFormer 绑定，关闭 portable，两个 rank 的 Prefill 与 Decode 均核实为 ixFormer BF16 Attention，另在两张板各跑 32 题。逐题核对输入摘要和答案。自然生成不用于性能排名。

| 配置 | 整题全对 / 64 | 逐位置正确 / 512 | 无序找回 / 512 |
|---|---:|---:|---:|
| 本轮原生 W8A8 | 37 | 448 | 449 |
| full_select | 41 | 455 | 461 |
| full_dyn127 | 38 | 457 | 459 |
| full_center127 | 38 | 449 | 450 |
| full_block127 | 39 | 446 | 446 |
| full_block255 | 36 | 450 | 450 |

新 P127 相对本轮原生逐题多答对 7 题、少答对 5 题，整题净增 2 题，逐位置净少 2 个，低 0.39 个百分点。按整题做 10,000 次有放回配对抽样，Python Random(47) 每次 choices 64 个逐题命中数差值并求和除以 512，取有序结果下标 250、9749，逐位置差值区间约为 −5.66 至 +4.69 个百分点。不能宣布统计等效。上一轮原生主对照 40 题、468 个位置，同题 128 token 输出仅 7/64 的摘要与本轮完全一致。full_select 和 full_center127 则各有 64/64 一致。此前不同原生轮次的差异尚未定位。题目重复使用，这次未做新的独立任务集验证。

**决策**　保留 full_block127 作为首选速度候选，保留 full_select 作为研究对照，暂不更换交接版。full_dyn127 对比新 P127 多命中 11 个位置，整请求慢 76.26 ms。后续可依据独立实机输入的分层误差，把最敏感的少数层留在动态 V 路径，再换未使用过的样本复核。

## 复跑

从[前一轮](SIGNED_V.md)所用的天垓环境进入本目录，确保项目 Git 仓库含冻结提交 3a9fe829。以下设备编号为示例，先选择空闲的同板相邻 die。每个控制脚本分配独立工作目录。计时、图内插桩、图外事件与自然生成是独立实验。图内事件脚本来自交接仓库的 `backends/tiangai150/baselines/qwen3-30b-20261204/profiling-sources.tar.gz`，本轮使用服务器上已解压版本。

```bash
export PV_REPO=$(git rev-parse --show-toplevel)
r=/data1/flagos-qwen3-tiangai150/reports
export PV_TABLES="$r/orbitK-tables1" FLAGOS_T150_DEVICES=4,5
unset PV_BOTH_PHASES PV_RECALL_SUITE PV_RECALL_PART PV_WILLIAMS PV_TEACHER_DIR PV_LIVE_ARMS PV_GRAPH_SCOPES PV_REPLAY_EVENTS
arms=full_select,full_dyn127,full_center127,full_block127,full_block255
PV_WILLIAMS=1 bash replay_online.sh model "$arms" 10
# 在另一个终端，预热完成后、同一次计时容器退出前执行。DATA_DIR 为计时运行输出的目录
docker exec -i "flagos-t150-$(basename "$DATA_DIR")" python3 -B - < signed_elf.py > elf.json

PV_GRAPH_SCOPES="$r/t150-guarded-profile-RSOWF2/decode-source/qwen3_int8/decode_graph_native.py" bash replay_online.sh model "$arms" 3
PV_REPLAY_EVENTS=1 bash replay_online.sh model full_select,full_center127,full_block127 6

for suite in 7 8; do
  PV_RECALL_SUITE=$suite bash native_recall.sh
  for part in 0 1; do
    PV_RECALL_SUITE=$suite PV_RECALL_PART=$part bash replay_online.sh recall "$arms"
  done
done

# 使用正式计时的 RUN_DIR，不使用图内插桩版本
export PV_SOURCE="$RUN_DIR/repo" PV_DIE=0 PV_CAL="$r/pvnext-f9v3tnxs-capture"
export PV_INPUTS="$r/pvnext-ycspdcs4-capture"
bash kv_screen.sh block_screen 32768 24576 16384 > scr1.log
bash kv_screen.sh direct --block 0,24 1,47 0,36 1,16 > check1.log
bash kv_screen.sh signed_bench --block 0,24 1,47 0,36 1,16 > bench.log
export PV_INPUTS="$r/pvnext-y677bhlb-capture"
bash kv_screen.sh block_screen 32768 24576 16384 > scr2.log
bash kv_screen.sh direct --block 1,24 0,47 1,36 0,16 > check2.log
```

用自己的路径填写[服务器证据清单](block_paths.json)，其中 timing、profile、outer、parts、native 为 DATA_DIR，ixlogs 为原生 RUN_DIR 下的 native.log。原始清单相对于上述 reports 目录。运行 `python3 -B block_summary.py block_paths.json`，导出[不含输入文本和权重的摘要](block_results.json)。本地执行 `python3 -B -m unittest test_online test_transfer test_kv test_direct test_signed test_block` 可核验派发、测量及统计。
