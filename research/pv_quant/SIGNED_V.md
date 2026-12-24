# 天垓 150 的 P 舍入与 V 中心化交叉实验

同一份 910C 静态逐通道 V 表，在天垓上保留动态 K、原有 128-token 页、相同 QK、保护窗口及层派发。只切换内部页 P 的编码与 V 中心化。此前结果和缓存写入约定见 [静态 V 直写](DIRECT_V.md)。本轮没有改动冻结策略。

## 哪种编码更需要中心化

- P255 使用原方案，0–255 码加 16 相位舍入，存入有符号 INT8 时平移 128，准备 V 列和及相位补偿。
- P127 用每行每页峰值除以 127 得到步长，硬件最近偶数舍入到 0–127，直接用于 INT8 PV。无需平移与补偿，静态 V 暂存也跳过列和。两者均使用浮点分母，保护页做 FP16 PV。
- 中心 c 为首块 V 码逐通道均值乘 15/16 后取最近偶数。中间页把 V 码减 c 后截在 [-128,127]，保护页用未裁剪差值。输出归一化后加回 c 再乘静态尺度，Decode 始终读原码。首个 8K 块用浮点 PV。16K、24K、32K 分别有 42、47、47 层使用混合 PV。

固定 QK 与还原后的 V，按两组实机输入、每头 18 个位置合并误差平方和与浮点 PV 参考平方和，取比值的平方根。仅统计混合 PV 层。字母对应 [诊断程序](transfer.py)。X 放宽残差表示范围，仅做误差归因。

| 总 KV | B 静态 P255 | C 加中心 | F 静态 P127 | E 加中心 | X P127 加中心且不截断 | E 优于 F 的组数 |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 0.10129% | 0.10523% | 0.34902% | 0.20464% | 0.20044% | 166/168 |
| 24K | 0.07720% | 0.07736% | 0.35324% | 0.18443% | 0.18342% | 184/188 |
| 32K | 0.06669% | 0.07277% | 0.36324% | 0.17890% | 0.17520% | 182/188 |

中心化把 P 舍入误差乘上的 V 换成 V−c，也引入差值越界的风险。32K 的 P127 在允许宽残差时误差已降到 0.17520%，恢复 INT8 截断只回升到 0.17890%。原 P255 的对应宽残差诊断为 0.06519%，截断后变为 0.07277%，足以抵消校正收益。这说明同一硬件上就能因 P 编码不同而改变中心化的净效果。没有把两芯片所有参数都换成同一配置。

同一量化 QK、改用未量化的投影 BF16 V 作参考时，32K 动态 P255 为 0.6190%，静态 P255 为 2.1826%，静态 P127 加中心为 2.1893%。主要差距来自静态 V 的编码。此项不套用实现对拍的门槛。

## 实现正确性与单算子

两组输入、两个 rank 交叉取第 16、24、36、47 层，五组共 40 个完整尾块，逐个对拍 PyTorch 同精度同实现参考。最大相对 L2 为 0.00453% 以内，P127 加中心最大 0.00420% 以内。最后一槽 Decode 对拍均为 0，未覆盖生成的所有位置。

8K 新 query、32K 总 KV。单 die 图回放，取 4 组层输入各 20 轮中位数，再对四组等权平均。整段从尾块 K/V 写页、Q 量化到 BF16 输出，包含暂存和回退检查，不含投影和前 3 块。三列各自独立计时。对照两 rank 整模运行，按层和实现核验主核 ELF 的机器码、只读常量及资源记录，未要求含调试信息的完整二进制摘要一致。

| 方案 | 主核 ms | 暂存加主核 ms | 整段 ms |
|---|---:|---:|---:|
| full_select | 17.391 | 17.474 | 17.718 |
| full_direct | 16.391 | 16.555 | 16.796 |
| full_center | 16.390 | 16.556 | 16.800 |
| full_direct127 | 15.404 | 15.555 | 15.794 |
| full_center127 | 15.404 | 15.554 | 15.793 |

## 整模

Qwen3-30B-A3B-Instruct-2507 W8A8，vLLM 单板双 die 4、5，TP=2。32K 输入、8K 分块、128 输出、并发 1。FULL_DECODE_ONLY 仅 Decode 重放图。五组同进程固定输出，轮换顺序并反转，每组 10 轮，分列取中位数。两 rank 每轮各核验 4×48 层派发、127 次 Decode 图重放及无分块回退。此轮没有复跑浮点基线。

| 配置 | Prefill s | Decode s | 整请求 s |
|---|---:|---:|---:|
| full_select | 3.78909 | 1.83087 | 5.62675 |
| full_direct | 3.72845 | 1.88661 | 5.62486 |
| full_center | 3.73209 | 1.88856 | 5.62962 |
| full_direct127 | 3.62830 | 1.90166 | 5.53763 |
| full_center127 | 3.63689 | 1.90303 | 5.54458 |

P127 加中心相对 full_select 的 Prefill 中位数少 152.21 ms，Decode 多 72.16 ms，整请求少 82.17 ms，10 轮均更快。各列中位数之差不能直接加总。相对 P127 不加中心，整请求多 6.95 ms，尾块的主核相同。整模差值包含首块求中心等开销与运行波动，未拆出单项因果关系。

## 32K 长文检索

复用 [上一轮](DIRECT_V.md) 的 216–279 号样本与 ixFormer W8A8 主对照，逐题核验输入 token 摘要和标准答案。每条有 8 个待检索数字。四张板各跑 16 题，每道题的五个自研组都在同板运行。贪心自然生成 128 token，无强制输出。仅比较质量，不用这些运行统计时延。

| 方案 | 整题全对 / 64 | 逐位置正确 / 512 | 无序找回 / 512 |
|---|---:|---:|---:|
| ixFormer 原生 W8A8，历史主对照 | 40 | 468 | 468 |
| full_select | 41 | 455 | 461 |
| full_direct | 37 | 458 | 458 |
| full_center | 38 | 456 | 457 |
| full_direct127 | 38 | 449 | 451 |
| full_center127 | 38 | 449 | 450 |

P127 两组的整题分数持平，逐题比较各独赢 6 题。P127 加中心比 full_select 少 3 题、6 个位置，比原生主对照少 2 题、19 个位置，逐位置低 3.71 个百分点。原生另一轮为 35 题、447 个位置，存在重复运行波动。这些样本用于验证方向，不能证明下游持平。保留 P127 加中心作为速度候选，继续使用 full_select 作为研究默认。优先分离静态 V 的误差和 Decode 代价。

## 复跑

在研究分支的 `research/pv_quant` 目录执行。环境、模型及表的准备见 [直写试验](DIRECT_V.md)。计时需要在另一个终端于预热完成后、计时容器退出前保存 ELF 段摘要。单算子阶段可改用任一空闲 die。这里的板号仅为示例。

```bash
export PV_REPO=$(git rev-parse --show-toplevel)
r=/data1/flagos-qwen3-tiangai150/reports
export PV_TABLES="$r/orbitK-tables1" FLAGOS_T150_DEVICES=4,5
unset PV_BOTH_PHASES PV_RECALL_SUITE PV_RECALL_PART PV_WILLIAMS PV_TEACHER_DIR PV_LIVE_ARMS
arms=full_select,full_direct,full_center,full_direct127,full_center127
PV_WILLIAMS=1 bash replay_online.sh model "$arms" 10

# 另一终端，DATA_DIR 是本次计时输出的路径
docker exec -i "flagos-t150-$(basename "$DATA_DIR")" python3 -B - < signed_elf.py > elf.json

# 下游验证。原生对照可复用已核对输入的上轮结果
for suite in 7 8; do
  PV_RECALL_SUITE=$suite bash native_recall.sh
  for part in 0 1; do
    PV_RECALL_SUITE=$suite PV_RECALL_PART=$part bash replay_online.sh recall "$arms"
  done
done

# RUN_DIR 为本轮自研整模输出的工作区
export PV_SOURCE="$RUN_DIR/repo" PV_DIE=0 PV_CAL="$r/pvnext-f9v3tnxs-capture"
export PV_INPUTS="$r/pvnext-ycspdcs4-capture"
bash kv_screen.sh direct --signed 0,24 1,47 0,36 1,16 > direct1.log
bash kv_screen.sh signed 32768 24576 16384 > signed1.log
bash kv_screen.sh signed_bench 0,24 1,47 0,36 1,16 > bench.log
export PV_INPUTS="$r/pvnext-y677bhlb-capture"
bash kv_screen.sh direct --signed 1,24 0,47 1,36 0,16 > direct2.log
bash kv_screen.sh signed 32768 24576 16384 > signed2.log
```

按 [本轮清单](signed_paths.json) 填入新路径，计时、分组下游与原生项均指向 DATA_DIR。路径可用绝对路径，本轮清单相对于服务器 reports 目录。用 `python3 -B signed_summary.py signed_paths.json` 核查并导出 [逐题计数及汇总](signed_results.json)。仓库不保存原始输入、生成文本或权重。离线核验可运行 `python3 -B -m unittest test_online test_transfer test_kv test_direct test_signed`。
