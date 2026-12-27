# 天垓 150 的 MoE 研究

起点为 `handoff/tiangai150-kernels` 的 `5faa5c074ade4ec0cee248952ef0b1055c0e46f0`，恢复标签为 `t150-full-block127-20261226`。本目录只在 `research/mlp-moe-t150` 上开发。保留 [原始交接](../../docs/tiangai150-owner-quickstart.md) 和 [384 题记录](../pv_quant/STAGE_32K.md)。

## 当前状态

- [x] 固定三个整模对照，在同板复跑三题并核查四个 Attention 尾块。
- [x] 增加独立 MLP 工作树入口。原样导出对照，改名探针只进入候选。
- [x] 两 rank 真实 Prefill 和 Decode 诊断，采集首条自然样本的 192 组负载和各 4 组可回放输入。
- [x] 同合同 PyTorch 分块全量对拍，测量原版子图、厂商 FP16 和硬件计数。
- [ ] 384 题全量复现与新增留出集。
- [ ] 候选在同场整模达到 1.65×、1.67×、1.70×。

当前研究候选 `dual_wide` 在 12 对真实请求中平均净省 Prefill 49.45 ms、整请求 51.60 ms。保留封存 `full_block127`，待完整评测。见 [实验](EXPERIMENTS.md)。所有性能结论按 [结果](RESULTS.md) 标注的计时边界解释。[研究问题](CHALLENGES.md) 记录可迁移结论与限制。

## 新成员复跑

在天垓上按交接手册配置运行根目录、驱动 PATH 与库路径，使用完整克隆。优先通过 `ixsmi` 确认物理板及两个 die 均空闲。每一组 A/B 使用同一物理板，`BOARD` 是当次选中的物理板号。运行器复查空闲状态。如未指定 `--board`，运行器自行选择。每次输出独立的 RUN_DIR，原树不写回。

```bash
bash research/pv_quant/stage_run.sh reproduce --board "$BOARD" --shard 0 --samples 3
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --variant probe --samples 3
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --variant frozen --capture --profile --samples 1
```

前两条按输入摘要对齐后校验生成的 128 个 token 摘要。第三条只用于采样。设 `RUN` 为第三条的 RUN_DIR，`REPLAY` 为它的同级目录，其中有两个 rank 的 requests、trace 和输入张量。真实激活、模型参数、原始日志及二进制保留在服务器受限目录，禁止上传。

```bash
REPLAY="${RUN}-0-block-dev"
python3 -B research/mlp_t150/trace_report.py "$REPLAY" --output "$RUN/table.json"
for RANK in 0 1; do
  python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --rank "$RANK" -- --chunks 0,1,2,3 --verify
  python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --rank "$RANK" -- --chunks 0,1,2,3 --vendor
  python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --rank "$RANK" -- --chunks 3 --scenarios uniform,skew,tail,zero,extreme --verify
done
python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --counters -- --counters
```

硬件计数取最后一条的 RUN_DIR 下 `results/counters.txt`，通过 `trace_report.py --counters "$COUNTER_RUN/results" --output "$COUNTER_RUN/table.json"` 解析。计时时必须关闭硬件计数。

## 候选复跑

```bash
python3 -Bu research/mlp_t150/run.py --board "$BOARD" --variant dual_wide --paired --samples 12
python3 -Bu research/mlp_t150/micro_run.py --board "$BOARD" --replay "$REPLAY" --program pipeline -- --chunks 0,1,2,3 --verify --variants dual,dual_wide
```

`--paired` 每题跑两次，两次分别执行封存专家投影与候选。只在 8192 行 Prefill 切换，在预热中编译并核对两 rank 的真实派发。单独测试双累加用 `dual`，单独测试宽列 Down 用 `wide`。没有改动模型文件、Attention 与 Decode。用带 NumPy 的 Python 执行 `paired_stats.py RUN_DIR/rows.json`。见两组 [压力 0](evidence/stress0.json) 和 [压力 1](evidence/stress1.json)。
