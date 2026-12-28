# 天垓 150 交接手册 · cols3x4

**开发起点**　`handoff/tiangai150-kernels`，恢复标签 `t150-cols3x4-20261229`。新入口 [owner.sh](../research/mlp_t150/owner.sh) 同时服务于 Attention 和 MoE。研究快照为 [research/mlp-moe-t150](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/ee5b6542ecaa45bbab67296c0375713f25875c1d/research/mlp_t150)。原版可从 `t150-full-block127-20261226` 及[上一版手册](tiangai150-block127-owner.md)恢复。

## 1　第一次跑通

芯片负责人负责内核、验证和结果，leader 维护服务器、镜像及公共数据。使用个人授权的堡垒机账号和已核对的主机指纹直连，密码只在本机输入。以下命令在天垓宿主机执行。先将 `your-id` 换成个人标识，为本次工作使用新目录。

```bash
export FLAGOS_T150_ROOT=/data1/flagos-qwen3-tiangai150
dev=your-id
mkdir -p "$FLAGOS_T150_ROOT/developers/$dev"
cd "$FLAGOS_T150_ROOT/developers/$dev"
git clone -b handoff/tiangai150-kernels "$FLAGOS_T150_ROOT/baselines/t150-cols3x4-v1/handoff.bundle" t150-x4
cd t150-x4
git switch -c "work/t150-$dev-x4"
git status -sb
run=research/mlp_t150/owner.sh
python3 -B research/mlp_t150/test_owner.py
bash "$run" reproduce --output "$PWD/../$dev-first.json"
```

联网环境可把 clone 的离线包路径换成 `https://github.com/Dan1un1u/triton-tle-lowbit-ops.git`，需要完整历史。离线副本的 origin 为只读文件，提交到个人分支后可用 Git bundle 带回工作站发 PR。已有改动先提交到自己的分支，再从新标签开分支，按需 cherry-pick。不要修改公共基线、运行副本或他人容器。

- 需要 Python 3.8+、Git、tar、Docker、CoreX 和 ixsmi。`COREX_HOME` 可指向 SDK。默认复用 `baselines/qwen3-30b-tiangai150-20261204` 的运行环境，以及 `baselines/t150-block127-v1` 下的 `fresh1/inputs` 和 `fixtures`。可用 `FLAGOS_T150_RUNTIME` 和 `--assets` 指定其他相同内容的目录。旧资源目录仍需保留。
- 自动选同一物理板的两颗空闲 die，也可 `--board N`。只在一组对照期间锁定该板，分片间可换板。入口检查显存、利用率、容器设备掩码和同入口的并发锁。其他调度工具仍可能在初始化期间占卡，若失败须重新选板跑整组。无需预约或停用他人容器。
- 先预热两次，每个配置自然生成三题。首轮需编译，等到 `COMPLETE` 才算完成。省略 `--output` 时报告在首个 `RUN_DIR` 下。输出路径要用新文件。失败时查看最后一个 `RUN_DIR` 子目录的 `run.log` 或 `tail.log`。三题只验证链路。
- 固定 Qwen3-30B-A3B-Instruct-2507，单板双 die、TP=2、并发 1、32,768 输入、每块 8,192、页长 128、输出 128，关闭前缀复用。vLLM 图模式 `FULL_DECODE_ONLY`，每个 rank 每题 127 次 Decode 图重放。首 token 算入 Prefill，整请求按墙钟计时。插桩、抓取输入、数值对拍和编译耗时均不进入正式表。

## 2　验收参考

[研究版 384 题自然生成](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/ee5b6542ecaa45bbab67296c0375713f25875c1d/research/mlp_t150/RESULTS.md)按请求取均值。同一分片全部配置在同板完成。BF16 和原生 W8A8 均经项目的 vLLM 适配层，原生 W8A8 使用 ixFormer 整数投影和 MoE、浮点 Attention。

| 配置 | Prefill s | Decode s | 整请求 s | 相对 BF16 | 命中数 / 384 |
|---|---:|---:|---:|---:|---:|
| bf16 | 5.9762 | 2.9005 | 8.8860 | 1.000× | 196 |
| native | 5.3554 | 2.6307 | 7.9953 | 1.111× | 193 |
| block，上一版 | 3.6997 | 1.8605 | 5.5673 | 1.596× | 197 |
| **x4，当前版** | **3.4938** | **1.6351** | **5.1358** | **1.730×** | **203** |

Prefill 1.711×、Decode 1.774×。相对上一版整请求省 431.54 ms，其中包含 Decode 路径改进。`full_block127` 现在只描述保留的 Attention 配方。直接运行旧版 `stage_run.sh` 会漏掉新 MoE。`replay-32k.sh pair`、`full_select` 和旧 `frozen` 仅用于历史追溯。

下游另看[完整配对统计](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/ee5b6542ecaa45bbab67296c0375713f25875c1d/research/mlp_t150/evidence/precision.json)。X4 与原生 W8A8 在原问答分别命中 567/1024、559/1024，在追加 SQuAD 命中 440/692、437/692，合成检索命中 212/416、215/416。旧题参与过选型，继续追踪检索少对的字段。这里评估 W8A8 的阶段成果，尚未证明统计等效或完成 4bit 验收。

## 3　改哪里，怎么证明用到了自己的实现

`reproduce` 从 Git 提交 `381ec02e` 导出独立的 X4 代码，底层模型和评测资源沿用 `790df978`。`develop` 的对照同样来自封存提交，候选读取当前工作树，包含未提交改动。可在自己的分支试改，不必先更新任何版本号或摘要。新手先跑以下练习。

```bash
# 只改变一处，把 Down 改成两段，观察两端 _tp_step 的变化
bash "$run" develop --only model --columns 1024,1024 --samples 3
# 改过内核后，保持默认三段，反转 A/B 顺序
bash "$run" develop --candidate-first --samples 3
# 单独迭代 Attention，默认回放两端四组 8K query、32K KV
bash "$run" develop --only tail --rounds 25
```

| 要改的环节 | 实际入口和可调参数 |
|---|---|
| Attention | `research/pv_quant/` 中的 `pv_policy.py`、`online.py`、`block_v.py`、`pv_runtime.py`、`schedule.py`、`short.py`、`head.py`。策略自动生成分层覆盖预期。保留首块因果保护和混合 PV 合同。可用 `--layers '0,24 1,47'` 选择已有回放样本 |
| 路由、Gate/Up、SwiGLU | `research/mlp_t150/worker.py` → `candidate.py` → `mlp_kernels.py`，含 `router_split.py`、`top8.py`、`fanout.py`、`rounding.py`。`--gate-warps` 默认 8 |
| Down 与跨 die 归并 | [tp_concurrent.py](../research/mlp_t150/tp_concurrent.py) 的 `launch_first` 供独立 Down 和整模共用，`_tp_step` 交叠下一段投影与上一段传输。`--columns 768,768,512` 可换为两或三段，每段为 256 的正倍数，合计 2048。`--tx-group` 可选 64/128/256/512，`--drain` 可选 8/16/32/64 |
| 传输与 Decode | `tp_modes.py`、`tp_precision.py`、`tp_path.py`、`peer_combine.py`、`decode_packet.py`、`decode_kernels.py`、`decode_routing.py`。`--codec cols3x4` 为默认，`cols3bf` 用于不压缩对照，`cols3` 为旧有损方案。扩展编码见 `COLUMN_EXP` 及相应打包、解包实现 |
| 接入和扩展 | [run.py](../research/mlp_t150/run.py) 的 `SOURCES` 覆盖 `qwen3_int8/` 的 `t150_moe.py`、`int8_gemm.py`、`vllm_t150_portable.py`、`vllm_t150_ixformer.py` 和 `portable/swiglu.py`。新增 MLP 辅助模块可放到 `research/mlp_t150/extensions/` 下，以唯一文件名直接 import。只有实际导入和派发才生效 |

每个 die 保留本地专家权重分片。8,192 token 经 top-8 路由形成 65,536 行，本地融合 Gate/Up 和 SwiGLU 输出 INT8 [65536,384] 与逐行尺度，接 W8A8 Down，按 2,048 输出列分段加权归并。X4 保留 BF16 局部和的符号、尾数，用 4 位存指数差，例外值另传原指数。传输精度与 W8A8 权重位宽分开。每端通信双缓冲约 81 MiB，无需复制另一端 13.564 GiB 专家权重。

**读报告时先看生效证据。** `comparison.json` 中 `records[].ranks` 记录各 rank 的 `loaded`、`jit`，候选另列 `unloaded`。`summary.changed_sources` 比较 MLP 导出文件，`changed_kernels` 比较实际机器码段、预热与捕图次数，`changed_not_loaded` 标出变更却未加载的文件。`changed_attention` 表示 Attention 源文件有变化，`tail_sections_changed` 检查所选尾块的编译段。只有参数或主机调度改变时，主核可能不变，应再看 trace。指定 `--expect 新核函数名` 可要求两端命中，也可重复传入。核名和固定发射次数只对封存 X4 硬校验，候选允许改名、拆分、合并与重新分块。双 rank、模型层及分块覆盖、同输入、同板、图重放、通信完成和数值验证仍须满足。

## 4　数值、单算子和 profiling

```bash
# 诊断默认跑当前工作树，追加 --sealed 可单查封存 X4
bash "$run" panel
bash "$run" capture
# 将上一条命令打印的 REPLAY 目录传给两端回放
bash "$run" ops --replay /实际的/REPLAY目录 --rounds 25
bash "$run" profile
```

- `panel` 以真实请求检查 48 层 × 4 块及 Decode。对 PyTorch 同精度同实现看相对 L2 < 1%，另对未压缩部分和检查 X4 传输逐值一致。对原生 W8A8 的下游表现另表统计。参数实验要对 `panel`、`profile` 和 `develop` 传同一组选项。
- `capture` 抓取两端各四组路由输入，`ops` 用同一批输入回放，`--chunks 0,3` 可选子集。输出 `op_summary.json`。单算子从已就绪输入计到对应输出，独立 FP16 对照用 ixFormer。每个样本取 25 次中位数，再对八组取均值。单算子不包含跨 die 传输，因此不接受流水或编码参数。真实输入只保存在服务器。
- `profile` 查看 `TRACE` 指向的两个 `kernel-rank*.json` 和同目录 `requests.json`。`workers[].segments` 记录 Decode 图内第 1、19、37、55、73、91、109、127 步，逐 rank 查计算、归并与等待。正式计时另跑 `develop`，不要用插桩耗时计算加速比。重叠流水时间不能直接相加。

[交接实测](../research/mlp_t150/validation.json)覆盖封存复跑、候选修改、路由采集和独立算子回放。以下结果以封存代码在同一板两端各四组样本为准。

| 就绪输入至输出 | 厂商 FP16 ms | 低比特 ms | 倍数 | 测量边界 |
|---|---:|---:|---:|---|
| Gate/Up GEMM | 5.621 | 1.284 | 4.38× | 原独立 W8A8 投影，供对照 |
| SwiGLU | 0.314 | 0.219 | 1.43× | 独立版含行定标与 INT8 写回，FP16 对照写浮点 |
| Down GEMM | 2.514 | 1.132 | 2.22× | 同一 Down 列核全宽回放，含输出排列 |
| Gate/Up → SwiGLU | 5.923 | 1.364 | 4.34× | 融合生产端，至激活输出 |
| 已排序输入 → 本地归并 | 8.932 | 3.004 | 2.97× | 含本地加权归并，排除 TopK 和 TP |

独立 SwiGLU 见 [aligned_bench.py](../research/mlp_t150/aligned_bench.py)，改整模融合实现时还要检查 `gate_act`、`panel` 和整请求。这里仅列本轮 MoE 相关回放。Attention 尾块回放用于验证当前路径和误差，其他历史单算子的范围见[原手册](tiangai150-legacy-bf16-pv.md)。

## 5　首周交付

- [ ] 从新标签复跑四套配置。交接抽检同板三题整请求分别为 8.831、7.941、5.567、5.159 秒，X4 相对 BF16 为 1.712×。两端各 19 组 MLP 编译产物与研究归档一致。四个 Attention 尾块中位数为 15.458、16.367、15.847、15.456 ms，最大相对 L2 为 0.004151%。全层 MoE 最坏层为 0.00361%，X4 归并值变化数为 0。
- [ ] 跑一次 `panel` 和 `capture → ops`，记录两个 rank、输入分片、Git 提交、工作树修改和实际派发。对比 `profile` 中 Down 计算、TP 传输和最后一段等待，按关键路径选择一处改动。
- [ ] 做同板 A/B，提供 `comparison.json` 及复跑命令。交接演练把 `_tp_first` 改名并改为两段，两个 rank 的 `_tp_step` 预热次数均从 384 降至 192，三题输出逐条一致，整请求由 5.146 变为 5.183 秒。演练只验证开发入口，默认保留三段。
- [ ] 扩大样本前先交换 A/B 顺序，分别报告 Prefill、Decode、整请求和正确性。目标为守住约 1.70× 的整模表现并继续减少通信等待，同时跟进检索误差。目标值不阻断较慢的候选或问题定位。

正式复验使用独立的新结果目录。`reproduce` 默认跑四套，`develop` 默认只比封存 X4 和当前候选，可加 `--controls all`。为完整样本评测先单独通过尾块和数值检查。中断时保留已完成分片，重跑缺少的整组，不要拼接两块板上的对照。

```bash
out=$(mktemp -d "$FLAGOS_T150_ROOT/reports/t150-accept.XXXXXX")
for s in 0 1 2 3 4 5; do
    bash "$run" reproduce --only model --samples 64 --shard "$s" --output "$out/$s.json" || break
done
bash "$run" summary "$out"/*.json
```

只在六个分片、384 个不同的指定输入、配置和源码一致时 `complete` 才为 true。单个分片可换空闲板，不跨板拼同一组数据。`summary` 只表明样本覆盖，是否晋级还需检查单算子、数值与分任务结果。提交个人分支时仅保留代码、命令及脱敏统计。
