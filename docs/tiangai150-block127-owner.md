> 历史版本。请在标签 `t150-full-block127-20261226` 下按本文复跑。当前交接见[天垓负责人手册](tiangai150-owner-quickstart.md)。

# 天垓 150 负责人交接 · full_block127

以 `handoff/tiangai150-kernels` 的 **full_block127** 继续开发。研究记录在 `research/t150-orbit-transfer`，本次恢复标签为 `t150-full-block127-20261226`。模型为 Qwen3-30B-A3B-Instruct-2507。芯片负责人负责内核和实测，项目 leader 管理服务器、镜像及公共资产。

| 需求 | 从仓库根目录运行 | 实际比较 |
|---|---|---|
| 首次上手 | `bash research/pv_quant/stage_run.sh reproduce` | 封存 BF16、原生 W8A8、封存 full_block127 |
| 自己改内核 | `bash research/pv_quant/stage_run.sh develop` | 同板封存 full_block127 与当前工作树改动 |
| 先看单算子 | 在上述命令末尾加 `--only tail` | 8K 新 query、32K 总 KV，四份实机输入、完整输出对拍 |
| 扩大整模样本 | 加 `--only model --samples 64 --shard 0` | 一个分组的 64 题，跳过尾块对拍 |

旧版 `backends/tiangai150/tools/replay-32k.sh pair`、`low_bit_paged_attention`、`replay_online.sh` 中的 `frozen`、`full_select` 都不能代表本次封存结果。追溯历史请看[旧手册](tiangai150-legacy-bf16-pv.md)。

## 1　拿到个人副本

从 leader 领取账号和已核对的堡垒机指纹。使用日常同一路径直连，凭据只在本机输入，不写入容器、脚本或仓库。

```powershell
ssh -4 -p 2224 -o ProxyCommand=none -o ProxyJump=none -o StrictHostKeyChecking=yes '登录名@堡垒机域名'
```

天垓机已放置离线包，包含历史、复跑入口和最新验证记录。将 dev 改为自己的标识。使用全量克隆，浅克隆会缺少封存对象。

```bash
export FLAGOS_T150_ROOT=/data1/flagos-qwen3-tiangai150
dev=your-id
assets="$FLAGOS_T150_ROOT/baselines/t150-block127-v1"
mkdir -p "$FLAGOS_T150_ROOT/developers/$dev"
cd "$FLAGOS_T150_ROOT/developers/$dev"
git clone -b handoff/tiangai150-kernels "$assets/handoff.bundle" block127
cd block127
git switch -c "work/t150-$dev-pv"
git status -sb
```

能访问 GitHub 时，也可以在个人目录执行以下命令。已有个人开发分支的成员先提交自己的改动，拉取后在个人分支合并 `origin/handoff/tiangai150-kernels`，再按下文复跑。离线包的 origin 是本地文件，需通过有权限的工作站或个人远端提交 PR。

```bash
git clone -b handoff/tiangai150-kernels https://github.com/Dan1un1u/triton-tle-lowbit-ops.git block127
cd block127
git switch -c work/t150-your-id-pv
```

## 2　第一次跑通

```bash
run=research/pv_quant/stage_run.sh
bash "$run" reproduce
```

默认寻找显存占用低于 128 MiB、利用率为零的一对相邻 die。每次可自行指定空闲物理板，如 `--board 3` 对应 die 6、7。板号与输入分组无关。同一次对照始终用同板。若设备在启动前被占用，换板重跑整个对照，不停止其他人的任务。单算子用该板第一个 die 回放两个 rank 的输入。整模用双 die、TP=2、并发 1。

入口在宿主机执行，自动使用已部署镜像和只读挂载。Python 3.8 及以上、Git、Docker、CoreX 与 `ixsmi` 需可用。可通过 `COREX_HOME`、`FLAGOS_T150_ROOT`、`FLAGOS_T150_RUNTIME`、`--assets` 切换 SDK、项目根、运行环境和输入目录。镜像与检查点元数据由[环境清单](../backends/tiangai150/baselines/qwen3-30b-20261204/runtime-lock.json)校验。服务器的 `baselines/t150-block127-v1` 包含 fresh1、fixtures 及其校验清单。不要将输入、权重和个人凭据提交到 Git。

默认先跑尾块，再为各整模配置预热两次、自然生成三题，三种任务各一题。以终端最后的 `COMPLETE` 和 `RUN_DIR/summary.json` 为完成依据。三题只验证链路。输入 32,768、输出 128、chunk 8,192、页长 128、vLLM 0.24.0 的 FULL_DECODE_ONLY，首 token 归入 Prefill，每 rank 127 次 Decode 图重放。

### 应看到的正式对照

以下是 [384 题完整报告](../research/pv_quant/STAGE_32K.md)的均值，两套对照都经过项目 vLLM 适配层。原生 W8A8 用 ixFormer 整数投影和 MoE、浮点 Attention。当前版使用同一检查点。

| 配置 | Prefill | Decode | 整请求 | 三任务等权 EM |
|---|---:|---:|---:|---:|
| BF16 | 6.132 s | 2.874 s | 9.016 s | 53.82% |
| 原生 W8A8 | 5.492 s | 2.615 s | 8.117 s | 52.08% |
| full_block127 | 3.676 s | 1.854 s | 5.537 s | 52.26% |

相对 BF16 分别为 1.668×、1.550×、1.628×，六板整请求范围 1.579–1.689×。相对原生 W8A8 整请求 1.466×。这些数字用于判断量级。原生与当前版的精度差异尚未证明统计等效。检索命中 650/768，原生 664/768，需继续追踪。

### 本次交接实机抽检

[验证记录](../research/pv_quant/handoff_validation.json)来自两个独立克隆，执行代码为 `5d481f3`。后续提交只更新手册、归档换行规则、测试与记录。

- `reproduce --shard 2` 自动选择 die 2、3。三题整请求均值为 BF16 9.256 秒、原生 W8A8 8.363 秒、封存版 5.564 秒。四份尾块中位数为 15.457、16.367、15.847、15.458 毫秒，最大同合同相对 L2 为 0.004151%。
- 下方练习的 `develop --board 3` 在 die 6、7 完成。修改只进入普通 s127 的 16K、24K、32K 三段，两个 rank 均通过混合主核编译段核验。最大同合同相对 L2 为 0.004629%。三题整请求均值由 5.421 变为 5.427 秒。未采用练习修改。

两次抽检均预热两轮，每个配置各测三题，未触发保护性重算。数据用于核验修改生效，阶段结论沿用 384 题。

## 3　从封存版开始修改

[运行入口](../research/pv_quant/handoff.py)从提交 `790df97` 导出不可变参考。其数值内核与 `fe3b231` 评测快照一致，覆盖检查按策略计算应标定层集合。开发模式只将以下七个文件的当前工作树内容复制到候选，包括未提交改动。两个版本在独立进程中运行，保持同一板、同一题目和运行参数。无候选变化会提示退出。

| 位置 | 可研究内容 |
|---|---|
| [pv_policy.py](../research/pv_quant/pv_policy.py) | 分层和分块保护窗口、P 编码方案 |
| [block_v.py](../research/pv_quant/block_v.py) | 首块历史 V 的逐通道尺度与中心 |
| [online.py](../research/pv_quant/online.py) | V 重编码、P127、混合 PV、归一化 |
| [pv_runtime.py](../research/pv_quant/pv_runtime.py) | vLLM 分派、请求状态和实际编译对象 |
| [schedule.py](../research/pv_quant/schedule.py)、[short.py](../research/pv_quant/short.py)、[head.py](../research/pv_quant/head.py) | 指令调度、浮点保护和页加载 |

投影、Decode、输入生成、PyTorch 参考、计时器和量化合同固定。修改其他文件不会自动进入候选。需要扩大修改范围时显式扩展 `EDITABLE` 和对拍，先与 leader 对齐。勿直接修改 reports 里的运行副本。

**练习**　在单独练习分支将以下一行加到 `research/pv_quant/pv_policy.py` 末尾。它会把普通 s127 路径尾部保护从 2 页扩至 4 页。只用于验证修改生效，不作为推荐优化。

```python
PLANS["s127"] = PLANS["s127"]._replace(suffix=4)
```

```bash
bash research/pv_quant/stage_run.sh develop
# 交换启动顺序，复查进程冷启动与板卡波动
bash research/pv_quant/stage_run.sh develop --candidate-first --samples 12
```

检查 `sources.json` 的 changed、`comparison.json` 的 tail_changes 与 model_changes。预期 s127 改变，s127w8 和 s127w16 保持原样。仅修改暂存阶段时主核机器码可能不变，需要单独用 profiler 确认。练习后保存到练习分支，从交接标签另开正式开发分支。

## 4　证明改动确实进了整模

- **尾块**　[回放程序](../research/pv_quant/handoff_tail.py)使用模型的动态 KV 写入函数、倒序物理页和相同 dispatch。核对页内容、Q、尺度、中心与完整 8192×16×128 输出。逐份 PyTorch 同合同相对 L2 必须小于 0.01。默认 20 轮图重放取中位数，支持 `--rounds 40` 及 `--layers "0,24 1,47"`。可用样本是 rank 0 第 24、36 层与 rank 1 第 47、16 层。包含末块写页、Q 准备、暂存、主核、保护与输出，首块标定只在整模计入。旧静态写入器的五组实验时延不直接用于此处对照。
- **整模**　每 rank 每请求 4×48 次分派。首块浮点 PV，后续混合 PV 分别覆盖 42、47、47 层，每 rank 标定 47 层。检查 `kernels.json` 中两 rank 的 .text 和 .rodata。混合 PV 跨 rank 一致，默认流程还核对实际尾块单测与整模编译段。浮点保护核按 rank 分开登记，要求同一进程内稳定。只跑 model 时缺少尾块交叉核验。
- **结果**　`RUN_DIR` 下 manifest.json 记录模式、提交和设备。每个配置子目录保留 sources.json、日志及对应的 tail.json 或 kernels.json。rows.json 是同题配对结果，summary.json 为均值，speedups.json 为耗时之比。develop 的 block 为封存，candidate 为个人修改。检查 reruns，异常时单独解释。每个配置的原始 requests.json 在 RUN_DIR 的同级同名配置目录中。
- **异常**　缺少 Git 历史先检查 `git cat-file -e 790df97^{commit}`。缺镜像、标定输入、清单不符时找 leader 核对。若发现新代码未命中，先查源文件名单、层号、实际计划和编译段，勿调整阈值放行。

## 5　正式跑满 384 题

每组 64 题，可分时执行、可换板。六组各跑一次。默认无需手动选板。正式评测前先通过默认尾块与整模联验。

```bash
set -euo pipefail
batch=$(mktemp -d)
echo "$batch"
for part in 0 1 2 3 4 5; do
    bash research/pv_quant/stage_run.sh reproduce --only model --shard "$part" --samples 64 | tee "$batch/$part.log"
done
mapfile -t runs < <(awk '/^COMPLETE / {print $2}' "$batch"/*.log)
python3 -B research/pv_quant/stage_audit.py "${runs[@]}" > "$batch/paired.json"
```

在装有 NumPy 的 Python 环境中执行 `python3 -B research/pv_quant/stage_summary.py "$batch/paired.json"`。天垓宿主机默认不带 NumPy，可以在个人工作站汇总。也可以将输入替换为仓库的 [stage_pairs.json](../research/pv_quant/stage_pairs.json)，离线重算[封存统计](../research/pv_quant/stage_results.json)。每组保留实际板号，重复用同一张板时仍按六个输入分组统计。

## 6　首周交付

1. 复跑封存三组，提交实际设备、提交号、命令、四份尾块 L2 和中位数、三段整模时延、命中与回退证据。
2. 完成练习 A/B，证明修改同时进入单测与双 rank 整模。先按同板配对判断收益，额外采集 profiler 时不混入正式计时。
3. 对多字段检索逐题区分漏答、顺序错误和数值错误，结合保护窗口分析误差。同一候选报告速度、正确性、检索字段得分与原生 W8A8 对照。不要拿三题样例推断精度持平。目标是保持相对 BF16 ≥1.5× 的整请求加速，同时缩小检索差距。

提交个人分支和脱敏证据。首周不要求刷新纪录，保留无收益结论及其依据。
