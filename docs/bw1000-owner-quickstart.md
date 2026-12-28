# 海光 BW1000 上手与验收

**当前交接请先读 [S296 手册](../research/bw1000_pv/S296_HANDOFF.md)**。复跑第二套独立题组时使用 S296 的三项融合与 guard43。以下步骤仅供历史回放。

## 历史版本 1119

1119 混合 PV，冻结标签 `bw1000-pv1119-20261227`。复跑配置为 `b82h`，编译族为 82。默认开发起点是 `handoff/bw1000-kernels`。原版的前三块 124 与尾块 123 现在用作浮点 PV 对照。旧入口 `backends/hygon_bw1000/tools/replay.sh pair` 单独运行只能复现旧版。

[完整复跑与开发步骤](../research/bw1000_pv/HANDOFF.md) · [实测报告](../research/bw1000_pv/REPORT.md) · [原始对照表](../research/bw1000_pv/TABLES-1119.md) · [旧版复跑及其他四项算子](bw1000-fp16-pv-reference.md)

## 1　拿到完整源码

从常用本机 SSH 直连，核对主机指纹。登录凭据仅在本机输入。芯片负责人自行选空闲卡并使用独立容器，服务器与公共环境由项目负责人管理。不要浅克隆。固定版验证要读取历史提交里的代码，个人开发只提交到自己的分支。

~~~bash
git clone --branch handoff/bw1000-kernels https://github.com/Dan1un1u/triton-tle-lowbit-ops.git bw1000-work
cd bw1000-work
~~~

若服务器无法访问 GitHub，可**改用**本次发布的完整离线包。两个入口任选一个。12 月 15 日的包没有 1119。

~~~bash
resources=/data/flagos-qwen3-bw1000/baselines/qwen3-30b-bw1000-20261209
git clone --branch handoff/bw1000-kernels "$resources/bw1000-pv1119-20261227.bundle" bw1000-work
cd bw1000-work
git remote set-url origin https://github.com/Dan1un1u/triton-tle-lowbit-ops.git
~~~

已有成员先切回自己的开发分支，提交或另行保存改动，再执行下列命令。使用 fork 时将 `origin` 换成团队上游远程名。若有冲突，逐项核对个人修改，在当前 1119 上重新验证。

~~~bash
git fetch origin --tags
git merge origin/handoff/bw1000-kernels
~~~

## 2　先核对版本，再上卡

在仓库根目录用 Python 3.10 以上运行。下列步骤不占卡，检查的是已存档结果。新机器的实测另做。

~~~bash
set -euo pipefail
git merge-base --is-ancestor 'refs/tags/bw1000-pv1119-20261227^{commit}' HEAD
git cat-file -e '5127edd18feab2a8a46bd7b46d2c82518c8741df^{commit}'
p=research/bw1000_pv
python3 -B "$p/test_protocol.py"
if python3 -c 'import numpy' >/dev/null 2>&1; then
    python3 -B "$p/review.py" --subset b82h grid1119 triad1125 qa_mix
else
    python3 -B "$p/offline.py" review --subset b82h grid1119 triad1125 qa_mix
fi
~~~

接着依次执行[复跑手册](../research/bw1000_pv/HANDOFF.md)第 1 至 4 节。保留同一个 Bash 会话，不要在原工作树上改核。

1. 第 1 节建立工具和固定源码两个独立目录，按当前空闲情况选卡。先做 124/123 的 A/A 重编，再跑 1119 尾块。确认 `tail/op.json` 使用 `vendor_full / pv1119_full`，时间单位为 µs。
2. 第 2、3 节用团队私有评测包捕获输入，对拍、计时并做 profiling。用 `fixed-receipt.json` 确认单算子和整模使用同一份库，摘要前缀 `6db0926c6fd8`。四块方案为 `P127-1119-8192-16384-24576-32768-tail256`，每次请求应看到 4 × 48 次接管与 127 次 Decode 图重放。
3. 第 4 节跑同一卡、同一批 384 题的四组自然生成，核对 AITER 命中。正式测速关闭 profiler。固定生成轨迹只用于定位改动收益。额外 240 道检索单独评分。
4. 确认复现后按第 5 节从交接版本开个人分支。已有个人改动时，在合并完成的个人分支上用 `workflow.py`。固定复跑用 `reproduce.py`，它始终从指定提交取内核，不能用于证明个人修改已生效。

## 3　核对关键结果

Qwen3-30B-A3B-Instruct-2507，单张 BW1000，TP=1，并发 1，32,768 入、128 出、8,192 分块，vLLM `FULL_DECODE_ONLY`。四组自然生成的均值如下，整请求独立计时。

| 配置 | Prefill s | Decode s | 整请求 s | 对 BF16 | 严格命中 |
|---|---:|---:|---:|---:|---:|
| 官方 AITER BF16 | 4.2938 | 1.8405 | 6.1385 | 1.000× | 198/384 |
| 原生 W8A8 | 4.1426 | 1.5868 | 5.7334 | 1.071× | 196/384 |
| 旧版浮点 PV | 2.9408 | 1.1331 | 4.0780 | 1.505× | 202/384 |
| **正式 1119** | **2.3068** | **1.1454** | **3.4563** | **1.776×** | **204/384** |

独立复测为 1.770×。另一次同引擎三路轮换，1119 比旧版省 628.55 ms，收益来自 Prefill。比较新候选时要重测同场 1119。旧版固定轨迹的 1.510× 与自然生成的均值分开记录。

| 单算子 | 厂商 FP16 | 自研 | 加速比 |
|---|---:|---:|---:|
| GEMM | 258.520 µs | 188.040 µs | 1.375× |
| **分页 Attention，1119 完整边界** | **26.999 ms** | **11.869 ms** | **2.275×** |
| 独立 Softmax | 64.720 µs | 47.480 µs | 1.363× |
| RMSNorm | 59.785 µs | 49.765 µs | 1.20159× |
| SwiGLU | 281.560 µs | 229.560 µs | 1.227× |

本次仅更新 Attention。其余四项引用[原实测与复跑命令](bw1000-fp16-pv-reference.md#五个独立算子)，用旧工具的 `operators` 复测，表内 RMSNorm 用配对加速比中位数。旧工具产生的 `attention.json` 是 123 对照，不能作为 1119 的成绩。新尾块由 8K 新查询处理 32K 总 KV，计入定标、写页、重排、恢复及回退。仅输入就绪为 26.880 → 11.516 ms，另报。

保持物理 INT8 KV、原 Decode 和 BF16 整模输出。内区用 INT8 QK、FP32 分段近似指数与浮点分母、P127 和 INT8 PV。前缀、因果边缘及按 V 裁剪损失保护的区域保留 FP16 PV。384 题 × 192 份输出中，PyTorch 同合同最大相对 L2 为 0.09031%，仅 PV 最大为 0.83639%。前者硬门槛小于 1%，后者单列跟踪。下游表现接近原生 W8A8，尚未证明统计等效。

## 4　首周交付与回退

- [ ] 交付同卡五算子、四组整模和命中回执，标明提交、设备、二进制、覆盖与计时边界。正式单算子目标 ≥1.2×，整模 ≥1.5×。
- [ ] 分析 1119 的 32K 尾块，分开观察 V 定标与暂存、主核、保护与重算。按四块核对累计时间，跟踪运行与计时运行分开。
- [ ] 以复现的 1119 为 A，在个人工作树只改变一个因素得到 B，复测同卡、同输入的单算子与整请求，附 PyTorch 对拍和五题回归。建议沿用首周净省 30 ms 的探索目标，比较起点更新为同场 1119，保住 Decode。此项不作为硬门槛。

需要核实旧版时，在仓库根目录另建只读工作树。不要回退公共分支。

~~~bash
git worktree add --detach ../bw1000-pre-pv 'refs/tags/archive/bw1000-fp16-pv-b899412^{commit}'
~~~

旧版归档指向 `b899412`。更早的 `qwen3-30b-bw1000-handoff-20261209` 指向 `1b41186`，不含后来的 123 重编交接。实测源码 `5127edd` 与发布标签作用不同，前者锁住计时实现，后者包含复跑工具、报告和开发入口。
