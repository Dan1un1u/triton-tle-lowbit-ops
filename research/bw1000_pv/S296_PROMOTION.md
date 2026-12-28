# S296 最后一次晋级验证

本次仅用第二套预留题。封存回退点为 `bw1000-s241-qualified-20261228` 指向的 `6399f985`，S241 的推理源码见 [第一轮锁定](QUALIFICATION.md)。保持 main 和 1119 交接分支不变。若不通过，本轮不再调参或重试选型。

## 运行前固定的条件

- 候选为 `bb1be271d6321ded5dea8f1c070b77fc6a4bc05d` 的 S296。锁定 dpp16、flip8、guard43、pack4_kn、87、o-rows、hidden + router + tail。关闭 bridge-o、bridge-mix。不得按第二套题的输出更改配置或删样本。
- 同场 S241 对照检出 `652887c44721f42bae6c3a1a6519ffb09a879b01`，仅在临时副本的 unseen.py 中改协议名称与题组 SHA-256 两个常量，校验器与生成、评分、算子不改。两份干净检出在替换前逐字节校验并重新构建。所有板卡实验只使用一个空闲 render 节点。
- [启动脚本](promotion_run.sh) 的 prepare 阶段用原输入做单算子与影子校验、S296 实机 48 层 × 4 块 PyTorch 校验、两路图和实际加载核验。自然生成顺序为 S296、S241、1119、原自研 FP16 PV、原生 W8A8、AITER BF16。每个引擎预热，关闭前缀缓存。按原协议 32768 输入、8192 分块、128 自然贪心输出、TP=1、并发 1、FULL_DECODE_ONLY，逐请求 127 次 Decode 重放。
- 使用 [第二套预留题](QUALIFICATION.md) 的 `9d610d04404ba7a449f2ff57717f5b8e46b0f5222c5079bab4da1b5ba04940ff`，HotpotQA、SQuAD、检索分别为 192、96、96 题。另报去掉 12 个历史段落新问题的 372 题敏感性，不以子集替代主结果。核对与前两组的问题身份和输入去重。配对重采样按原计划分层 20000 次，种子 261226，另报分片表现与去一片范围。

## 决策规则

以下是本轮事先采用的工程选型标准，不代表合同新增门槛，也不构成统计等效声明。

1. 同一构建中单算子与整模实际命中，所有输入、覆盖、影子、图和基线核验有效。S296 同合同逐层块及头相对 L2、仅 PV 最坏头偏差均低于 1%。单算子完整边界相对同卡厂商 FP16 至少 1.2×。
2. 全组 S296 整请求相对 BF16 达到 1.90×，相对同组 S241 的净节省配对 95% 区间下界大于零，六片均领先。只有实测达到 2× 才报告突破 2×。
3. 精确答对率相对 S241 最多下降 1 个百分点，相对原生 W8A8 最多下降 3 个百分点，两项配对差的 95% 区间上界均须不小于零。分任务及辅助指标单列，保留差异风险。上述 1 和 3 个百分点是为这次晋级预设的点估计容差，不把区间跨零解释为非劣。
4. 三项均通过才将 S296 指定为新交接配方，否则维持 S241。基础设施故障只允许按同一代码、同一卡和同一输入补齐未完成的验证，不筛选成绩。原始激活、模型、文本、token 和凭据不进仓库。

## 从干净检出复核

在研究分支根目录设置 `GPU` 为空闲 render 节点，`CASES` 为原题目录，`FIRST` 和 `PANEL` 分别为两套预留题目录。使用绝对路径。模型与镜像准备见 [复跑手册](NEXT_HANDOFF.md)。预热与正式题组分开。下面命令仅用于复现已锁定的配置。第二套题用过后不能再作为后续选型的全新验证集。

~~~bash
set -euo pipefail
umask 077
p=research/bw1000_pv
export GPU CASES PANEL
export RUN=$(mktemp -d "${RUN_ROOT:?private scratch}/q296-XXXXXXXX")
git worktree add --detach "$RUN/src241" 652887c44721f42bae6c3a1a6519ffb09a879b01
git worktree add --detach "$RUN/src296" bb1be271d6321ded5dea8f1c070b77fc6a4bc05d
bash "$p/promotion_run.sh" prepare
python3 -B "$p/promotion.py" preflight "$RUN/receipts" --root "$RUN"
bash "$p/promotion_run.sh" natural
python3 -B "$p/promotion.py" collect "$RUN/receipts" --root "$RUN" \
    --first "$FIRST" --panel "$PANEL" --cases "$CASES"
~~~

将脱敏的 `receipts` 放到有 NumPy 的分析机。用 `python3 -B research/bw1000_pv/promotion.py score receipts` 生成一次结果，用 `check` 代替 `score` 可复核已有结果。原始题目、完整请求和容器输出保留在私有实验目录。

第二套题的 12 道补充题在清单中使用 SQuAD 源题号，而输入表按构题器的行摘要索引。核对时用原有 `prepare_short_qa.key("row","squad",uid)` 还原键后再查请求摘要。运行前已确认分片计数为 3、0、2、2、3、2。修正只影响敏感性子集的索引，不改变任何样本或评分。
