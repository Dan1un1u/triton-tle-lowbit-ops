# 昇腾 910C MoE 240

主线成员按[统一入口](../../../docs/integration-start.md)导出 `ascend_910c moe`，再按[工作区指南](../../../docs/workspaces/ascend_910c.md)执行。下文保留单独调用打包器的方法。已用 stage 时无需再次检出。

从项目主线开发。原研究版 e84b068c 的 240 运行集合取自 ca9fab86，142 份文件的清单 SHA-256 前缀为 `4e0ce7ab57f1`。仅依赖已经公开的 Orbit 归档标签和本仓库历史。复跑从本目录首次引入原清单的 Git 提交读取，用原始逐文件哈希核对。研究过程中的 211、额外工具和实验数据不作为默认部署来源。

## 开发机

在仓库根目录执行。Git 需完整历史及标签，Python 3.10 以上。fork 用户将 upstream 指向主仓库。准备干净目录，A 和 B 的输出文件要分开。

~~~bash
git fetch upstream refs/tags/archive/910c-orbit-feb8d43:refs/tags/archive/910c-orbit-feb8d43
m=research/ascend_910c/moe
python -B "$m/analysis/owner_kit.py" ../moe-A.tgz
# 修改本目录的实现，例如 nz_tiles.cce，提交后打候选包
python -B "$m/analysis/owner_kit.py" ../moe-B.tgz --candidate
~~~

`--candidate` 读取工作树里的部署文件。未提交的编辑也会进入候选，发布测量前逐份核对清单。修改共享的 Orbit 入口时另做 Attention 验证。原版 240 使用 `--plane-reuse front16 --layout tileskeep --blocked-vector pairs`，不增加专家权重常驻副本。保持 `select_release.sh` 的参数校验。若传新参数，要传完整组合。

## 真机

将 A、B 包传至自己的 910C 目录。每包单独解开。使用[现有 Orbit 环境](../c8_orbit/README.md)，把 P 设为含 prepare_bound_timing.path 的策略目录。按 npu-smi 确认空闲物理板，设置 BOARD。两次独立比较可以换板，一次比较在相同物理板上完成。

~~~bash
set -euo pipefail
umask 077
export P BOARD
: "${P:?Orbit policy}" "${BOARD:?free board}" "${RUN_ROOT:?private directory}" "${KIT:?path to the source kit}"
W=$(mktemp -d "$RUN_ROOT/moe-XXXXXXXX")
tar -xzmf "$KIT" -C "$W"
cd "$W"
unset R
bash owner.sh init
bash owner.sh check
bash owner.sh orbit
bash owner.sh build
bash owner.sh audit audit
bash owner.sh pair paired
~~~

每个包内 pair 直接比较 Orbit 与包内实现。比较 A 和 B 的增量时在同板交替运行并单列各自的对照，不能把两个独立运行相减当作成对结论。插桩单独使用 `bash owner.sh pipes pipes` 或 `bash owner.sh memory memory`。扩展自然生成评测时提供 ASSETS 及两套题组目录，按 `bash owner.sh panels eval "$FIRST" "$SECOND"` 执行。

## 验证

取回各自的 live/sources.json、audit.json、paired.json 及同目录的 audit-board.json、paired-board.json。开发机设置 RUN 为本次取回的根目录。

~~~bash
python -B "$m/analysis/review_session.py" "$RUN/live/sources.json" "$RUN/audit.json" "$RUN/paired.json" --exact-240
~~~

新候选省略 `--exact-240`，保留两端来源、48 层覆盖、Down 归并、通信完成与图重放核验。原样复跑另校验封存执行签名、24 对固定轨迹与 8 对自然输出。数值合同变化仍要补独立 PyTorch 参考和任务质量。

历史参照为 Qwen3-30B-A3B-Instruct-2507 W8A8，单板双 die，TP=2，32,768 输入、128 输出、并发 1、FULL_DECODE_ONLY。整层 32K，Attention 内部分 8K，保留对象 `6592cdc84f13`。原研究两组各 384 题的整请求中位数 2160.45 和 2156.71 ms，均为各自 BF16 的 1.695×。移植后需独立验证机器表现。
