# 从个人 fork 向主线交付

适用五芯、五个算子，以及 W8A8 和 W4A4 两条研究线。由项目 Leader 维护。角色、评测口径和服务器分工见[项目协作手册](docs/project-workflow.md)，已验证版本见[五芯入口](docs/integration-start.md)。

## 先选开发起点

| 任务 | 从哪里开始 | 最终交付 |
| --- | --- | --- |
| 公共合同、算子、通用核、主线已有后端 | 最新 `upstream/main` 的个人短分支 | 面向主仓库 `main` 的 PR |
| 接续指定芯片的独立交接版本 | 从主线开个人分支。按[五芯入口](docs/integration-start.md)修改 working_source，用 `stage --baseline` 生成 A，按芯片指南用 `stage --develop` 或普通 stage 生成 B，使用各自的 GUIDE.md | 在个人任务分支交付增量，附两份 receipt 和真实派发证据 |
| 尚未登记的 MoE 研究线 | 继续原 fork 和原实验，先记下当前基线 SHA | 收敛后分两步交付，先提供可复现版本，再迁移可维护代码 |
| 跨芯片假设或新 4bit 算法 | `research/<方向>-<平台或模型>`，明确模型、合同与负责人 | 未稳定时保留开关和记录，拆出能独立评审的改动 |

主线 PR 用 `op/<姓名>-<任务>`、`backend/<芯片>-<姓名>-<任务>`、`runtime/<姓名>-<任务>` 或 `integration/<芯片>-<主题>`。示例中的姓名替换为本人 GitHub ID。已开展的分支不用改名。不要把冻结分支、归档标签或复跑目录当作个人开发目录。

## 何时拉取

以下命令在有 Git 网络的开发环境执行。首次从自己的 fork 检出，`origin` 指向个人 fork，`upstream` 指向主仓库。已有本地副本先执行 `git remote -v`，只补缺少的远端。直接维护主仓库的成员可将下文的 upstream 换成实际主仓库远端。

~~~bash
me=your-github-id
git clone "https://github.com/$me/triton-tle-lowbit-ops.git" lowbit
cd lowbit
git remote add upstream https://github.com/Dan1un1u/triton-tle-lowbit-ops.git
git fetch upstream --tags
git switch --no-track -c "op/$me-gemm" upstream/main
git rev-parse HEAD
~~~

| 时机 | 执行动作 |
| --- | --- |
| 新任务开工 | 先 fetch，从最新主线切分支。接手已封存实现按上表另开目录 |
| 每次开始工作、周一一对一前 | `git fetch upstream`。看新提交、相关路径、合同和已有 PR。fetch 不更改工作文件 |
| 上游合同、依赖或所用实现发生变化 | 在**下一轮实验开始前**同步相关主线变动。合同有变化先确认读写两端和对拍参考 |
| 一组 A/B、profiling 或自然生成进行中 | 固定 A、B 提交、环境、请求和卡。需要紧急修复时终止这组比较，修好后整组重跑，不能把前后结果拼在一起 |
| Draft 转正式前、合入前 | 再 fetch，检查与主线的差异。合入影响本次结果的更新后重跑受影响的检查。只有无关文档变化时不重跑设备实验 |
| PR 合入后 | 通知直接下游合入 SHA、受影响接口和复跑条件。下游在下一轮相关实验前同步。新任务另开分支 |

在**主线派生的短分支**上先看再合。若已有未提交改动，先提交到自己的分支或换独立工作树。无关主线更新不必每天强行合入。不要在多人共用分支上改写历史。

~~~bash
git fetch upstream
git status -sb
git log --oneline HEAD..upstream/main
git diff --name-status HEAD...upstream/main
# 从带有新入口的主线工作树运行，可用 --head 指定另一条已取回的候选分支
python benchmarks/pipeline.py pr --base upstream/main --head HEAD
# 确实需要同步时，在干净的个人短分支执行
git merge upstream/main
~~~

## 何时发 PR

1. 首次跑通原版或有可审查的接口改动时开 Draft PR。写明 A 的 SHA、目标、本人负责的文件和不改动的路径。已有长期独立研究线可先向 Leader 提交比较链接和基线记录，避免整条历史分支直接对 main 发大 PR。
2. 每一轮只更新原 PR 的结果表，写明 B 的 SHA、实际命中、收益、回退和下一步。周一用这张表做一对一。权重、原始激活、密码、个人绝对路径和整份 profiler 目录不得提交。
3. 按[合入条件](docs/project-workflow.md#合入条件)补齐所需复验。需要协作的依赖先合上游 PR，下游更新后复测。冲突涉及数值或派发时请相应负责人一起审。
4. 复验通过后转正式，指定相关负责人。作者以外的评审人检查最后的代码与证据。新增运行代码或修改合同后重审相应部分。主线合入后保留来源 SHA，能从上一个版本复跑或回退。

~~~bash
git status --short
git add -p
# 新文件按实际路径 git add，检查没带入本机材料
git diff --cached --check
git diff --cached --stat
git commit -m "Describe the change and scope"
git push -u origin HEAD
~~~

在 GitHub 选择主仓库的 `main` 作为 base，个人 fork 的任务分支作为 compare。复验和测速针对已提交的候选。PR 的文字更新无需重新测速。

## 旧分支怎样迁移

以一位芯片负责人在旧树上改了 MoE 为例。原树保留；在能同时读到两个版本的 Git 仓库里做下列操作。

~~~bash
# old_base 和 old_tip 分别填原始对照与本轮已验证的完整 SHA
git diff --stat "$old_base" "$old_tip"
git log --oneline "$old_base..$old_tip"
git fetch upstream
git worktree add --no-track -b "integration/$me-moe" "../$me-moe-pr" upstream/main
cd "../$me-moe-pr"
~~~

- 如果主线已有对应实现，按依赖顺序只挑必要提交，例如 `git cherry-pick -x "$one_commit"`。确认 diff 只包含预期文件。
- 如果主线尚缺上游实现，先交基线适配或入口登记 PR，再移植候选。旧路径与主线分歧很大时，按模块迁移并在 PR 中标注原提交，禁止把旧目录整体覆盖到主线。
- 迁移后从新目录复跑。至少区分原交接 A、原研究 B 和待合入 C。B 与 C 对齐后，再用 C 对 A 报收益。若 C 另有依赖改动，单列差异。主线仅收录外部复现点时，先确保提交及依赖能从**主仓库**取得。
- 在主线目录用 `python benchmarks/pipeline.py pr --base upstream/main --head 候选分支` 检查 Git 历史。命中尚未进入主线的独立交接提交时，保持原分支不动，按上述步骤只迁移增量。检查只识别登记过的提交，仍须人工核对实际文件和运行路径。
- 旧 handoff 不随版本晋级移动。需要改默认实现时，独立提交切换和回退方法。在新的检出上验证后由 Leader 发布新标签；修复历史记录时保留旧标签和失效原因。
