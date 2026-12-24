# 910C Prefill Attention 开发交接

当前开发基线是 **Orbit bound + 交错调度、首段 K/V 复用、尾页裁剪**，二进制前缀为 `6592cdc84f13`。本目录提供独立的 vLLM 研究回放。合入仓库不改变默认运行时。先[复跑](#真机运行)，再从 [candidate](candidate/) 改代码。首周交付见 [HANDOFF.md](HANDOFF.md)。

| 模式 | var0 / base | var1 / zw | 用途 |
|---|---|---|---|
| reproduce | 原 Orbit f62af850 | 封存融合版 6592cdc8 | 两边从固定模板生成并锁定哈希，忽略个人内核修改 |
| develop | 封存融合版 6592cdc8 | candidate 目录现场编译 | 必须生成不同二进制，复用同一套精度与整模检查 |

两条路径只比较 36 层的混合 PV 调度。其余 4 个特殊层和 8 个浮点保护层不动。每 rank 在 16K、24K、32K 三块共调用候选 108 次，另 36 次保持原路。首个 8K 和 Decode 不变。历史 S8 替换方案慢 23.92 ms，[历史实验](HISTORY.md)只供追溯。

## 本机准备

使用独立检出或个人分支，Python 3.10+、Git。以下在 Git Bash 或 Linux 的仓库根目录执行。示例假定 origin 是项目仓库，使用 fork 时将 fetch 指向上游。已有检出先确认没有未保存的工作。服务器无需 Git。

~~~bash
set -eu
git fetch origin main refs/tags/archive/910c-orbit-feb8d43:refs/tags/archive/910c-orbit-feb8d43
git switch -c backend/910c-my-orbit origin/main
I=research/ascend_910c/c8_orbit
python -B -X utf8 "$I/bundle.py" orbit-reproduce.tgz
~~~

将包传到 910C 自己的目录，使用现有堡垒机直连或文件传输入口。无需上传仓库的 .git、口令、权重或其他工作目录。每次打包用新文件名。包中包含完整编译模板、7 个可编辑源文件及源码摘要 manifest.json。若从 Windows 打包，脚本会统一源文件换行。

## 真机运行

在宿主机执行。此处 7 号板对应 die 14、15，为已有同板资产示例。用 npu-smi 确认空闲，不停止他人作业。若换板，请同时换成匹配的 P。P/board 的首字段、回放输入、整模模板必须对应本次板号。无现成资产时，按包内 src/research/pv_quant/fusion910c/README.md 准备 anchors、replay、edge 与 prepare_bound。不要手改板号或摘要。

~~~bash
set -euo pipefail
umask 077
npu-smi info
export BOARD=7
export P=/data/flagos-qwen3-int8-2507/reports/fusion910c-17gShevd/policy7
run_orbit() {
    local package=$1 mode=$2
    R=$(mktemp -d /data/flagos-qwen3-int8-2507/reports/orbit-member-XXXXXXXX)
    export R
    echo "$R"
    tar -xzmf "$package" -C "$R"
    bash "$R/runner/replay.sh" "$mode" 2>&1 | tee "$R/run.log"
    cat "$R/paired.json"
}
run_orbit orbit-reproduce.tgz reproduce
~~~

保留本次 R 路径。每次运行都用独立目录，避免测试复用旧编译结果。正式输出以脚本退出码 0、非空 paired.json 及命中记录为准。性能读法和复现目标见[首周任务](HANDOFF.md)。

## 开发自己的候选

在本机修改 candidate。第一次可以在独立练习分支执行以下示例，应用已测过的双段缓存改动。已有自己的修改时跳过 git apply，直接打包。示例只检验开发流程，不是推荐升级。

~~~bash
I=research/ascend_910c/c8_orbit
git apply --check "$I/window2.patch"
git apply "$I/window2.patch"
git diff --stat -- "$I/candidate"
python -B -X utf8 "$I/bundle.py" orbit-dev.tgz
~~~

把新包传上去。在刚才定义 run_orbit 的宿主机 shell 中再次确认空闲，然后执行以下命令。

~~~bash
run_orbit orbit-dev.tgz develop
~~~

若脚本提示 Unchanged kernel，请检查 candidate 下的改动是否实际参与编译。不要改 paired.py 的 BASE、CAND 或手改 SHA。两个模式都要求调度优化保持同输入输出逐位一致。改变量化数学或布局合同时另开算法研究，不能放宽此处的回归检查。

## 排查与离线检查

- 编译与单算子查看 graph68.log。每个 VARIANT 对应一个独立目录，可从 c8-paged-int8-pv-build-v12/input 对照实际编译源文件。
- 精度查看 graph68-r0.json、graph68-r1.json。两份均需绑定本次报告和候选摘要。完整测时和输入就绪测时分列在 graph68.json。
- 整模查看 paired.path 指向目录下的 c8-decode-host-compat-v2/w8a8/paired/worker.log 及 c8-result.json。新候选实际名为 mixZ16。检查两个 rank 的 hits，不能只看总时间。
- [移植与对照](PORT.md) · [最新双流程复核](VALIDATION.md) · [固定研究版本](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/archive/910c-orbit-feb8d43/research/pv_quant/fusion910c)

只做离线检查时，在仓库根目录运行以下命令。

~~~bash
I=research/ascend_910c/c8_orbit
R=$(mktemp -d)
export R
python -B -X utf8 "$I/prepare.py" "$R/src"
python -B -X utf8 "$I/check_overlay.py" "$R/src"
python -B -X utf8 -m unittest discover -s tests -p 'test_c8*.py'
F="$R/src/research/pv_quant/fusion910c"
(cd "$F" && python -B -X utf8 -m unittest test_fusion test_extra)
~~~
