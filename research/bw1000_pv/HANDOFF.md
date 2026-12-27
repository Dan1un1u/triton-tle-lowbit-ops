# BW1000 Prefill PV 量化正式交接

**正式交接版本为 1119，结果和时延见[四组对照](TABLES-1119.md)。** 先验证冻结版，再用固定提交编译。验证与开发使用不同目录。当前变更只接管 Attention 的 Prefill，Decode、RoPE、QK Norm、MoE、物理页格式和模型权重沿用项目配方。环境要求、硬件检查和官方基线见[旧版环境与对照](../../docs/bw1000-fp16-pv-reference.md)。

| 角色 | 固定实现提交 | family | variant | 8K 首块 |
|---|---|---:|---:|---|
| 当前推荐，按裁剪量保护 | `5127edd18feab2a8a46bd7b46d2c82518c8741df` | 82 | **1119** | 所有 4 块的 32 × 128 检测区域共用 4,096 阈值 |
| 比较对象 | `b899412` | 原实现 | 124、123 | token-query 124 |
| 早期硬件指数对照 | `e7bba11b9d47ae3fa2cced240a08dc4097fd3fcf` | 79 | 1091 | 沿用 1017 的保护，所有区域使用硬件指数 |
| 三块备选 | `5e232212d9f13d67c1dc7bea77685195b9d61527` | 65 | 928 | 完整保留 124 |
| 四块，V 列布局 | `4894f091bd9d3473f7a4d0f96338ab9456a26b23` | 80 | 1099 | 保护与 1017 相同，提前加载首片 |
| 四块，原调度 | `f1bc51a7a312fd177e627fd9dbab3a889afe6c4c` | 74 | 1017 | 2048 个查询用 FP16 PV，其后混合并按头保护 |

1014 和 1017 使用同一个动态库，首块策略不同。1014 在额外输入上发现 PV 偏差 1.085%，仅保留作诊断。实际命中必须同时核对变体、定标代码、主核和覆盖，不能只比库文件。

[单独复跑 1125](EXPONENT.md)可以核实内区指数近似带来的变化。它使用独立的 83 族和固定源码 `a30c965`。同一库内的 1119 只作为对照，正式复现继续使用上表 82 族的构建与记录。

### 先确认运行的是 1119

从第 1 节开始建工作树。复跑冻结版后，只替换 Prefill Attention。用 **82 族 / 1119** 作为正式研究入口。一次验证依次检查下面 5 处。表中的链接均指向实测源码 `5127edd`，用第 5 节开发自己的版本时再改相应实现。

| 顺序 | 源码定位 | 应该看到什么 |
|---|---|---|
| 1. 模型派发 | [启用入口](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_worker.py#L86) 和 [实际调用](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_worker.py#L137) | `P127-1119-8192-16384-24576-32768-tail256`，四块均各 48 层。关闭候选后，原版 124、123 分别命中 144、48 次。 |
| 2. V 定标与保护 | [可见历史](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L403)、[中心和步长](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L346)、[保护阈值](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/risk.py#L30)、[裁剪损失](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L653) 与 [比较](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L683) | 首块先保留 2,048 个查询的 FP16 PV。每个 KV 头在 32 × 128 区域的裁剪码损失平方和达到 4,096 时扩展保护。核对每个头的起点，不改变物理 KV。 |
| 3. 设备主核 | [1119 分支](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_wave.hip#L1464) → [route&lt;161&gt;](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_wave.hip#L1390) → [launch](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_wave.hip#L1372) → [block127](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_wave.hip#L1009) | 查编译参数 `-DPV_FAMILY=82`。首块 `Lead=2048`，其它块为 0。每个线程块有 4 个 wave、256 个线程、16 KiB 动态 LDS。 |
| 4. P 与 V 交接 | [打包与保护区](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L555)、[consume](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_wave.hip#L406)、[预取首片](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_wave.hip#L796) | INT8 QK、FP32 分母、内区 P127 和 INT8 PV。浮点保护与 INT8 在末尾共同归一化。参见[数据布局](TRANSFER.md)和[设备指令](evidence/b82h-isa.json)。 |
| 5. 对拍与整模 | [主核调用](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L905)、[紧急重算](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L816)、[独立 PyTorch](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_ref.py#L56)、[交替计时](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_model.py#L13) 与 [单独采集跟踪](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_model.py#L59) | 对拍所有输出，先检查是否触发紧急重算。图内 Decode 应重放 127 次。独立运行统计脚本读取 `fixed-receipt.json`、`natural-receipt.json`，核对单算子与整模复用同一库、暂存代码和策略。 |

完整测量对照见[正式复跑表](TABLES-1119.md)，各项计时和样本量见[评测口径](EVALUATION.md)。从接手到定位一次性能差距，建议先跑第 1 节的 A/A 和尾块，再按第 2 节准备输入，运行第 3 节直到 `fixed`。这可以在自然生成前发现错误入口和编译差异。随后完成全量数值、紧急重算和同卡四组自然生成。

把[第 82 组](evidence/b82h-release.json)作为复跑配置。编译库的 SHA-256 以 `6db0926c6fd8` 开头。还要核对运行时的 `P127-1119-8192-16384-24576-32768-tail256`，同一个库也可以运行 1099 等对照。与 1099 的差别在 [V 暂存时如何检测饱和损失](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L653) 和 [触发窗口的条件](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv/pv_stage.py#L683)。对这份实现单独复查逐层误差、同进程开销和额外 240 题时，运行[真实轨迹核对文档](TRAJECTORY.md)末尾的命令。

若只想隔离指数函数的影响，另按[同保护、同调度的 1125 对照](EXPONENT.md)操作。1125 属于 83 族，不能用 82 族库执行。

<details>
<summary>1099 的旧布局对照与入口</summary>


**1099 只调整 V 何时进入矩阵操作数寄存器。** 它与 1017 使用同样的 P127 编码、指数、中心、保护和分母，单独评测和归档。用它复核预取调度的增量时指定 `b80h`。对比 1017 时请另建源码和输出目录。两个固定提交都是本交接分支的祖先。

| 需要追踪的动作 | 1099 实际入口 | 验证方法 |
|---|---|---|
| 选择哪些层与分块 | [切换](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_worker.py#L86) 和 [启动](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_worker.py#L137) | `P127-1099-8192-16384-24576-32768-tail256`，每块 48 次。关掉后恢复 144 次 124 与 48 次 123 |
| 生成动态步长、中心和临时布局 | [定标](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_stage.py#L387)、[合并](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_stage.py#L330)、[重排](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_stage.py#L539)、[阈值](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_stage.py#L177) | 历史可见性、四个 KV 头的保护起点、FP16 区与 INT8 区，重点查首块因果检查 |
| 从变体找到矩阵主核 | [case 1099](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_wave.hip#L1472) → [route&lt;161&gt;](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_wave.hip#L1390) → [launch](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_wave.hip#L1371) → [block127](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_wave.hip#L1009) | 编译族 80。首块 `Lead=2048`，后三块为 0。4 个 wave，256 个线程，16 KiB 动态 LDS |
| 读 V 和计算 PV | [consume](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_wave.hip#L406) 和 [提前读片段](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_wave.hip#L796) | [布局示意和字节偏移](TRANSFER.md)，[反汇编](evidence/b80-inner.json)，[重新采样的事件](evidence/b80s-events.json) |
| 处理异常，核对数值 | [执行与检查](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_stage.py#L897)、[重算](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_stage.py#L790)、[PyTorch](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/4894f091bd9d3473f7a4d0f96338ab9456a26b23/research/bw1000_pv/pv_ref.py#L56) | 区分 FP16 保护和重算。**保护窗口已计时**。复核每个输出的 L2，重算行按实际回退另行构造参考 |

</details>

<details>
<summary>1017 原始固定版本的代码索引</summary>


以下链接固定在实测提交。后续代码行号可能移动，优先按函数名和编译族定位。

1. 在 [Observer.select](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_worker.py#L86) 和 [attend](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_worker.py#L137) 看派发。关闭候选时还原原有 124、123。开启后检查 `(总 KV, 层号)`，再取当前请求的实际页表。四个分块各 48 次命中，运行方案名为 `P127-1017-8192-16384-24576-32768-tail256`。
2. 从 [fit](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L367)、[_combine](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L313) 和 [_pack_dwords](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L512) 追踪中心、尺度和临时布局。[保护阈值](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L157) 在 Python 侧决定，首块量程系数为 1.25。首块一个头的 32 个位置内，至少 4 个分量超出 127.5，或峰值超出 190.5，即从该组向后保护。其它块使用 64 个分量或峰值 381 的门槛。实施时向下对齐至 128 键，尾窗长 256。
3. 在 [1017 的 C++ 入口](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L1380) 看实际实例。首块用 `launch<false,false,2048>`，后三块用 `launch<false,false,0,true,5,100>`。再看 [模板常量](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L1266)、[block127](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L976)、[consume](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L406) 和 [K 到 V 的交接](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L481)。编译时模板族用 74，运行时变体用 1017。首块与主路径每线程分别用 246、245 个向量寄存器，均无 Scratch 溢写。动态 LDS 均为 16 KiB。详见[设备指令](evidence/b74g-isa.json)。
4. 最后看 [主核与修复](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L857) 和 [独立参考](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_ref.py#L55)。普通的局部浮点保护在主核完成。页表异常、分母失稳等情况另进 [重算](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L750)。测量时这两类开销都要计入。只比较首块用 [front_pair](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_model.py#L79)，测整请求用 [pair](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_model.py#L13)，剖析调用另用 [profile_pair](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_model.py#L59)。

</details>

## 1　建两个工作树

### 选定一个带实测记录的版本

下面默认选 `b82h` 复跑 1119。若要复跑 1099 的验证路径，把 `release` 改为 `b80h`。将 `release` 改成 `b74g` 可复跑 1017，`b79h` 可复跑 1091。固定提交号从所选版本的清单读取，不随开发分支最新代码变动。每次测试创建一个全新的输出目录，多个版本并存时工作树路径也要各自独立。

以下命令在 Linux Bash 下执行，要求 Python 3.10 以上、Git 完整历史以及原环境的本地镜像、模型、设备权限。通过组织已确认指纹的 SSH 直连，凭据只允许从自己的本机读取。网络受限时可用内部 Git bundle 传入同一段历史。先按[负责人上手手册](../../docs/bw1000-owner-quickstart.md)从正式分支或离线包完整克隆。在仓库根目录执行以下命令，工作树名称需尚未使用。固定复跑不依赖研究分支。

~~~bash
set -euo pipefail
umask 077
git worktree add --detach ../bw-pv-tools 'refs/tags/bw1000-pv1119-20261227^{commit}'
cd ../bw-pv-tools
p=research/bw1000_pv
release=b82h
manifest="$p/evidence/$release-release.json"
read -r rev family variant < <(python3 -c 'import json,sys
m=json.load(open(sys.argv[1]))
print(m["source"],m["family"],m["variant"])' "$manifest")
git worktree add --detach "../bw-pv-$release" "$rev"
pin=$(cd "../bw-pv-$release" && pwd -P)
python3 -B "$p/test_protocol.py"
for f in /sys/class/drm/renderD*/device; do
    printf '%s  %s  busy=%s  vram_bytes=%s\n' "$f" "$(basename "$(readlink -f "$f")")" \
      "$(cat "$f/gpu_busy_percent")" "$(cat "$f/mem_info_vram_used")"
done
~~~

在 BW1000 的 Linux 环境做独立新检出时，Git 曾将 8 个 `backends/ascend_910c/` 下的旧脚本标为已修改。现场逐文件核对了检出字节与对应提交，8 个文件完全相同，差异来自 CRLF 规范化。这个现象没有涉及本次实现或依赖。可以用 `git -C "$pin" status --short -- backends/hygon_bw1000 portable research/bw1000_pv` 查看复现所需路径，输出应为空。若出现其它内容变化，请据实际差异定位，不要用重置、清理或提交无关文件来通过检查。

用站点监控、进程与显存核对实际空闲的卡。一次 A/B 固定同一张，跨实验不锁死板号。脚本每步在独立容器中运行，挂载只读权重和评测包，结束后释放容器。自己选一处有权限、在仓库之外的私有目录。全流程保留全部中间张量时建议预留 175 GiB 及日志空间，内存盘与宿主 RAM 共享预算。只跑 A/A 与尾块不需要全量激活。

~~~bash
read -r -p 'Idle /dev/dri/renderD... > ' gpu
read -r -p 'Private parent folder outside Git > ' parent
test -c "$gpu" && test -d "$parent" || exit 2
run=$(mktemp -d "$(realpath "$parent")/bwpv.XXXXXXXX")
out="$run/results"
cap="$run/captures"
run_bw1000() {
    python3 -B "$p/reproduce.py" --release "$release" --source "$pin" --out "$out" --gpu "$gpu" \
      --captures "$cap" "$@"
}
run_bw1000 verify aa build tail --plan
run_bw1000 verify aa
run_bw1000 build tail stress causal counters equivalence
~~~

上述命令显式传入版本。本交接分支的 `reproduce.py` 与 `workflow.py` 默认均为 1119。旧固定工作树中的历史默认值不同，所以命令始终显式传入版本。运行通过后，1119 继续沿用 `pin` 和 `out`，历史版按需保存 `pin99=$pin`、`out99=$out` 或 `pin17=$pin`、`out17=$out`，供[敏感层、逐位和全层对拍](TRAJECTORY.md)使用。

[复跑入口](reproduce.py)读取[1119 的配置](evidence/b82h-release.json)、[1099 的配置](evidence/b80h-release.json)或[1017 的配置](evidence/b74g-release.json)，核对源码和编译库。对应库 SHA-256 分别以 `6db0926c6fd8`、`20769efeb477`、`f0064ec9db51` 开头。编译器或镜像不同会导致摘要改变，此时先按原手册核验环境。在自己的开发分支上验证不同实现请用第 5 节。脚本拒绝覆盖已有输出。保持同一 Bash 会话，断线后恢复上面几个变量，按已经完成的阶段接续。

- `aa` 先运行冻结单算子、配对和跟踪，再以 `BW1000_ATTENTION_BUILD=1` 重编，向后两项传入 `BW1000_ATTENTION_FROM`。看 `aa.json`。冻结前三块为 124，尾块为 fragment-pairs 123。单层实验入口或只见 JIT 日志均不足以证明命中。
- `tail/op.json` 为既有第 47 层夹具，8K 新查询、32K 总 KV。FP16 组实测完整边界约为厂商 **27.00 ms**，冻结 **17.70 ms**，[1119 为 **11.87 ms**](evidence/b82h-tail.json)，对厂商约 **2.275×**。历史版 1017 和 1099 的时延另见[同库四候选对照](evidence/b80s-op.json)。以 1119 为例，用 `vendor_full / pv1119_full` 算加速，原始值单位为微秒。另有输入就绪边界和 BF16 接口组。禁止用候选就绪时间去除厂商完整时间。
- `stress`、`causal`、`equivalence` 分别检查压力条件、未来扰动和重放一致性。后者在此编译族仅作为自身重复性检查。`events.json` 是硬件计数，不作墙钟分割。

## 2　准备同一组输入

取得团队的私有评测包，变量 `cases` 指向已解包的目录。应包含 `source.json`、三个天垓评测脚本、`shard0.json` 至 `shard5.json`、`heldout.json`、`reserve.json` 和 `confirmation.json`。不提交题面、答案、激活、权重、原始日志或访问凭据。验收面板六片共 384 条，附加数值输入不参与评分。

~~~bash
read -r -p 'Extracted internal cases directory > ' cases
cases=$(realpath "$cases")
~~~

<details>
<summary>需要重新建立私有包时展开</summary>

在能访问天垓原始资料和分支历史的机器上执行。将 `src` 设为包含 `fresh1/inputs` 的目录。需要其下的 manifest 和第 00、01、08、09、10 块。在项目根目录运行，`run` 是前文的私有目录。lookup 的输入按原脚本的种子生成。生成后内部传输整个目录到目标机，再设置 `cases`。

~~~bash
git fetch origin research/t150-orbit-transfer
git cat-file -t 5faa5c074ade4ec0cee248952ef0b1055c0e46f0
cases="$run/inputs"
mkdir -m 700 "$cases"
python3 -B "$p/cases.py" --heldout "$src" "$run/stage.tar.gz"
tar -xzf "$run/stage.tar.gz" -C "$cases"
python3 -B "$p/reserve.py" "$src" "$cases/reserve.json"
python3 -B "$p/reserve.py" --confirmation "$src" "$cases/confirmation.json"
~~~
</details>

## 3　整模配对和全量数值

~~~bash
run_bw1000 capture
run_bw1000 front front-causal --cases "$cases"
run_bw1000 replay fixed
python3 -B "$p/inspect_run.py" "$out" --level pair

run_bw1000 heldout numeric --cases "$cases"
run_bw1000 recapture live --cases "$cases"
run_bw1000 reserve challenge --cases "$cases"
run_bw1000 confirmation-capture confirmation --cases "$cases"
python3 -B "$p/inspect_run.py" "$out" --level tensors
~~~

- `replay` 重新捕获后依次回放第 47 层的 8K、16K、24K、32K。输入为投影后且 Q/K 已经做完 Norm、RoPE 的真实张量，模型实际接口为 BF16。独立捕获的首块要与其余三块的 K/V 对齐。捕获用额外的同步和复制，时延不参与对比。
- `fixed` 先隔离是否接管首块，再比较完整冻结与新版本。每项 10 对交替请求，使用固定生成轨迹。看 `fixed/first-pair.json`、`fixed.json`、`profile.json` 和 `fixed-receipt.json`。新路径在四个块各 48 层。冻结、候选均为单卡、并发 1、32768 入、128 出、8192 分块、`FULL_DECODE_ONLY`，每请求重放 127 次。Prefill 在该官方模式下按块派发。单算子的图回放是另一项独立测试。
- `numeric` 和 `live` 分别用冻结版与候选自身的激活。每组 3 个请求 × 48 层 × 4 块。每个张量均对拍全部 33,554,432 个元素。第一批 6 个附加输入用于发现风险，第二批 6 个用于独立复核。两批均为每题首块 48 层、后三块各 8 个指定层。`confirmation-capture` 使用新工具生成额外输入，`confirmation` 经 `--op-source` 回到固定实现对拍。
- 查 `same_l2` 时使用小数比值，0.0001 表示 0.01%。`pv_only_l2` 只隔离 PV。`actual_l2` 是最终输出相对相同物理 QKV 的 FP32 公式。`frozen_l2` 单列。出现 `rescued_waves` 时要另查实际重算行，见下节。按最坏张量验收，不用多层均值掩盖超标。

## 4　自然生成和离线核验

~~~bash
run_bw1000 controls natural pack --cases "$cases"
python3 -B "$p/inspect_run.py" "$out" --level natural
python3 -B "$p/guard_cost.py" "$out/pairs.json" "$out/guards.json" \
    --collect "$out/pv/requests.json" > "$out/guard-summary.json"
if python3 -c 'import numpy' >/dev/null 2>&1; then
    python3 -B "$p/stage.py" summarize "$out/summary.json" "$out/pairs.json"
else
    python3 -B "$p/offline.py" summarize "$out/pairs.json" "$out/summary.json"
fi
~~~

`controls` 各自载入官方 AITER BF16、原生 W8A8、冻结浮点 PV。最后一个模型由 `natural` 载入，使用与 `replay` 同一份已验证的库。第二张卡的独立重复实验换新目录，先跑 `natural`，再跑 `controls pack`。同一卡的四份记录必须都有 384 个不同输入，配对按输入摘要一一对应。用贪心自然生成，忽略提前 EOS、固定长度 128，无既定输出序列。

`stage.py summarize` 需要 NumPy，允许在本机仅用脱敏 `pairs.json` 做。输出按题配对重采样。注意保存正确的 `natural-receipt.json` 与 `fixed-receipt.json`，检查镜像、PCI、主核、图配置和实际分块。如果只需复核仓库内记录，从本分支文档工作树运行下列命令。离线审阅需要可读取对应 Git 对象和 NumPy，不需要加速卡。

~~~bash
python3 -B "$p/audit_bundle.py" --release "$release" --level all
python3 -B "$p/review.py" --subset original schedule "$release"
# 复核全部已收录的版本、逐题与逐层记录
python3 -B "$p/review.py"
~~~

实测主机 Python 缺少 NumPy。可直接运行下列备用命令，不在共享系统安装依赖。它使用现有镜像做 CPU 校验，按工具工作树的 Git HEAD 新建临时快照，执行后自动清理。只有已提交版本进入快照。原有 Git 配置、工作区、权重、加速卡和网络均不挂载。`summarize` 只用标准输入传递脱敏的四组配对结果。

~~~bash
python3 -B "$p/offline.py" review --subset original schedule "$release"
python3 -B "$p/offline.py" review
~~~

独立复测只跑了四组自然请求、`build tail replay` 且已有 `pack` 时，可用 `python3 -B "$p/inspect_run.py" "$out" --level panel` 单独复核这一组。若对照臂来自这张卡的同一批实验，附加 `--controls "$other/bf16" "$other/native" "$other/frozen"`，顺序固定。检查器会从各自运行目录重读模型调度、物理设备、容器镜像、源文件和输入摘要，并逐项核对配对文件。它不替代固定轨迹与全层检查。

需要检查 384 条自然请求的中间输出时，另按[敏感层与保护事件核对](TRAJECTORY.md)运行。带采集的运行不能参与速度排名。

<details>
<summary>核对真实重算行</summary>

主对拍会将芯片真实结果同整块默认公式比较。若某个波前走了紧急重算，再用 [rescue_proof.py](rescue_proof.py) 针对该波前独立算稳定的在线 Softmax 和 FP16 PV，以重算后的参考替换这些行，核对局部和完整输出。下面的示例适用于首块基准请求的第 2 层。若测试收到其它输入，按相应标记选择有效层，分析脚本要求确有触发。1119、1099、1091 可以直接使用固定工作树的指令。1017 的旧源码还没有这个检查脚本，单独补入临时工具树。两种做法都不改已验证的库。

~~~bash
proof=$pin
if [[ $release == b74g ]]; then
    proof="$run/proof"
    git worktree add --detach "$proof" "$rev"
    for tool in runner.py rescue_proof.py; do
        git show "b7505df:$p/$tool" > "$proof/$p/$tool"
    done
fi
for trajectory in front live; do
    python3 -B "$proof/$p/runner.py" --gpu "$gpu" --out "$out/rescue-$trajectory" \
        --compiled "$out/build" --inputs "$cap/$trajectory/base" \
        rescue --variant "$variant" --layers 2
done
~~~
</details>

### 关于 RoPE 的启动参数警告

本次现场原日志中，1119 的主测和复测、1125 的独立对照分别运行 BF16、原生 W8A8、冻结 W8A8 和混合 PV。共 12 个进程，每个进程在模型初始化附近都记录过一次相同的提示。vLLM 的 `rotary_embedding_kernel` 启动参数为 `(512, 1, 1)`，编译时标记的 launch bounds 为 256。各组均完成 384 道题，未在这些日志中发现 HIP 异常。该提示也出现在关闭候选的基线上，不能据此判断候选没有命中或改变了 RoPE。未改动镜像中的 RoPE，未单独验证这一提示对其结果或性能的影响。

复跑时用 `grep -F 'larger than launch bounds' <日志路径>` 检查本地原始日志。仍应核对 AITER、四块的实际派发、输出摘要和 Decode 图重放。如有进程异常或核验失败，应先诊断。原始日志保留在现场，不随 Git 交接。

<a id="develop-1119"></a>

## 5　从当前成果继续开发

以下命令从第 1 节的工具树执行，给新成员从本次发布点建立个人工作树。若已有个人分支合入了新交接，跳过创建工作树，把下文的 `$run/dev` 换成该分支的工作树路径。正式版的 `reproduce.py` 不会采用个人源码。给新候选单独的输出目录。以下模板回放当前选中的 1119、1099、1017 或 1091，面对新代码应替换 `family` 和 `variant`。同一次更改只改变一个因素，先用 `--plan` 核对命令。可只复用同一组**冻结输入**，前提是来源一致，卡的选择按本次对照重新核实。不要复用不同版本的 library、op.json 或候选激活。

~~~bash
read -r -p 'New personal Git branch (e.g. work/bw1000-pv-alice) > ' branch
git check-ref-format --branch "$branch"
git worktree add -b "$branch" "$run/dev" HEAD
devout="$run/results-dev"
python3 -B "$run/dev/$p/workflow.py" develop front-causal --out "$devout" \
    --gpu "$gpu" --family "$family" --variant "$variant" --captures "$cap" --plan
~~~

去掉 `--plan` 执行。先看同卡速度、命中和逐项正确性，再运行[五题数值回归](TRAJECTORY.md#开发期的快速排查)。准备验收时补齐与第 3、4 节相同的阶段。`workflow.py` 按所在工作树执行。接手时只读复用 `base`、`front` 等冻结输入。若要重新采集 `live`，请在新的独立目录重做整套采集，避免覆盖已验收的输入。旧工具的默认值不同，每次都显式传 `--family` 和 `--variant`。需要回放 928 时用表中的 65 族固定检出和它自己的 `workflow.py`，跳过 `front`、`front-causal` 和第二批附加输入。其余单算子和整模步骤相同。

| 要验证的问题 | 第一处修改 | 一起检查 |
|---|---|---|
| V 的定标区间、中心和量化步长 | [pv_stage.py](pv_stage.py) 中的 `fit`、`_combine`、`_pack_dwords` | [pv_ref.py](pv_ref.py) 独立 PyTorch 公式，`_pack_dwords` 的 K/V 和 FP16 保护区地址 |
| QK 到 P 及 PV 交接 | [pv_wave.hip](pv_wave.hip) 的 `consume`、`block127`、`transfer::launch` | 先看 `PV_FAMILY` 和 case 编号，图回放对照、[内层指令](inner_loop.py)、[设备计数器](events.py) |
| 命中哪些分块、哪些层 | [risk.py](risk.py) 和 [pv_worker.py](pv_worker.py) 的 `plan`、`attend` | [pv_model.py](pv_model.py)、`profile.json` 的 `calls.pv_main` 与 `calls.old_main`，[stage.py](stage.py) 的逐条检查 |
| 稳定性与边界 | [stress.py](stress.py)、[causal.py](causal.py) | 缺页、极端分数、未来位扰动、重放确定性和原始 KV 内容 |
| 冻结路径 | `backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime` 的 `bw1000_attention_wave_worker.py`，`attention_wave_fragment_pairs.hip` | 123、124 是 A 臂。候选走研究目录的 `pv_worker`，保留 A 臂可切换 |

给新实验加一个未用的变体号，必要时增加一个编译族。相同内核配置也要确认 `policy`、`TRANSFER`、`shift_limits`、`FRONT` 等 Python 选择器返回的值。调整算法时独立更新数值合同和参考。更换 HIP 调度时保持输入与参考不动，同输入核对每个输出元素。保留单卡同轮 A/B，记录真实回退次数，训练用例与阶段验收输入分开。

工作流在 `--compiled` 下只接受已编译库，在 `--verified` 下使用已对拍的库和证据。勿在两步中间换文件。编译失败先看 `build/pv_wave.log`，对拍看 `tail/op.json` 和 `replay/op.json`，整模看 `fixed/paired.json` 及 `fixed-receipt.json`，展开性能归因看 `profile.json`。区分固定输出轨迹的耗时和自然生成得分。二者都需要核实 4×8192 的输入分块与 127 次图重放。

## 6　成员视角的独立复跑样例

### 1119 从空目录复跑

在另一张空闲卡上从 [5127edd](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/5127edd18feab2a8a46bd7b46d2c82518c8741df) 的独立工作树编译。上面的固定提交命令选择 `b82h`，没有复用主测的输入捕获目录和动态库。先用原手册的两个环境变量做 [A/A](evidence/rep82-aa.json)。交接库和从源码重编的 variant 123 机器码相同，FP16 尾块分别 1.526×、1.524×。对应整模固定轨迹为 1.513×、1.499×，后者略低于 1.50×。两次对照各自的 BF16 也重新载入，整请求中位数为 6.1605、6.1300 秒。不要把其中某次波动当成更换 PV 的效果。

随后[完整尾块](evidence/rep82-tail.json)与[整模](evidence/rep82-receipt.json)使用同一份 82 族库。摘要与主测一致。可运行 `python3 -B research/bw1000_pv/review.py --subset owner1119` 验证二进制、派发、图与下表。这里的固定轨迹用于核对接入。

| 验收点 | 复跑结果 |
|---|---|
| 尾块 FP16 完整，厂商 / 冻结 / 1119 | 26.9971 / 17.6833 / 11.8685 ms，同实现相对 L2 0.00492% |
| 冻结 Prefill / Decode / 全请求 | 2.93878 / 1.11303 / 4.05576 秒 |
| 1119 Prefill / Decode / 全请求 | 2.28718 / 1.11353 / 3.40518 秒 |
| 10 对请求，逐对相减再取中位数 | Prefill 省 651.60 ms，Decode 多 0.63 ms，整请求省 650.41 ms |
| 只切换首个 8K 分块 | Prefill 省 30.25 ms，后面三个分块保持相同的混合 PV |

[运行摘要](evidence/rep82-check.json) · [四块单算子](evidence/rep82-replay.json) · [首块](evidence/rep82-first-pair.json) · [交替测量](evidence/rep82-model.json) · [整模事件](evidence/rep82-trace.json)

### 1099 从独立工作树重建

从固定提交 `4894f09` 在一张空闲卡上重新做封存与重编 A/A、完整单算子、真实形状回放、同卡固定轨迹和跟踪。使用第 1 节到第 3 节的流程，运行至 `inspect_run.py --level pair`。重编 80 族动态库的 SHA-256 与主测一致。固定轨迹用于判断接手时是否走对路径。自然生成成绩另见[四组对照](TABLES-1099.md)。

| 复跑项目 | 同卡独立实测 | 判断依据 |
|---|---:|---|
| AITER BF16 与冻结版，封存库、重编库 | 1.516×、1.517× | 123 的设备函数一致，官方实际命中 AITER |
| FP16 尾块就绪，厂商、冻结、1099 | 26.883、17.299、11.198 ms | 相对厂商 2.401× |
| FP16 尾块完整，厂商、冻结、1099 | 26.999、17.697、11.548 ms | 相对厂商 2.338×，同合同 L2 0.00495% |
| 只接管首块，后三块保持 1099 | Prefill 净省 29.53 ms | 同一引擎 10 对时差的中位数 |
| 123/124 → 四块 1099 | Prefill 省 655.19 ms，Decode 多 1.06 ms，整请求省 653.97 ms | 同一引擎 10 对时差的中位数，重放 127 次 |

用 `python3 -B "$p/review.py" --subset owner1099` 复核[冻结 A/A](evidence/own99-aa.json)、[尾块](evidence/own99-tail.json)、[四块](evidence/own99-replay.json)、[源码与编译库](evidence/own99-receipt.json)、[首块增量](evidence/own99-first-pair.json)、[整模](evidence/own99-model.json)、[跟踪](evidence/own99-trace.json)和[复跑摘要](evidence/own99-check.json)。注意整模时差是逐对相减再取中位数，不能直接用两组独立中位数之差替换。

### 1017 原始对照

这组复跑专门核对驱动能否从干净的固定检出重建 1017。使用另一块空闲 BW1000，源码固定在 `f1bc51a`，由独立工具工作树驱动。结果对照使用固定 token，只核验计时与图重放。

| 检查 | 独立实测 | 用什么判断 |
|---|---:|---|
| 厂商 BF16 与冻结 W8A8，封存库、重编库 | 1.509×、1.508× | 两种库的 123 设备函数字节相同，FP16 与 BF16 都核对 |
| 第 47 层 FP16 完整 Attention，厂商、冻结、1017 | 26.999、17.683、11.687 ms | 对厂商 2.310×，同合同相对 L2 0.00495% |
| 只把首块从 124 改为 1017 | Prefill 净省 27.52 ms | 后三块均为同一候选，10 对时差中位数 |
| 从四块冻结改为四块 1017 | Prefill 省 639.32 ms，Decode 增 1.11 ms，整请求省 638.15 ms | 同一进程、同一张卡，10 对时差分开统计，图重放 127 次 |

复核使用 `python3 -B "$p/review.py" --subset original onboarding`。可逐项查[冻结 A/A](evidence/onboard-aa.json)、[尾块](evidence/onboard-tail.json)、[模型实际分块](evidence/onboard-replay.json)、[摘要](evidence/onboard-check.json)、[源码和库回执](evidence/onboard-receipt.json)、[整模配对](evidence/onboard-model.json)和[设备跟踪](evidence/onboard-trace.json)。1017 和 1099 记录互相独立。

## 7　每轮开发需要多长时间

以下是[开发工作树](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/7d062e124a14fb45a4f0c7d09f899a48351d3432/research/bw1000_pv)的实测排期。每一步单独起个人容器。时间取启动标记 `run.json` 与对应结果文件的修改时间之差，包含编译、预热和模型加载。实际时间受机器负载影响。各阶段有包含关系，不能把表中每一行相加。

| 工作 | 计时起止 | 本次分钟 |
|---|---|---:|
| 第 47 层 FP16、BF16 尾块 | `tail/run.json` 到 `tail/op.json` | 0.90 |
| 实机四块回放 | `replay/run.json` 到 `replay/op.json` | 1.59 |
| 首块开关、整模同卡交替、性能跟踪及结果核验 | `fixed/run.json` 到外层 `pair-check.json` | 8.28 |
| 已备好冻结输入，完整开发命令 | `build/run.json` 到外层 `pair-check.json`，含上三行和其它检查 | 12.29 |
| 加上重新捕获冻结输入 | `capture/run.json` 到外层 `pair-check.json` | 21.58 |
| 五题数值回归，另起一次模型 | `pressure/run.json` 到 `pressure/pressure.json` | 5.90（1099）、5.85（1119） |

相同机器与冻结输入下，一般先跑尾块。候选有收益再跑全套 `develop` 和 5 题回归，合计约 18 分钟。定版用正式 384 题四组对照、额外检索和完整逐层对拍。

正式 384 题只跑一次 1119，含初始化和图捕获约 27 分钟。单卡依次复跑四组约 2 小时 23 分钟。另做 240 题检索，1119 约 18.5 分钟，包含旧版对照在内的五组约 1 小时 55 分钟。完整逐层 PyTorch 检查额外约 25.8 卡时。阶段报告应分开列出任务评分、逐层相对 L2 和时延。换卡重测与同题轮换只用于检验稳定性。参考[评测预算与问答分析](EVALUATION.md)。

开发中有变化时，不要把旧版本的题目得分或逐层结果当成新实测。

两轮验证的代码应分别核对。[开发提交的回执](evidence/dev82-receipt.json)与固定版动态库的文件摘要不同，设备端汇编摘要相同，详见[开发汇编](evidence/dev82-isa.json)和[定版汇编](evidence/b82h-isa.json)。开发版复用自己的库完成尾块、四块和固定轨迹。之后在[回归检查修订](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/b953a0c17fbb7bfe89d815e80a128a4d28abf00e/research/bw1000_pv)中保留同一份二进制，重跑[双版本单算子](evidence/dev82-both.json)后验证历史压力点。修订将层、分块坐标的创建移到 vLLM 工作进程，避免跨进程序列化改变索引结构。首个观察器在预热时即被覆盖断言拦截，未计入结果。
