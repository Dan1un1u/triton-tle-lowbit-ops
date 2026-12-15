# 910C 负责人开发上手

当前工作从 Qwen3-30B-A3B-Instruct-2507 的 W8A8、32K 分页 Attention 和 C8 Prefill SwiGLU 8 段流水接续。910C 负责人负责该芯片的 kernel、派发和实测。宿主机、接入和公共环境由项目 leader 管理。算子的输入输出、量化规则和验收用例由算子负责人、leader 对齐。 [Qwen3 算子交接](handoff-910c.md)

## 1. 登录并选择开发入口

在平时使用的本机和网络上直连堡垒机。从 leader 领取完整 SSH 用户名、堡垒机域名和主机指纹。首次连接核对指纹，保存后使用以下命令。密码在本机终端提示时输入。

```powershell
$login = '你的完整 SSH 用户名'
$gateway = 'leader 提供的堡垒机域名'
ssh -4 -p 2224 -o ProxyCommand=none -o ProxyJump=none -o StrictHostKeyChecking=yes "$login@$gateway"
```

**当前首要任务是 C8 Prefill Attention。** 登录后直接按 [C8 Attention 开发手册](../backends/ascend_910c/replay/c8_attention/README.md) 从本分支建立个人仓库，依次执行 `build`、`operator`、`e2e`。目标是复现 8K 新 query、32K 总 KV 的 9.5 ms 级基线，再做同卡 A/B，检查两个 rank 在 24K、32K 都命中候选。该流程自动启动容器，跳过下文第 2～4 节。

以下是其他算子的通用上手流程。下列命令在 910C 宿主机执行。将 `your-id` 改成自己的标识。现有镜像内有 Git，宿主机可以直接借这个镜像从同步好的交接分支建立个人仓库。

```bash
project=/data/flagos-qwen3-int8-2507
image=local/flagos-qwen3-int8:ascend-flagtree-2507
handoff=handoff/910c-kernels
dev=your-id
work="$project/developers/$dev"
mkdir -p "$work/results"

docker run --runtime=runc --rm --pull=never --network none \
  -v "$project/source/triton-tle-lowbit-ops:/seed:ro" \
  -v "$work:/work" --entrypoint /usr/bin/git "$image" \
  clone --no-hardlinks --single-branch --branch "$handoff" /seed /work/repo
```

个人仓库使用 `$work/repo`，测试结果和编译缓存放到 `$work/results`。进入开发容器后从交接分支新建个人任务分支。已有个人检出时，先同步交接分支的更新，再从更新后的提交开任务分支。

## 2. 选空闲 die 并进入容器

每人自行检查空闲设备。先看物理板卡、板内 chip 和逻辑 die 的对应关系。例子使用物理板卡 1 的 chip 0，也就是宿主机逻辑 die 2。核对后再启动自己的容器。

```bash
npu-smi info -m
npu-smi info -t proc-mem -i 1 -c 0
logical_die=2

docker run --rm -it --runtime=ascend --pull=never --network none \
  --ipc=private --shm-size=8g --name "flagos-910c-$dev" \
  -e ASCEND_VISIBLE_DEVICES="$logical_die" -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e FLAGOS_DEV_ID="$dev" -e TASK_QUEUE_ENABLE=0 -e USE_FLAGGEMS=0 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$project/models:/models:ro" -v "$work/repo:/workspace" -v "$work/results:/result" \
  -w /workspace --entrypoint /bin/bash "$image"
```

镜像提供 CANN、PyTorch、FlagTree 和 vLLM。容器里编辑的 `/workspace` 是自己的宿主机代码，退出后代码和结果仍在。容器里这颗 die 的逻辑名是 `npu:0`。

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export PYTHONPATH="/workspace:/opt/flagos-flagtree:${PYTHONPATH-}"
export TRITON_CACHE_DIR=/result/triton-cache
git switch -c "backend/910c-${FLAGOS_DEV_ID}-expert-down"
python -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))'
python -m portable.verify --device npu
```

首次验证预期看到 Qwen3 QKV 投影前的 RMSNorm、SwiGLU 以及两组 expert Down 对拍通过。若 Python 看不到卡，先核对设备映射和本人的容器挂载。宿主机驱动或公共镜像异常由 leader 协调。

## 3. 单算子开发示例 Qwen3 W8A8 expert Down

在个人容器里运行真实权重用例。TP=2 时单专家的本地矩阵为 `N=2048,K=384`，两边 rank 分别有权重切片。先确认 `M=1` 和 `M=8` 的相对 L2 低于 1%，再记录 CANN FP16 对照的两种计时。

```bash
for rank in 0 1; do
  python qwen3_int8/bench_gemm.py --device npu --tp-size 2 --tp-rank "$rank" --rows 1 8 \
    --int8-checkpoint /models/int8 --float-checkpoint /models/float \
    > "/result/expert-down-rank-$rank.log" 2>&1
done
```

- 通用入口在 [`scaled_int8_gemm`](../qwen3_int8/int8_gemm.py)，910C 的 Cube、路由及启动代码在 [expert Down 特化目录](../backends/ascend_910c/replay/profile-32k-native-expert-down-cube-v1-input/)。
- 每轮先固定形状、scale、精度和计时边界。相对 L2 用 PyTorch 同精度同实现参考。厂商 FP16 和低比特分别记录输入就绪时延，以及从真实上游输入开始计入动态量化、布局整理和必要写回的时延。
- 根据 profiling 一次改一处，先重跑对拍，再做同卡 A/B。expert Down 单矩阵验证通过后，再把 MoE 路由、分组和合并纳入计时。

改动提交到个人任务分支。仓库出网依现有接入安排，也可用 `git bundle create /result/910c-expert-down.bundle HEAD` 带到有仓库权限的本机，从 bundle 取该提交后推送个人分支。

## 4. 复跑 Gate/Up 与 SwiGLU 流水

当前流水包支持四组 32K 路由回放和单板双 die 整模复跑。整模使用物理板卡 3 上的逻辑 die 6、7，按 TP=2、`FULL_DECODE_ONLY` 跑 32,768 输入和 128 输出。先结束自己的单 die 容器，再检查参与复跑的 die 都空闲。下面的命令在宿主机使用个人仓库执行。

```bash
bundle="$work/repo/backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1"
npu-smi info -t proc-mem -i 3 -c 0
npu-smi info -t proc-mem -i 3 -c 1
bash "$bundle/replay.sh" operator 6
bash "$bundle/replay.sh" e2e
```

单算子入口可指定空闲的逻辑 die，验证分段版和串行版输出一致，并查看 Cube 和 Vector 的重叠。整模入口在独立目录中比较串行直写与 8 段流水，保存精度、实际派发、Prefill、Decode 和整请求结果。记录候选每个 rank 的 48 层 Prefill 调用及 127 次 Decode 图重放。修改候选时在个人分支保存代码提交、镜像 ID、形状、设备、原始样本和同合同相对 L2。 [当前流水复跑包](../backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/README.md)

## 5. 回到已验证的基线

此次新增 C8 Attention 开发入口之前的完整版本是 [e70a4ba](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/e70a4ba29cec4bdf66372d56239efcc79a438d1f)，可在新目录按该提交恢复。

原始基线标签是 `qwen3-30b-910c-baseline-20261202`。需要复跑当时的 BF16 与 W8A8 对照时，在一个新目录检出标签，取得当时的代码和验收记录。

```bash
git clone --single-branch --branch qwen3-30b-910c-baseline-20261202 \
  https://github.com/Dan1un1u/triton-tle-lowbit-ops.git qwen3-910c-baseline
cd qwen3-910c-baseline
git log -1 --oneline
python3 backends/ascend_910c/tools/verify-baseline.py
```

基线清单保存了已验证的 kernel 源码提交、镜像 ID、模型文件位置及校验值、可复跑的脚本和原始计时样本。随标签保存的压缩包包含 203 份带原部署相对路径的复跑文件，包括 195 份编译产物、项目 wheel 和启动脚本。完整 32K 复跑还使用 910C 上的镜像、权重、历史 fixture 和编译缓存。 [基线清单](../backends/ascend_910c/baselines/qwen3-30b-20261202/baseline.json) · [复跑文件](../backends/ascend_910c/baselines/qwen3-30b-20261202/runtime-artifacts.tar.gz)

需要恢复指定编译产物或启动脚本时，运行上面的校验命令，再解包到一个新目录。由 leader 核对清单中的相对路径和部署目录后，恢复对应文件。

```bash
restore=$(mktemp -d)
tar -xzf backends/ascend_910c/baselines/qwen3-30b-20261202/runtime-artifacts.tar.gz -C "$restore"
printf '%s\n' "$restore"
```
