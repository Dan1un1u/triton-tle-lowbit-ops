# 910C 负责人开发上手

当前工作从 Qwen3-30B-A3B-Instruct-2507 的 W8A8 和 32K 分页 Attention 接续。910C 负责人负责该芯片的 kernel、派发和实测。宿主机、接入和公共环境由项目 leader 管理。算子的输入输出、量化规则和验收用例由算子负责人、leader 对齐。 [Qwen3 算子交接](handoff-910c.md)

## 1. 登录并领取一份个人代码

在平时使用的本机和网络上直连堡垒机。从 leader 领取完整 SSH 用户名、堡垒机域名和主机指纹。首次连接核对指纹，保存后使用以下命令。密码在本机终端提示时输入。

```powershell
$login = '你的完整 SSH 用户名'
$gateway = 'leader 提供的堡垒机域名'
ssh -4 -p 2224 -o ProxyCommand=none -o ProxyJump=none -o StrictHostKeyChecking=yes "$login@$gateway"
```

下列命令在 910C 宿主机执行。将 `your-id` 改成自己的标识。现有镜像内有 Git，宿主机可以直接借这个镜像从同步好的基线标签建立个人仓库。

```bash
project=/data/flagos-qwen3-int8-2507
image=local/flagos-qwen3-int8:ascend-flagtree-2507
tag=qwen3-30b-910c-baseline-20261202
dev=your-id
work="$project/developers/$dev"
mkdir -p "$work/results"

docker run --rm --pull=never --network none \
  -v "$project/source/triton-tle-lowbit-ops:/seed:ro" \
  -v "$work:/work" --entrypoint /usr/bin/git "$image" \
  clone --no-hardlinks --single-branch --branch "$tag" /seed /work/repo
```

个人仓库使用 `$work/repo`，测试结果和编译缓存放到 `$work/results`。第一次检出基线标签会得到 detached HEAD，进入开发容器后从该位置建任务分支。已有个人检出时可直接复用。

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

## 3. 第一项任务复跑 Qwen3 W8A8 expert Down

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

## 4. 复跑整模并确认候选真正被调用

本次已归档的 32K 对照使用一张 910C 的两个 die，物理板卡 1 的逻辑 die 2、3，TP=2，`FULL_DECODE_ONLY`。先结束自己的单 die 容器，再检查两个 die 都空闲。以下命令在宿主机执行，使用个人仓库里的基线清单。

```bash
npu-smi info -t proc-mem -i 1 -c 0
npu-smi info -t proc-mem -i 1 -c 1
python3 "$work/repo/backends/ascend_910c/tools/verify-baseline.py" --project "$project"
bash "$project/tools/replay-32k.sh"
```

复跑脚本会打印独立结果目录。记录同一组 32,768 输入、128 输出、并发 1 的 Prefill、Decode 和整请求中位数。归档的固定轨迹数据如下，单位为 ms。

| 阶段 | BF16 | W8A8 |
| --- | ---: | ---: |
| Prefill | 2,095.85 | 1,740.39 |
| Decode | 1,579.46 | 1,055.13 |
| 整请求 | 3,685.15 | 2,799.00 |

现有脚本从部署历史目录复制已验证的 overlay。在测个人改动时，使用自己的候选启动配置与输出目录，按 [W8A8 启动脚本](../backends/ascend_910c/replay/c8-decode-host-compat-v2/w8a8-input/run.sh) 的挂载和导入位置接入候选。用 worker 日志或 profiling 确认实际调用及回退，再记入整模结果。交回提交号、镜像 ID、形状、卡号、两种计时的原始样本、相对 L2 和实际派发证据。

## 5. 回到已验证的基线

GitHub 基线标签是 `qwen3-30b-910c-baseline-20261202`。日常开发从标签开任务分支。恢复时在一个新目录检出标签，取得当时的代码与验收记录。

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
