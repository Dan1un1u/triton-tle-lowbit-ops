# 910C 的分页 PV 迁移试验

这是一份独立研究代码，基于冻结的 910C C8 交接版 `ec7c39f`、早期 INT8 PV 试验 `54e3e48` 以及天垓的 `full_select`（`4e3b8b9`）。借用了同一项目中并行开发的 `research/pv_quant/pv8_910c` 的三槽 MIX 流水、基准、模型钩子和校验框架，在独立副本上改为固定 C8 的 V 码、保护整页和交错舍入。首 token 与最近 4 个位置的稀疏保护属于那份对照实现。研究版不修改冻结分支和宿主机共享脚本。

## 固定边界

Qwen3-30B-A3B-Instruct-2507，W8A8。单板双 die、TP=2，每个 rank 有 16 个查询头、2 个 KV 头，头宽 128。模型一次调度 32768 个输入 token，Attention 内部按 8192 切分，首块保持 CANN。后续三块保留 C8 的 INT8 QK、通道尺度、页表、因果掩码、BF16 输出、整块守卫及重算。16K 用 FP16 分数，24K、32K 用有符号 INT8 分数。首个和当前 512-token 页浮点 PV，中间页 INT8 PV。保留原 KV 缓存和 Decode。单算子以该块 KV 更新、Q 准备、V 暂存、主核、检测及可能的回退计时。整模沿用 C8 的 arg_cache 和 FULL_DECODE_ONLY。

## 复跑入口

在有原始冻结输入和镜像的 910C 宿主机上从本目录运行。先查 npu-smi 与已有容器的设备映射，使用一块空闲物理板。每轮在自己的临时目录中编译和运行。独立实验可加 `--private` 按板串行，默认沿用交接队列。权重、实机 QKV 和可执行二进制均留在原机。

```bash
board=3
python3 run.py --board "$board" --rounds 32 --profile
python3 run.py --board "$board" --context 16384 --overlap --rounds 32
# 将以上两份 WORK 行中的实际路径依次赋给 tail 和 mid。
python3 verify.py "$tail" --threads 12
python3 verify.py "$mid" --threads 10
python3 live.py "$tail" --mid "$mid" --board "$board" --no-expand --rounds 10
```

误差分三类报告。候选对冻结 C8 是用户要求控制的输出差异。独立 PyTorch 对拍检验相同算法的实现。固定分数后用浮点 P 乘还原的 V，检验 PV 本身的误差。原始 BF16 投影的完整浮点参考另列，包含上游 QK 和 KV 改变量。预填充测速使用固定续写，不能用于判断任务得分。
