# 只改变内区指数，核对 1119 的收益

**目的**　将第 82 组 的保护条件、物理 KV、V 临时布局、P127 数值合同、INT8 PV 调度与工作量保持一致，只替换未受保护键的指数。正式候选仍为 1119。1091 等早期对照使用旧调度或旧保护，不能精确拆出 1119 中的这一项。

- 对照 1119 在内区用 FP32 位表示构造分段线性近似，保护与重算区使用硬件指数。
- 诊断 1125 在内区也使用硬件 exp2。两者都在同一个 83 族编译库里，`Pickup=161`、`Publish=true`。首块 `Lead=2048`，其它分块为 0。两者使用相同的指数平移、P127、FP32 分母与 4096 裁剪损失阈值。分支差异只在 `HardwareExp`。硬件 exp2 指目标设备的原生近似指数指令，不能将它当作数学上无误差的指数。
- 独立算子固定同一份输入。整模固定相同的生成 token 只控制请求轨迹，各层隐藏状态、保护窗口仍可能不同。另用自然生成按题评分。定标、写页、暂存和回退都在完整计时范围内。

## 复跑方法

在此实验提交的干净检出中，先按[交接手册](HANDOFF.md)准备 `gpu`、`cases`、`run`。一次 A/B 选择同一张空闲卡。下列目录必须是新的，私有捕获可以单独放在有足够容量的临时盘。保留全部激活时应预留 120 GiB。每节可独立执行，按节检查原始结果后再继续。整个实验不要切换源码和设备。

~~~bash
set -euo pipefail
umask 077
p=research/bw1000_pv
root="$run/exp83"
buf="$run/activations83"
exp_control() {
    python3 -B "$p/workflow.py" --out "$root" --gpu "$gpu" --cases "$cases" \
      --captures "$buf" --family 83 --variant 1125 "$@"
}
exp_run() {
    local name="$1"
    shift
    python3 -B "$p/runner.py" --gpu "$gpu" --out "$root/$name" "$@"
}
~~~

### 先核对封存版和两个指数分支

~~~bash
exp_control verify aa build tail stress causal counters equivalence
exp_run both-tail --compiled "$root/build" op --verify --variants 1119 1125 \
  --dtypes fp16 bf16 --rounds 21 --extras
exp_run both-count --compiled "$root/build" pmc --variants 1119 1125
python3 -B "$p/events.py" "$root/both-count/counters.json" "$root/both-events.json"
~~~

### 用同一激活做四个分块的 A/B

~~~bash
exp_control capture front front-causal replay
exp_run both --compiled "$root/build" --inputs "$buf/base" --first-inputs "$buf/front/base" \
  op --verify --variants 1119 1125 --keys 8192 16384 24576 32768 --dtypes fp16 bf16 --rounds 15 --extras
exp_run switch --verified "$root/both" model --variant 1125 --keys 8192 16384 24576 32768 \
  --rounds 20 --schedule-pair 1119
python3 -B "$p/schedule_audit.py" "$root/switch/schedule-pair.json" "$root/both/op.json"
exp_control fixed
python3 -B "$p/inspect_run.py" "$root" --level pair
~~~

### 对拍和自然生成

~~~bash
exp_control heldout numeric recapture live
exp_control controls natural pack
python3 -B "$p/inspect_run.py" "$root" --level panel
python3 -B "$p/guard_cost.py" "$root/pairs.json" "$root/guard.json" \
  --collect "$root/pv/requests.json" > "$root/guard-summary.json"
~~~

固定轨迹的命令里 `--schedule-pair 1119` 以 1119 作第一个对照，正数表示切换成 1125 后省时。不要将固定轨迹的结果用于下游评测。仅使用硬件指数的替换不会消除 V 的动态舍入与 P127 的近似。
