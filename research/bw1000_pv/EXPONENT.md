# 只改变内区指数，核对 1119 的收益

**目的**　将第 82 组的保护条件、物理 KV、V 临时布局、P127 数值合同、INT8 PV 调度与工作量保持一致，只替换未受保护键的指数。正式候选仍为 1119。1091 等早期对照使用旧调度或旧保护，不能精确拆出 1119 中的这一项。

- 对照 1119 在内区用 FP32 位表示构造分段线性近似，保护与重算区使用硬件指数。
- 诊断 1125 在内区也使用硬件 exp2。两者都在同一个 83 族编译库里，`Pickup=161`、`Publish=true`。首块 `Lead=2048`，其它分块为 0。两者使用相同的指数平移、P127、FP32 分母与 4096 裁剪损失阈值。分支差异只在 `HardwareExp`。硬件 exp2 指目标设备的原生近似指数指令，不能将它当作数学上无误差的指数。
- 独立算子固定同一份输入。整模固定相同的生成 token 只控制请求轨迹，各层隐藏状态、保护窗口仍可能不同。另用自然生成按题评分。定标、写页、暂存和回退都在完整计时范围内。

## 复跑方法

先按[交接手册](HANDOFF.md)准备 `gpu`、`cases`、`run`。从最新工具工作树建立本实验的独立固定检出，完成以下单算子和单模型实验后再回到工具树。一次 A/B 选择同一张空闲卡。下列目录必须是新的，私有捕获可以单独放在有足够容量的临时盘。下列三节预留 120 GiB。若要同时保留扩展数值验证的激活，建议预留 180 GiB。逐节顺序执行，后续命令依赖前面生成的编译结果、回放凭据及捕获文件。切回工具树仅用于读记录和运行已指定的核验程序，内核源码和设备保持不变。

~~~bash
set -euo pipefail
umask 077
tools=$(pwd -P)
git worktree add --detach "$run/exp83-src" a30c96575ab3acccf2ff796697d2dd658db0d226
exp_pin="$run/exp83-src"
cd "$exp_pin"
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

## 固定输入的实测

[实现提交](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/a30c96575ab3acccf2ff796697d2dd658db0d226/research/bw1000_pv)内编译 83 族，库摘要 `9ffe143308a4…`。用独立一轮[原始 A/A](evidence/b83-aa.json)确认冻结和重编的 123 机器码相同。两次固定轨迹比值为 1.497× 和 1.509×。另起的[单算子双臂对照](evidence/b83-both-tail.json)固定第 47 层，8K 新查询、32K 总 KV，FP16 输入和输出，中位数来自 21 次图计时。两种指数方案都仅扩展 KV 头 3 从键下标 26,048 开始的浮点保护区域。

| 实现 | 输入就绪 ms | 完整 ms | 完整对厂商 | 同实现相对 L2 | PV、指数和 K 合计偏差 |
|---|---:|---:|---:|---:|---:|
| 厂商 FP16 | 26.879 | 26.997 | 1.000× | — | — |
| 冻结浮点 PV | 17.297 | 17.679 | 1.527× | — | — |
| 1125，全区硬件指数 | 14.105 | 14.454 | 1.868× | 0.0050% | 0.0466% |
| 1119，内区分段指数 | 11.516 | 11.868 | 2.275× | 0.0049% | 0.0558% |

固定内区调度和保护规则，切换指数节省 **2.586 ms**。采用硬件指数的方案仍比冻结浮点 PV 省 **3.226 ms**。两者合计 5.811 ms，其中只切指数对应约 44.5%。剩余部分包括 INT8 PV、暂存、片上布局、归约、调度和其它实现差别，不能全算成 INT8 乘法本身的加速。模型实际使用的 BF16 接口下，两种指数方案分别为 14.533 和 11.927 ms，方向相同。

[两份指令统计](evidence/b83-isa.json)将长分块的两个主核关联到[实际派发和计数](evidence/b83-both-events.json)。均采用 4 个 wave、16 KiB 动态 LDS、无栈溢写。长段函数内静态指数指令从 1119 的 64 条增至 1125 的 128 条，使用的向量寄存器从 245 变为 243。静态计数不等于动态执行次数。

| 尾块实际事件中位数 | 1119 | 1125 |
|---|---:|---:|
| wave 数 | 8,192 | 8,192 |
| 向量内存读指令 | 34,865,664 | 34,865,664 |
| 向量内存写指令 | 532,480 | 532,480 |
| LDS 指令 | 81,505,920 | 81,505,920 |
| LDS bank 冲突 | 0 | 0 |
| LDS 等待计数 | 127,073,643 | 103,331,566 |
| 设备活跃周期 | 17,233,316 | 21,118,419 |

1125 的 LDS 等待计数低 18.7%，设备活跃周期却高 22.5%。同样的内存指令数也不能保证 HBM 流量严格相同，实测 FetchSize 相差约 0.43%。单独减少等待计数不能替代实际时延与发射指令的核对。

## 整模中指数的贡献

[同源回放](evidence/b83-both.json)复用冻结模型的实机输入，各取 15 次设备图计时的中位数，含全部准备。这个表使用整模走的 BF16 接口。上一节的 21 轮夹具和本表输入另行捕获，分别比较。

| 总 KV | 冻结 ms | 全区硬件指数 1125 ms | 内区分段指数 1119 ms | 由 1125 改为 1119 省 ms |
|---|---:|---:|---:|---:|
| 8K | 3.110 | 3.011 | 2.783 | 0.228 |
| 16K | 7.983 | 6.627 | 5.560 | 1.067 |
| 24K | 12.872 | 10.729 | 8.939 | 1.790 |
| 32K | 17.690 | 14.314 | 11.607 | 2.707 |

[两条新路径在同一引擎内交替](evidence/b83-switch.json)，20 对固定生成轨迹，正向和反向各 10 对。每个请求覆盖 4 块各 48 层，Decode 图重放 127 次。以下报各自中位数，以及每对时延相减后的中位数和区间。省时按 1125 减 1119 计算。

| 阶段 | 1125 ms | 1119 ms | 配对节省 ms | 95% 区间 ms |
|---|---:|---:|---:|---:|
| Prefill | 2576.99 | 2289.68 | 287.55 | 287.15 至 287.74 |
| Decode | 1138.44 | 1138.77 | −0.20 | −0.95 至 0.24 |
| 整请求 | 3719.07 | 3432.10 | 287.05 | 286.04 至 287.89 |

Prefill 与整请求均 20 对全部提速。整请求平均省 286.84 ms，交换两者执行顺序后，两个方向配对中位数为 286.82 和 287.05 ms。两种指数改变后续激活，实际扩大保护的 tile 数分别为 1,182 和 1,200，因此这是替换指数的整模净效果，包含由此引起的后续差别。

[1125 与冻结版单独交替](evidence/b83-model.json)的 10 对请求中，全区硬件指数的混合 PV 仍然快于冻结版。Prefill 配对省 363.66 ms，整请求省 364.19 ms。另一次[设备跟踪](evidence/b83-trace.json)中，四块各 48 层的 Attention 完整路径分别省 16.38、67.06、115.41 和 167.68 ms，合计 366.54 ms。不能把互相独立的两个固定轨迹差值相加，当成正式自然生成成绩。

## 扩展数值验证

以上脚本运行到 `panel` 后，若要同时做两批额外验证，保留全部激活需要至少 160 GiB 可用空间，建议预留 180 GiB。输入准备见[交接手册](HANDOFF.md)。继续在同一个 shell 中执行。

~~~bash
exp_control reserve challenge confirmation-capture confirmation
python3 -B "$p/inspect_run.py" "$root" --level natural > "$root/checked.json"
~~~

### 复核真实分母修复

另选实际触发过分母保护的首块，不人为篡改分母。前述 `front` 和 `live` 的私有捕获分别来自冻结与候选轨迹，须保留到下列命令成功结束。每个目录只写一次。这里的第 2 层从 0 起算。

~~~bash
cd "$exp_pin"
for trajectory in front live; do
    python3 -B "$p/runner.py" --gpu "$gpu" --out "$root/rescue-$trajectory" \
        --compiled "$root/build" --inputs "$buf/$trajectory/base" \
        rescue --variant 1125 --layers 2
done
cd "$tools"
~~~

仅核对本分支归档时可在工具树运行以下命令。1125 的独立四组自然生成做了一次，`audit_bundle.py` 只核验到 `tensors` 层级，另用 `review.py` 核验这次自然生成。1119 的独立复测和张量扫描另见[主报告](REPORT.md)。

~~~bash
python3 -B "$p/audit_bundle.py" --release b83 --level tensors
python3 -B "$p/review.py" --subset exponent_control
~~~

## 逐张量误差

前两组各为 3 个请求 × 48 层 × 4 块。另两组固定冻结轨迹，每组 6 个输入，每个输入回放首块 48 层和其余 3 块各 8 个重点层，共 432 份。共计每版 2,016 份张量。12 个额外输入的哈希在两版中逐题一致，均不在 384 题下游面板内，不计入任务命中率。每份张量检查全部 33,554,432 个元素。每列分别取相对 L2 的最大值。第一组固定冻结版采集输入，后续层不会随着当前候选改变。第二组从各自真实运行时取数，会包含前面层改变造成的输入差异。按实际使用的精度和舍入对照 PyTorch。

| 输入来源 | 版本 | 同实现 | 仅 PV | 仅指数 | 算法合计 | 最终输出对浮点公式 |
|---|---|---:|---:|---:|---:|---:|
| 冻结 | [1119](evidence/b82h-numerics.json) | 0.07817% | 0.79894% | 0.45631% | 0.79999% | 0.81760% |
| 冻结 | [1125](evidence/b83-numerics.json) | 0.07908% | 0.79896% | 0.00000% | 0.79896% | 0.81661% |
| 各自的激活 | [1119](evidence/b82h-live-numerics.json) | 0.08752% | 0.79894% | 0.46256% | 0.79999% | 0.81760% |
| 各自的激活 | [1125](evidence/b83-live-numerics.json) | 0.08741% | 0.79896% | 0.00000% | 0.79896% | 0.81661% |
| A 组额外输入 | [1119](evidence/b82h-challenge.json) | 0.08010% | 0.81479% | 0.47265% | 0.81624% | 0.83346% |
| A 组额外输入 | [1125](evidence/b83-challenge.json) | 0.07929% | 0.81484% | 0.00000% | 0.81484% | 0.83214% |
| B 组额外输入 | [1119](evidence/b82h-confirmation.json) | 0.07869% | 0.81513% | 0.44682% | 0.81621% | 0.83346% |
| B 组额外输入 | [1125](evidence/b83-confirmation.json) | 0.07788% | 0.81515% | 0.00000% | 0.81515% | 0.83238% |

硬件指数相对于采用同一 exp2 的参考，指数近似这一项为零。消除它之后，PV 算法误差的最坏值仍接近 0.8%。各项最大值可来自不同的位置，误差方向也不同。不能从两种最大值之差解释单个张量的误差成因。

[冻结轨迹](evidence/b83-rescue.json)和[1125 真实轨迹](evidence/b83-live-rescue.json)都在首个分块的第 2 层、第 0 个 token、第 2 个 KV 头检测到分母异常。两个轨迹分别出现最小 log2 分母 −63.923 和 −63.947。使用该位置的有效前缀独立计算稳定的参考值后，被重算部分的 BF16 输出相对 L2 都为零，整张量依次为 0.02809% 和 0.02805%。这证明重算确实被调用，且对应行结果正确。该位置只有一个可见键，未经修复的对照也给出相同输出。因此这个样本不能用来推断移除保护会造成多大误差。

## 硬件指数版的独立自然生成评测

使用相同的 384 题，与主版分开载入。硬件指数版 **1125** 对同卡官方 BF16 整请求为 **1.637×**，Prefill 1.655×，Decode 1.597×。即便内区全部使用硬件指数，保留 INT8 PV、分母、保护和片上调度，这套混合方案仍超过 1.6×。只测过这一组四路自然生成，此处作为诊断对照。

| 同卡记录，均值 | Prefill s | Decode s | 整请求 s | HotpotQA / 192 | SQuAD / 96 | 检索 / 96 | 总计 / 384 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方 AITER BF16 | 4.2863 | 1.8467 | 6.1373 | 92 | 58 | 48 | 198 |
| 原生 W8A8 | 4.1326 | 1.5815 | 5.7180 | 90 | 60 | 46 | 196 |
| 冻结 W8A8 | 2.9314 | 1.1156 | 4.0509 | 93 | 58 | 51 | 202 |
| 1125 硬件指数 | 2.5897 | 1.1561 | 3.7495 | 91 | 57 | 50 | 198 |

[同卡 1125 正式配置对照](evidence/natural-1125-summary.json)相对原生 W8A8 多命中 2 题，差值 +0.52 个百分点，95% 区间 −2.08 至 +3.13。[逐题派发与时延](evidence/natural-1125-pairs.json)及[保护事件](evidence/natural-1125-guards.json)确认所有 384 题 Prefill 均快于冻结版，扩大过浮点区，未触发分母重算。[整模回执](evidence/natural-1125-receipt.json)与固定轨迹复用同一个库和四块回放证据。

[1119 相对 1125 的逐题得分变化](evidence/scores-1119-vs-1125.json)只比较行为。三套对照独立加载，逐题输入、对照的三份输出摘要和得分一致。1119 比 1125 多命中 6 题，13 题由错转对、7 题由对转错，+1.56 个百分点，95% 区间 −0.52 至 +3.91。两版候选有 110 题的完整输出相同。收益主要看速度，不能由此宣称近似指数比硬件指数更准确。

两组独立加载的 Decode 用时有系统性差别。这轮 1125 比冻结版多用 40.49 ms，同一引擎的 10 对固定轨迹仅相差 0.42 ms。用下列实验核对自然生成中执行顺序与单次装载的影响。不能将两次独立加载的时延差直接算在指数上。

### 三组在同一引擎交替

开跑前固定比较冻结版、1119 与 1125，使用六种顺序，每种 64 题，任务内部均衡。每个问题连续生成三次，期间保持 Decode 图、权重、缓存类型、设备和同一进程。关闭前缀缓存，两个候选共用 83 族动态库。检查 3 × 384 个结果与各自单独运行的输出和图重放情况。按问题配对计算分阶段差值和 20,000 次重抽样区间，不把输入重复统计为新的准确率样本。

在包含最新核验工具的工作树执行，下方 `exp_pin` 指向本节开头固定的 `a30c965` 实现工作树，`root` 保留前面做的 `both` 两种变体八个输入组合的完整实测目录。保持和 `both` 同一张空闲卡，否则需先在本次所选卡重跑单算子。

~~~bash
cd "$tools"
p=research/bw1000_pv
python3 -B "$p/runner.py" --gpu "$gpu" --out "$root/triad" \
    --probe-source "$exp_pin" --verified "$root/both" --inputs "$cases" \
    --triad-variant 1125 triad
python3 -B "$p/triad.py" --inspect "$root/triad/triad.json" \
    --op-record "$root/both/op.json" --summary "$root/triad/summary.json"
~~~

汇总需要 Python 和 NumPy。脚本将时差记作对照用时减新配置用时，`1125_vs_1119` 为 1119 减 1125。分开复跑的主测 1119 和诊断 1125 仍各自使用独立的同卡 BF16 基线。
