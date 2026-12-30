# 从封存 S296 做 MoE 同卡对照

本目录用于研究。正式版本仍按 [S296 交接文档](../bw1000_pv/S296_HANDOFF.md) 运行。当前目录仅在独立研究分支工作。先检出完整提交，保持源树干净。所有命令在海光宿主机执行，凭据只留在发起 SSH 的本机，避免把本地配置挂进容器。

## 选卡和运行目录

复用交接中的官方镜像、模型和输入。根据进程、利用率和显存占用选择空闲 render 设备。比较期间固定一个实际 PCI 地址，不租用其它成员正在使用的设备。模型输入、设备快照、输出、缓存和完整日志留在私有临时目录。下列命令在同一 Bash 会话内按顺序执行。先设置 `GPU`、`RUN_ROOT`、`CASES`。目录名由运行时分配，不能指向源树或旧证据目录。

~~~bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
: "${GPU:?idle render device}" "${RUN_ROOT:?private scratch}" "${CASES:?development panel}"
study=$(git rev-parse --show-toplevel)
cd "$study"
root=$(mktemp -d "$(realpath "$RUN_ROOT")/moe-XXXXXXXX")
cases=$(realpath "$CASES")
gpu=$GPU
p=research/bw1000_pv
m=research/moe_bw1000
src="$root/src/ref"
job="$root/jobs/ref"
mkdir -p "$root/src" "$root/jobs"
git worktree add --detach "$src" bb1be271d6321ded5dea8f1c070b77fc6a4bc05d
python3 -B "$m/test_host.py"
python3 -B "$p/checkout_receipt.py" "$src" bb1be271
python3 -B "$p/checkout_receipt.py" "$study" "$(git rev-parse HEAD)"
~~~

## 检查同场时钟与显存占用

在任务名（如 `fixed`）之前加上 `--telemetry`。宿主机每 500 ms 仅读选中 render 设备的 hwmon 和显存使用量，原始采样在结果目录同级。用 `python3 -B "$study/$m/device_stats.py" "$root/jobs/名字" "$root/名字-device.json"` 汇总。配对推理在实际生成调用前后额外记录宿主机时间戳，切换配置和评分不在区间内。频率/功耗为离散采样，显存最大采样值是峰值下界，不能等同于分配器峰值或用频率调整最终成绩。官方配置沿用原计时器，只记录整轮和忙时分布。

## 无修改的整模对照

从 `bb1be271` 的源树启动。跳过图内三项融合的 `fixed` 仅作前置检查，正式参考始终取 `bridge-fixed`。合格视为同时满足完整指令配置、真实 127 步、图捕获记录和派发校验。带 profiler 的另一次请求仅用于归因。

~~~bash
common=(--gpu "$gpu" --root "$job" --cases "$cases" --arm panel --page flip8
        --policy guard43 --gate pack4_kn --matched-controls --rank-gate 87
        --qkv-layout dpp16 --o-rows)
run296() { python3 -B "$src/$p/next_run.py" "${common[@]}" "$@"; }
run296 --steps prepare tail-probe fixed
run296 --epilogues hidden router tail --steps bridge-shadow bridge-fixed bridge-live
python3 -B "$p/panel_report.py" "$job" "$root/audit-ref" --tag s296 --include activity bridge live
python3 -B "$m/trace.py" "$job/bridge-fixed" "$root/time.json"
python3 -B "$m/baseline.py" "$job" "$root/locked.json"
~~~

## 采集与单变量试验

`launch.py` 仅将带哈希的 `ffn_*` 文件带入研究实验，加载的其余模型脚本和核心二进制固定为同卡 S296。每次输出目录必须是新目录。脚本归档源码摘要和实际加载的函数身份。抓取带有额外复制操作，不可用于计时。保留 `moe-input` 目录在设备端，仅把去除输入输出和原始文本的指标传回本地。

~~~bash
cli() {
  local key=$1
  shift
  python3 -B "$study/$m/launch.py" --ref-src "$src" --root "$job" --gpu "$gpu" \
     --cases "$cases" --out "$root/jobs/$key" "$@"
}
cli m00 --trace-decode capture
cap="$root/jobs/m00/moe-input"
lab() {
  local key=$1 rounds=$2
  shift 2
  cli "$key" --inputs "$cap" --rounds "$rounds" lab "$@"
}
lab m01 15 --parts --burst 3
lab m02 9 --pmc
lab m03 11 --vendor --burst 2  # image default only, slower unshuffled control
cli m04 --inputs "$cap" --arms s296 strip2048 strip1024 strip512 strip256 --rounds 15 lab --burst 3
cli m05 --inputs "$cap" --arms s296 bucket bucket_maps --rounds 19 lab --parts --burst 4
lab m06 9 --coop --burst 2
lab m07 9 --square 1 2 3 4 5 7 8 --burst 2
lab m08 31 --roof --burst 6
lab m09 41 --decode --burst 4
lab m10 19 --compiler occupy latency latency_ds --burst 4
lab m11 19 --compiler legacy interleave transpose both --burst 4
lab m12 41 --decode --tails --burst 4
lab m13 19 --boundary --burst 4
lab m14 41 --decode --rank-schedule --burst 4
lab m15 15 --stagger --burst 3
lab m16 15 --locality --burst 4
lab m17 33 --decode --locality --burst 4
lab m18 15 --residency --burst 3
cli m19 --inputs "$cap" --arms s296 bucket_maps --rounds 19 lab --parts --boundary --burst 4
lab m20 15 --packets --burst 3
cli m21 --inputs "$cap" --arms s296 bucket_maps --rounds 13 lab --vendor-solution 13001+23001 --burst 3
cli m21b --inputs "$cap" --arms s296 bucket_maps --rounds 13 lab --vendor-solution 13000+23001 --burst 3
lab m22 15 --rounding --burst 3
lab m23 15 --epilogue --burst 3
lab m25 15 --sink --burst 3
lab m26 19 --repair --burst 3
python3 -B "$m/opportunity.py" "$root/time.json" "$root/budget.json" \
   --lab "$root/jobs/m01/ffn-lab.json" --roof "$root/jobs/m08/ffn-roof.json"
python3 -B "$m/flow.py" "$root/jobs/m01/ffn-lab.json" "$root/model.json" \
   --profile "$root/jobs/m02/ffn-pmc.json" --trace "$root/time.json"
~~~

1. M01 比较四个层块全量整数码、行步长、Down BF16 与合并输出，并核对同一份生产 HSACO。M02 每组计数器独立采集，不比较带计数器的耗时。
2. M03 独立 FP16 比较起于相同逻辑输入。两侧投影均使用就绪的路由元数据。完整专家链从隐状态加 TopK 计时。完整 MoE 还包含 Router 和 TopK。实际生产会复用 RMSNorm 产生的激活码，所以完整边界的 FP16 适配开销单列。
3. 研究路线和负例见[台账](EXPERIMENTS.md)。`--roof` 仅作硬件参考，`--coop`、`--square`、`--compiler` 和 `--decode` 的探索数据不会被接受为整模晋级证据。

## 整模

候选需满足 `ffn-lab.json` 的全量精度与图输出检查。命名固定在同一提交上，对照原有 S296。每次通过独立 RPC 在计时外选择实现，按 AB、BA 交替。不要用固定轨迹输出一致声称下游准确率相同。

~~~bash
cli trial --arms s296 bucket_maps --op-proof "$root/jobs/m05" --rounds 16 fixed
cli boundary --arms s296 s296+cross --op-proof "$root/jobs/m13" --rounds 16 fixed
cli m19ab --arms s296 bucket_maps+cross --op-proof "$root/jobs/m19" --rounds 16 --profile-pair fixed
python3 -B "$m/tally.py" "$root/jobs/trial" "$root/trial.json"
cli first --arms s296 bucket_maps --op-proof "$root/jobs/m05" --limit 12 natural
python3 -B "$m/tally.py" "$root/jobs/first" "$root/first.json"
~~~

锁定有稳定收益的实现后，在原 384 题上对 `bf16`、`native` 和同引擎一对 `natural` 去掉 `--limit`。独立题对三次运行同时传入同一 `--panel`，仅允许 `unseen.SEAL3` 和 `unseen.SEAL4`。用 `python3 -B "$m/tally.py" "$paired" "$dest" --panel "$float" "$native"` 对齐四组逐题请求、重放次数、层块派发和二进制，再按任务和分片分层做两万次配对重采样。正式评估使用时间均值之比，单独报告各阶段，不以 TTFT 与 Decode 的和代替墙钟。

## 本轮实测环境

镜像内置环境与自研路径实际导入的编译器需分开记录。自研回放按交接脚本把只读编译器目录挂到 `/frozen/compiler`，排在镜像包之前。宿主机核对该目录的发行包元数据，图执行日志也显示从该路径导入。模型、驱动和推理脚本仍按冻结交接的入口固定。

|组件|版本|
|---|---|
|AITER|0.1.3+das.opt1.dtk2604.torch2100.2607161942.gd3426c|
|PyTorch|2.10.0+das.opt1.dtk2604.2607161508.gd52b39|
|镜像内置 Triton|3.6.0+dtk2604.torch2100.2607161441.ga3bf80|
|自研路径 FlagTree|0.6.0+hcu3.6|
|自研路径 Triton|3.6.0+gitc73250c4.staging|
|vLLM|0.18.1+das.dtk2604.torch2100.2606041655.ge5a62f|
|vLLM-HCU|0.18.1+das.dtk2604.torch2100.2608181559.g3f7aa5|
|DTK clang|17.0.0，ff5bf917|

模型入口在已有的 `decode_bridge.PageAudit` 扩展上增加具名的 `research_experts` 方法。直接传 Python 函数会在引擎序列化阶段被拒绝，保持镜像的默认序列化限制。图内采样和普通计时的 worker 有区别，普通计时不装环形采集器。

## 附加计数和双臂时间线

在 `fixed` 前加 `--profile-pair` 会在所有计时完成后分别重放两次独立的请求，生成 `ffn-0.trace.json`、`ffn-1.trace.json` 和 `paired-profiles.json`。每臂一次，分析只使用设备事件和核派发序列，不再给模块绑定另一层 wrapper。带时间线的请求不得进入速度统计。正常计时必须在原交接校验通过并生成 `ffn-receipt.json` 后才可接受。M24 仅在镜像内用 CPU 读权重和 ID，运行 `python3 -B weight_traffic.py /cases results.json`，将私有采集目录只读挂载到 `/cases`，不导出原始数据。

对已经完成的附加双臂时间线，使用以下命令核对帧、192 处 Prefill 和两侧全部 127 次图调用。

~~~bash
python3 -B "$m/tally.py" "$root/jobs/m19ab" "$root/m19ab.json"
python3 -B "$m/paired_trace.py" "$root/jobs/m19ab" "$root/m19ab-timing.json"
python3 -B "$m/screening.py" "$root/m19ab.json"
~~~

`screening.py` 汇总同一引擎内、偶数轮交替配对的均值，按连续的 AB、BA 重采样。固定轨迹只能验证执行和性能。384 题改用按任务分层的成对抽样。

## M27 原合同的端到端接入

先在独立的四个路由层块上运行 `lab m26 19 --repair --burst 3`。只有在目标编译器上覆盖所有 65,280 个有限 BF16 值、没有任何倒数位差的模式，才可进入实机候选。 `rn23` 和 `pr27` 保留完整除法，`seed26` / `p27` 在牛顿修正前还原种子，`max26` / `px27` 用 maxNum 处理溢出至无穷大的分母。后一个名称同时在路由中生成压缩描述符。 `dn23` 仅改 Down。以下以保留原除法为例。

~~~bash
cli direct --inputs "$cap" --arms s296 bucket_maps dn23 rn23 pr27 --rounds 17 lab --parts --boundary --burst 3
cli directpmc --inputs "$cap" --arms s296 rn23 pr27 --rounds 9 lab --pmc
cli directab --arms s296 pr27+cross --op-proof "$root/jobs/direct" --rounds 16 --profile-pair --verify-projection fixed
python3 -B "$m/tally.py" "$root/jobs/directab" "$root/directab.json"
python3 -B "$m/paired_trace.py" "$root/jobs/directab" "$root/directab-timing.json"
~~~

`--verify-projection` 仅在计时前插入一次独立的真实请求。在 48 层的 4 个分块上，对比路由与逆序、映射、全部 BF16 乘积和全部 BF16 Down 输出的原始比特。每次切换候选时原始 S296 的 Gate 句柄与摘要单独保留，计时后立即恢复。模型报告同时保留 `expert_proof` 和 `ffn_proof`。后者指向同一块卡实际编译的四组单算子证明。固定检查不能代替逐层真实请求验证或下游题组。

## 复现 M27 与独立消融

M27 精确版本为 `734962bcd3f4`。先按上文设置独立目录、冻结源码、候选源码和同一物理卡。以下各行都在专用工作目录执行，`$cap` 为重新采集的 S296 真实输入。复跑要给每个实验分配一个未用过的名称。旧日志不可覆盖。

~~~bash
cli m27 --inputs "$cap" --arms s296 bucket_maps dn23 max26 px27 --rounds 17 lab --parts --boundary --burst 3
cli m27pmc --inputs "$cap" --arms s296 max26 px27 --rounds 9 lab --pmc
cli m27ab --arms s296 px27+cross --op-proof "$root/jobs/m27" --rounds 16 --verify-projection --profile-pair fixed
python3 -B "$study/$m/tally.py" "$root/jobs/m27ab" "$root/m27ab.json"
python3 -B "$study/$m/paired_trace.py" "$root/jobs/m27ab" "$root/m27ab-timing.json"
cli m27small --arms s296 px27+cross --op-proof "$root/jobs/m27" --limit 16 natural
~~~

`flow.py --candidates` 自 `7b9f1720b574` 提供，只读处理上述记录。M29、M30 的对照入口可从 `b1c09c020761` 使用。切换研究提交后须重建单算子证据才能继续整模试验。

~~~bash
python3 -B "$study/$m/flow.py" "$root/jobs/m27/ffn-lab.json" "$root/m27-pmc.json" --profile "$root/jobs/m27pmc/ffn-pmc.json" --candidates
cli m29 --inputs "$cap" --arms s296 px27 --rounds 17 lab --compiler latency untuned latency_ds pack once --burst 3
cli m30 --inputs "$cap" --arms s296 px27 p27 --rounds 13 lab --side p27 side_1 side_2 side_3 side_4 side_5 side_6 side_7 side_8 --burst 3
~~~

## 尾块与等待的实验入口

以下仍用上文的独立 `cli` 启动函数和本卡 `cap`。使用短且全新的运行名，避免覆盖旧证据。各组依次运行。四组快照只用于开发。

```bash
cli rows --inputs "$cap" --arms s296 px27 --rounds 21 lab --partial --burst 3
cli delay --inputs "$cap" --arms s296 px27 --rounds 17 lab --compiler latency untuned latency_ds pack once --burst 3
cli ablate --inputs "$cap" --arms s296 px27 --rounds 27 lab --force-full --burst 3
cli pipeline --inputs "$cap" --arms s296 px27 --rounds 17 lab --pipeline all --burst 3
cli scales --inputs "$cap" --arms s296 px27 d41 gd41 seed45 seed45p x45 w45 all45 --rounds 15 lab --parts --boundary --burst 3
cli stages --inputs "$cap" --arms s296 d41 --rounds 17 lab --slices --burst 3
```

单个 kernel 的寄存器、共享内存申请、spill 和机器码摘要在各输出的 `isa` 表。用以下命令匹配已运行的 HSACO，提取汇编静态循环顺序。保留原始二进制在服务器。

```bash
python3 -B "$study/$m/loops.py" "$root/jobs/rows" "$root/rows-loops.json"
```

`M` 为 INT8 MMAC，`R/W` 为 LDS 读写，`V` 为全局载入，`B` 为屏障，`lN/vN` 表示相应等待计数器阈值。完整展开的对象可以没有回边，循环条目为空时不代表零计算。只凭静态计数不能断言时延。

## M47 的逐位检查、图重放及厂商对照

重放本轮数据时使用 `fc784c3b3ba8` 的独立源码，并沿用上面的 S296 干净源、个人输出目录和四组真实输入。下面每组 `cli` 都会在个人容器内编译或加载本轮开关，保持固定的 8K 分块和 127 次重放。

```bash
cli op45 --inputs "$cap" --arms s296 px27 d41 gd41 seed45 seed45p x45 w45 all45 --rounds 15 lab --parts --boundary --burst 3
cli model47 --telemetry --arms s296 seed45p+cross --op-proof "$root/jobs/op45" --rounds 16 --verify-projection --profile-pair fixed
python3 -B "$study/$m/tally.py" "$root/jobs/model47" "$root/m47.json"
python3 -B "$study/$m/paired_trace.py" "$root/jobs/model47" "$root/m47-timing.json"
python3 -B "$study/$m/device_stats.py" "$root/jobs/model47" "$root/m47-dev.json"
cli pmc47 --inputs "$cap" --arms s296 px27 seed45p --rounds 5 lab --pmc
cli op38 --telemetry --inputs "$cap" --arms s296 px27 seed45p --rounds 17 lab --vendor-solution 13001+23001 --parts --boundary --burst 3
```

环节计数由 `flow.candidates` 合并 `op45/ffn-lab.json` 和 `pmc47/ffn-pmc.json`。传入解析后的字典即可，函数会先核对编译对象和输入。单算子 proof 与整模应从同一版源码复跑，新提交不要继续复用旧 proof。

## M54、M57 和 M62

M57 固定轨迹采用 `715f70f260cb`。独立输出目录中运行，确保计时没有包含单独的设备时间线。M54 的 vendor 实验不作为新整模的 proof。

```bash
cli op54 --inputs "$cap" --arms s296 seed45p joint49 --rounds 15 lab --vendor-solution 13001+23001 --materialized --burst 3
cli op55 --inputs "$cap" --arms s296 seed45p joint49 --rounds 19 lab --parts --boundary --burst 3
cli model57 --telemetry --arms s296 joint49+cross --op-proof "$root/jobs/op55" --rounds 16 --verify-projection --profile-pair fixed
cli dev57 --telemetry --arms s296 joint49+cross --op-proof "$root/jobs/op55" --limit 16 natural
cli pmc57 --inputs "$cap" --arms s296 joint49 --rounds 5 lab --pmc
```

M62 开始可对开发题开启 `--audit-dev`，在不计时的额外调用中拓展至三个任务。先按上面的入口在同一代码版本建立自己的 op proof。采集只保留各类块的填充行数和头部专家负载统计，不记录输入、回答、模型张量或逐 token 路由。

## M61 到 M59b  双图验证

操作员在未占用的 BW1000 上复跑。使用研究快照 `463273360ba1`，从上面的 `cli` 和同卡 S296 干净源开始，先按下列顺序处理。每次建立专用作业目录。不能在残留旧动态库的目录上重试。下列采集需同时包含 Prefill 与 Decode。

~~~bash
cli routes --trace-decode capture
cap="$root/jobs/routes/moe-input"
cli op61 --inputs "$cap" --arms s296 joint49 tier61 --rounds 11 lab --parts --boundary --burst 3
cli op59 --inputs "$cap" --rounds 47 lab --decode --decode-chain --burst 4
cli control --telemetry --decode-pair duplicate --arms s296 --rounds 6 fixed
python3 -B "$study/$m/tally.py" "$root/jobs/control" "$root/control.json"
cli prefill --telemetry --arms s296 tier61+cross --op-proof "$root/jobs/op61" --rounds 16 --verify-projection --profile-pair fixed
~~~

只看 Prefill 时，使用最后一行。两张图比较 Decode 三项替换时，另开目录，确保 `ffn-dec-pair.json` 的 12 个检查均为零，并由入口验证两份单算子的源码、输入、设备和动态库。

~~~bash
bound=(--telemetry --arms s296 tier61+cross --op-proof "$root/jobs/op61" --decode-pair rgt --decode-proof "$root/jobs/op59")
cli joint "${bound[@]}" --rounds 16 --verify-projection --profile-pair fixed
python3 -B "$study/$m/tally.py" "$root/jobs/joint" "$root/joint.json"
python3 -B "$study/$m/paired_trace.py" "$root/jobs/joint" "$root/joint-time.json"
cli small "${bound[@]}" --limit 16 --audit-dev natural
python3 -B "$study/$m/tally.py" "$root/jobs/small" "$root/small.json"
~~~

S296 的原始捕获信息属于第 0 张图。双图实验须同时检查每条记录的 `ffn_graph.slot`、第二张图的 `overrides`、三项捕获计数及两条实际重放时间线中的核函数名。固定轨迹、自由生成和额外 profile 分开读取。探针版 M61 与 M61b 的 Gate 整文件摘要有别，两者可执行段 SHA-256 前缀均为 `890f016dae9ac522`。此信息用于解释结果，不能绕过复跑时的完整二进制检查。

## M90 仅候选的单图检查

先在同一台设备、同一研究提交上生成算子和 Decode 验证。用这些验证文件分别运行下面两条推理命令。双图模式用于同场交替比较，单图模式从进程启动只捕获一个带目标替换的 Decode 图，用于排查第二个内存池和捕获次序。两者都用同一候选，S296 的派发记录继续保留。看实际代码时以附加的 `decode_graph_override` 和 48 次捕获记录为准。单图文件只能检查部署，不单独计算相对 S296 的收益。

~~~bash
cli proof90 --inputs "$cap" --arms s296 joint49 tier61 --rounds 15 lab --parts --boundary --burst 3
cli dec90 --inputs "$cap" --rounds 43 lab --decode --decode-chain --burst 4
checks=(--telemetry --op-proof "$root/jobs/proof90" --decode-proof "$root/jobs/dec90")
cli alone90 "${checks[@]}" --arms tier61+cross --solo-decode rgt --rounds 12 --verify-projection fixed
cli paired90 "${checks[@]}" --arms s296 tier61+cross --decode-pair rgt --rounds 16 --profile-pair fixed
python3 -B "$study/$m/tally.py" "$root/jobs/alone90" "$root/alone90.json"
python3 -B "$study/$m/tally.py" "$root/jobs/paired90" "$root/paired90.json"
~~~

单图模式仅用于固定请求与少量开发题。验收维持两条图交替，每个输入同时运行 S296 与候选，不得用单图单独跑出的时延替换配对时延。

## M92 到 M103　分离图、权重和激活物理行距

所有实验用独立的新目录，保留同一张单卡。先运行带额外采集的版本，只有采集时允许插入诊断写出。该目录应放在访问受限的服务端存储，不导出权重、激活或原始题目。

~~~bash
cli post --trace-decode --trace-hidden --trace-post capture
post="$root/jobs/post/moe-input"
cli edge --inputs "$post" --rounds 47 lab --after-moe --burst 3
cli sectors --inputs "$post" --rounds 57 lab --decode --shared-dw --sectors --burst 4
cli orient --inputs "$post" --arms s296 tier61 --rounds 19 lab --orientation --burst 3
cli order --inputs "$post" --arms s296 tier61 --rounds 21 lab --siblings --burst 3
group=(--inputs "$post" --arms s296 tier61 pitch99 dual103 pad_dual103)
cli pairedop "${group[@]}" --rounds 21 lab --parts --boundary --burst 3
cli counters "${group[@]}" --rounds 5 lab --pmc
python3 -B "$study/$m/flow.py" "$root/jobs/pairedop/ffn-lab.json" "$root/q103.json" --profile "$root/jobs/counters/ffn-pmc.json" --candidates
~~~

`tier61` 是 2048 B 原物理行距的对照。仅改变行距为 2112 B 用 `pitch99`，仅改变矩阵累加器的配对方式用 `dual103`，同时改变两项用 `pad_dual103`。DTK 记录的是含行距的完整物理分配，计数前将有效区域外的字节清零，生产者和消费者均不访问这段填充。对比各二进制时以同一版本的应用测时，不采用计数器重放的时延。

~~~bash
cli decproof --inputs "$post" --rounds 43 lab --decode --decode-chain --burst 4
pf=(--telemetry --op-proof "$root/jobs/pairedop" --rounds 16)
rg=(--decode-proof "$root/jobs/decproof" --decode-pair rgt)
cli abc "${pf[@]}" "${rg[@]}" --arms s296 tier61+cross pitch99+cross --verify-projection fixed
cli duplicate "${pf[@]}" --arms s296 tier61+cross --pool-pairs 4 --profile-pair --decode-pair duplicate fixed
cli rgtslots "${pf[@]}" "${rg[@]}" --arms s296 tier61+cross --pool-pairs 4 --profile-pair fixed
~~~

三臂同时运行只用于固定轨迹，按 ABC/CBA 轮换，两个候选共享一张 Decode 图。多图池为诊断，每个逻辑版本捕获四次，交替先后次序。不能取其中最快的图作验收。

## M109 到 M113　完整 Down 与两种消费者

继续使用前面定义的 cli、root、cap。这里的 post 是一次带真实归一化原始输入和 Decode 环的采集目录。每组新代码都要用对应工作树重做 op、dec 和 co 的证明。相邻 RMSNorm 的跨层边界沿用原 188 次。下方以 d16 与 tail 64 说明参数对应，未预选最优参数。

```bash
post="$root/jobs/m69cap/moe-input"
common=(--inputs "$post" --arms s296 tier61 d16)
cli ops "${common[@]}" --rounds 21 lab --parts --boundary --burst 3 --vendor-solution 13001+23001 --materialized
cli dec --inputs "$post" --rounds 49 lab --decode --decode-chain --burst 4
cli co --inputs "$post" --rounds 61 lab --decode --shared-dw --compact-tail --burst 4
args=(--telemetry --op-proof "$root/jobs/ops" --decode-proof "$root/jobs/dec")
dec=(--packed-decode 64 --compact-proof "$root/jobs/co")
cli ab0 "${args[@]}" --arms s296 tier61+cross d16+cross --decode-pair rgt --rounds 16 --verify-projection fixed
cli ab1 "${args[@]}" "${dec[@]}" --arms s296 d16+cross --decode-pair rgt --rounds 16 --verify-projection --profile-pair fixed
cli solo "${args[@]}" "${dec[@]}" --arms d16+cross --solo-decode rgt --rounds 12 --verify-projection --release-row-control fixed
cli pmc "${common[@]}" --rounds 5 lab --pmc
cli decpmc --inputs "$post" --rounds 51 lab --decode --pmc --tail-pmc 64 --burst 4
python3 -B "$m/flow.py" "$root/jobs/ops/ffn-lab.json" op-flow.json --profile "$root/jobs/pmc/ffn-pmc.json" --candidates
python3 -B "$m/flow.py" "$root/jobs/decpmc/ffn-dec-pmc.json" decode-flow.json --profile "$root/jobs/pmc/ffn-pmc.json" --decode
```

若在个人机器没有相应采集，用 `cli m69cap --trace-decode --trace-post capture`。每个 job 名只能用一次。M110 的释放命令仅适用于单独候选图、已经实机逐位检查且所有 Prefill 均为 8192 的一次性进程。重启会从干净的原始检查点再加载。双臂严禁释放对照。物理宽度 16、32、128、2048 分别对应标签 d16、d32、d128、d2048，叠加行距 2112 时加前缀 p。Decode 的 60 至 79 模式每四个按相同顺序切换物理宽度。核对计划中的 packed_decode、运行回执中 overrides.tail.mode 和 packing，不能只看继承自 S296 的 wave_tail.mode。

## M118　权重常驻和峰值分开检验

仅在独立模型进程的固定轨迹复跑中，将 `--pack-per-layer` 和 `--release-row-control` 一起使用。需要指定唯一的 `--arms pd16+cross` 或其它通过对拍的面板候选、`--solo-decode rgt`、配套的 `--packed-decode`、三份算子证明、`--verify-projection` 和 `fixed`。同进程 S296 A/B 禁用此选项。该实验不修改任何磁盘权重。

第一次单 token 图捕获前，每次只在 GPU 上处理一层。先对 192 MiB 原权重做布局转换，反向重排后完整比较，再写回临时进程的原设备地址并与转换结果核对。48 层地址互不重叠，图录制前后相同。启动验证的原版 Down 通过逆变换按需读取。逐位对拍结束后禁止逆变换和任何未验证路径。按同时存活的临时张量应为 384 MiB 而非 9 GiB。专用分配器的保留量以及模型其它张量须另看设备采样，不能将 384 MiB 当成整机峰值。

先跑常规双图，再比较两次独立单图。第一种保留一套对照直到启动对拍结束。第二种逐层准备，在回执中检查 `packing.per_layer`、`pointers_unchanged`、`extra_allocated=0`、`largest_live_scratch=402653184` 及 `single_copy.allow_recover_in_timing=false`。两次均检查 192 个站点、每次 127 次图重放和固定轨迹的输出校验。独立单图只用于验证部署，不可替代交替测时。

### 建立同一提交内的收支表

先把 `tally.py` 的固定轨迹结果、`paired_trace.py` 的独立时间线、`summary.py` 的四站点统计及两份 `flow.py` 计数摘要放入同一个目录。下面以 M118 命名，只读取脱敏结果。对照和候选的版本、卡、主核及输入摘要不一致时，脚本会中止。

```bash
python3 -B "$m/milestone.py" "$m/evidence" m118 /tmp/m118-accounting.json
```

分母采用未插桩请求的均值。Prefill 覆盖本层 Post RMSNorm 至八路归并及下一层输入归一化。Decode 使用 Router 归一化、Gate 和尾部三个互不重叠的节点族。后接 QKV 单列，避免把投影全部归给 MoE。期间的空隙及未改节点另列。设备带宽为校准后的 HBM 计数除以未插桩重放时延，逻辑带宽为每个张量读写一次的模型。两种带宽和并发的发射计数不能相加。未参与量化的端点与恢复为 FP16 的端点单独比较。整段使用对应的生产物理权重布局，独立 Gate/Up 要物化 1536 列，内部实现与融合 Gate 不同。

## M124 最小重现

从 BW1000 运行镜像内分别使用冻结的编译器和镜像自带的编译器。仅 CPU 编译。当前目录为研究检出，`m=research/moe_bw1000`。第一个命令如有 M106 的实际 JIT 缓存，再传可选的 `--cache "$cache" --summary "$m/evidence/m106-op.json"`，对照原始 HSACO。清除的 PYTHONPATH 只作用于第二个子进程。

```bash
PYTHONPATH=/frozen/compiler python3 -B "$m/alignment_repro.py"
env -u PYTHONPATH python3 -B "$m/alignment_repro.py"
```

只有相同源码、相同编译选项和相同目标的对象才能作为单变量对照。跨版本比较报告实际使用的编译插件、线程布局、LDS 和静态 ISA。

## 从一份干净检出生成 MoE 对照

完成本手册最前面的选卡和 S296 完整复跑，保持同一 Bash 会话。从独立的 `bb1be271` 检出读取控制组，当前研究检出负责候选。下面以 `p_u1` 为例，前三个步骤不会启动下游评测。每个工作目录只跑一次同名任务。需要更换版本时使用新前缀或新目录并从头生成证明。

~~~bash
replay_moe() {
    python3 -B "$study/$m/moe_runs.py" --ref-src "$src" --reference "$job" \
        --gpu "$gpu" --cases "$cases" --workspace "$root" --prefix trial- \
        --candidate p_u1 --tail 64 "$@"
}
replay_moe proof --print-only
replay_moe capture
replay_moe proof
replay_moe counters
replay_moe fixed
replay_moe isolate
replay_moe screen
replay_moe single
~~~

`--print-only` 只展开命令。已有同卡、同 S296 输入时，可向函数补充 `--inputs "$post"` 并跳过 capture。fixed 使用 16 对固定轨迹并另外采集时间线。isolate 使用同一张行主序候选 Decode 图比较 pd16 与 p_u1 的 Prefill，只用于测新增量。screen 用 16 道开发题，先跑 BF16，再跑控制组和候选交替自然生成。single 用一个候选图，在单独进程里按层重排并释放行布局，另对相同开发题逐一核对。保留双权重的配对结果不能用于申报独立部署的显存。

### 正式题组与复核工具

复跑 M140 时，以上 `study` 取 [QUICKSTART](QUICKSTART.md) 中的 `1a2ac052273b`。分析程序和单份权重驱动来自该研究分支的后续提交。运行端需要提前取得这三份 Git 对象。下面的命令不改动原检出。

~~~bash
test "$(git -C "$study" rev-parse HEAD)" = 1a2ac052273b7897558ca06e9ef1e9d99ebf0506
tools="$root/src/analysis"
driver="$root/src/replica"
git -C "$study" worktree add --detach "$tools" 1ba0b59617913f1cb441f83b17cd3a9e35d0044f
git -C "$study" worktree add --detach "$driver" c8095e92db8941ae9048e945ba6ef8ec7dbfb39d
~~~

优先使用已验封的 `PANEL3`。如需从头重建，下面的可选命令在原有 tokenizer 环境中执行。用 [S296 的旧题包](../bw1000_pv/S296_HANDOFF.md) 做排除检查，`SOURCE` 是含固定版题库和生成脚本的目录，`TOKENIZER` 指向本地模型目录。第 3 组仅用于复现已锁定版本。不得再次用于新版本的独立验收。SQuAD 复用原文，问题不同。

~~~bash
mkdir -m 700 "$root/panels"
python3 -B "$study/$m/panels.py" --source "$SOURCE" --cases "$cases" --tokenizer "$TOKENIZER" \
    --old1 "$FIRST" --old2 "$PANEL" --out "$root/panels" --series 3
PANEL3="$root/panels/panel3"
~~~

选定版本以后执行 `replay_moe lock`，保存源树、算子、图模式和预检摘要。只有确认要正式评测的模型才执行 `replay_moe primary` 和 `replay_moe independent --panel "$PANEL3"`。两次分别运行 BF16、原生 W8A8 以及同进程成对的 S296 和候选。顺序在两组之间反转。独立题组只能用于已选模型的验证。保留各组的 aggregate.json，原始逐题结果留在私有工作目录。

补充分析使用 `python3 -B "$tools/$m/robustness.py" "$root/trial-x-aggregate" "$root/robustness-x.json"`，开发组替换 x 为 d。主报告按任务和分片配对重采样，补充分析按 16 个连续请求整块配对重采样 20000 次。它能检查局部时间漂移，无法消除不同引擎分时运行的环境差异。同时区分质量点估计的工程容差和置信区间下端能否排除超过容差的退化。保留 S296 全序列一致性单独判据。

### 独立采集与单份权重复跑

在一份新的干净检出重复采集路由，另行编译并比较。首轮按默认命令生成输入时如下。首轮指定过 `--inputs` 时，`initial` 填那一份目录。重新采集时不要复用首轮张量。重建检查按档案逐项比较张量存储和元数据，核对两套产物与真实派发。

~~~bash
initial="$root/jobs/trial-capture/moe-input"
restore="$root/src/restore"
git -C "$study" worktree add --detach "$restore" "$(git -C "$study" rev-parse HEAD)"
clone_run() {
    python3 -B "$restore/$m/moe_runs.py" --ref-src "$src" --reference "$job" \
        --gpu "$gpu" --cases "$cases" --workspace "$root" --prefix clean- \
        --candidate p_u1 --tail 64 "$@"
}
clone_run capture
clone_run proof
python3 -B "$tools/$m/rebuild_check.py" "$root/jobs/trial-" "$root/jobs/clean-" \
    "$initial" "$root/jobs/clean-capture/moe-input" "$root/rebuild.json"
~~~

通过后用独立进程重跑原题 384 条。驱动校验已注册的计算源码、二进制与原题结果。只保留单份投影权重，逐层打包后释放行主序副本。计时外按每类任务第一次出现的位置抽取三份原题做 192 处对照，计时内保持正式题库的顺序和题数。该复跑不增加独立题量。

~~~bash
python3 -B "$driver/$m/launch.py" --ref-src "$src" --root "$job" --gpu "$gpu" \
    --cases "$cases" --out "$root/jobs/deploy" --telemetry --arms p_u1+cross \
    --solo-decode rgt --pack-per-layer --release-row-control --packed-decode 64 --audit-dev \
    --op-proof "$root/jobs/clean-op" --decode-proof "$root/jobs/clean-dec" \
    --compact-proof "$root/jobs/clean-co" --primary-replica "$root/jobs/trial-dpair" \
    "$root/trial-selection.json" "$restore" natural
python3 -B "$driver/$m/devpanel.py" "$root/jobs/trial-dpair" "$root/deploy.json" \
    --single-copy "$root/jobs/deploy" --registration "$root/trial-selection.json"
~~~

## 脱敏后的复核

在服务器上先按上一节从 `requests.json` 重建完整汇总和分块敏感性。逐题轨迹、请求标识和模型回复留在原私有目录。以下命令只读汇总结果，复核方案摘要、两套题组、模型提交、逐题和整块统计能否相互对上。通过时输出 Markdown 表，任何目标是否达成仍以表内数据为准。

~~~bash
python3 -B "$tools/$m/evidence_review.py" primary "$root/trial-selection.json" \
    "$root/trial-d-aggregate/aggregate.json" "$root/robustness-d.json"
python3 -B "$tools/$m/evidence_review.py" independent "$root/trial-selection.json" \
    "$root/trial-x-aggregate/aggregate.json" "$root/robustness-x.json"
~~~

每个题组都单列 384 题。按相同输入求对照平均时间除以候选平均时间。主区间按任务和分片配对抽样 20000 次。连续 16 题为一块的配对抽样作为敏感性检查。原始 BF16 和原生 W8A8 需要分别启动，区间不包含这些引擎之间系统性偏移的全部不确定性。与 S296 的直接对照采用单引擎双图交替。

## 末端量化的负载预算

在当前研究工具目录用 `python3 -B "$m/load_budget.py" "$root/jobs/trial-capture" "$root/jobs/trial-ab" "$root/padding.json"`。支持常规 S296 配对 pd16+cross 或 p_u1+cross。只允许两次都使用固定请求，先核对同卡、同形状、封存派发配置、时间线中的每个层块和 127 次重放。脚本只读取有版本检查的路由计数张量，汇总后不输出单层路由。独立侧另有 `--bracket p_u1` 校验 LDS 占用扰动和 `--fanout-cost` 做相同稠密乘加下的权重地址对照。后两者都是诊断，不得作为整模成绩。

## 从汇总重画固定轨迹的对照图

在有 ReportLab 和含中文字形的 TrueType 字体的本机执行。参数 `REGULAR_TTF`、`BOLD_TTF` 是用户传入的常规与粗体字体文件路径。无需连接设备或读取原题。

~~~bash
python3 -B "$m/profile_figure.py" "$m/evidence" m140 "$root/BW1000-M140-profile.pdf" \
    --font "$REGULAR_TTF" --bold "$BOLD_TTF"
~~~

生成器按提交号和实测请求记录核对时延，重算同卡配对区间、时间线和厂商单算子比。上方为交替轨迹均值，下方为计时外的另一轮时间线和四组真实投影回放。自然题数据单独核对。

## 核对 HIP 动态库内的实际机器码

在原 DTK 镜像里运行 [hip_decode_isa.py](hip_decode_isa.py)。脚本先将报告与目录内的库文件逐一比对，再从 .hip_fatbin 取出 gfx936 镜像。每个目标函数的反汇编必须覆盖符号的全部字节，逐个指令字需与设备 ELF 的正文吻合。顺序号表示静态指令位置，不能用作周期计数。命令在包含新工具的研究检出中准备，`IMAGE` 为原有本地官方镜像，`SOURCE_DIR` 为该检出绝对路径。

~~~bash
docker run --rm --pull never --network none --cap-drop ALL --read-only \
    --tmpfs /tmp:rw,size=512m --mount "type=bind,source=$root/jobs/trial-co,target=/proof,readonly" \
    --mount "type=bind,source=$SOURCE_DIR/$m,target=/study,readonly" \
    --entrypoint python3 "$IMAGE" -B /study/hip_decode_isa.py /proof compact > "$root/compact-isa.json"
~~~

可换成 M171 或 M172 的任务目录，并分别用 `schedule` 与 `handoff`。两个诊断命令都使用 `--lab-compact-control` 指向独立复跑通过的 `trial-co`。如需证明模型加载身份，还应将 `library` 与实际模型的 `ffn-plan.json` 和推理前检查的加载结果对齐。

## 复核两套自然请求的置信区间

在当前研究检出执行。生成器读取已脱敏汇总，先核对锁定版本、两组题目摘要、得分、时延和每 16 题的分块，再画图。直接采用各引擎原始请求均值。在单份部署复跑完成后加 `--replica` 可将对应的时延和一致性写入同一页。

~~~bash
python3 -B "$m/panel_figure.py" "$m/evidence" "$root/BW1000-M140-panels.pdf" \
    --font "$REGULAR_TTF" --bold "$BOLD_TTF"
~~~

## M183 同口径复核

按 [开发入口](QUICKSTART.md#m183-开发复跑)选定 `707a3b8d58ee`。完整的 `replay_product` 流程结束后，如要复现逐层审计，请额外执行下列命令。审计进程带有观测写出，时延不得用于性能对照。先在独立进程中用同一题目和不含插桩的同一对模型运行过 `screen`。

~~~bash
python3 -B "$study/$m/launch.py" --ref-src "$src" --root "$job" --gpu "$gpu" \
    --cases "$cases" --out "$root/jobs/inspect" --telemetry \
    --arms s296 p_top8+cross --decode-pair rgt --packed-decode 164 \
    --op-proof "$root/jobs/next-op" --decode-proof "$root/jobs/next-dec" \
    --compact-proof "$root/jobs/next-co" --audit-dev --limit 16 --value-audit --code-census natural
python3 -B "$study/$m/witness_check.py" "$root/jobs/inspect" "$root/jobs/next-nat" "$root/witness.json"
python3 -B "$study/$m/census_review.py" "$root/jobs/inspect" "$root/census.json"
~~~

M183 的独立题组为第四组。若没有原题包，在已有第三组的同一私有目录运行上文的 `panels.py`，把 `--series 3` 改成 `--series 4`。从头准备时用 `--series 3 4`。第四组的 `panel.json` 摘要由 [SEAL4](../bw1000_pv/unseen.py) 校验。严禁将这套题作为其他方法选优后再宣称首次留出。

~~~bash
replay_product lock
replay_product primary
replay_product independent --panel "$root/panels/panel4"
~~~

正式主结果包括同进程双臂的两次对照。另建干净检出时，`--candidate p_top8 --tail 164`、入口版本、观察的投影与两种 Decode 动态库必须一致。单图复跑只复用原题，不能替换双臂结果。

使用含有已脱敏证据的研究目录制作图。固定图按本轮同场单算子、整模对照和分段采样校对。自然生成图等两组汇总都已完成才可生成。图中区间根据数据自动决定范围。没有单份权重复跑证据时省去 `--replica`。

~~~bash
python3 -B "$m/profile_figure.py" "$m/evidence" m183r "$root/BW1000-M183-profile.pdf" \
    --font "$REGULAR_TTF" --bold "$BOLD_TTF"
python3 -B "$m/panel_figure.py" "$m/evidence" "$root/BW1000-M183-panels.pdf" \
    --font "$REGULAR_TTF" --bold "$BOLD_TTF" --prefix m183r --replica
~~~

### M183 干净检出复跑

前提是使用上述 `next-` 前缀完成 M183 的 `capture`、`proof`、`lock` 和 `primary`，保留这次的任务目录、`$src`、`$job`、`$gpu` 和 `$cases`。如果首轮显式传入过 `--inputs`，请将下方 `initial` 改成那份已验证的路由采集目录。以下两条推理臂需使用同一张卡。整次完成后可以换卡重新开始。用于复跑的提交已经包含单份权重修复，不需要再叠加驱动补丁。

~~~bash
(
    set -euo pipefail
    pin=707a3b8d58ee7b8eccfae081f4ad2b1665376da1
    test "$(git -C "$study" rev-parse HEAD)" = "$pin"
    restore="$root/src/replica-m183"
    initial="$root/jobs/next-capture/moe-input"
    git -C "$study" worktree add --detach "$restore" "$pin"
    clone_product() {
        python3 -B "$restore/$m/moe_runs.py" --workspace "$root" --gpu "$gpu" \
            --cases "$cases" --ref-src "$src" --reference "$job" --prefix replica- \
            --candidate p_top8 --tail 164 "$@"
    }
    clone_product capture
    clone_product proof
    python3 -B "$restore/$m/rebuild_check.py" "$root/jobs/next-" "$root/jobs/replica-" \
        "$initial" "$root/jobs/replica-capture/moe-input" "$root/replica-rebuild.json" \
        --name p_top8 --mode 164
    python3 -B "$restore/$m/launch.py" --ref-src "$src" --root "$job" --gpu "$gpu" \
        --cases "$cases" --out "$root/jobs/replica-deploy" --telemetry --arms p_top8+cross \
        --solo-decode rgt --pack-per-layer --release-row-control --packed-decode 164 --audit-dev \
        --op-proof "$root/jobs/replica-op" --decode-proof "$root/jobs/replica-dec" \
        --compact-proof "$root/jobs/replica-co" --primary-replica "$root/jobs/next-dpair" \
        "$root/next-selection.json" "$restore" natural
    python3 -B "$restore/$m/devpanel.py" "$root/jobs/next-dpair" "$root/replica-deploy.json" \
        --single-copy "$root/jobs/replica-deploy" --registration "$root/next-selection.json"
)
~~~

预期 `replica-rebuild.json` 中 `verified` 为真，六个归档的张量和序列化元数据一致。检查 `replica-deploy.json` 的 `checked.standalone`。要求 384 道自然生成逐一和 S296 相符，`graph_replays=127`，`single_copy.copies=1`，`packing.extra_allocated=0`。这里检查的是复现和单份配置的绝对时延。加速比沿用同一题组的配对实验。
