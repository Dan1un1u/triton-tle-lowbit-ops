# K、V 标定与分层 PV 的四路同场对照

[只换 K 的检查](KEY.md)和[未计分开发集](MIXED.md)提示，静态标定可能影响答题表现。固定的 K、V 开发集表均从同一份独立长文激活生成。这里锁定这两张表、固定的三页与六页分层名单和主核，在同一进程交替比较四种组合。算法选择不依赖当前请求的内容、先前分数或当前输出。

| 路径 | K、V 尺度 | 16K 至 32K 的 PV |
|---|---|---|
| `stock_c8` | 原进程校准 | 冻结 C8，浮点 PV |
| `stock_pv` | 原进程校准 | 分层 INT8 PV |
| `dev_c8` | 未评分长文校准 | 与冻结版相同的浮点 PV 算法 |
| `dev_pv` | 未评分长文校准 | 分层 INT8 PV |

- 评价 PV 单独带来的收益，看同一标定下的两条路径。分别比较 `stock_c8` 与 `stock_pv`，以及 `dev_c8` 与 `dev_pv`。
- 评价换表本身，分别固定浮点 PV 或分层 PV。评价整体替换，比较 `stock_c8` 与 `dev_pv`。依次汇报各阶段时延、实际答题量和同题转变。
- 与原生 W8A8、原始 BF16 的答题比较沿用[同一批输入、不同进程的对照](NATIVE.md)。全部阶段沿用 W8A8 权重。更换量化表会改变写入的 KV 码、Q 的动态量化以及后续的激活，也同时作用于 Decode。Decode 的计算算法和图配置不变。
- 本实验在看到部分短答和长文的原有结果后提出。复用样本是为了匹配对照，不能当作新盲测。开发长文不在计分集合中。四路一律保留失败的样本和超过门槛的输出，禁止按结果更换层名单。不把之前跑过的同一条输入作为新的独立样本。

## 如何控制计时与精度

按[原口径](RUNBOOK.md)运行 Qwen3-30B-A3B-Instruct-2507，单板双 die、TP=2，32K 输入、128 输出、Attention 内部每段 8K 新查询，采用 `arg_cache`、`pipe8`、`FULL_DECODE_ONLY`。每个 rank 仍对 16K、24K、32K 各处理 48 层并重放 127 次 Decode 图。分层内核的派发按每层核对，冻结 C8 不能命中分层版。时延从请求入口计到输出，诊断切表和额外校验位于计时外。

校准文件固定为 [K 的生成规则](prepare_k_scale.py)和 [V 的生成规则](prepare_v_scale.py)对应的两个摘要。在每次请求前，两个 rank 均同步、复制目标表、核对 48 层实际使用的数值及原张量指针。这个过程只用于同引擎切换。若固定使用独立开发集表，只需启动时一次加载。正式交接分支的默认标定仍保留。

- 固定轨迹每种组合预热两次，正式计时 16 次。每四轮里每条路径都出现在四个顺序位置，并各紧跟其余每条路径一次。四条路径都进行 SwiGLU 和 Decode 图检查。
- 自由生成逐题轮换顺序，完整运行 387 道长文、512 道 SQuAD 和 512 道 HotpotQA。按[原长文](MIXED.md)和[短答](SHORT_QA.md)的规则计分，保留无法解析的生成。长文按正确数、无选项比例汇报，短答按严格匹配数、词级 F1 汇报。每项比较进行 5,000 次配对重抽样，SQuAD 按原文成组，另两类以题为单位。95% 区间仅描述该规模下的波动，没有设定可接受的下游下降幅度。
- 额外两遍逐层核对仅针对新校准表。一遍把浮点 PV 的输出送到下一层，一遍把分层 PV 的输出送到下一层。两遍都在同一个激活上计算两份输出，按上下文、层、rank 分别检查每份 `[8192,16,128]` 张量的相对 L2。一次 32K 请求的每种传播方式各有 288 份。异常块判定不同的情况须额外保留合并掩码的验证记录。两遍都不参与答题与性能汇总。

## 同一会话复跑

在 [K 尺度表](KEY.md)、[V 尺度表](CONTROLS.md)、[分层 PV](MIXED.md)、[长文和短答](SHORT_QA.md)的会话内使用以下命令。主目录下运行长文。短答使用相同代码的专用评分副本，执行前需保证 `stage_short_qa.py` 已包含新增脚本。每个工作目录都以新的名字创建。

```bash
ac=( "$out/key_trial/dev_k.json" "$out/value_trial/dev_scale.json" primary
     "$three" "$six" --mid "$middle" --board "$board" --no-expand )
run_case cal_t calibrated_panel.py "${ac[@]}" --rounds 16
python3 -B calibrated_audit.py --folder "$out/calibrated" --mode time \
    --fixed "$(field PAIRED cal_t)/c8-result.json"
for mode in long short; do
    if [[ "$mode" == long ]]; then
        base=$PWD
        dataset=$out/lb32
    else
        base=$run_short
        dataset=$data_short
    fi
    for file in "$dataset"/block*.json; do
        k=$(basename "$file" .json)
        i=$((10#${k#block}))
        name="cal_${mode}_$k"
        args=()
        if [[ "$mode" == long ]]; then
            ref="$bf16/bf16.json"
        else
            ref="${bfs[$i]}"
            args+=(--manifest "$data_short/manifest.json")
        fi
        run_case "$name" "$base/calibrated_panel.py" "${ac[@]}" --rounds 0 --natural --longbench "$file"
        python3 -B calibrated_audit.py --folder "$out/calibrated" --mode "$mode" --block "$i" \
            --candidate "$(field PAIRED "$name")/c8-result.json" --bf16 "$ref" "${args[@]}"
    done
done
```

按批次生成证据时，原始 BF16 同批输入与实际运行逐题核对。汇总另需将同一批原生四路对照与短答证据放置在 [NATIVE](NATIVE.md) 和 [SHORT_QA](SHORT_QA.md) 约定的位置。独立重跑后的新结果应在另一份目录中按配套证据复核，不能借用旧进程的摘要。离线复查当前归档时执行 `python3 -B calibrated_audit.py`。

## 预检中断与复跑

第一版自由生成在三题的预检批次中运行完第一条 C8 请求后停止，没有产生任何完整的六次对照。设备端返回的 `graph_fallbacks` 是按原因计数的字典，正常值为 `{}`。初版误和整数 0 比较。已按实际类型要求请求前后都为 **空字典**，保留每个 rank 的 127 次重放检查。单元测试另行验证非空字典和整数均会被拒绝。整批重新运行，没有拼接失败进程。固定轨迹计时也用相同版本重新运行，修复前后的设备执行脚本和逐层对照脚本摘要分别相同。

LongBench v2 的 `tokens` 元数据记录截取前的原文长度，可能远大于 32,768。实机加载处对输入序列长度做 32,768 的断言。离线核对还检查运行配置、截取后的完整输入摘要、原文长度、题号和同一份 BF16 题目。短答的 `tokens` 直接表示构造后的 32,768。首次读取已完成的三题时，分析程序将长文原文长度当成了运行长度，现已按两种格式分别核对并加入反例测试。没有重写设备数据。

## 两次固定轨迹计时

在同一块板的同一对 die 上做两次独立启动。每个进程内的四种组合都运行 16 次。每次启动的默认 KV 表从该进程原有校准得到。两个进程的默认表摘要有差异，开发集表完全相同。交替换表及检查表内容的同步在计时区间之前。固定使用新表的结果另见[一次加载](STATIC_KV.md)。

| 进程 | KV 表 | PV | Prefill ms | Decode ms | 整请求 ms |
|---|---|---|---:|---:|---:|
| [首次](diagnostics/calibrated/initial_fixed.json) | 原表 | C8 浮点 | 1,715.39 | 1,240.42 | 2,958.73 |
| 首次 | 原表 | 分层 | 1,597.36 | 1,248.03 | 2,849.38 |
| 首次 | 开发集 | C8 浮点 | 1,715.23 | 1,235.95 | 2,954.35 |
| 首次 | 开发集 | 分层 | 1,596.96 | 1,241.09 | 2,841.50 |
| [复测](diagnostics/calibrated/fixed.json) | 原表 | C8 浮点 | 1,714.16 | 993.02 | 2,710.58 |
| 复测 | 原表 | 分层 | 1,595.91 | 992.43 | 2,591.04 |
| 复测 | 开发集 | C8 浮点 | 1,714.17 | 996.03 | 2,713.44 |
| 复测 | 开发集 | 分层 | 1,596.00 | 996.92 | 2,595.49 |

开发集表下，单独切到分层 PV，两次 Prefill 都加速 **1.074×**。按同轮相减取中位数，净省 118.39 ms 和 118.27 ms，配对 95% 区间 [118.09, 118.70] 与 [117.93, 118.65] ms。两次各 16 轮 Prefill 和整请求均更快。两次的 Decode 配对净省分别为 −3.75 ms 与 +1.54 ms，两个区间均包含零。

原表加 C8 浮点 PV 对比开发集表加分层 PV，两次整请求分别加速 1.041×、1.044×。单独改表在分层 PV 上只分别节省 0.40、0.03 ms Prefill。速度收益主要来自分层 PV。跨进程 Decode 的绝对值有约 240 ms 的波动，这个波动也出现在原表两种实现中。不将其归因为 PV 或重标定。

`python3 -B calibrated_audit.py --mode time` 可复核两个进程的计时数据。初次进程加载器摘要可由现有代码还原，且实际执行的固定轨迹程序及逐层探针必须和复测逐字节相同。自由生成和总表校验以修正预检后的版本为准。
