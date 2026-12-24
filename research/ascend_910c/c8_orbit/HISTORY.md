# 历史负对照，仅供 S8 复核

新开发者请直接进入 [Orbit 融合版](README.md)。

## 910C C8 分组调度与 Orbit 联合实验

量化层移植与测试见 [Orbit 调度移植](PORT.md)。下面的用法只替换浮点保护层，实测整请求慢 23.92 ms，仅作负对照。

本目录只用于显式启用的研究回放。主线默认派发、封存目录和 Decode 均保持原样。实验需要已部署的 910C 宿主机、原 C8 镜像、回放数据和静态 KV 标定表。不要从历史单算子或整模数字推算联合收益。

## 来源和边界

组员 [Lag Weave](https://github.com/liewzw/triton-tle-lowbit-ops/commit/abdac59) 交错处理半页加载和计算，[KV448](https://github.com/liewzw/triton-tle-lowbit-ops/commit/8fbb75c) 让前 192 个块各共享 4 个逻辑任务的 K/V，其余 256 个块各处理 1 个任务。[PVRW448](https://github.com/liewzw/triton-tle-lowbit-ops/commit/9f9e4e41884a93cafdb994106289277df8369dd5) 在因果掩码完全遮住右半页时同步裁剪 Vector 写 P 和 Cube 读 P/V。两份源码保留该提交的原始内容。据提交者反馈，只有第一版完成整模验证。

[Orbit 研究快照](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/feb8d435b6767079cb2ae6577342a59add662054/research/pv_quant/fusion910c) 与上述改动共享祖先 ec7c39f。采用该快照的静态 KV、wide 配置和分层策略。bound 的历史证明绑定了旧的派发与图配置，联合实验禁止复用该证明。先比较 wide 对 wide + PVRW448。

| 每个 rank 的 Prefill | 原 wide | 开启 C8_PVRW_WORK |
|---|---|---|
| 首个 8K | 原生 | 不变 |
| 16K 总 KV | 分层 wide | 不变，8 个保护层在此额外展开 BF16 V 供后两块使用 |
| 24K、32K 的 0、1、42–47 层 | control16 | zw，S8 分数交接、BF16 PV，网格 (64,7,1) |
| 24K、32K 的 15、32、34、36 层 | pv16 | 不变 |
| 24K、32K 的其余 36 层 | mix16 | 不变 |

这里的 8K 指每次新增的 query 数。除首块外每个 rank 预计命中 144 次，其中 zw 16、control16 8、pv16 12、mix16 108。前后两版的 QK 都用 INT8。保护层除调度外还改变了分数交接精度，并引入 V 展开成本。联合 A/B 反映这几项的净效果，无法单独归因给交错调度。原始 S8 与组员 S8 的对照另跑。

禁止把 zw_half_prob 和 zw_half_value 直接接在 INT8 PV 上。二者按 BF16 宽度和步幅寻址。Orbit 还依赖保护页、中心化编码和归并。联合版保留这些层原有的读写、网格和回退。影子验证对 zw 使用封存 S8 参考，对其他层继续使用 FP16 分数参考。

## 离线检查

在本 PR 的仓库根目录执行。prepare.py 从本地 Git 对象导出固定版本，避免把旧项目目录和历史结果并入主线。浅克隆需先取回该对象。目标路径必须尚不存在。

~~~bash
set -euo pipefail
umask 077
git fetch --no-tags origin feb8d435b6767079cb2ae6577342a59add662054
I=research/ascend_910c/c8_orbit
R=$(mktemp -d)
python3 -X utf8 "$I/prepare.py" "$R/src"
python3 -X utf8 "$I/check_overlay.py" "$R/src"
python3 -m unittest discover -s tests -p 'test_c8*.py'
F="$R/src/research/pv_quant/fusion910c"
(cd "$F" && python3 -m unittest test_fusion test_extra)
~~~

离线测试读取真实工作模板，模拟设备产物、标定表及回放证明，检查启动、派发和哈希校验逻辑。它不能证明内核可编译、L2 达标或真机提速。

## 同板验证

继续使用上一节的 shell。BOARD 为自选空闲物理板编号。A 指向原研究标定与任务资产绝对路径。宿主机须保留 /data/flagos-qwen3-int8-2507 下的冻结回放环境。先看独立 S8，再做同板联合实验。

~~~bash
: "${BOARD:?set free board}" "${A:?set absolute asset path}"
export BOARD A PYTHONDONTWRITEBYTECODE=1
unset C8_PVRW_WORK
T="$R/src/benchmarks/ascend_910c/attention.py"
for stage in build operator e2e; do
    python3 "$T" "$stage" --work "$R/s8" --board "$BOARD"
done
export D="$R/orbit"
mkdir "$D"
bash "$F/reproduce.sh" anchors
bash "$F/reproduce.sh" replay
bash "$F/reproduce.sh" timing wide original
export C8_PVRW_WORK="$R/s8"
bash "$F/reproduce.sh" timing wide grouped
unset C8_PVRW_WORK
bash "$F/reproduce.sh" timing wide original_after
~~~

- 构建哈希必须匹配 PVRW448。检查 s8/operator.json 指向的同板两份 rank 输入、24K 和 32K、正常和强制回退、输入就绪与含写页两种边界，验证回退位一致、相对 L2 低于 1%。s8/e2e.json 仅代表全 S8 对照。
- 在 orbit 下读取 original.path、grouped.path、original_after.path 指向的整模记录。比较各自 guard，检查两个 rank 的逐层哈希、每次 8 个 V 展开、127 次 Decode 图重放和零额外图回退。单板双 die、TP=2、8K 分块、32K 输入、128 输出。分列 Prefill、Decode、整请求中位数和波动。
- 合入前还需在真实输入上对混合路径逐层做 PyTorch 同精度同实现对拍，验证相对 L2 低于 1%，并与同板原生 W8A8 对比下游表现。影子差值不替代同合同对拍。不得用旧 bound 数字或单独的 S8 结果背书。
