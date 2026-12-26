# S5000 PV 研究分支

从 handoff/s5000-kernels 的 ddcac941 开发。先按 [负责人手册](../../docs/s5000-owner-quickstart.md) 在独立目录完成冻结复跑及不改源码的 A/A。实验仅在本分支使用。参见 [逐轮记录](LOG.md)。

## 历史段性能诊断

从仓库根目录执行，先选择空闲物理卡并设置 GPU。PV_SCRATCH 必须是个人可写目录，避免指向其他成员的文件。复跑时使用全新目录，构建命令复用 handoff 的脚本。计时脚本只用该 GPU 运行单次独立容器，不安装依赖。

~~~bash
export PV_SCRATCH="$(mktemp -d)"
test -n "$GPU"
p=research/s5000_pv
h=backends/mthreads_s5000/tools/history.sh
bash "$h" prepare "$PV_SCRATCH/base/aa"
bash "$h" build "$PV_SCRATCH/base/aa"
bash "$h" tail "$PV_SCRATCH/base/aa" "$GPU"
modes="cast e4 e5 fp-serial magic magic-anchor magic-anchor-dense magic-nocorr magic-serial nopack-nocorr rne u8 u8-anchor"
bash "$p/build.sh" "$PV_SCRATCH/base" $modes
bash "$p/run.sh" "$GPU" graph.py /work/base /work/upper47.json aa $modes
clocks="fp-jointclock fp-serial-clock magic-serial-clock magic-jointclock"
bash "$p/build.sh" "$PV_SCRATCH/base" $clocks
bash "$p/run.sh" "$GPU" graph.py /work/base /work/clocks47.json aa fp-serial magic magic-serial $clocks --repeats 9
bash "$p/isa.sh" "$PV_SCRATCH/ir" "$PV_SCRATCH"/base/{aa,magic,e4,u8-anchor}
~~~

graph.py 仅用于速度定位。带 clock 的变体要用扩展的状态缓冲区，禁止直接交给普通 tail 或 vLLM。所有诊断版都不生成用于整模放行的 attention.json。出现 exit 75 说明卡未空闲，核对 mthreads-gmi 后换卡或等待。
