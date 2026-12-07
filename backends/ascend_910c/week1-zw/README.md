# 910C Prefill Attention 首周记录

中文报告列出各次实测的入口、精度和计时边界。整模复跑、独立 `low_bit_paged_attention` 对照和生产 C8 尾块各用各自的同场基线。

- [完整报告](REPORT.zh.md) · [English summary](REPORT.md)
- [整模与 C8 原始证据索引](measurement-audit.json)
- [PyTorch 同合同实测](pv-contract-recheck.json) · [64/32 行图模式对照](rows-graph-recheck.json)

## 整模与 C8 尾块

用封存 tag `qwen3-30b-910c-baseline-20261202` 的基线清单及 910C 交接环境复跑。`replay32k_zw.sh` 为这次板卡 4、die 8/9 的复跑编排，依赖服务器侧已归档的模型和 replay 输入。脚本会在项目的 `reports/` 下创建独立输出目录。运行前按实际可用设备核对脚本中的板卡和 die。整模以 `arg_cache` 档为封存同口径，分别记录固定轨迹和自然生成。C8 尾块保留 ready 和 complete 两条边界。

## 同合同对拍与行数 A/B

在一颗空闲的 910C die 上沿用本次 910C 镜像（CANN 9.0.0、torch/torch_npu 2.10.0、Triton 3.5.1）。将封存 tag 的源码挂到 `/workspace`，本目录挂到 `/week1-zw`，输出目录挂到 `/result`。真实模型输入使用已有 `qk-prefill-real-tail-capture/fixtures/rank0-layer2.pt`，只读挂载为 `/fixtures/rank0-layer2.pt`。两个命令分别跑一次，脚本会生成对应的 JSON。

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export PYTHONPATH="/workspace:/opt/flagos-flagtree:${PYTHONPATH:-}"
python3 -u /week1-zw/verify_int8_pv.py
python3 -u /week1-zw/verify_int8_pv.py --rows-ab
```

新脚本记录准备好 Q/K/V 后的 NPU graph replay。整模、PMU 采集和 CPU 参考各有自己的计时边界。原有 `headwise_validate.py`、`pv_ladder.py`、`real_rows.py` 等保留旧通用参考以便复核初版实验。当前 1% 数值判定使用新脚本中的 `same_contract_tail` 和 `same_contract_full`。
