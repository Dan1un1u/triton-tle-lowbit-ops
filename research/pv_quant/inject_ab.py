"""Apply an A/B wrapper to a fresh export, leaving the reference and checkout unchanged."""

import os
import pathlib
import sys

root = pathlib.Path("repo/qwen3_int8")


def edit(name, changes):
    p = root / name
    s = p.read_text()
    for a, b in changes:
        assert s.count(a) == 1, (name, a, s.count(a))
        s = s.replace(a, b)
    p.write_text(s)


arms = sys.argv[1].split(",")
signed_trial = arms == [
    "full_select",
    "full_direct",
    "full_center",
    "full_direct127",
    "full_center127",
]
assert (arms[0] == "frozen" and len(arms) >= 2) or signed_trial
projected = ""
if any(a in ("full_ak", "full_av", "full_akv") for a in arms):
    projected = " projected=(query[:n], getattr(self, '_pvk', None), getattr(self, '_pvv', None)),"
    edit(
        "vllm_t150_portable.py",
        [
            (
                '        _count("kv_write", key.size(0))',
                '        _count("kv_write", key.size(0))\n        if key.size(0)==8192:\n            self._pvk, self._pvv = key, value',
            ),
        ],
    )
edit(
    "vllm_t150_portable.py",
    [
        (
            "        specialized_prefill = prefill_attention",
            "        from pv_runtime import dispatch\n        specialized_prefill = dispatch",
        ),
        (
            "candidate = specialized_prefill(grouped_query, k_cache, v_cache, meta.block_table,",
            "candidate = specialized_prefill(grouped_query, k_cache, v_cache, meta.block_table, source_layer=layer.layer_name,"
            + projected,
        ),
    ],
)
edit(
    "bench_vllm_graph_32k.py",
    [
        (
            "    def flagos_begin_graph_request(self):",
            "    def flagos_begin_graph_request(self,arm):\n        import pv_runtime\n        pv_runtime.begin(arm)",
        ),
        (
            '            "replaced": self.flagos_fixed_decode.finish(),',
            '            "pv_trial": __import__("pv_runtime").record(),\n            "replaced": self.flagos_fixed_decode.finish(),',
        ),
        (
            "def measure(engine, ids, output, sampler, index):",
            "def measure(engine, ids, output, sampler, index,arm):",
        ),
        (
            'engine.collective_rpc("flagos_begin_graph_request", timeout=60)',
            'engine.collective_rpc("flagos_begin_graph_request", args=(arm,), timeout=60)',
        ),
        (
            "            sample = measure(engine, ids, output, sampler, index)",
            f"""            arms={arms!r}
            order=arms if index//len(arms)%2==0 else arms[::-1]
            arm=order[index%len(arms)]
            sample=measure(engine,ids,output,sampler,index,arm)
            sample["arm"]=arm""",
        ),
        (
            '    report["median"] = {key: statistics.median(row[key] for row in report["samples"]) for key in METRICS}',
            """    report["arm_medians"] = {
        arm:{key:statistics.median(row[key] for row in report['samples'] if row['arm']==arm) for key in METRICS}
        for arm in arms}
    report["median"]=report["arm_medians"][arms[0]]""",
        ),
    ],
)

if signed_trial and os.environ.get("PV_WILLIAMS") == "1":
    assert not os.environ.get("PV_DIAGNOSTIC") and not os.environ.get("PV_RECALL")
    edit(
        "bench_vllm_graph_32k.py",
        [
            (
                "            order=arms if index//len(arms)%2==0 else arms[::-1]",
                """            assert args.repeats % 50 == 0
            report["order_design"]="williams5"
            shift=index//5
            order=[arms[(i+shift)%5] for i in (0,1,4,2,3)]
            if shift%10>=5: order.reverse()""",
            )
        ],
    )
elif os.environ.get("PV_WILLIAMS") == "1":
    assert len(arms) == 4 and len(set(arms)) == 4
    assert not os.environ.get("PV_DIAGNOSTIC") and not os.environ.get("PV_RECALL")
    edit(
        "bench_vllm_graph_32k.py",
        [
            (
                "            order=arms if index//len(arms)%2==0 else arms[::-1]",
                """            assert args.repeats % 16 == 0
            report["order_design"]="williams4"
            order=[arms[(i + index//4)%4] for i in (0,1,3,2)]""",
            )
        ],
    )
