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
signed_trial = signed_trial or arms == [
    "full_select",
    "full_dyn127",
    "full_center127",
    "full_block127",
    "full_block255",
]
outer_trial = os.getenv("PV_REPLAY_EVENTS") == "1"
if outer_trial:
    assert arms == ["full_select", "full_center127", "full_block127"]
    assert not any(
        os.getenv(k) for k in ("PV_GRAPH_SCOPES", "PV_WILLIAMS", "PV_RECALL")
    )
assert (arms[0] == "frozen" and len(arms) >= 2) or signed_trial or outer_trial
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


if os.getenv("PV_GRAPH_SCOPES"):
    from shutil import copyfile

    copyfile(os.environ["PV_GRAPH_SCOPES"], root / "decode_graph_native.py")
    edit(
        "bench_vllm_graph_32k.py",
        [
            (
                "\n\nINPUT_TOKENS =",
                "\n    import decode_graph_native as _dp\n    _dp.install()\n\nINPUT_TOKENS =",
            ),
            (
                "            replay(graph)",
                """            step=self.flagos_graph_replays+1
            _dp.before_replay(graph,step)
            replay(graph)
            _dp.record_replay(graph,step)""",
            ),
            (
                "        pv_runtime.begin(arm)",
                "        pv_runtime.begin(arm)\n        _dp.begin_request()",
            ),
            (
                '            "rank": self.rank,',
                '            "rank": self.rank,\n            "segments":_dp.finish_request(),',
            ),
        ],
    )
    edit(
        "t150_decode_attention.py",
        [
            (
                "    page_kernel = _page_decode[",
                '    from decode_graph_native import transition\n    transition("attn_pages",True)\n    page_kernel = _page_decode[',
            ),
            (
                "    _merge_decode[(16, 8)]",
                '    transition("attn_pages",False)\n    transition("attn_merge",True)\n    _merge_decode[(16, 8)]',
            ),
            (
                "    return out\n",
                '    transition("attn_merge",False)\n    return out\n',
            ),
        ],
    )
    edit(
        "direct_v.py",
        [
            (
                "    _write[(triton.cdiv",
                '    from decode_graph_native import transition\n    transition("kv_store",True)\n    _write[(triton.cdiv',
            ),
            ("    if first:\n", '    transition("kv_store",False)\n    if first:\n'),
        ],
    )

if outer_trial:
    # Surround replays with asynchronous events. Never synchronize inside a step.
    edit(
        "bench_vllm_graph_32k.py",
        [
            (
                "        replay = torch.cuda.CUDAGraph.replay",
                """        self.graph_marks=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(127)]
        replay = torch.cuda.CUDAGraph.replay""",
            ),
            (
                "            replay(graph)",
                """            left,right=self.graph_marks[self.flagos_graph_replays]
            left.record()
            replay(graph)
            right.record()""",
            ),
            (
                '        report = {\n            "rank": self.rank,',
                """        self.graph_marks[-1][1].synchronize()
        report = {
            "replay_ms":[l.elapsed_time(r) for l,r in self.graph_marks],
            "rank": self.rank,""",
            ),
            (
                "            order=arms if index//len(arms)%2==0 else arms[::-1]",
                """            order=[arms[(j+index//3)%3] for j in range(3)]
            if index//3%6>=3:order.reverse()""",
            ),
        ],
    )
