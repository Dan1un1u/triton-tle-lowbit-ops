"""Instrument the exported copy only. No hook is imported by a speed or quality run."""

from pathlib import Path
import shutil
from run import change, digest


def instrument(tree):
    d = tree / "qwen3_int8"
    hook = Path(__file__).parent / "native_repeat_trace.py"
    shutil.copyfile(hook, d / hook.name)
    bench = d / "bench_vllm_graph_32k.py"
    for marker, line in [
        ("            replay(graph)", "_stability.record()"),
        ("    def flagos_begin_graph_request(self):", "_stability.begin()"),
        ("    def flagos_finish_graph_request(self):", "_stability.finish(self.rank)"),
        (
            '                sample["score"]=grade(tok,item,generated)',
            "_stability.tokens(generated,index)",
        ),
    ]:
        spaces = " " * (8 if "def " in marker else len(marker) - len(marker.lstrip()))
        change(
            bench,
            marker,
            marker
            + "\n"
            + spaces
            + "import native_repeat_trace as _stability\n"
            + spaces
            + line,
        )
    att = d / "vllm_t150_attention.py"
    where = "        n = attn_metadata.num_actual_tokens"
    change(
        att,
        where,
        where
        + """
        import native_repeat_trace as _stability
        _stability.mark("query",query[:n],decodes)
        _stability.mark("key",key[:n],decodes)
        _stability.mark("value",value[:n],decodes)""",
    )
    change(
        att,
        "        return output",
        '        _stability.mark("attention",output[:n],decodes)\n        return output',
    )
    mod = d / "vllm_t150_ixformer.py"
    start = "            codes, scales = ixf.moe_expand_input_dynamic_scaled_int8("
    change(
        mod,
        start,
        """            import native_repeat_trace as _stability
            decode=x.size(0)==1
            _stability.mark("moe_input",x,decode)
            _stability.mark("ids",ids,decode)
            _stability.mark("weights",topk_weights,decode)
            _stability.mark("sort",src_dst,decode)
"""
        + start,
    )
    start = "            gates = product("
    change(
        mod,
        start,
        """            _stability.mark("expand",codes,decode)
            _stability.mark("xscale",scales,decode)
"""
        + start,
    )
    start = "            codes, scales = ixf.activation_dynamic_scaled_int8("
    change(
        mod,
        start,
        """            _stability.mark("gate",gates,decode)
"""
        + start,
    )
    start = "            experts = product("
    change(
        mod,
        start,
        """            _stability.mark("activation",codes,decode)
            _stability.mark("hscale",scales,decode)
"""
        + start,
    )
    start = "            return ixf.moe_output_reduce_sum("
    change(
        mod,
        start,
        """            _stability.mark("down",experts,decode)
            res=ixf.moe_output_reduce_sum(""",
    )
    start = "    _POSSIBLE_INT8_KERNELS.setdefault("
    change(
        mod,
        start,
        """            _stability.mark("merged",res,decode)
            return res

"""
        + start,
    )
    for path in (bench, mod, att):
        compile(path.read_bytes(), str(path), "exec")
    return {p.name: digest(p) for p in (hook, bench, att, mod)}


def separate(tree):
    """Explicitly labeled second controls, never call on block or candidate."""
    d = tree / "qwen3_int8"
    src = Path(__file__).parent / "rotary_diagnostic.py"
    shutil.copyfile(src, d / src.name)
    bench = d / "bench_vllm_graph_32k.py"
    for what, call in (("begin", "begin()"), ("finish", "finish(self.rank)")):
        marker = f"    def flagos_{what}_graph_request(self):"
        change(
            bench,
            marker,
            marker + "\n        import rotary_diagnostic as _sep\n        _sep." + call,
        )
    compile(bench.read_bytes(), str(bench), "exec")
    return {p.name: digest(p) for p in (src, bench)}


def check_separate(rdir, n):
    import json

    c = [json.loads((rdir / f"separate-r{i}.json").read_bytes()) for i in range(2)]
    assert all(v == [192] * (n + 2) for v in c)
    return c
