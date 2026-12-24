"""Patch only a temporary benchmark export for direct static V and its controls."""

from pathlib import Path


def inject(root):
    def edit(name, *pairs):
        path = Path(root) / name
        text = path.read_text()
        for old, new in pairs:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        path.write_text(text)

    edit(
        "pv_runtime.py",
        (
            "    ARM = arm",
            "    import direct_v\n    direct_v.begin(arm)\n    ARM = arm",
        ),
        (
            '        "arm": ARM,',
            '        "direct": __import__("direct_v").audit(),\n        "arm": ARM,',
        ),
    )
    edit(
        "vllm_t150_portable.py",
        (
            "        if specialized_kv_write is not None and specialized_kv_write(key, value, slot_mapping, k_cache, v_cache):",
            "        import direct_v\n        if direct_v.write(layer,key,value,slot_mapping,k_cache,v_cache):",
        ),
        (
            'query_load="packed", pages_per_split=2 if transpose_value else 1)',
            'query_load="packed", pages_per_split=2 if transpose_value else 1,static_sv=__import__("direct_v").state()[1][__import__("direct_v").ordinal(layer)])',
        ),
    )
    edit(
        "t150_decode_attention.py",
        (
            "def _merge_decode(partial, maxima, denominators, out, SPLITS:",
            "def _merge_decode(partial, maxima, denominators, out, sv, SPLITS:",
        ),
        (
            "    tl.store(out + head * 128 + dim, output)",
            "    output *= tl.load(sv + (head // 8) * 128 + dim)\n    tl.store(out + head * 128 + dim, output)",
        ),
        (
            'query_load="masked", resources=None):',
            'query_load="masked", resources=None,static_sv=None):',
        ),
        (
            "    _merge_decode[(16, 8)](partial, maxima, denominators, out, splits,",
            "    assert static_sv is not None\n    _merge_decode[(16, 8)](partial, maxima, denominators, out, static_sv, splits,",
        ),
    )
