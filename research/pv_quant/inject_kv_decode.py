"""Patch a disposable export only. Keep the ordinary replay path unchanged."""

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
            "    import kv_decode\n    kv_decode.begin(arm)\n    ARM = arm",
        ),
        (
            '        "arm": ARM,',
            '        "decode_static_per_layer": __import__("kv_decode").check(ARM),\n        "arm": ARM,',
        ),
        (
            "    remember(key, obj)",
            "    if ARM in STATIC and ctx == 32768:\n        import kv_decode\n        kv_decode.handover(layer_index, k, v, ARM)\n    remember(key, obj)",
        ),
    )
    edit(
        "vllm_t150_portable.py",
        (
            "and specialized_kv_write(key, value, slot_mapping, k_cache, v_cache):",
            "and specialized_kv_write(key, value, slot_mapping, k_cache, v_cache):\n            if key.shape[0]==1:\n                import kv_decode\n                kv_decode.rewrite(layer,key,value,slot_mapping,k_cache,v_cache)",
        ),
        (
            "        encoded_query = quantize_token_heads(query[:n], bits=8)",
            """        import kv_decode
        query_in,static_sv=kv_decode.fold(layer,query[:n]) if decode and n==1 else (query[:n],None)
        encoded_query = quantize_token_heads(query_in, bits=8)""",
        ),
        (
            'query_load="packed", pages_per_split=2 if transpose_value else 1)',
            'query_load="packed", pages_per_split=2 if transpose_value else 1,static_sv=static_sv)',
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
            "_merge_decode[(16, 8)](partial, maxima, denominators, out, splits,",
            "assert static_sv is not None\n    _merge_decode[(16, 8)](partial, maxima, denominators, out, static_sv, splits,",
        ),
    )
