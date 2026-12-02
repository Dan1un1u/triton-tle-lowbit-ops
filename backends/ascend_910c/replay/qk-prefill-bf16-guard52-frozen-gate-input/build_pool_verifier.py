"""Replay the resident layout with real physical page IDs above 255."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from build_verifier import derive, replace


def build(source):
    source = derive(source)
    source = replace(source, "import argparse\n", "import argparse\nfrom contextlib import nullcontext\n")
    source = replace(source, 'WORKSPACE = dict.fromkeys(("control", "resident", "resident32"), TILES)',
                     '''WORKSPACE = dict.fromkeys(("control", "resident", "resident_pool"), TILES)
POOL = 768
SHIFT = 257
WIDE_BUILD = Path("/wide-descriptors")
''')
    target = 'def make_linkers(result, dtype, arms):\n'
    source = replace(source, target, '''class ResidentPoolSource(CanonicalSource):
    def warmup(self, *args, grid, **options):
        # Reuse the checked symbol/workspace metadata. The linked binary reads wide descriptors.
        assert args[21] == POOL
        return super().warmup(*args[:21], 256, *args[22:], grid=grid, **options)


''' + target)
    source = replace(source, '        linked[arm] = LinkedPrefix(CanonicalSource(), binary, directory)',
                     '''        pool = arm == "resident_pool"
        kernel = WIDE_BUILD / f"wide-{mode}.o" if pool else binary
        original = ResidentPoolSource() if pool else CanonicalSource()
        linked[arm] = LinkedPrefix(original, kernel, directory)''')
    start = source.index('    resident_arms = {"resident": 16, "resident32": 32}')
    end = source.index('    native_quantizer = ', start)
    source = source[:start] + '''    resident_arms = {"resident": 16, "resident_pool": 16}
    candidate_storage = {
        "resident": (torch.empty_like(storage[0]), storage[1].clone()),
        "resident_pool": (storage.new_zeros((POOL, *storage.shape[2:])),
                          storage.new_zeros((POOL, *storage.shape[2:]))),
    }
    candidate_storage["resident_pool"][1][SHIFT:SHIFT + 256].copy_(storage[1])
    candidate_keys = {arm: resident_key.ResidentKey.from_reserved(allocation[0])
                      for arm, allocation in candidate_storage.items()}
    candidate_keys["resident"].verify_or_initialize(kc, initialize=True)
    candidate_keys["resident_pool"].verify_or_initialize(kc, initialize=True, start=SHIFT)
    candidate_values = {arm: cache.view_reserved_kv_page(allocation[1], 8)
                        for arm, allocation in candidate_storage.items()}
    original_view = cache.view_reserved_kv_page
    shifts = {"resident": 0, "resident_pool": SHIFT}
    wide_table, wide_slots = torch.empty_like(table), torch.empty_like(slots)

    for arm in resident_arms:
        entries[arm].kv_buffers = resident_key.buffers
        entries[arm].prepare_kv_with_plan = resident_key.prepare

    def sync_wide_indices():
        valid = (table >= 0) & (table < 256)
        wide_table.copy_(torch.where(valid, table + SHIFT, torch.where(table < 0, table, POOL)))
        live = (slots >= 0) & (slots < 256 * PAGE)
        wide_slots.copy_(torch.where(live, slots + SHIFT * PAGE, torch.where(slots < 0, slots, POOL * PAGE)))

    def cache_view(allocation, bits):
        for arm, resident in candidate_storage.items():
            if allocation is resident[0]:
                assert bits == 8
                return candidate_keys[arm]
        return original_view(allocation, bits)

    def keep_wide_cache(query, key, value, pages, seq_lens, max_seq_len):
        assert key is candidate_keys["resident_pool"] and value.codes.data_ptr() == candidate_values["resident_pool"].codes.data_ptr()
        assert pages.data_ptr() == wide_table.data_ptr() and max_seq_len == KEYS
        return query, key, value, pages

    def check_layout():
        for arm in resident_arms:
            shift = shifts[arm]
            candidate_keys[arm].verify_or_initialize(kc, start=shift)
            value = candidate_values[arm]
            assert torch.equal(value.codes[shift:shift + 256], vc.codes), arm
            assert torch.equal(value.scales[shift:shift + 256], vc.scales), arm

    sync_wide_indices()
    linked = make_linkers(links, dtype, workspace)
''' + source[end:]
    start = source.index('    def entry(dst, boundary, arm):\n')
    end = source.index('    stage =', start)
    source = source[:start] + '''    def entry(dst, boundary, arm):
        prepared = arm in resident_arms
        pool = arm == "resident_pool"
        key, value = (candidate_keys[arm], candidate_values[arm]) if prepared else (kc, vc)
        active_table, active_slots = (wide_table, wide_slots) if pool else (table, slots)
        page_policy = patch.object(cache, "materialize_active_kv", keep_wide_cache) if pool else nullcontext()
        with page_policy:
            if boundary == "ready":
                return attention.low_bit_paged_attention(
                    q8, key, value, active_table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                    block_queries=64, block_keys=PAGE, output_dtype=dtype, out=dst, carry_pv=True, **options)
            quantize = quantize_cann if dtype == torch.float16 else quantize_native
            append = partial(resident_key.append, tokens=resident_arms[arm]) if prepared else append_joint
            with (patch.object(cache, "view_reserved_kv_page", cache_view),
                  patch.object(cache, "quantize_qkv_to_paged", partial(append, quantize))):
                return vllm_ascend.forward_reserved_paged(
                    q, k[begin:], v[begin:], candidate_storage[arm] if prepared else storage,
                    active_table, lengths, offsets, active_slots[begin:], dst,
                    num_actual_tokens=QUERY, max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE,
                    bits=8, carry_pv=True, **options)

''' + source[end:]
    source = replace(source, '        def validate(name, qref, required_rejections):\n',
                     '        def validate(name, qref, required_rejections):\n            sync_wide_indices()\n')
    source = replace(source, '        for _ in range(3):\n            for arm, (replay, _) in captured.items():',
                     '        sync_wide_indices()\n        for _ in range(3):\n            for arm, (replay, _) in captured.items():')
    source = replace(source, '        profile_calls["cann_fp16_update"] = native_update\n',
                     '''        profile_calls["cann_fp16_update"] = native_update
        kp_pool = kp.new_zeros((POOL, *kp.shape[1:]))
        vp_pool = vp.new_zeros((POOL, *vp.shape[1:]))
        kp_pool[SHIFT:SHIFT + 256].copy_(kp)
        vp_pool[SHIFT:SHIFT + 256].copy_(vp)
        native_pool = control.cann_fp16([wide_table], {"tables_ptr": 0}, (q, kp_pool, vp_pool))

        def update_native_pool():
            torch_npu._npu_reshape_and_cache(key=k[begin:], value=v[begin:], key_cache=kp_pool,
                                            value_cache=vp_pool, slot_indices=wide_slots[begin:])
            return native_pool()

        graphs["cann_poolfp16_ready"] = capture(native_pool)
        graphs["cann_poolfp16_update"] = capture(update_native_pool)
        profile_calls["cann_poolfp16_ready"] = native_pool
        profile_calls["cann_poolfp16_update"] = update_native_pool
''')
    source = replace(source, '''        stage["required_latency_ms"] = gates
''', '''        stage["required_latency_ms"] = gates
        stage["pool_required_latency_ms"] = {b: 0.83 * medians[f"cann_poolfp16_{b}"] for b in ("ready", "update")}
        stage["pool_distance_to_gate_ms"] = {b: medians[f"resident_pool_{b}"] - limit
                                             for b, limit in stage["pool_required_latency_ms"].items()}
''')
    source = replace(source, '                assert "_store_scale_words" not in groups\n',
                     '                assert not {"_materialize_kv_pages", "_store_scale_words"}.intersection(groups)\n')
    source = replace(source, '        "tile_report_sha256": digest(MEASURED),',
                     '''        "tile_report_sha256": digest(MEASURED),
        "pool": {"pages": POOL, "shift": SHIFT, "descriptor_bits": 14},
        "wide_binary_sha256": {mode: digest(WIDE_BUILD / f"wide-{mode}.o") for mode in TRIALS.values()},''')
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == "fadea08c3963c891fa852ab4cde65e7d776a85cd6169d76604dd6e5a3a6ebed7"
    result = build(raw.decode().replace("\r\n", "\n"))
    ast.parse(result)
    args.destination.write_bytes(result.encode())
