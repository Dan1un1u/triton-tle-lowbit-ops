"""Keep the published two-boundary harness and change only K layout and its producer."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path


def replace(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


def derive(source):
    source = replace(source, source.splitlines()[0],
                     '"""A/B resident K writes and page preparation on frozen 910C prefill."""')
    source = replace(source, "from write_joint import write_joint\n",
                     "from write_joint import write_joint\nimport resident_key\n")
    source = replace(source, 'WORKSPACE = dict.fromkeys(("control", "cann_query", "cann_overlap"), TILES)',
                     'WORKSPACE = dict.fromkeys(("control", "resident", "resident32"), TILES)')
    source = replace(source, '    workspace = WORKSPACE if dtype == torch.float16 else {"control": TILES}\n',
                     '''    workspace = WORKSPACE
    outputs_by_arm = {}
    resident_arms = {"resident": 16, "resident32": 32}
    candidate_storage = {arm: (torch.empty_like(storage[0]), storage[1].clone()) for arm in resident_arms}
    candidate_keys = {arm: resident_key.ResidentKey.from_reserved(allocation[0])
                      for arm, allocation in candidate_storage.items()}
    for key in candidate_keys.values():
        key.verify_or_initialize(kc, initialize=True)
    candidate_values = {arm: cache.view_reserved_kv_page(allocation[1], 8)
                        for arm, allocation in candidate_storage.items()}
    original_view = cache.view_reserved_kv_page
    for arm in resident_arms:
        entries[arm].kv_buffers = resident_key.buffers
        entries[arm].prepare_kv_with_plan = resident_key.prepare

    def cache_view(allocation, bits):
        for arm, resident in candidate_storage.items():
            if allocation is resident[0]:
                assert bits == 8
                return candidate_keys[arm]
        return original_view(allocation, bits)

    def check_layout():
        for arm in resident_arms:
            candidate_keys[arm].verify_or_initialize(kc)
            assert torch.equal(candidate_values[arm].codes, vc.codes), arm
            assert torch.equal(candidate_values[arm].scales, vc.scales), arm
''')
    source = replace(source, "    aux = torch.npu.Stream() if dtype == torch.float16 else None\n", "")
    start = source.index("    def entry(dst, boundary, arm):\n")
    end = source.index("    stage =", start)
    source = source[:start] + '''    def entry(dst, boundary, arm):
        prepared = arm in resident_arms
        key, value = (candidate_keys[arm], candidate_values[arm]) if prepared else (kc, vc)
        if boundary == "ready":
            return attention.low_bit_paged_attention(
                q8, key, value, table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                block_queries=64, block_keys=PAGE, output_dtype=dtype, out=dst, carry_pv=True, **options)
        quantize = quantize_cann if dtype == torch.float16 else quantize_native
        append = partial(resident_key.append, tokens=resident_arms[arm]) if prepared else append_joint
        with (
            patch.object(cache, "view_reserved_kv_page", cache_view),
            patch.object(cache, "quantize_qkv_to_paged", partial(append, quantize)),
        ):
            return run_update(dst, candidate_storage[arm] if prepared else storage)

    def run_update(dst, active_storage):
        return vllm_ascend.forward_reserved_paged(
            q, k[begin:], v[begin:], active_storage, table, lengths, offsets, slots[begin:], dst,
            num_actual_tokens=QUERY, max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE,
            bits=8, carry_pv=True, **options)

''' + source[end:]
    source = replace(source, '                assert changed == (arm == "control", arm != "control")',
                     '                assert changed == (dtype == torch.bfloat16, dtype == torch.float16)')
    start = source.index("            if boundary == \"ready\":\n                assert all(exact.values())")
    end = source.index("            against_control", start)
    source = source[:start] + '''            assert all(exact.values()), (boundary, name, exact)
            check_layout()
''' + source[end:]
    source = replace(source, '''        else:
            saved = q[0, :2].clone()
''', '''        else:
            live_k, live_v = k[begin:begin + 32], v[begin:begin + 32]
            original_k, original_v = live_k.clone(), live_v.clone()
            live_k.copy_(original_k.roll(3, dims=-1))
            live_v.copy_(original_v * 0.75)
            validate("changed_key_and_value", q8, required_rejections=0)
            moved = slots[begin:begin + 4]
            original_slots = moved.clone()
            moved[:2].copy_(original_slots[:2].flip(0))
            moved[2] = -1
            moved[3] = 256 * PAGE
            validate("reordered_and_invalid_slots", q8, required_rejections=0)
            moved.copy_(original_slots)
            live_k.copy_(original_k)
            live_v.copy_(original_v)
            saved = q[0, :2].clone()
''')
    source = replace(source, '        stage["checks"][boundary] = {"cases": cases,',
                     '        check_layout()\n        stage["checks"][boundary] = {"cases": cases,')
    source = replace(source, '''                assert groups["prepare_page_tiles"]["count"] == 3
''', '''                page_kernel = "prepare_resident_value" if arm in resident_arms else "prepare_page_tiles"
                assert groups[page_kernel]["count"] == 3
                if arm in resident_arms:
                    assert "prepare_page_tiles" not in groups
''')
    source = replace(source, '''                    assert groups["write_kv_pages_joint"]["count"] == 3
                    assert "quantize_write_tile" not in groups
                    if arm == "control":
                        assert groups["quantize_nearest_even"]["count"] == 3
                    else:
                        assert groups["aclnnDynamicQuantV2_DynamicQuant_DynamicQuant"]["count"] == 3
                        assert groups["fix_zero_scales"]["count"] == 3
''', '''                    writer = "write_resident_kv" if arm in resident_arms else "write_kv_pages_joint"
                    assert groups[writer]["count"] == 3
                    assert "quantize_write_tile" not in groups
                    assert groups["aclnnDynamicQuantV2_DynamicQuant_DynamicQuant"]["count"] == 3
                    assert groups["fix_zero_scales"]["count"] == 3
''')
    source = replace(source, '    entries = dict.fromkeys(WORKSPACE, load_entry(Path("/result/attention_sparse_fallback.py"), "sparse"))',
                     '''    sparse = Path("/result/attention_sparse_fallback.py")
    entries = {arm: load_entry(sparse, arm) for arm in WORKSPACE}''')
    source = replace(source, "ROUNDS = 32", "ROUNDS = 48")
    source = replace(source, '        outputs = {arm: torch.empty_like(q) for arm in workspace}\n',
                     """        outputs = {arm: torch.empty_like(q) for arm in workspace}
        outputs_by_arm[boundary] = outputs
""")
    source = replace(source, '        "rounds": ROUNDS,\n',
                     '''        "rounds": ROUNDS,
        "comparison": "F16 CANN Q with zero guard; BF16 native Q; same paged main and PV",
        "resident_key_source_sha256": digest(Path(resident_key.__file__)),
        "cache_checks": "codes, scales and FixPipe words compared after every replay",
''')
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == "fadea08c3963c891fa852ab4cde65e7d776a85cd6169d76604dd6e5a3a6ebed7"
    result = derive(raw.decode().replace("\r\n", "\n"))
    ast.parse(result)
    args.destination.write_bytes(result.encode())
