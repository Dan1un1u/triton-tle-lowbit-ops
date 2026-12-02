"""Compare the common all-valid path to the original mixed-core loop."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from build_pool_verifier import build, replace


def prepare(source):
    source = build(source)
    source = replace(source, 'WORKSPACE = dict.fromkeys(("control", "resident", "resident_pool"), TILES)',
                     'WORKSPACE = dict.fromkeys(("control", "resident_pool", "all_valid"), TILES)')
    source = replace(source, 'WIDE_BUILD = Path("/wide-descriptors")',
                     'WIDE_BUILD = Path("/wide-descriptors")\nFAST_BUILD = Path("/all-valid-build")')
    route = '        pool = arm == "resident_pool"'
    assert source.count(route) == 2
    source = source.replace(route, '        pool = arm in ("resident_pool", "all_valid")')
    source = replace(source, '        kernel = WIDE_BUILD / f"wide-{mode}.o" if pool else binary',
                     '''        kernel = WIDE_BUILD / f"wide-{mode}.o" if pool else binary
        if arm == "all_valid":
            kernel = FAST_BUILD / f"wide-{mode}.o"''')
    start = source.index('    resident_arms = {"resident": 16, "resident_pool": 16}')
    end = source.index('    def sync_wide_indices():', start)
    source = source[:start] + '''    resident_arms = {"resident_pool": 16, "all_valid": 16}
    candidate_storage = {arm: (storage.new_zeros((POOL, *storage.shape[2:])),
                               storage.new_zeros((POOL, *storage.shape[2:]))) for arm in resident_arms}
    candidate_keys = {arm: resident_key.ResidentKey.from_reserved(allocation[0])
                      for arm, allocation in candidate_storage.items()}
    candidate_values = {}
    original_view = cache.view_reserved_kv_page
    wide_table, wide_slots = torch.empty_like(table), torch.empty_like(slots)
    for arm, allocation in candidate_storage.items():
        allocation[1][SHIFT:SHIFT + 256].copy_(storage[1])
        candidate_keys[arm].verify_or_initialize(kc, initialize=True, start=SHIFT)
        candidate_values[arm] = original_view(allocation[1], 8)

    descriptors_seen = []

    def prepare_fast(*args):
        descriptors_seen.append(args[5])
        return resident_key.prepare(*args, emit_all_valid=True)

    for arm in resident_arms:
        entries[arm].kv_buffers = resident_key.buffers
        entries[arm].prepare_kv_with_plan = prepare_fast if arm == "all_valid" else resident_key.prepare

''' + source[end:]
    source = replace(source, '        assert key is candidate_keys["resident_pool"] and value.codes.data_ptr() == candidate_values["resident_pool"].codes.data_ptr()',
                     '        assert any(key is k for k in candidate_keys.values())')
    source = replace(source, '            shift = shifts[arm]', '            shift = SHIFT')
    source = replace(source, '        cases = {}\n', '''        cases = {}
        # Only keep the descriptor of the graph captured for this boundary.
        validity_descriptor = descriptors_seen.pop()
        descriptors_seen.clear()
''')
    source = replace(source, '''            torch.npu.synchronize()
            diagnostic = {} if name == "exponent_overflow" else None
''', '''            torch.npu.synchronize()
            all_valid = not (name.startswith("missing") or name.startswith("out_of_range"))
            flag_value = validity_descriptor[131].item()
            assert flag_value == int(all_valid), (name, flag_value)
            diagnostic = {} if name == "exponent_overflow" else None
''')
    source = replace(source, '                           "relative_l2_vs_control": against_control}',
                     '                           "relative_l2_vs_control": against_control, "all_pages_valid": all_valid}')
    source = replace(source, '''        stage["pool_distance_to_gate_ms"] = {b: medians[f"resident_pool_{b}"] - limit
                                             for b, limit in stage["pool_required_latency_ms"].items()}
''', '''        stage["pool_distance_to_gate_ms"] = {
            arm: {b: medians[f"{arm}_{b}"] - limit for b, limit in stage["pool_required_latency_ms"].items()}
            for arm in resident_arms
        }
''')
    source = replace(source, '        "pool": {"pages": POOL, "shift": SHIFT, "descriptor_bits": 14},',
                     '''        "pool": {"pages": POOL, "shift": SHIFT, "descriptor_bits": 14},
        "all_valid_binary_sha256": {mode: digest(FAST_BUILD / f"wide-{mode}.o")
                                     for mode in TRIALS.values()},''')
    assert 'pool = arm == "resident_pool"' not in source
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == "fadea08c3963c891fa852ab4cde65e7d776a85cd6169d76604dd6e5a3a6ebed7"
    result = prepare(raw.decode().replace("\r\n", "\n"))
    ast.parse(result)
    args.destination.write_bytes(result.encode())
