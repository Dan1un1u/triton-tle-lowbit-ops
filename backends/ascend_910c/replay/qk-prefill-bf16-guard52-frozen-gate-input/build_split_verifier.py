"""Measure the split 64-row K/V producer at the complete Attention boundary."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from build_fastpage_verifier import prepare, replace


def derive(source, combine):
    source = prepare(source)
    source = replace(source, "import resident_key\n", "import resident_key\nimport split_write\n")
    source = replace(source, 'WORKSPACE = dict.fromkeys(("control", "resident_pool", "all_valid"), TILES)',
                     f'''WORKSPACE = dict.fromkeys(("control", "resident_pool", "all_valid", "split64"), TILES)
COMBINE = {combine}
FAST_ARMS = ("all_valid", "split64") if COMBINE else ("all_valid",)''')
    match = '        pool = arm in ("resident_pool", "all_valid")'
    assert source.count(match) == 2
    source = source.replace(match, '        pool = arm != "control"')
    source = replace(source, '        if arm == "all_valid":\n            kernel = FAST_BUILD',
                     '        if arm in FAST_ARMS:\n            kernel = FAST_BUILD')
    source = replace(source, '    resident_arms = {"resident_pool": 16, "all_valid": 16}',
                     '    resident_arms = {"resident_pool": 16, "all_valid": 16, "split64": 16}')
    source = replace(source, 'prepare_fast if arm == "all_valid" else resident_key.prepare',
                     'prepare_fast if arm in FAST_ARMS else resident_key.prepare')
    source = replace(source,
                     '            append = partial(resident_key.append, tokens=resident_arms[arm]) if prepared else append_joint',
                     '''            if arm == "split64":
                append = partial(resident_key.append, writer=partial(split_write.write, key_tokens=64))
            elif prepared:
                append = partial(resident_key.append, tokens=resident_arms[arm])
            else:
                append = append_joint''')
    source = replace(source, '                    assert groups[writer]["count"] == 3',
                     '''                    if arm == "split64":
                        writer = "write_split_resident_kv"
                    assert groups[writer]["count"] == 3''')
    source = replace(source, '        "pool": {"pages": POOL, "shift": SHIFT, "descriptor_bits": 14},',
                     '''        "pool": {"pages": POOL, "shift": SHIFT, "descriptor_bits": 14},
        "combines_valid_page_hoist_with_split_writer": COMBINE,
        "split_writer_sha256": digest(Path(split_write.__file__)),
        "split_writer_certificate_sha256": digest(Path("/writer-test/entry/report.json")),''')
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == "fadea08c3963c891fa852ab4cde65e7d776a85cd6169d76604dd6e5a3a6ebed7"
    result = derive(raw.decode().replace("\r\n", "\n"), args.combine)
    ast.parse(result)
    args.destination.write_bytes(result.encode())
