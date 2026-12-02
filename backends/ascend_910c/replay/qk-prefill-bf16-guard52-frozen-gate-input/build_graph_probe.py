"""Profile the complete ACLGraph with matching K/V addresses for resident arms."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from build_split_verifier import derive, replace


def prepare(raw):
    source = derive(raw, combine=True)
    source = replace(source, "import resident_key\n", "import resident_key\nfrom timeline import graph_timeline\n")
    source = replace(source, '''    candidate_storage = {arm: (storage.new_zeros((POOL, *storage.shape[2:])),
                               storage.new_zeros((POOL, *storage.shape[2:]))) for arm in resident_arms}
''', '''    common_storage = (storage.new_zeros((POOL, *storage.shape[2:])),
                      storage.new_zeros((POOL, *storage.shape[2:])))
    candidate_storage = dict.fromkeys(resident_arms, common_storage)
''')
    start = source.index('        for name, call in profile_calls.items():')
    assert start > source.index('kv_head_dispatch_full_latency')
    end = source.index('    stage["native_q_sha256"]', start)
    profile = source[start:end]
    profile = replace(profile, 'for name, call in profile_calls.items():', 'for name, replay in graphs.items():')
    profile = replace(profile, '''            if arm in workspace:
                selected_entry = partial(entry_with_width, entries[arm].npu_paired_paged_prefill, TILES, True)
                with selected(selected_entry), patch.object(carried, "token_prefill_carried", linked[arm]):
                    sampled = profile(output, call, "PipeUtilization")
''', '''            sampled = profile(output, replay, "PipeUtilization")
            sampled["device_timeline"] = graph_timeline(result, sampled, digest)
            if arm in workspace:
''')
    profile = replace(profile, '''            else:
                sampled = profile(output, call, "PipeUtilization")
            stage["profiles"][name] = sampled
''', '''            stage["profiles"][name] = sampled
''')
    source = source[:start] + profile + source[end:]
    source = replace(source, '    graphs, profile_calls = {}, {}', '    graphs = {}')
    source = "".join(line for line in source.splitlines(keepends=True) if "profile_calls[" not in line)
    source = replace(source, '        "cache_checks": "codes, scales and FixPipe words compared after every replay",',
                     '        "cache_checks": "shared cache contents and independent outputs checked",\n'
                     '        "profile_mode": "ACLGraph replay",\n'
                     '        "resident_arm_cache_addresses": "identical",')
    source = replace(source, "import argparse\n", "import argparse\nimport re\n")
    source = replace(source, "        for name, replay in graphs.items():\n",
                     "        for name, replay in graphs.items():\n            if not name.endswith('_update'):\n                continue\n")
    source = replace(source, '                groups = sampled["groups"]',
                     '''                groups = {re.sub(r"_[0-9]+$", "", label): item
                          for label, item in sampled["groups"].items()}''')
    source = replace(source, '            stage["profiles"][name] = sampled',
                     '''            stage["profiles"][name] = sampled
            publish(result, report, "resident_device_timeline", {"dtype": str(dtype), "arm": name})''')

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
