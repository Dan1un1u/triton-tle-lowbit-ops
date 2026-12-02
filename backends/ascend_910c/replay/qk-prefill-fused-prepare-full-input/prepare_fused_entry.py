"""Replace the prefix's page preparation with the verified Triton kernel."""
from hashlib import sha256
from pathlib import Path
import sys
from textwrap import indent


SOURCE = "1e9457e84559fd3e936fd03cfced51c1c1e35c9b8c806a2658e57ea0e00b8c74"


def replace_once(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new)


def prepare(source):
    source = replace_once(source, "import torch\n",
                          "import torch\nfrom prepare_kv import buffers as kv_buffers, run as prepare_kv\n")
    source = replace_once(source, "grouped_fallback=False):", "grouped_fallback=False, fused_kv=False):")
    start = source.index("    key = k.codes.transpose(1, 2).contiguous()\n")
    end = source.index("    query = torch.empty(", start)
    original = source[start:end]
    assert original.endswith("    value = codes.half()\n")
    changed = """    if fused_kv:
        prepared = kv_buffers(k, table)
        prepare_kv(k, v, table, prepared, 128)
        key, ks, words, value, prepared_value = prepared
        carried_scale = words.view(torch.float32)
    else:
"""
    source = source[:start] + changed + indent(original, " " * 4) + "        carried_scale = ks\n" + source[end:]
    source = replace_once(source, "        carry_value = codes.bfloat16()",
                          "        carry_value = prepared_value if fused_kv else codes.bfloat16()")
    return replace_once(source, "q.codes, key, carry_value, q.scales, ks, table, lengths, offsets,",
                        "q.codes, key, carry_value, q.scales, carried_scale, table, lengths, offsets,")


if __name__ == "__main__":
    path, out = map(Path, sys.argv[1:])
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == SOURCE, path
    out.write_bytes(prepare(raw.decode()).encode())
