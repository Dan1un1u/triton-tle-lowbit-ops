"""Read DTK's embedded device ELF and compare just the active kernel bodies."""

import hashlib
import json
import struct
import sys
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


def bundle(blob):
    marker = b"__CLANG_OFFLOAD_BUNDLE__"
    table = blob.index(marker)
    p = table + len(marker)
    (n,) = struct.unpack_from("<Q", blob, p)
    p += 8
    found = []
    for _ in range(n):
        off, length, size = struct.unpack_from("<QQQ", blob, p)
        p += 24
        name = blob[p : p + size].decode()
        p += size
        if length and "gfx936" in name:
            found.append(blob[table + off : table + off + length])
    (device,) = found
    return device


def functions(b):
    assert b[:6] == b"\x7fELF\x02\x01"
    (offset,) = struct.unpack_from("<Q", b, 40)
    size, count, _ = struct.unpack_from("<3H", b, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", b, offset + k * size) for k in range(count)]
    result = {}
    for section in sections:
        if section[1] not in (2, 11):
            continue
        strings = sections[section[6]][4]
        for pos in range(section[4], section[4] + section[5], section[9]):
            name, info, _, sid, addr, length = struct.unpack_from("<IBBHQQ", b, pos)
            if sid >= len(sections) or not (sections[sid][2] & 4) or not length:
                continue
            p = strings + name
            sym = b[p : b.index(b"\0", p)].decode()
            s = sections[sid]
            off = s[4] + addr - s[3]
            data = b[off : off + length]
            assert len(data) == length
            result[sym] = dict(bytes=length, sha256=sha(data), kind=info & 15)
    assert result
    return result


def describe(path):
    x = Path(path).read_bytes()
    device = bundle(x)
    return dict(so=sha(x), device=sha(device), functions=functions(device))


def aa(paths):
    a, b = map(describe, paths)
    # PairKey=false, PairValue=true, ReverseKeys=true. Older object was
    # compiled without the TokenMajorQuery template parameter (false at 123).
    rows = {}
    for label, x in (("frozen", a), ("rebuilt", b)):
        hits = [
            (key, row)
            for key, row in x["functions"].items()
            if "attention_wave" in key
            and key.split("EEEv")[0].endswith(("ELb0ELb1ELb1", "ELb0ELb1ELb1ELb0"))
        ]
        chosen = {("bf16" if "__hip_bfloat16" in key else "fp16"): row for key, row in hits}
        assert len(hits) == len(chosen) == 2
        rows[label] = dict(so=x["so"], symbols=len(x["functions"]), variant123=chosen)
    rows["same_code"] = rows["frozen"]["variant123"] == rows["rebuilt"]["variant123"]
    return rows


if __name__ == "__main__":
    print(json.dumps(aa(sys.argv[1:]) if len(sys.argv) == 3 else describe(sys.argv[1]), indent=2))
