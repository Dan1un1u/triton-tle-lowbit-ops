import hashlib
import struct


def sections(data):
    """Hash GPU executable and constant bytes independently of compiler debug paths."""
    assert data[:6] == b"\x7fELF\x02\x01"
    base = struct.unpack_from("<Q", data, 40)[0]
    size, n, strings = struct.unpack_from("<HHH", data, 58)

    def section(i):
        start, length = struct.unpack_from("<QQ", data, base + i * size + 24)
        return data[start : start + length]

    names = section(strings)
    result = {}
    for i in range(n):
        start = struct.unpack_from("<I", data, base + i * size)[0]
        name = names[start:].split(b"\0")[0].decode()
        if name in (".text", ".rodata"):
            result[name] = hashlib.sha256(section(i)).hexdigest()
    assert ".text" in result
    return result


if __name__ == "__main__":
    import json
    from pathlib import Path

    files = Path("/tmp/torchinductor_root/triton").glob("*/*/kernel.cubin")
    print(
        json.dumps(
            {
                hashlib.sha256(p.read_bytes()).hexdigest(): sections(p.read_bytes())
                for p in files
            }
        )
    )
