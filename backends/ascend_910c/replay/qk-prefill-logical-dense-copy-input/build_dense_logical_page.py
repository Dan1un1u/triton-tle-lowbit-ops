"""Keep the valid page path on regular tensor loads and handle missing pages separately."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from build_logical_page_prepare import replace


EXPECTED = "2f75226ccd35a131729aaaef1aa351da2a382be1309aacb777d3dcc9d0a1612e"


def dense(source):
    source = replace(source, """        safe = tl.where(valid, physical_page, 0)
        indices = safe * K_PAGE + rows * K_ROW + head * K_HEAD
        tile_key = tl.load(key + indices[:, None] + col[None, :], valid, other=0)
""", """        if valid:
            indices = physical_page * K_PAGE + rows * K_ROW + head * K_HEAD
            tile_key = tl.load(key + indices[:, None] + col[None, :])
            scale = tl.load(key_scale + physical_page * KS_PAGE + rows * KS_ROW + head * KS_HEAD)
        else:
            tile_key = tl.full((TILE, 128), 0, tl.int8)
            scale = tl.full((TILE,), 1.0, tl.float32)
""")
    source = replace(source,
                     "        scale = tl.load(key_scale + safe * KS_PAGE + rows * KS_ROW + head * KS_HEAD, valid, other=1.0)\n",
                     "")
    return replace(source, """        safe = tl.where(valid, physical_page, 0)
        indices = safe * V_PAGE + rows * V_ROW + head * V_HEAD
        tile_value = tl.load(value + indices[:, None] + col[None, :], valid, other=0)
""", """        if valid:
            indices = physical_page * V_PAGE + rows * V_ROW + head * V_HEAD
            tile_value = tl.load(value + indices[:, None] + col[None, :])
        else:
            tile_value = tl.full((TILE, 128), 0, tl.int8)
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == EXPECTED
    source = dense(raw.decode())
    ast.parse(source)
    args.destination.write_bytes(source.encode())


if __name__ == "__main__":
    main()
