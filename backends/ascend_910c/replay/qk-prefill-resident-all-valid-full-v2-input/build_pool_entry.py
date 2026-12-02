"""Allow the direct resident cache through the existing packed-page entry."""
import ast
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
before = "            assert pages == 256 and batch == 1"
after = "            assert 256 <= pages <= 16384 and batch == 1"
assert source.count(before) == 1
updated = source.replace(before, after)
ast.parse(updated)
path.write_bytes(updated.encode())
