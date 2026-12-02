"""Remove repeated per-column scale staging when the C8 QK step is scalar."""

from hashlib import sha256
from pathlib import Path
import sys

from lower_shared_c8_key import PINS, rewrite


mode, source_file, output_file = sys.argv[1:]
raw = Path(source_file).read_bytes()
assert sha256(raw).hexdigest() == PINS[mode]
source = rewrite(raw.decode())
mark = source.index("  func.func @token_prefill_carried_mix_aiv(")
cube = source[:mark]
symbol = "@flagos_qk_deq_k_" + mode
replacement = "@flagos_qk_shared_scalar_" + mode
assert cube.count("func.call @flagos_qk_stage_k") == 6
assert cube.count("func.call " + symbol) == 6
lines = []
for line in cube.splitlines(keepends=True):
    if " @flagos_qk_stage_k" in line or line.lstrip().startswith(
        ("%kdeq_key_offset_", "%kdeq_tile_", "%kdeq_descriptor_")
    ):
        continue
    if "func.func private " + symbol + "_odd(" in line:
        continue
    line = line.replace(symbol + "_odd(", replacement + "(").replace(symbol + "(", replacement + "(")
    lines.append(line)
changed = "".join(lines)
assert changed.count(replacement + "(") == 7
assert " @flagos_qk_stage_k" not in changed
Path(output_file).write_text(changed + source[mark:], encoding="utf-8")
