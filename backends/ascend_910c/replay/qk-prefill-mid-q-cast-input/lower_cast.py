"""Replace the generic integer narrowing after the proven FP32 clamp and RNE."""
import hashlib
from pathlib import Path
import re
import sys

source, destination = map(Path, sys.argv[1:])
data = source.read_bytes()
assert hashlib.sha256(data).hexdigest() == "921ca4d423ccc594f4a01332427951d9c80eb00c7741eb0d71a99e50ddd8c916"
text = data.decode()
pattern = r"    call @vcast_int32_t_to_int8_t_1d_with_overflow\(%cast_114, %cast_115, %cast_116, %c6_i32\) : \((.*), i32\) -> \(\)\n"
match, = re.finditer(pattern, text)
types = match.group(1)
call = f"    call @flagos_narrow_exact(%cast_114, %cast_115, %cast_116) : ({types}) -> ()\n"
text = text[:match.start()] + call + text[match.end():]
old_decl = "  func.func private @vcast_int32_t_to_int8_t_1d_with_overflow("
assert text.count(old_decl) == 1
new_decl = (f"  func.func private @flagos_narrow_exact({types}) attributes "
            "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n")
destination.write_text(text.replace(old_decl, new_decl + old_decl))
