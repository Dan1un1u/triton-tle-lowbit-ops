"""Narrow only the clamped dense tiles from the pinned split-resident writer."""
from pathlib import Path
import re
import sys

src,dst = map(Path, sys.argv[1:])
dump = src.read_text()
marker, = re.finditer(r"(?m)^// -----// IR Dump After ConvertHIVMToStandard .*?\n",dump)
end=dump.index("\n}\n",marker.end())+len("\n}\n")
module=dump[marker.end():end]
assert "func.func @write_split_resident_kv(" in module
definitions = list(re.finditer(r"(?m)^[ \t]*(%[\w.]+) = memref.cast .*? : memref<(\d+)x(i32|i8),", module))
pattern=(r"(?m)^([ \t]*)(func\.call|call) @vcast_int32_t_to_int8_t_1d_with_overflow\("
         r"(%[\w.]+), (%[\w.]+), (%[\w.]+), %[\w.]+\) : \((.*), i32\) -> \(\)$")
patches=[]
for match in re.finditer(pattern,module):
    pad, op, codes32, codes8, scratch, types=match.groups()
    casts = {m[1]:(int(m[2]),m[3]) for m in definitions if m.start() < match.start()}
    if casts.get(codes32)!=(8192,"i32"):
        continue
    assert casts.get(codes8)==(8192,"i8") and casts[scratch][0]>=8192
    line=f"{pad}{op} @flagos_narrow_exact({codes32}, {codes8}, {scratch}) : ({types}) -> ()"
    patches.append((match.start(),match.end(),line,types))
assert len(patches)==2, len(patches)
for lo,hi,line,_ in reversed(patches):
    module=module[:lo]+line+module[hi:]
types=patches[0][-1]
assert all(row[-1]==types for row in patches)
decl="  func.func private @vcast_int32_t_to_int8_t_1d_with_overflow("
assert module.count(decl)==1
func=(f"  func.func private @flagos_narrow_exact({types}) attributes "
      "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n")
dst.write_text(module.replace(decl,func+decl))
print("FLAGOS_WRITER_IR",len(patches),flush=True)
