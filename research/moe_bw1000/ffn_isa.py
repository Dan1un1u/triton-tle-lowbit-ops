"""Extract real Triton code objects. The occupancy API returns a limit, not a time sample."""
import ctypes as ct
import collections
from pathlib import Path
import re

from moe_next import binary_id


def occupancy(handle,threads,lds):
    hip=ct.CDLL("/opt/dtk/lib/libamdhip64.so")
    if not hasattr(hip,"hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"):
        return None
    module,fun,n=ct.c_void_p(),ct.c_void_p(),ct.c_int()
    code=handle.asm["hsaco"]
    ret=hip.hipModuleLoadData(ct.byref(module),ct.c_char_p(code))
    if ret: return {"load_error":int(ret)}
    try:
        ret=hip.hipModuleGetFunction(ct.byref(fun),module,ct.c_char_p(handle.name.encode()))
        if ret: return {"lookup_error":int(ret)}
        ret=hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(ct.byref(n),fun,threads,ct.c_size_t(lds))
        if ret: return {"status":int(ret)}
        return dict(blocks_per_cu=n.value,waves_per_cu=n.value*threads//64)
    finally:
        hip.hipModuleUnload(module)


def inspect(handle):
    m=handle.metadata
    info=binary_id(handle)
    root=Path("isa")
    root.mkdir(exist_ok=True)
    prefix=root/info["sha256"]
    prefix.with_suffix(".hsaco").write_bytes(handle.asm["hsaco"])
    raw=next((handle.asm[k] for k in ("amdgcn","asm","gcn") if k in handle.asm),"")
    prefix.with_suffix(".s").write_text(raw)
    ops=collections.Counter()
    for line in raw.splitlines():
        op=(line.strip().split() or [""])[0]
        if op.startswith(("v_","s_","ds_","buffer_","global_","flat_","scratch_")):
            ops[op]+=1
    info.update(name=handle.name,waves=m.num_warps,lds=m.shared,
                static=dict(ops),scratch=getattr(m,"global_scratch_size",None),
                limit=occupancy(handle,m.num_warps*64,m.shared))
    return info
