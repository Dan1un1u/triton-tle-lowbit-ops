"""Compare K/V bytes and scales after replaying writes to both physical layouts."""
from pathlib import Path
import json

import torch
from quant_attention.cache import view_reserved_kv_page, write_paged_kv
from qwen3_int8.t150_prefill_attention import (
    logical_value_pages, view_transposed_value_pages, write_prefill_kv,
)


torch.cuda.set_device(0)
torch.manual_seed(20261203)
physical_pages=71
result={}
for rows in (1, 35, 8192):
    a=torch.randn((rows,2,2,128),device="cuda",dtype=torch.bfloat16)
    k,v=a.unbind(1)
    old_raw=torch.zeros((2,physical_pages,128,2,128),device="cuda",dtype=torch.bfloat16)
    new_raw=torch.zeros_like(old_raw)
    old_k,old_v=(view_reserved_kv_page(t,bits=8) for t in old_raw)
    new_k=view_reserved_kv_page(new_raw[0],bits=8)
    new_v=view_transposed_value_pages(new_raw[1])
    slots=torch.arange(rows,device="cuda",dtype=torch.int64)
    slots[0]=-1

    def write():
        assert write_prefill_kv(k,v,slots,new_k,new_v)
        write_paged_kv(k,v,slots,old_k,old_v)

    write()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write()
    checks=[]
    for i in range(3):
        slots.copy_((torch.arange(rows,device="cuda").long()+13*i)%(physical_pages*128))
        slots[-1]=-1 if i%2==0 else physical_pages*128-1
        a.mul_(-0.25)
        graph.replay()
        torch.cuda.synchronize()
        v_logical=logical_value_pages(new_v)
        equal=all(torch.equal(a,b) for a,b in (
             (new_k.codes,old_k.codes),(new_k.scales,old_k.scales),(v_logical.codes,old_v.codes),
             (v_logical.scales,old_v.scales),
        ))
        checks.append(equal)
        if not equal: raise AssertionError((rows,i))
    result[str(rows)]=dict(exact=checks,storage_bytes=new_raw.untyped_storage().nbytes(),
                           original_bytes=old_raw.untyped_storage().nbytes())
Path("/reports/write_check.json").write_text(json.dumps(result,indent=2)+"\n")
