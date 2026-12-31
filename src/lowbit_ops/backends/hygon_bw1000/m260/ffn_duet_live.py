"""Development overlay from 857035f8. Reuse M197 Gate, schedule Down prefetch and address increments.

This adapter handles Z=1, contiguous P16/K64 Down with the fused row and
column scale readout. Stamp wraps the single call that runs on the device.
"""
from functools import lru_cache
from pathlib import Path
import json
import time

from ffn_hcu_banks import edit
import ffn_dev_policy as dev
from ffn_issue_live import assemble,OPTIONS as GATE_OPTIONS

IMAGE="down-issue.hsaco"
GRID=(639*8,1,1)
OPTIONS=dict(GATE_OPTIONS,sched_latency="mmac5-ds10")
CONTROL="78d1f5f4f35f68c33f7bd5fa4bc4ded15fb4393286e72ac75d920a34aac80c04"
SCHEDULE="delay4"
TARGET="3fd649d43e0068d727e866d4136f0a446d72fa277df9770abf55153c3907912d"


OPTIONS_BY_KEY={
    **{key: (None,171,5) for key in sorted(dev.POLICIES)},
    "delay4":(TARGET,159,4),
    "write_s":("0f8ce28a3de42bad9be49ae13a64868acb8d5a6bf9cf1fac29c8a759bcf711f7",171,5),
    "only64":("c699c31dd2093a496b8749ed0f8b93c6c755403b4fbb7116dded02f512918e65",171,5),
    "offset5":("74cfa79a42c5a16a72f393fcbb8ab3a740e485ee375dd64e93c2a452fcb11d46",171,5),
}
_lab_key=None
_second=False


def select(key):
    """Run once at lab startup only. Serving reads the proven selection."""
    global _lab_key
    assert key in OPTIONS_BY_KEY and _lab_key is None
    assert not compiled.cache_info().currsize
    _lab_key=key


def selected(plan):
    if plan["task"]=="lab":
        return _lab_key or SCHEDULE
    assert _lab_key is None
    key=plan["down_issue"]["key"]
    assert key in OPTIONS_BY_KEY
    if key not in dev.POLICIES:
        assert plan["down_issue"]["code"]==OPTIONS_BY_KEY[key][0]
    return key


def validate(v,binaries):
    before=binaries["p_issue"]
    after=binaries["p_duet"]
    assert before.keys()==after.keys()
    changed={k for k in before if before[k]!=after[k]}
    if changed=={"down","encode"}:
        from ffn_encoder_live import valid
        valid(before["encode"],after["encode"])
    else:
        assert changed=={"down"}
    assert v["before"]==before["down"]["sha256"] and v["after"]==after["down"]["sha256"]
    assert len(v["before"])==len(v["after"])==64 and v["before"]!=v["after"]
    assert v["key"] in OPTIONS_BY_KEY
    target,regs,depth=OPTIONS_BY_KEY[v["key"]]
    assert v["input_code"]==CONTROL
    if v["key"] not in dev.POLICIES:
        assert v["code"]==target
    assert v["lds"]==32768 and v["wave"]==64 and v["spills"]==after["down"]["spills"]==0
    assert v["vgprs"]==after["down"]["vgprs"]==regs
    s=v["schedule"]
    assert (s["banks"],s["distance"],s["panels"],s["loads"],s["overlap"])==(depth,depth,12,33,"stream8")
    assert s["barrier_pairs"]==11 and s["extra_registers"]==12*(depth-1)
    signature="cd69b4e56abc7e60e5a61eb151cf56611956c7c21705e8c50e3d7422aa45a981"
    if v["key"] in dev.POLICIES:
        dev.policy_schedule("down", v["key"], s, signature)
    elif v["key"]=="write_s":
        from ffn_issue_live import digest
        assert (s["cache_policy"],s["modifies"],s["sites"])==("slc","store",16)
        assert s["joint_schedule"]=="both4" and s["short_variant"]=="only64"
        sig=digest(json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
        assert sig==signature
    elif v["key"]=="only64":
        assert s["tail"]=="only64" and s["tail_depth"]==[0,4] and s["tail_dots"]==0
        assert s["full"]=="offset5"
    else:
        assert "tail" not in s and "full" not in s
    if depth==5:
        assert s["offsets"]==dict(variant="both",removed=57,groups=11,max_load_offset=3072)
        assert s["main_mmac"]==352 and s["prefetch_after"]==10
    else:
        assert "offsets" not in s


def project_asm(text,name,key):
    assert name=="down" and key in OPTIONS_BY_KEY
    if key=="write_s" or key in dev.POLICIES:
        from ffn_hcu_hints import edit as hint
        asm,receipt=hint(text,name,key)
        return asm,json.loads(json.dumps(receipt,allow_nan=False))
    if key=="only64":
        from ffn_hcu_short import edit as tail
        return tail(text,name,key)
    return edit(text,name,key)


@lru_cache(maxsize=2)
def compiled(base,second=False):
    import torch
    assert not torch.cuda.is_current_stream_capturing()
    from ffn_grid_compare import target
    plan,folder=target(json.loads(Path("ffn-plan.json").read_bytes()),second)
    key=selected(plan)
    expected,regs,_=OPTIONS_BY_KEY[key]
    k,rec=assemble(base,folder,plan,operation="down",symbol="_store4_pair",
                   options=OPTIONS,control=CONTROL,expected=expected,transform=project_asm,
                   key=key,image_name=IMAGE)
    start=time.perf_counter()
    run=k[GRID]
    rec.update(key=key,vgprs=k.n_regs,spills=k.n_spills,load_s=time.perf_counter()-start)
    assert k.n_spills==0 and k.n_regs==regs
    if plan["task"]!="lab":
        assert all(rec[k]==plan["down_issue"][k] for k in rec if not k.endswith("_s"))
    (folder/"ffn-down-loaded.json").write_text(json.dumps(rec,allow_nan=False)+"\n")
    k.down_issue=rec
    return k,run


class Issue:
    def __getitem__(self,grid):
        assert tuple(grid)==GRID
        def launch(*args):
            from ffn_scaled import _store4_pair
            assert len(args)==7 and args[-1]==1
            base=_store4_pair.warmup(*args,grid=GRID,num_warps=8,num_stages=2,
                                     sched_latency="mmac5-ds10",enable_fp_fusion=False)
            k,run=compiled(base,_second)
            run(*args)
            return k
        return launch


issued=Issue()


def down(c,w,s,u,packet,ptr=None):
    import torch
    assert w._ffn_panel_mode==60 and packet.numel()==639
    assert c.shape==(65536,768) and c.dtype==torch.int8 and c.is_contiguous()
    y=c.new_empty((65536,2048),dtype=torch.bfloat16)
    k=issued[GRID](c,w,s,u,packet,y,1)
    if ptr is not None: ptr["down"]=k
    return y
