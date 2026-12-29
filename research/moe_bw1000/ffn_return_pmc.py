"""M168. DTK counters for the M166/167 handoff, separate from timing.

Use the third captured position, where the next RMSNorm is a real consumer.
The launcher checks final outputs on device. We also validate all transient
buffers here, without exporting any model tensors.
"""
import torch

import ffn_ops as ops
import ffn_return_test as check
import ffn_return_kernel as core
from ffn_dw_live import pack_checked
from ffn_candidate import mapped,restore
from ffn_place import finish
from ffn_prefill_router import mismatch


def prepare(record,d,report):
    assert d["call"]==120 and "next_gamma" in d
    w=pack_checked(d["dw"],60)
    maps=mapped(ops.maps(d["counts"]),check.BASE)
    mid,s,u=d["mid"],d["scale"],d["dws"]
    inputs=[mid,w,s,u,maps[2]]
    tail=[d["weights"],d["inverse"],d["skip"],d["next_gamma"]]
    proof=dict(site=d["call"],checks={})
    tracked={}
    additions={"bf_even":-1304,"raw_even":-1404}
    def emit(k):
        if k==check.BASE:
            return (restore(mid,s,w,u,maps,k,tracked[k]),)
        return core.send(mid,w,s,u,maps[2],additions.get(k,-1204),tracked[k],
                         publish=check.PUBLICATION.get(k,64))
    def use(k,buf,norm):
        if k==check.BASE:return finish(buf[0],"tier61",d,norm,tracked[k])
        return core.receive(buf,d,norm,-1204,tracked[k],row=True)
    canonical=None
    for key in (check.BASE,"lane4_fraction",*check.PUBLICATION,*additions):
        baseline=key==check.BASE
        tracked[key]={}
        if key=="lane4_fraction":
            # Fail closed on a peak outside the declared range before launch.
            from ffn_return import scaled_lane
            scaled_lane(d["down"])
        pair=emit(key)
        out=check.checks(d,pair,use,key,proof,None if baseline else additions.get(key,-1204))
        assert proof["checks"][key]["ok"]
        if key in additions:
            # Same decoder and number of bytes, different rounding on the producer.
            from moe_next import binary_id
            assert binary_id(tracked[key]["next"])==binary_id(tracked["lane4_fraction"]["next"])
        elif not baseline:
            if canonical is None:canonical=pair
            assert all(not mismatch(i,j) for i,j in zip(pair,canonical,strict=True))
        tag="bf16" if baseline else str(check.PUBLICATION.get(key,64))
        if key in additions: tag=key
        program=tracked[key]["down" if baseline else "send"]
        # DTK verifies the last ABI output. Codes are checked against
        # PyTorch above, with a distinct scratch destination in the replay.
        args=inputs if baseline else [*inputs,torch.zeros_like(pair[0])]
        record("send_"+tag,639*8,program,args,pair[-1])
        if baseline or tag=="64":
            scratch=[torch.zeros_like(out[0]),torch.ones_like(out[1])]
            record("merge_"+tag,8192,tracked[key]["next"],[*pair,*tail,*scratch],out[2])
    report["transport_validation"]=proof
