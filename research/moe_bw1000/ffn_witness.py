"""M191. Untimed, complete Decode boundary comparison on development inputs.

Observer work is appended only after all three real calls in a layer. Retain
live input references through that read. These timings must be discarded.
"""
import ctypes as ct
from contextlib import ExitStack
from pathlib import Path
import subprocess
from unittest.mock import patch

LAYERS,REPLAYS,WORDS=48,127,7776
LENGTHS=dict(x=1024,residual=1024,updated=1024,code=512,scale=1,
             logits=64,expert=8,weight=8,product=3072,out=1024)
END=sum(LENGTHS.values())
assert END==7761 and END<WORDS


ROUTE_ARMS=("p_top8+cross","p_issue+cross","p_duet+cross")


def permitted(a):
    # The two issued schedules can use the untimed witness only. They
    # must never enter the M196 device-policy crossover or a scored panel.
    checked=(a.arms==["s296",ROUTE_ARMS[0]] or
             (a.arms in (["s296",ROUTE_ARMS[1]],["s296",ROUTE_ARMS[2]]) and
              a.value_audit and a.telemetry and not (a.issue_serving or a.code_census
                  or a.device_crossover or a.event_audit or a.factorial_product)))
    return (a.task=="natural" and a.limit==16 and a.audit_dev and
            checked and a.packed_decode==164 and
            a.decode_pair=="rgt" and a.pool_pairs==1 and not
            (a.panel or a.solo_decode or a.candidate_first or a.mirror_product or
             a.dev_crossover or a.primary_replica or a.profile_pair or a.selection_lock))


def verify(rows):
    assert len(rows)==16 and {a["domain"] for a in rows}=={"lookup","hotpot","squad"}
    assert len({r["observer"] for r in rows})==1
    assert [r["pair"] for r in rows]==list(range(len(rows)))
    assert all(r["layers"]==LAYERS and r["replays"]==REPLAYS and
               r["steps"]==[LAYERS*REPLAYS]*2 and r["same_sequence"] and
               r["diff_words"]==dict.fromkeys(LENGTHS,0) for r in rows)
    return dict(prompts=len(rows),layers=LAYERS,replays=REPLAYS,verified=True,
                comparisons=len(rows)*LAYERS*REPLAYS,observer=rows[0]["observer"],
                bytes_per_record=4*END,matched_fields=list(LENGTHS))


class Observer:
    def __init__(self,plan):
        import torch
        from ffn_native import sha
        source=Path("ffn_witness_kernel.hip")
        assert plan["value_audit"] and sha(source)==plan["overlay"][source.name]
        obj=source.with_suffix(".so")
        assert not obj.exists()
        subprocess.run(["bash","build.sh",source.name],check=True)
        self.digest=sha(obj)
        self.census=None
        if plan.get("code_census"):
            from ffn_census import Census
            self.census=Census(common=plan.get("common_zeros",False))
        self.lib=ct.CDLL(str(obj.resolve()))
        self.observe=self.lib.ffn_witness
        self.observe.argtypes=[ct.c_void_p]+[ct.c_int]*3+[ct.c_void_p]*12
        self.observe.restype=ct.c_int
        self.step=torch.zeros(3,dtype=torch.int32,device="cuda")
        self.rows=torch.empty((2,REPLAYS,LAYERS,WORDS),device="cuda",dtype=torch.int32)
        self.role=0
        # Load this HIP image and resolve the symbol before graph capture.
        p=self.rows.data_ptr()
        status=self.observe(torch.cuda.current_stream().cuda_stream,0,0,WORDS,
                            self.step.data_ptr(),*([p]*11))
        if status: raise RuntimeError(("observer warmup",status))
        torch.cuda.synchronize()

    def begin(self):
        import torch
        assert self.role==2
        torch.cuda.synchronize()
        self.step.zero_()
        # Disjoint poison detects partially unwritten records in both roles.
        self.rows[0].fill_(0x13572468)
        self.rows[1].fill_(-0x13572468)
        self.step[2].fill_(1)
        torch.cuda.synchronize()
        return True

    def compare(self):
        import torch
        torch.cuda.synchronize()
        counts=self.step.tolist()
        self.step[2].zero_()
        assert counts==[REPLAYS*LAYERS]*2+[1],counts
        expected=torch.arange(1,LAYERS+1,device="cuda",dtype=torch.int32)
        assert torch.equal(self.rows[:,:,:,END],expected.expand(2,REPLAYS,LAYERS))
        report=dict(steps=counts[:2],layers=LAYERS,replays=REPLAYS,
                    observer=self.digest,diff_words={},first_mismatch={})
        offset=0
        for field,n in LENGTHS.items():
            a,b=self.rows[:,:,:,offset:offset+n].unbind()
            bad=torch.count_nonzero(a!=b,dim=-1)
            count=int(bad.sum().item())
            report["diff_words"][field]=count
            if count:
                report["first_mismatch"][field]=bad.nonzero()[0].tolist()
            offset+=n
        assert offset==END
        if self.census is not None:
            report["census"]=self.census.observe(self.rows[1].cpu().numpy())
        return report

    def wrap(self,pair,callback):
        import torch
        import decode_bridge
        def run():
            role=self.role
            assert role==len(pair.tables) and role<2
            self.role+=1
            norm=decode_bridge.one
            gate=pair.rank.fused
            tail=pair.tail.launch
            keep=[]
            layer=0

            def router(x,res,*args,**kw):
                result=norm(x,res,*args,**kw)
                if torch.cuda.is_current_stream_capturing():
                    assert not keep
                    _,u,c,s,logits=result
                    keep.extend([x,res,u,c,s,logits])
                return result

            def produce(fn,mode,x,w,xs,ws,logits,ids,weight,y):
                result=gate(fn,mode,x,w,xs,ws,logits,ids,weight,y)
                if torch.cuda.is_current_stream_capturing():
                    assert len(keep)==6 and mode==7 and x.size(0)==1
                    assert all(a.data_ptr()==b.data_ptr() for a,b in zip((x,xs,logits),keep[3:],strict=True))
                    keep.extend([ids,weight,y])
                return result

            def consume(fn,case,mode,tree,check=False):
                nonlocal layer
                out=tail(fn,case,mode,tree,check)
                if torch.cuda.is_current_stream_capturing():
                    assert not check and (mode,tree)==(31,2) and len(keep)==9
                    assert [x.data_ptr() for x in keep[-3:]]==[case[i].data_ptr() for i in (3,4,0)]
                    keep.append(out)
                    assert all(a.is_contiguous() and a.device==self.step.device for a in keep)
                    assert [a.numel()*a.element_size() for a in keep]==[4096,4096,4096,2048,4,256,32,32,24576,4096]
                    rc=self.observe(torch.cuda.current_stream().cuda_stream,layer,role,WORDS,
                                    self.step.data_ptr(),self.rows.data_ptr(),*(a.data_ptr() for a in keep))
                    if rc: raise RuntimeError(("value audit",rc,role,layer))
                    layer+=1
                    keep.clear()
                return out
            with ExitStack() as stack:
                stack.enter_context(patch.object(decode_bridge,"one",router))
                stack.enter_context(patch.object(pair.rank,"fused",produce))
                stack.enter_context(patch.object(pair.tail,"launch",consume))
                out=callback()
            assert layer==LAYERS and not keep
            return out
        return run
