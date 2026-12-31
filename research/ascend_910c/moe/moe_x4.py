"""Opt-in lossless 32K TP exchange for a two-die 910C worker.

Only the dedicated Peer allocation is shared. Its PID-restricted handle and
local pointers never become part of any witness. The model and the graph
keep their own allocations. The exchange occurs only on packed Prefill.
"""
from __future__ import annotations

import ctypes as c
from hashlib import sha256
from pathlib import Path

import torch

from c8_fixpipe_runtime import NativeKernel
from moe_columns import Stripe, N, D, load, column
from moe_peer import Peer
import moe_fold
import moe_peer


ROOT=Path(__file__).resolve().parent
WIDTH=512
TILE=4096
SLOT=(TILE*2+64)*(N*WIDTH//TILE)
SESSION=None


def check(path,plan):
    src=Path(path).resolve(strict=True)
    if src.parent!=ROOT or sha256(src.read_bytes()).hexdigest()!=plan["staged"][src.name]:
        raise RuntimeError("inconsistent peer exchange module")


class Link:
    def __init__(self,plan,rank,group):
        check(__file__,plan)
        check(moe_peer.__file__,plan)
        self.plan=plan["tp_x4"]
        self.rank=rank
        self.group=group
        self.ids=torch.arange(TILE,dtype=torch.int16).to("npu")
        self.io=torch.npu.Stream()
        self.send=self.kernel("restore_packet","x4_fused.o")
        self.add=self.kernel("packet_reduce","x4_packet.o")
        self.pair=Peer(SLOT,group)
        self.requests=0

    def kernel(self,symbol,path):
        kernel=NativeKernel(symbol,ROOT/"peer_objects"/path,"aiv",48)
        if sha256(kernel.binary).hexdigest()!=self.plan["objects"][path]:
            raise RuntimeError("X4 binary does not match the launch plan")
        return kernel

    def move(self,args,dest):
        # The same rounded BF16 contributes to the local and remote result.
        remote=self.pair.remote_slots[self.pair.step]
        self.send((c.c_void_p*5)(args.src,args.inv,args.dst,remote.data_ptr(),self.ids.data_ptr()))
        arrival=self.pair.publish()
        self.add((c.c_void_p*3)(arrival.data_ptr(),args.dst,dest.data_ptr()))


def close(rank):
    global SESSION
    if SESSION is None or SESSION.rank!=rank:
        raise RuntimeError("missing TP peer in this worker")
    assert SESSION.pair.step==0
    SESSION.pair.close()
    result=dict(rank=rank,closed=True,requests=SESSION.requests)
    SESSION=None
    return result


class PackedExchange(Stripe):
    """Only replace the restoration/transport of an existing packed Down."""
    def __init__(self,root,widths,group,plan,rank):
        super().__init__(root,widths,group,"overlap",packed=True)
        assert widths==[WIDTH]*(D//WIDTH)
        global SESSION
        if SESSION is None:
            SESSION=Link(plan,rank,group)
        assert SESSION.plan==plan["tp_x4"] and SESSION.rank==rank and SESSION.group is group
        self.link=SESSION
        self.link.requests+=1
        self.sent=0
        self.exact=0

    def run(self,xs,marker=None,keep=False,*,hist=None,ticket=None):
        assert marker is None and hist is not None
        data,inv=moe_fold.prepare(xs,hist,ticket)
        self.folds+=1
        if keep:
            moe_fold.verify_reference(xs,data,inv)
            self.checked_folds+=1
        if WIDTH not in self.objects:
            self.objects[WIDTH]=load(self.root,WIDTH,data)
        inst,_,signature=self.objects[WIDTH]
        self.proofs[WIDTH]=dict(signature,restore=self.link.plan["objects"]["x4_fused.o"])
        src=torch.empty((len(self.parts),N,WIDTH),device=inv.device,dtype=torch.bfloat16)
        out=torch.empty_like(src)
        producer=torch.npu.current_stream()
        assert self.link.pair.step==0
        for i,(start,w) in enumerate(self.parts):
            produced=[]
            # Retain exactly the validated grouped INT8/INT32 launch. Its
            # output callback returns pointers to our owned, live buffers.
            column(data,inv,start,w,(inst,produced.append,signature),src[i])
            args,=produced
            assert args.src==data[-1].data_ptr()+start*N*4 and args.inv==inv.data_ptr()
            assert args.dst==src[i].data_ptr()
            self.link.io.wait_stream(producer)
            with torch.npu.stream(self.link.io):
                self.link.move(args,out[i])
            self.launched+=1
            self.sent+=N*w
        # All temporaries are on the producer allocator. Join before their
        # last references can be released or before issuing the next Norm.
        producer.wait_stream(self.link.io)
        assert self.link.pair.step==0
        self.waited=self.launched
        self.calls+=1
        if keep:
            self.exact+=1
            return src.transpose(0,1).reshape(N,D),out.view(N,D)
        return out.view(N,D)

    def summary(self):
        info=super().summary()
        assert self.sent==self.calls*N*D
        info["collectives"]=0
        info["x4"]=dict(exchanges=self.launched,values=self.sent,paired=self.waited,
                        verified=self.exact,private_bytes=SLOT*2,
                        objects=self.link.plan["objects"],rank=self.link.rank)
        return info
