"""One token TP exchange. Only two dedicated 4 KiB slots are visible to the peer."""
from __future__ import annotations

import ctypes as c
from hashlib import sha256
from pathlib import Path

import torch

from c8_fixpipe_runtime import NativeKernel
from moe_peer import Peer,copy

WIDTH=2048


class Transport:
    def __init__(self,path,pin,lanes,group=None,peer=None):
        if lanes not in (0,1,2,4,8,16,32):
            raise ValueError("unsupported lane count")
        def kernel(what,n):
            fn=NativeKernel(f"small_{what}_{n}",Path(path),"aiv",n)
            if sha256(fn.binary).hexdigest()!=pin:
                raise RuntimeError("token transfer object hash")
            return fn
        self.put=kernel("put",lanes) if lanes else None
        self.add=kernel("add",lanes or 8)
        self.lanes=lanes
        self.peer=peer if peer is not None else Peer(WIDTH*2,group)
        self.owner=peer is None
        self.calls=0
        self.pin=pin
        if self.peer.nbytes!=WIDTH*2:
            raise ValueError("one token per slot")

    def reduce(self,x):
        if (x.shape!=(1,WIDTH) or x.dtype!=torch.bfloat16 or x.device.type!="npu"
                or not x.is_contiguous() or self.peer is None):
            raise ValueError("unrecognized token input")
        y=torch.empty_like(x)
        dst=self.peer.remote_slots[self.peer.step]
        if self.put is None:
            copy(dst,x,WIDTH*2)
        else:
            self.put((c.c_void_p*2)(x.data_ptr(),dst.data_ptr()))
        arrival=self.peer.publish()
        self.add((c.c_void_p*3)(x.data_ptr(),arrival.data_ptr(),y.data_ptr()))
        self.calls+=1
        return y

    def close(self):
        if self.owner:
            self.peer.close()
        self.peer=None
