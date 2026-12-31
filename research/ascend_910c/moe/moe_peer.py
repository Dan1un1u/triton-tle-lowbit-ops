"""One board, two private ranks. No IPC identifier or address is persisted.

This is a transport probe. The exported allocation belongs only to the current
benchmark. Keep default driver PID checks and restrict each key to the other
process in the two-rank group. Never export any caching allocator segment.
"""
import ctypes as c

import torch
from torch import distributed as dist

P, I, Z, U = c.c_void_p, c.c_int32, c.c_size_t, c.c_uint64
M = 1 << 20


class Address:
    def __init__(self, addr):
        self.value = addr

    def data_ptr(self):
        return self.value


def stream():
    return P(torch.npu.current_stream().npu_stream)


def addr(t):
    return P(t.data_ptr())


def acl(name, *args):
    rc = getattr(LIB, "aclrt"+name)(*args)
    if rc:
        raise RuntimeError(f"aclrt{name} returned {rc}")


LIB = c.CDLL("libascendcl.so")


def exchange(payload, group=None):
    assert dist.get_world_size(group) == 2
    values = [None, None]
    dist.all_gather_object(values, payload, group=group)
    return values[1-dist.get_rank(group)]


def copy(dst, src, size, when=None):
    acl("MemcpyAsync",addr(dst),Z(size),addr(src),Z(size),I(3),stream() if when is None else when)


class Peer:
    def __init__(self, nbytes, group=None):
        self.group = group
        self.nbytes = nbytes
        self.step = 0
        assert 0 < nbytes <= 128*M and nbytes % 32 == 0
        who, device = I(), I()
        acl("DeviceGetBareTgid",c.byref(who))
        acl("GetDevice",c.byref(device))
        other, peer = exchange((who.value,device.value),group)
        pid = I(other)
        assert other > 0 and other != who.value and peer != device.value
        can = I()
        acl("DeviceCanAccessPeer",c.byref(can),device,I(peer))
        if can.value != 1:
            raise ValueError("device cannot access peer")
        self.local = P()
        self.remote = P()
        self.ready = [P(),P()]
        self.send = [P(),P()]
        key = c.create_string_buffer(128)
        acl("Malloc",c.byref(self.local),Z(2*nbytes),I(0))
        acl("IpcMemGetExportKey",self.local,Z(2*nbytes),key,Z(len(key)),U(0))
        acl("IpcMemSetImportPid",key,c.byref(pid),Z(1))
        notices = []
        for ready in self.ready:
            notice = c.create_string_buffer(128)
            acl("CreateNotify",c.byref(ready),U(0))
            acl("NotifyGetExportKey",ready,notice,Z(len(notice)),U(0))
            acl("NotifySetImportPid",ready,c.byref(pid),Z(1))
            notices.append(notice.value)
        self.key = key
        mem_key, notif_keys = exchange((key.value,notices),group)
        self.import_key = c.c_char_p(mem_key)
        acl("IpcMemImportByKey",c.byref(self.remote),self.import_key,U(1))
        for send,notif_key in zip(self.send,notif_keys,strict=True):
            acl("NotifyImportByKey",c.byref(send),c.c_char_p(notif_key),U(1))
        self.local_slots = [Address(self.local.value+i*nbytes) for i in (0,1)]
        self.remote_slots = [Address(self.remote.value+i*nbytes) for i in (0,1)]
        self.sync()

    def sync(self):
        torch.npu.synchronize()
        dist.barrier(group=self.group)
        torch.npu.synchronize()

    def publish(self, when=None):
        # Using remote record + local wait, in the order of the compute stream.
        # A two-slot ring prevents overwrite of an input still being read.
        s = stream() if when is None else when
        acl("RecordNotify",self.send[self.step],s)
        acl("WaitAndResetNotify",self.ready[self.step],s,c.c_uint32(5000))
        local = self.local_slots[self.step]
        self.step ^= 1
        return local

    def transmit(self, x):
        assert x.numel()*x.element_size()==self.nbytes and x.is_contiguous()
        copy(self.remote_slots[self.step],x,self.nbytes)
        return self.publish()

    def close(self):
        self.sync()
        for send in self.send:
            acl("DestroyNotify",send)
        acl("IpcMemClose",self.import_key)
        self.sync()
        acl("IpcMemClose",self.key)
        for ready in self.ready:
            acl("DestroyNotify",ready)
        acl("Free",self.local)
        self.sync()
