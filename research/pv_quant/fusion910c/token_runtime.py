"""Write Decode K/V together without changing query rotation or paged attention."""
import ctypes
from pathlib import Path

import torch
from triton.backends.ascend.driver import NPUUtils

BINARY=Path(__file__).with_name("write_token.o")


def load(dtype):
    assert dtype in (torch.int32, torch.int64)
    bits = 32 if dtype == torch.int32 else 64
    driver = ctypes.CDLL("libruntime.so")
    ptr = ctypes.c_void_p
    driver.rtKernelLaunch.argtypes = [ptr, ctypes.c_uint32, ptr, ctypes.c_uint32, ptr, ptr]
    driver.rtKernelLaunch.restype = ctypes.c_int
    handle = NPUUtils().load_binary("fusion_token_"+str(bits), BINARY.read_bytes(), 0,
                                     torch.npu.current_device(), "aiv")
    assert handle[0] and handle[1]

    def run(pair, scales, packed, slot):
        args_flat = (*pair, *scales, *packed, slot)
        assert all(x.is_contiguous() for x in args_flat)
        assert all(x.dtype==torch.bfloat16 and x.numel()==256 for x in (*pair,*scales))
        assert all(x.shape==(65,2,4,512,32) and x.dtype==torch.int8 for x in packed)
        assert slot.numel()==1 and slot.dtype==dtype
        args = (ptr*7)(*(a.data_ptr() for a in args_flat))
        status = driver.rtKernelLaunch(handle[1], 8, ctypes.byref(args), ctypes.sizeof(args),
                                       None, torch.npu.current_stream().npu_stream)
        assert status == 0, status
    return run


launchers={}
captures=[]


def write(state, key, value, slot, tokens, page):
    assert state.logical_table is not None and state.dense_nd is None
    assert (tokens,page)==(32768,128)
    if slot.dtype not in launchers:
        launchers[slot.dtype]=load(slot.dtype)
    launchers[slot.dtype]((key,value),state.scales,state.packed,slot)
    captures.append((state,slot.dtype))


def proof():
    assert len(captures)==48
    assert len({a.packed[0].data_ptr() for a,_ in captures})==48 and len(launchers)==1
    return dict(layers=48,slot=str(captures[0][1]))

twins=[]


def prepare():
    # Called outside graph capture and outside timing. Never used for speed.
    assert len(captures)==len(twins)==48
    for (state,_),twin in zip(captures,twins):
        for pair in (state.packed,twin):
            for a in pair:
                a[64].fill_(-128)
    return True


def check():
    assert len(captures)==len(twins)==48
    counts=[]
    for (state,_),twin in zip(captures,twins):
        for x,y in zip(state.packed,twin):
            # Full 512-token page, including the portion not yet in use.
            assert torch.equal(x[64],y[64])
            assert (x[64,:,:,127:,:]==-128).all().item()
            assert (x[64,:,:,:127,:]!=-128).all().item()
            counts.append(127*256)
    return sum(counts)


def duplicate(state, key, value, slot, tokens, page):
    from c8_logical_pages import write_token
    pair=tuple(torch.empty_like(x) for x in state.packed)
    write_token((key,value),state.scales,pair,slot,tokens,page)
    twins.append(pair)
