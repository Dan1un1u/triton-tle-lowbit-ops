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
storage={}


@torch.inference_mode()
def reserve(states):
    # Never allocate the reference pages from capture memory.
    assert len(states)==48 and not storage
    from token_verify import store
    from c8_logical_pages import write_token
    for state in states.values():
        ref=tuple(torch.empty_like(x) for x in state.packed)
        raw=torch.empty((2,128,256),dtype=torch.bfloat16,device=ref[0].device)
        storage[id(state)]=(ref,raw)
    k=raw[0,:1].view(1,2,128)
    v=raw[1,:1].view(1,2,128)
    for dtype in (torch.int32,torch.int64):
        slot=torch.full((1,),-1,dtype=dtype,device=k.device)
        store(k,v,slot,raw)
        write_token((k,v),state.scales,ref,slot,32768,128)
    torch.npu.synchronize()


def prepare():
    # Called outside graph capture and outside timing. Never used for speed.
    assert len(captures)==len(twins)==48
    for (state,_),twin in zip(captures,twins):
        storage[id(state)][1].fill_(float("nan"))
        for pair in (state.packed,twin):
            for a in pair:
                a[64].fill_(-128)
    torch.npu.synchronize()
    return True


@torch.inference_mode()
def check():
    assert len(captures)==len(twins)==48
    counts=[]
    issues=[]
    torch.npu.synchronize()
    for layer,((state,_),twin) in enumerate(zip(captures,twins)):
        for operand,(x,y) in enumerate(zip(state.packed,twin)):
            # Compare the complete 512-token page on host, keeping the unused
            # portion and dynamic slots separate for diagnostics.
            a,b=x[64].cpu(),y[64].cpu()
            diff=(a!=b)
            used=[int((z[:,:,:127,:]==-128).sum()) for z in (a,b)]
            pad=[int((z[:,:,127:,:]!=-128).sum()) for z in (a,b)]
            raw=storage[id(state)][1][operand].cpu().float()
            assert raw[:127].isfinite().all() and raw[127].isnan().all()
            scale=state.scales[operand].cpu().view(1,256).float()
            ref=(raw[:127]/scale).round().clamp(-127,127).to(torch.int8)
            ref=ref.view(127,2,4,32).permute(1,2,0,3)
            against=[int((z[:,:,:127,:]!=ref).sum()) for z in (a,b)]
            if diff.any() or any(used+pad+against):
                rows=diff.nonzero()
                issues.append(dict(layer=layer,kv=operand,vs_cpu=against,errors=len(rows),holes=used,overrun=pad,
                                   slots=len(rows[:,2].unique()),first=rows[:2].tolist(),
                                   delta=int((a.short()-b.short()).abs().max())))
            counts.append(127*256)
    assert not issues,(len(issues),issues[:4])
    return sum(counts)


def duplicate(state, key, value, slot, tokens, page):
    from c8_logical_pages import write_token
    from token_verify import store
    pair,raw=storage[id(state)]
    store(key,value,slot,raw)
    write_token((key,value),state.scales,pair,slot,tokens,page)
    twins.append(pair)
