"""Select a prefilling Vector kernel, keep the existing projection ABI."""
from pathlib import Path
from hashlib import sha256

import torch
from c8_fixpipe_runtime import NativeKernel
from c8_pipeline_runtime import VectorBandArguments, enqueue

HERE=Path(__file__).resolve().parent
CACHE={}


def choose(op,settings,enabled):
    if not hasattr(op,"moe_saved_vector"):
        op.moe_saved_vector=op.test_vector
    ref=op.moe_saved_vector
    assert sha256(ref.binary).hexdigest()==settings["reference"]
    obj=ref
    if enabled:
        symbol=settings["symbol"]
        file=settings.get("object","moe_activation.o")
        if file not in ("moe_activation.o","blocked.o"):
            raise ValueError("invalid activation object")
        path=HERE/"moe_objects"/file
        if symbol not in CACHE:
            assert sha256(path.read_bytes()).hexdigest()==settings["binary"]
            CACHE[symbol]=NativeKernel(symbol,path,"aiv",48)
        obj=CACHE[symbol]
        assert sha256(obj.binary).hexdigest()==settings["binary"]
    op.test_vector=op.pipeline.vector=obj
    return ref,obj


def verify(layer,ref,pipe,hidden,rows,gain,ends,codes,scales):
    q=torch.empty_like(codes)
    s=torch.empty_like(scales)
    step=ends.numel()//pipe.bands
    for first in range(0,ends.numel(),step):
        descriptor=VectorBandArguments(hidden.data_ptr(),rows.data_ptr(),q.data_ptr(),
                                       s.data_ptr(),len(hidden),gain,ends.data_ptr(),first,first+step)
        enqueue(ref,descriptor,torch.npu.current_stream())
    for key,a,b in (("code",codes,q),("scale",scales,s)):
        if not torch.equal(a.view(torch.uint8),b.view(torch.uint8)):
            raise ValueError(("changed Gate/Up epilogue",layer,key,int((a!=b).sum())))
