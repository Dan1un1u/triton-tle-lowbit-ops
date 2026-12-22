"""Keep prefix statistics and original C8 V codes, fuse residual and edge staging."""
import ctypes
from pathlib import Path

import torch
from triton.backends.ascend.driver import NPUUtils
from offset_runtime import Center as Base

BINARY=Path(__file__).with_name("pack_edges.o")


def load(symbol,binary=BINARY,cores=48):
    driver=ctypes.CDLL("libruntime.so")
    ptr=ctypes.c_void_p
    driver.rtKernelLaunch.argtypes=[ptr,ctypes.c_uint32,ptr,ctypes.c_uint32,ptr,ptr]
    driver.rtKernelLaunch.restype=ctypes.c_int
    handle=NPUUtils().load_binary(symbol,binary.read_bytes(),0,torch.npu.current_device(),"aiv")
    assert handle[0] and handle[1]

    def launch(*data):
        args=(ptr*len(data))(*(tensor.data_ptr() for tensor in data))
        rc=driver.rtKernelLaunch(handle[1],cores,args,ctypes.sizeof(args),None,
                                 torch.npu.current_stream().npu_stream)
        assert rc==0,rc
    return launch


class Center(Base):
    def __init__(self,raw,scale,values):
        self.init=load("fusion_center_full")
        self.tail=load("fusion_center_tail")
        super().__init__(raw,scale,values,bias=False)

    def write(self,start,end=32768):
        assert 0<=start<end<=32768 and start%512==0
        if start==0 and end==32768:
            self.init(self.raw,self.center,self.storage,self.half)
        else:
            assert end-start==8192
            p=start//512
            self.tail(self.raw[p:],self.center,self.storage[p:],self.half[2*p:])
        for link in self.links:
            link.phase=self.values

class Prefix(Center):
    """Same exact dyadic prefix statistic as offset_runtime in two AIV tasks."""
    def __init__(self,raw,scale,values):
        file=Path(__file__).with_name("sum_prefix.o")
        self.reduce=load("fusion_prefix_sums",file)
        self.finalize=load("fusion_prefix_finish",file,8)
        super().__init__(raw,scale,values)

    def prepare(self):
        if self.center.dtype != torch.float16:
            self.center=self.center.view(torch.float16)
        assert self.scale.is_contiguous() and self.raw.is_contiguous()
        assert self.scale.dtype==torch.bfloat16 and self.scale.shape==(2,128)
        self.reduce(self.raw,self.sums.view(torch.float32))
        self.finalize(self.sums.view(torch.float32),self.scale,self.center,self.packed)
