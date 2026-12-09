import ctypes as c
from pathlib import Path
import torch
from triton.backends.ascend.driver import NPUUtils
from decode_down import EXPERTS, K, N, SLOTS
WIDTHS=(512,)

class NativeDown:
    def __init__(self, filename):
        self.binary = Path(filename).read_bytes()
        self.rt = c.CDLL("libruntime.so")
        ptr=c.c_void_p
        self.rt.rtKernelLaunch.argtypes=[ptr,c.c_uint32,ptr,c.c_uint32,ptr,ptr]
        self.rt.rtKernelLaunch.restype=c.c_int
        device=torch.npu.current_device()
        self.entry={}
        for width in WIDTHS:
            mod,fun,*_=NPUUtils().load_binary(f"flagos_down_native_{width}",self.binary,0,device,"aic")
            assert mod and fun,(width,mod,fun)
            self.entry[width]=mod,fun

    def raw(self,width,codes,weight,ids):
        assert codes.dtype==weight.dtype==torch.int8 and ids.dtype==torch.int32
        assert codes.shape==(SLOTS,K) and weight.shape==(EXPERTS,K,N) and ids.shape==(SLOTS,)
        out=torch.empty((SLOTS,N),device=codes.device,dtype=torch.int32)
        args=(c.c_void_p*4)(codes.data_ptr(),weight.data_ptr(),ids.data_ptr(),out.data_ptr())
        rc=self.rt.rtKernelLaunch(self.entry[width][1],SLOTS*(N//width),args,c.sizeof(args),None,
                                  torch.npu.current_stream().npu_stream)
        assert rc==0,(width,rc)
        return out


