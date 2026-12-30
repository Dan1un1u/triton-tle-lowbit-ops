"""M225. Validate the exact HIP multiplier before timing the Decode tail."""
import ctypes as ct

import torch
import ffn_step_proof as proof
from ffn_native import library


def init(report,tail):
    lib,digest=library("ffn_step_tail")
    report["libraries"]["ffn_step_tail"]=digest
    f=lib.ffn_factor_grid
    f.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    start=128*proof.LO
    n=128*(proof.HI-proof.LO)
    words=torch.empty((n,3),device="cuda",dtype=torch.int32)
    assert not f(start,n,words.data_ptr(),torch.cuda.current_stream().cuda_stream)
    integer=[];floating=[]
    for i,(s,a,b) in enumerate(words.cpu().tolist()):
        assert bool(b)==(s>=(127-102)<<23)
        integer.append(float(proof.check(start+i,s,a)))
        if b:
            assert a==b
            floating.append(float(proof.check(start+i,s,b)))
    assert len(integer)==n and floating
    report["stored_step"]=dict(integer=n,fma=len(floating),
            integer_err=[min(integer),max(integer)],float_err=[min(floating),max(floating)],
            domain_checked=True,arithmetic=proof.prove())
    candidate=lib.ffn_step_tail
    candidate.argtypes,candidate.restype=tail.argtypes,tail.restype
    return candidate
