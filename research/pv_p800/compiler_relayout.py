"""Extra AST inputs for compiler_stages.py. Offline compilation only.

Do not launch the standalone arange test on the installed P800 version.
The SDNN route reported a device error in this separate diagnostic.
"""
import triton
import triton.language as tl


@triton.jit
def halfplanes(A,C):
    pid=tl.program_id(0)
    r=tl.arange(0,32)
    d=tl.arange(0,128)
    a=A+pid*8192
    b=C+pid*8192
    for i in tl.static_range(2):
        x=tl.load(a+4096*i+r[:,None]*128+d[None,:])
        tl.store(b+4096*i+d[:,None]*32+r[None,:],tl.trans(x))


@triton.jit
def regroup(A,C):
    pid=tl.program_id(0)
    r=tl.arange(0,64)
    d=tl.arange(0,128)
    a=A+pid*8192
    b=C+pid*8192
    x=tl.load(a+r[:,None]*128+d[None,:])
    z=tl.permute(tl.reshape(x,(2,32,128)),(0,2,1))
    tl.store(b+r[:,None]*128+d[None,:],tl.reshape(z,(64,128)))


@triton.jit
def indices(C,COUNT:tl.constexpr):
    pid=tl.program_id(0)
    i=tl.arange(0,COUNT)
    tl.store(C+pid*COUNT+i,i)
