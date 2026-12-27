"""Test rectangular transfer and indexing on the existing physical pages.

All proposals keep the same 132 (head, partial) slots and scalar add order.
Even if a group is empty it must overwrite all 1,024 destination elements.
"""
import math
import triton
import triton.language as tl


@triton.jit
def rectangular_pv(ready, values, weights, partial, flags, STRIDE:tl.constexpr,
                   STEP:tl.constexpr, V_BLOCK:tl.constexpr, P_BLOCK:tl.constexpr,
                   CYCLIC:tl.constexpr):
    u=(tl.program_id(0)*STEP)%132
    head,part=u%4,u//4
    rows=head*8+tl.arange(0,8)
    r=tl.arange(0,128)
    result=tl.zeros((8,128),tl.float32)
    word=tl.load(flags+66+part)
    count=tl.minimum(word & 15,tl.minimum(8,260-part*8))
    pos=word>>4
    for i in range(count):
        if CYCLIC:
            page=part*8+(pos & 7)
            pos=pos>>3
        else:
            page=part*8+((word>>(4+3*i))&7)
        # The encoding never includes a slot from a virtual padded page.
        page=tl.minimum(259,page)
        if P_BLOCK:
            a=tl.make_block_ptr(ready+(head*8*260+page)*128,shape=(8,128),
                    strides=(33280,1),offsets=(0,0),block_shape=(8,128),order=(1,0))
            p=tl.load(a)
        else:
            p=tl.load(ready+(rows[:,None]*260+page)*128+r[None,:])
        if V_BLOCK:
            b=tl.make_block_ptr(values+page*STRIDE+head*128,shape=(128,128),
                    strides=(512,1),offsets=(0,0),block_shape=(128,128),order=(1,0))
            v=tl.load(b)
        else:
            v=tl.load(values+page*STRIDE+(r[:,None]*4+head)*128+r[None,:])
        tile=tl.dot(p,v.to(tl.float16),out_dtype=tl.float32)
        weight=tl.load(weights+rows*260+page)
        result+=tile*weight[:,None]
    target=(rows[:,None]*33+part)*128+r[None,:]
    tl.store(partial+target,result)


def variants(mode,fns,env):
    assert env["args"].plans and env["args"].words and env["args"].native_words
    q,k,scores,flags,ready,v,weights,out=(env[x] for x in ("q","k","scores","flags","ready","v","weights","out"))
    qk=env["qk"]
    pv=env["spread_pv"]
    bridge=env["spread_bridge"]
    merge=env["merge"]
    from quant_attention.decode_qk_reuse import qk_reuse_query_staged as stock
    e={k:fns[k] for k in ("gen","base","qk","pv","bridge","mapped_64","merge","pv_49","joint_dense_1_64_49")}
    assert v.stride()[1:]==(512,128,1)
    def rect(choices):
        step,do_v,do_p,roll,stages=choices
        assert math.gcd(step,132)==1
        rectangular_pv[(132,)](ready,v,weights,out,flags,v.stride(0),step,bool(do_v),bool(do_p),
                                bool(roll),num_stages=stages,enable_fp_fusion=False)
    def whole(call):
        qk()
        bridge(64)
        merge()
        call()
    def narrow(n):
        assert 260%n==0
        stock[(4,260//n)](q,k,scores,k.stride(0),n,True,True,True,num_stages=2,enable_fp_fusion=False)
    if mode=="io":
        for vblock,pblock,roll in ((0,0,1),(1,0,0),(0,1,0),(1,1,0),(1,1,1)):
            choice=(49,vblock,pblock,roll,1)
            fn=lambda opt=choice:rect(opt)
            label="_".join(map(str,choice))
            e["pv_"+label]=fn
            e["joint_"+label]=lambda call=fn:whole(call)
        for n in (1,2,5,10):
            e["qk_group_"+str(n)]=lambda n=n:narrow(n)
    else:
        raise ValueError(mode)
    return e
