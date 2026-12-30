"""M199. Reuse only the unused last 8 KiB of the 32 KiB main-loop LDS.

The original tile holds W in [0,16KiB) and X in [16,24KiB).
All workgroup barriers, the original final-panel location, the MMAC
accumulation order and the global load addresses remain unchanged.
"""
from ffn_hcu_issue import DOT, registers

KEYS=("xorder","xping","xmove","xskip","xfront")


def page(i,n):
    # K0 and the epilogue are laid out by the original compiler.
    assert n in (12,32) and 0<=i<n
    return (i & 1) if i<n-1 else 0


def adjust(read):
    # ds_read2st64_b64 counts offsets in units of 64 * sizeof(u64).
    assert read.startswith("ds_read2st64_b64 ")
    for i in (32,40):
        s=f"offset0:{i} offset1:{i+4}"
        if read.endswith(s):
            return read[:-len(s)]+f"offset0:{i+16} offset1:{i+20}"
    raise ValueError(read)


def shifted(ops,key,index,n,depth):
    assert key in KEYS and depth in (0,3)
    assert ops.count("s_barrier")==2 and ops[:2]==["s_waitcnt lgkmcnt(0)","s_barrier"]
    barrier=ops.index("s_barrier",2)
    assert ops[barrier-1]=="s_waitcnt lgkmcnt(0)"
    body=ops[:barrier-1]
    tail=ops[barrier+1:]
    dots=[x for x in tail if x.startswith(DOT)]
    xw=[x for x in tail if x.startswith("ds_write_b64 ")]
    ww=[x for x in tail if x.startswith("ds_write2st64_b64 ")]
    waits=[x for x in tail if x.startswith("s_waitcnt vmcnt(")]
    assert len(tail)==len(dots)+len(xw)+len(ww)+len(waits)
    assert len(dots)==8 and len(xw)==len(ww)==2
    assert waits in ([f"s_waitcnt vmcnt({depth})"],
                     [f"s_waitcnt vmcnt({depth+2})",f"s_waitcnt vmcnt({depth})"])
    assert all(x.endswith(" offset:16384") for x in xw)
    assert all(x.endswith(" offset1:16") for x in ww)
    assert not set.union(*(registers(x) for x in xw+ww)) & set.union(*(registers(x) for x in dots))
    ping=key!="xorder"
    if ping and page(index,n):
        # Exactly the four X reads. W reads occupy slots 1,2,5,6.
        for j in (2,5,6,9):
            body[j]=adjust(body[j])
    if ping and page(index+1,n):
        xw=[x.replace("offset:16384","offset:24576") for x in xw]
    x=[f"s_waitcnt vmcnt({depth+2})",xw[0],*dots[:2],xw[1],*dots[2:4]]
    w=[f"s_waitcnt vmcnt({depth})",ww[0],*dots[4:6],ww[1],*dots[6:]]
    boundary=ops[barrier-1:barrier+1]
    early=key in ("xmove","xskip","xfront") and index<n-2
    if early:
        # The last load wait drains all reads before overwriting W. X
        # writes another page, and becomes visible at next head's wait
        # and barrier. Even the page used two iterations ago is safe:
        # all waves have already crossed its read-completion barrier.
        assert page(index,n)!=page(index+1,n)
        assert body[-1]=="s_waitcnt lgkmcnt(0)"
        if key=="xfront": x=[x[0],x[1],x[4],*dots[:4]]
        if key in ("xskip","xfront"): boundary=boundary[1:]
        result=body+x+boundary+w
    else:
        result=body+boundary+x+w
    assert [x for x in result if x.startswith(DOT)]==[x for x in ops if x.startswith(DOT)]
    assert [x for x in result if x.startswith("buffer_")]==[x for x in ops if x.startswith("buffer_")]
    assert len([x for x in result if x.startswith("ds_read")])==8
    assert result.count("s_barrier")==2
    return result
