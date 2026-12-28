"""Skip groups whose physical pages are all absent. No logical ordering assumption.

A[part] has 65 entries for 4-page QK, A[66+part] has 33 for 8-page PV.
The first slot count is nonzero iff a physical page has at least one valid
token. Repeated logical pages and partial final pages preserve multiplicity
in the existing counts and bridge. All decisions happen on the device.
"""
import triton
import triton.language as tl
from triton.experimental import tle
if __package__:
    from . import active_word_payload
else:
    import active_word_payload


# QK kernel, QK work permutation, PV work permutation and bridge tile.
# All short and long requests use the same graph. The plan is not selected
# using a CPU-visible prompt length. A negative tile requests sequential work.
SCHEDULES={
    1:("dense",1,49,64),
    2:("dense",1,49,88),
    3:("dense2",1,49,64),
}

def plan(index):
    import math
    kind,qs,vs,tile=SCHEDULES[index]
    if not (kind in ("dense","dense2","static1") and math.gcd(qs,260)==1
             and math.gcd(vs,132)==1 and abs(tile) in (16,32,64,88)):
        raise ValueError("every page/head slot must be visited once")
    return SCHEDULES[index]


@triton.jit
def active_groups(counts,flags):
    part=tl.program_id(0)
    j=tl.arange(0,8)
    # Two explicit slots per group, including one reserved empty slot at 65.
    # Do not rely on a compiler's masked-load lowering for the half final group.
    indices=tl.minimum(part*8+j,259)
    hits=tl.load(counts+indices*128)
    first=tl.sum(tl.where(j<4,hits,0.),axis=0)
    last=tl.sum(tl.where(j>=4,hits,0.),axis=0)
    last=tl.where(part==32,0.,last)
    tl.store(flags+part*2,first)
    tl.store(flags+part*2+1,last)
    tl.store(flags+66+part,first+last)


@triton.jit
def encode_groups(counts,words):
    tle.raw.call(active_word_payload.encode_live_offsets,(counts,words,tl.program_id(0)))


@triton.jit
def active_words(counts,words):
    """One positive visit at slot 0 represents a nonempty physical page.

    Low nibble is the number of occupied pages. Three bits per retained
    offset encode pages in ascending *physical* order, even if the logical
    table is permuted or contains duplicates. All offsets are local to the
    four-page QK group or eight-page PV group.
    """
    part=tl.program_id(0)
    n=tl.full((),0,tl.int32)
    lo=tl.full((),0,tl.int32)
    hi=tl.full((),0,tl.int32)
    nlo=tl.full((),0,tl.int32)
    nhi=tl.full((),0,tl.int32)
    combined=tl.full((),0,tl.int32)
    for i in tl.static_range(8):
        page=part*8+i
        hit=(tl.load(counts+tl.minimum(page,259)*128)>0.) & (page<260)
        combined+=tl.where(hit,i<<(4+3*n),0)
        n+=hit.to(tl.int32)
        if i<4:
            lo+=tl.where(hit,i<<(4+3*nlo),0)
            nlo+=hit.to(tl.int32)
        else:
            hi+=tl.where(hit,(i-4)<<(4+3*nhi),0)
            nhi+=hit.to(tl.int32)
    tl.store(words+part*2,lo+nlo)
    tl.store(words+part*2+1,hi+nhi)
    tl.store(words+66+part,combined+n)


@triton.jit
def pv_live(ready, values, weights, partial, flags, CODE_PAGE: tl.constexpr, STEP: tl.constexpr=0, PACKED: tl.constexpr=False):
    if STEP==0:
        head, part = tl.program_id(0), tl.program_id(1)
    else:
        u=(tl.program_id(0)*STEP)%132
        head,part=u%4,u//4
    rows = head * 8 + tl.arange(0, 8)
    slots = tl.arange(0, 128)
    columns = tl.arange(0, 128)
    result = tl.zeros((8, 128), tl.float32)
    pages = tl.minimum(8, 260 - part * 8)
    active = tl.load(flags+66+part)
    if PACKED:
        pages=tl.minimum(pages,active & 15)
    else:
        pages=tl.where(active>0.,pages,0)
    for offset in range(pages):
        if PACKED:
            page=tl.minimum(259,part*8+((active>>(4+3*offset))&7))
        else:
            page=part*8+offset
        coeff = tl.load(ready + (rows[:, None] * 260 + page) * 128 + slots[None, :])
        cache_rows = slots * 4 + head
        value = tl.load(values + page * CODE_PAGE + cache_rows[:, None] * 128 + columns[None, :])
        tile = tl.dot(coeff, value.to(tl.float16), out_dtype=tl.float32)
        weight = tl.load(weights + rows * 260 + page)
        result += tile * weight[:, None]
    target = (rows[:, None] * 33 + part) * 128 + columns[None, :]
    tl.store(partial + target, result)


@triton.jit
def qk_pages(q,k,scores,flags,STRIDE:tl.constexpr,PAGES:tl.constexpr,STEP:tl.constexpr=0,PACKED:tl.constexpr=False):
    # Use a loop bound, not a binary branch with competing output stores.
    # Unused groups intentionally do not write. The companion 'first' bridge
    # reads counts before accessing any matrix values.
    if STEP==0:
        head,part=tl.program_id(0),tl.program_id(1)
    else:
        u=(tl.program_id(0)*STEP)%(4*((260+PAGES-1)//PAGES))
        head,part=u%4,u//4
    base=part*PAGES
    rows=tl.arange(0,8)
    dim=tl.arange(0,128)
    query=tl.load(q+(head*8+rows[:,None])*128+dim[None,:])
    if PAGES==4:
        present=tl.load(flags+part)
    else:
        present=tl.load(flags+66+part)
    if PACKED:
        count=tl.minimum(tl.minimum(PAGES,260-base),present & 15)
    else:
        count=tl.where(present>0.,tl.minimum(PAGES,260-base),0)
    for i in range(count):
        if PACKED:
            pg=tl.minimum(259,base+((present>>(4+3*i))&(PAGES-1)))
        else:
            pg=base+i
        block=tl.make_block_ptr(k+pg*STRIDE+head*128,shape=(128,128),strides=(512,1),
                                offsets=(0,0),block_shape=(128,128),order=(1,0))
        key=tl.load(block)
        acc=tl.dot(query,tl.trans(key),out_dtype=tl.int32)
        logits=acc.to(tl.float32).to(tl.float16)
        dest=tl.make_block_ptr(scores+(pg*32+head*8)*128,shape=(8,128),strides=(128,1),
                               offsets=(0,0),block_shape=(8,128),order=(1,0))
        tl.store(dest,logits)


@triton.jit
def qk_static(q,k,scores,flags,STRIDE:tl.constexpr,STEP:tl.constexpr):
    # Keep the original four page bodies statically unrolled. No second
    # branch may write a score tile. An inactive tile is never consumed.
    u=(tl.program_id(0)*STEP)%260
    head,part=u%4,u//4
    has=tl.load(flags+part)
    if has>0:
        rows=tl.arange(0,8)
        dim=tl.arange(0,128)
        query=tl.load(q+(head*8+rows[:,None])*128+dim[None,:])
        for i in tl.static_range(4):
            pg=part*4+i
            block=tl.make_block_ptr(k+pg*STRIDE+head*128,shape=(128,128),strides=(512,1),
                                    offsets=(0,0),block_shape=(128,128),order=(1,0))
            key=tl.load(block)
            acc=tl.dot(query,tl.trans(key),out_dtype=tl.int32)
            logits=acc.to(tl.float32).to(tl.float16)
            dest=tl.make_block_ptr(scores+(pg*32+head*8)*128,shape=(8,128),strides=(128,1),
                                   offsets=(0,0),block_shape=(8,128),order=(1,0))
            tl.store(dest,logits)
